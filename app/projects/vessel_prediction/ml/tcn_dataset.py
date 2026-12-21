#!/usr/bin/env python3
"""
tcn_dataset.py

Turns the SAME merged (ground_truth + engineered_features) table that
`xgboost_residual_model.py` builds into 3D tensors for the TCN:

    X:       (Batch, Channels, Sequence Length)  -- standardized features
    y:       (Batch, 2, Sequence Length)         -- residual in the ALONG/CROSS-TRACK
                                                    frame of the EKF's predicted
                                                    heading, in KM (same frame as
                                                    xgboost_residual_model.py; raw --
                                                    the training loop standardizes with
                                                    corpus.y_mean / y_std). The frame is a
                                                    rotation, so hypot(d_along, d_cross)
                                                    IS the position error: no latitude
                                                    is needed for the metric.

Design notes
------------
- Windows are built within a single (vessel, minutes_ahead) group -- the same
  leakage-avoidance grouping the XGBoost code uses -- and are rejected if any
  internal ping gap exceeds `constants.MAX_GAP_MINUTES`.
- Every fitted statistic (feature mean/std, target mean/std, fairway
  frequencies) is fit on TRAIN ONLY and passed into val/test corpora.
- Null policy (NO_ZERO_FILL_COLS): forward-fill within (vessel, minutes_ahead)
  and then 0; everything else is 0-filled. hybrid_ekf_tcn.py imports the same
  constant so inference cannot drift from training.
"""

from __future__ import annotations

import logging
import queue
import threading
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch

import app.projects.vessel_prediction.constants as constants
from app.projects.vessel_prediction.ml.residual_frame import latlon_to_along_cross_m
from app.projects.vessel_prediction.ml.tcn_frame_features import DROP_FEATURES, FRAME_FEATURES, frame_features
from app.projects.vessel_prediction.ml.xgboost_residual_model import (
    BASE_FEATURES,
    TEMPORAL_FEATURES,
    SPATIAL_FEATURES,
    ENGINEERED_INTERACTION_FEATURES,
    load_ground_truth_folder_polars,
    load_engineered_features_polars,
    merge_ground_truth_with_features_polars,
    split_by_vessel_balanced_polars,
)

logger = logging.getLogger(__name__)

# polars can't verify sortedness of join_asof(by=...) inputs; the warning is noise as
# long as both inputs are sorted by timestamp (see the sanity check in make_dataloaders).
warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")

VESSEL_COL      = constants.POSTGRESQL.VESSEL_KEY_COL
TS_COL          = constants.POSTGRESQL.TIMESTAMP_COL
MIN_AHEAD_COL   = constants.GROUND_TRUTH.MINUTES_AHEAD

LAT_COL = constants.GROUND_TRUTH.RESIDUAL_LAT   # TARGET: residual latitude (deg)
LON_COL = constants.GROUND_TRUTH.RESIDUAL_LON   # TARGET: residual longitude (deg)

FAIRWAY_COL         = constants.POSTGRESQL.NEAREST_FAIRWAY_COL
FAIRWAY_FREQ_COL    = f"{FAIRWAY_COL}_freq"
NULL_FAIRWAY_KEY    = "__null__"

# Columns where a null is informative: forward-fill within (vessel, horizon),
# then 0. Shared with hybrid_ekf_tcn.py so train and inference agree.
NO_ZERO_FILL_COLS = {
    constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL,
    constants.POSTGRESQL.SOG_ANOMALY_COL,
    constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL,
    constants.POSTGRESQL.ROT_CONSISTENCY,
    constants.POSTGRESQL.ROT_SLOPE,
}

# The residual is rotated into the along/cross-track frame of the EKF's predicted
# heading (residual_frame.py, same as xgboost_residual_model.py). That needs the EKF's
# predicted latitude and course at the horizon (both in the ground truth table).
PRED_LAT_COL = constants.GROUND_TRUTH.PRED_LAT
PRED_COG_COL = constants.GROUND_TRUTH.PRED_COG   # compass bearing, radians (EKF psi)
TARGET_FRAME = "along_cross_km"                  # stored in the checkpoint
ALONG_KM_COL = "target_along_km"
CROSS_KM_COL = "target_cross_km"


# --------------------------------------------------------------------------
# 1. Column selection + fairway frequency encoding
# --------------------------------------------------------------------------

def _numeric_feature_columns(schema_cols: List[str]) -> List[str]:
    cols = list(BASE_FEATURES) + list(TEMPORAL_FEATURES)
    cols += [c for c in SPATIAL_FEATURES if c in schema_cols]
    cols += [c for c in ENGINEERED_INTERACTION_FEATURES if c in schema_cols]
    return cols


def _fairway_key_expr() -> pl.Expr:
    """
    Stringified fairway id with nulls mapped to a sentinel (train == inference).
    """
    return pl.col(FAIRWAY_COL).cast(pl.String).fill_null(NULL_FAIRWAY_KEY)


def _frequency_encode_fairway(
    df: pl.DataFrame,
    freq_map: Optional[Dict[str, float]] = None,
) -> Tuple[pl.DataFrame, Dict[str, float]]:
    """
    Replace the categorical `nearest_fairway` with its relative frequency in
    the TRAIN set. Fit on train (freq_map=None), reuse everywhere else.
    Unseen fairways get the smallest seen frequency.
    """
    if FAIRWAY_COL not in df.columns:
        return df, (freq_map or {})

    if freq_map is None:
        counts = df.select(_fairway_key_expr().alias("k")).group_by("k").len()
        total = counts["len"].sum()
        freq_map = dict(zip(counts["k"].to_list(), (counts["len"] / total).to_list()))

    default = min(freq_map.values()) if freq_map else 0.0
    df = df.with_columns(
        _fairway_key_expr()
        .replace_strict(freq_map, default=default, return_dtype=pl.Float32)
        .alias(FAIRWAY_FREQ_COL)
    )

    return df, freq_map


# --------------------------------------------------------------------------
# 2. Materialize the merged table -> per-(vessel, horizon) ordered arrays
# --------------------------------------------------------------------------

@dataclass
class SequenceCorpus:
    """
    One materialized, normalized corpus (train, val, or test).
    """
    feature_cols: List[str]
    # each group: {"X": (T, C), "y": (T, 2) [along_km, cross_km], "ts": (T,)}
    per_group:  List[Dict[str, np.ndarray]]
    norm_mean:  np.ndarray          # (C,)
    norm_std:   np.ndarray          # (C,)
    y_mean:     np.ndarray          # (2,) residual centre, km. ZERO by design (see build_sequence_corpus)
    y_std:      np.ndarray          # (2,)
    # One contiguous copy of everything; per_group["X"/"y"] are VIEWS into these, so
    # a batch is a single fancy-index gather (no per-window python loop / copies).
    X_all:      np.ndarray = None   # (N_rows, C) float32, standardized
    y_all:      np.ndarray = None   # (N_rows, 2) float32, km
    group_offsets: np.ndarray = None   # (n_groups,) start row of each group in X_all


def _materialize_groups(
    lf: pl.LazyFrame,
    fairway_freq_map: Optional[Dict[str, float]],
) -> Tuple[pl.DataFrame, List[str], Dict[str, float]]:
    base_schema = lf.collect_schema().names()

    for c in (PRED_LAT_COL, PRED_COG_COL):
        if c not in base_schema:
            raise ValueError(f"Merged table lacks '{c}', needed to rotate the residual "
                             "into the along/cross-track frame.")

    # NOTE: polars distinguishes null from NaN/inf; is_not_null() alone lets NaN/inf
    # through and they poison y_mean/y_std and the loss.
    lf = lf.filter(
        pl.col(LAT_COL).is_finite() & pl.col(LON_COL).is_finite()
        & pl.col(PRED_LAT_COL).is_finite() & pl.col(PRED_COG_COL).is_finite()
    )

    derived = [
        pl.col(TS_COL).dt.hour().alias("hour"),
        pl.col(TS_COL).dt.minute().alias("minute"),
    ]

    # Derived features
    traffic_sig_inputs = [
        constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL,
        constants.POSTGRESQL.HEADING_CONSISTENCY_COL,
        constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL,
    ]

    # Add there exists traffic correction signal if
    # all 3 signal inputs exists
    if all(c in base_schema for c in traffic_sig_inputs):
        derived.append(
            (pl.col(traffic_sig_inputs[0]) * pl.col(traffic_sig_inputs[1]) * pl.col(traffic_sig_inputs[2]))
            .alias(constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL)
        )
    # Sort by vessel key then horizon of prediction then the origin timestamp
    lf = lf.sort([VESSEL_COL, MIN_AHEAD_COL, TS_COL]).with_columns(derived)

    schema_cols  = lf.collect_schema().names()
    numeric_cols = _numeric_feature_columns(schema_cols)
    missing      = [c for c in numeric_cols if c not in schema_cols]
    if missing:
        raise ValueError(f"Merged table is missing required feature columns: {missing}")

    zero_fill_cols  = [c for c in numeric_cols if c not in NO_ZERO_FILL_COLS]
    fill_cols       = [c for c in numeric_cols if c in NO_ZERO_FILL_COLS]
    lf              = lf.with_columns([pl.col(c).fill_null(0) for c in zero_fill_cols])
    if fill_cols:
        # BUGFIX: group by (vessel, horizon). Rows are sorted by
        # (vessel, minutes_ahead, ts), so `.over(vessel)` alone would carry the
        # last value of the +5min series into the start of the +10min series.
        lf = lf.with_columns(
            [pl.col(c).fill_null(strategy="forward").over([VESSEL_COL, MIN_AHEAD_COL])
             for c in fill_cols]
        ).with_columns([pl.col(c).fill_null(0) for c in fill_cols])
    
    select_cols = [VESSEL_COL, MIN_AHEAD_COL, TS_COL, PRED_LAT_COL, PRED_COG_COL] + numeric_cols + [LAT_COL, LON_COL]
    if FAIRWAY_COL in schema_cols:
        select_cols.append(FAIRWAY_COL)
    select_cols = list(dict.fromkeys(select_cols))

    full = lf.select(select_cols).collect(streaming=True)
    full, fairway_freq_map = _frequency_encode_fairway(full, fairway_freq_map)
    if FAIRWAY_FREQ_COL in full.columns:
        numeric_cols = numeric_cols + [FAIRWAY_FREQ_COL]

    # Inputs in the TARGET frame (see tcn_frame_features.py). Must be mirrored at serving time by
    # calling the same function in hybrid_ekf_tcn._prepare_horizon_frame.
    ff = frame_features(
        full[constants.POSTGRESQL.VEL_X_COL].to_numpy(),
        full[constants.POSTGRESQL.VEL_Y_COL].to_numpy(),
        full[PRED_COG_COL].to_numpy(),
        full[MIN_AHEAD_COL].to_numpy(),
    )
    full = full.with_columns([pl.Series(k, v, dtype=pl.Float32) for k, v in ff.items()])
    numeric_cols = [c for c in numeric_cols if c not in DROP_FEATURES] + list(FRAME_FEATURES)

    # Targets: raw (d_lat, d_lon) residual -> (along, cross) in the frame of the EKF's
    # predicted course at the horizon. Computed on RAW (un-normalized) values, and in km.
    along_m, cross_m = latlon_to_along_cross_m(
        full[LAT_COL].to_numpy().astype(np.float64),
        full[LON_COL].to_numpy().astype(np.float64),
        full[PRED_LAT_COL].to_numpy().astype(np.float64),
        full[PRED_COG_COL].to_numpy().astype(np.float64),
    )

    # Convert the m to km
    full = full.with_columns(
        pl.Series(ALONG_KM_COL, along_m / 1000.0, dtype=pl.Float64),
        pl.Series(CROSS_KM_COL, cross_m / 1000.0, dtype=pl.Float64),
    )

    return full, numeric_cols, fairway_freq_map


def build_sequence_corpus(
    lf: pl.LazyFrame,
    fairway_freq_map: Optional[Dict[str, float]] = None,
    norm_mean: Optional[np.ndarray] = None,
    norm_std: Optional[np.ndarray] = None,
    y_mean: Optional[np.ndarray] = None,
    y_std: Optional[np.ndarray] = None,
) -> Tuple[SequenceCorpus, Dict[str, float]]:
    """
    Fit-on-train / transform-elsewhere entry point. For val/test pass the
    TRAIN corpus's `norm_mean/norm_std/y_mean/y_std` and the train freq map.
    """
    full, feature_cols, fairway_freq_map = _materialize_groups(lf, fairway_freq_map)

    Xs, ys, tss, lens = [], [], [], []
    for _, g in full.group_by([VESSEL_COL, MIN_AHEAD_COL], maintain_order=True):
        g = g.sort(TS_COL)
        Xs.append(g.select(feature_cols).to_numpy().astype(np.float32))
        ys.append(g.select([ALONG_KM_COL, CROSS_KM_COL]).to_numpy().astype(np.float32))
        tss.append(g[TS_COL].to_numpy())
        lens.append(len(g))
    if not Xs:
        raise ValueError("No rows left after filtering -- nothing to build sequences from.")

    del full

    X_all = np.concatenate(Xs, axis=0); del Xs
    y_all = np.concatenate(ys, axis=0); del ys

    # For train, all the mean and std is None at first
    if norm_mean is None or norm_std is None:
        norm_mean = X_all.mean(axis=0)
        norm_std  = X_all.std(axis=0)
        # Floor must be tiny: features such as ROT (rad/min) or angular accel
        # legitimately have std << 1e-3; an absolute 1e-3 floor would set their
        # scale to 1.0 and effectively feed the network near-constant channels.
        norm_std[norm_std < 1e-8] = 1.0
    if y_mean is None or y_std is None:
        # Centre at ZERO, not the sample mean. The residual is zero-median and
        # heavy-tailed: on the val set the train-mean offset (0.3277 km) was WORSE than
        # no correction (0.2963 km) while the median offset equalled it. With a zero
        # centre, "network output 0" == "no correction" == the raw EKF, so untrained
        # or heavily-regularized outputs shrink toward the EKF instead of toward a
        # tail-inflated bias.
        y_mean = np.zeros(2, dtype=np.float32)
        y_std  = y_all.std(axis=0)
        y_std[y_std < 1e-9] = 1.0

    X_all = (X_all - norm_mean) / norm_std
    np.clip(X_all, -10.0, 10.0, out=X_all)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32, copy=False)

    offsets = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    per_group = [
        {"X": X_all[o:o + n], "y": y_all[o:o + n], "ts": ts}       # views, no copies
        for o, n, ts in zip(offsets, lens, tss)
    ]

    corpus = SequenceCorpus(
        feature_cols=feature_cols,
        per_group=per_group,
        norm_mean=np.asarray(norm_mean, dtype=np.float32),
        norm_std=np.asarray(norm_std, dtype=np.float32),
        y_mean=np.asarray(y_mean, dtype=np.float32),
        y_std=np.asarray(y_std, dtype=np.float32),
        X_all=X_all, y_all=y_all, group_offsets=offsets,
    )
    return corpus, fairway_freq_map


# --------------------------------------------------------------------------
# 3. Window index + batch gatherer + loader
# --------------------------------------------------------------------------

def _window_starts(
    corpus:  SequenceCorpus,
    seq_len: int,
    stride:  int,
    max_gap_minutes: float,
) -> np.ndarray:
    """
    GLOBAL row index (into corpus.X_all) of every window start whose internal ping
    gaps are all <= max_gap.
    """
    out: List[np.ndarray] = []

    max_gap = np.timedelta64(int(max_gap_minutes * 60), "s")
    for g, off in zip(corpus.per_group, corpus.group_offsets):
        T = g["X"].shape[0]
        if T < seq_len:
            continue
        bad = np.concatenate([[0], np.cumsum((np.diff(g["ts"]) > max_gap).astype(np.int64))])
        starts = np.arange(0, T - seq_len + 1, stride)
        # window [s, s+L) has L-1 internal gaps: diff indices s .. s+L-2
        ok = (bad[starts + seq_len - 1] - bad[starts]) == 0
        out.append(starts[ok] + off)
    
    return np.concatenate(out).astype(np.int64) if out else np.zeros(0, dtype=np.int64)


class VesselSequenceDataset:
    """
    Window table over one corpus. `gather(idx)` returns a whole batch at once:
    (X: (B, C, L), y: (B, 2, L) [along_km, cross_km]).
    """

    def __init__(self, corpus: SequenceCorpus, seq_len: int, stride: int = 1,
                 max_gap_minutes: float = constants.MAX_GAP_MINUTES):
        self.corpus = corpus
        self.seq_len = seq_len
        self.max_gap_minutes = max_gap_minutes
        self._arange = np.arange(seq_len, dtype=np.int64)
        self.starts = _window_starts(corpus, seq_len, stride, max_gap_minutes)
        if len(self.starts) == 0:
            raise ValueError(
                f"No windows of length {seq_len} survived gap filtering -- "
                "lower seq_len, raise max_gap_minutes, or check data density."
            )

    def __len__(self) -> int:
        return len(self.starts)

    def gather(self, idx: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = self.starts[idx][:, None] + self._arange[None, :]             # (B, L)
        X = np.ascontiguousarray(self.corpus.X_all[rows].transpose(0, 2, 1))  # (B, C, L)
        y = np.ascontiguousarray(self.corpus.y_all[rows].transpose(0, 2, 1))  # (B, 2, L)
        return torch.from_numpy(X), torch.from_numpy(y)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X, y = self.gather(np.asarray([i]))
        return X[0], y[0]

    @property
    def num_channels(self) -> int:
        return len(self.corpus.feature_cols)


def set_window_stride(ds: VesselSequenceDataset, stride: int) -> None:
    """
    Rebuild a dataset's window index with a new stride (loaders pick it up next epoch).
    """
    starts = _window_starts(ds.corpus, ds.seq_len, stride, ds.max_gap_minutes)
    if len(starts) == 0:
        raise ValueError(f"No windows left at stride={stride}")
    ds.starts = starts


def _prefetch(batches, depth: int, pin: bool = False):
    """
    Run the (numpy-heavy) batch generator in a background thread so the GPU never waits on the
    fancy-index gather + transpose. Order is preserved; exceptions propagate; abandoning the
    iterator early (Optuna prune, exception) stops the worker.
    """
    q: "queue.Queue" = queue.Queue(maxsize=depth)
    END, stop = object(), threading.Event()

    def _put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for b in batches:
                if pin:
                    b = tuple(t.pin_memory() for t in b)
                if not _put(b):
                    return
            _put(END)
        except BaseException as e:  # noqa: BLE001
            _put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            item = q.get()
            if item is END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


class WindowLoader:
    """
    Minimal, fast replacement for torch DataLoader over an in-RAM window table
    (single process: no worker spawn/pickling -- which on Windows copies the whole corpus).

    samples_per_epoch: if set, each epoch draws that many windows at random (without
    replacement) from the full table. This decouples the window STRIDE (data density)
    from the epoch cost, so an "epoch" can be short during the architecture search.
    """
    def __init__(self, ds: VesselSequenceDataset, batch_size: int, shuffle: bool,
                 drop_last: bool = False, samples_per_epoch: Optional[int] = None, seed: int = 0,
                 prefetch: int = 0):
        self.prefetch = int(prefetch)   # >0: build batches in a background thread, this many ahead
        self.ds, self.batch_size, self.shuffle = ds, int(batch_size), shuffle
        self.drop_last, self.samples_per_epoch = drop_last, samples_per_epoch
        self._rng = np.random.default_rng(seed)

    def _n(self) -> int:
        n = len(self.ds)
        return min(n, int(self.samples_per_epoch)) if self.samples_per_epoch else n

    def __len__(self) -> int:
        n, b = self._n(), self.batch_size
        return n // b if self.drop_last else -(-n // b)

    def _batches(self):
        n = self._n()
        order = self._rng.permutation(len(self.ds))[:n] if self.shuffle else np.arange(n)
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            yield self.ds.gather(idx)

    def __iter__(self):
        if self.prefetch > 0:
            return _prefetch(self._batches(), self.prefetch, pin=torch.cuda.is_available())
        return self._batches()


# --------------------------------------------------------------------------
# 4. Build train/val/test loaders straight from disk
# --------------------------------------------------------------------------

@dataclass
class TCNDataBundle:
    train_loader: WindowLoader
    val_loader: WindowLoader
    train_ds:   VesselSequenceDataset
    val_ds:     VesselSequenceDataset
    freq_map:   Dict[str, float]
    seq_len:    int
    test_loader: Optional[WindowLoader] = None
    test_ds:    Optional[VesselSequenceDataset] = None

    @property
    def corpus(self) -> SequenceCorpus:
        return self.train_ds.corpus


def make_dataloaders_from_frames(
    merged: pl.LazyFrame,
    seq_len: int = 32,
    stride: int = 4,
    batch_size: int = 128,
    train_ratio: float = 0.8,
    num_workers: int = 0,       # ignored (single-process loader); kept for compatibility
    val_stride: Optional[int] = None,
    samples_per_epoch: Optional[int] = None,
    test_frac: float = 0.0,
    seed: int = 0,
    train_seq_len: Optional[int] = None,
    prefetch: int = 4,
) -> TCNDataBundle:
    """
    Split by vessel, fit stats on train, build loaders. (No disk I/O here.)

    test_frac: fraction of the non-train VESSELS held out as a TEST set that model
    selection never sees (deterministic hash split). With test_frac=0 there is only
    train/val, and the reported val_km is optimistically biased by the search that
    picked the winner on it.
    """
    train_lf, val_lf = split_by_vessel_balanced_polars(merged, train_ratio=train_ratio)

    test_lf = None
    # Check if want to split some data out for test from val
    if test_frac > 0:
        bucket = (pl.col(VESSEL_COL).cast(pl.String).hash(seed=12345) % 1000)
        cut = int(round(test_frac * 1000))
        test_lf = val_lf.filter(bucket < cut)
        val_lf  = val_lf.filter(bucket >= cut)

    # Build sequence corpus from train
    train_corpus, freq_map = build_sequence_corpus(train_lf)
    stats = dict(
        fairway_freq_map=freq_map,
        norm_mean=train_corpus.norm_mean, norm_std=train_corpus.norm_std,
        y_mean=train_corpus.y_mean, y_std=train_corpus.y_std,
    )
    # Build sequence corpus from val using stats from the train corpus
    val_corpus, _ = build_sequence_corpus(val_lf, **stats)

    # Train windows may be LONGER than the deployed window (seq_len): a causal TCN's last
    # `receptive_field-1` steps see full context, so a longer window yields many more
    # fully-informed supervised steps per window. Val/test stay at seq_len = what serving feeds.
    train_ds = VesselSequenceDataset(train_corpus, seq_len=train_seq_len or seq_len, stride=stride)
    # The deployed metric uses only the LAST timestep of each window, so a
    # non-overlapping val stride would score just 1 ping in seq_len. Overlap them.
    val_stride = val_stride or max(1, seq_len // 8)
    val_ds = VesselSequenceDataset(val_corpus, seq_len=seq_len, stride=val_stride)

    if len(train_ds) < batch_size:
        raise ValueError(
            f"Only {len(train_ds)} train windows but batch_size={batch_size} with "
            "drop_last=True would yield zero batches. Lower batch_size/stride/seq_len."
        )

    train_loader = WindowLoader(train_ds, batch_size, shuffle=True, drop_last=True,
                                samples_per_epoch=samples_per_epoch, seed=seed, prefetch=prefetch)
    val_loader = WindowLoader(val_ds, max(batch_size, 1024), shuffle=False, prefetch=prefetch)

    test_ds = test_loader = None
    if test_lf is not None:
        test_corpus, _  = build_sequence_corpus(test_lf, **stats)
        test_ds         = VesselSequenceDataset(test_corpus, seq_len=seq_len, stride=val_stride)
        test_loader     = WindowLoader(test_ds, max(batch_size, 1024), shuffle=False, prefetch=prefetch)
    
    logger.info(
        f"TCN corpora ready: train windows={len(train_ds)}, val windows={len(val_ds)}"
        + (f", test windows={len(test_ds)}" if test_ds is not None else "")
        + f", channels={train_ds.num_channels}, seq_len={seq_len}"
    )

    return TCNDataBundle(train_loader, val_loader, train_ds, val_ds, freq_map, seq_len,
                         test_loader, test_ds)


def make_dataloaders(
    ground_truth_path: str,
    features_path: Optional[str] = None,
    features_table: Optional[str] = None,
    **kwargs,
) -> TCNDataBundle:
    logger.info("Loading ground truth + features for TCN sequence corpus...")
    ground_truth    = load_ground_truth_folder_polars(ground_truth_path)
    features        = load_engineered_features_polars(features_path, features_table)
    merged          = merge_ground_truth_with_features_polars(ground_truth, features)
    merged          = merged.collect(streaming=True).lazy()
    return make_dataloaders_from_frames(merged, **kwargs)
