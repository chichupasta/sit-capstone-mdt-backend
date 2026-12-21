#!/usr/bin/env python3
"""
tcn_predict_and_report.py

TCN counterpart of xgboost_predict_and_report.py: scores EKF-only vs EKF+TCN against ground
truth with the same `metrics` module (same report schema) -- running the TCN on RAW AIS PINGS
exactly as the server would, i.e. "as if live".

What changed vs. the earlier version (and why)
  * TCN inputs are no longer read from the stored engineered-feature table. Every input is
    rebuilt from raw pings by `tcn_live_features` -- the same module the server calls -- so the
    report measures the deployed pipeline, including any train/serve skew. The stored table
    is only used (via the ground-truth parquet) for the ACTUAL future position each origin is
    scored against. Needs a PostGIS connection for fairway/traffic lookups (DB_* env vars).
  * `--mode live` (default) replays the production path once per origin on ONLY the pings the
    server would have: the trailing `history_rows` pings, trimmed at the last gap. It calls
    `tcn_live_features.build_live_features` + `hybrid_ekf_tcn.run_hybrid_ekf_tcn` -- the same
    functions the server endpoint uses -- so replay and production cannot drift apart. It is
    exact but costs roughly seq_len x horizons EKF forecasts per origin; use --origin-stride.
  * `--mode batch` builds the features ONCE per vessel (one EKF walk, one DB round-trip) and
    slices a trailing window per origin: fast enough for every origin. It differs from live
    only in the EKF's starting history (it has been filtering since the vessel's first ping).
  * Origins where the TCN cannot run (too little history, a gap inside the window, ...) fall
    back to plain EKF and are flagged `tcn_applied=False`; the report covers all scored
    origins (deployment behaviour) and `applied_only` covers just the corrected ones.
  * Walk constants (warm-up, gap reset) are imported from tcn_live_features, not redefined.

Usage:
    python tcn_predict_and_report.py \\
        --ground-truth data/ground_truth.parquet \\
        --raw-ais data/raw_ais.parquet \\
        --checkpoint models/tcn.pt \\
        --report-out reports/tcn_ekf_report.json \\
        --output-csv predictions/tcn_ekf_comparison.csv \\
        --mode live --origin-stride 10
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import polars as pl
import torch

from app.projects.vessel_prediction import constants
from app.projects.vessel_prediction.ml import metrics
from app.projects.vessel_prediction.ml.gating import GatingParams
from app.projects.vessel_prediction.ml.hybrid_ekf_tcn import _prepare_horizon_frame, _standardize_frame, finalize_tcn_correction, run_hybrid_ekf_tcn
from app.projects.vessel_prediction.ml.tcn_checkpoint import LoadedTCN, load_tcn_checkpoint
from app.projects.vessel_prediction.ml.tcn_dataset import MIN_AHEAD_COL, TS_COL, VESSEL_COL
from app.projects.vessel_prediction.ml.tcn_live_features import (
    DEFAULT_GAP_RESET_S,
    DEFAULT_WARMUP_STEPS,
    build_live_features,
    clean_pings,
    connect_cursor_from_env,
    fetch_fairway_traffic,
    min_history_rows,
    segment_start_positions,
)
from app.projects.vessel_prediction.ml.xgboost_residual_model import load_ground_truth_folder_polars

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

A, G = constants.AIS, constants.GROUND_TRUTH

LOG_EVERY               = 25
MIN_ELIGIBLE_PINGS      = 100
INFER_BATCH             = 2048

DEFAULT_LIVE_STRIDE     = 10    # live mode costs ~seq_len x horizons EKF forecasts per origin
DEFAULT_BATCH_STRIDE    = 1

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _naive_ns(values) -> np.ndarray:
    """
    Timestamps -> tz-naive datetime64[ns] ndarray (tz-aware inputs are converted to UTC).
    """
    s = pd.to_datetime(pd.Series(values))
    if s.dt.tz is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.to_numpy("datetime64[ns]")


def _match_nearest(ts_sorted: np.ndarray, targets: np.ndarray, tol_s: float):
    """
    Vectorised nearest-timestamp lookup. Returns (row index, within-tolerance mask).
    """
    n           = len(ts_sorted)
    pos         = np.searchsorted(ts_sorted, targets)
    lo, hi      = np.clip(pos - 1, 0, n - 1), np.clip(pos, 0, n - 1)
    d_lo, d_hi  = np.abs(ts_sorted[lo] - targets), np.abs(ts_sorted[hi] - targets)
    idx         = np.where(d_hi < d_lo, hi, lo)
    ok          = np.minimum(d_lo, d_hi) <= np.timedelta64(int(tol_s * 1000), "ms")
    return idx, ok


def _window_checks(f_ns: np.ndarray, idx: np.ndarray, seq_len: int):
    """For windows ending at rows `idx` of a time-sorted frame: (enough history, no gap inside)
    -- training rejects windows spanning a data outage and so does the live path."""
    max_gap = np.timedelta64(int(constants.MAX_GAP_MINUTES * 60), "s")
    bad     = np.concatenate([[0], np.cumsum((np.diff(f_ns) > max_gap).astype(np.int64))])
    start   = idx - (seq_len - 1)
    enough  = start >= 0
    no_gap  = np.zeros(len(idx), dtype=bool)
    no_gap[enough] = (bad[idx[enough]] - bad[start[enough]]) == 0
    return enough, no_gap


def _tcn_last_step_km(X: np.ndarray, rows: np.ndarray, loaded: LoadedTCN) -> np.ndarray:
    """
    X: (T, C) standardized. rows: (B,) index of each window's LAST row.
    Returns (B, 2) [along_km, cross_km] -- the causal last-timestep output of each window.
    """
    L       = loaded.seq_len
    offs    = np.arange(-L + 1, 1)
    out     = []
    with torch.no_grad():
        for i in range(0, len(rows), INFER_BATCH):
            r   = rows[i:i + INFER_BATCH][:, None] + offs[None, :]                  # (b, L)
            xb  = torch.from_numpy(np.ascontiguousarray(X[r].transpose(0, 2, 1)))   # (b, C, L)
            y   = loaded.model(xb.to(loaded.device))[:, :, -1].cpu().numpy()        # (b, 2)
            out.append(y)
    y = np.concatenate(out, axis=0) if out else np.zeros((0, 2), dtype=np.float32)
    return y * loaded.y_std[None, :] + loaded.y_mean[None, :]                       # km


def _skip_bucket(reason: Optional[str]) -> str:
    """Collapse the production path's free-text skip reasons into report-friendly buckets."""
    r = (reason or "").lower()
    if "need >=" in r:
        return "too_little_history"
    if "gap >" in r:
        return "gap_in_window"
    if "stale" in r or "misaligned" in r:
        return "stale_or_misaligned_features"
    # return "other"
    # Keep the text of unrecognised reasons (truncated) so the report shows WHY the TCN was skipped,
    # e.g. "other: KeyError: 'speed_ms'" instead of an opaque "other".
    return f"other: {(reason or 'no reason given').strip()[:160]}"


def _empty_diag() -> Dict[str, Any]:
    return {"n_origins": 0, "n_applied": 0, "n_fallback": 0, "skip_reasons": {}, "gating_flag_counts": {},
            "raw_km_sum": 0.0, "applied_km_sum": 0.0, "max_raw_correction_km": 0.0}


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:                       # older polars
        return lf.collect(streaming=True)


def profile_one_vessel(**report_kwargs) -> None:
    """
    from tcn_speedups import profile_one_vessel
    profile_one_vessel(ground_truth_path=..., raw_ais_path=..., checkpoint_path=..., report_out="x.json",
                       max_vessels=3, max_origins_per_vessel=15, origin_stride=10, mode="live")

    What to look for in the output (sorted by cumulative time):
      predict_future            ~96 calls / origin  (32 tail origins x 3 horizons)   -> piece 1 + 2
      copy.deepcopy             ~52 calls / origin                                   -> piece 1
      ekf.update / ekf.predict  ~57 per origin from _walk_ekf_origins; if you see ~114
                                per origin, run_hybrid_ekf_tcn is re-filtering the same trail
                                a second time                                        -> see NOTE A
      compute_rot_consistency   ~110 / origin (per step + per origin)                -> pandas slicing overhead
    """
    import cProfile, pstats
    pr = cProfile.Profile()
    pr.enable()
    generate_tcn_prediction_report(**report_kwargs)
    pr.disable()
    st = pstats.Stats(pr)
    st.sort_stats("cumulative").print_stats(35)
    st.sort_stats("tottime").print_stats(20)


# --------------------------------------------------------------------------
# ground truth (the only thing still read from the stored tables)
# --------------------------------------------------------------------------

def load_ground_truth_by_vessel(path: str, minutes_ahead: Sequence[int]) -> Dict[str, pd.DataFrame]:
    """Per-vessel (origin timestamp, horizon) -> ACTUAL position. Features are NOT read from here."""
    lf = load_ground_truth_folder_polars(path)
    try:
        names = lf.collect_schema().names()
    except AttributeError:
        names = lf.columns
    wanted = [VESSEL_COL, TS_COL, MIN_AHEAD_COL, G.ACTUAL_LAT, G.ACTUAL_LON, G.RESIDUAL_LAT, G.RESIDUAL_LON]
    gt = _collect(
        lf.select([c for c in wanted if c in names])
          .filter(pl.col(MIN_AHEAD_COL).is_in(list(minutes_ahead)))
          .with_columns(pl.col(VESSEL_COL).cast(pl.String))
    )
    return {str(k[0] if isinstance(k, tuple) else k): g.to_pandas()
            for k, g in gt.partition_by(VESSEL_COL, as_dict=True).items()}

def load_ground_truth_by_vessel_fast(path: str, minutes_ahead: Sequence[int], max_vessels: Optional[int] = None):
    """
    Same output as load_ground_truth_by_vessel, but first reads ONE column (cheap on parquet) to
    pick the vessels, then collects the wide table filtered to them. Paste into
    tcn_predict_and_report.py next to the original, and call it with max_vessels.
    """
    import polars as pl
    lf = load_ground_truth_folder_polars(path)
    try:
        names = lf.collect_schema().names()
    except AttributeError:
        names = lf.columns

    base = lf.filter(pl.col(MIN_AHEAD_COL).is_in(list(minutes_ahead))).with_columns(pl.col(VESSEL_COL).cast(pl.String))
    if max_vessels is not None:
        # NOTE: "first N in file order". The original took the first N groups of a streaming
        # collect, whose order is not guaranteed -- so the vessel set can differ from older runs.
        # Sort here if you need a reproducible set:  .unique().sort(VESSEL_COL).head(max_vessels)
        keep = _collect(base.select(VESSEL_COL).unique(maintain_order=True)).head(max_vessels)[VESSEL_COL].to_list()
        base = base.filter(pl.col(VESSEL_COL).is_in(keep))

    wanted = [VESSEL_COL, TS_COL, MIN_AHEAD_COL, G.ACTUAL_LAT, G.ACTUAL_LON, G.RESIDUAL_LAT, G.RESIDUAL_LON]
    gt = _collect(base.select([c for c in wanted if c in names]))
    return {str(k[0] if isinstance(k, tuple) else k): g.to_pandas()
            for k, g in gt.partition_by(VESSEL_COL, as_dict=True).items()}


def _gt_lookup(gt_tbl: pd.DataFrame, m: int, ping_ns: np.ndarray, tol_s: float) -> Optional[Dict[str, np.ndarray]]:
    """Ground truth for horizon m at EVERY ping timestamp (arrays of len(ping_ns); `near` = matched)."""
    sub = gt_tbl[gt_tbl[MIN_AHEAD_COL] == m].copy()
    if sub.empty:
        return None
    sub[TS_COL] = pd.to_datetime(sub[TS_COL])
    sub = sub.sort_values(TS_COL)
    idx, near = _match_nearest(_naive_ns(sub[TS_COL]), ping_ns, tol_s)
    col = lambda c: (sub[c].to_numpy(dtype=float)[idx] if c in sub.columns  # noqa: E731
                     else np.full(len(ping_ns), np.nan))
    return {"near": near, "actual_lat": col(G.ACTUAL_LAT), "actual_lon": col(G.ACTUAL_LON),
            "residual_lat_gt": col(G.RESIDUAL_LAT), "residual_lon_gt": col(G.RESIDUAL_LON)}


def _select_origins(
    ais: pd.DataFrame, gt_tbl: pd.DataFrame, minutes_ahead: Sequence[int], tol_s: float,
    stride: int, max_origins: Optional[int],
):
    """
    Positions in the cleaned pings to evaluate: has a future to score against, has a ground-truth
    row (the GT table was built with the same EKF warm-up/reset exclusions), every `stride`-th.
    Returns (positions, {minutes: gt arrays over all pings}).
    """
    ts      = ais[A.TIMESTAMP_COL]
    ping_ns = _naive_ns(ts)

    has_future = (ts <= ts.max() - pd.Timedelta(minutes=max(minutes_ahead))).to_numpy()
    gtm: Dict[int, Dict[str, np.ndarray]] = {}
    any_gt = np.zeros(len(ais), dtype=bool)
    for m in minutes_ahead:
        g = _gt_lookup(gt_tbl, m, ping_ns, tol_s)
        if g is not None:
            gtm[m] = g
            any_gt |= g["near"]
    positions = np.flatnonzero(has_future & any_gt)[::max(1, stride)]
    if max_origins is not None:
        positions = positions[:max_origins]
    return positions, gtm


def _gt_at(gtm: Dict[int, Dict[str, np.ndarray]], m: int, pos: int) -> Optional[Dict[str, float]]:
    g = gtm.get(m)
    if g is None or not g["near"][pos]:
        return None
    return {k: float(v[pos]) for k, v in g.items() if k != "near"}


# --------------------------------------------------------------------------
# scoring one (origin, horizon) -- shared by both modes
# --------------------------------------------------------------------------

def _record(
    rows: List[Dict[str, Any]], nan_sources: Dict[str, int], d_h: Dict[str, Any], d_all: Dict[str, Any], *,
    key, m: int, ts, oi: int, gt: Optional[Dict[str, float]],
    ekf_ll: tuple, tcn_ll: tuple, applied: bool, skip: Optional[str],
    raw_km: float, along_m: float, cross_m: float, flags: Dict[str, Any], unc: float, feats: Dict[str, float],
) -> None:
    if gt is None:
        nan_sources["gt_match_missing"] += 1
        d_h["n_origins"] += 1; d_all["n_origins"] += 1
        return
    a_lat, a_lon = gt["actual_lat"], gt["actual_lon"]
    if np.isnan(a_lat) or np.isnan(a_lon):
        nan_sources["gt_lat_lon_nan"] += 1
        return
    ekf_lat, ekf_lon = ekf_ll
    if pd.isna(ekf_lat) or pd.isna(ekf_lon):
        nan_sources["ekf_lat_lon_nan"] += 1
        return

    d_h["n_origins"] += 1; d_all["n_origins"] += 1
    if applied:
        for dd in (d_h, d_all):
            dd["n_applied"] += 1
            dd["raw_km_sum"] += raw_km
            dd["applied_km_sum"] += float(np.hypot(along_m, cross_m)) / 1000.0
            dd["max_raw_correction_km"] = max(dd["max_raw_correction_km"], raw_km)
            for k, v in flags.items():
                dd["gating_flag_counts"][k] = dd["gating_flag_counts"].get(k, 0) + int(bool(v))
    else:
        for dd in (d_h, d_all):
            dd["n_fallback"] += 1
            dd["skip_reasons"][skip] = dd["skip_reasons"].get(skip, 0) + 1

    tcn_lat, tcn_lon = tcn_ll
    if np.isnan(tcn_lat) or np.isnan(tcn_lon):
        nan_sources["tcn_lat_lon_nan"] += 1
        return

    rows.append({
        "vessel_key": key, "minutes_ahead": m, "origin_timestamp": ts, "origin_index": oi,
        "actual_lat": a_lat, "actual_lon": a_lon,
        "ekf_lat": ekf_lat, "ekf_lon": ekf_lon,
        # `xgb_*` names are what metrics.add_replay_errors / replay_report consume;
        # tcn_* are identical aliases for readability in the CSV.
        "xgb_lat": tcn_lat, "xgb_lon": tcn_lon, "tcn_lat": tcn_lat, "tcn_lon": tcn_lon,
        "tcn_applied": bool(applied),
        "tcn_skip_reason": None if applied else skip,
        "tcn_raw_correction_km": raw_km,
        "tcn_correction_along_m": along_m, "tcn_correction_cross_m": cross_m,
        "uncertainty_km": unc,
        "residual_lat_gt": gt["residual_lat_gt"], "residual_lon_gt": gt["residual_lon_gt"],
        **feats,
    })


_FEATS = (("rot", constants.POSTGRESQL.ROT_COL), ("ang_accel", constants.POSTGRESQL.ANG_ACCEL_COL),
          ("vel_x", constants.POSTGRESQL.VEL_X_COL), ("vel_y", constants.POSTGRESQL.VEL_Y_COL),
          ("accel", constants.POSTGRESQL.ACCEL_COL))


def _feats_from_row(row: Optional[pd.Series]) -> Dict[str, float]:
    return {k: (float(row[c]) if row is not None and c in row.index else np.nan) for k, c in _FEATS}


# --------------------------------------------------------------------------
# mode "live": the production path, once per origin, on only the pings the server would have
# --------------------------------------------------------------------------

def replay_vessel_live(
    key, ais: pd.DataFrame, traffic: Dict[str, np.ndarray], gt_tbl: pd.DataFrame, loaded: LoadedTCN,
    minutes_ahead: Sequence[int], gating_params: Optional[Any], max_correction_km: Optional[float],
    warmup_steps: int, gap_reset_seconds: float, time_match_tolerance_s: float,
    origin_stride: int, max_origins: Optional[int], history_rows: int,
    nan_sources: Dict[str, int], diag: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    positions, gtm = _select_origins(ais, gt_tbl, minutes_ahead, time_match_tolerance_s, origin_stride, max_origins)
    if len(positions) == 0:
        return []
    seg_start = segment_start_positions(ais[A.TIMESTAMP_COL], gap_reset_seconds)
    ts_all    = ais[A.TIMESTAMP_COL]
    rows: List[Dict[str, Any]] = []

    for oi, pos in enumerate(positions):
        # exactly what the server hands the pipeline: trailing history, trimmed at the last gap
        lo      = max(int(pos) - history_rows + 1, int(seg_start[pos]))
        trail   = ais.iloc[lo:pos + 1]

        try:
            lf  = build_live_features(
                None, trail, minutes_ahead, loaded, warmup_steps=warmup_steps,
                gap_reset_seconds=gap_reset_seconds, traffic={k: v[lo:pos + 1] for k, v in traffic.items()},
                assume_clean=True,
            )
            res = run_hybrid_ekf_tcn(
                trail, lf.feature_df, loaded, predict_minutes=list(minutes_ahead), include_curve=False,
                gating_params=gating_params, max_correction_km=max_correction_km,
            )
        except Exception as e:
            logger.warning("Vessel %s origin %s: live pipeline failed: %s", key, ts_all.iloc[pos], e)
            nan_sources["live_pipeline_error"] += 1
            nan_sources.setdefault("first_error", f"{type(e).__name__}: {e}")
            continue

        for m, e in zip(minutes_ahead, res["predictions"]):
            fh = lf.feature_df[lf.feature_df[MIN_AHEAD_COL] == m]
            last = fh.iloc[-1] if len(fh) and pd.Timestamp(fh[TS_COL].iloc[-1]) == pd.Timestamp(ts_all.iloc[pos]) else None
            applied = bool(e.get("tcn_correction_applied"))
            _record(
                rows, nan_sources, diag[str(m)], diag["overall"], key=key, m=m, ts=ts_all.iloc[pos], oi=oi,
                gt=_gt_at(gtm, m, pos),
                ekf_ll=(e["baseline_lat"], e["baseline_lon"]), tcn_ll=(e[A.LAT_COL], e[A.LON_COL]),
                applied=applied, skip=None if applied else _skip_bucket(e.get("tcn_skip_reason")),
                raw_km=e.get("tcn_raw_correction_km", np.nan),
                along_m=e.get("tcn_correction_along_m", np.nan), cross_m=e.get("tcn_correction_cross_m", np.nan),
                flags=e.get("tcn_gating_flags") or {}, unc=e.get("uncertainty_km", np.nan),
                feats=_feats_from_row(last),
            )

    return rows


# --------------------------------------------------------------------------
# mode "batch": one EKF walk + one feature build per vessel, window sliced per origin
# --------------------------------------------------------------------------

def replay_vessel_batch(
    key, ais: pd.DataFrame, traffic: Dict[str, np.ndarray], gt_tbl: pd.DataFrame, loaded: LoadedTCN,
    minutes_ahead: Sequence[int], gp: Optional[GatingParams], max_correction_km: Optional[float],
    warmup_steps: int, gap_reset_seconds: float, time_match_tolerance_s: float,
    origin_stride: int, max_origins: Optional[int],
    nan_sources: Dict[str, int], diag: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    lf = build_live_features(
        None, ais, minutes_ahead, loaded, warmup_steps=warmup_steps, gap_reset_seconds=gap_reset_seconds,
        n_ekf_origins="all", traffic=traffic, assume_clean=True,
    )
    positions, gtm = _select_origins(ais, gt_tbl, minutes_ahead, time_match_tolerance_s, origin_stride, max_origins)
    have = set(lf.origin_pos)                       # post-warm-up pings (the only ones with EKF forecasts)
    positions = np.array([p for p in positions if int(p) in have], dtype=int)
    if len(positions) == 0:
        return []

    ts_all    = ais[A.TIMESTAMP_COL]
    origin_ns = _naive_ns(ts_all.iloc[positions])
    rows: List[Dict[str, Any]] = []

    for m in minutes_ahead:
        d_h, d_all = diag[str(m)], diag["overall"]
        sub = lf.feature_df[lf.feature_df[MIN_AHEAD_COL] == m]

        # one batched TCN call for this (vessel, horizon)
        skip = np.full(len(positions), "no_feature_rows", dtype=object)
        frame = None
        if len(sub) > 0:
            try:
                frame = _prepare_horizon_frame(sub, m, loaded)       # full history, training null policy
            except ValueError as e:
                skip[:] = "too_little_history"
                logger.info("Vessel %s +%dmin: %s", key, m, e)

        corr_km = np.full((len(positions), 2), np.nan)
        idx = near = None
        if frame is not None:
            f_ns = _naive_ns(frame[TS_COL])
            X    = _standardize_frame(frame, loaded)                 # (T, C), per-row => window-cut safe
            idx, near = _match_nearest(f_ns, origin_ns, time_match_tolerance_s)

            enough, no_gap = _window_checks(f_ns, idx, loaded.seq_len)
            ok = near & enough & no_gap
            skip[~near] = "no_feature_row_at_origin"
            skip[near & ~enough] = "too_little_history"
            skip[near & enough & ~no_gap] = "gap_in_window"
            if ok.any():
                corr_km[ok] = _tcn_last_step_km(X, idx[ok], loaded)

        for oi, pos in enumerate(positions):
            baseline = lf.ekf_preds[int(pos)][m]
            row = frame.iloc[int(idx[oi])] if (frame is not None and near[oi]) else None
            feats = _feats_from_row(row)

            applied = not np.isnan(corr_km[oi, 0])
            fin = None

            if applied:
                try:
                    fin = finalize_tcn_correction(
                        corr_km[oi, 0], corr_km[oi, 1], baseline, m,
                        vel_x=np.nan_to_num(feats["vel_x"]), vel_y=np.nan_to_num(feats["vel_y"]),
                        gating_params=gp, max_correction_km=max_correction_km,
                    )
                except Exception as e:                       # keep the EKF prediction, like the XGB report
                    logger.warning("Vessel %s +%dmin @ %s: TCN correction failed: %s", key, m, ts_all.iloc[pos], e)
                    applied, skip[oi] = False, "correction_error"

            ekf_ll = (baseline.get(constants.EKF.LAT, np.nan), baseline.get(constants.EKF.LON, np.nan))
            _record(
                rows, nan_sources, d_h, d_all, key=key, m=m, ts=ts_all.iloc[pos], oi=oi, gt=_gt_at(gtm, m, int(pos)),
                ekf_ll=ekf_ll, tcn_ll=(fin["lat"], fin["lon"]) if applied else ekf_ll,
                applied=applied, skip=None if applied else skip[oi],
                raw_km=fin["raw_km"] if applied else np.nan,
                along_m=fin["along_m"] if applied else np.nan, cross_m=fin["cross_m"] if applied else np.nan,
                flags=fin["flags"] if applied else {}, unc=baseline.get(constants.EKF.UNCERTAINTY_KM, np.nan),
                feats=feats,
            )

    return rows


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def generate_tcn_prediction_report(
    ground_truth_path:  str,
    raw_ais_path:       str,
    checkpoint_path:    str,
    report_out:         str,
    output_csv:     Optional[str] = None,
    log_file:       Optional[str] = None,
    minutes_ahead:  Sequence[int] = (5, 10, 15),
    max_vessels:    Optional[int] = None,
    max_origins_per_vessel: Optional[int] = None,
    mode:               str = "live",                # "live" (production path per origin) | "batch"
    origin_stride:      Optional[int] = None,        # default: 10 for live, 1 for batch
    history_rows:       Optional[int] = None,        # live: pings the server fetches; default min_history_rows
    warmup_steps:       int = DEFAULT_WARMUP_STEPS,
    gap_reset_seconds:  float = DEFAULT_GAP_RESET_S,
    gating_params:      Optional[Any] = None,   # dict / GatingParams; None = ungated raw TCN output
    max_correction_km:  Optional[float] = None,
    time_match_tolerance_s: float = 5.0,
    device:             Optional[str] = None,
    cursor_factory:     Optional[Callable[[], Any]] = None,   # context manager -> (conn, cur); default: DB_* env
    workers: int = 1,

) -> Dict[str, Any]:
    if mode not in ("live", "batch"):
        raise ValueError(f"mode must be 'live' or 'batch', got {mode!r}")

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(fh)

    minutes_ahead = list(minutes_ahead)
    loaded  = load_tcn_checkpoint(checkpoint_path, torch.device(device) if device else None)
    gp      = GatingParams.coerce(gating_params) if gating_params is not None else None
    stride  = int(origin_stride or (DEFAULT_LIVE_STRIDE if mode == "live" else DEFAULT_BATCH_STRIDE))
    history_rows = int(history_rows or min_history_rows(loaded, warmup_steps))
    logger.info("TCN loaded: seq_len=%d channels=%d params=%s gating=%s cap_km=%s", loaded.seq_len,
                len(loaded.feature_cols), loaded.params, gp.to_dict() if gp else None, max_correction_km)

    logger.info("Replay mode=%s stride=%d history_rows=%d", mode, stride, history_rows)

    logger.info("Loading ground truth...")
    gt_groups = load_ground_truth_by_vessel_fast(ground_truth_path, minutes_ahead, max_vessels=max_vessels)
    vessels = list(gt_groups.keys())

    if max_vessels is not None:
        vessels = vessels[:max_vessels]
    logger.info("%d vessels in the ground-truth table", len(vessels))

    raw = pl.read_parquet(raw_ais_path) if raw_ais_path.endswith(".parquet") else pl.read_csv(raw_ais_path)
    raw = raw.filter(pl.col(constants.VESSEL_KEY_COL).cast(pl.String).is_in(vessels)).to_pandas()

    # raw = raw.to_pandas()
    raw[A.TIMESTAMP_COL] = pd.to_datetime(raw[A.TIMESTAMP_COL])
    raw_groups = {str(k): g for k, g in raw.groupby(constants.VESSEL_KEY_COL, sort=False)}

    del raw; gc.collect()

    nan_sources = {"gt_match_missing": 0, "ekf_pred_missing": 0, "gt_lat_lon_nan": 0,
                   "ekf_lat_lon_nan": 0, "tcn_lat_lon_nan": 0, "live_pipeline_error": 0}
    diag = {str(m): _empty_diag() for m in minutes_ahead}
    diag["overall"] = _empty_diag()
    all_rows: List[Dict[str, Any]] = []

    prepared = []

    t0 = time.perf_counter()
    cursor_factory = cursor_factory or connect_cursor_from_env
    with cursor_factory() as (_conn, cur):
        for i, key in enumerate(vessels):
            logger.info("Processing vessel %d/%d: %s (%.0fs elapsed)", i + 1, len(vessels), key, time.perf_counter() - t0)
            raw_v  = raw_groups.pop(key, None)
            gt_tbl = gt_groups.pop(key, None)
            try:
                if raw_v is None or len(raw_v) < 5 or gt_tbl is None or len(gt_tbl) == 0:
                    logger.warning("Vessel %s: missing AIS or ground-truth rows, skipping", key)
                    continue
                ais = clean_pings(raw_v)             # same cleaning ekf_filter_vessel / the server applies
                has_future = ais[A.TIMESTAMP_COL] <= ais[A.TIMESTAMP_COL].max() - pd.Timedelta(minutes=max(minutes_ahead))
                approx = max(0, int(has_future.sum()) - warmup_steps)
                if approx < MIN_ELIGIBLE_PINGS:
                    logger.info("Skipping vessel %s: ~%d eligible origins (min %d)", key, approx, MIN_ELIGIBLE_PINGS)
                    continue

                # fairway/traffic depend only on each ping's lat/lon, so one batched query per vessel
                # is identical to the per-request lookup the server does
                traffic = fetch_fairway_traffic(cur, ais)
                common = dict(
                    key=key, ais=ais, traffic=traffic, gt_tbl=gt_tbl, loaded=loaded, minutes_ahead=minutes_ahead,
                    max_correction_km=max_correction_km, warmup_steps=warmup_steps,
                    gap_reset_seconds=gap_reset_seconds, time_match_tolerance_s=time_match_tolerance_s,
                    origin_stride=stride, max_origins=max_origins_per_vessel, nan_sources=nan_sources, diag=diag,
                )
                # if mode == "live":
                #     all_rows.extend(replay_vessel_live(gating_params=gating_params, history_rows=history_rows, **common))
                # else:
                #     all_rows.extend(replay_vessel_batch(gp=gp, **common))
                if mode == "live" and workers > 1:
                    positions, gtm = _select_origins(ais, gt_tbl, minutes_ahead, time_match_tolerance_s,
                                                        stride, max_origins_per_vessel)
                    if len(positions):
                        prepared.append(dict(key=key, ais=ais, traffic=traffic, gtm=gtm, positions=positions))
                elif mode == "live":
                    all_rows.extend(replay_vessel_live(gating_params=gating_params, history_rows=history_rows, **common))
                else:
                    all_rows.extend(replay_vessel_batch(gp=gp, **common))
            except Exception:
                logger.exception("Error processing vessel %s", key)
            finally:
                if (i + 1) % 10 == 0:
                    gc.collect()

    if prepared:
        from app.projects.vessel_prediction.ml.tcn_live_features import run_live_parallel, merge_state
        # gating_params must be picklable; pass the raw dict if it's a GatingParams
        gp_for_workers = gating_params.to_dict() if hasattr(gating_params, "to_dict") else gating_params
        rows, nan, dg = run_live_parallel(
            prepared, checkpoint_path=checkpoint_path, workers=workers, minutes_ahead=minutes_ahead,
            gating_params=gp_for_workers, max_correction_km=max_correction_km,
            warmup_steps=warmup_steps, gap_reset_seconds=gap_reset_seconds, history_rows=history_rows)
        all_rows.extend(rows); merge_state(nan_sources, diag, nan, dg)

    if not all_rows:
        logger.error("No predictions were generated! nan_sources=%s", nan_sources)
        if nan_sources.get("live_pipeline_error", 0):
            raise RuntimeError(
                f"{nan_sources['live_pipeline_error']} origins failed in the live pipeline; "
                f"first error: {nan_sources.get('first_error')}. "
                "Rerun with workers=1, max_vessels=1, max_origins_per_vessel=1 for the full traceback."
            )
        return {}

    df = metrics.add_replay_errors(pd.DataFrame(all_rows))
    logger.info("Generated %d prediction rows in %.0fs", len(df), time.perf_counter() - t0)
    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Detailed predictions saved to %s", output_csv)

    report = metrics.replay_report(df)
    applied = df[df["tcn_applied"]]
    if len(applied):
        report["applied_only"] = metrics.replay_report(applied)   # error columns already added above
    report["coverage"]  = {
        "n_rows": int(len(df)), "n_tcn_applied": int(len(applied)),
        "pct_tcn_applied": 100.0 * len(applied) / len(df)
    }
    report["replay"] = {
        "mode": mode, "origin_stride": stride, "history_rows": history_rows if mode == "live" else None,
        "max_origins_per_vessel": max_origins_per_vessel, "warmup_steps": warmup_steps,
        "gap_reset_seconds": gap_reset_seconds, "features_built_from": "raw pings via tcn_live_features",
    }
    report["model"]     = {
        "checkpoint": checkpoint_path, "seq_len": loaded.seq_len, "n_features": len(loaded.feature_cols),
        "target_frame": loaded.target_frame, "params": loaded.params,
        "gating": gp.to_dict() if gp else None, "max_correction_km": max_correction_km
    }
    report["nan_sources"] = nan_sources
    for d in diag.values():
        n = d["n_applied"]
        d["mean_raw_correction_km"]     = d["raw_km_sum"] / n if n else None
        d["mean_applied_correction_km"] = d["applied_km_sum"] / n if n else None
    report["pipeline_diagnostics"] = diag

    Path(report_out).parent.mkdir(parents=True, exist_ok=True)
    with open(report_out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Report saved to %s", report_out)
    print_report_summary(report)

    # return report


def print_report_summary(report: Dict[str, Any]) -> None:
    rp = report.get("replay", {})

    print("\n" + "=" * 78)
    print(f"EKF vs TCN-CORRECTED PREDICTION REPORT (as-if-live replay, mode={rp.get('mode', '?')}, "
          f"every {rp.get('origin_stride', '?')} origin(s))")
    print("=" * 78)
    print(f"\nn={report['n_samples']:,} samples, {report['n_vessels']} vessels")
    print(metrics.format_line("overall", report["overall"]))
    ci = report.get("bootstrap", {}).get("overall", {}).get("improvement_pct")
    if ci:
        print(f"  improvement {report['overall']['improvement_pct']:.1f}%  "
              f"(95% CI across vessels: {ci['lo95']:.1f}% .. {ci['hi95']:.1f}%)")
    cov = report.get("coverage")
    if cov:
        print(f"  TCN applied to {cov['n_tcn_applied']:,}/{cov['n_rows']:,} rows ({cov['pct_tcn_applied']:.1f}%); the rest fell back to EKF")
    for title, key in (("Per horizon", "per_horizon"), ("Per turn bucket (by |rate of turn| at the origin)", "per_turn_bucket"),
                       ("Per EKF-uncertainty tercile", "per_uncertainty_tercile")):
        print(f"\n{title}:")
        for name, s in report.get(key, {}).items():
            print("  " + metrics.format_line(name, s))
    if "applied_only" in report:
        print("\n" + metrics.format_line("applied-only", report["applied_only"]["overall"]))
    d = report.get("pipeline_diagnostics", {}).get("overall")
    if d:
        print(f"\nCorrection diagnostics: {d['n_applied']:,} applied | {d['n_fallback']:,} fell back {d['skip_reasons']} | "
              f"gating {d['gating_flag_counts']} | largest raw correction {d['max_raw_correction_km']:.2f} km")
    print("=" * 78)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground-truth", required=True, help="ground-truth parquet/folder (actual future positions)")
    p.add_argument("--raw-ais", required=True, help="raw AIS (one row per ping) -- the ONLY source of TCN inputs")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--report-out", required=True)
    p.add_argument("--output-csv", default=None)
    p.add_argument("--log-file", default=None)
    p.add_argument("--minutes-ahead", type=int, nargs="+", default=[5, 10, 15])
    p.add_argument("--max-vessels", type=int, default=None)
    p.add_argument("--max-origins-per-vessel", type=int, default=None)
    p.add_argument("--mode", choices=("live", "batch"), default="live",
                   help="live: production path per origin on trailing history (exact, slow). "
                        "batch: one walk per vessel (fast; EKF has full-vessel history)")
    p.add_argument("--origin-stride", type=int, default=None,
                   help=f"evaluate every k-th origin (default {DEFAULT_LIVE_STRIDE} live / {DEFAULT_BATCH_STRIDE} batch)")
    p.add_argument("--history-rows", type=int, default=None,
                   help="live mode: pings the server's history query returns (default: seq_len + warm-up + 20)")
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--gap-reset-seconds", type=float, default=DEFAULT_GAP_RESET_S)
    p.add_argument("--gating-json", default=None,
                   help="JSON file of GatingParams (deadband / cap). Default: ungated raw TCN output")
    p.add_argument("--max-correction-km", type=float, default=None)
    p.add_argument("--device", default=None)
    # accepted for backwards compatibility with old command lines; features are now built live
    p.add_argument("--features", default=None, help=argparse.SUPPRESS)
    p.add_argument("--features-table", default=None, help=argparse.SUPPRESS)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)

    pass  # removed: logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.features or a.features_table:
        logger.warning("--features/--features-table are ignored: TCN inputs are now built from raw pings "
                       "(use tcn_live_parity_check.py to compare against the stored feature table).")
    gating = json.load(open(a.gating_json)) if a.gating_json else None
    generate_tcn_prediction_report(
        a.ground_truth, a.raw_ais, a.checkpoint, a.report_out, output_csv=a.output_csv, log_file=a.log_file,
        minutes_ahead=a.minutes_ahead, max_vessels=a.max_vessels,
        max_origins_per_vessel=a.max_origins_per_vessel, mode=a.mode, origin_stride=a.origin_stride,
        history_rows=a.history_rows, warmup_steps=a.warmup_steps, gap_reset_seconds=a.gap_reset_seconds,
        gating_params=gating, max_correction_km=a.max_correction_km, device=a.device,
        workers=a.workers,
    )


if __name__ == "__main__":
    main()
