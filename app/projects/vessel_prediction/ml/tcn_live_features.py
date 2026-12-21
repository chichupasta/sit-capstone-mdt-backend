#!/usr/bin/env python3
"""
tcn_live_features.py

Builds, at request time, the engineered-feature table that hybrid_ekf_tcn.do_ekf_with_tcn
expects as `feature_df` (one row per ping per horizon, with a `minutes_ahead` column), from
RAW AIS pings only. Live pings are not in ml.training_dataset*, and the EKF-dependent columns
were never in that table anyway (they come from the ground-truth table), so everything is
recomputed here.

The TCN's input columns come from three places, each reproduced to match training:

  1. Kinematic features   (rot, ang_accel, vel_x/y, accel, rot_consistency, rot_slope,
                           turn_duration_pings)
       -> vectorised mirror of the `features` / `final` / `turn_*` CTEs in feature_engineering.py.
          Follows the SQL (not ekf.compute_raw_*), because the SQL is what training saw.
  2. Fairway / traffic    (nearest_fairway, distance_fairway, heading_deviation_traffic,
                           heading_consistency, sog_anomaly, log_traffic, has_traffic,
                           traffic_confidence)
       -> ONE batched PostGIS query for all pings (ekf.fetch_fairway_and_traffic_features).
  3. Per-horizon EKF outputs at EACH ping (uncertainty_km, omega_eff, pred_cog,
                           expected_heading_change)
       -> sequential EKF walk, same state machine as tcn_predict_and_report._walk_ekf
          (warm-up, reset on gaps), calling predict_future at every ping for every horizon.

Derived inside hybrid_ekf_tcn._prepare_horizon_frame (so NOT built here): hour, minute,
traffic_correction_signal, nearest_fairway_freq, plus the training null policy (ffill + 0).
"""

from __future__ import annotations

import copy
import logging
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import app.projects.vessel_prediction.constants as constants
from app.projects.vessel_prediction.ml import compare_shared_ekf
from app.projects.vessel_prediction.ml.gating import GatingParams
from app.projects.vessel_prediction.ml.ekf import fetch_fairway_and_traffic_features

from app.projects.vessel_prediction.ml.tcn_checkpoint import LoadedTCN
from app.projects.vessel_prediction.ml.tcn_dataset import FAIRWAY_FREQ_COL
from app.projects.vessel_prediction.ml.tcn_frame_features import FRAME_FEATURES

logger = logging.getLogger(__name__)

A, P, G, E = constants.AIS, constants.POSTGRESQL, constants.GROUND_TRUTH, constants.EKF

KNOT_MS = 0.514444

# EKF settings are defined once, in shared_ekf.CONFIG.
DEFAULT_WARMUP_STEPS    = compare_shared_ekf.CONFIG.warmup_steps
DEFAULT_GAP_RESET_S     = compare_shared_ekf.CONFIG.gap_reset_seconds


def min_history_rows(loaded: LoadedTCN, warmup_steps: int = DEFAULT_WARMUP_STEPS, extra: int = 20) -> int:
    """Raw pings the history query must return: seq_len post-warm-up origins, plus warm-up,
    plus slack so the turn-duration streak / ffill context at the window start is accurate."""
    return loaded.seq_len + warmup_steps + extra

from contextlib import contextmanager
from typing import Iterator, Tuple

from app.db.postgres import Database


@contextmanager
def connect_cursor_from_env() -> Iterator[Tuple[object, object]]:
    """
    Context manager yielding (conn, cur), backed by the same database_query.Database
    the XGBoost replay path uses -- so both reports hit the DB the same way and share
    one set of connection/env-var conventions.

    RealDictCursor is required: fetch_fairway_and_traffic_features indexes rows by
    column name.
    """
    db = Database()
    with db.cursor() as (conn, cur):
        yield conn, cur

# --------------------------------------------------------------------------
# 0. Cleaning (must be the same cleaning ekf_filter_vessel applies)
# --------------------------------------------------------------------------

def clean_pings(ais_df: pd.DataFrame) -> pd.DataFrame:
    return compare_shared_ekf.prepare_pings(ais_df)


def last_contiguous_segment(ais_df: pd.DataFrame, gap_reset_seconds: float = DEFAULT_GAP_RESET_S) -> pd.DataFrame:
    """
    Keep only pings after the last gap > gap_reset_seconds. Neither training nor the default
    EKF walk resets on gaps; if you trim, pass the SAME trimmed frame to this builder and to
    do_ekf_with_tcn.
    """
    df = clean_pings(ais_df)
    gaps = df[A.TIMESTAMP_COL].diff().dt.total_seconds().to_numpy()
    breaks = np.flatnonzero((gaps > gap_reset_seconds) | (gaps <= 0))
    return df if breaks.size == 0 else df.iloc[breaks[-1]:].reset_index(drop=True)


# --------------------------------------------------------------------------
# 1. Kinematic features -- mirror of feature_engineering.py SQL
# --------------------------------------------------------------------------

def _kinematic_features(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    ts = pd.to_datetime(df[A.TIMESTAMP_COL])
    sog = df[A.SOG_COL].to_numpy(dtype=float)
    cog = df[A.COG_COL].to_numpy(dtype=float)          # radians, as the SQL uses SIN(cog)
    n = len(df)

    dt = ts.diff().dt.total_seconds().to_numpy()
    dt = np.where(dt == 0, np.nan, dt)                  # NULLIF(dt, 0)
    t_min = (ts - ts.iloc[0]).dt.total_seconds().to_numpy() / 60.0

    sog_ms = sog * KNOT_MS
    prev = lambda a: np.concatenate([[np.nan], a[:-1]])  # noqa: E731  (LAG 1)

    vel_x = np.round(sog_ms * np.sin(cog), 5)
    vel_y = np.round(sog_ms * np.cos(cog), 5)

    dcog = prev(cog)
    dcog = np.arctan2(np.sin(cog - dcog), np.cos(cog - dcog))
    rot = np.round(dcog * 60.0 / dt, 5)                                   # rad/min
    accel = np.round((sog_ms - prev(sog_ms)) / dt, 5)                     # m/s^2
    ang_accel = np.round((rot - prev(rot)) / (dt * 60.0), 5)

    # rot_consistency: NULL unless 5 non-null ROTs in the 5-row window, else
    # (1 + #{k in 1..4 : sign(rot) == sign(lag_k rot)}) / 5.  NULL comparisons count as 0.
    r = pd.Series(rot)
    s = np.sign(r)
    cnt5 = r.notna().astype(float).rolling(5).sum()
    same = sum((s == s.shift(k)).astype(float) for k in range(1, 5))
    rot_consistency = np.where(cnt5 >= 5, np.round((1.0 + same) / 5.0, 5), np.nan)

    # rot_slope: REGR_SLOPE(rot, t_min) over the 5-row window; 0 (not NULL) when < 5 ROTs.
    rot_slope = np.zeros(n)
    if n >= 5:
        Y, X = sliding_window_view(rot, 5), sliding_window_view(t_min, 5)
        ok = ~np.isnan(Y).any(axis=1)
        xc = X - X.mean(axis=1, keepdims=True)
        yc = Y - np.nanmean(Y, axis=1, keepdims=True)
        sxx, sxy = (xc * xc).sum(axis=1), (xc * yc).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = sxy / sxx
        slope = np.where(ok, np.where(sxx > 0, slope, np.nan), 0.0)
        rot_slope[4:] = slope

    # turn_duration_pings: streak of |rot| >= threshold with a consistent sign; resets otherwise.
    thr = constants.STRAIGHT_MAX_RAD_PER_MIN
    turn = np.zeros(n)
    count, prev_q, prev_sign = 0, False, 0.0
    for i in range(n):
        q = (not np.isnan(rot[i])) and abs(rot[i]) >= thr
        if q:
            sg = np.sign(rot[i])
            count = count + 1 if (prev_q and sg == prev_sign) else 1
            prev_sign = sg
        else:
            count = 0
        turn[i], prev_q = count, q

    return {
        P.VEL_X_COL: vel_x, P.VEL_Y_COL: vel_y, P.ROT_COL: rot, P.ACCEL_COL: accel,
        P.ANG_ACCEL_COL: ang_accel, P.ROT_CONSISTENCY: rot_consistency, P.ROT_SLOPE: rot_slope,
        P.TURN_DURATION_PINGS_COL: turn,
    }


# --------------------------------------------------------------------------
# 2. Fairway / traffic features -- one batched query for the whole window
# --------------------------------------------------------------------------

def _fairway_traffic_features(cur, df: pd.DataFrame) -> Dict[str, np.ndarray]:
    n = len(df)
    got = fetch_fairway_and_traffic_features(
        cur, list(range(n)), df[A.LAT_COL].astype(float).tolist(), df[A.LON_COL].astype(float).tolist(),
    )
    rows = [got.get(i, {}) for i in range(n)]
    num = lambda key: np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows])  # noqa: E731

    sog = df[A.SOG_COL].to_numpy(dtype=float)
    cog = df[A.COG_COL].to_numpy(dtype=float)
    typical_heading, grid_sog = num(P.TYPICAL_HEADING), num(P.GRID_TYPICAL_SOG)
    ping_count = np.nan_to_num(num(P.PING_COUNT), nan=0.0)
    has_traffic = ping_count > 0          # SQL: ping_count IS NOT NULL (a real cell has >= 1)

    d = cog - typical_heading
    heading_dev = np.where(has_traffic & ~np.isnan(typical_heading),
                           np.round(np.arctan2(np.sin(d), np.cos(d)), 5), np.nan)
    sog_anomaly = np.where(has_traffic & ~np.isnan(grid_sog), np.round(sog - grid_sog, 5), np.nan)

    # The fetch maps a NULL fairway name to "UNKNOWN"; training keys NULL as NULL_FAIRWAY_KEY
    # inside the freq map. Hand None back so _prepare_horizon_frame does the same lookup.
    fairway = [None if r.get(P.NEAREST_FAIRWAY_COL) in (None, "UNKNOWN") else r[P.NEAREST_FAIRWAY_COL] for r in rows]

    return {
        P.NEAREST_FAIRWAY_COL: np.array(fairway, dtype=object),
        P.DIST_FAIRWAY_COL: np.nan_to_num(num(P.DIST_FAIRWAY_COL), nan=0.0),
        P.HEADING_DEV_TRAFFIC_COL: heading_dev,
        P.HEADING_CONSISTENCY_COL: np.nan_to_num(num(P.HEADING_CONSISTENCY_COL), nan=0.0),
        P.SOG_ANOMALY_COL: sog_anomaly,
        P.LOG_TRAFFIC_COL: np.round(np.log1p(ping_count), 5),
        P.HAS_TRAFFIC_COL: has_traffic.astype(float),
        P.TRAFFIC_CONFIDENCE_COL: np.nan_to_num(num(P.TRAFFIC_CONFIDENCE_COL), nan=0.0),
    }


def fetch_fairway_traffic(cur, ais: pd.DataFrame) -> dict:
    return _fairway_traffic_features(cur, ais)


def segment_start_positions(ts: pd.Series, gap_reset_seconds: float) -> np.ndarray:
    """For each row i, the index of the first ping in its contiguous segment (reset on gap)."""
    ts = pd.to_datetime(ts)
    gaps = ts.diff().dt.total_seconds().to_numpy()
    is_break = (gaps > gap_reset_seconds) | (gaps <= 0)   # NaN compares False, so row 0 is not a break
    idx = np.where(is_break, np.arange(len(ts)), 0)
    return np.maximum.accumulate(idx).astype(int)


# --------------------------------------------------------------------------
# 3. Per-ping, per-horizon EKF outputs
# --------------------------------------------------------------------------

def origin_positions(ts: pd.Series, warmup_steps: int, gap_reset_seconds: float, seg_start_fn) -> np.ndarray:
    seg = seg_start_fn(ts, gap_reset_seconds)
    return np.flatnonzero(np.arange(len(ts)) - seg + 1 > warmup_steps)


def walk_ekf_origins_fast(
    ais: pd.DataFrame, minutes_ahead: Sequence[int], warmup_steps: int, gap_reset_seconds: float, n_tail: int,
    *, snapshot: bool = False, reset_on_gap: Optional[bool] = None, step_rot_consistency: Optional[bool] = None,
):
    """
    Returns (origin_pos, preds) with preds[pos][m] = predict_future(m) at that ping, for the last
    n_tail origins. The walk is shared_ekf.walk_vessel; None means "use shared_ekf.CONFIG".
    `snapshot` is accepted for old callers and ignored (predict_future does not mutate the filter).
    """
    overrides = dict(warmup_steps=warmup_steps, gap_reset_seconds=gap_reset_seconds,
                     reset_on_gap=reset_on_gap, step_rot_consistency=step_rot_consistency)
    cfg = replace(compare_shared_ekf.CONFIG, **{k: v for k, v in overrides.items() if v is not None})

    seg_gap = cfg.gap_reset_seconds if cfg.reset_on_gap else np.inf
    origin_pos = origin_positions(ais[A.TIMESTAMP_COL], cfg.warmup_steps, seg_gap, segment_start_positions).tolist()
    keep = set(origin_pos[-n_tail:]) if n_tail < len(origin_pos) else set(origin_pos)

    preds: Dict[int, Dict[int, dict]] = {}

    for step in compare_shared_ekf.walk_vessel(ais, cfg):
        if step.pos in keep:                              # <- the only origins whose forecasts are used
            preds[step.pos] = {m: step.forecast(m) for m in minutes_ahead}

    return origin_pos, preds


def check_predict_future_pure(ekf, m: int, reference_timestamp, rot_consistency) -> bool:
    """Call once on a warmed-up filter. True => safe to use snapshot=False."""
    def fp(o):
        return {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in vars(o).items()}
    before = fp(ekf)
    ekf.predict_future(m, reference_timestamp=reference_timestamp, rot_consistency=rot_consistency)
    after = vars(ekf)
    same = lambda a, b: (np.array_equal(a, b, equal_nan=True) if isinstance(a, np.ndarray) else a == b)  # noqa
    bad = [k for k in before if k in after and not same(before[k], after[k])]
    if bad:
        print("predict_future MUTATES:", bad, "-> keep snapshot=True")
    return not bad


def _new_state(minutes_ahead: Sequence[int]):
    from app.projects.vessel_prediction.ml.tcn_predict_and_report import _empty_diag
    nan = defaultdict(int, {"gt_match_missing": 0, "ekf_pred_missing": 0, "gt_lat_lon_nan": 0,
                            "ekf_lat_lon_nan": 0, "tcn_lat_lon_nan": 0, "live_pipeline_error": 0})
    diag = {str(m): _empty_diag() for m in minutes_ahead}
    diag["overall"] = _empty_diag()
    return nan, diag


def merge_state(dst_nan: Dict[str, int], dst_diag: Dict[str, Dict[str, Any]], src_nan, src_diag) -> None:
    for k, v in src_nan.items():
        if isinstance(v, str):                 # e.g. "first_error": keep the first one seen
            dst_nan.setdefault(k, v)
            continue
        dst_nan[k] = dst_nan.get(k, 0) + v
    for k, s in src_diag.items():
        d = dst_diag[k]
        for f in ("n_origins", "n_applied", "n_fallback"):
            d[f] += s[f]
        for f in ("raw_km_sum", "applied_km_sum"):
            d[f] += s[f]
        d["max_raw_correction_km"] = max(d["max_raw_correction_km"], s["max_raw_correction_km"])
        for f in ("skip_reasons", "gating_flag_counts"):
            for kk, v in s[f].items():
                d[f][kk] = d[f].get(kk, 0) + v


def live_chunk(
    *, key, ais, traffic, gtm, positions, oi0, loaded, minutes_ahead, gating_params, max_correction_km,
    warmup_steps, gap_reset_seconds, history_rows,
):
    """The body of replay_vessel_live for ONE chunk of origins. Returns (rows, nan_sources, diag)."""
    from app.projects.vessel_prediction.ml.tcn_predict_and_report import (A, MIN_AHEAD_COL, TS_COL, _feats_from_row, _gt_at, _record,
                                        _skip_bucket, build_live_features, run_hybrid_ekf_tcn,
                                        segment_start_positions)
    nan_sources, diag = _new_state(minutes_ahead)
    ts_all = ais[A.TIMESTAMP_COL]
    seg_start = segment_start_positions(ts_all, gap_reset_seconds)
    rows: List[Dict[str, Any]] = []

    for j, pos in enumerate(positions):
        oi = oi0 + j
        lo = max(int(pos) - history_rows + 1, int(seg_start[pos]))
        trail = ais.iloc[lo:pos + 1]
        try:
            lf = build_live_features(
                None, trail, minutes_ahead, loaded, warmup_steps=warmup_steps,
                gap_reset_seconds=gap_reset_seconds, traffic={k: v[lo:pos + 1] for k, v in traffic.items()},
                assume_clean=True,
            )
            gp = GatingParams.coerce(gating_params) if gating_params is not None else None
            res = run_hybrid_ekf_tcn(
                trail, lf.feature_df, loaded, predict_minutes=list(minutes_ahead), include_curve=False,
                gating_params=gp, max_correction_km=max_correction_km,
            )
        except Exception as e:
            logging.getLogger("tcn_predict_and_report").warning(
                "Vessel %s origin %s: live pipeline failed: %s", key, ts_all.iloc[pos], e)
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
    return rows, dict(nan_sources), diag


_W: Dict[str, Any] = {}


def _worker_init(checkpoint_path: str, log_level: int) -> None:
    import torch
    torch.set_num_threads(1)                      # N procs x M torch threads = oversubscription
    pass  # removed: logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logging.getLogger("hybrid_ekf_tcn").setLevel(logging.ERROR)     # the expected "need >= 32 pings" noise
    from app.projects.vessel_prediction.ml.tcn_checkpoint import load_tcn_checkpoint
    _W["loaded"] = load_tcn_checkpoint(checkpoint_path, torch.device("cpu"))   # tiny model: CPU is fine


def _worker_task(task: Dict[str, Any]):
    return live_chunk(loaded=_W["loaded"], **task)


def run_live_parallel(
    prepared: List[Dict[str, Any]], *, checkpoint_path: str, workers: int, chunk_origins: int = 20,
    minutes_ahead: Sequence[int], gating_params, max_correction_km, warmup_steps, gap_reset_seconds, history_rows,
    log_level: int = logging.INFO,
):
    """
    prepared: one dict per vessel, built in the parent's vessel loop:
        dict(key=key, ais=ais, traffic=traffic, gtm=gtm, positions=positions)
    Returns (all_rows, nan_sources, diag).
    """
    import multiprocessing as mp

    tasks = []
    for v in prepared:
        pos = np.asarray(v["positions"])
        for s in range(0, len(pos), chunk_origins):
            tasks.append(dict(
                key=v["key"], ais=v["ais"], traffic=v["traffic"], gtm=v["gtm"],
                positions=pos[s:s + chunk_origins], oi0=s,
                minutes_ahead=list(minutes_ahead), gating_params=gating_params,
                max_correction_km=max_correction_km, warmup_steps=warmup_steps,
                gap_reset_seconds=gap_reset_seconds, history_rows=history_rows,
            ))
    nan_sources, diag = _new_state(minutes_ahead)
    all_rows: List[Dict[str, Any]] = []
    log = logging.getLogger("tcn_predict_and_report")
    log.info("Parallel live replay: %d chunks of <=%d origins on %d workers", len(tasks), chunk_origins, workers)

    ctx = mp.get_context("spawn")                      # safe with torch; the only option on Windows
    with ctx.Pool(workers, initializer=_worker_init, initargs=(checkpoint_path, log_level)) as pool:
        for i, (rows, nan, dg) in enumerate(pool.imap(_worker_task, tasks), 1):   # ordered
            all_rows.extend(rows)
            merge_state(nan_sources, diag, nan, dg)
            if i % 10 == 0 or i == len(tasks):
                log.info("  chunks %d/%d done", i, len(tasks))
    return all_rows, nan_sources, diag


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

from dataclasses import dataclass

@dataclass
class LiveFeatures:
    feature_df: pd.DataFrame
    origin_pos: list[int]
    ekf_preds: dict[int, dict[int, dict]]  # only if you want batch to reuse them

def build_live_features(
    cur,
    ais_df: pd.DataFrame,
    minutes_ahead: Sequence[int],
    loaded: LoadedTCN,
    *,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    gap_reset_seconds: float = DEFAULT_GAP_RESET_S,
    n_ekf_origins: int | None = None,
    traffic: dict | None = None,        # NEW: precomputed fairway/traffic columns
    assume_clean: bool = False,         # NEW: skip clean_pings if caller already cleaned
    reset_on_gap: Optional[bool] = None,          # None -> shared_ekf.CONFIG
    step_rot_consistency: Optional[bool] = None,  # None -> shared_ekf.CONFIG
    snapshot: bool = False,
) -> LiveFeatures:
    """
    Raw single-vessel pings -> `feature_df` for hybrid_ekf_tcn.do_ekf_with_tcn.

    cur           RealDictCursor (e.g. `with trajectory_query.db.cursor() as (conn, cur)`)
    ais_df        raw pings, one row per ping; needs >= min_history_rows(loaded) rows
    minutes_ahead horizons to build (must cover what do_ekf_with_tcn is asked for)

    Rows exist for every post-warm-up ping (full ffill context), but the four EKF columns are
    only filled for the last `n_ekf_origins` (default seq_len) -- exactly the rows the TCN
    reads; earlier rows are NaN there and never reach the model.
    """
    n_tail = int(n_ekf_origins or loaded.seq_len) if n_ekf_origins != "all" else len(ais_df)
    if n_tail < loaded.seq_len:
        raise ValueError(f"n_ekf_origins={n_tail} < seq_len={loaded.seq_len}")

    ais = ais_df if assume_clean else clean_pings(ais_df)
    if ais.empty:
        raise ValueError("no usable pings after cleaning")

    if traffic is None:
        fairway = _fairway_traffic_features(cur, ais)
    else:
        fairway = traffic  # caller already computed it for this vessel slice

    base = pd.DataFrame({
        constants.POSTGRESQL.VESSEL_KEY_COL: ais[constants.VESSEL_KEY_COL].to_numpy(),
        P.TIMESTAMP_COL: ais[A.TIMESTAMP_COL],      # Series (index 0..n-1 after clean_pings); keeps tz if present
        **_kinematic_features(ais),
        **fairway,
    })

    origin_pos, preds = walk_ekf_origins_fast(
        ais, list(minutes_ahead), warmup_steps, gap_reset_seconds, n_tail,
        snapshot=snapshot, reset_on_gap=reset_on_gap, step_rot_consistency=step_rot_consistency,
    )
    base = base.iloc[origin_pos].reset_index(drop=True)

    horizon_cols = ((G.UNCERTAINTY, E.UNCERTAINTY_KM), (G.OMEGA_EFF, G.OMEGA_EFF),
                    (G.PRED_COG, E.COG), (G.EXPECTED_HEADING_CHANGE, G.EXPECTED_HEADING_CHANGE))
    frames = []
    for m in minutes_ahead:
        f = base.copy()
        f[G.MINUTES_AHEAD] = m
        for col, key in horizon_cols:
            f[col] = [float(preds[p][m][key]) if p in preds else np.nan for p in origin_pos]
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)

    # Built downstream in hybrid_ekf_tcn._prepare_horizon_frame. FRAME_FEATURES (speed_ms, v_along_ms, ...)
    # are functions of vel_x / vel_y / pred_cog / minutes_ahead, all of which ARE produced here.
    derived = {"hour", "minute", FAIRWAY_FREQ_COL, G.TRAFFIC_CORRECTION_SIGNAL, *FRAME_FEATURES}
    missing = [c for c in loaded.feature_cols if c not in out.columns and c not in derived]
    if missing:
        raise ValueError(
            f"live feature builder does not produce checkpoint feature columns {missing}; "
            "the checkpoint was trained with a feature this module doesn't know how to build live."
        )
    return LiveFeatures(feature_df=out, origin_pos=origin_pos, ekf_preds=preds)
