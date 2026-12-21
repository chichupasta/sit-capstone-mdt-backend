#!/usr/bin/env python3
"""
metrics.py

Single source of truth for evaluating the EKF + XGBoost residual pipeline.
numpy / pandas only -- NO xgboost, polars, optuna, ekf or database imports --
so the trainer, evaluate_model.py, the live replay (xgboost_predict_and_report.py)
and any notebook all produce the SAME numbers with the SAME key names.

What used to be duplicated and is now here
------------------------------------------
* position-error maths (xgboost_residual_model._pos_errors / _evaluate_arrays,
  xgboost_predict_and_report.position_error_km)
* turn-bucket thresholds (ROT_BUCKET_* / _bucket_masks / ekf._bucket_for_rot)
* per-bucket summaries (_bucket_metrics vs generate_report_from_results): one
  schema now = the union of both (tied/better AND regret/>10 m thresholds)
* the vessel-clustered bootstrap (was only inside the gate sweep)

Conventions
-----------
* "hybrid" = EKF + model correction.  "ekf" = EKF only.  Errors are in km.
* excess_km = hybrid - ekf.   > 0 means the correction made things WORSE.
* improvement_pct = 100 * (1 - mean(hybrid) / mean(ekf)).
* Residual-space errors need the vessel latitude for the cos(lat) term.  The old
  code used cos(residual_lat) (~cos(0) = 1); at ~1.3 N that is 0.03 % off, but it
  is wrong -- pass lat_deg.  If you cannot, DEFAULT_LAT_DEG is used.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

import app.projects.vessel_prediction.constants as constants
from app.projects.vessel_prediction.ml.residual_frame import METERS_PER_DEG, frame_error_km  # noqa: F401  (re-exported)

DEFAULT_LAT_DEG: float = 1.3          # only used when a caller cannot supply a latitude
KM_PER_DEG: float = METERS_PER_DEG / 1000.0

WORSE_THRESHOLDS_M = (10, 50, 100, 250)
TIE_TOL_KM: float = 1e-6              # 1 mm: "exactly the EKF" (gated corrections are exactly 0)

TURN_BUCKET_NAMES = ("straight", "moderate_turn", "hard_turn")
EKF_ERROR_EDGES_KM = (0.02, 0.1, 0.5, 2.0)
EKF_ERROR_LABELS = ("<20m", "20-100m", "100-500m", "500m-2km", ">2km")


# --------------------------------------------------------------------------
# 1. Error maths
# --------------------------------------------------------------------------

def position_error_km(lat_true, lon_true, lat_pred, lon_pred) -> np.ndarray:
    """Great-circle-ish error between ABSOLUTE positions (deg).  NaN-safe: NaN in -> NaN out."""
    lat_true = np.asarray(lat_true, dtype=np.float64)
    lon_true = np.asarray(lon_true, dtype=np.float64)
    lat_pred = np.asarray(lat_pred, dtype=np.float64)
    lon_pred = np.asarray(lon_pred, dtype=np.float64)
    ok = ~(np.isnan(lat_true) | np.isnan(lon_true) | np.isnan(lat_pred) | np.isnan(lon_pred))
    out = np.full(lat_true.shape, np.nan, dtype=np.float64)
    if ok.any():
        dlat = (lat_true[ok] - lat_pred[ok]) * KM_PER_DEG
        dlon = (lon_true[ok] - lon_pred[ok]) * KM_PER_DEG * np.cos(np.radians(lat_true[ok]))
        out[ok] = np.sqrt(dlat ** 2 + dlon ** 2)
    return out


def residual_errors_km(res_lat_true, res_lon_true, res_lat_pred, res_lon_pred, lat_deg=None):
    """
    Residual-space errors (legacy lat/lon models).  `res_*_true` is the raw ground
    truth (actual - EKF); `res_*_pred` is the correction actually applied.
    Returns (hybrid_km, ekf_km, excess_km).
    """
    lt = np.asarray(res_lat_true, dtype=np.float64)
    ln = np.asarray(res_lon_true, dtype=np.float64)
    cos_lat = np.cos(np.radians(DEFAULT_LAT_DEG if lat_deg is None else np.asarray(lat_deg, dtype=np.float64)))
    hybrid = np.sqrt(((lt - res_lat_pred) * KM_PER_DEG) ** 2 + ((ln - res_lon_pred) * KM_PER_DEG * cos_lat) ** 2)
    ekf = np.sqrt((lt * KM_PER_DEG) ** 2 + (ln * KM_PER_DEG * cos_lat) ** 2)
    return hybrid, ekf, hybrid - ekf


def frame_errors_km(a_true_m, c_true_m, a_pred_m, c_pred_m):
    """Same triple as residual_errors_km, for along/cross-track metres (no latitude needed)."""
    hybrid = frame_error_km(a_true_m, c_true_m, a_pred_m, c_pred_m)
    ekf = frame_error_km(a_true_m, c_true_m, 0.0, 0.0)
    return hybrid, ekf, hybrid - ekf


# --------------------------------------------------------------------------
# 2. Masks / buckets  (ONE definition of every threshold)
# --------------------------------------------------------------------------

def turn_bucket_index(rot_rad_per_min) -> np.ndarray:
    """0 = straight, 1 = moderate_turn, 2 = hard_turn, from |rate of turn| at the origin ping."""
    r = np.abs(np.nan_to_num(np.asarray(rot_rad_per_min, dtype=np.float64), nan=0.0))
    return np.digitize(r, [constants.STRAIGHT_MAX_RAD_PER_MIN, constants.HARD_MIN_RAD_PER_MIN])


def turn_bucket_masks(rot_rad_per_min) -> Dict[str, np.ndarray]:
    idx = turn_bucket_index(rot_rad_per_min)
    return {name: idx == i for i, name in enumerate(TURN_BUCKET_NAMES)}


def turn_bucket_labels(rot_rad_per_min) -> np.ndarray:
    return np.asarray(TURN_BUCKET_NAMES, dtype=object)[turn_bucket_index(rot_rad_per_min)]


def turn_onset_masks(rot_rad_per_min, rot_consistency, onset_consistency_threshold: float = 0.8) -> Dict[str, np.ndarray]:
    """Hard-turning rows split into onset (inconsistent sign so far) vs established."""
    hard = turn_bucket_index(rot_rad_per_min) == 2
    rc = np.asarray(rot_consistency, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return {
            "turn_onset": hard & (rc < onset_consistency_threshold),
            "turn_established": hard & (rc >= onset_consistency_threshold),
        }


def quantile_masks(values, q: Sequence[float] = (1 / 3, 2 / 3), labels: Sequence[str] = ("low", "mid", "high")) -> Dict[str, np.ndarray]:
    """Slice by a PRE-PREDICTION quantity (e.g. EKF uncertainty_km).  Unlike outcome buckets this is legitimate."""
    v = np.asarray(values, dtype=np.float64)
    edges = np.nanquantile(v, list(q))
    idx = np.digitize(v, edges)
    return {f"{labels[i]}": idx == i for i in range(len(labels))}


def ekf_error_bucket_masks(ekf_km) -> Dict[str, np.ndarray]:
    """
    DIAGNOSTIC ONLY.  Buckets rows by the REALISED EKF error, i.e. by the outcome.
    'small bucket gets worse, large bucket gets better' is then close to guaranteed by
    construction (regression to the mean), so this cannot tell you whether the model is
    good -- only how much of the error mass sits in the tail.  Use turn_bucket_masks /
    quantile_masks(uncertainty_km) to judge the model.
    """
    idx = np.digitize(np.asarray(ekf_km, dtype=np.float64), EKF_ERROR_EDGES_KM)
    return {lab: idx == i for i, lab in enumerate(EKF_ERROR_LABELS)}


# --------------------------------------------------------------------------
# 3. Summaries
# --------------------------------------------------------------------------

def summarize(hybrid_km, ekf_km, mask: Optional[np.ndarray] = None, *, tie_tol_km: float = TIE_TOL_KM) -> Dict[str, float]:
    """
    One unified summary block.  Rows with NaN in either error are dropped (counted in n_nan).

    gross_gain_km / gross_harm_km are per-row means of the improvements and the regressions:
        mean(ekf) - mean(hybrid) == gross_gain_km - gross_harm_km
    gross_harm_km is the most any perfect "leave it alone" gate could ever recover.
    """
    h = np.asarray(hybrid_km, dtype=np.float64)
    e = np.asarray(ekf_km, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        h, e = h[m], e[m]
    ok = ~(np.isnan(h) | np.isnan(e))
    n_nan = int((~ok).sum())
    h, e = h[ok], e[ok]
    n = int(h.size)
    out: Dict[str, float] = {"n": n, "n_nan": n_nan}
    if n == 0:
        return out

    ex = h - e
    worse = ex > tie_tol_km
    better = ex < -tie_tol_km
    tied = ~(worse | better)

    hm, em = float(h.mean()), float(e.mean())
    h_q = np.percentile(h, [50, 90, 95])
    e_q = np.percentile(e, [50, 95])
    out.update(
        ekf_mean_km=em, ekf_median_km=float(e_q[0]), ekf_p95_km=float(e_q[1]),
        mean_km=hm, median_km=float(h_q[0]), p90_km=float(h_q[1]), p95_km=float(h_q[2]),
        improvement_pct=float(100.0 * (1.0 - hm / max(em, 1e-9))),
        pct_better=float(100.0 * better.mean()),
        pct_worse=float(100.0 * worse.mean()),
        pct_tied=float(100.0 * tied.mean()),
        pct_better_gt_10m=float(100.0 * np.mean(-ex > 0.010)),
        gross_gain_km=float(np.clip(-ex, 0.0, None).mean()),
        gross_harm_km=float(np.clip(ex, 0.0, None).mean()),
    )
    for t in WORSE_THRESHOLDS_M:
        out[f"pct_worse_gt_{t}m"] = float(100.0 * np.mean(ex > t / 1000.0))
    if worse.any():
        q = np.percentile(ex[worse], [50, 95])
        out["median_regret_km"], out["p95_regret_km"] = float(q[0]), float(q[1])
    return out


def summarize_groups(hybrid_km, ekf_km, groups: Mapping[str, np.ndarray], **kw) -> Dict[str, Dict[str, float]]:
    return {name: summarize(hybrid_km, ekf_km, np.asarray(mask, dtype=bool), **kw) for name, mask in groups.items()}


def summarize_horizons(hybrid_km, ekf_km, minutes_ahead, mask: Optional[np.ndarray] = None, **kw) -> Dict[str, Dict[str, float]]:
    mins = np.asarray(minutes_ahead)
    base = np.ones(mins.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    return {
        f"horizon_{int(h)}min": summarize(hybrid_km, ekf_km, base & (mins == h), **kw)
        for h in np.unique(mins[~pd.isna(mins)])
    }


def legacy_flat(prefix: str, s: Mapping[str, float]) -> Dict[str, float]:
    """summarize() block -> the flat `{prefix}_...` keys the v5 training report used, so old dashboards keep working."""
    if not s or s.get("n", 0) == 0:
        return {f"{prefix}_n": int(s.get("n", 0)) if s else 0}
    out = {
        f"{prefix}_n": s["n"],
        f"{prefix}_mean_pos_error_km": s["mean_km"],
        f"{prefix}_median_pos_error_km": s["median_km"],
        f"{prefix}_ekf_only_error_km": s["ekf_mean_km"],
        f"{prefix}_improvement_pct": s["improvement_pct"],
        f"{prefix}_pct_worse_than_ekf": s["pct_worse"],
    }
    for t in WORSE_THRESHOLDS_M:
        out[f"{prefix}_pct_worse_gt_{t}m"] = s[f"pct_worse_gt_{t}m"]
    if "median_regret_km" in s:
        out[f"{prefix}_median_regret_km"] = s["median_regret_km"]
        out[f"{prefix}_p95_regret_km"] = s["p95_regret_km"]
    return out


def format_line(name: str, s: Mapping[str, float]) -> str:
    if not s or s.get("n", 0) == 0:
        return f"[{name}] n=0"
    return (
        f"[{name}] n={s['n']:,} | EKF {s['ekf_mean_km']:.3f} -> {s['mean_km']:.3f} km "
        f"({s['improvement_pct']:+.1f}%) | median {s['ekf_median_km'] * 1000:.0f} -> {s['median_km'] * 1000:.0f} m | "
        f"better {s['pct_better']:.1f}% / tied {s['pct_tied']:.1f}% / worse {s['pct_worse']:.1f}% "
        f"(>100m worse {s['pct_worse_gt_100m']:.1f}%) | gain {s['gross_gain_km']:.4f} harm {s['gross_harm_km']:.4f} km/row"
    )


# --------------------------------------------------------------------------
# 4. Vessel-clustered bootstrap
# --------------------------------------------------------------------------

def _vessel_codes(vessel_ids):
    codes, uniques = pd.factorize(pd.Series(np.asarray(vessel_ids)))
    return codes, len(uniques)


def _ci(x: np.ndarray) -> Dict[str, float]:
    return {"mean": float(x.mean()), "lo95": float(np.percentile(x, 2.5)), "hi95": float(np.percentile(x, 97.5))}


def cluster_bootstrap(hybrid_km, ekf_km, vessel_ids, mask: Optional[np.ndarray] = None,
                      n_boot: int = 300, seed: int = 42) -> Dict[str, Any]:
    """
    Resample VESSELS (not rows) with replacement.  Rows of one vessel are strongly autocorrelated,
    so a row bootstrap is far too optimistic.  Returns CIs for improvement_pct and for
    mean(hybrid - ekf) in km (negative = the correction helps).
    """
    h = np.asarray(hybrid_km, dtype=np.float64)
    e = np.asarray(ekf_km, dtype=np.float64)
    v = np.asarray(vessel_ids)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        h, e, v = h[m], e[m], v[m]
    ok = ~(np.isnan(h) | np.isnan(e))
    h, e, v = h[ok], e[ok], v[ok]
    if h.size == 0:
        return {}
    codes, nv = _vessel_codes(v)
    s_h = np.bincount(codes, weights=h, minlength=nv)
    s_e = np.bincount(codes, weights=e, minlength=nv)
    cnt = np.bincount(codes, minlength=nv).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, nv, size=(n_boot, nv))
    H, E, N = s_h[idx].sum(1), s_e[idx].sum(1), cnt[idx].sum(1)
    return {
        "n_vessels": int(nv),
        "improvement_pct": _ci(100.0 * (1.0 - H / np.maximum(E, 1e-9))),
        "mean_diff_km": _ci((H - E) / N),
    }


def cluster_bootstrap_diff(err_a_km, err_b_km, vessel_ids, n_boot: int = 300, seed: int = 42) -> Dict[str, float]:
    """CI of mean(err_a - err_b) over vessels.  < 0 => A better than B.  Used to ask 'is this config really better?'."""
    d = np.asarray(err_a_km, dtype=np.float64) - np.asarray(err_b_km, dtype=np.float64)
    v = np.asarray(vessel_ids)
    ok = ~np.isnan(d)
    d, v = d[ok], v[ok]
    codes, nv = _vessel_codes(v)
    s = np.bincount(codes, weights=d, minlength=nv)
    cnt = np.bincount(codes, minlength=nv).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, nv, size=(n_boot, nv))
    return _ci(s[idx].sum(1) / cnt[idx].sum(1))


# --------------------------------------------------------------------------
# 5. Full report (used by evaluate_model.py, the trainer's quick val check and the live replay)
# --------------------------------------------------------------------------

def full_report(
    hybrid_km, ekf_km, *,
    rot=None, minutes_ahead=None, vessel_ids=None,
    rot_consistency=None, has_traffic=None, uncertainty_km=None,
    n_boot: int = 200, seed: int = 42, include_outcome_buckets: bool = True,
) -> Dict[str, Any]:
    """
    Every optional argument switches on one more slice.  Nothing here needs a model,
    xgboost or a database -- feed it arrays.
    """
    h = np.asarray(hybrid_km, dtype=np.float64)
    e = np.asarray(ekf_km, dtype=np.float64)
    rep: Dict[str, Any] = {"overall": summarize(h, e)}

    if minutes_ahead is not None:
        rep["per_horizon"] = summarize_horizons(h, e, minutes_ahead)

    if rot is not None:
        tb = turn_bucket_masks(rot)
        rep["per_turn_bucket"] = summarize_groups(h, e, tb)
        if minutes_ahead is not None:
            rep["per_turn_bucket_by_horizon"] = {
                name: summarize_horizons(h, e, minutes_ahead, m) for name, m in tb.items()
            }
        if rot_consistency is not None:
            rep["turn_onset"] = summarize_groups(h, e, turn_onset_masks(rot, rot_consistency))

    if has_traffic is not None:
        ht = np.asarray(has_traffic).astype(float) == 1.0
        rep["traffic"] = summarize_groups(h, e, {"has_traffic": ht, "no_traffic": ~ht})

    if uncertainty_km is not None:
        rep["per_uncertainty_tercile"] = summarize_groups(h, e, quantile_masks(uncertainty_km))

    if include_outcome_buckets:
        rep["per_ekf_error_bucket__outcome_conditioned"] = summarize_groups(h, e, ekf_error_bucket_masks(e))

    if vessel_ids is not None:
        rep["bootstrap"] = {"overall": cluster_bootstrap(h, e, vessel_ids, n_boot=n_boot, seed=seed)}
        if rot is not None:
            for name, m in turn_bucket_masks(rot).items():
                if m.sum() > 0:
                    rep["bootstrap"][name] = cluster_bootstrap(h, e, vessel_ids, mask=m, n_boot=n_boot, seed=seed)
    return rep


def flatten_report(prefix: str, rep: Mapping[str, Any]) -> Dict[str, float]:
    """full_report() -> v5-style flat keys (`test_straight_mean_pos_error_km`, `test_straight_min5_...`)."""
    out: Dict[str, float] = {}
    out.update(legacy_flat(prefix, rep["overall"]))
    if "ekf_mean_km" in rep["overall"]:
        out[f"{prefix}_baseline_ekf_only_error_km"] = rep["overall"]["ekf_mean_km"]   # v5 name for the overall block
    for name, s in rep.get("per_turn_bucket", {}).items():
        out.update(legacy_flat(f"{prefix}_{name}", s))
    for name, per_h in rep.get("per_turn_bucket_by_horizon", {}).items():
        for hname, s in per_h.items():
            out.update(legacy_flat(f"{prefix}_{name}_min{hname.split('_')[1].replace('min', '')}", s))
    for name, s in rep.get("turn_onset", {}).items():
        out.update(legacy_flat(f"{prefix}_{name}", s))
    for name, s in rep.get("traffic", {}).items():
        out.update(legacy_flat(f"{prefix}_{name}", s))
    return out


# --------------------------------------------------------------------------
# 6. Live-replay helpers (xgboost_predict_and_report.py)
# --------------------------------------------------------------------------

def add_replay_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ekf_error_km / xgb_error_km / xgb_better / xgb_worse / xgb_tie / rot_bucket to a replay results frame."""
    df = df.copy()
    df["ekf_error_km"] = position_error_km(df["actual_lat"], df["actual_lon"], df["ekf_lat"], df["ekf_lon"])
    df["xgb_error_km"] = position_error_km(df["actual_lat"], df["actual_lon"], df["xgb_lat"], df["xgb_lon"])
    ex = df["xgb_error_km"] - df["ekf_error_km"]
    df["improvement_km"] = -ex
    df["improvement_pct"] = 100.0 * (-ex) / np.maximum(df["ekf_error_km"], 1e-9)
    df["xgb_better"] = ex < -TIE_TOL_KM
    df["xgb_worse"] = ex > TIE_TOL_KM
    df["xgb_tie"] = ~(df["xgb_better"] | df["xgb_worse"])
    if "rot" in df.columns:
        df["rot_bucket"] = turn_bucket_labels(df["rot"].to_numpy())
    return df


def replay_report(df: pd.DataFrame, n_boot: int = 200, seed: int = 42) -> Dict[str, Any]:
    """Replay results frame (see add_replay_errors) -> the unified report, with vessel-clustered CIs."""
    if "ekf_error_km" not in df.columns:
        df = add_replay_errors(df)
    rep = full_report(
        df["xgb_error_km"].to_numpy(), df["ekf_error_km"].to_numpy(),
        rot=df["rot"].to_numpy() if "rot" in df.columns else None,
        minutes_ahead=df["minutes_ahead"].to_numpy() if "minutes_ahead" in df.columns else None,
        vessel_ids=df["vessel_key"].to_numpy() if "vessel_key" in df.columns else None,
        uncertainty_km=df["uncertainty_km"].to_numpy() if "uncertainty_km" in df.columns else None,
        n_boot=n_boot, seed=seed,
    )
    rep["n_samples"] = int(len(df))
    rep["n_vessels"] = int(df["vessel_key"].nunique()) if "vessel_key" in df.columns else None
    return rep
