#!/usr/bin/env python3
"""
gating.py

What is left of the correction "gating" after the v5 sweep showed the drift-risk
skip-gate is worth ~0.002 km (best_minus_ungated_raw): only two things earn their
place, and both operate in the along/cross-track frame (see residual_frame.py):

  1. a DEADBAND     -- along/cross components smaller than a few metres are noise
                       from the model's point of view; zero them (or shrink them
                       softly: sign(x) * max(|x| - d, 0)).
  2. a MAGNITUDE CAP -- |correction| can never exceed
                       cap_floor + cap_factor * speed * horizon.
                       v5 had NO cap: the live diagnostics show raw corrections of
                       7.2 / 10.4 / 17.8 km at +5 / +10 / +15 min.

Plus `skip_when_no_traffic` (rows without traffic-grid data go to EKF-only).

The SAME functions are used by the trainer's sweep, evaluate_model.py and the live
path (ekf.finalize_xgb_correction) -- there is no second copy of the maths.
Pure numpy; safe to import anywhere.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from app.projects.vessel_prediction.ml import metrics
from app.projects.vessel_prediction.ml.residual_frame import frame_error_km

logger = logging.getLogger(__name__)

# The training targets are deadbanded with these (hard, in the frame).  Kept as the
# default serving deadband too, so train- and serve-time treatment match unless the
# sweep finds something better.
TRAIN_DEADBAND_ALONG_M: float = 25.0
TRAIN_DEADBAND_CROSS_M: float = 10.0

_LEGACY_IGNORED = ("rot_scale", "accel_scale", "min_rot", "min_accel", "rot_weight")


@dataclass(frozen=True)
class GatingParams:
    deadband_along_m: float = TRAIN_DEADBAND_ALONG_M
    deadband_cross_m: float = TRAIN_DEADBAND_CROSS_M
    soft: bool = False                   # False: zero |x|<d (hard).  True: shrink by d (continuous).
    cap_factor: Optional[float] = 1.5    # None => no cap
    cap_floor_km: float = 0.3            # cap never goes below this (vessel at rest that starts to move)
    skip_when_no_traffic: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "GatingParams":
        """
        Build from a stored bundle dict.  Legacy (v5) dicts carry drift-risk keys that no longer
        exist, and NO cap keys: a missing `cap_factor` means "this model was validated without a
        cap", so it loads as cap_factor=None -- a legacy model replays exactly as it was evaluated.
        """
        d = dict(d or {})
        if float(d.get("skip_below", 0.0) or 0.0) > 0.0:
            logger.warning(
                "bundle gating_params has skip_below=%s (>0): the drift-risk skip-gate was removed and "
                "will NOT be applied.", d["skip_below"])
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        if "cap_factor" not in d:
            kw["cap_factor"] = None
        return cls(**kw)

    @classmethod
    def coerce(cls, x: Any) -> "GatingParams":
        if x is None:
            return cls()
        if isinstance(x, cls):
            return x
        return cls.from_dict(x)

    def with_mode(self, mode: str) -> "GatingParams":
        """A/B switches: 'production' | 'deadband_only' | 'ungated' | 'ekf_only' (the last is handled by callers: zero correction)."""
        if mode == "production":
            return self
        if mode == "deadband_only":
            return GatingParams(**{**self.to_dict(), "cap_factor": None})
        if mode == "ungated":
            return GatingParams(**{**self.to_dict(), "cap_factor": None, "deadband_along_m": 0.0, "deadband_cross_m": 0.0})
        if mode == "ekf_only":
            return self
        raise ValueError(f"gating_mode must be one of production/deadband_only/ungated/ekf_only, got {mode!r}")


GATING_MODES = ("production", "deadband_only", "ungated", "ekf_only")


# --------------------------------------------------------------------------
# primitives (vectorised; scalars work too)
# --------------------------------------------------------------------------

def apply_deadband(x_m, deadband_m: Optional[float], soft: bool = False) -> np.ndarray:
    x = np.asarray(x_m, dtype=np.float64)
    if deadband_m is None or deadband_m <= 0:
        return x
    if soft:
        return np.sign(x) * np.maximum(np.abs(x) - deadband_m, 0.0)
    return np.where(np.abs(x) < deadband_m, 0.0, x)


def cap_radius_m(speed_ms, minutes_ahead, cap_factor: Optional[float], cap_floor_km: float) -> np.ndarray:
    """Largest correction (metres) allowed for a vessel moving at speed_ms over minutes_ahead."""
    if cap_factor is None:
        return np.asarray(np.inf)
    v = np.nan_to_num(np.asarray(speed_ms, dtype=np.float64), nan=0.0)
    t = np.asarray(minutes_ahead, dtype=np.float64) * 60.0
    return cap_floor_km * 1000.0 + cap_factor * v * t


def apply_cap(a_m, c_m, cap_m) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale the (along, cross) vector down to |v| <= cap, keeping its direction.  Returns (a, c, was_capped)."""
    a = np.asarray(a_m, dtype=np.float64)
    c = np.asarray(c_m, dtype=np.float64)
    mag = np.hypot(a, c)
    capped = mag > cap_m
    scale = np.where(capped, cap_m / np.maximum(mag, 1e-12), 1.0)
    return a * scale, c * scale, capped


def gate_along_cross_m(a_m, c_m, gp: GatingParams, speed_ms, minutes_ahead, *, return_flags: bool = False):
    """
    raw model correction (metres, along/cross) -> deployed correction.
    Order: deadband, then cap.  Flags (for diagnostics): deadbanded = the deadband shrank the
    vector, capped = the cap bound, zeroed = nothing left.
    """
    a0 = np.asarray(a_m, dtype=np.float64)
    c0 = np.asarray(c_m, dtype=np.float64)
    a1 = apply_deadband(a0, gp.deadband_along_m, gp.soft)
    c1 = apply_deadband(c0, gp.deadband_cross_m, gp.soft)
    a2, c2, capped = apply_cap(a1, c1, cap_radius_m(speed_ms, minutes_ahead, gp.cap_factor, gp.cap_floor_km))
    if not return_flags:
        return a2, c2
    deadbanded = np.hypot(a1, c1) < np.hypot(a0, c0) - 1e-9
    zeroed = (a2 == 0.0) & (c2 == 0.0)
    return a2, c2, {"deadbanded": deadbanded, "capped": capped, "zeroed": zeroed}


def speed_ms_from_velocity(vel_x, vel_y) -> np.ndarray:
    """|velocity| from the model's own velocity_x / velocity_y features (m/s) -- available in training AND serving."""
    return np.hypot(np.nan_to_num(np.asarray(vel_x, dtype=np.float64)), np.nan_to_num(np.asarray(vel_y, dtype=np.float64)))


def gated_errors_km(
    a_pred_m, c_pred_m, a_true_m, c_true_m, gp: GatingParams, speed_ms, minutes_ahead,
    force_zero: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Score a model's raw (along, cross) output the way the live path would deploy it.
    force_zero = rows the live path sends to EKF-only (no traffic data).
    Returns (hybrid_km, ekf_km, raw_hybrid_km) -- raw = the model on every row with no skip, deadband or cap,
    so you can always see what the routing + gate did.
    """
    a_raw = np.asarray(a_pred_m, dtype=np.float64)
    c_raw = np.asarray(c_pred_m, dtype=np.float64)
    a_p, c_p = a_raw.copy(), c_raw.copy()
    if force_zero is not None:
        fz = np.asarray(force_zero, dtype=bool)
        a_p[fz] = 0.0
        c_p[fz] = 0.0
    a_g, c_g = gate_along_cross_m(a_p, c_p, gp, speed_ms, minutes_ahead)
    return (
        frame_error_km(a_true_m, c_true_m, a_g, c_g),
        frame_error_km(a_true_m, c_true_m, 0.0, 0.0),
        frame_error_km(a_true_m, c_true_m, a_raw, c_raw),      # the model on EVERY row: no skip, no deadband, no cap
    )


# --------------------------------------------------------------------------
# cheap sweep (replaces the 4,860-config drift-risk sweep)
# --------------------------------------------------------------------------

DEFAULT_SWEEP_GRID: Dict[str, Sequence] = dict(
    deadband_along_m=[0.0, 10.0, 25.0, 40.0, 60.0],
    deadband_cross_m=[0.0, 5.0, 10.0, 20.0],
    soft=[False, True],
    cap_factor=[None, 2.0, 1.5, 1.0, 0.75],
)


def sweep_gating(
    pred_along_m, pred_cross_m, true_along_m, true_cross_m,
    speed_ms, minutes_ahead, vessel_ids,
    *,
    force_zero: Optional[np.ndarray] = None,     # rows the live path sends to EKF-only (no traffic)
    grid: Optional[Mapping[str, Sequence]] = None,
    cap_floor_km: float = 0.3,
    n_boot: int = 200, seed: int = 42, top_k: int = 10,
) -> Dict[str, Any]:
    """
    Pick deadband / soft-vs-hard / cap on HELD-OUT rows (val, never test).  ~200 configs x a handful of
    numpy passes; seconds on 2M rows.  Everything is scored in the frame, so no latitude is needed.

    Returns dict(best=GatingParams, results=DataFrame, references, boot).  `boot['best_minus_skip_only']`
    is the vessel-clustered CI of mean(err_best - err_skip_only) in km: if it includes 0 the deadband/cap
    is not buying anything measurable and you should prefer the simplest config.
    """
    g = {**DEFAULT_SWEEP_GRID, **(grid or {})}
    a_p = np.asarray(pred_along_m, dtype=np.float64).copy()
    c_p = np.asarray(pred_cross_m, dtype=np.float64).copy()
    if force_zero is not None:
        fz = np.asarray(force_zero, dtype=bool)
        a_p[fz] = 0.0
        c_p[fz] = 0.0
    a_t = np.asarray(true_along_m, dtype=np.float64)
    c_t = np.asarray(true_cross_m, dtype=np.float64)
    speed = np.asarray(speed_ms, dtype=np.float64)
    mins = np.asarray(minutes_ahead, dtype=np.float64)

    err_ekf = frame_error_km(a_t, c_t, 0.0, 0.0)
    err_raw = frame_error_km(a_t, c_t, a_p, c_p)

    rows = []
    errs: Dict[Tuple, np.ndarray] = {}
    caps = {cf: cap_radius_m(speed, mins, cf, cap_floor_km) for cf in g["cap_factor"]}
    for soft in g["soft"]:
        for da in g["deadband_along_m"]:
            a1 = apply_deadband(a_p, da, soft)
            for dc in g["deadband_cross_m"]:
                c1 = apply_deadband(c_p, dc, soft)
                for cf in g["cap_factor"]:
                    a2, c2, _ = apply_cap(a1, c1, caps[cf])
                    e = frame_error_km(a_t, c_t, a2, c2)
                    key = (da, dc, soft, cf)
                    errs[key] = e
                    rows.append(dict(
                        deadband_along_m=da, deadband_cross_m=dc, soft=soft, cap_factor=cf,
                        mean_err_km=float(e.mean()),
                        improvement_pct=float(100.0 * (1.0 - e.mean() / err_ekf.mean())),
                        pct_worse_gt_10m=float(100.0 * np.mean((e - err_ekf) > 0.010)),
                        pct_zero=float(100.0 * np.mean((a2 == 0.0) & (c2 == 0.0))),
                    ))
    res = pd.DataFrame(rows)
    # tie-break toward the simpler config: smaller deadband, no cap
    res["_cap_sort"] = res["cap_factor"].apply(lambda x: 99.0 if x is None or (isinstance(x, float) and np.isnan(x)) else x)
    res["_mean_r"] = res["mean_err_km"].round(6)
    res = res.sort_values(["_mean_r", "deadband_along_m", "deadband_cross_m", "soft", "_cap_sort"],
                          ascending=[True, True, True, True, False]).reset_index(drop=True)
    b = res.iloc[0]
    cf_best = None if (b["cap_factor"] is None or pd.isna(b["cap_factor"])) else float(b["cap_factor"])
    best = GatingParams(
        deadband_along_m=float(b["deadband_along_m"]), deadband_cross_m=float(b["deadband_cross_m"]),
        soft=bool(b["soft"]), cap_factor=cf_best, cap_floor_km=cap_floor_km,
    )
    e_best = errs[(b["deadband_along_m"], b["deadband_cross_m"], bool(b["soft"]), cf_best)]

    default = GatingParams(cap_floor_km=cap_floor_km)
    a_d, c_d = gate_along_cross_m(a_p, c_p, default, speed, mins)
    e_default = frame_error_km(a_t, c_t, a_d, c_d)

    refs = {
        "ekf_only": metrics.summarize(err_ekf, err_ekf),
        "skip_only": metrics.summarize(err_raw, err_ekf),          # no-traffic rows -> EKF, nothing else
        "default_gating": metrics.summarize(e_default, err_ekf),
        "best": metrics.summarize(e_best, err_ekf),
    }
    boot = {
        "best_minus_skip_only": metrics.cluster_bootstrap_diff(e_best, err_raw, vessel_ids, n_boot=n_boot, seed=seed),
        "best_minus_default": metrics.cluster_bootstrap_diff(e_best, e_default, vessel_ids, n_boot=n_boot, seed=seed),
    }
    return dict(best=best, results=res.drop(columns=["_cap_sort", "_mean_r"]).head(top_k), references=refs, boot=boot)
