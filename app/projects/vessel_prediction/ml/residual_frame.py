#!/usr/bin/env python3
"""
residual_frame.py

The along/cross-track frame for residual targets. Pure numpy -- no xgboost,
polars, optuna or ekf imports, so the trainer, the evaluation script and the
live/serving path can all use it.

Why this exists
---------------
The EKF residual (actual - EKF prediction) used to be modelled as (d_lat, d_lon).
In a lane-based system the *meaningful* directions are relative to the vessel's
predicted track:

    along  = error in the direction the EKF says the vessel is heading
             (speed changes, early/late arrival at a waypoint)
    cross  = error perpendicular to it (turn onset, lane-following)

Predicting in that frame means the trees no longer have to rebuild a
heading-dependent rotation out of axis-aligned splits on velocity_x/velocity_y/
pred_cog.  The frame is the SAME one the deadband already used, so training
targets, the deadband and the magnitude cap all live in one coordinate system.

Conventions (identical to the old _apply_deadband_along_cross):
    heading_rad is a compass bearing (0 = north, clockwise), i.e. the EKF's COG.
    u_along = (sin h, cos h) in (east, north);  u_cross = (cos h, -sin h).
    The vector is rotated, so its NORM (== position error) is unchanged --
    position error can be computed in the frame without any latitude.

Units
-----
Model targets are stored in "degree-equivalents": metres / TARGET_SCALE_M with
TARGET_SCALE_M = 111_000.  That keeps the numeric scale of the targets the same
as the v5 lat/lon-degree targets, so hyper-parameters tuned in v5 that are
scale-sensitive (reg_alpha, reg_lambda, min_child_weight, base_score) mean the
same thing in v6.  Do not switch to metres/km without re-tuning them.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

METERS_PER_DEG: float = 111_000.0      # same constant the deadband / eval code always used
TARGET_SCALE_M: float = METERS_PER_DEG  # 1 model-target unit == 111 km ("1 degree of arc")

FRAME_LATLON: str = "latlon"           # legacy (v5 and earlier): targets are (d_lat, d_lon) degrees
FRAME_ALONG_CROSS: str = "along_cross"

TARGET_ALONG: str = "target_along"
TARGET_CROSS: str = "target_cross"
TARGET_COLS: Tuple[str, str] = (TARGET_ALONG, TARGET_CROSS)


def _cos_lat(lat_deg) -> np.ndarray:
    return np.cos(np.radians(np.asarray(lat_deg, dtype=np.float64)))


# --------------------------------------------------------------------------
# lat/lon <-> along/cross  (metres)
# --------------------------------------------------------------------------

def latlon_to_along_cross_m(dlat, dlon, lat_deg, heading_rad) -> Tuple[np.ndarray, np.ndarray]:
    """(d_lat, d_lon in degrees) -> (along_m, cross_m).  Broadcasts; scalars ok."""
    dlat = np.asarray(dlat, dtype=np.float64)
    dlon = np.asarray(dlon, dtype=np.float64)
    h = np.asarray(heading_rad, dtype=np.float64)
    east = dlon * METERS_PER_DEG * _cos_lat(lat_deg)
    north = dlat * METERS_PER_DEG
    sin_h, cos_h = np.sin(h), np.cos(h)
    along = east * sin_h + north * cos_h
    cross = east * cos_h - north * sin_h
    return along, cross


def along_cross_m_to_latlon(along_m, cross_m, lat_deg, heading_rad) -> Tuple[np.ndarray, np.ndarray]:
    """(along_m, cross_m) -> (d_lat, d_lon in degrees).  Exact inverse of the above."""
    a = np.asarray(along_m, dtype=np.float64)
    c = np.asarray(cross_m, dtype=np.float64)
    h = np.asarray(heading_rad, dtype=np.float64)
    sin_h, cos_h = np.sin(h), np.cos(h)
    east = a * sin_h + c * cos_h
    north = a * cos_h - c * sin_h
    denom = METERS_PER_DEG * _cos_lat(lat_deg)
    dlat = north / METERS_PER_DEG
    dlon = np.where(np.abs(denom) > 1e-9, east / np.where(denom == 0, 1.0, denom), 0.0)
    return dlat, dlon


# --------------------------------------------------------------------------
# model-target units
# --------------------------------------------------------------------------

def meters_to_target(x_m):
    return np.asarray(x_m, dtype=np.float64) / TARGET_SCALE_M


def target_to_meters(x_t, scale_m: float = TARGET_SCALE_M):
    return np.asarray(x_t, dtype=np.float64) * float(scale_m)


def hard_deadband(x_m, deadband_m: float):
    """Zero |x| < deadband (metres).  deadband <= 0 is a no-op."""
    x = np.asarray(x_m, dtype=np.float64)
    if deadband_m is None or deadband_m <= 0:
        return x
    return np.where(np.abs(x) < deadband_m, 0.0, x)


def frame_targets_from_latlon(
    dlat, dlon, lat_deg, heading_rad,
    deadband_along_m: Optional[float] = None,
    deadband_cross_m: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Raw ground-truth residual -> model targets (along, cross) in target units.
    If a deadband is given it is applied to the TARGETS (training only): the
    along/cross components inside it are set to exactly 0, mirroring what the
    serving deadband does to the model's OUTPUT.  Returns float32 arrays.
    """
    a_m, c_m = latlon_to_along_cross_m(dlat, dlon, lat_deg, heading_rad)
    if deadband_along_m:
        a_m = hard_deadband(a_m, deadband_along_m)
    if deadband_cross_m:
        c_m = hard_deadband(c_m, deadband_cross_m)
    return meters_to_target(a_m).astype(np.float32), meters_to_target(c_m).astype(np.float32)


def frame_error_km(a_true_m, c_true_m, a_pred_m, c_pred_m) -> np.ndarray:
    """Position error in km, computed in the frame (rotation-invariant: no latitude needed)."""
    return np.hypot(np.asarray(a_true_m, dtype=np.float64) - np.asarray(a_pred_m, dtype=np.float64),
                    np.asarray(c_true_m, dtype=np.float64) - np.asarray(c_pred_m, dtype=np.float64)) / 1000.0


def to_frame_metres(pred, frame: str, lat_deg=None, heading_rad=None,
                    scale_m: float = TARGET_SCALE_M) -> Tuple[np.ndarray, np.ndarray]:
    """
    Raw model output (n, 2) -> (along_m, cross_m), whichever frame the model was
    trained in.  A legacy lat/lon model needs lat_deg and heading_rad (the EKF's
    predicted latitude and COG at the horizon).
    """
    pred = np.asarray(pred, dtype=np.float64)
    if pred.ndim == 1:
        pred = pred.reshape(1, -1)
    if frame == FRAME_ALONG_CROSS:
        return pred[:, 0] * float(scale_m), pred[:, 1] * float(scale_m)
    if frame == FRAME_LATLON:
        if lat_deg is None or heading_rad is None:
            raise ValueError("legacy lat/lon model output needs lat_deg and heading_rad to enter the frame")
        return latlon_to_along_cross_m(pred[:, 0], pred[:, 1], lat_deg, heading_rad)
    raise ValueError(f"unknown target frame {frame!r}")
