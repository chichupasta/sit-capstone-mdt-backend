#!/usr/bin/env python3
"""
tcn_frame_features.py

Features expressed in the SAME frame as the TCN targets (along/cross-track of the EKF's
predicted course at the horizon). Single source of truth: tcn_dataset.py (training) and
hybrid_ekf_tcn._prepare_horizon_frame (serving / replay / parity check) must both call
`frame_features`, so train and serve cannot drift.

Why: velocity_x / velocity_y are east/north components (sog*sin(cog), sog*cos(cog)) while the
target is rotated by pred_cog. The network had to learn that rotation from a raw, wrapping angle
(pred_cog permutation importance ~0.0002). Handing it the rotated quantities directly removes
that burden.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

FRAME_FEATURES = [
    "speed_ms",        # |v|, m/s
    "v_along_ms",      # velocity component along the EKF predicted course
    "v_cross_ms",      # velocity component across it (sign convention is arbitrary but fixed)
    "dpsi_sin",        # sin/cos of (EKF predicted course - current course): the turn the EKF expects
    "dpsi_cos",
    "pred_cog_sin",    # replaces the wrapping raw pred_cog angle
    "pred_cog_cos",
    "exp_travel_km",   # speed * horizon: scale of the error the EKF can make at this horizon
]

# Inputs with ~0 permutation importance in tcn_tuning_report.json (hour/minute ~1e-5,
# pred_cog 2e-4 as a raw wrapping angle). Dropped from the channel list.
DROP_FEATURES = {"hour", "minute", "pred_cog"}


def frame_features(vel_x, vel_y, pred_cog, minutes_ahead) -> Dict[str, np.ndarray]:
    """All inputs 1-D arrays (any length). vel_x=east m/s, vel_y=north m/s, pred_cog = compass
    bearing in radians, minutes_ahead in minutes. Returns float32 arrays keyed by FRAME_FEATURES."""
    vx      = np.nan_to_num(np.asarray(vel_x, dtype=np.float64))
    vy      = np.nan_to_num(np.asarray(vel_y, dtype=np.float64))
    psi     = np.nan_to_num(np.asarray(pred_cog, dtype=np.float64))
    mins    = np.nan_to_num(np.asarray(minutes_ahead, dtype=np.float64))

    speed   = np.hypot(vx, vy)
    cog     = np.arctan2(vx, vy)                                # compass bearing of the current velocity
    d       = np.arctan2(np.sin(psi - cog), np.cos(psi - cog))  # wrapped to (-pi, pi]
    out = {
        "speed_ms":     speed,
        "v_along_ms":   speed * np.cos(d),
        "v_cross_ms":   -speed * np.sin(d),
        "dpsi_sin":     np.sin(d),
        "dpsi_cos":     np.cos(d),
        "pred_cog_sin": np.sin(psi),
        "pred_cog_cos": np.cos(psi),
        "exp_travel_km": speed * mins * 60.0 / 1000.0,
    }
    return {k: v.astype(np.float32) for k, v in out.items()}
