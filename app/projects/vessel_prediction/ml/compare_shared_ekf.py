#!/usr/bin/env python3
"""
shared_ekf.py

The ONE definition of how the EKF is run: ping preparation, initialisation, the
predict/update step, warm-up, gap handling and rot_consistency.

Used by
    residual_error.py                 training labels   (prepare_pings, advance, rot_consistency_at)
    tcn_live_features.py              TCN replay        (prepare_pings, walk_vessel)
    xgboost_predict_and_report.py     XGBoost replay    (prepare_pings, walk_vessel)
    ekf.ekf_filter_vessel             serving           (advance)

The defaults reproduce the EKF that generated the training ground truth. If you
change one, regenerate the ground truth and retrain BOTH models.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Dict, Iterator, Optional

import numpy as np
import pandas as pd

from app.projects.vessel_prediction import constants
from app.projects.vessel_prediction.ml import helper_functions as helper
from app.projects.vessel_prediction.ml.ekf import VesselEKF, _ensure_ais_motion_columns, compute_rot_consistency


@dataclass(frozen=True)
class EKFConfig:
    warmup_steps: int = 5                 # pings after a (re)start that are not used as origins
    initial_dt: float = 60.0
    max_step_dt_s: float = 600.0          # dt given to predict() is clamped to [1, this]
    reset_on_gap: bool = False            # training never reset the filter
    gap_reset_seconds: float = 300.0      # only used when reset_on_gap is True
    step_rot_consistency: bool = False    # predict() while filtering: static omega decay
    forecast_rot_consistency: bool = True # predict_future(): adaptive omega decay


CONFIG = EKFConfig()

_ROT_ROWS = 7                             # compute_rot_consistency itself uses the last 6


def prepare_pings(df: pd.DataFrame) -> pd.DataFrame:
    """One vessel: parse timestamps, drop pings with NaN lat/lon/sog/cog, sort."""
    ts = constants.AIS.TIMESTAMP_COL
    d = helper.clean_ais_timestamps(df=helper.ensure_pandas(df=df))
    d = _ensure_ais_motion_columns(df=d)
    d[ts] = pd.to_datetime(d[ts])
    return d.sort_values(ts, kind="stable").reset_index(drop=True)


def valid_mask(ais: pd.DataFrame) -> pd.Series:
    A = constants.AIS
    return ais[[A.LAT_COL, A.LON_COL, A.SOG_COL, A.COG_COL]].notna().all(axis=1)


def rot_consistency_at(ais: pd.DataFrame, pos: int, segment_start: int = 0) -> Optional[float]:
    return compute_rot_consistency(ais.iloc[max(segment_start, pos - _ROT_ROWS + 1):pos + 1])


def latest_rot_consistency(df: pd.DataFrame) -> Optional[float]:
    """Forecast rot_consistency at the newest ping (serving paths)."""
    if not CONFIG.forecast_rot_consistency:
        return None
    ais = prepare_pings(df)
    return rot_consistency_at(ais, len(ais) - 1)


def advance(ekf: VesselEKF, z: np.ndarray, now, ais: pd.DataFrame, pos: int,
            segment_start: int = 0, cfg: Optional[EKFConfig] = None) -> None:
    """Feed one ping to the filter (initialises it on the first)."""
    cfg = cfg or CONFIG
    if ekf.initialized:
        dt = max(1.0, min((now - ekf.prev_timestamp).total_seconds(), cfg.max_step_dt_s))
        rc = rot_consistency_at(ais, pos, segment_start) if cfg.step_rot_consistency else None
        ekf.predict(dt_actual=dt, rot_consistency=rc)
    ekf.update(z, timestamp=now)


@dataclass
class Step:
    pos: int                              # row position in the prepared frame
    timestamp: Any
    ekf: VesselEKF                        # state AFTER this ping; use before advancing the walk
    segment_start: int
    ais: pd.DataFrame
    cfg: EKFConfig

    @cached_property
    def rot_consistency(self) -> Optional[float]:
        if not self.cfg.forecast_rot_consistency:
            return None
        return rot_consistency_at(self.ais, self.pos, self.segment_start)

    def forecast(self, minutes: int) -> Dict[str, Any]:
        return self.ekf.predict_future(minutes, reference_timestamp=self.timestamp,
                                       rot_consistency=self.rot_consistency)


def walk_vessel(ais: pd.DataFrame, cfg: Optional[EKFConfig] = None) -> Iterator[Step]:
    """One Step per post-warm-up ping. `ais` must come from prepare_pings()."""
    cfg = cfg or CONFIG
    A = constants.AIS
    times = ais[A.TIMESTAMP_COL].tolist()
    z_all = ais[[A.LAT_COL, A.LON_COL, A.SOG_COL, A.COG_COL]].to_numpy(dtype=float)
    ekf = VesselEKF(dt=cfg.initial_dt)
    start, n_seen = 0, 0

    for pos, now in enumerate(times):
        if cfg.reset_on_gap and ekf.initialized:
            gap = (now - ekf.prev_timestamp).total_seconds()
            if gap <= 0 or gap > cfg.gap_reset_seconds:
                ekf.reset()
                n_seen = 0
        if not ekf.initialized:
            start = pos
        advance(ekf, z_all[pos].copy(), now, ais, pos, start, cfg)
        n_seen += 1
        if n_seen > cfg.warmup_steps:
            yield Step(pos, now, ekf, start, ais, cfg)
