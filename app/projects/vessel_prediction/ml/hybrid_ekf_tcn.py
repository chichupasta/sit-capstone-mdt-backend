#!/usr/bin/env python3
"""
hybrid_ekf_tcn.py

Runs the EKF forward on a vessel's RAW AIS ping history for the baseline
(lat, lon) prediction at each horizon, gets the pytorch-tcn model's predicted
residual *correction curve* over the engineered-feature window, and adds the
two to produce the corrected trajectory, written to JSON.

Mirrors `apply_xgboost_residual_correction` / `finalize_xgb_correction` in
ekf.py, including the frame handling:

    TCN output (along_km, cross_km)  ->  metres  ->  [optional gating / cap]
      -> (d_lat, d_lon) via the EKF's predicted heading + latitude AT THE HORIZON
      -> corrected = EKF + (d_lat, d_lon)

Two inputs (they are different tables):
  * ais_df     raw pings, ONE row per ping (constants.AIS.* columns). This is
               what ekf_filter_vessel() consumes; feeding it the per-horizon
               feature table would replay every ping once per horizon.
  * feature_df the engineered-feature table the TCN was trained on
               (one row per ping per horizon, with a `minutes_ahead` column).

Sign convention: residual = actual - ekf_prediction, so corrected = EKF + residual.

Alignment: the TCN emits an (2, L) curve over the L most recent pings; its LAST
timestep is the fully-informed (causal) estimate for the current origin, so that
one vector corrects the EKF's future-horizon point. The full curve is kept in the
JSON (include_curve=True) for inspection.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch

import app.projects.vessel_prediction.constants as constants
from app.projects.vessel_prediction.ml.ekf import ekf_filter_vessel, _ekf_prediction_payload
from app.projects.vessel_prediction.ml.compare_shared_ekf import latest_rot_consistency
from app.projects.vessel_prediction.ml.gating import GatingParams, gate_along_cross_m, speed_ms_from_velocity
from app.projects.vessel_prediction.ml.residual_frame import along_cross_m_to_latlon
from app.projects.vessel_prediction.ml.tcn_checkpoint import LoadedTCN, load_tcn_checkpoint
from app.projects.vessel_prediction.ml.tcn_dataset import FAIRWAY_COL, FAIRWAY_FREQ_COL, NO_ZERO_FILL_COLS, NULL_FAIRWAY_KEY
from app.projects.vessel_prediction.ml.tcn_frame_features import frame_features

logger = logging.getLogger(__name__)
logging.getLogger("hybrid_ekf_tcn").setLevel(logging.ERROR)

DEFAULT_HORIZONS = (5, 10, 15)
STALE_FEATURE_TOLERANCE_S = 30.0
_VESSEL_KEY = constants.VESSEL_KEY_COL  # same key ekf.py uses on raw AIS frames


# --------------------------------------------------------------------------
# 1. Feature-window construction (must mirror tcn_dataset.py exactly)
# --------------------------------------------------------------------------

def _prepare_horizon_frame(
    feature_df: pd.DataFrame,
    minutes_ahead: int,
    loaded: LoadedTCN,
) -> pd.DataFrame:
    """
    FULL sorted history for one horizon with derived columns and the training null
    policy applied (forward-fill of the informative-null columns over the whole history).
    Everything `_build_feature_window` does BEFORE the trailing-window cut, exposed so the
    replay/report script can build many windows from one pass without re-deriving features.
    """
    ts_col = constants.POSTGRESQL.TIMESTAMP_COL
    df = feature_df[feature_df[constants.GROUND_TRUTH.MINUTES_AHEAD] == minutes_ahead].copy()
    df = df.sort_values(ts_col).reset_index(drop=True)

    if len(df) < loaded.seq_len:
        raise ValueError(
            f"Need >= {loaded.seq_len} historical pings for minutes_ahead={minutes_ahead}, "
            f"got {len(df)}."
        )

    ts = pd.to_datetime(df[ts_col])
    df["hour"]      = ts.dt.hour
    df["minute"]    = ts.dt.minute

    hdc = constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL
    hcc = constants.POSTGRESQL.HEADING_CONSISTENCY_COL
    tcc = constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL
    if all(c in df.columns for c in (hdc, hcc, tcc)):
        df[constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL] = df[hdc] * df[hcc] * df[tcc]

    # nearest_fairway_freq is derived: rebuild it from the TRAINED frequency map.
    if FAIRWAY_FREQ_COL in loaded.feature_cols and FAIRWAY_FREQ_COL not in df.columns:
        if FAIRWAY_COL in df.columns:
            raw = df[FAIRWAY_COL]
            key = raw.astype(str).where(raw.notna(), NULL_FAIRWAY_KEY)
            default = min(loaded.fairway_freq_map.values()) if loaded.fairway_freq_map else 0.0
            df[FAIRWAY_FREQ_COL] = key.map(loaded.fairway_freq_map).fillna(default)
        else:
            logger.warning("No %s column; %s set to 0.0", FAIRWAY_COL, FAIRWAY_FREQ_COL)
            df[FAIRWAY_FREQ_COL] = 0.0

    # Null policy identical to training: forward-fill the informative-null
    # columns over the full history, then 0-fill everything remaining.
    for c in NO_ZERO_FILL_COLS:
        if c in df.columns:
            df[c] = df[c].ffill()

    # Inputs in the TARGET frame (along/cross of the EKF's predicted course). Single source of truth
    # shared with tcn_dataset.py. Must run BEFORE the missing-column check below (these columns are
    # derived, not delivered by the feature builder) and AFTER the null policy, like in training.
    # frame_features() turns remaining NaNs into 0, matching the training 0-fill.
    ff = frame_features(
        df[constants.POSTGRESQL.VEL_X_COL].to_numpy(),
        df[constants.POSTGRESQL.VEL_Y_COL].to_numpy(),
        df[constants.GROUND_TRUTH.PRED_COG].to_numpy(),
        df[constants.GROUND_TRUTH.MINUTES_AHEAD].to_numpy(),
    )
    for k, v in ff.items():
        df[k] = v

    missing = [c for c in loaded.feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature_df is missing feature columns required by TCN: {missing}")

    return df

def _standardize_frame(df: pd.DataFrame, loaded: LoadedTCN) -> np.ndarray:
    """
    (T, C) standardized float32 model input for the rows of `df` (per-row, so it can be
    applied before or after cutting a window with identical results).
    """
    # `df` must come from _prepare_horizon_frame, which already derived the FRAME_FEATURES.
    X = df[loaded.feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    X = (X - loaded.norm_mean) / loaded.norm_std
    X = np.clip(X, -10.0, 10.0)
    return np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32, copy=False)


def _build_feature_window(
    feature_df: pd.DataFrame,
    minutes_ahead: int,
    loaded: LoadedTCN,
) -> tuple[np.ndarray, pd.Timestamp, pd.Series]:
    """
    Returns ((Channels, Sequence Length) standardized input, timestamp of the
    window's last ping, that last feature row) for one horizon, from the most recent `loaded.seq_len`
    pings.

    Preprocessing order matches training: derived columns and forward-fill are
    computed over the FULL horizon history first (`_prepare_horizon_frame`), and only then
    is the trailing window cut -- otherwise leading nulls in the window would become 0 here
    but have been forward-filled from earlier pings during training.
    """
    ts_col = constants.POSTGRESQL.TIMESTAMP_COL
    df = _prepare_horizon_frame(feature_df, minutes_ahead, loaded)
    df = df.iloc[-loaded.seq_len:]

    # Training rejects windows that span a data outage; do the same here.
    max_gap = pd.Timedelta(minutes=constants.MAX_GAP_MINUTES)
    gaps = pd.to_datetime(df[ts_col]).diff().dropna()
    if (gaps > max_gap).any():
        raise ValueError(
            f"Last {loaded.seq_len} pings for minutes_ahead={minutes_ahead} contain a gap "
            f"> {constants.MAX_GAP_MINUTES} min (max {gaps.max()}); the TCN was not trained "
            "on windows spanning outages."
        )

    last_ts = pd.to_datetime(df[ts_col].iloc[-1])
    last_row = df.iloc[-1]

    return _standardize_frame(df, loaded).T, last_ts, last_row  # (C, L)


# --------------------------------------------------------------------------
# 2. Core hybrid correction
# --------------------------------------------------------------------------

def predict_tcn_correction_curve(
    feature_df: pd.DataFrame,
    minutes_ahead: int,
    loaded: LoadedTCN,
) -> tuple[np.ndarray, pd.Timestamp, pd.Series]:
    """
    ((2, L) predicted [along_km, cross_km] curve, last-window timestamp, last feature row).
    """
    if loaded.target_frame != "along_cross_km":
        raise ValueError(f"Unsupported checkpoint target_frame={loaded.target_frame!r}")
    X, last_ts, last_row = _build_feature_window(feature_df, minutes_ahead, loaded)   # (C, L)
    X_t = torch.from_numpy(X).unsqueeze(0).to(loaded.device)                          # (1, C, L)

    with torch.no_grad():
        pred_scaled = loaded.model(X_t).squeeze(0).cpu().numpy()                      # (2, L)
    return loaded.unscale_targets(pred_scaled), last_ts, last_row                     # km


def _timestamps_agree(a, b, tol_s: float) -> bool:
    try:
        return abs((pd.to_datetime(a) - pd.to_datetime(b)).total_seconds()) <= tol_s
    except (TypeError, ValueError):   # naive vs aware etc. -- can't compare, don't block
        return True


def finalize_tcn_correction(
    along_km: float,
    cross_km: float,
    baseline: Dict[str, Any],
    minutes: int,
    vel_x: Optional[float] = None,
    vel_y: Optional[float] = None,
    gating_params: Optional[GatingParams] = None,
    max_correction_km: Optional[float] = None,
) -> Dict[str, Any]:
    """
    ONE implementation of: raw TCN (along, cross) km -> metres -> optional gating -> optional
    hard cap -> (d_lat, d_lon) at the EKF's horizon heading/latitude -> corrected position.
    Shared by run_hybrid_ekf_tcn (single vessel, live) and tcn_predict_and_report.py (replay)
    so the two cannot drift apart.  `baseline` is an `ekf.predict_future` dict.
    """
    a_m, c_m = float(along_km) * 1000.0, float(cross_km) * 1000.0
    raw_km = float(np.hypot(a_m, c_m)) / 1000.0

    heading_rad = float(baseline[constants.EKF.COG])     # EKF psi at the horizon (radians)
    lat_deg     = float(baseline[constants.EKF.LAT])
    lon_deg     = float(baseline[constants.EKF.LON])

    flags: Dict[str, Any] = {}
    if gating_params is not None:
        speed_ms = float(speed_ms_from_velocity(vel_x, vel_y))
        a_m, c_m, flags = gate_along_cross_m(a_m, c_m, gating_params, speed_ms, minutes, return_flags=True)
        a_m, c_m = float(a_m), float(c_m)
    if max_correction_km is not None:
        n_km = float(np.hypot(a_m, c_m)) / 1000.0
        if n_km > max_correction_km:
            s = max_correction_km / n_km
            a_m, c_m = a_m * s, c_m * s
            flags = {**flags, "hard_capped": True}

    d_lat, d_lon = along_cross_m_to_latlon(a_m, c_m, lat_deg, heading_rad)
    d_lat, d_lon = float(d_lat), float(d_lon)

    return {
        "baseline_lat": lat_deg, "baseline_lon": lon_deg,
        "raw_km": raw_km, "along_m": a_m, "cross_m": c_m,
        "d_lat": d_lat, "d_lon": d_lon,
        "lat": lat_deg + d_lat, "lon": lon_deg + d_lon,
        "flags": {k: bool(v) for k, v in flags.items()},
    }


def _hybrid_from_ekf(
    ekf_instance,
    rot_consistency,
    vessel_id,
    feature_df: pd.DataFrame,
    loaded: LoadedTCN,
    predict_minutes: Sequence[int],
    include_curve: bool,
    gp: Optional[GatingParams],
    max_correction_km: Optional[float],
) -> list:
    """
    Per-horizon hybrid entries from an already-filtered EKF instance.
    """

    predictions = []
    for mins in predict_minutes:
        baseline = ekf_instance.predict_future(
            mins, reference_timestamp=ekf_instance.prev_timestamp, rot_consistency=rot_consistency,
        )
        payload = _ekf_prediction_payload(baseline, mins)   # keys: constants.AIS.LAT_COL / LON_COL
        base_fields = {"baseline_lat": payload[constants.AIS.LAT_COL],
                       "baseline_lon": payload[constants.AIS.LON_COL]}
        
        try:
            curve, last_ts, last_row = predict_tcn_correction_curve(feature_df, mins, loaded)
            if not _timestamps_agree(last_ts, ekf_instance.prev_timestamp, STALE_FEATURE_TOLERANCE_S):
                raise ValueError(
                    f"feature window ends at {last_ts} but the EKF's last ping is "
                    f"{ekf_instance.prev_timestamp}; features are stale/misaligned"
                )
        except ValueError as e:
            logger.warning("Vessel %s +%dmin: TCN correction skipped (%s)", vessel_id, mins, e)
            predictions.append({**payload, **base_fields, "tcn_correction_applied": False,
                                "tcn_skip_reason": str(e)})
            continue

        fin = finalize_tcn_correction(
            curve[0, -1], curve[1, -1], baseline, mins,
            vel_x=last_row[constants.POSTGRESQL.VEL_X_COL] if gp is not None else None,
            vel_y=last_row[constants.POSTGRESQL.VEL_Y_COL] if gp is not None else None,
            gating_params=gp, max_correction_km=max_correction_km,
        )

        entry = {
            **payload,
            "baseline_lat": fin["baseline_lat"],
            "baseline_lon": fin["baseline_lon"],
            "tcn_raw_correction_km": fin["raw_km"],
            "tcn_correction_along_m": fin["along_m"],
            "tcn_correction_cross_m": fin["cross_m"],
            "tcn_correction_lat_deg": fin["d_lat"],
            "tcn_correction_lon_deg": fin["d_lon"],
            "tcn_gating_flags": fin["flags"],
            constants.AIS.LAT_COL: fin["lat"],      # corrected (overwrites the EKF value)
            constants.AIS.LON_COL: fin["lon"],
            "tcn_correction_applied": True,
            "tcn_correction_curve_len": int(curve.shape[1]),
        }
        if include_curve:
            entry["tcn_correction_curve_km"] = {
                "along": curve[0].astype(float).tolist(),
                "cross": curve[1].astype(float).tolist(),
            }
        predictions.append(entry)

    return predictions


def run_hybrid_ekf_tcn(
    ais_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    loaded: LoadedTCN,
    predict_minutes: Sequence[int] = DEFAULT_HORIZONS,
    vessel_id_col: str = _VESSEL_KEY,
    include_curve: bool = True,
    gating_params: Optional[Any] = None,
    max_correction_km: Optional[float] = None,
) -> Dict[str, Any]:
    """
    1. EKF baseline at each horizon (raw pings -> ekf_filter_vessel).
    2. TCN correction curve for that horizon's feature window.
    3. last step (along, cross) -> `finalize_tcn_correction` (optional gating, optional hard
       km cap, rotate to d_lat/d_lon) -> corrected = EKF + d.
    Horizons where the TCN cannot run (too little history, data gap, stale features, ...)
    fall back to the plain EKF prediction and are flagged tcn_correction_applied=False.
    """
    ais_df = ais_df.sort_values(constants.AIS.TIMESTAMP_COL)
    _filtered_df, ekf_instance = ekf_filter_vessel(ais_df, return_ekf=True)
    rot_consistency = latest_rot_consistency(ais_df)
    vessel_id   = ais_df[vessel_id_col].iloc[0]
    gp          = GatingParams.coerce(gating_params) if gating_params is not None else None
    predictions = _hybrid_from_ekf(ekf_instance, rot_consistency, vessel_id, feature_df, loaded,
                                   predict_minutes, include_curve, gp, max_correction_km)

    return {"vessel_id": str(vessel_id), "predictions": predictions}


def do_ekf_with_tcn(
    df: pd.DataFrame,
    feature_df: pd.DataFrame,
    loaded: LoadedTCN,
    minutes_ahead: Sequence[int] = DEFAULT_HORIZONS,
    settings=None,
    plot: bool = False,
    save: bool = False,
    save_path: str = "test_files/all_vessel_predictions.json",
    gating_params: Optional[Any] = None,
    max_correction_km: Optional[float] = None,
) -> Dict[str, Any]:
    """
    TCN counterpart of ekf.do_ekf_with_model: same inputs/outputs shape, TCN residual model
    instead of XGBoost. Returns {'trajectory': {...}, 'inRadians': ...} with `prediction`
    (EKF + TCN correction) and `prediction_ekf` (pure EKF), exactly as do_ekf_with_model does.
    Additive only: `trajectory['tcn']` holds per-horizon diagnostics (applied / skip reason /
    correction in metres).

    df          raw AIS pings, ONE row per ping (EKF input)
    feature_df  engineered-feature table the TCN was trained on (one row per ping per horizon)
    loaded      load_tcn_checkpoint(...) result -- load ONCE and reuse across vessels
    """
    from app.projects.vessel_prediction.ml import helper_functions as helper
    from app.projects.vessel_prediction.ml.ekf import GetVesselInitialInfo, GetVesselPastInfo

    df = helper.ensure_pandas(df=df).sort_values(constants.AIS.TIMESTAMP_COL)
    filtered_df, ekf_instance = ekf_filter_vessel(df=df, return_ekf=True)
    rot_consistency = latest_rot_consistency(df)
    gp = GatingParams.coerce(gating_params) if gating_params is not None else None
    vessel_id = df[constants.VESSEL_KEY_COL].iloc[0]

    entries = _hybrid_from_ekf(ekf_instance, rot_consistency, vessel_id, feature_df, loaded,
                               list(minutes_ahead), include_curve=False, gp=gp,
                               max_correction_km=max_correction_km)

    def _point(e: Dict[str, Any], lat: float, lon: float) -> Dict[str, Any]:
        return {
            'time_ahead': e['time_ahead'],
            'latitudeDegrees': lat,
            'longitudeDegrees': lon,
            'speed': e[constants.AIS.SOG_COL],
            'course': e[constants.AIS.COG_COL],
            'heading': e[constants.AIS.HOG_COL],
            'covariance': e['covariance'],
            'uncertainty_km': e['uncertainty_km'],
            'epochTime': e['epoch_time'],
        }

    initial = GetVesselInitialInfo(df=df)
    prediction     = [initial] + [_point(e, e[constants.AIS.LAT_COL], e[constants.AIS.LON_COL]) for e in entries]
    prediction_ekf = [initial] + [_point(e, e['baseline_lat'], e['baseline_lon']) for e in entries]

    # if plot:
    #     from plots import plot_ekf_vessel_route
    #     kw = dict(df=df, filtered_df=filtered_df, ekf_instance=ekf_instance, predictions=entries,
    #               pred_trajectory=ekf_instance.predict_trajectory(total_minutes=15))
    #     if settings is not None:
    #         kw.update(show_original=settings.show_original, show_filtered=settings.show_filtered,
    #                   show_predictions=settings.show_predictions, show_uncertainty=settings.show_uncertainty,
    #                   plot_2d=settings.plot_2d, plot_3d=settings.plot_3d)
    #     plot_ekf_vessel_route(**kw)

    payload = {
        'trajectory': {
            'vesselId': vessel_id,
            'vessel': {},
            'history': GetVesselPastInfo(df=filtered_df, minutes_before=15),
            'prediction': prediction,
            'prediction_ekf': prediction_ekf,
            'tcn': [{
                'minutes': m,
                'applied': bool(e.get('tcn_correction_applied')),
                'skip_reason': e.get('tcn_skip_reason'),
                'along_m': e.get('tcn_correction_along_m'),
                'cross_m': e.get('tcn_correction_cross_m'),
                'gating_flags': e.get('tcn_gating_flags'),
            } for m, e in zip(minutes_ahead, entries)],
        },
        'inRadians': constants.USE_COG_RADIANS,
    }
    if save:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info("Wrote TCN vessel predictions to %s", save_path)
    return payload


def hybrid_predictions_to_json(
    ais_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    loaded: LoadedTCN,
    predict_minutes: Sequence[int] = DEFAULT_HORIZONS,
    outdir: str = ".",
    vessel_id_col: str = _VESSEL_KEY,
    include_curve: bool = True,
    gating_params: Optional[Any] = None,
    max_correction_km: Optional[float] = None,
) -> str:
    payload = run_hybrid_ekf_tcn(
        ais_df, feature_df, loaded, predict_minutes=predict_minutes,
        vessel_id_col=vessel_id_col, include_curve=include_curve,
        gating_params=gating_params, max_correction_km=max_correction_km,
    )
    Path(outdir).mkdir(parents=True, exist_ok=True)
    outpath = Path(outdir) / f"{payload['vessel_id']}_hybrid_predictions.json"
    with open(outpath, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Wrote hybrid EKF+TCN predictions for %s to %s", payload["vessel_id"], outpath)
    return str(outpath)


def _read_any(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--ais-parquet", required=True,
                   help="Single-vessel RAW AIS pings, one row per ping (EKF input)")
    p.add_argument("--features-parquet", required=True,
                   help="Same vessel's engineered-feature table, one row per ping per horizon")
    p.add_argument("--tcn-checkpoint", required=True)
    p.add_argument("--predict-minutes", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    p.add_argument("--out-dir", default="hybrid_output")
    p.add_argument("--max-correction-km", type=float, default=None,
                   help="Hard cap on the TCN correction magnitude; default: uncapped")
    p.add_argument("--no-curve", action="store_true", help="Omit the full correction curve from JSON")
    args = p.parse_args(argv)

    loaded = load_tcn_checkpoint(args.tcn_checkpoint)
    hybrid_predictions_to_json(
        _read_any(args.ais_parquet), _read_any(args.features_parquet), loaded,
        predict_minutes=args.predict_minutes, outdir=args.out_dir,
        include_curve=not args.no_curve, max_correction_km=args.max_correction_km,
    )


if __name__ == "__main__":
    pass  # removed: logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
