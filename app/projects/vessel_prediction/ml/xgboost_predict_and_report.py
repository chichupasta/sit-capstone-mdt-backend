#!/usr/bin/env python3
"""
xgboost_predict_and_report.py

Loads a trained XGBoost residual model and runs it through the EKF pipeline,
generating a report comparing EKF-only vs XGBoost-corrected predictions.

This uses the actual EKF + XGBoost pipeline (do_ekf_with_model) to generate
predictions, then evaluates them against ground truth.

Usage:
    python xgboost_predict_and_report.py \
        --ground-truth data/ground_truth.parquet \
        --raw-ais data/raw_ais.parquet \
        --model models/residual_xgb.json \
        --report-out reports/xgb_ekf_report.json \
        --output-csv predictions/ekf_comparison.csv
"""
# Imports
import json
import os
import gc

from dataclasses import asdict, replace

from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
import polars as pl
import joblib
import warnings
warnings.filterwarnings('ignore')

# Local Imports
from app.projects.vessel_prediction import constants
from app.projects.vessel_prediction.ml import metrics
from app.projects.vessel_prediction.ml import compare_shared_ekf


from app.projects.vessel_prediction.ml.ekf import (
    build_xgb_correction_context,
    finalize_xgb_correction,
    _rows_to_model_input,
    _empty_correction_diagnostics,
    compute_raw_rot_ang_accel_from_df,
    fetch_fairway_and_traffic_features,
    fetch_fairway_and_traffic_features_single
)
from app.projects.vessel_prediction.ml.model_io import load_model_bundle

# Database (v5 opened a connection at IMPORT time via a module-level `db = Database()`;
# it is created inside generate_ekf_prediction_report() now)
from app.db import Database
# db = Database()

# Debug
import logging
logger = logging.getLogger(__name__)

ROT_BUCKET_NAMES                = list(metrics.TURN_BUCKET_NAMES)     # thresholds live in metrics.py (one definition)

LOG_EVERY: int = 25


def load_ground_truth_folder_polars(path: str) -> pl.LazyFrame:
    """
    Lazily scan a ground-truth parquet/csv file or a folder of parquet files (no import of the trainer needed).
    """
    p = Path(path)
    if p.is_file():
        if p.suffix == ".parquet":
            return pl.scan_parquet(p)
        if p.suffix == ".csv":
            return pl.scan_csv(p)
        raise ValueError(f"Unsupported file type: {p.suffix}")
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files found in {p}")
        return pl.scan_parquet([str(f) for f in files])
    raise FileNotFoundError(f"{p} does not exist.")


def _find_closest_gt_idx(
    timestamps_sorted: np.ndarray,
    target_time,
    tolerance: "pd.Timedelta",
) -> Optional[int]:
    """
    O(log n) closest-timestamp lookup via binary search, used to match a
    prediction origin against a per-vessel/per-horizon ground truth slice.
    `timestamps_sorted` must be a sorted numpy datetime64 array.

    Same approach as ResidualGroundTruthGenerator._find_closest_idx in
    residual_error.py -- replaces an O(n) boolean-mask filter + idxmin scan
    (previously re-run for every origin timestamp x horizon combination)
    with a binary search.
    """
    if len(timestamps_sorted) == 0:
        return None

    target = np.datetime64(target_time)
    pos = np.searchsorted(timestamps_sorted, target)

    candidates = []
    if pos < len(timestamps_sorted):
        candidates.append(pos)
    if pos > 0:
        candidates.append(pos - 1)

    if not candidates:
        return None

    tol_seconds = tolerance.total_seconds()
    best_idx = None
    best_diff = None
    for c in candidates:
        diff = abs((timestamps_sorted[c] - target) / np.timedelta64(1, "s"))
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_idx = c

    if best_idx is not None and best_diff <= tol_seconds:
        return best_idx
    return None


def load_trained_model(model_path: str, meta_path: Optional[str] = None):
    """Backward-compatible (model, feature_names, category_maps).  Prefer model_io.load_model_bundle(), which also
    returns the gating params and the frame / null-policy contract read off the model."""
    bundle = load_model_bundle(model_path, meta_path)
    return bundle.model, bundle.feature_names, bundle.category_maps


def load_hard_turn_sign_model(model_path: str = None):
    """
    Load trained XGBoost model and metadata.
    Handles both native XGBoost and joblib-saved models.
    """
    if model_path.endswith(".joblib"):
        bundle = joblib.load(model_path)
        return bundle
    
    raise FileNotFoundError(f"Model file not found or not .joblib: {model_path}")

def generate_ekf_prediction_report(
    ground_truth_path: str,
    raw_ais_path: str, # This is the interpolated, evenly-spaced AIS data
    model_path: str,
    meta_path: str,
    report_out: str,
    output_csv: Optional[str] = None,
    log_file: Optional[str] = None,
    minutes_ahead: List[int] = [5, 10, 15],
    max_vessels: Optional[int] = None,  # For testing with a subset
    max_timestamps_per_vessel: Optional[int] = None,  # NEW: For testing
    warmup_steps: Optional[int] = None,         # None -> shared_ekf.CONFIG
    gap_reset_seconds: Optional[float] = None,  # None -> shared_ekf.CONFIG
    gating_mode: str = "production",    # production | deadband_only | ungated | ekf_only  (see gating.GATING_MODES)
    gating_override: Optional[dict] = None,   # replay with different deadband / cap than the bundle's, without retraining
) -> Dict[str, Any]:
    """
    Generate comprehensive report comparing EKF-only vs XGBoost-corrected predictions.
    
    This uses the GROUND TRUTH data to know what the actual positions were at each
    prediction horizon, and runs the EKF on the RAW AIS data to generate predictions.
    """
    
    # Setup logging
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        logger.addHandler(file_handler)
        logger.info(f"Logging to file: {log_file}")

    overrides = {k: v for k, v in (("warmup_steps", warmup_steps), ("gap_reset_seconds", gap_reset_seconds))
                 if v is not None}
    ekf_cfg = replace(compare_shared_ekf.CONFIG, **overrides)
    warmup_steps = ekf_cfg.warmup_steps
    logger.info(f"EKF config: {asdict(ekf_cfg)}")

    # Load model
    logger.info("Loading trained model...")
    bundle = load_model_bundle(model_path, meta_path)
    model, feature_names, category_maps = bundle.model, bundle.feature_names, bundle.category_maps
    gating_params = gating_override if gating_override is not None else bundle.gating
    logger.info(f"Model loaded: {bundle.describe()} | replay gating_mode={gating_mode} gating={gating_params if isinstance(gating_params, dict) else gating_params.to_dict()}")

    db = Database()
    
    # Load ground truth (contains residuals, actual positions, and some features)
    logger.info(f"Loading ground truth from {ground_truth_path}...")
    ground_truth    = load_ground_truth_folder_polars(ground_truth_path)
    ground_truth_pd = ground_truth.collect().to_pandas()
    logger.info(f"Loaded the ground truth as pandas")

    del ground_truth
    gc.collect()

    vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL

    # Pre-partition ground truth by vessel once. dict(tuple(...)) materializes
    # every group up front so each vessel lookup below is O(1) instead of a
    # fresh filter over the whole table.
    ground_truth_groups     = dict(tuple(ground_truth_pd.groupby(vessel_col, sort=False)))
    ground_truth_vessels    = list(ground_truth_groups.keys())
    logger.info(f"Found {len(ground_truth_vessels)} vessels in ground truth")

    del ground_truth_pd
    gc.collect()

    # Load raw AIS data (interpolated, evenly-spaced)
    logger.info(f"Loading raw AIS data from {raw_ais_path}...")
    if raw_ais_path.endswith(".parquet"):
        raw_ais_df = pl.read_parquet(raw_ais_path)
    else:
        raw_ais_df = pl.read_csv(raw_ais_path)
    
    # Convert to pandas for EKF processing
    raw_ais_pd = raw_ais_df.to_pandas()
    logger.info(f"Loaded the raw ais pings as pandas")

    del raw_ais_df
    gc.collect()
    
    # Ensure timestamp column is datetime
    raw_ais_pd[constants.AIS.TIMESTAMP_COL] = pd.to_datetime(raw_ais_pd[constants.AIS.TIMESTAMP_COL])
    
    # Pre-partition raw AIS by vessel once too, sorted and with a clean
    # 0..n-1 positional index (needed later so we can look up rows by
    # position instead of re-filtering by timestamp on every ping).
    # Previously: `raw_ais_pd[raw_ais_pd[VESSEL_KEY_COL] == vessel_key]` was
    # run per vessel and scanned the ENTIRE raw AIS table (all vessels)
    # every time -- O(n_vessels * total_ais_rows).
    raw_ais_groups = {
        key: compare_shared_ekf.prepare_pings(group)
        for key, group in raw_ais_pd.groupby(constants.VESSEL_KEY_COL, sort=False)
    }

    del raw_ais_pd
    gc.collect()

    # Optional: limit vessels for testing
    if max_vessels is not None:
        ground_truth_vessels = ground_truth_vessels[:max_vessels]
        logger.info(f"Limited to {len(ground_truth_vessels)} vessels for testing")
    
    # Store results for each vessel
    all_predictions = []

    # Track NaN sources
    nan_sources = {
        'gt_match_missing': 0,
        'ekf_pred_missing': 0,
        'gt_lat_lon_nan':   0,
        'ekf_lat_lon_nan':  0,
        'xgb_lat_lon_nan':  0,
    }

    empty_pipeline_diagnostics = _empty_correction_diagnostics


    pipeline_diagnostics = {
        str(horizon): empty_pipeline_diagnostics()
        for horizon in minutes_ahead
    }

    pipeline_diagnostics["overall"] = empty_pipeline_diagnostics()
    
    # Process each vessel
    for idx, vessel_key in enumerate(ground_truth_vessels):
        logger.info(f"Processing vessel {idx+1}/{len(ground_truth_vessels)}: {vessel_key}")

        vessel_ais = None
        vessel_gt  = None
        ekf        = None
        
        lats       = []
        lons       = []

        try:
            # Get raw AIS data for this vessel (pre-grouped, already sorted
            # with a 0..n-1 positional index -- see setup above)
            # vessel_ais = raw_ais_groups.get(vessel_key)
            vessel_ais = raw_ais_groups.pop(vessel_key, None)

            if vessel_ais is None or len(vessel_ais) < 5:
                n = 0 if vessel_ais is None else len(vessel_ais)
                logger.warning(f"Vessel {vessel_key} has only {n} AIS points, skipping")
                continue
            
            # Get ground truth for this vessel (pre-grouped above)
            # vessel_gt = ground_truth_groups.get(vessel_key)
            vessel_gt = ground_truth_groups.pop(vessel_key, None)

            if vessel_gt is None or len(vessel_gt) == 0:
                logger.warning(f"Vessel {vessel_key} not found in ground truth, skipping")
                continue

            # Pre-index ground truth by horizon ONCE per vessel: parse
            # timestamps once (not on every origin x horizon lookup) and
            # split/sort per minutes_ahead bucket so matching below is a
            # binary search instead of a full boolean-mask scan + idxmin.
            origin_ts_col = constants.POSTGRESQL.TIMESTAMP_COL
            vessel_gt = vessel_gt.copy()
            vessel_gt[origin_ts_col] = pd.to_datetime(vessel_gt[origin_ts_col])

            # We need enough future data for the maximum prediction horizon
            max_horizon_minutes = max(minutes_ahead)
            # min_timestamp = vessel_ais[constants.AIS.TIMESTAMP_COL].min()
            max_timestamp = vessel_ais[constants.AIS.TIMESTAMP_COL].max()
            horizon_cutoff = max_timestamp - pd.Timedelta(minutes=max_horizon_minutes)

            # A row is only usable as a *prediction origin* if (a) lat/lon/sog/cog
            # are all present and (b) there is enough future data left to evaluate
            # every horizon. Rows failing (a) still get walked below -- they force
            # an EKF reset instead of an update -- but they can never be an origin.
            has_future_data = vessel_ais[constants.AIS.TIMESTAMP_COL] <= horizon_cutoff
            
            # obs_is_valid = vessel_ais.apply(_is_valid_ais_observation, axis=1)
            obs_is_valid = compare_shared_ekf.valid_mask(vessel_ais)

            candidate_origin_mask = has_future_data & obs_is_valid

            # Rough upfront eligibility check -- a cheap guard against spending
            # time on vessels with too little usable data. The REAL number of
            # evaluated origins can be lower than this once per-reset warmup is
            # accounted for below (a NaN row or a time gap re-arms the warmup
            # counter), so treat this as an estimate, not the final count.
            approx_eligible_origins = max(0, int(candidate_origin_mask.sum()) - warmup_steps)

            # Skip vessels that don't have enough usable prediction origins.
            MIN_ELIGIBLE_PINGS = 100

            if approx_eligible_origins < MIN_ELIGIBLE_PINGS:
                logger.info(
                    f"Skipping vessel {vessel_key}: "
                    f"~{approx_eligible_origins} eligible prediction origins "
                    f"(minimum {MIN_ELIGIBLE_PINGS})"
                )
                continue

            logger.info(
                f"Vessel {vessel_key}: "
                f"~{approx_eligible_origins} eligible prediction origins"
            )

            gt_by_horizon = {}
            for _minutes in minutes_ahead:
                _sub = vessel_gt[vessel_gt[constants.GROUND_TRUTH.MINUTES_AHEAD] == _minutes]
                _sub = _sub.sort_values(origin_ts_col).reset_index(drop=True)
                gt_by_horizon[_minutes] = {
                    "df": _sub,
                    "ts": _sub[origin_ts_col].to_numpy(),
                }
            
            # --- SEQUENTIAL EKF PROCESSING ---
            candidate_positions = vessel_ais.index[candidate_origin_mask].tolist()

            # Optional: limit timestamps for testing
            if max_timestamps_per_vessel is not None:
                candidate_positions = candidate_positions[:max_timestamps_per_vessel]

            # Batch-prefetch geo/traffic features for every candidate origin
            # position up front. Rows with NaN lat/lon are excluded from this
            # batch by construction (candidate_origin_mask requires obs_is_valid)
            # -- feeding NaN into ST_MakePoint silently produces an invalid
            # geometry and a bogus "nearest fairway" match, which was the root
            # cause of the fairway/traffic features going wrong for these vessels.
            lats = vessel_ais.loc[candidate_positions, constants.AIS.LAT_COL].tolist()
            lons = vessel_ais.loc[candidate_positions, constants.AIS.LON_COL].tolist()

            geo_feature_lookup: Dict[int, dict] = {}
            if candidate_positions:
                lats_arr = np.asarray(lats, dtype=float)
                lons_arr = np.asarray(lons, dtype=float)
                bad_mask = (
                    ~np.isfinite(lats_arr) | ~np.isfinite(lons_arr)
                    | (lats_arr < -90) | (lats_arr > 90)
                    | (lons_arr < -180) | (lons_arr > 180)
                )
                
                if bad_mask.any():
                    for ri in np.asarray(candidate_positions)[bad_mask]:
                        logger.error("BAD COORDS: row_idx=%s", ri)
                    keep = ~bad_mask
                    candidate_positions = list(np.asarray(candidate_positions)[keep])
                    lats = list(lats_arr[keep])
                    lons = list(lons_arr[keep])
                
                with db.cursor() as (conn, cur):
                    geo_feature_lookup = fetch_fairway_and_traffic_features(
                        cur, candidate_positions, lats, lons
                    )

            # The walk itself (reset on invalid obs / time gap, warm-up) is in
            # shared_ekf.walk_vessel; it yields only warmed-up pings.
            origin_idx = -1  # counts EVALUATED (warmed-up) origins, for logging only

            # --- Phase 1: sequential EKF walk. Builds feature rows via
            # `build_xgb_correction_context` but does NOT call the model --
            # every origin's rows get stashed in `pending_origins` /
            # `regressor_rows` / `clf_rows` and scored in ONE batched call
            # per vessel in Phase 2 below (fix #4).
            pending_origins: List[Dict[str, Any]] = []
            regressor_rows: List[Tuple[int, int, dict]] = []  # (pending_idx, minutes, feature_row)
            # clf_rows: List[Tuple[int, int, dict]] = []         # (pending_idx, minutes, feature_row)

            with db.cursor() as (conn, cur):
                for step in compare_shared_ekf.walk_vessel(vessel_ais, ekf_cfg):
                    vessel_ais_pos = step.pos
                    origin_timestamp = step.timestamp
                    segment_start_pos = step.segment_start
                    ekf = step.ekf
                    current_row = vessel_ais.iloc[vessel_ais_pos]


                    # Enough warmup, but not enough future data left to evaluate
                    # any horizon from here -- the EKF state above still gets
                    # updated (so it stays warm for later rows), we just don't
                    # emit a prediction for this particular row.
                    if not has_future_data.iloc[vessel_ais_pos]:
                        continue

                    origin_idx += 1
                    if origin_idx % LOG_EVERY == 0:  # Log progress every n origins
                        logger.info(f"  Processing origin {origin_idx+1}: {origin_timestamp}")

                    # --- Now we have a current EKF state at this timestamp ---
                    # Compute features for XGBoost using current state.
                    # Every downstream feature function (compute_raw_rot_ang_accel_from_df,
                    # compute_raw_accel_from_df, compute_rot_consistency,
                    # compute_raw_rot_slope_from_df, and compute_raw_features_from_df's
                    # target-timestamp lookup) only ever reads the trailing
                    # `.tail(<=8)` rows. The window is also clamped to
                    # `segment_start_pos` so it never crosses the reset boundary
                    # into rows from before the last NaN/gap.
                    FEATURE_LOOKBACK_ROWS = 10  # >= max window used by any feature fn (7)
                    window_start = max(0, vessel_ais_pos - FEATURE_LOOKBACK_ROWS + 1, segment_start_pos)
                    data_up_to_now = vessel_ais.iloc[window_start:vessel_ais_pos + 1]

                    try:
                        # Compute ROT using raw method
                        rot_now, _ = compute_raw_rot_ang_accel_from_df(data_up_to_now)
                        
                        # Get EKF predictions for all horizons
                        ekf_predictions = {}
                        for minutes in minutes_ahead:
                            try:
                                pred = step.forecast(minutes)
                                ekf_predictions[minutes] = pred
                            except Exception as e:
                                logger.warning(f"Prediction failed for +{minutes}min at {origin_timestamp}: {e}")
                                break
                        
                        if not ekf_predictions:
                            continue

                        # ekf_predictions is a dict[int, dict[str, float/...]] of
                        # plain scalars -- deepcopy's generic memoization/pickling
                        # machinery is significant overhead per-ping for something
                        # this shallow. A manual rebuild of just the two levels
                        # we actually mutate (top dict + each inner dict) is
                        # equivalent here and much faster.
                        ekf_only_predictions = {k: dict(v) for k, v in ekf_predictions.items()}

                        # Build (but don't yet score) the XGBoost correction
                        # features for this origin. Model calls happen once,
                        # batched across every origin in this vessel, below.
                        context = None
                        if model is not None:
                            try:
                                extra_payload = geo_feature_lookup.get(vessel_ais_pos)
                                if extra_payload is None:
                                    # Not covered by the batch prefetch above
                                    # (e.g. trimmed out by max_timestamps_per_vessel) --
                                    # fetch it for just this one point instead of
                                    # failing the whole origin.
                                    extra_payload = fetch_fairway_and_traffic_features_single(
                                        cur,
                                        current_row[constants.AIS.LAT_COL],
                                        current_row[constants.AIS.LON_COL],
                                    )
                                    geo_feature_lookup[vessel_ais_pos] = extra_payload

                                context = build_xgb_correction_context(
                                    df=data_up_to_now,
                                    ekf_instance=ekf,
                                    feature_names=feature_names,
                                    minutes_ahead=minutes_ahead,
                                    prediction_timestamp=origin_timestamp,
                                    extra_payload=extra_payload,
                                    ekf_predictions=ekf_predictions,  # Pass pre-computed
                                    gating_params=gating_params,
                                    gating_mode=gating_mode,
                                )
                            except Exception as e:
                                logger.warning(f"XGBoost feature build failed at {origin_timestamp}: {e}")
                                logger.exception(
                                    "XGBoost feature build failed at %s",
                                    origin_timestamp,
                                )
                                context = None

                        pending_idx = len(pending_origins)
                        pending_origins.append({
                            "origin_timestamp": origin_timestamp,
                            "origin_idx": origin_idx,
                            "rot_now": rot_now,
                            "ekf_only_predictions": ekf_only_predictions,
                            "context": context,
                        })

                        if context is not None:
                            for minutes, ctx in context["per_horizon"].items():
                                if ctx["skip"]:
                                    continue
                                regressor_rows.append((pending_idx, minutes, ctx["feature_row"]))

                    finally:
                        del data_up_to_now

                    # if origin_idx % 100 == 0:
                    #     gc.collect()

            # --- Phase 2: ONE batched model call per vessel instead of one
            # (or three) tiny calls per origin. `regressor_rows`/`clf_rows`
            # collect every non-skipped horizon across every origin in this
            # vessel's walk above. ---
            residual_lookup: Dict[Tuple[int, int], np.ndarray] = {}

            if regressor_rows:
                X = _rows_to_model_input(
                    [r[2] for r in regressor_rows], feature_names, category_maps, model=model
                )
                residual_preds = model.predict(X)
                for (p_idx, minutes, _), pred in zip(regressor_rows, residual_preds):
                    residual_lookup[(p_idx, minutes)] = pred

            logger.info(
                f"Vessel {vessel_key}: batched {len(regressor_rows)} regressor rows "
                f"{len(pending_origins)} origins (was up to "
                f"{len(pending_origins) * len(minutes_ahead)} separate model calls)"
            )

            diagnostic_max_keys = ["max_raw_residual_km", "hard_turn_max_raw_residual_km"]
            diagnostic_sum_keys = [k for k in _empty_correction_diagnostics() if k not in diagnostic_max_keys]

            # --- Phase 3: finalize each origin's correction (using the
            # batched predictions above) and match it against ground truth.
            for pending_idx, rec in enumerate(pending_origins):
                origin_timestamp    = rec["origin_timestamp"]
                origin_idx          = rec["origin_idx"]
                rot_now             = rec["rot_now"]
                ekf_only_predictions = rec["ekf_only_predictions"]
                context             = rec["context"]

                ekf_predictions = dict(ekf_only_predictions)

                if context is not None:
                    try:
                        residual_by_minutes = {
                            m: residual_lookup[(pending_idx, m)]
                            for m in minutes_ahead
                            if (pending_idx, m) in residual_lookup
                        }

                        corrected, prediction_diagnostics = finalize_xgb_correction(
                            context=context,
                            model=model,
                            feature_names=feature_names,
                            category_maps=category_maps,
                            residual_by_minutes=residual_by_minutes,
                        )

                        # ---------------------------------------------------------
                        # Accumulate diagnostics PER HORIZON (and into "overall")
                        # ---------------------------------------------------------
                        for horizon_key, horizon_diag in prediction_diagnostics.items():
                            for key in diagnostic_sum_keys:
                                pipeline_diagnostics[horizon_key][key] += horizon_diag.get(key, 0)
                                pipeline_diagnostics["overall"][key] += horizon_diag.get(key, 0)

                            for key in diagnostic_max_keys:
                                pipeline_diagnostics[horizon_key][key] = max(
                                    pipeline_diagnostics[horizon_key][key],
                                    horizon_diag.get(key, 0.0),
                                )
                                pipeline_diagnostics["overall"][key] = max(
                                    pipeline_diagnostics["overall"][key],
                                    horizon_diag.get(key, 0.0),
                                )

                        # Use corrected predictions
                        for minutes in minutes_ahead:
                            if minutes in corrected:
                                ekf_predictions[minutes] = corrected[minutes]
                    except Exception as e:
                        logger.warning(f"XGBoost correction failed at {origin_timestamp}: {e}")
                        logger.exception(
                            "XGBoost correction failed at %s",
                            origin_timestamp,
                        )
                        # Continue with EKF-only predictions

                # --- Compare predictions with ground truth ---
                for minutes in minutes_ahead:
                    pred = ekf_predictions.get(minutes)
                    if pred is None:
                        nan_sources['ekf_pred_missing'] += 1
                        continue

                    # Find corresponding ground truth via the pre-built
                    # per-horizon index (binary search, O(log n)) instead of
                    # re-parsing timestamps and boolean-mask scanning the
                    # full per-vessel ground truth table on every lookup.
                    TIME_MATCH_TOLERANCE = pd.Timedelta(seconds=5)

                    gt_entry = gt_by_horizon.get(minutes)
                    gt_row = None
                    if gt_entry is not None and len(gt_entry["df"]) > 0:
                        closest_pos = _find_closest_gt_idx(
                            gt_entry["ts"], origin_timestamp, TIME_MATCH_TOLERANCE
                        )
                        if closest_pos is not None:
                            gt_row = gt_entry["df"].iloc[closest_pos]

                    if gt_row is None:
                        nan_sources['gt_match_missing'] += 1
                        continue

                    # Get EKF-only prediction (before correction)
                    ekf_pred = ekf_only_predictions.get(minutes)
                    ekf_lat = ekf_pred.get(constants.EKF.LAT, np.nan) if ekf_pred else np.nan
                    ekf_lon = ekf_pred.get(constants.EKF.LON, np.nan) if ekf_pred else np.nan

                    # Get corrected prediction (may be same as EKF if no correction)
                    xgb_lat = pred.get(constants.EKF.LAT, ekf_lat)
                    xgb_lon = pred.get(constants.EKF.LON, ekf_lon)

                    # Track NaNs
                    actual_lat = gt_row.get(constants.GROUND_TRUTH.ACTUAL_LAT, np.nan)
                    actual_lon = gt_row.get(constants.GROUND_TRUTH.ACTUAL_LON, np.nan)

                    if pd.isna(actual_lat) or pd.isna(actual_lon):
                        nan_sources['gt_lat_lon_nan'] += 1
                        continue
                    if pd.isna(ekf_lat) or pd.isna(ekf_lon):
                        nan_sources['ekf_lat_lon_nan'] += 1
                        continue
                    if pd.isna(xgb_lat) or pd.isna(xgb_lon):
                        nan_sources['xgb_lat_lon_nan'] += 1
                        continue

                    # Build result row
                    result_row = {
                        'vessel_key': vessel_key,
                        'minutes_ahead': minutes,
                        'origin_timestamp': origin_timestamp,
                        'origin_index': origin_idx,

                        # Ground truth
                        'actual_lat': actual_lat,
                        'actual_lon': actual_lon,

                        # EKF-only prediction (pre-correction)
                        'ekf_lat': ekf_lat,
                        'ekf_lon': ekf_lon,

                        # XGBoost-corrected prediction
                        'xgb_lat': xgb_lat,
                        'xgb_lon': xgb_lon,

                        # Uncertainty
                        'uncertainty_km': pred.get(constants.EKF.UNCERTAINTY_KM, np.nan),

                        # Ground truth features
                        'residual_lat_gt':  gt_row.get(constants.GROUND_TRUTH.RESIDUAL_LAT, np.nan),
                        'residual_lon_gt':  gt_row.get(constants.GROUND_TRUTH.RESIDUAL_LON, np.nan),
                        'rot':              gt_row.get(constants.POSTGRESQL.ROT_COL, np.nan),
                        'ang_accel':        gt_row.get(constants.POSTGRESQL.ANG_ACCEL_COL, np.nan),
                        'vel_x':            gt_row.get(constants.POSTGRESQL.VEL_X_COL, np.nan),
                        'vel_y':            gt_row.get(constants.POSTGRESQL.VEL_Y_COL, np.nan),
                        'accel':            gt_row.get(constants.POSTGRESQL.ACCEL_COL, np.nan),
                    }

                    result_row['rot'] = rot_now

                    all_predictions.append(result_row)

            del pending_origins, regressor_rows, residual_lookup

        except Exception as e:
            logger.error(f"Error processing vessel {vessel_key}: {e}")

            if lats and lons:
                logger.info(
                    "Vessel %s: lat=[%.6f, %.6f], lon=[%.6f, %.6f]",
                    vessel_key, min(lats), max(lats), min(lons), max(lons),
                )

            import traceback
            traceback.print_exc()
            continue

        finally:
            # Release vessel-specific objects
            del vessel_ais
            del vessel_gt
            del ekf

            # Periodically run GC rather than on every vessel
            if (idx + 1) % 10 == 0:
                gc.collect()
    
    # Convert to DataFrame and generate report (unchanged)
    if not all_predictions:
        logger.error("No predictions were generated!")
        return {}
    
    df_results = pd.DataFrame(all_predictions)
    logger.info(f"Generated {len(df_results)} prediction rows")

    del ground_truth_groups, raw_ais_groups
    gc.collect()
    
    # Errors, better/worse/tied and the turn bucket: one implementation (metrics.py) shared with evaluate_model.py
    df_results = metrics.add_replay_errors(df_results)
    
    # Save detailed results (unchanged)
    if output_csv:
        logger.info(f"Saving detailed predictions to {output_csv}")
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df_results.to_csv(output_csv, index=False)
        logger.info(f"Detailed predictions saved to {output_csv}")
    
    # Generate and save report (unchanged)
    report = generate_report_from_results(df_results)
    report['model'] = {"path": model_path, "contract": bundle.describe(), "gating_mode": gating_mode,
                       "gating": gating_params if isinstance(gating_params, dict) else gating_params.to_dict()}

    report['ekf_config'] = asdict(ekf_cfg)

    # Add NaN sources to the report for auditing
    report['nan_sources'] = nan_sources

    def finalize_pipeline_diagnostics(diag):
        n = diag["hard_turn_n"]
        n_valid = diag["hard_turn_n_valid"]

        diag["hard_turn_deadbanded_pct"] = 100.0 * diag["hard_turn_n_deadbanded"] / n if n > 0 else None
        diag["hard_turn_capped_pct"]     = 100.0 * diag["hard_turn_n_capped"] / n if n > 0 else None
        diag["hard_turn_mean_raw_residual_km"]   = diag["hard_turn_raw_residual_km_sum"] / n_valid if n_valid > 0 else None
        diag["hard_turn_mean_gated_residual_km"] = diag["hard_turn_gated_residual_km_sum"] / n_valid if n_valid > 0 else None

        return diag

    for horizon in minutes_ahead:
        pipeline_diagnostics[str(horizon)] = finalize_pipeline_diagnostics(
            pipeline_diagnostics[str(horizon)]
        )

    pipeline_diagnostics["overall"] = finalize_pipeline_diagnostics(
        pipeline_diagnostics["overall"]
    )

    report["pipeline_diagnostics"] = pipeline_diagnostics
    
    Path(report_out).parent.mkdir(parents=True, exist_ok=True)
    with open(report_out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Report saved to {report_out}")
    
    print_report_summary(report)
    
    # return report


position_error_km = metrics.position_error_km      # kept as a module-level name for callers that imported it from here


def _legacy_v5_1_view(rep: Dict[str, Any]) -> Dict[str, Any]:
    """
    The v5_1 report's key names (overall_improvement_pct, per_horizon_metrics, per_turn_bucket_metrics,
    per_ekf_error_bucket_metrics ...) computed from the unified report, so an old consumer keeps working.
    Dropped: *_std_error_km.  New in the main body: vessel-clustered CIs, regret / >10-250 m thresholds,
    gross gain vs gross harm, uncertainty terciles.
    """
    def block(s: Dict[str, float], with_median: bool = False) -> Dict[str, Any]:
        out = {
            "n_samples": s.get("n", 0),
            "n_ekf_error_nan": s.get("n_nan", 0), "n_xgb_error_nan": s.get("n_nan", 0),
            "ekf_mean_error_km": s.get("ekf_mean_km"), "xgb_mean_error_km": s.get("mean_km"),
            "improvement_pct": s.get("improvement_pct"),
            "pct_better_than_ekf": s.get("pct_better"), "pct_worse_than_ekf": s.get("pct_worse"),
            "pct_tied_with_ekf": s.get("pct_tied"),
        }
        if with_median:
            out.update(ekf_median_error_km=s.get("ekf_median_km"), xgb_median_error_km=s.get("median_km"))
        return out

    o = rep["overall"]
    legacy: Dict[str, Any] = {
        "n_samples": rep.get("n_samples", o.get("n")), "n_vessels": rep.get("n_vessels"),
        "ekf_mean_error_km": o.get("ekf_mean_km"), "ekf_median_error_km": o.get("ekf_median_km"), "ekf_p95_error_km": o.get("ekf_p95_km"),
        "xgb_mean_error_km": o.get("mean_km"), "xgb_median_error_km": o.get("median_km"), "xgb_p95_error_km": o.get("p95_km"),
        "overall_improvement_pct": o.get("improvement_pct"),
        "pct_better_than_ekf": o.get("pct_better"), "pct_worse_than_ekf": o.get("pct_worse"), "pct_tied_with_ekf": o.get("pct_tied"),
        "n_ekf_error_nan": o.get("n_nan", 0), "n_xgb_error_nan": o.get("n_nan", 0),
        "per_horizon_metrics": {h: block(s, with_median=True) for h, s in rep.get("per_horizon", {}).items()},
    }
    for h, s in legacy["per_horizon_metrics"].items():
        s.pop("n_ekf_error_nan", None); s.pop("n_xgb_error_nan", None)
    if "per_turn_bucket" in rep:
        legacy["per_turn_bucket_metrics"] = {f"bucket_{k}": block(s) for k, s in rep["per_turn_bucket"].items()}
    key = "per_ekf_error_bucket__outcome_conditioned"
    if key in rep:
        legacy["per_ekf_error_bucket_metrics"] = {k: block(s) for k, s in rep[key].items()}
    return legacy


def generate_report_from_results(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Unified report (metrics.replay_report: overall / per_horizon / per_turn_bucket / per_uncertainty_tercile /
    bootstrap CIs by vessel) + a `legacy_v5_1` block with the old key names.

    NOTE: per_ekf_error_bucket__outcome_conditioned buckets rows by the REALISED EKF error, so its
    'small bucket gets worse / big bucket gets better' pattern is nearly guaranteed by construction.
    It shows where the error mass is; it cannot show whether the model is good.
    """
    rep = metrics.replay_report(df)
    rep["legacy_v5_1"] = _legacy_v5_1_view(rep)
    return rep


def print_report_summary(report: Dict[str, Any]):
    """
    Print a formatted summary of the report (unified schema).
    """
    print("\n" + "=" * 78)
    print("EKF vs XGBOOST-CORRECTED PREDICTION REPORT (replay)")
    print("=" * 78)
    print(f"\nn={report['n_samples']:,} samples, {report['n_vessels']} vessels")
    print(metrics.format_line("overall", report["overall"]))
    ci = report.get("bootstrap", {}).get("overall", {}).get("improvement_pct")
    if ci:
        print(f"  improvement {report['overall']['improvement_pct']:.1f}%  (95% CI across vessels: {ci['lo95']:.1f}% .. {ci['hi95']:.1f}%)")
    print("\nPer horizon:")
    for h, s in report.get("per_horizon", {}).items():
        print("  " + metrics.format_line(h, s))
    print("\nPer turn bucket (by |rate of turn| at the origin):")
    for name, s in report.get("per_turn_bucket", {}).items():
        print("  " + metrics.format_line(name, s))
    print("\nPer EKF-uncertainty tercile (known BEFORE predicting -- the legitimate slice):")
    for name, s in report.get("per_uncertainty_tercile", {}).items():
        print("  " + metrics.format_line(name, s))
    diag = report.get("pipeline_diagnostics", {}).get("overall")
    if diag:
        print(f"\nCorrection diagnostics: {diag['n_predictions']:,} predictions | no-traffic skipped {diag['n_no_traffic_skipped']:,} | "
              f"deadbanded {diag['n_deadbanded']:,} | capped {diag['n_capped']:,} | zeroed {diag['n_zeroed']:,} | "
              f"largest raw model correction {diag['max_raw_residual_km']:.2f} km")
    print("=" * 78)


def compute_feature_percentiles(tablename: str):
    """
    Compute percentiles of ROT and ANG_ACCEL from ground truth data.
    """
    # Postgres Table loading
    if tablename is not None:
        timestamp = '2023-01-02 00:00:00'

        feature_cols = [
            constants.POSTGRESQL.VESSEL_KEY_COL,
            constants.POSTGRESQL.TIMESTAMP_COL,
            constants.POSTGRESQL.ROT_COL + '::real',
            constants.POSTGRESQL.ANG_ACCEL_COL + '::real',
            constants.POSTGRESQL.DIST_FAIRWAY_COL + '::real',
            constants.POSTGRESQL.NEAREST_FAIRWAY_COL,
            constants.POSTGRESQL.VEL_X_COL + '::real',
            constants.POSTGRESQL.VEL_Y_COL + '::real',
            constants.POSTGRESQL.ACCEL_COL + '::real',
            constants.POSTGRESQL.ROT_CONSISTENCY + '::real',
            constants.POSTGRESQL.ROT_SLOPE + '::real',
        ]
        cols_sql = ", ".join(feature_cols)
        query = (
            f"SELECT {cols_sql} FROM {tablename} "
            f"WHERE {constants.POSTGRESQL.TIMESTAMP_COL} <= '{timestamp}'"
        )

        db_config = {
            "host": os.getenv("DB_HOST", "localhost"),
            "port": os.getenv("DB_PORT", "5433"),
            "database": os.getenv("DB_NAME", "postgres"),
            "user": os.getenv("DB_USER", "postgres"),
            "password": os.getenv("DB_PASSWORD", "00000000"),
        }
        
        try:
            import connectorx as cx

            logger.info(f"Loading feature rows from {tablename} (via connectorx)")

            conn_str = (
                f"postgresql://{db_config['user']}:{db_config['password']}"
                f"@{db_config['host']}:{db_config['port']}/{db_config['database']}"
            )
            df = cx.read_sql(conn_str, query, return_type="polars")
            
            logger.info(f"Loaded {len(df)} engineered feature rows from {tablename} (via connectorx)")
        except ImportError:
            import psycopg2

            logger.info(f"Loading feature rows from {tablename} (via psycopg2)")

            logger.warning(
                "connectorx not installed -- falling back to psycopg2/pd.read_sql "
                "(noticeably slower for large tables). `pip install connectorx` to speed this up."
            )
            conn = psycopg2.connect(**db_config)
            try:
                pdf = pd.read_sql(query, conn)
            finally:
                conn.close()

            df = pl.from_pandas(pdf)
            
            logger.info(f"Loaded {len(df)} engineered feature rows from {tablename}")

    from app.projects.vessel_prediction.ml.xgboost_residual_model import _downcast_features

    df = _downcast_features(df=df)
    
    # Get the columns
    rot_col = constants.POSTGRESQL.ROT_COL
    ang_accel_col = constants.POSTGRESQL.ANG_ACCEL_COL
    
    # Compute percentiles
    percentiles = [0.5, 0.75, 0.9, 0.95]
    
    rot_stats = df.select([
        pl.col(rot_col).abs().quantile(p).alias(f"rot_p{p*100:.0f}")
        for p in percentiles
    ])
    
    ang_stats = df.select([
        pl.col(ang_accel_col).abs().quantile(p).alias(f"ang_p{p*100:.0f}")
        for p in percentiles
    ])
    
    print("\n=== Rate of Turn (rad/min) Percentiles ===")
    for p, col in zip(percentiles, rot_stats.columns):
        print(f"  p{p*100:.0f}: {rot_stats[col].item():.6f}")
    
    print("\n=== Angular Acceleration (rad/min²) Percentiles ===")
    for p, col in zip(percentiles, ang_stats.columns):
        print(f"  p{p*100:.0f}: {ang_stats[col].item():.6f}")

    DEG_TO_RAD = np.pi / 180.0

    # ROT_COL is rad/min; original bucket definitions are in deg/min.
    straight_threshold = 1.0 * DEG_TO_RAD   # 0.01745 rad/min
    hard_threshold = 5.0 * DEG_TO_RAD       # 0.08727 rad/min
    
    # Also compute turn bucket breakdown if you have the labels
    # For sanity check, see what values correspond to straight/moderate/hard turns
    rot_values = df.select(pl.col(rot_col).abs()).to_series().to_numpy()
    
    print("\n=== Turn Bucket Interpretations ===")
    # These correspond to your original bucket definitions in xgboost_residual_model.py
    straight_p95 = np.percentile(rot_values[rot_values < straight_threshold], 95)  # 1 deg/min threshold
    moderate_p95 = np.percentile(rot_values[(rot_values >= straight_threshold) & (rot_values < hard_threshold)], 95)
    hard_min = np.percentile(rot_values[rot_values >= hard_threshold], 5)
    
    print(f"  Straight bucket (0-1 deg/min): p95 = {straight_p95:.6f} rad/min")
    print(f"  Moderate bucket (1-5 deg/min): p95 = {moderate_p95:.6f} rad/min")
    print(f"  Hard bucket (>=5 deg/min): p5 = {hard_min:.6f} rad/min")
    
    return rot_stats, ang_stats
