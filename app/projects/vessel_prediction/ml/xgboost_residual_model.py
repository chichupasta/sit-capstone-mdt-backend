#!/usr/bin/env python3
"""
xgboost_residual_model.py  (v6)

Trains an XGBoost multi-output (vector-leaf) regressor on the EKF residual, expressed in the
ALONG / CROSS-TRACK frame of the EKF's predicted heading (see residual_frame.py) instead of
(d_lat, d_lon).

Scope of this file
------------------
    load -> merge -> vessel-disjoint split -> tune (Optuna) -> final fit -> SAVE IMMEDIATELY
         -> pick deadband / cap on a val subsample -> save again -> small training report

Everything that used to run here after the fit -- full val/test prediction, per-bucket reports,
the drift-risk gate sweeps, permutation importance, the deployed-pipeline replicas -- now lives in
metrics.py / evaluate_model.py and runs against the saved model (so it can be re-run without
retraining, and a crash there can no longer lose the booster).
"""

import gc
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
import xgboost
from threadpoolctl import threadpool_limits

import app.projects.vessel_prediction.constants as constants
from app.projects.vessel_prediction.ml import metrics
from app.projects.vessel_prediction.ml.gating import GatingParams, gated_errors_km, speed_ms_from_velocity, sweep_gating
from app.projects.vessel_prediction.ml.model_io import (
    NO_ZERO_FILL_FEATURES, NULL_POLICY_NATIVE, apply_null_policy,
    predict_along_cross_m, predict_raw, save_model_bundle, set_model_contract,
)

from app.projects.vessel_prediction.ml.residual_frame import (
    FRAME_ALONG_CROSS, TARGET_ALONG, TARGET_COLS, TARGET_CROSS, TARGET_SCALE_M,
    frame_targets_from_latlon,
)
from app.projects.vessel_prediction.ml.gating import TRAIN_DEADBAND_ALONG_M, TRAIN_DEADBAND_CROSS_M

# Debug
import logging
logger = logging.getLogger(__name__)


# NOTE: v5 set POLARS_MAX_THREADS / OMP_NUM_THREADS = cpu // 4 at *import time*, which throttled polars,
# pandas->DMatrix construction and every other phase to a quarter of the machine just to make the
# Optuna phase behave.  The Optuna phase already pins threads per trial (xgboost nthread + threadpool_limits
# below), so the import-time env vars are gone.  N_PARALLEL_TRIALS is kept for callers that import it.
N_PARALLEL_TRIALS: int = 4

RANDOM_STATE: int = 42
# "multi_output_tree": one vector-leaf tree per round predicting both lat
# and lon jointly, sharing histogram computation across targets -- faster
# and generally better for correlated targets like these. "one_output_per_
# tree" builds a separate tree per target per round (~2x tree-building work
# for our 2 targets), and that cost compounds badly with the external-
# memory path's disk-backed histogram cache. Only switch back if you have
# a specific accuracy reason to want per-target trees.
FINAL_MULTI_STRATEGY: str = "multi_output_tree"

feature_engineering_cols = [
    constants.POSTGRESQL.VESSEL_KEY_COL,
    constants.POSTGRESQL.TIMESTAMP_COL,
    constants.POSTGRESQL.ROT_COL                    + '::real',
    constants.POSTGRESQL.ANG_ACCEL_COL              + '::real',
    constants.POSTGRESQL.DIST_FAIRWAY_COL           + '::real',
    constants.POSTGRESQL.NEAREST_FAIRWAY_COL,
    constants.POSTGRESQL.VEL_X_COL                  + '::real',
    constants.POSTGRESQL.VEL_Y_COL                  + '::real',
    constants.POSTGRESQL.ACCEL_COL                  + '::real',
    constants.POSTGRESQL.ROT_CONSISTENCY            + '::real',
    constants.POSTGRESQL.ROT_SLOPE                  + '::real',
    constants.POSTGRESQL.TURN_DURATION_PINGS_COL    + '::real',
    constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL    + '::real',
    constants.POSTGRESQL.HEADING_CONSISTENCY_COL    + '::real',
    constants.POSTGRESQL.SOG_ANOMALY_COL            + '::real',
    constants.POSTGRESQL.LOG_TRAFFIC_COL            + '::real',
    constants.POSTGRESQL.HAS_TRAFFIC_COL            + '::real',
    constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL     + '::real',
]

merge_expected_feature_cols = [
    constants.POSTGRESQL.ROT_COL,
    constants.POSTGRESQL.ANG_ACCEL_COL,
    constants.POSTGRESQL.DIST_FAIRWAY_COL,
    constants.POSTGRESQL.NEAREST_FAIRWAY_COL,
    constants.POSTGRESQL.VEL_X_COL,
    constants.POSTGRESQL.VEL_Y_COL,
    constants.POSTGRESQL.ACCEL_COL,
    constants.POSTGRESQL.ROT_CONSISTENCY,
    constants.POSTGRESQL.ROT_SLOPE,
    constants.POSTGRESQL.TURN_DURATION_PINGS_COL,
    constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL,
    constants.POSTGRESQL.HEADING_CONSISTENCY_COL,
    constants.POSTGRESQL.SOG_ANOMALY_COL,
    constants.POSTGRESQL.LOG_TRAFFIC_COL,
    constants.POSTGRESQL.HAS_TRAFFIC_COL,
    constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL,
]

# --------------------------------------------------------------------------
# 1. Loading + merging ground truth with engineered features
# --------------------------------------------------------------------------

def load_ground_truth_folder_polars(path: str) -> pl.LazyFrame:
    """
    Lazily scan all ground truth files in a folder into a single polars
    LazyFrame.

    Nothing is actually read into memory here. `pl.scan_parquet` only reads
    file metadata/schema; the *-file concatenation, filtering, and column
    selection all get folded into one query plan that's only executed later
    (in `build_feature_matrix`, via `.collect()`).

    If `path` is a single file, only that file is scanned.
    """
    path = Path(path)

    # Is single file
    if path.is_file():
        if path.suffix == ".parquet":
            lf = pl.scan_parquet(path)
        elif path.suffix == ".csv":
            lf = pl.scan_csv(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        logger.info(f"Scanned {path.name} (lazy -- not loaded yet)")
        return lf
    # Is a directory
    elif path.is_dir():
        # Load all parquet files
        files = sorted(path.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(f"No parquet files found in {path}")

        # scan_parquet accepts a list of files directly and treats them as
        # one logical table
        lf = pl.scan_parquet([str(f) for f in files])

        # Row count is read from parquet metadata (cheap -- no column data
        # is scanned for this)
        total_rows = lf.select(pl.len()).collect().item()
        logger.info(f"Scanned {len(files)} parquet files, {total_rows} total rows (lazy -- not loaded yet)")

        return lf
    
    else:
        raise FileNotFoundError(f"{path} does not exist.")

def _downcast_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Downcast float64 -> float32 and tag vessel_key/nearest_fairway with
    compact dtypes. Polars' Float32/Categorical are already tightly packed
    (no per-cell Python object overhead like a pandas 'object' column), so
    this is mostly about halving the float columns.
    """
    # Int64 to Int32
    int_cols = [c for c, dt in df.schema.items() if dt == pl.Int64]
    if int_cols:
        df = df.with_columns([pl.col(c).cast(pl.Int32) for c in int_cols])

    # Float64 to Float32
    float_cols = [c for c, dt in df.schema.items() if dt == pl.Float64]
    if float_cols:
        df = df.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols])

    vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL
    if vessel_col in df.columns:
        df = df.with_columns(pl.col(vessel_col).cast(pl.String))

    timestamp_col = constants.POSTGRESQL.TIMESTAMP_COL
    if timestamp_col in df.columns:
        df = df.with_columns(pl.col(timestamp_col).cast(pl.Datetime("ns")))

    fairway_col = constants.POSTGRESQL.NEAREST_FAIRWAY_COL
    if fairway_col in df.columns:
        df = df.with_columns(pl.col(fairway_col).cast(pl.Categorical))

    return df


def load_engineered_features_polars(path=None, table=None) -> pl.DataFrame:
    """
    Load engineered features either from a file (parquet/csv export)
    or directly from Postgres. Returned as an eager polars DataFrame,
    this table is the smaller side of the join, so materializing it
    eagerly is fine and lets it act as the right-hand side of a lazy
    join_asof against the ground truth scan.
    """
    # File loading
    if path is not None:
        if path.endswith(".parquet"):
            df = pl.read_parquet(path)
        else:
            df = pl.read_csv(path)
        logger.info(f"Loaded {len(df)} engineered feature rows from {path}")

        return _downcast_features(df)
    
    # Postgres Table loading
    if table is not None:
        # For now loading one day of data only
        timestamp = '2023-01-15 00:00:00'
        
        cols_sql = ", ".join(feature_engineering_cols)
        query = (
            f"SELECT {cols_sql} FROM {table} "
            f"WHERE {constants.POSTGRESQL.TIMESTAMP_COL} <= '{timestamp}'"
        )

        db_config = {
            "host":     os.getenv("DB_HOST",        "localhost"),
            "port":     os.getenv("DB_PORT",        "5433"),
            "database": os.getenv("DB_NAME",        "postgres"),
            "user":     os.getenv("DB_USER",        "postgres"),
            "password": os.getenv("DB_PASSWORD",    "00000000"),
        }

        # connectorx streams Postgres' binary wire format straight into
        # Arrow columns (implemented in Rust). return_type="polars" hands us
        # that Arrow buffer directly as a polars DataFrame with zero extra
        # copy; return_type="pandas" (the old setting) makes connectorx do
        # an Arrow->pandas conversion internally first, which is one whole
        # extra copy of a 64M-row table we don't need.
        try:
            import connectorx as cx

            logger.info(f"Loading feature rows from {table} (via connectorx)")

            conn_str = (
                f"postgresql://{db_config['user']}:{db_config['password']}"
                f"@{db_config['host']}:{db_config['port']}/{db_config['database']}"
            )
            df = cx.read_sql(conn_str, query, return_type="polars")
            
            logger.info(f"Loaded {len(df)} engineered feature rows from {table} (via connectorx)")
        except ImportError:
            import psycopg2

            logger.info(f"Loading feature rows from {table} (via psycopg2)")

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
            
            logger.info(f"Loaded {len(df)} engineered feature rows from {table}")

        return _downcast_features(df)
    
    raise ValueError("Provide either --features (file) or --features-table (Postgres table)")


def merge_ground_truth_with_features_polars(
    ground_truth: pl.LazyFrame,
    features: pl.DataFrame,
    tolerance_seconds: float = 5.0,
) -> pl.LazyFrame:
    """
    Attach features to each ground truth row.

    IMPORTANT (leakage): features must be joined at the *prediction origin*
    timestamp (constants.POSTGRESQL.TIMESTAMP_COL in the ground truth == the time
    the EKF made its prediction from), never at timestamp_pred.

    Returns a LazyFrame -- nothing is computed until a downstream .collect().
    """
    missing_feature_cols = [c for c in merge_expected_feature_cols if c not in features.columns]
    if missing_feature_cols:
        logger.error(
            "The following expected engineered feature columns are missing from "
            "the features dataframe: %s",
            missing_feature_cols,
        )

    feature_cols = [c for c in merge_expected_feature_cols if c in features.columns]

    vessel_col  = constants.POSTGRESQL.VESSEL_KEY_COL
    ts_col      = constants.POSTGRESQL.TIMESTAMP_COL

    # Update feature_cols to include vessel_col and ts_col
    feature_cols = [vessel_col, ts_col] + feature_cols
    feat = features.select(feature_cols)

    # Sort both ground truth and features by ts_col
    gt_sorted   = ground_truth.sort(ts_col)
    feat_sorted = feat.lazy().sort(ts_col)

    result = gt_sorted.join_asof(
        feat_sorted,
        on=ts_col,
        by=vessel_col,
        strategy="nearest",
        tolerance=f"{int(tolerance_seconds)}s",
    )

    # Drop rows that never matched a feature row
    if feature_cols:
        result = result.filter(pl.col(feature_cols[0]).is_not_null())

    return result # LazyFrame -- still nothing computed


# --------------------------------------------------------------------------
# 2. Splitting (vessel-based, to test generalization to unseen vessels)
# --------------------------------------------------------------------------

# split_by_vessel_balanced_polars() sorts vessels by row count DESCENDING and fills
# train until 80% of rows, so train = biggest vessels, val/test = the long tail.
# Your reports show what that does (EKF-only error, km):
#         train   val    test
#   v20   0.168  0.301  0.721      <- test is 4.3x harder than train
#   v3    0.239  0.356  0.597
# and the live population (0.252) resembles neither.  The split changes with data
# volume because vessel ranks reshuffle, so v20 and v3 were not even validated on
# comparable populations.  Stratify on vessel difficulty instead.

def _vessel_stats(lf: pl.LazyFrame) -> pl.DataFrame:
    vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL
    rlat, rlon = constants.GROUND_TRUTH.RESIDUAL_LAT, constants.GROUND_TRUTH.RESIDUAL_LON
    return (
        lf.group_by(vessel_col)
        .agg(
            pl.len().alias("n"),
            ((pl.col(rlat) * 111.0) ** 2 + (pl.col(rlon) * 111.0) ** 2)
            .sqrt().mean().alias("difficulty_km"),
        )
        .collect()
        .with_columns(pl.col("difficulty_km").fill_null(0.0))
        .sort(["difficulty_km", vessel_col])          # deterministic order
    )


def split_by_vessel_stratified_polars(
    lf: pl.LazyFrame,
    train_ratio: float = 0.8,
    random_seed: int = RANDOM_STATE,
    n_strata: int = 10,
) -> Tuple[pl.LazyFrame, pl.LazyFrame]:
    """
    Vessel-disjoint split, stratified by per-vessel mean EKF error.  Inside each
    difficulty stratum vessels are shuffled (seeded) and assigned to train until the
    stratum holds `train_ratio` of ITS rows, so every split sees the same mix of
    easy/hard vessels and the row ratio is ~train_ratio in every stratum.
    Deterministic for a given (data, seed).
    """
    vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL
    stats = _vessel_stats(lf)
    vessels = stats[vessel_col].to_list()
    sizes = stats["n"].to_numpy().astype(np.int64)
    n_v = len(vessels)
    if n_v < 2:
        raise ValueError("Need at least 2 vessels to split.")

    n_strata = int(max(1, min(n_strata, n_v // 2)))
    rng = np.random.default_rng(random_seed)

    train_v: List[str] = []
    test_v: List[str] = []
    for idx in np.array_split(np.arange(n_v), n_strata):
        idx = rng.permutation(idx)
        target = train_ratio * sizes[idx].sum()
        acc = 0
        for i in idx:
            if acc < target:
                train_v.append(vessels[i])
                acc += sizes[i]
            else:
                test_v.append(vessels[i])

    if not test_v:                                   # tiny-data safety net
        test_v.append(train_v.pop())

    logger.info(
        f"stratified vessel split -> train: {len(train_v)} vessels, test: {len(test_v)} vessels "
        f"(strata={n_strata}, seed={random_seed})"
    )
    return (
        lf.filter(pl.col(vessel_col).is_in(train_v)),
        lf.filter(pl.col(vessel_col).is_in(test_v)),
    )


def vessel_split_report(splits: Dict[str, pl.LazyFrame]) -> Dict[str, dict]:
    """Rows / vessels / mean EKF error per split.  Log it -- the three numbers in
    `mean_ekf_error_km` should now be close to each other (they were 0.17/0.30/0.72)."""
    vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL
    rlat, rlon = constants.GROUND_TRUTH.RESIDUAL_LAT, constants.GROUND_TRUTH.RESIDUAL_LON
    out = {}
    for name, lf in splits.items():
        r = lf.select(
            pl.len().alias("rows"),
            pl.col(vessel_col).n_unique().alias("vessels"),
            ((pl.col(rlat) * 111.0) ** 2 + (pl.col(rlon) * 111.0) ** 2).sqrt().mean().alias("mean_ekf_error_km"),
        ).collect().row(0, named=True)
        out[name] = {k: (float(v) if k == "mean_ekf_error_km" else int(v)) for k, v in r.items()}
    return out


def assert_vessel_disjoint(*lfs: pl.LazyFrame) -> None:
    """Hard guard against the val-inside-train bug in the final ext-mem fit."""
    vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL
    sets = [set(lf.select(vessel_col).unique().collect()[vessel_col].to_list()) for lf in lfs]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = sets[i] & sets[j]
            if overlap:
                raise AssertionError(
                    f"Vessel leakage between split {i} and {j}: {len(overlap)} shared vessels "
                    f"(e.g. {sorted(overlap)[:3]})"
                )


def split_by_vessel_balanced_polars(
    lf: pl.LazyFrame,
    train_ratio: float = 0.8,
    random_seed: int = RANDOM_STATE
) -> Tuple[pl.LazyFrame, pl.LazyFrame]:
    """
    Balanced-by-row-count vessel split operating on a
    LazyFrame. The only thing actually computed here is a (vessel, count)
    aggregate -- a few thousand rows, not the underlying tens/hundreds of
    millions. The two returned splits are just `.filter()` predicates
    stacked on top of the original lazy plan, so `train_lf` and `test_lf`
    do NOT hold separate copies of the data the way `train_df`/`test_df`
    used to -- nothing is duplicated in memory until something downstream
    actually calls .collect().
    """
    return split_by_vessel_stratified_polars(lf, train_ratio, random_seed)

# --------------------------------------------------------------------------
# 3. Feature matrix construction
# --------------------------------------------------------------------------

CATEGORICAL_FEATURES = [
    constants.POSTGRESQL.NEAREST_FAIRWAY_COL
]

BASE_FEATURES = [
    constants.GROUND_TRUTH.MINUTES_AHEAD,
    constants.GROUND_TRUTH.UNCERTAINTY,
    constants.GROUND_TRUTH.OMEGA_EFF,   # EKF's own per-horizon turn-rate assumption
    constants.GROUND_TRUTH.PRED_COG,    # EKF's own per-horizon predicted course
    constants.GROUND_TRUTH.EXPECTED_HEADING_CHANGE,
]

TEMPORAL_FEATURES = [
    "hour",
    "minute"
]

SPATIAL_FEATURES = [
    constants.POSTGRESQL.ROT_COL,
    constants.POSTGRESQL.ANG_ACCEL_COL,
    constants.POSTGRESQL.DIST_FAIRWAY_COL,
    constants.POSTGRESQL.VEL_X_COL,
    constants.POSTGRESQL.VEL_Y_COL,
    constants.POSTGRESQL.ACCEL_COL,
    constants.POSTGRESQL.ROT_CONSISTENCY,
    constants.POSTGRESQL.ROT_SLOPE,
    constants.POSTGRESQL.TURN_DURATION_PINGS_COL,
    constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL,
    constants.POSTGRESQL.HEADING_CONSISTENCY_COL,
    constants.POSTGRESQL.SOG_ANOMALY_COL,
    constants.POSTGRESQL.LOG_TRAFFIC_COL,
    constants.POSTGRESQL.HAS_TRAFFIC_COL,
    constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL,
]

ENGINEERED_INTERACTION_FEATURES = [
    constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL,
]

# LAG_HORIZONS = [1, 2, 3, 4, 5] NO more
LAG_HORIZONS = []


def build_feature_matrix_polars(
    lf: pl.LazyFrame,
    fit_categories: bool = True,
    category_maps: Optional[dict] = None,
    extra_cols=None,
    apply_deadband: bool = False,            # True only for TRAINING targets
    null_policy: str = NULL_POLICY_NATIVE,   # evaluate_model.py passes the model's own policy (v5 = zero_fill_all)
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], dict]:
    """
    Build X (features) and y for XGBoost.

    y is the ground-truth residual in the ALONG/CROSS-TRACK frame of the EKF's predicted heading
    (columns TARGET_ALONG / TARGET_CROSS, in "degree-equivalent" target units -- see residual_frame.py).
    With apply_deadband=True (training only) components inside the deadband are set to exactly 0.
    The frame is a rotation, so the norm of (target - prediction) IS the position error.

    NULL HANDLING (fixed in v6): the columns in model_io.NO_ZERO_FILL_FEATURES keep NaN so XGBoost's
    missing-value handling represents "no traffic data / not enough ping history".  v5 intended this
    but a later blanket `.fillna(0)` over all numeric columns zeroed them anyway.  null_policy=
    "zero_fill_all" reproduces the v5 behaviour (needed to evaluate a v5 model faithfully).

    Everything up to the final `.collect()` is a lazy polars query plan; the single
    `.collect(streaming=True)` produces only the final, narrow result.
    """
    logger.info("Building Feature Matrix...")
    ts_col      = constants.POSTGRESQL.TIMESTAMP_COL
    lat_col     = constants.GROUND_TRUTH.RESIDUAL_LAT
    lon_col     = constants.GROUND_TRUTH.RESIDUAL_LON
    lat_pred_col = constants.GROUND_TRUTH.PRED_LAT
    cog_pred_col = constants.GROUND_TRUTH.PRED_COG
    group_cols  = [constants.POSTGRESQL.VESSEL_KEY_COL, constants.GROUND_TRUTH.MINUTES_AHEAD]

    extra_cols = list(extra_cols or [])

    # Time-of-day features
    # Traffic correction signal engineered feature
    lf = (
        lf
        .filter(pl.col(lat_col).is_not_null() & pl.col(lon_col).is_not_null())
        .sort(group_cols + [ts_col])
        .with_columns(
            pl.col(ts_col).dt.hour().alias("hour"),
            pl.col(ts_col).dt.minute().alias("minute"),
            (
                pl.col(constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL)
                * pl.col(constants.POSTGRESQL.HEADING_CONSISTENCY_COL)
                * pl.col(constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL)
            ).alias(constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL),
        )
    )

    # Autoregressive lag features (LAG_HORIZONS is empty: kept so re-enabling is a one-line change).
    lag_cols = []
    lag_exprs = []
    for lag in LAG_HORIZONS:
        lat_lag, lon_lag = f"prev_residual_lat_{lag}", f"prev_residual_lon_{lag}"
        lag_exprs.append(pl.col(lat_col).shift(lag).over(group_cols).alias(lat_lag))
        lag_exprs.append(pl.col(lon_col).shift(lag).over(group_cols).alias(lon_lag))
        lag_cols += [lat_lag, lon_lag]
    lf = lf.with_columns(lag_exprs).drop_nulls(subset=lag_cols)

    schema_cols = lf.collect_schema().names()  # cheap -- schema only, no data read

    feature_cols = list(BASE_FEATURES) + TEMPORAL_FEATURES
    feature_cols += [c for c in SPATIAL_FEATURES                if c in schema_cols]
    feature_cols += [c for c in ENGINEERED_INTERACTION_FEATURES if c in schema_cols]
    feature_cols += lag_cols

    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in schema_cols]
    feature_cols += cat_cols_present

    numeric_cols = [c for c in feature_cols if c not in cat_cols_present]
    keep_null = set(NO_ZERO_FILL_FEATURES) if null_policy == NULL_POLICY_NATIVE else set()
    lf = lf.with_columns([pl.col(c).fill_null(0) for c in numeric_cols if c not in keep_null])

    # PRED_LAT / PRED_COG are needed on every row to enter the along/cross frame.
    select_cols = feature_cols + [lat_col, lon_col] + extra_cols
    for c in (lat_pred_col, cog_pred_col):
        if c not in select_cols:
            select_cols.append(c)

    full = lf.select(select_cols).collect(streaming=True)      # single materialization point
    if full.is_empty():
        raise ValueError("No rows survived feature construction (check lag/NaN handling).")

    # --- targets: raw residual -> along/cross frame (+ deadband on TRAINING targets only) ---
    res_lat = full[lat_col].to_numpy().astype(np.float64)
    res_lon = full[lon_col].to_numpy().astype(np.float64)
    lat_deg = np.nan_to_num(full[lat_pred_col].to_numpy().astype(np.float64), nan=metrics.DEFAULT_LAT_DEG)
    heading = np.nan_to_num(full[cog_pred_col].to_numpy().astype(np.float64), nan=0.0)

    finite = np.isfinite(res_lat) & np.isfinite(res_lon)
    if not finite.all():
        logger.warning(f"Dropping {int((~finite).sum())} rows with non-finite targets")
        full = full.filter(pl.Series(finite))
        res_lat, res_lon, lat_deg, heading = res_lat[finite], res_lon[finite], lat_deg[finite], heading[finite]

    t_along, t_cross = frame_targets_from_latlon(
        res_lat, res_lon, lat_deg, heading,
        deadband_along_m=TRAIN_DEADBAND_ALONG_M if apply_deadband else None,
        deadband_cross_m=TRAIN_DEADBAND_CROSS_M if apply_deadband else None,
    )

    y = pd.DataFrame({TARGET_ALONG: t_along, TARGET_CROSS: t_cross})
    X     = full.select(feature_cols).to_pandas()
    extra = full.select(extra_cols).to_pandas()

    # numeric coercion + null policy in ONE place shared with serving (model_io.apply_null_policy)
    apply_null_policy(X, numeric_cols, null_policy)

    # Native XGBoost categorical support.  "UNKNOWN" MUST be reserved as a category at fit time even
    # if it never appears in a training row -- otherwise a fallback to "UNKNOWN" at prediction time
    # raises "Found a category not in the training set".
    category_maps = category_maps or {}
    for col in cat_cols_present:
        X[col] = X[col].fillna("UNKNOWN").astype(str)
        if fit_categories:
            categories = sorted(set(X[col].unique().tolist()) | {"UNKNOWN"})
            category_maps[col] = categories
        else:
            categories = category_maps.get(col, sorted(X[col].unique().tolist()))
            X[col] = X[col].where(X[col].isin(categories), "UNKNOWN")
            if "UNKNOWN" not in categories:
                categories = categories + ["UNKNOWN"]
                category_maps[col] = categories
            X[col] = X[col].where(X[col].isin(categories), "UNKNOWN")
        X[col] = pd.Categorical(X[col], categories=category_maps[col])

    if extra_cols:
        return X, y, feature_cols, category_maps, extra
    return X, y, feature_cols, category_maps


TURN_WEIGHT_ALPHA = 9.0                                  # weight goes 1 -> 1+alpha
TURN_WEIGHT_REF = float(constants.HARD_MIN_RAD_PER_MIN)  # 5 deg/min: fully "turning"


def turn_weight(rot_rad_per_min, alpha: float = TURN_WEIGHT_ALPHA,
                ref: float = TURN_WEIGHT_REF) -> np.ndarray:
    r = np.abs(np.nan_to_num(np.asarray(rot_rad_per_min, dtype=np.float64), nan=0.0))
    return 1.0 + alpha * np.minimum(r / ref, 1.0)

# Before:  search  = 1 + 50*|rot|/p95 clipped at 30   (p95 of a 1M-row sample)
#          final   = 1 + 30*|rot|/p95 clipped at 20   (p95 of the whole train set)
# p95 depends on how much data you load, so "v3" and "v20" were not even weighted
# alike, and tuned-min_child_weight was calibrated against a different weight scale
# than the one the final model was trained with.
def turn_sample_weight(X: pd.DataFrame, alpha: float = TURN_WEIGHT_ALPHA) -> np.ndarray:
    """Drop-in for the old turn_sample_weight(X, alpha, cap) (cap is implicit: 1+alpha)."""
    return turn_weight(X[constants.POSTGRESQL.ROT_COL].to_numpy(dtype=np.float64), alpha)


# def turn_sample_weight(X: pd.DataFrame, alpha: float = 50.0, cap: float = 30.0) -> np.ndarray:
#     """
#     Upweight rows with higher |rate_of_turn| so turning segments aren't
#     drowned out by the straight-line majority in the loss.

#     Re-check the hard_turn/moderate_turn bucket counts and
#     improvement_pct after retraining; if hard_turn improvement still lags
#     well behind moderate_turn, raise alpha/cap further rather than
#     continuing to add features -- this is a loss-weighting problem, not a
#     feature-availability problem, if OMEGA_EFF/PRED_COG/expected_heading_change
#     don't close the gap on their own.
#     """
#     rot = X[constants.POSTGRESQL.ROT_COL].abs()
#     # normalize by a robust scale so alpha is meaningful regardless of units
#     scale = rot.quantile(0.95) or 1.0
#     w = 1.0 + alpha * (rot / scale)
#     return w.clip(upper=cap).values


# --------------------------------------------------------------------------
# 4. External-memory final fit (for when train_df stops fitting in RAM
#     as a single pandas DataFrame -- full month / full year scale)
# --------------------------------------------------------------------------
def _build_row_balanced_batches(lf: pl.LazyFrame, vessel_col: str, target_rows_per_batch: int) -> List[list]:
    """
    Greedily packs vessels into batches so each batch's total row count
    stays near target_rows_per_batch, instead of assuming every vessel
    contributes roughly the same number of rows (false once vessels span
    different numbers of days / ping frequencies).
    """
    counts = (
        lf.group_by(vessel_col)
          .agg(pl.len().alias("n"))
          .sort("n", descending=True)   # largest-first packing is more even
          .collect()
    )

    batches, current_batch, current_rows = [], [], 0
    for vessel, n in zip(counts[vessel_col].to_list(), counts["n"].to_list()):
        if current_batch and current_rows + n > target_rows_per_batch:
            batches.append(current_batch)
            current_batch, current_rows = [], 0
        current_batch.append(vessel)
        current_rows += n

    if current_batch:
        batches.append(current_batch)
    return batches


def _subsample_vessels_to_row_budget(
    lf: pl.LazyFrame,
    vessel_col: str,
    max_rows: int,
    random_state: int = 42,
) -> pl.LazyFrame:
    """
    Randomly keeps whole vessels (never splits a vessel's pings across the
    kept/dropped boundary) until the cumulative row count reaches max_rows,
    then filters lf down to just those vessels.

    Gradient boosting on 140M+ rows has steeply diminishing returns per
    round over a well-chosen subsample of similar size/composition, but the
    per-round cost with tree_method="hist" over ExtMemQuantileDMatrix is
    close to linear in row count (every round re-streams the full dataset
    from disk). Capping total rows is the single biggest lever for cutting
    per-round wall time when the dataset is this large -- much bigger than
    max_bin/batch-size tuning. Use this if you don't need literally every
    row for the final fit; a random 20-40M row cross-section of vessels
    over the same 20-day window still spans the same speed/turn-rate/
    traffic regimes the model needs to learn.
    """
    counts = (
        lf.group_by(vessel_col)
          .agg(pl.len().alias("n"))
          .collect()
          .sample(fraction=1.0, shuffle=True, seed=random_state)  # shuffle vessel order
    )

    keep_vessels, cum_rows = [], 0
    for vessel, n in zip(counts[vessel_col].to_list(), counts["n"].to_list()):
        if cum_rows >= max_rows:
            break
        keep_vessels.append(vessel)
        cum_rows += n

    logger.info(
        f"_subsample_vessels_to_row_budget: kept {len(keep_vessels)}/{len(counts)} "
        f"vessels, ~{cum_rows:,} rows (budget was {max_rows:,})"
    )
    return lf.filter(pl.col(vessel_col).is_in(keep_vessels))


class _RoundTimerCallback(xgboost.callback.TrainingCallback):
    """
    Logs seconds/round AND the held-out metric to the LOGGER every `log_every` rounds.
    (v5 used verbose_eval, which prints to stdout -- so logs_v5.txt had no learning curve.)
    """
    def __init__(self, log_every: int = 25):
        self.log_every = max(1, int(log_every))
        self._last_t = None
        self._last_epoch = 0

    def before_training(self, model):
        self._last_t = perf_counter()
        self._last_epoch = 0
        return model

    def after_iteration(self, model, epoch, evals_log):
        if epoch % self.log_every == 0:
            now = perf_counter()
            n = max(1, epoch - self._last_epoch)
            curve = evals_log.get("val", {}).get("pos_err_km", [])
            val = f" | val_pos_err={curve[-1]:.5f} km" if curve else ""
            logger.info(f"[round {epoch}] {(now - self._last_t) / n:.2f}s/round{val}")
            self._last_t, self._last_epoch = now, epoch
        return False  # False = don't stop


class _PrunedCheckPoint(xgboost.callback.TrainingCheckPoint):
    """
    xgboost's TrainingCheckPoint (note the capital P) writes ckpt_<round>.ubj every `interval` rounds
    and never deletes anything.  This keeps only the newest `keep_last` files, so a 1,900-round fit
    doesn't leave 19 multi-hundred-MB models behind.
    """
    def __init__(self, directory: str, name: str = "ckpt", interval: int = 100, keep_last: int = 2):
        Path(directory).mkdir(parents=True, exist_ok=True)
        super().__init__(directory=directory, name=name, as_pickle=False, interval=interval)
        self._keep_last = max(1, keep_last)

    def after_iteration(self, model, epoch, evals_log) -> bool:
        will_write = self._epoch == self._iterations       # xgboost's own counter: it writes on this call
        stop = super().after_iteration(model, epoch, evals_log)
        if will_write:
            files = sorted(Path(self._path).glob(f"{self._name}_*.ubj"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
            for old in files[: -self._keep_last]:
                old.unlink(missing_ok=True)
            logger.info(f"checkpoint written at round {epoch + self._start}: {files[-1].name}")
        return stop


def latest_checkpoint(directory: str, name: str = "ckpt") -> Optional[str]:
    """Newest ckpt_<round>.ubj in `directory`, or None.  Pass it as resume_from_checkpoint= to continue a crashed fit."""
    files = sorted(Path(directory).glob(f"{name}_*.ubj"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    return str(files[-1]) if files else None


class VesselExtMemIterator(xgboost.DataIter):
    """
    Streams the final-fit training data to XGBoost one vessel-batch at a
    time via ExtMemQuantileDMatrix, instead of requiring the full
    X_train/y_train as one materialized pandas DataFrame in RAM.

    Peak memory with this iterator is one vessel-batch's worth of rows
    plus XGBoost's own on-disk histogram cache (written under
    cache_prefix) -- never the whole split at once. Requires xgboost>=2.0;
    ExtMemQuantileDMatrix itself was added in 3.0.
    """

    def __init__(
        self,
        lf: pl.LazyFrame,
        feature_names: List[str],
        category_maps: dict,
        target_cols: List[str],
        # vessel_batch_size: int = 2_000,
        target_rows_per_batch: int = 4_000_000,
        cache_prefix: str = "./ext_mem_cache/train",
    ):
        self._lf = lf
        self._feature_names = feature_names
        self._category_maps = category_maps
        self._target_cols = target_cols
        self._vessel_col = constants.POSTGRESQL.VESSEL_KEY_COL

        # --------------------------------------------------------------
        # Calculate the same robust ROT scale used by turn_sample_weight
        # --------------------------------------------------------------
        # rot_col = constants.POSTGRESQL.ROT_COL

        # if rot_col in lf.collect_schema().names():
        #     rot_scale = (
        #         lf.select(
        #             pl.col(rot_col)
        #             .abs()
        #             .quantile(0.95)
        #             .alias("rot_scale")
        #         )
        #         .collect()
        #         .item()
        #     )

        #     if rot_scale is None or not np.isfinite(rot_scale) or rot_scale <= 0:
        #         rot_scale = 1.0
        # else:
        #     logger.warning(
        #         f"{rot_col!r} not found in training data; "
        #         "using ROT scale=1.0 for sample weights."
        #     )
        #     rot_scale = 1.0

        # self._rot_scale = float(rot_scale)

        # logger.info(
        #     f"External-memory ROT sample-weight scale: "
        #     f"{self._rot_scale:.6g}"
        # )

        # vessels = lf.select(self._vessel_col).unique().collect()[self._vessel_col].to_list()
        self._batches = _build_row_balanced_batches(
            lf, self._vessel_col, target_rows_per_batch=target_rows_per_batch
        )
        self._it = 0

        Path(cache_prefix).parent.mkdir(parents=True, exist_ok=True)
        super().__init__(cache_prefix=cache_prefix)

    def next(self, input_data) -> int:
        # Return 0 to signal "no more batches" -- this is the DataIter
        # protocol XGBoost expects, not a normal Python StopIteration.
        if self._it == len(self._batches):
            return 0

        batch_vessels = self._batches[self._it]
        chunk = self._lf.filter(pl.col(self._vessel_col).is_in(batch_vessels))

        X, y, _, _ = build_feature_matrix_polars(
            chunk, fit_categories=False, category_maps=self._category_maps,
            apply_deadband=True
        )
        X = X[self._feature_names]

        # rot = X[constants.POSTGRESQL.ROT_COL].abs()

        # weight = (
        #     1.0
        #     + 30.0 * (rot / self._rot_scale)
        # ).clip(upper=20.0).to_numpy()
        weight = turn_sample_weight(X)

        input_data(
            data=X,
            label=y[self._target_cols].values,
            weight=weight,
        )

        self._it += 1
        return 1

    def reset(self) -> None:
        self._it = 0


def make_pos_error_metric():
    """
    xgboost custom_metric: mean position error (km) on the held-out along/cross targets.
    The frame is a rotation, so hypot(d_along, d_cross) IS the position error -- no latitude needed
    (v5's version needed cos(lat) per row and the searchers used cos(residual_lat), which was wrong).
    """
    km_per_unit = TARGET_SCALE_M / 1000.0

    def _metric(predt: np.ndarray, dmat: xgboost.DMatrix):
        y = np.asarray(dmat.get_label()).reshape(-1, 2)
        p = np.asarray(predt).reshape(-1, 2)
        return "pos_err_km", float(np.hypot(y[:, 0] - p[:, 0], y[:, 1] - p[:, 1]).mean() * km_per_unit)

    return _metric


def _early_stop_subsample(X_val: pd.DataFrame, y_val: pd.DataFrame, max_rows: Optional[int], seed: int = RANDOM_STATE):
    """
    The early-stopping metric runs in Python EVERY round.  Scoring 19.8M val rows each time is a large
    share of a ~12 s round; a 2M-row random subsample (thousands of vessels' worth of rows) ranks
    rounds just as well.  The full val set is scored once, afterwards, by evaluate_model.py.
    """
    n = len(X_val)
    if not max_rows or n <= max_rows:
        return X_val, y_val
    idx = np.sort(np.random.default_rng(seed).choice(n, size=int(max_rows), replace=False))
    logger.info(f"early-stopping on a {len(idx):,}-row subsample of {n:,} val rows")
    return X_val.iloc[idx], y_val.iloc[idx]


def _final_params(best_params: dict, multi_strategy: str, nthread: int, max_bin: int,
                  max_depth_cap: Optional[int] = None, subsample_cap: Optional[float] = None) -> dict:
    params = {
        "tree_method": "hist",
        "multi_strategy": multi_strategy,
        "objective": "reg:squarederror",
        "nthread": nthread,
        "max_bin": max_bin,
        "disable_default_eval_metric": True,       # ES watches ONLY the km metric
        **{k: v for k, v in best_params.items() if k not in ("n_estimators", "n_jobs")},
    }
    if max_depth_cap is not None and params.get("max_depth", 0) > max_depth_cap:
        params["max_depth"] = max_depth_cap
    if subsample_cap is not None and params.get("subsample", 1.0) > subsample_cap:
        params["subsample"] = subsample_cap
    return params


def _run_boosting(
    params: dict, dtrain, dval, *,
    num_boost_round: int, early_stopping_rounds: int, log_every: int,
    checkpoint_dir: Optional[str] = None, checkpoint_interval: int = 100, keep_checkpoints: int = 2,
    evals_result_path: Optional[str] = None, resume_from: Optional[str] = None,
    on_fit_complete=None,
) -> xgboost.Booster:
    """
    Shared by the external-memory and in-memory fits.

    Safety nets (all new in v6):
      * evals_result is dumped to JSON (also if the run CRASHES -- the dict is filled in place),
        and the curve is logged every `log_every` rounds by _RoundTimerCallback.
      * a rolling checkpoint every `checkpoint_interval` rounds (resume with resume_from=).
      * `on_fit_complete(booster)` is called the moment the final booster exists -- BEFORE any
        evaluation -- so the trainer can write the model file immediately.
    """
    evals_result: dict = {}
    start_rounds = 0
    xgb_model = None
    if resume_from:
        xgb_model = xgboost.Booster()
        xgb_model.load_model(resume_from)
        start_rounds = xgb_model.num_boosted_rounds()
        logger.warning(f"RESUMING from {resume_from} at round {start_rounds}. Early stopping only sees the "
                       f"resumed rounds, so best_iteration is chosen among rounds >= {start_rounds}.")
    remaining = max(1, num_boost_round - start_rounds)

    callbacks = [_RoundTimerCallback(log_every)]
    if checkpoint_dir:
        callbacks.append(_PrunedCheckPoint(checkpoint_dir, name="ckpt", interval=checkpoint_interval, keep_last=keep_checkpoints))

    def _dump(best_it=None, best_score=None):
        if not evals_result_path:
            return
        Path(evals_result_path).parent.mkdir(parents=True, exist_ok=True)
        with open(evals_result_path, "w") as f:
            json.dump({"metric": "pos_err_km", "start_round": start_rounds, "best_iteration": best_it,
                       "best_score": best_score, "val": evals_result.get("val", {}).get("pos_err_km", [])}, f)

    try:
        booster = xgboost.train(
            params, dtrain, num_boost_round=remaining,
            evals=[(dval, "val")], custom_metric=make_pos_error_metric(),
            early_stopping_rounds=early_stopping_rounds, evals_result=evals_result,
            verbose_eval=False, callbacks=callbacks, xgb_model=xgb_model,
        )
    except BaseException:
        _dump()
        raise

    curve = np.asarray(evals_result["val"]["pos_err_km"], dtype=np.float64)
    best_local = int(np.argmin(curve))                  # same rule xgboost's ES uses (first minimum)
    best_it = start_rounds + best_local
    best_score = float(curve[best_local])
    _dump(best_it, best_score)

    hit_cap = best_it >= num_boost_round - early_stopping_rounds - 1
    booster = booster[: best_it + 1]                    # drop the patience trees
    set_model_contract(                                 # AFTER slicing: attributes ride along in the model file
        booster, target_frame=FRAME_ALONG_CROSS, null_policy=NULL_POLICY_NATIVE,
        best_iteration=best_it, best_val_pos_err_km=f"{best_score:.6f}",
    )
    booster.best_val_pos_err_km = best_score            # python attr, for the report only
    logger.info(f"final fit: best_iteration={best_it} val_pos_err={best_score:.5f} km "
                f"(kept {booster.num_boosted_rounds()} trees)")
    if hit_cap:
        logger.warning("Early stopping did NOT trigger before the round cap: still improving on held-out "
                       "vessels => UNDER-FIT. Raise num_boost_round / max_depth or lower min_child_weight.")
    if on_fit_complete is not None:
        on_fit_complete(booster)                        # <- the model is on disk before anything else runs
    return booster


def fit_final_model_external_memory_honest(
    train_lf: pl.LazyFrame,
    feature_names: List[str],
    category_maps: dict,
    best_params: dict,
    X_val: pd.DataFrame,
    y_val: pd.DataFrame,
    iterator_cls,   # VesselExtMemIterator
    val_lf: Optional[pl.LazyFrame] = None,
    multi_strategy: str = "multi_output_tree",
    num_boost_round: int = 3000,
    early_stopping_rounds: int = 100,
    max_bin: int = 256,
    target_rows_per_batch: int = 8_000_000,
    max_depth_cap: Optional[int] = None,
    subsample_cap: Optional[float] = None,
    nthread: Optional[int] = None,
    cache_prefix: Optional[str] = None,
    log_every: int = 25,
    early_stop_val_rows: Optional[int] = 2_000_000,
    checkpoint_dir: Optional[str] = None,
    checkpoint_interval: int = 100,
    evals_result_path: Optional[str] = None,
    resume_from: Optional[str] = None,
    on_fit_complete=None,
) -> xgboost.Booster:
    """
    Final fit on train_SUB only (never train_sub + val), streamed through ExtMemQuantileDMatrix.
    y_val holds the RAW (not deadbanded) along/cross targets.  Returns a Booster truncated at
    best_iteration whose file already carries the frame / null-policy contract.
    """
    # import os
    import uuid

    if val_lf is not None:
        assert_vessel_disjoint(train_lf, val_lf)

    cache_prefix = cache_prefix or f"./ext_mem_cache/train_{uuid.uuid4().hex}"
    nthread = nthread or (os.cpu_count() or 4)

    it = iterator_cls(
        train_lf, feature_names, category_maps, list(TARGET_COLS),
        target_rows_per_batch=target_rows_per_batch, cache_prefix=cache_prefix,
    )
    dtrain = xgboost.ExtMemQuantileDMatrix(it, missing=np.nan, enable_categorical=True, max_bin=max_bin)
    Xv, yv = _early_stop_subsample(X_val, y_val, early_stop_val_rows)
    dval = xgboost.QuantileDMatrix(
        Xv, label=yv[list(TARGET_COLS)].values, enable_categorical=True,
        missing=np.nan, ref=dtrain, max_bin=max_bin,
    )

    params = _final_params(best_params, multi_strategy, nthread, max_bin, max_depth_cap, subsample_cap)
    logger.info(f"final fit (ext-mem): depth={params.get('max_depth')} lr={params.get('learning_rate')} "
                f"subsample={params.get('subsample')} min_child_weight={params.get('min_child_weight')} "
                f"max_bin={max_bin} rounds<={num_boost_round} patience={early_stopping_rounds}")

    return _run_boosting(
        params, dtrain, dval, num_boost_round=num_boost_round, early_stopping_rounds=early_stopping_rounds,
        log_every=log_every, checkpoint_dir=checkpoint_dir, checkpoint_interval=checkpoint_interval,
        evals_result_path=evals_result_path, resume_from=resume_from, on_fit_complete=on_fit_complete,
    )


def fit_final_model_in_memory_honest(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.DataFrame,
    best_params: dict,
    multi_strategy: str = "multi_output_tree",
    num_boost_round: int = 3000,
    early_stopping_rounds: int = 100,
    max_bin: int = 256,
    nthread: Optional[int] = None,
    log_every: int = 25,
    early_stop_val_rows: Optional[int] = 2_000_000,
    checkpoint_dir: Optional[str] = None,
    checkpoint_interval: int = 100,
    evals_result_path: Optional[str] = None,
    resume_from: Optional[str] = None,
    on_fit_complete=None,
) -> xgboost.Booster:
    """
    In-memory twin of fit_final_model_external_memory_honest().  X_train must be train_SUB only.
    """
    nthread = nthread or (os.cpu_count() or 4)

    dtrain = xgboost.QuantileDMatrix(
        X_train, label=y_train[list(TARGET_COLS)].values, weight=turn_sample_weight(X_train),
        enable_categorical=True, missing=np.nan, max_bin=max_bin,
    )

    Xv, yv = _early_stop_subsample(X_val, y_val, early_stop_val_rows)
    dval = xgboost.QuantileDMatrix(
        Xv, label=yv[list(TARGET_COLS)].values, enable_categorical=True,
        missing=np.nan, ref=dtrain, max_bin=max_bin,
    )

    params = _final_params(best_params, multi_strategy, nthread, max_bin)
    return _run_boosting(
        params, dtrain, dval, num_boost_round=num_boost_round, early_stopping_rounds=early_stopping_rounds,
        log_every=log_every, checkpoint_dir=checkpoint_dir, checkpoint_interval=checkpoint_interval,
        evals_result_path=evals_result_path, resume_from=resume_from, on_fit_complete=on_fit_complete,
    )


def _predict_model(m, X):
    """Raw (n, 2) output in the model's own target frame/units (see model_io.predict_along_cross_m for metres)."""
    return predict_raw(m, X)


def feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
    """Gain importance from the Booster (cheap).  One vector-leaf tree predicts both targets, so one importance."""
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    gain = booster.get_score(importance_type="gain")
    imp = np.array([gain.get(f, 0.0) for f in feature_names])
    if imp.sum() > 0:
        imp = imp / imp.sum()
    return pd.DataFrame({"feature": feature_names, "gain_importance": imp}).sort_values("gain_importance", ascending=False)


# --------------------------------------------------------------------------
# 5. Hyper-parameter search
# --------------------------------------------------------------------------
# What changed vs v5, and why (v5 numbers from logs_v5.txt / residual_xgb_report_v5.json):
#   * v5 best trial was trial 74 of 75 (the LAST one) and its best_iteration hit the 800-round cap:
#     the search was cut off, not converged, and it rewarded configs that converge fast.
#     -> learning rate is now FIXED for the search (SEARCH_LEARNING_RATE); the cap is far higher
#        (search_n_estimators=2000) with a longer patience.  The final fit uses FINAL_LEARNING_RATE.
#   * v5 best params sat ON the range edges (max_depth 9 of 5-9, min_child_weight 15 of 1-15).
#     -> ranges widened (below).
#   * v5 early-stopped / pruned on RMSE of degrees while the objective was mean km.
#     -> the same km metric everywhere (make_pos_error_metric).
#   * v5's pruning callback lived behind `try: from optuna.integration ... except ImportError: pass`
#     -- optuna moved it to the separate optuna-integration package, so pruning may have been silently
#     off.  -> a 12-line in-file pruning callback, no extra dependency.
#   * reg_alpha: targets are in degree-equivalents (|residual| ~ 1e-3 .. 1e-2), so a leaf's summed
#     gradient is tiny and alpha=0.77 (v5's pick) means "a leaf needs roughly >800 unit-weight rows
#     ~100 m off before it may move at all".  That is a very strong, size-dependent regulariser --
#     search it on a log range that reaches down to 1e-6 instead of stopping at 1e-8..5.
#   * more (cheap) trials, a persistent study you can resume, and v5's best config enqueued as trial 0.

SEARCH_LEARNING_RATE: float = 0.10
FINAL_LEARNING_RATE: float = 0.05
SEARCH_PATIENCE: int = 50
MAX_TUNE_ROWS: int = 2_000_000      # v5: 1M.  Costs ~2x per trial; keeps min_child_weight/depth closer to the 80M-row regime
MAX_VAL_ROWS: int = 500_000

WARM_START_PARAMS_V5 = dict(max_depth=9, min_child_weight=15.0, subsample=0.848, colsample_bytree=0.818,
                            reg_lambda=1.79, reg_alpha=0.773)


def _suggest_params(trial) -> dict:
    return dict(
        max_depth=trial.suggest_int("max_depth", 6, 12),
        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 200.0, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-6, 1.0, log=True),
    )

class _OptunaPruneCallback(xgboost.callback.TrainingCallback):
    """Report the km metric every `every` rounds and let the pruner stop hopeless trials."""
    def __init__(self, trial, every: int = 10):
        self.trial, self.every = trial, every

    def after_iteration(self, model, epoch, evals_log) -> bool:
        if (epoch + 1) % self.every == 0:
            import optuna
            self.trial.report(float(evals_log["val"]["pos_err_km"][-1]), step=epoch + 1)
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        return False

def run_hyperparameter_search(
    X_train: pd.DataFrame, y_train: pd.DataFrame, X_val: pd.DataFrame, y_val: pd.DataFrame,
    *,
    n_trials: int = 100,
    n_parallel_trials: int = N_PARALLEL_TRIALS,
    search_n_estimators: int = 2000,
    max_tune_rows: int = MAX_TUNE_ROWS,
    max_val_rows: int = MAX_VAL_ROWS,
    learning_rate: float = SEARCH_LEARNING_RATE,
    early_stopping_rounds: int = SEARCH_PATIENCE,
    storage: Optional[str] = None,            # e.g. "sqlite:///checkpoints/xgb/optuna_v7.db"  -> resumable, inspectable
    study_name: str = "Default",
    warm_start_params: Optional[dict] = WARM_START_PARAMS_V5,
    trials_csv: Optional[str] = None,
    seed: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Optuna search on a row-subsample, scored in KM on held-out vessels, same metric as the final fit.
    Returns {"best_params" (learning_rate included), "best_score_km", "best_iteration", "hit_cap",
             "n_complete", "n_pruned", "study"}.
    """
    import optuna

    n_tr = min(max_tune_rows, len(X_train))
    n_va = min(max_val_rows, len(X_val))
    X_tr = X_train.sample(n=n_tr, random_state=seed)
    y_tr = y_train.loc[X_tr.index]
    X_va = X_val.sample(n=n_va, random_state=seed)
    y_va = y_val.loc[X_va.index]
    w_tr = turn_sample_weight(X_tr)
    logger.info(f"Optuna search: {n_tr:,} train rows / {n_va:,} val rows, trials={n_trials}, "
                f"parallel={n_parallel_trials}, lr={learning_rate}, round cap={search_n_estimators}")

    per_trial_n_jobs = max(1, (os.cpu_count() or 4) // max(1, n_parallel_trials))

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "tree_method": "hist", "multi_strategy": FINAL_MULTI_STRATEGY, "objective": "reg:squarederror",
            "nthread": per_trial_n_jobs, "seed": seed, "max_bin": 256,
            "disable_default_eval_metric": True, "learning_rate": learning_rate,
            **_suggest_params(trial),
        }
        with threadpool_limits(limits=per_trial_n_jobs):
            dtrain = xgboost.QuantileDMatrix(X_tr, label=y_tr[list(TARGET_COLS)].values, weight=w_tr,
                                             enable_categorical=True, missing=np.nan, max_bin=256)
            dval = xgboost.QuantileDMatrix(X_va, label=y_va[list(TARGET_COLS)].values, enable_categorical=True,
                                           missing=np.nan, ref=dtrain, max_bin=256)
            er: dict = {}
            xgboost.train(
                params, dtrain, num_boost_round=search_n_estimators, evals=[(dval, "val")],
                custom_metric=make_pos_error_metric(), early_stopping_rounds=early_stopping_rounds,
                evals_result=er, verbose_eval=False, callbacks=[_OptunaPruneCallback(trial)],
            )
        curve = np.asarray(er["val"]["pos_err_km"])
        best_it = int(np.argmin(curve))
        trial.set_user_attr("best_iteration", best_it)
        trial.set_user_attr("hit_cap", bool(best_it >= search_n_estimators - early_stopping_rounds - 1))
        return float(curve[best_it])

    study = optuna.create_study(
        direction="minimize", study_name=study_name, storage=storage, load_if_exists=bool(storage),
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True, constant_liar=True, n_startup_trials=20),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=100, interval_steps=10),
    )

    if warm_start_params and len(study.trials) == 0:
        study.enqueue_trial(dict(warm_start_params))            # known-good v5 config as trial 0
    n_done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(0, n_trials - n_done), n_jobs=n_parallel_trials, show_progress_bar=True)

    best = study.best_trial
    states = [t.state.name for t in study.trials]
    if trials_csv:
        Path(trials_csv).parent.mkdir(parents=True, exist_ok=True)
        study.trials_dataframe().to_csv(trials_csv, index=False)
    try:
        importances = optuna.importance.get_param_importances(study)
        logger.info("Optuna param importances: " + ", ".join(f"{k}={v:.2f}" for k, v in importances.items()))
    except Exception as exc:                                    # too few complete trials, etc.
        logger.info(f"param importances unavailable: {exc}")
    logger.info(f"Optuna: best trial #{best.number} of {len(study.trials)} value={best.value:.5f} km "
                f"params={best.params} best_iteration={best.user_attrs.get('best_iteration')}")
    if best.number >= len(study.trials) - max(3, n_parallel_trials):
        logger.warning("Best trial is among the LAST few -> the search had not converged; run more trials "
                       "(pass optuna_storage= to resume this study).")
    if best.user_attrs.get("hit_cap"):
        logger.warning("Best trial hit the search round cap -> raise search_n_estimators.")
    return dict(
        best_params={"learning_rate": learning_rate, **best.params},
        best_score_km=float(best.value), best_iteration=int(best.user_attrs.get("best_iteration", -1)),
        hit_cap=bool(best.user_attrs.get("hit_cap")), n_complete=states.count("COMPLETE"),
        n_pruned=states.count("PRUNED"), study=study,
    )

# --------------------------------------------------------------------------
# 12. Training entry point
# --------------------------------------------------------------------------

DEFAULT_FINAL_PARAMS = dict(learning_rate=FINAL_LEARNING_RATE, **WARM_START_PARAMS_V5)   # used when do_hyperopt=False


def _quick_val_check(model, X_val: pd.DataFrame, y_val: pd.DataFrame, vessel_ids: np.ndarray, n_rows: int,
                     seed: int = RANDOM_STATE) -> Dict[str, Any]:
    """
    Predict a random `n_rows` subsample of val (v5 predicted ALL 19.8M val rows -- ~7.5 min -- and then
    again for the gate sweeps), score raw and default-gated, and choose the gating on it.
    Held-out vessels, never test.
    """
    n = len(X_val)
    idx = np.sort(np.random.default_rng(seed).choice(n, size=min(n, int(n_rows)), replace=False))
    Xq, yq, vq = X_val.iloc[idx], y_val.iloc[idx], np.asarray(vessel_ids)[idx]

    a_p, c_p = predict_along_cross_m(model, Xq)                     # metres
    a_t = yq[TARGET_ALONG].to_numpy(dtype=np.float64) * TARGET_SCALE_M
    c_t = yq[TARGET_CROSS].to_numpy(dtype=np.float64) * TARGET_SCALE_M
    speed = speed_ms_from_velocity(Xq[constants.POSTGRESQL.VEL_X_COL], Xq[constants.POSTGRESQL.VEL_Y_COL])
    mins = Xq[constants.GROUND_TRUTH.MINUTES_AHEAD].to_numpy()
    no_traffic = (Xq[constants.POSTGRESQL.HAS_TRAFFIC_COL] == 0).to_numpy()

    sweep = sweep_gating(a_p, c_p, a_t, c_t, speed, mins, vq, force_zero=no_traffic)
    best: GatingParams = sweep["best"]
    hybrid, ekf, raw = gated_errors_km(a_p, c_p, a_t, c_t, best, speed, mins, force_zero=no_traffic)
    report = metrics.full_report(
        hybrid, ekf, rot=Xq[constants.POSTGRESQL.ROT_COL].to_numpy(), minutes_ahead=mins, vessel_ids=vq,
        has_traffic=~no_traffic, include_outcome_buckets=False, n_boot=100,
    )
    report["raw_ungated"] = metrics.summarize(raw, ekf)          # model on every row, no skip/deadband/cap
    return {"n_rows": int(len(idx)), "sweep": sweep, "best_gating": best, "report": report}


# --------------------------------------------------------------------------
# 13. Training
# --------------------------------------------------------------------------

def train_xgboost_residual_model_with_cv_polars(
    model_out: str,
    report_out: str,
    ground_truth_path: str,
    features_path: Optional[str] = None,
    features_table: Optional[str] = None,
    train_ratio: float = 0.8,
    do_hyperopt: bool = True,
    n_trials: int = 100,
    search_n_estimators: int = 2000,
    n_parallel_trials: int = N_PARALLEL_TRIALS,
    use_external_memory: bool = False,
    log_file: Optional[str] = None,
    # ---- v6 additions ----
    checkpoint_dir: Optional[str] = None,          # e.g. "checkpoints/xgb_v7"  (a rolling checkpoint every checkpoint_interval rounds)
    checkpoint_interval: int = 100,
    resume_from_checkpoint: Optional[str] = None,  # latest_checkpoint("checkpoints/xgb_v7") after a crash
    optuna_storage: Optional[str] = None,          # "sqlite:///checkpoints/xgb/optuna_v7.db" to resume/extend the search
    warm_start_params: Optional[dict] = WARM_START_PARAMS_V5,
    final_learning_rate: float = FINAL_LEARNING_RATE,
    early_stop_val_rows: Optional[int] = 2_000_000,
    quick_val_rows: int = 2_000_000,
) -> dict:
    """
    Tune -> fit -> save -> choose gating -> save.  See the module docstring for what moved to evaluate_model.py.

    Files written next to model_out / report_out:
        <model_out>                       the booster (frame + null policy stored INSIDE it)
        <model_out minus .json>_meta.joblib  feature names, category maps, gating params
        <report_out>                      training report (tuning, fit, gating sweep, quick val check)
        <report_out stem>_evals.json      the full early-stopping learning curve
        <report_out stem>_optuna_trials.csv
        <report_out dir>/xgb_feature_contract.json
    The booster is written the moment the fit finishes -- before ANY evaluation.
    """
    # --- Setup logging to file (if requested) ---
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        logger.addHandler(file_handler)
        
        logger.info(f"Logging to file: {log_file}")
    

    report_dir = Path(report_out).parent
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(report_out).with_suffix("")
    timers: Dict[str, float] = {}
    report: Dict[str, Any] = {"target_frame": FRAME_ALONG_CROSS, "null_policy": NULL_POLICY_NATIVE,
                              "target_scale_m": TARGET_SCALE_M}

    # ------------------------------------------------------------------ data
    t = perf_counter()
    ground_truth = load_ground_truth_folder_polars(ground_truth_path)
    logger.info(f"[Timer] - Load ground truth: {perf_counter() - t:.2f}s")

    # Features
    t = perf_counter()
    features = load_engineered_features_polars(features_path, features_table)
    logger.info(f"Features Schema: {features.collect_schema().names()}")
    logger.info(f"[Timer] - Load features: {perf_counter() - t:.2f}s")

    needed_cols = [
        constants.POSTGRESQL.VESSEL_KEY_COL, constants.POSTGRESQL.TIMESTAMP_COL,
        constants.GROUND_TRUTH.RESIDUAL_LAT, constants.GROUND_TRUTH.RESIDUAL_LON,
        constants.GROUND_TRUTH.PRED_LAT,
    ] + BASE_FEATURES + SPATIAL_FEATURES + ENGINEERED_INTERACTION_FEATURES + CATEGORICAL_FEATURES

    t = perf_counter()
    merged = merge_ground_truth_with_features_polars(ground_truth, features)
    schema_cols = merged.collect_schema().names()
    
    merged = merged.select([c for c in needed_cols if c in schema_cols])
    merged = merged.collect(streaming=True).lazy()
    logger.info(f"[Timer] - Merge (materialized once): {perf_counter() - t:.2f}s")

    # Split merged dataset by train and test
    t = perf_counter()
    train_df, test_df = split_by_vessel_balanced_polars(merged, train_ratio=train_ratio)

    # Splitting train_df by vessel keeps the tuning validation set genuinely unseen,
    # matching how test_df is used.
    train_sub_df, val_df = split_by_vessel_balanced_polars(train_df, train_ratio=0.8)
    logger.info(f"[Timer] - Train/test split: {perf_counter() - t:.2f}s")
    logger.info(vessel_split_report({"train_sub": train_sub_df, "val": val_df, "test": test_df}))
    assert_vessel_disjoint(train_sub_df, val_df, test_df)

    # The test split is deliberately NOT materialised here (v5 built + predicted 24.6M test rows in the
    # training run); evaluate_model.py reproduces the identical split and scores it once.
    t = perf_counter()
    X_train_sub, y_train_sub, feature_names, category_maps = build_feature_matrix_polars(
        train_sub_df, fit_categories=True, apply_deadband=True, null_policy=NULL_POLICY_NATIVE,
    )

    with open(report_dir / "xgb_feature_contract.json", "w") as f:
        json.dump({"feature_names": feature_names, "category_maps": category_maps,
                   "target_frame": FRAME_ALONG_CROSS, "null_policy": NULL_POLICY_NATIVE,
                   "no_zero_fill": list(NO_ZERO_FILL_FEATURES)}, f, indent=2, default=str)

    X_val, y_val, _, _, extra_val = build_feature_matrix_polars(
        val_df, fit_categories=False, category_maps=category_maps,
        extra_cols=[constants.GROUND_TRUTH.PRED_LAT, constants.POSTGRESQL.VESSEL_KEY_COL],
        null_policy=NULL_POLICY_NATIVE,
    )
    X_val = X_val[feature_names]

    timers["build_feature_matrix_s"] = perf_counter() - t
    logger.info(f"[Timer] - Build Feature Matrix: {timers['build_feature_matrix_s']:.2f}s | "
                f"train_sub={len(X_train_sub):,} rows, val={len(X_val):,} rows")
    n_train_rows = int(len(X_train_sub))
    report["n_rows"] = {"train_sub": n_train_rows, "val": int(len(X_val))}

    # ------------------------------------------------------------------ tune
    t = perf_counter()
    if do_hyperopt:
        search = run_hyperparameter_search(
            X_train_sub, y_train_sub, X_val, y_val,
            n_trials=n_trials, n_parallel_trials=n_parallel_trials, search_n_estimators=search_n_estimators,
            storage=optuna_storage, study_name=model_out, warm_start_params=warm_start_params,
            trials_csv=str(stem) + "_optuna_trials.csv",
        )

        best_params = {**search["best_params"], "learning_rate": final_learning_rate}
        report["tuning"] = {k: v for k, v in search.items() if k != "study"}
        report["tuning"]["search_learning_rate"] = SEARCH_LEARNING_RATE
    else:
        best_params = {**DEFAULT_FINAL_PARAMS, "learning_rate": final_learning_rate}
        report["tuning"] = {"skipped": True}
    timers["tuning_s"] = perf_counter() - t
    logger.info(f"[Timer] - Tuning: {timers['tuning_s']:.2f}s | final params: {best_params}")
    report["best_params"] = best_params


    # ------------------------------------------------------------------ fit + IMMEDIATE save
    saved = {}

    def _save_now(booster):
        save_model_bundle(
            booster, model_out, feature_names, category_maps, GatingParams(),
            extra_meta={"best_params": best_params, "n_rows_train_sub": n_train_rows},
        )
        saved["ok"] = True

    t = perf_counter()
    evals_path = str(stem) + "_evals.json"
    common = dict(
        early_stop_val_rows=early_stop_val_rows, checkpoint_dir=checkpoint_dir, checkpoint_interval=checkpoint_interval,
        evals_result_path=evals_path, resume_from=resume_from_checkpoint, on_fit_complete=_save_now,
    )

    if use_external_memory:
        model = fit_final_model_external_memory_honest(
            train_lf=train_sub_df, feature_names=feature_names, category_maps=category_maps, best_params=best_params,
            X_val=X_val, y_val=y_val, iterator_cls=VesselExtMemIterator, val_lf=val_df,
            multi_strategy=FINAL_MULTI_STRATEGY, num_boost_round=3000, early_stopping_rounds=100, **common,
        )
    else:
        model = fit_final_model_in_memory_honest(
            X_train=X_train_sub, y_train=y_train_sub, X_val=X_val, y_val=y_val, best_params=best_params,
            multi_strategy=FINAL_MULTI_STRATEGY, num_boost_round=3000, early_stopping_rounds=100, **common,
        )
    timers["final_fit_s"] = perf_counter() - t
    logger.info(f"[Timer] - Final fit: {timers['final_fit_s']:.2f}s  (model already saved to {model_out})")
    report["final_fit"] = {
        "best_iteration": int(model.attr("best_iteration")), "n_trees": int(model.num_boosted_rounds()),
        "es_val_pos_err_km": float(model.best_val_pos_err_km), "es_val_rows": early_stop_val_rows,
        "seconds": timers["final_fit_s"], "evals_json": evals_path,
    }

    # ------------------------------------------------------------------ gating on a val subsample, then save again
    t = perf_counter()
    qv = _quick_val_check(model, X_val, y_val, extra_val[constants.POSTGRESQL.VESSEL_KEY_COL].to_numpy(), quick_val_rows)
    best_gating: GatingParams = qv["best_gating"]
    save_model_bundle(
        model, model_out, feature_names, category_maps, best_gating,
        extra_meta={"best_params": best_params, "n_rows_train_sub": n_train_rows},
    )

    timers["quick_val_and_gating_s"] = perf_counter() - t
    sw = qv["sweep"]
    report["gating"] = {
        "best": best_gating.to_dict(),
        "sweep_top10": sw["results"].to_dict(orient="records"),
        "references": sw["references"], "bootstrap": sw["boot"], "val_rows_used": qv["n_rows"],
    }
    report["val_quick"] = qv["report"]
    logger.info(metrics.format_line("val_quick raw ungated", qv["report"]["raw_ungated"]))
    logger.info(metrics.format_line("val_quick deployed  ", qv["report"]["overall"]))
    for name, s in qv["report"]["per_turn_bucket"].items():
        logger.info(metrics.format_line(f"val_quick {name}", s))
    logger.info(f"best gating: {best_gating.to_dict()} | best-minus-skip-only (km, <0 = deadband/cap helps): {sw['boot']['best_minus_skip_only']}")

    fi = feature_importance(model, feature_names)
    report["top_features_gain"] = fi.head(15).to_dict(orient="records")
    report["timers_s"] = timers
    
    with open(report_out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Training report saved to {report_out}. Next: python evaluate_model.py --model {model_out} ...")

    del X_train_sub, y_train_sub
    gc.collect()
    # return report
