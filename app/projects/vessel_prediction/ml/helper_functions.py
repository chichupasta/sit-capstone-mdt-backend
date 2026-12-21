# Imports
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy.interpolate import CubicSpline

# Local Imports
import app.projects.vessel_prediction.constants as constants

# Debug
import logging
logger = logging.getLogger(__name__)


# # ------------------------------------------
# # File Loading and Saving Functions
# # ------------------------------------------
# (filename is all FULL directory path)
def csv_to_dataframe(filename: str):
    df = pd.read_csv(filename)
    logger.info(f"Loaded {len(df)} rows from {filename}")
    return df

def csv_to_parquet(filename: str):
    path = Path(filename)
    output = Path(filename).with_suffix('.parquet')

    pl.scan_csv(path).sink_parquet(output)
    logger.info(f"Saved {output}")

def parquet_to_dataframe(filename: str):
    # df = pl.read_parquet(filename).to_pandas()
    df = pd.read_parquet(filename, engine="pyarrow")
    logger.info(f"Loaded {len(df)} rows from {filename}")
    return df

def parquet_to_csv(filename: str):
    path = Path(filename)
    output = Path(filename).with_suffix('.csv')

    pl.scan_parquet(path).sink_csv(output)
    logger.info(f"Saved {output}")

def dataframe_to_csv(filename: str, df: pd.DataFrame | pl.DataFrame):
    if isinstance(df, pd.DataFrame):
        df.to_csv(filename, index=False)
    elif isinstance(df, pl.DataFrame):
        df.write_csv(filename)
    else:
        raise TypeError("df must be a pandas or polars DataFrame")
    logger.info(f"Saved {filename}")

def dataframe_to_parquet(filename: str, df: pd.DataFrame | pl.DataFrame):
    if isinstance(df, pd.DataFrame):
        df.to_parquet(filename, engine='pyarrow', compression='snappy', index=False)
    elif isinstance(df, pl.DataFrame):
        df.write_parquet(filename, compression='snappy')
    else:
        raise TypeError("df must be a pandas or polars DataFrame")
    logger.info(f"Saved {filename}")

# # ------------------------------------------
# # Validation Functions
# # ------------------------------------------
def ensure_pandas(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df.to_pandas()
    return df

def ensure_polars(df: pd.DataFrame | pl.DataFrame) -> pl.DataFrame:
    if isinstance(df, pd.DataFrame):
        return pl.from_pandas(df)
    return df

# # ------------------------------------------
# # Cleaning Functions
# # ------------------------------------------
def clean_ais_timestamps(
    df: pd.DataFrame,
    timestamp_col: str = constants.AIS.TIMESTAMP_COL,
    vessel_col: str = constants.VESSEL_KEY_COL,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Ensure timestamps are datetime64[ns], sort by timestamp, 
    and optionally dedupe by timestamp. Returns a pandas DataFrame.

    :param df: Dataframe for cleaning timestamps
    :type df: pd.DataFrame

    :param timestamp_col: Name of timestamp column
    :type timestamp_col: str

    :param vessel_col: Name of vessel column
    :type vessel_col: str

    :param drop_duplicates: Whether to drop duplicated timestamps
    :type drop_duplicates: bool

    :returns: Cleaned pandas DataFrame
    :rtype: pd.DataFrame
    """

    df = ensure_pandas(df).copy()

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df[df[timestamp_col].notna()]

    # ensure dtype
    df[timestamp_col] = df[timestamp_col].astype("datetime64[ns]")

    # sort
    df = df.sort_values([vessel_col, timestamp_col]).reset_index(drop=True)

    if drop_duplicates and vessel_col in df:
        df = df.drop_duplicates(
            subset=[vessel_col, timestamp_col],
            keep="first"
        ).reset_index(drop=True)
    elif drop_duplicates:
        df = df.drop_duplicates(subset=[timestamp_col], keep='first').reset_index(drop=True)

    return df

def clean_ais_timestamps_with_cols(
    df: pd.DataFrame,
    timestamp_col: str = constants.AIS.TIMESTAMP_COL,
    col: list[str] = [constants.AIS.TIMESTAMP_COL, constants.VESSEL_KEY_COL],
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Ensure timestamps are datetime64[ns], sort by timestamp, 
    and optionally dedupe by timestamp. Returns a pandas DataFrame.

    :param df: Dataframe for cleaning timestamps
    :type df: pd.DataFrame

    :param timestamp_col: Name of timestamp column
    :type timestamp_col: str

    :param col: Name of columns to include when cleaning timestamps
    :type col: list[str]

    :param drop_duplicates: Whether to drop duplicated timestamps
    :type drop_duplicates: bool

    :returns: Cleaned pandas DataFrame
    :rtype: pd.DataFrame
    """

    df = ensure_pandas(df).copy()

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df[df[timestamp_col].notna()]

    # ensure dtype
    df[timestamp_col] = df[timestamp_col].astype("datetime64[ns]")

    # sort
    df = df.sort_values(col).reset_index(drop=True)

    if drop_duplicates and set(col).issubset(df.columns):
        df = df.drop_duplicates(
            subset=col,
            keep="first"
        ).reset_index(drop=True)
    elif drop_duplicates:
        df = df.drop_duplicates(subset=[timestamp_col], keep='first').reset_index(drop=True)

    return df

def filter_timestamp(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """
    Filter timestamps of a DataFrame to be within range
    of the start and end timestamp str.

    :param df: Dataframe for filtering timestamps
    :type df: pd.DataFrame

    :param start: Timestamp str to start with
    :type start: str

    :param end: Timestamp str to end with
    :type end: str

    :returns: Filtered pandas DataFrame
    :rtype: pd.DataFrame
    """
    df = ensure_pandas(df).copy()

    # filter using string comparison
    filtered_df = df[(df[constants.AIS.TIMESTAMP_COL] >= start) & (df[constants.AIS.TIMESTAMP_COL] <= end)]

    return filtered_df

# # ------------------------------------------
# # Validation Functions
# # ------------------------------------------
def validate_all_interpolated_vessels(df: pl.DataFrame) -> pl.DataFrame:
    """
    Validate the vessels with constrains set by constant values
    and dropping whole vessels with pings that violate constraints.

    :param df: DataFrame to validate for
    :type df: pl.DataFrame

    :returns: Validated DataFrame
    :rtype: pl.DataFrame
    """
    df = ensure_polars(df=df).clone()

    valid_vessels = (
        df.group_by(constants.VESSEL_KEY_COL)
        .agg((
                # checking the min max range of these columns
                pl.col(constants.AIS.LAT_COL)
                .is_between(
                    constants.LIMITS.LATITUDE.min,
                    constants.LIMITS.LATITUDE.max,
                )
                .all()
                &
                pl.col(constants.AIS.LON_COL)
                .is_between(
                    constants.LIMITS.LONGITUDE.min,
                    constants.LIMITS.LONGITUDE.max,
                )
                .all()
                &
                pl.col(constants.AIS.SOG_COL)
                .is_between(
                    constants.LIMITS.SOG.min,
                    constants.LIMITS.SOG.max,
                )
                .all()
                &
                pl.col(constants.AIS.COG_COL)
                .is_between(
                    constants.LIMITS.COG.min,
                    constants.LIMITS.COG.max,
                )
                .all()
            ).alias("is_valid")
        )
        .filter(pl.col("is_valid"))
        .select(constants.VESSEL_KEY_COL)
    )

    df_valid = df.join(
        valid_vessels,
        on=constants.VESSEL_KEY_COL,
        how="inner",
    )

    return df_valid

def first_valid(series):
    valid = series.dropna()
    return valid.iloc[0] if not valid.empty else None

# # ------------------------------------------
# # Helper Functions
# # ------------------------------------------
def get_vessel_info(df: pd.DataFrame) -> dict:
    """
    Get vessels info like name, imoNumber, mmsiNumber, callSign.

    """
    df = ensure_pandas(df=df)

    name = first_valid(series=df[constants.AIS.NAME_COL])
    imo = first_valid(series=df[constants.AIS.IMO_COL])
    mmsi = first_valid(series=df[constants.AIS.MMSI_COL])
    callsign = first_valid(series=df[constants.AIS.CALLSIGN_COL])

    return {
        constants.AIS.NAME_COL: name,
        constants.AIS.IMO_COL: int(imo) if imo is not None else None,
        constants.AIS.MMSI_COL: int(mmsi) if mmsi is not None else None,
        constants.AIS.CALLSIGN_COL: callsign
    }

def clamp_radians(val: float) -> float:
    val = val % (2 * np.pi)
    val = np.where(np.abs(val) < 1e-10, 0.0, val)

    return val

def _hampel_outlier_mask(
    series: pd.Series,
    window: int = 5,
    n_sigmas: float = 3.0,
    min_periods: int = 3,
) -> np.ndarray:
    """
    Flags points that deviate from the ROLLING MEDIAN of their local
    neighborhood by more than n_sigmas * robust-MAD. Median/MAD are
    themselves robust to a single spike (won't shift because of the
    bad point), unlike mean/std -- so a lone glitch ping gets caught
    without needing global thresholds per vessel.

    O(n * window) with a small fixed window (default 5) -- negligible
    overhead added to a loop that's already per-vessel.
    """
    if len(series) < min_periods:
        return np.zeros(len(series), dtype=bool)

    rolling = series.rolling(window=window, center=True, min_periods=min_periods)
    med = rolling.median()
    mad = rolling.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)

    # 1.4826 scales MAD to be std-dev-equivalent for normal data
    threshold = n_sigmas * 1.4826 * mad

    # guard against near-zero MAD (e.g. a flat window) flagging tiny
    # float noise as an outlier -- require a minimum absolute deviation too
    threshold = np.maximum(threshold.fillna(0), series.abs().median() * 0.05 + 1e-6)

    deviation = (series - med).abs()
    return (deviation > threshold).fillna(False).to_numpy()

# # ------------------------------------------
# # Vessel Key Disambiguation
# # ------------------------------------------

def _mask_synthetic_placeholder_names(
    df: pl.LazyFrame,
    name_col: str,
    mmsi_col: str,
) -> pl.LazyFrame:
    """
    Some AIS feeds synthesize a placeholder vessel name from the MMSI itself
    when the real name (static message type 5) hasn't been received yet —
    e.g. MMSI 352421000 shows up with name "M352421000". That is NOT a real,
    conflicting vessel name; it's a "name unknown" marker that happens to be
    derived from data we already have. Null it out before disambiguation so
    it doesn't get treated as a genuine second vessel name.
    """
    mmsi_str = pl.col(mmsi_col).cast(pl.Utf8, strict=False).str.strip_chars()
    name_str = pl.col(name_col).cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase()

    is_synthetic = (
        mmsi_str.is_not_null()
        & name_str.is_not_null()
        & (
            (name_str == (pl.lit("M") + mmsi_str))
            | (name_str == mmsi_str)
        )
    )

    return df.with_columns(
        pl.when(is_synthetic).then(None).otherwise(pl.col(name_col)).alias(name_col)
    )


def _disambiguate_attribute(
    df: pl.LazyFrame,
    attr_col: str,
    alias: str,
    primary_key_col: str,
    timestamp_col: str,
    cast_utf8: bool = False,
) -> pl.LazyFrame:
    """
    Resolve one disambiguating attribute (e.g. flag, type, name) per
    vessel-key group.

    Rule:
      - 2+ distinct NON-null values in the group -> an actual conflict,
        the attribute always splits the group. NULL rows within a split
        group that are bracketed by the SAME value on both sides are filled
        with that value; everything else NULL becomes its own "NULL"
        bucket.
      - 0 or 1 distinct non-null value in the group -> there is nothing to
        disambiguate against, so the attribute NEVER splits, no matter how
        NULLs are positioned. This includes a NULL run bracketed by the
        same value on both sides, and also a NULL run with nothing on one
        side to bracket against (e.g. a dropout at the very start or end of
        the vessel's track, before the first ping or after the last ping
        that carried this attribute) — both are ordinary metadata gaps on
        one continuous vessel, not evidence of a second one. Every NULL is
        filled with the single known value (or left null if none exists).

    Splitting purely off of NULL placement (irrespective of whether a real
    conflicting value exists) used to be possible here and caused vessels
    with a single, consistently-reported attribute value plus an ordinary
    reporting gap to get incorrectly fragmented into a real-value group and
    a spurious "..._sub_NULL" group, silently dropping the true value for
    the fragment that inherited the NULL bucket. Splitting is now gated
    strictly on an actual competing value being present.

    If you need to separately flag near-simultaneous NULL-vs-known pings as
    possible duplicate transponders (two vessels broadcasting under the same
    key with only one of them ever reporting this attribute), that needs to
    be a distinct check layered on top — this function no longer infers it
    from NULL density/position alone, since that heuristic was the source
    of the false-positive splits described above.

    Adds two columns that the caller is responsible for eventually dropping:
    f"_{alias}_resolved" (value to use — safe NULLs filled in) and
    f"_{alias}_split" (bool, whether this attribute discriminates the group).
    """
    norm_col = f"_{alias}_norm"   # "NULL" string sentinel, used for grouping/suffix
    real_col = f"_{alias}_real"   # true null for missing, used for fill logic

    value_expr = pl.col(attr_col)
    if cast_utf8:
        value_expr = value_expr.cast(pl.Utf8, strict=False)
    value_expr = value_expr.str.strip_chars().replace("", None)

    df = (
        df.sort([primary_key_col, timestamp_col])
        .with_columns(value_expr.alias(real_col))
        .with_columns(pl.col(real_col).fill_null("NULL").alias(norm_col))
    )

    # nearest known (non-null) value immediately before / after this row,
    # within the same primary key, in time order
    df = df.with_columns([
        pl.col(real_col).forward_fill().over(primary_key_col).alias(f"_{alias}_prev"),
        pl.col(real_col).backward_fill().over(primary_key_col).alias(f"_{alias}_next"),
    ])

    bracketed_same = (
        pl.col(f"_{alias}_prev").is_not_null()
        & pl.col(f"_{alias}_next").is_not_null()
        & (pl.col(f"_{alias}_prev") == pl.col(f"_{alias}_next"))
    )

    df = df.with_columns([
        pl.col(norm_col).filter(pl.col(norm_col) != "NULL")
            .n_unique().over(primary_key_col).alias(f"_{alias}_n_nonnull"),
        pl.col(norm_col).filter(pl.col(norm_col) != "NULL")
            .first().over(primary_key_col).alias(f"_{alias}_known_value"),
        bracketed_same.alias(f"_{alias}_bracketed_same"),
    ])

    is_null = pl.col(norm_col) == "NULL"

    # A split is only ever justified by an ACTUAL conflict: 2+ distinct
    # known (non-null) values somewhere in the group. With 0 or 1 known
    # value there is nothing to disambiguate against, so a NULL run —
    # however it's positioned (interior, or a dropout at the very start/
    # end of the track with nothing on one side to bracket against) — is
    # just a metadata gap, never a split. Every NULL in that case gets
    # filled with the single known value via the `otherwise(known_value)`
    # branch below.
    df = df.with_columns(
        (pl.col(f"_{alias}_n_nonnull") > 1).alias(f"_{alias}_split")
    )

    df = df.with_columns(
        pl.when(~is_null)
        .then(pl.col(real_col))
        .when(pl.col(f"_{alias}_split"))
        .then(pl.lit("NULL"))
        .when(pl.col(f"_{alias}_bracketed_same"))
        .then(pl.col(f"_{alias}_prev"))
        .otherwise(pl.col(f"_{alias}_known_value"))
        .alias(f"_{alias}_resolved")
    )

    return df.drop([
        norm_col, real_col,
        f"_{alias}_prev", f"_{alias}_next", f"_{alias}_bracketed_same",
        f"_{alias}_n_nonnull", f"_{alias}_known_value",
    ])

# # ------------------------------------------
# # Preprocessing Functions
# # ------------------------------------------
def load_vessel_data(filename: str, filter: bool = True, interpolate: bool = False, interval_minutes: int = 1) -> pl.DataFrame:
    """
    Lazy load the vessel data and filter it with requirements until 
    it is ready to be collected.

    :param filename: Filepath to load from
    :type filename: str

    :param filter: Whether to filter the data
    :type filter: bool

    :param interpolate: Whether to interpolate to regular intervals
    :type interpolate: bool

    :param interval_minutes: Target interval in minutes (default 1)
    :type interval_minutes: int

    :returns: DataFrame with data loaded
    :rtype: pl.DataFrame
    """
    logger.info(f"Loading {filename}...")

    # get the file type of vessel data
    suffix = Path(filename).suffix.lower()

    # choose loader based on file type
    if suffix == '.csv':
        df = pl.scan_csv(filename)
    elif suffix == '.parquet':
        df = pl.scan_parquet(filename)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    
    # set the conditions for a valid category
    imo_valid = (
        pl.col(constants.AIS.IMO_COL)
        .cast(pl.Int64, strict=False)
        .is_between(1_000_000, 9_999_999) # 7 digit usually
    )
    mmsi_valid = (
        pl.col(constants.AIS.MMSI_COL)
        .cast(pl.Int64, strict=False)
        .is_between(100_000_000, 999_999_999) # 9 digit usually
    )
    callsign_valid  = pl.col(constants.AIS.CALLSIGN_COL) != ""  # not empty
    name_valid      = pl.col(constants.AIS.NAME_COL) != ""      # not empty

    # -------------------------------------------------
    # LAYER 1: hard impossible lat/lon values
    # -------------------------------------------------
    # valid range + drop AIS null-island default (0.0, 0.0)
    lat_physically_valid = pl.col(constants.AIS.LAT_COL).is_between(-90.0, 90.0)
    lon_physically_valid = pl.col(constants.AIS.LON_COL).is_between(-180.0, 180.0)
    not_null_island = ~(
        (pl.col(constants.AIS.LAT_COL).abs() < 0.001) &
        (pl.col(constants.AIS.LON_COL).abs() < 0.001)
    )

    # -------------------------------------------------
    # LAYER 2: Singapore waters region of interest (loose bounding box)
    # Covers full Malacca Strait approach, Singapore Strait, southern South China Sea.
    # Applied at VESSEL level: keep a vessel if ANY ping falls inside the ROI,
    # so full approach/departure tracks are preserved.
    # -------------------------------------------------
    ROI_LAT_MIN, ROI_LAT_MAX = 0.5, 6.0    # ~Riau Islands to southern Peninsula Malaysia
    ROI_LON_MIN, ROI_LON_MAX = 98.0, 108.0 # Malacca Strait mouth to beyond Batam/Bintan
    in_roi = (
        pl.col(constants.AIS.LAT_COL).is_between(ROI_LAT_MIN, ROI_LAT_MAX) &
        pl.col(constants.AIS.LON_COL).is_between(ROI_LON_MIN, ROI_LON_MAX)
    )

    if filter:
        df = (

            df

            # validate timestamp
            .with_columns(
                pl.col(constants.AIS.TIMESTAMP_COL).str.to_datetime(strict=False)
            )

            .filter(
                pl.col(constants.AIS.TIMESTAMP_COL).is_not_null()
            )

            .filter(
                pl.col(constants.AIS.IMO_COL).is_null()
                | (
                    pl.col(constants.AIS.IMO_COL)
                    .cast(pl.Utf8, strict=False)
                    .str.strip_chars()
                    .ne("")
                ),

                pl.col(constants.AIS.MMSI_COL).is_null()
                | (
                    pl.col(constants.AIS.MMSI_COL)
                    .cast(pl.Utf8, strict=False)
                    .str.strip_chars()
                    .ne("")
                )
            )

            # -------------------------------------------------
            # LAYER 1: drop pings with physically impossible coordinates
            # -------------------------------------------------
            .filter(lat_physically_valid & lon_physically_valid & not_null_island)

            # standardize text
            .with_columns([
                pl.col(constants.AIS.CALLSIGN_COL)
                .fill_null('')
                .str.strip_chars()
                .str.to_uppercase()
            ])

            # filter rubbish names
            .filter(
                (pl.col(constants.AIS.NAME_COL) != '') &
                (~pl.col(constants.AIS.NAME_COL).is_in([
                        '#',
                        '-',
                        '.',
                        'UNKNOWN',
                        'N/A',
                        'NULL',
                        'NONE',
                        'TBA'
                    ])) &
                (pl.col(constants.AIS.NAME_COL).str.contains(r'[A-Z]')) &
                (pl.col(constants.AIS.NAME_COL).str.len_chars() >= 2)
            )

            # validate call sign
            # NOTE: previously also required at least one digit (`\d`), which
            # incorrectly nulled out legitimate all-letter ITU callsigns (e.g.
            # Panama-flagged vessels commonly get plain 4-letter callsigns like
            # "HPPN", no digit at all). That requirement wiped the callsign for
            # *every* ping of such a vessel, not just during metadata dropouts --
            # masking the disambiguation/propagation fixes entirely, since there
            # was never a known value left for them to work with.
            .with_columns(
                pl.when(
                    pl.col(constants.AIS.CALLSIGN_COL).str.contains(r'^[A-Z0-9]{4,9}$') &  # only letters/numbers
                    pl.col(constants.AIS.CALLSIGN_COL).str.contains(r'[A-Z]')               # at least one letter
                )
                .then(pl.col(constants.AIS.CALLSIGN_COL))
                .otherwise(None)
                .alias(constants.AIS.CALLSIGN_COL)
            )

            # try new vessel key: IMO > MMSI > callsign > name
            .with_columns(
                # -------------------------
                # Vessel key (value)
                # -------------------------
                pl.coalesce(
                    pl.when(imo_valid).then(pl.col(constants.AIS.IMO_COL).cast(pl.Utf8)),
                    pl.when(mmsi_valid).then(pl.col(constants.AIS.MMSI_COL).cast(pl.Utf8)),
                    pl.when(callsign_valid).then(pl.col(constants.AIS.CALLSIGN_COL)),
                    pl.when(name_valid).then(pl.col(constants.AIS.NAME_COL)),
                ).alias(constants.VESSEL_KEY_COL),

                # -------------------------
                # Vessel key type
                # -------------------------
                pl.when(imo_valid).then(pl.lit(constants.AIS.IMO_COL))
                .when(mmsi_valid).then(pl.lit(constants.AIS.MMSI_COL))
                .when(callsign_valid).then(pl.lit(constants.AIS.CALLSIGN_COL))
                .when(name_valid).then(pl.lit(constants.AIS.NAME_COL))
                .otherwise(None)
                .alias(constants.VESSEL_KEY_TYPE_COL),
            )

            # Disambiguation: for each vessel key group, find attributes that vary across rows.
            #
            # Strategy per disambiguating attribute (see `_disambiguate_attribute`):
            #   - 1. Normalise: cast to Utf8, replace null/empty with the literal string "NULL"
            #   - 2. If the group has 2+ distinct NON-null values -> discriminating (real conflict)
            #   - 3. If the group has some NULL pings for this attribute:
            #        - "isolated" small runs, or NULL runs bracketed by the SAME known
            #          value on both sides -> treated as a data-quality gap, filled in
            #          with that known value, NOT discriminating
            #        - otherwise (2+ real conflicting values, or NULLs not cleanly
            #          bracketed and not isolated) -> discriminating, kept as its own
            #          "NULL" bucket
            #   - 4. Discriminating attributes carry the row's own (resolved) value into
            #     the sub-suffix; the sub-suffix type uses the constant column name
            #
            # Placeholder-name masking: some feeds synthesize a name like "M<mmsi>" when
            # the real name hasn't arrived yet. That's not a real conflicting name, so it's
            # nulled out before disambiguation runs (see `_mask_synthetic_placeholder_names`).
            #
            # Example A (real conflict, always splits):
            #   MMSI 563041410 has rows with flag "SV" and rows with flag "SG" -> flag is
            #   discriminating -> rows become vesselKey "563041410_sub_SV" / "..._sub_SG"
            #
            # Example B (data-quality gap, does NOT split):
            #   IMO 9230971 "SKADI" has a 90-second stretch where callsign/type/flag all go
            #   NULL, then resume their prior values ("HPPN"/"239"/"PA") -> bracketed by the
            #   same value on both sides -> filled back in, no split, no orphan vessel key
            # -------------------------------------------------

            .pipe(_mask_synthetic_placeholder_names, name_col=constants.AIS.NAME_COL,
                  mmsi_col=constants.AIS.MMSI_COL)
            .pipe(_disambiguate_attribute, attr_col=constants.AIS.IMO_COL, alias="imo",
                  primary_key_col=constants.VESSEL_KEY_COL, timestamp_col=constants.AIS.TIMESTAMP_COL,
                  cast_utf8=True)
            .pipe(_disambiguate_attribute, attr_col=constants.AIS.MMSI_COL, alias="mmsi",
                  primary_key_col=constants.VESSEL_KEY_COL, timestamp_col=constants.AIS.TIMESTAMP_COL,
                  cast_utf8=True)
            .pipe(_disambiguate_attribute, attr_col=constants.AIS.CALLSIGN_COL, alias="callsign",
                  primary_key_col=constants.VESSEL_KEY_COL, timestamp_col=constants.AIS.TIMESTAMP_COL)
            .pipe(_disambiguate_attribute, attr_col=constants.AIS.NAME_COL, alias="name",
                  primary_key_col=constants.VESSEL_KEY_COL, timestamp_col=constants.AIS.TIMESTAMP_COL)
            .pipe(_disambiguate_attribute, attr_col=constants.AIS.FLAG_COL, alias="flag",
                  primary_key_col=constants.VESSEL_KEY_COL, timestamp_col=constants.AIS.TIMESTAMP_COL)
            .pipe(_disambiguate_attribute, attr_col=constants.AIS.TYPE_COL, alias="type",
                  primary_key_col=constants.VESSEL_KEY_COL, timestamp_col=constants.AIS.TIMESTAMP_COL,
                  cast_utf8=True)

            # Step 3: for discriminating attributes, carry the row's OWN resolved value as the
            # suffix part; for non-discriminating attributes, contribute an empty string
            # (ignored in concat below).
            .with_columns([
                pl.when(pl.col("_imo_split"))
                .then(pl.col("_imo_resolved")).otherwise(pl.lit("")).alias("_split_imo"),
                pl.when(pl.col("_mmsi_split"))
                .then(pl.col("_mmsi_resolved")).otherwise(pl.lit("")).alias("_split_mmsi"),
                pl.when(pl.col("_callsign_split"))
                .then(pl.col("_callsign_resolved")).otherwise(pl.lit("")).alias("_split_callsign"),
                pl.when(pl.col("_name_split"))
                .then(pl.col("_name_resolved")).otherwise(pl.lit("")).alias("_split_name"),
                pl.when(pl.col("_flag_split"))
                .then(pl.col("_flag_resolved")).otherwise(pl.lit("")).alias("_split_flag"),
                pl.when(pl.col("_type_split"))
                .then(pl.col("_type_resolved")).otherwise(pl.lit("")).alias("_split_type"),
            ])

            # Step 4: mirror for the type suffix - use the constant column name when discriminating.
            .with_columns([
                pl.when(pl.col("_imo_split"))
                .then(pl.lit(constants.AIS.IMO_COL)).otherwise(pl.lit("")).alias("_split_imo_type"),
                pl.when(pl.col("_mmsi_split"))
                .then(pl.lit(constants.AIS.MMSI_COL)).otherwise(pl.lit("")).alias("_split_mmsi_type"),
                pl.when(pl.col("_callsign_split"))
                .then(pl.lit(constants.AIS.CALLSIGN_COL)).otherwise(pl.lit("")).alias("_split_callsign_type"),
                pl.when(pl.col("_name_split"))
                .then(pl.lit(constants.AIS.NAME_COL)).otherwise(pl.lit("")).alias("_split_name_type"),
                pl.when(pl.col("_flag_split"))
                .then(pl.lit(constants.AIS.FLAG_COL)).otherwise(pl.lit("")).alias("_split_flag_type"),
                pl.when(pl.col("_type_split"))
                .then(pl.lit(constants.AIS.TYPE_COL)).otherwise(pl.lit("")).alias("_split_type_type"),
            ])

            # Step 5: concatenate non-empty parts into a single suffix string, then strip stray
            # underscores that arise from the empty-string placeholders.
            .with_columns(
                pl.concat_str(
                    [
                        pl.col("_split_imo"),
                        pl.col("_split_mmsi"),
                        pl.col("_split_callsign"),
                        pl.col("_split_name"),
                        pl.col("_split_flag"),
                        pl.col("_split_type"),
                    ],
                    separator="_",
                    ignore_nulls=True,
                )
                # strip any leading/trailing underscores left by empty parts
                .str.strip_chars("_")
                # collapse any run of underscores produced by adjacent empty parts
                .str.replace_all(r"_+", "_")
                .alias("_split_suffix")
            )

            .with_columns(
                pl.concat_str(
                    [
                        pl.col("_split_imo_type"),
                        pl.col("_split_mmsi_type"),
                        pl.col("_split_callsign_type"),
                        pl.col("_split_name_type"),
                        pl.col("_split_flag_type"),
                        pl.col("_split_type_type"),
                    ],
                    separator="_",
                    ignore_nulls=True,
                )
                # strip any leading/trailing underscores left by empty parts
                .str.strip_chars("_")
                # collapse any run of underscores produced by adjacent empty parts
                .str.replace_all(r"_+", "_")
                .alias("_split_suffix_type")
            )

            # Step 6: apply the suffix to vessel key and vessel key type.
            # When a group is unambiguous, _split_suffix is "" and the keys are left unchanged.
            .with_columns(
                pl.when(pl.col("_split_suffix") != "")
                .then(pl.col(constants.VESSEL_KEY_COL) + "_sub_" + pl.col("_split_suffix"))
                .otherwise(pl.col(constants.VESSEL_KEY_COL))
                .alias(constants.VESSEL_KEY_COL),

                pl.when(pl.col("_split_suffix_type") != "")
                .then(pl.col(constants.VESSEL_KEY_TYPE_COL) + "_sub_" + pl.col("_split_suffix_type"))
                .otherwise(pl.col(constants.VESSEL_KEY_TYPE_COL))
                .alias(constants.VESSEL_KEY_TYPE_COL),
            )

            # Step 7: write the resolved (gap-filled) values back into the actual
            # attribute columns. `_disambiguate_attribute` already computed the
            # "safe to use" value per row -- the real value where known, or the
            # bracketing/known value filled in where it was just a metadata
            # dropout on one continuous vessel. Previously these `_resolved`
            # columns were only used to build the vesselKey suffix and then
            # discarded, so a non-splitting gap (the common case) still left
            # the actual callSign/name/flag/type/imo/mmsi columns null for
            # those ping rows -- even though nothing downstream (interpolation,
            # static-value extraction, etc.) had any way of knowing the gap was
            # already resolved. Writing it back here means every consumer of
            # this dataframe sees the cleaned-up value, not just the vesselKey.
            #
            # The "NULL" placeholder string is only ever produced for rows in
            # a genuinely split (2+ real conflicting values) group that aren't
            # cleanly attributable to either side -- that represents real
            # ambiguity, so it's converted back to an actual null rather than
            # the literal string.
            .with_columns([
                pl.col("_imo_resolved").replace("NULL", None)
                    .cast(pl.Int64, strict=False).alias(constants.AIS.IMO_COL),
                pl.col("_mmsi_resolved").replace("NULL", None)
                    .cast(pl.Int64, strict=False).alias(constants.AIS.MMSI_COL),
                pl.col("_callsign_resolved").replace("NULL", None)
                    .alias(constants.AIS.CALLSIGN_COL),
                pl.col("_name_resolved").replace("NULL", None)
                    .alias(constants.AIS.NAME_COL),
                pl.col("_flag_resolved").replace("NULL", None)
                    .alias(constants.AIS.FLAG_COL),
                pl.col("_type_resolved").replace("NULL", None)
                    .alias(constants.AIS.TYPE_COL),
            ])

            # drop temp columns
            .drop([
                "_imo_resolved", "_imo_split", "_mmsi_resolved", "_mmsi_split",
                "_callsign_resolved", "_callsign_split", "_name_resolved", "_name_split",
                "_flag_resolved", "_flag_split", "_type_resolved", "_type_split",
                "_split_flag", "_split_callsign", "_split_name", "_split_type", "_split_imo", "_split_mmsi",
                "_split_flag_type", "_split_callsign_type", "_split_name_type", "_split_type_type", "_split_imo_type", "_split_mmsi_type",
                "_split_suffix", "_split_suffix_type"
            ])

            # -------------------------------------------------
            # LAYER 2: keep only vessels that have at least one ping inside Singapore waters ROI.
            # Vessel-level filter — full tracks (approach + departure) are preserved.
            # -------------------------------------------------
            .with_columns(in_roi.alias("_in_roi"))
            .filter(pl.col("_in_roi").any().over(constants.VESSEL_KEY_COL))
            .drop("_in_roi")

            # remove unidentified
            .filter(
                pl.col(constants.VESSEL_KEY_COL).is_not_null()
            )

            # minimum vessel ping size
            .filter(
                pl.len().over(constants.VESSEL_KEY_COL) >= 5
            )

            # sorting
            .sort([constants.VESSEL_KEY_COL, constants.AIS.TIMESTAMP_COL])

            # execute everything finally
            .collect()
        )
    else:
        df = (
            df

            .collect()
        )

    # do interpolation after collection
    if interpolate:
        logger.info(f"Interpolating {filename}...")
        df = interpolate_all_vessels(df, interval_minutes=interval_minutes)

        # timestamp column does exist
        if constants.AIS.TIMESTAMP_COL in df:
            # convert all the timestamp to this format before returning
            if df.schema[constants.AIS.TIMESTAMP_COL] == pl.Datetime:
                df = df.with_columns(
                    pl.col(constants.AIS.TIMESTAMP_COL)
                    .dt.strftime("%Y-%m-%d %H:%M:%S")
                )

        df = validate_all_interpolated_vessels(df=df)

    else:
        # timestamp column doesnt exist
        if constants.AIS.TIMESTAMP_COL not in df:
            return df

        # convert all the timestamp to this format before returning
        if df.schema[constants.AIS.TIMESTAMP_COL] == pl.Datetime:
            df = df.with_columns(
                pl.col(constants.AIS.TIMESTAMP_COL)
                .dt.strftime("%Y-%m-%d %H:%M:%S")
            )

    return df

def interpolate_all_vessels(df: pd.DataFrame, interval_minutes: int = 1) -> pl.DataFrame:
    """
    Interpolate trajectories for all vessels to regular time intervals.

    :param df: DataFrame with multiple vessels (must have VESSEL_KEY_COL)
    :type df: pd.DataFrame

    :param interval_minutes: Target interval in minutes (default 1)
    :type interval_minutes: int

    :returns: Interpolated DataFrame with regular intervals
    :rtype: pl.DataFrame
    """
    # convert to pandas for easier interpolation
    df_pd = ensure_pandas(df)

    # a vessel's interpolated 1-minute grid must clear both of these to be
    # kept -- otherwise it's most likely a metadata-driven fragment rather
    # than a usable track (see safety-net check below)
    MIN_VALID_INTERP_POINTS = 2
    MIN_VALID_INTERP_FRACTION = 0.2 # 20%

    interpolated_dfs = []

    # progress bar values
    n_vessels = df_pd[constants.VESSEL_KEY_COL].nunique()
    bar_width = 40
    start_time = time.time()

    from tqdm import tqdm
    from joblib import Parallel, delayed

    def _process_one_vessel(vessel_key, group, interval_minutes):
        group = group.sort_values(constants.AIS.TIMESTAMP_COL).reset_index(drop=True)
        if len(group) < 3:
            return None
        try:
            _, interpolated = preprocess_ais(group, interval=interval_minutes, do_interval=True, smooth=True)
        except Exception as e:
            logger.warning(f"Vessel {vessel_key} interpolation failed ({e}), skipping...")
            return None

        # -------------------------------------------------
        # Safety net: drop vessel keys whose interpolated output is
        # mostly NaN. This can happen even after disambiguation fixes
        # (e.g. a metadata-driven fragment that only has a couple of raw
        # pings clustered in a short window, padded out with NaN across
        # the vessel's full nominal time range) -- rather than silently
        # deliver a near-empty "ghost" track, skip it and log why.
        # -------------------------------------------------
        valid_mask = (
            interpolated[constants.AIS.LAT_COL].notna()
            & interpolated[constants.AIS.LON_COL].notna()
        )
        n_valid = int(valid_mask.sum())
        n_total = len(interpolated)
        valid_fraction = (n_valid / n_total) if n_total else 0.0

        if n_valid < MIN_VALID_INTERP_POINTS or valid_fraction < MIN_VALID_INTERP_FRACTION:
            logger.warning(
                f"Vessel {vessel_key}: interpolated output only has {n_valid} valid "
                f"lat/lon point(s) ({valid_fraction:.1%} of {n_total} rows) -- looks like "
                f"a metadata-driven fragment rather than a real track, skipping."
            )
            return None
            
        return interpolated
    
    groups = list(df_pd.groupby(constants.VESSEL_KEY_COL, sort=False))

    # For tqdm that updates on job complete instead of dispatch
    # pip install tqdm-joblib
    # from tqdm_joblib import tqdm_joblib

    # with tqdm_joblib(tqdm(desc="Interpolating vessels", total=len(groups))):
    #     results = Parallel(n_jobs=-1)(
    #         delayed(_process_one_vessel)(k, g, interval_minutes)
    #         for k, g in groups
    #     )

    results = Parallel(n_jobs=4)(
        delayed(_process_one_vessel)(k, g, interval_minutes)
        for k, g in tqdm(
            groups,
            total=len(groups),
            desc="Interpolating vessels",
            unit="vessel",
        )
    )
    interpolated_dfs = [r for r in results if r is not None]

    # group by vessel key and interpolate each vessel
    # for i, (vessel_key, group) in enumerate(
    #     df_pd.groupby(constants.VESSEL_KEY_COL),
    #     start=1
    # ):
    #     # update progress bar every few vessels
    #     if i % 10 == 0 or i == n_vessels:
    #         pct = i / n_vessels
    #         filled = int(bar_width * pct)
    #         bar = "█" * filled + "-" * (bar_width - filled)

    #         elapsed = time.time() - start_time
    #         rate = i / elapsed if elapsed > 0 else 0
    #         remaining = (n_vessels - i) / rate if rate > 0 else 0

    #         print(
    #             f"\r[{bar}] {pct:6.1%} "
    #             f"({i}/{n_vessels}) ETA: {remaining:.0f}",
    #             end="",
    #             flush=True
    #         )

    #     # ensure sorted by timestamp
    #     group = group.sort_values(constants.AIS.TIMESTAMP_COL).reset_index(drop=True)
        
    #     # skip vessels with too few points for meaningful interpolation
    #     if len(group) < 3:
    #         logger.warning(f"Warning: Vessel {vessel_key} has only {len(group)} points, skipping vessel...")
    #         # interpolated_dfs.append(group)
    #         continue
        
    #     try:
    #         diffs = (group[constants.AIS.TIMESTAMP_COL]
    #             .diff()
    #             .dt.total_seconds()
    #             .dropna()
    #             .to_numpy())

    #         if len(diffs) > 10:
    #             pct_sub2s = np.mean(diffs < constants.MAX_GAP_BETWEEN_PINGS) * 2.0 # multiply by 2 as this only calculate from one ping's side
    #             # if pct_sub2s > 0.05:  # >5% of gaps are <2 seconds
    #             #     logger.warning(
    #             #         f"Vessel {vessel_key}: {pct_sub2s:.1%} of ping gaps <2s — "
    #             #         f"possible merged data feeds. Consider attribute-based split."
    #             #     )

    #         _, group_interpolated = preprocess_ais(
    #             group,
    #             interval=interval_minutes,
    #             do_interval=True,
    #             smooth=True
    #         )

    #         # -------------------------------------------------
    #         # Safety net: drop vessel keys whose interpolated output is
    #         # mostly NaN. This can happen even after disambiguation fixes
    #         # (e.g. a metadata-driven fragment that only has a couple of raw
    #         # pings clustered in a short window, padded out with NaN across
    #         # the vessel's full nominal time range) -- rather than silently
    #         # deliver a near-empty "ghost" track, skip it and log why.
    #         # -------------------------------------------------
    #         valid_mask = (
    #             group_interpolated[constants.AIS.LAT_COL].notna()
    #             & group_interpolated[constants.AIS.LON_COL].notna()
    #         )
    #         n_valid = int(valid_mask.sum())
    #         n_total = len(group_interpolated)
    #         valid_fraction = (n_valid / n_total) if n_total else 0.0

    #         if n_valid < MIN_VALID_INTERP_POINTS or valid_fraction < MIN_VALID_INTERP_FRACTION:
    #             logger.warning(
    #                 f"Vessel {vessel_key}: interpolated output only has {n_valid} valid "
    #                 f"lat/lon point(s) ({valid_fraction:.1%} of {n_total} rows) -- looks like "
    #                 f"a metadata-driven fragment rather than a real track, skipping."
    #             )
    #             continue

    #         interpolated_dfs.append(group_interpolated)
    #     except Exception as e:
    #         logger.warning(f"Warning: Vessel {vessel_key} interpolation failed ({e}), skipping vessel...")

    if not interpolated_dfs:
        logger.warning("Warning: No vessels were interpolated, returning original data")
        return pl.from_pandas(ensure_pandas(df))
    
    # combine all interpolated vessels
    result_pd = pd.concat(interpolated_dfs, ignore_index=True)
    
    # convert back to polars
    return pl.from_pandas(result_pd)

def group_vessels(df: pl.DataFrame) -> dict:
    """
    Returns grouped vessels DataFrame where every
    vessel will have its own DataFrame of positions,
    timestamps and other original data.

    :param df: Dataframe to group vessels with
    :type df: pl.DataFrame

    :returns: Dictionary of key values being vessel keys
    and the values being the dataframe of the vessel
    :rtype: dict
    """
    # convert to polars
    df = ensure_polars(df)

    # group by vesselKey
    grouped = df.partition_by(constants.VESSEL_KEY_COL, as_dict=True)

    # remove dict formating (,)
    grouped = {
        k[0]: v
        for k, v in grouped.items()
    }

    return grouped

def preprocess_ais(
    df: pd.DataFrame,
    interval: int = 1,
    do_interval: bool = False,
    smooth: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Do some preprocessing on the AIS pings with the parameters
    as settings. Result will be a interpolated or downsampled 
    df containing the original and edited pings.

    :param df: Dataframe to preprocess pings with
    :type df: pd.DataFrame

    :param interval: Interval in minutes between each ping to
        preprocess towards (default is 1 minute)
    :type interval: int

    :param do_interval: Whether to perform interval splitting
        on the original dataset to return with
    :type do_interval: bool

    :param smooth: Whether to perform Cubic Spline interpolating
        instead of regular interpolating
    :type smooth: bool

    :returns: a dataframe of the original AIS pings and a dataframe
        of the preprocessed AIS pings
    :rtype: [pd.DataFrame, pd.DataFrame]
    """
    # convert to pandas dataframe
    df = ensure_pandas(df)
    df = df.copy()

    df = clean_ais_timestamps(df=df)

    # store the original dataframe (kept as-is, including any bad pings below,
    # so callers always get a faithful copy of what was actually received)
    original_df = df.copy()

    # -------------------------------------------------
    # Drop pings missing any of the core interpolation columns
    # (lat/lon/sog/cog) before building the spline input.
    # np.interp / PchipInterpolator do not skip NaNs -- they propagate them,
    # corrupting the fitted curve around (and sometimes beyond) the bad
    # point. This only trims the *input* pings used to fit the curve; it does
    # NOT shrink the 1-minute *output* grid below, which still spans the
    # vessel's full time range and still leaves real gaps as NaN via
    # MAX_GAP_SECONDS / valid_mask further down.
    # -------------------------------------------------
    core_interp_cols = [
        c for c in (
            constants.AIS.LAT_COL,
            constants.AIS.LON_COL,
            constants.AIS.SOG_COL,
            constants.AIS.COG_COL,
        )
        if c in df.columns
    ]
    n_before = len(df)
    df = df.dropna(subset=core_interp_cols).reset_index(drop=True)
    if len(df) < n_before:
        logger.debug(
            f"Dropped {n_before - len(df)} ping(s) with null lat/lon/sog/cog "
            f"before interpolation (original_df is unaffected)"
        )

    # -------------------------------------------------
    # Remove single-ping kinematic spikes BEFORE interpolation.
    # PCHIP/linear force the curve exactly through every input ping, so a
    # lone bad SOG/SOW/COG value (surrounded by consistent good pings)
    # creates a bump/dip in the *interpolated* output even though the
    # vessel-level range check (validate_all_interpolated_vessels) never
    # sees anything technically out-of-bounds. Dropped only from the
    # interpolation input -- original_df is untouched.
    # -------------------------------------------------
    if len(df) >= 5:
        spike_mask = np.zeros(len(df), dtype=bool)

        if constants.AIS.SOG_COL in df.columns:
            spike_mask |= _hampel_outlier_mask(df[constants.AIS.SOG_COL])

        sow_col = constants.AIS.SOW_COL
        if sow_col and sow_col in df.columns:
            spike_mask |= _hampel_outlier_mask(df[sow_col])

        if constants.AIS.COG_COL in df.columns:
            cog_unwrapped = pd.Series(np.unwrap(df[constants.AIS.COG_COL].to_numpy()))
            spike_mask |= _hampel_outlier_mask(cog_unwrapped)

        cow_col = constants.AIS.COW_COL
        if cow_col and cow_col in df.columns:
            cow_unwrapped = pd.Series(np.unwrap(df[cow_col].to_numpy()))
            spike_mask |= _hampel_outlier_mask(cow_unwrapped)

        n_spikes = int(spike_mask.sum())
        # never drop below 3 pings -- PCHIP/interp need a minimum to run
        if n_spikes and (len(df) - n_spikes) >= 3:
            logger.debug(
                f"Dropping {n_spikes} kinematic spike ping(s) before interpolation "
                f"(vessel {df[constants.VESSEL_KEY_COL].iloc[0]})"
            )
            df = df.loc[~spike_mask].reset_index(drop=True)

    # -------------------------------------------------
    # DOWNSAMPLE / RESAMPLE
    # -------------------------------------------------
    if smooth or do_interval:
        # create exact 1-minute intervals
        start_time  = df[constants.AIS.TIMESTAMP_COL].min().ceil(f'{interval}min')
        end_time    = df[constants.AIS.TIMESTAMP_COL].max().floor(f'{interval}min')

        if start_time > end_time:
            start_time = df[constants.AIS.TIMESTAMP_COL].min().floor(f'{interval}min')

        target_timestamps = pd.date_range(
            start=start_time,
            end=end_time,
            freq=f'{interval}min'
        ).floor('s')  # ← ensures seconds are always present (03:49:00 not 03:49)

        logger.debug(f"Original points: {len(df)}")
        logger.debug(f"Target intervals: {len(target_timestamps)} ({interval}-minute intervals)")
        logger.debug(f"Expected interpolated points: ~{((end_time - start_time).total_seconds() / 60) / interval:.0f}")

    # convert to numeric for interpolation
    vessel_key = df[constants.VESSEL_KEY_COL].iloc[0]
    vessel_key_type = df[constants.VESSEL_KEY_TYPE_COL].iloc[0]
    t_original = (df[constants.AIS.TIMESTAMP_COL].astype('int64') // 10 ** 9).astype(int)

    # get columns that need interpolation (numeric time-varying columns)
    time_varying_cols = [
        constants.AIS.LAT_COL,
        constants.AIS.LON_COL,
        constants.AIS.SOG_COL,
        constants.AIS.COG_COL
    ]

    integer_columns = [
        constants.AIS.IMO_COL,
        constants.AIS.MMSI_COL,
        constants.AIS.GROSS_COL,
        # add any other integer columns
    ]

    # also check for other potential time-varying columns
    other_time_varying = [col for col in df.columns if col not in [
        # these are all columns that are static
        constants.VESSEL_KEY_COL,
        constants.VESSEL_KEY_TYPE_COL,
        constants.AIS.TIMESTAMP_COL,
        constants.AIS.IMO_COL,
        constants.AIS.MMSI_COL,
        constants.AIS.NAME_COL,
        constants.AIS.FLAG_COL,
        constants.AIS.CALLSIGN_COL,
        constants.AIS.GROSS_COL,
        constants.AIS.TYPE_COL,
        constants.AIS.LENGTH_COL,
    ] + time_varying_cols]

    # combine all time-varying columns
    all_time_varying = time_varying_cols + other_time_varying

    # store static columns
    static_cols = [col for col in df.columns if col not in all_time_varying + [constants.AIS.TIMESTAMP_COL]]
    
    # extract static values. Use first *valid* (non-null) value rather than
    # blindly the first row -- the first chronological ping can legitimately
    # have a null/placeholder value for a column (e.g. static data not yet
    # received), and this covers columns like grossTonnage/length that never
    # go through attribute disambiguation at all. Matches the convention
    # already used in `get_vessel_info()`.
    static_values = {col: first_valid(df[col]) for col in static_cols}
    
    # remove duplicate timestamps
    _, unique_indices = np.unique(t_original, return_index=True)
    t_original = t_original[unique_indices]

    # prepare arrays for interpolation
    interpolation_data = {}
    for col in all_time_varying:
        if col in df.columns:
            # remove duplicates aligned with unique timestamps
            values = df[col].values[unique_indices] if 'unique_indices' in locals() else df[col].values
            interpolation_data[col] = values
        else:
            # column doesn't exist, create with zeros
            logger.warning(f"Warning: {col} not found in dataframe, creating with zeros")
            interpolation_data[col] = np.zeros(len(t_original))

    if len(t_original) < 2:
        logger.warning(f"Warning: Only {len(t_original)} unique timestamps, returning original data")
        return original_df, original_df

    if smooth or do_interval:
        t_target = (target_timestamps.astype('int64') // 10 ** 9).astype(int)

        MAX_GAP_SECONDS = constants.MAX_GAP_MINUTES * 60

        # Build a mask of which target timestamps fall within a valid segment
        gaps = np.where(np.diff(t_original) > MAX_GAP_SECONDS)[0]
        segment_starts = np.concatenate([[0], gaps + 1])
        segment_ends   = np.concatenate([gaps + 1, [len(t_original)]])

        valid_mask = np.zeros(len(t_target), dtype=bool)
        for seg_start, seg_end in zip(segment_starts, segment_ends):
            seg_t_start = t_original[seg_start]
            seg_t_end   = t_original[seg_end - 1]
            valid_mask |= (t_target >= seg_t_start) & (t_target <= seg_t_end)

        # Keep full range, use mask to NaN gap rows later
        t_target_valid = t_target  # ← use full target for interpolation calls

        logger.debug("t_original:", t_original.min(), t_original.max(), t_original.shape)
        logger.debug("t_target:", t_target.min(), t_target.max(), t_target.shape)

    # -------------------------------------------------
    # SMOOTHING
    # -------------------------------------------------
    if smooth:
        interpolated_data = {}
        for col in all_time_varying:
            values = interpolation_data[col]

            # FIX: Check if all values are zero/constant
            if np.all(values == values[0]):
                # For constant values (like SOG=0), just repeat the constant
                interpolated_data[col] = np.full(len(t_target_valid), values[0])
                if col in (constants.AIS.COG_COL, constants.AIS.HOG_COL):
                    interpolated_data[col] = clamp_radians(interpolated_data[col])

                logger.debug(f"  Column {col} has constant value {values[0]}, using constant interpolation")
            else:
                try:
                    
                    # Check if we have enough unique points
                    if len(np.unique(values)) < 3:
                        # Fall back to linear interpolation for near-constant data
                        interpolated_data[col] = np.interp(t_target_valid, t_original, values)
                        if col in (constants.AIS.COG_COL, constants.AIS.HOG_COL):
                            interpolated_data[col] = interpolated_data[col] % (2 * np.pi)
                            interpolated_data[col] = np.where(np.abs(interpolated_data[col]) < 1e-10, 0.0, interpolated_data[col])
                    elif col in time_varying_cols:
                        # Try cubic spline with fallback
                        try:
                            spline_values = values
                            if col == constants.AIS.COG_COL:
                                spline_values = np.unwrap(spline_values)

                            # # ------------------------------------------
                            # # cubic spline
                            # # ------------------------------------------
                            # cs = CubicSpline(t_original, spline_values, extrapolate=False)
                            # # ------------------------------------------
                            # # interpolate
                            # # ------------------------------------------
                            # interpolated_values = cs(t_target_valid)

                            from scipy.interpolate import PchipInterpolator  # add to imports
                            
                            pchip = PchipInterpolator(t_original, spline_values, extrapolate=False)
                            interpolated_values = pchip(t_target_valid)

                            # Re-wrap COG back to [0, 360)
                            if col in (constants.AIS.COG_COL, constants.AIS.HOG_COL):
                                interpolated_values = interpolated_values % (2 * np.pi)
                                interpolated_values = np.where(np.abs(interpolated_values) < 1e-10, 0.0, interpolated_values)

                            # Clamp SOG to non-negative
                            if col == constants.AIS.SOG_COL:
                                interpolated_values = np.maximum(interpolated_values, 0)
                                interpolated_values = np.where(np.abs(interpolated_values) < 1e-10, 0.0, interpolated_values)
                            
                            interpolated_data[col] = interpolated_values
                        except ValueError:
                            # Fallback to linear interpolation
                            interpolated_data[col] = np.interp(t_target_valid, t_original, values)
                            if col in (constants.AIS.COG_COL, constants.AIS.HOG_COL):
                                interpolated_data[col] = interpolated_data[col] % (2 * np.pi)
                                interpolated_data[col] = np.where(np.abs(interpolated_data[col]) < 1e-10, 0.0, interpolated_data[col])
                    else:
                        # Fallback to linear interpolation
                        interpolated_data[col] = np.interp(t_target_valid, t_original, values)
                    
                        if col in (constants.AIS.COG_COL, constants.AIS.HOG_COL):
                            interpolated_data[col] = interpolated_data[col] % (2 * np.pi)
                            interpolated_data[col] = np.where(np.abs(interpolated_data[col]) < 1e-10, 0.0, interpolated_data[col])
                except ImportError:
                    # Fallback to linear interpolation if smoothing spline not available
                    interpolated_data[col] = np.interp(t_target_valid, t_original, values)
                    
                    if col in (constants.AIS.COG_COL, constants.AIS.HOG_COL):
                        interpolated_data[col] = interpolated_data[col] % (2 * np.pi)
                        interpolated_data[col] = np.where(np.abs(interpolated_data[col]) < 1e-10, 0.0, interpolated_data[col])

    elif do_interval:
        # normal interpolation
        interpolated_data = {}
        for col in all_time_varying:
            values = interpolation_data[col]
            interpolated_values = np.interp(t_target_valid, t_original, values)
            
            # Clamp values
            if col == constants.AIS.SOG_COL:
                interpolated_values = np.maximum(interpolated_values, 0)
            elif col == constants.AIS.HOG_COL:
                interpolated_values = interpolated_values % (2 * np.pi)
                interpolated_values = np.maximum(interpolated_values, 0)
            elif col == constants.AIS.COG_COL:
                interpolated_values = interpolated_values % (2 * np.pi)
                interpolated_values = np.maximum(interpolated_values, 0)
            
            interpolated_data[col] = interpolated_values
    
    else:
        # no interpolation
        return original_df, original_df
    
    # create smoothed dataframe with all columns
    smoothed_df = pd.DataFrame()
    
    # add timestamp column
    smoothed_df[constants.AIS.TIMESTAMP_COL] = target_timestamps

    smoothed_df[constants.AIS.TIMESTAMP_COL] = pd.to_datetime(smoothed_df[constants.AIS.TIMESTAMP_COL])

    smoothed_df[constants.AIS.TIMESTAMP_COL] = (
        smoothed_df[constants.AIS.TIMESTAMP_COL]
        .dt.floor('s')                        # drop sub-second noise
        .astype('datetime64[ns]')             # strip freq metadata → clean ISO format
    )

    # amount of decimal place to limit the interpolated data to
    for col, decimals in constants.AIS.ROUND_PRECISION.items():
        if col in interpolated_data:
            interpolated_data[col] = np.round(interpolated_data[col], decimals)
    
    # add interpolated time-varying columns
    for col in all_time_varying:
        if col in interpolated_data:
            smoothed_df[col] = interpolated_data[col]
        elif col in df.columns:
            # fallback: use original values (shouldnt happen)
            smoothed_df[col] = np.interp(t_target, t_original, df[col].values[unique_indices])

    for col in all_time_varying:
        if col in smoothed_df.columns:
            smoothed_df.loc[~valid_mask, col] = np.nan
    
    # add static columns (same for all interpolated rows)
    for col, value in static_values.items():
        smoothed_df[col] = value

    # convert all int columns back to int but int32
    for col in integer_columns:
        if col in smoothed_df.columns:
            # Convert to int, handling NaN
            smoothed_df[col] = pd.to_numeric(smoothed_df[col], errors='coerce').astype('Int32')  # pandas nullable Int64
    
    # ensure vessel key is included
    if constants.VESSEL_KEY_COL not in smoothed_df.columns:
        smoothed_df[constants.VESSEL_KEY_COL] = vessel_key
    if constants.VESSEL_KEY_TYPE_COL not in smoothed_df.columns:
        smoothed_df[constants.VESSEL_KEY_TYPE_COL] = vessel_key_type

    original_cols = [col for col in df.columns if col != constants.VESSEL_KEY_COL]
    smoothed_df = smoothed_df[[col for col in original_cols if col in smoothed_df.columns] + [constants.VESSEL_KEY_COL] + [constants.VESSEL_KEY_TYPE_COL]]
    
    # calculate statistics
    time_diffs_seconds = np.diff(t_original)
    logger.debug(f"\nOriginal data statistics:")
    logger.debug(f"  Mean time between pings: {np.mean(time_diffs_seconds):.1f} seconds")
    logger.debug(f"  Median time between pings: {np.median(time_diffs_seconds):.1f} seconds")
    logger.debug(f"  Min: {np.min(time_diffs_seconds):.1f}s, Max: {np.max(time_diffs_seconds):.1f}s")
    
    logger.debug(f"\nInterpolated data statistics:")
    logger.debug(f"  Total points: {len(smoothed_df)}")
    logger.debug(f"  Columns preserved: {list(smoothed_df.columns)}")

    smoothed_df = smoothed_df.loc[:, ~smoothed_df.columns.duplicated()]

    int_cols = smoothed_df.select_dtypes(include=["int64"]).columns
    if len(int_cols) > 0:
        smoothed_df[int_cols] = smoothed_df[int_cols].astype("int32")
    
    float_cols = smoothed_df.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        smoothed_df[float_cols] = smoothed_df[float_cols].astype("float32")

    return original_df, smoothed_df
