"""
Run where the database is reachable.

--start / --end are either
  * the clock time you see in pgAdmin (the database's own time_stamp values):
      python -m scripts.export_pings --start "2023-01-01 00:00:00" --end "2023-01-02 00:00:00"
  * or Unix seconds, which PostgreSQL reads in its session time zone (UTC+8 here, so Unix
    time for 00:00 UTC starts at 08:00:00 in the data):
      python -m scripts.export_pings --start 1672531200 --end 1672617600

Export MORE than you will query: a prediction needs at least 67 pings before the time
and 16 minutes after it (for the future track). The end time is included.
"""
import argparse
from pathlib import Path

import pandas as pd

from app.db.postgres import Database
from app.projects.vessel_prediction import constants

P, D = constants.POSTGRESQL, constants.DATABASE.AIS

TABLE = f"{D.SCHEMA}.{D.VESSEL_PINGS_TABLE}"

TEXT = [
    P.NAME_COL,
    P.CALLSIGN_COL,
    # P.IMO_COL,
    # P.MMSI_COL,
    P.FLAG_COL,
    P.TYPE_COL,
    P.VESSEL_KEY_COL,
    P.VESSEL_KEY_TYPE_COL,
]

NUMBERS = [
    P.LENGTH_COL,
    P.GROSS_COL,
    P.SOG_COL,
    P.SOW_COL,
    P.COG_COL,
    P.COW_COL,
    P.HOG_COL,
    P.HOW_COL,
    P.LAT_COL,
    P.LON_COL,
]

INTEGER_IDS = [
    P.IMO_COL,
    P.MMSI_COL,
]

def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize exported AIS columns without losing missing values.
    """

    # Preserve columns as nullable integer.
    for col in INTEGER_IDS:
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")

            # Reject non-integral MMSI values instead of silently truncating.
            invalid = numeric.notna() & (numeric % 1 != 0)
            if invalid.any():
                examples = df.loc[invalid, col].head(5).tolist()
                raise ValueError(
                    f"Non-integral values found in {col}: {examples}"
                )

            df[col] = numeric.astype("Int32")

    # Convert actual numeric measurements.
    for col in NUMBERS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Preserve missing metadata as nullable strings.
    for col in TEXT:
        if col in df.columns:
            df[col] = df[col].astype("string")

    return df

def parse_time(text: str):
    """('unix', seconds) for a plain number, ('clock', 'YYYY-MM-DD HH:MM:SS') for a date and time."""
    try:
        return "unix", float(text)
    except ValueError:
        pass
    try:
        stamp = pd.Timestamp(text)
    except ValueError:
        raise SystemExit(f"Cannot read time {text!r}. Use 'YYYY-MM-DD HH:MM:SS' or Unix seconds.")
    if stamp.tzinfo is not None:
        raise SystemExit("Give the clock time without a time zone: it is the time shown in the database.")
    return "clock", stamp.strftime("%Y-%m-%d %H:%M:%S.%f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="models/vessel_prediction/data/pings.parquet")
    args = ap.parse_args()

    (kind_a, start), (kind_b, end) = parse_time(args.start), parse_time(args.end)
    if kind_a != kind_b:
        raise SystemExit("Give --start and --end in the same form (both clock times or both Unix seconds).")
    if start >= end:
        raise SystemExit("--start must be earlier than --end.")
    if kind_a == "unix":
        lo, hi = "to_timestamp(%(a)s)", "to_timestamp(%(b)s)"
    else:
        lo, hi = "%(a)s::timestamp", "%(b)s::timestamp"      # compared with time_stamp as written

    with Database().cursor() as (conn, cur):
        cur.execute("SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = %(s)s AND table_name = %(t)s",
                    {"s": D.SCHEMA, "t": D.VESSEL_PINGS_TABLE})
        have = {r["column_name"] for r in cur.fetchall()}

        requested = [
            P.TIMESTAMP_COL,
            *TEXT,
            *INTEGER_IDS,
            *NUMBERS,
        ]

        cols = list(dict.fromkeys(
            col for col in requested if col in have
        ))

        required = [
            P.TIMESTAMP_COL,
            P.VESSEL_KEY_COL,
            P.MMSI_COL,
        ]

        missing = [col for col in required if col not in have]

        if missing:
            raise SystemExit(
                f"Missing required database columns: {missing}"
            )

        query = f"""
            SELECT {", ".join(cols)}
            FROM {TABLE}
            WHERE {P.TIMESTAMP_COL}
                BETWEEN {lo}
                AND {hi}
            ORDER BY {P.VESSEL_KEY_COL}, {P.TIMESTAMP_COL}
        """

        cur.execute(
            query,
            {
                "a": start,
                "b": end,
            },
        )

        df = pd.DataFrame(cur.fetchall(), columns=cols)

        cur.execute("SELECT current_setting('TimeZone') AS tz")
        db_tz = cur.fetchone()["tz"]

    if df.empty:
        raise SystemExit("No pings in that window.")

    # Normalize exported values.
    df = normalize_dataframe(df)
    
    # Validate timestamp.
    if df[P.TIMESTAMP_COL].isna().any():
        raise SystemExit("Null timestamps found in exported data.")

    # Sort and reset index.
    df = df.sort_values(
        [P.VESSEL_KEY_COL, P.TIMESTAMP_COL]
    ).reset_index(drop=True)

    # Export.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(out, index=False)

    # Verify exported file can be read.
    check = pd.read_parquet(out)

    print("\nExport successful")
    print("-" * 45)
    print(f"Rows:       {len(check):,}")
    print(f"Vessels:    {check[P.VESSEL_KEY_COL].nunique():,}")
    print(f"File:       {out}")
    print(f"Size:       {out.stat().st_size / 1e6:.2f} MB")

    print("\nColumn dtypes:")
    print(check.dtypes.to_string())

    if P.MMSI_COL in check.columns:
        print("\nMMSI statistics:")
        print(f"Valid MMSI: {check[P.MMSI_COL].notna().sum():,}")
        print(f"Missing:    {check[P.MMSI_COL].isna().sum():,}")
        print(f"Dtype:      {check[P.MMSI_COL].dtype}")

    print("\nTimestamp range:")
    print(f"Start: {check[P.TIMESTAMP_COL].min()}")
    print(f"End:   {check[P.TIMESTAMP_COL].max()}")

    first, last = pd.Timestamp(check[P.TIMESTAMP_COL].min()), pd.Timestamp(check[P.TIMESTAMP_COL].max())
    print(f"\nDatabase time zone: {db_tz}")
    if first.tzinfo is None:
        def unix(stamp, zone):
            return int(stamp.tz_localize(zone).timestamp())
        print("currentTimestamp for the first and last ping:")
        print(f"  FILE_TIMEZONE={db_tz}  (same as database mode): {unix(first, db_tz)} .. {unix(last, db_tz)}")
        print(f"  FILE_TIMEZONE=UTC  (same as epochTime values):   {unix(first, 'UTC')} .. {unix(last, 'UTC')}")
    else:
        print(f"currentTimestamp for the first and last ping: {int(first.timestamp())} .. {int(last.timestamp())}")

    print("\nParquet verification: passed")


if __name__ == "__main__":
    main()
