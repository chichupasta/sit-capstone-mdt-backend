"""
Run where the database is reachable. Times are Unix seconds, like the API.
  python -m scripts.export_pings --start 1765000000 --end 1765086400
Export MORE than you will query: a prediction needs at least 67 pings before the time
and 16 minutes after it (for the future track).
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
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    # Preserve missing metadata as nullable strings.
    for col in TEXT:
        if col in df.columns:
            df[col] = df[col].astype("string")

    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--out", default="models/vessel_prediction/data/pings.parquet")
    args = ap.parse_args()

    if args.start >= args.end:
        raise SystemExit("--start must be earlier than --end.")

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
                BETWEEN to_timestamp(%(a)s)
                AND to_timestamp(%(b)s)
            ORDER BY {P.VESSEL_KEY_COL}, {P.TIMESTAMP_COL}
        """

        cur.execute(
            query,
            {
                "a": args.start,
                "b": args.end,
            },
        )

        df = pd.DataFrame(cur.fetchall(), columns=cols)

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

    print("\nParquet verification: passed")


if __name__ == "__main__":
    main()
