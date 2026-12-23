"""
Ping data from a local Parquet or CSV file instead of PostgreSQL or another backend.
Returns the SAME dicts as pings_sql.py and history_sql.py, so the prediction code is unchanged.
The file has the database column names (vessel_key, time_stamp, latitude_degrees, ...).
Create it with: python -m scripts.export_pings --start <unix> --end <unix>
"""

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.projects.vessel_prediction import constants

logger = logging.getLogger(__name__)
A, P = constants.AIS, constants.POSTGRESQL

REQUIRED = [
    P.VESSEL_KEY_COL,
    P.TIMESTAMP_COL,
    P.LAT_COL,
    P.LON_COL,
    P.SOG_COL,
    P.COG_COL,
]

TEXT = [
    P.NAME_COL,
    P.CALLSIGN_COL,
    P.IMO_COL,
    P.MMSI_COL,
    P.FLAG_COL,
    P.TYPE_COL,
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

FUTURE_SECONDS = (15 + 1) * 60


def _id_text(value):
    """
    history_sql.py writes str(imo or ''), so a missing or zero IMO/MMSI becomes ''.
    """
    return "" if value in (None, "", "0") else value


class PingTable:

    def __init__(self, path: Path, naive_tz: str = "UTC"):

        if not path.is_file():
            raise FileNotFoundError(f"Ping data file not found: {path}")

        # Load Parquet or CSV
        df = (
            pd.read_parquet(path)
            if path.suffix.lower() == ".parquet"
            else pd.read_csv(path)
        )

        # Validate required columns
        missing = [c for c in REQUIRED if c not in df.columns]

        if missing:
            raise ValueError(
                f"{path.name} is missing columns: {missing}"
            )

        # Timestamps
        ts = pd.to_datetime(df[P.TIMESTAMP_COL])

        if ts.dt.tz is None:
            # time_stamp is "timestamp without time zone". The SQL code compares it with
            # to_timestamp(<unix>) in the database SESSION time zone (naive_tz), but
            # EXTRACT(EPOCH FROM time_stamp) reads the same value as UTC. We copy both.
            instant = ts.dt.tz_localize(
                naive_tz, ambiguous=False, nonexistent="shift_forward"
            ).dt.tz_convert("UTC")
            stamp_as_utc = ts.dt.tz_localize("UTC")
        else:
            instant = stamp_as_utc = ts.dt.tz_convert("UTC")

        zero = pd.Timestamp(0, tz="UTC")
        one_second = pd.Timedelta(seconds=1)
        df["_secs"] = (instant - zero) / one_second          # real Unix time: used to filter
        df["_epoch"] = (stamp_as_utc - zero) / one_second    # what epochTime shows in responses

        df["_ts"] = ts

        # Ensure vessel keys are strings
        df[P.VESSEL_KEY_COL] = (
            df[P.VESSEL_KEY_COL].astype(str)
        )

        # Sort by vessel and timestamp
        df = (
            df.sort_values(
                [P.VESSEL_KEY_COL, "_secs"],
                kind="mergesort"
            )
            .reset_index(drop=True)
        )

        # Store timestamps and vessel information
        self.secs = df["_secs"].to_numpy(dtype=float)
        self.epoch = df["_epoch"].to_numpy(dtype=float)
        self.ts = df["_ts"]

        self.vessel = (
            df[P.VESSEL_KEY_COL].to_numpy(dtype=object)
        )

        self.vcode = pd.factorize(
            df[P.VESSEL_KEY_COL]
        )[0]

        # --------------------------------------------------
        # NUMERIC COLUMNS
        # --------------------------------------------------

        self.num = {
            c: (
                pd.to_numeric(
                    df[c],
                    errors="coerce"
                )
                .fillna(0)
                .to_numpy(dtype=float)
                if c in df.columns
                else np.zeros(len(df))
            )
            for c in NUMBERS
        }

        # --------------------------------------------------
        # TEXT COLUMNS
        # FIX: Convert to object BEFORE fillna("")
        # This prevents:
        # TypeError: Invalid value '' for dtype 'Int32'
        # --------------------------------------------------

        self.text = {
            c: (
                df[c]
                .astype("object")
                .fillna("")
                .astype(str)
                .to_numpy(dtype=object)
                if c in df.columns
                else np.full(
                    len(df),
                    "",
                    dtype=object
                )
            )
            for c in TEXT
        }

        # --------------------------------------------------
        # VESSEL ROW RANGES
        # --------------------------------------------------

        self.ranges = {
            k: (int(v[0]), int(v[-1]) + 1)
            for k, v in df.groupby(
                P.VESSEL_KEY_COL,
                sort=False
            ).indices.items()
        }

        logger.info(
            "Ping file %s: %d pings, %d vessels, %s to %s",
            path.name,
            len(df),
            len(self.ranges),
            self.ts.min(),
            self.ts.max()
        )

    def _epoch(self, i):
        return int(round(self.epoch[i]))

    def _ping(self, i):

        n, t = self.num, self.text

        return {
            A.NAME_COL: t[P.NAME_COL][i],
            A.CALLSIGN_COL: t[P.CALLSIGN_COL][i],
            A.IMO_COL: t[P.IMO_COL][i],
            A.MMSI_COL: t[P.MMSI_COL][i],
            A.FLAG_COL: t[P.FLAG_COL][i],
            A.TYPE_COL: t[P.TYPE_COL][i],

            A.LENGTH_COL: float(n[P.LENGTH_COL][i]),
            A.SOG_COL: float(n[P.SOG_COL][i]),
            A.SOW_COL: float(n[P.SOW_COL][i]),
            A.COG_COL: float(n[P.COG_COL][i]),
            A.COW_COL: float(n[P.COW_COL][i]),
            A.HOG_COL: float(n[P.HOG_COL][i]),
            A.HOW_COL: float(n[P.HOW_COL][i]),
            A.LAT_COL: float(n[P.LAT_COL][i]),
            A.LON_COL: float(n[P.LON_COL][i]),

            A.TIMESTAMP_COL: self.ts.iloc[i].isoformat(),

            constants.VESSEL_KEY_COL: self.vessel[i],

            constants.VESSEL_KEY_TYPE_COL:
                t[P.VESSEL_KEY_TYPE_COL][i],

            A.GROSS_COL: float(n[P.GROSS_COL][i]),
        }

    def ping_history(self, vessel, now, limit):
        """Last limit pings with time <= now, oldest first."""

        span = self.ranges.get(str(vessel))

        if span is None:
            return []

        lo, hi = span

        end = lo + int(
            np.searchsorted(
                self.secs[lo:hi],
                now,
                side="right"
            )
        )

        return [
            self._ping(i)
            for i in range(
                max(lo, end - limit),
                end
            )
        ]

    def ping_future(self, vessel, now):
        """Pings with now <= time < now + 16 minutes."""

        span = self.ranges.get(str(vessel))

        if span is None:
            return []

        lo, hi = span

        seg = self.secs[lo:hi]

        a = lo + int(
            np.searchsorted(
                seg,
                now,
                side="left"
            )
        )

        b = lo + int(
            np.searchsorted(
                seg,
                now + FUTURE_SECONDS,
                side="left"
            )
        )

        n = self.num

        return [
            {
                A.LAT_COL: float(n[P.LAT_COL][i]),
                A.LON_COL: float(n[P.LON_COL][i]),
                A.SOG_COL: float(n[P.SOG_COL][i]),
                A.COG_COL: float(n[P.COG_COL][i]),
                A.EPOCH_COL: self._epoch(i),
            }
            for i in range(a, b)
        ]

    def window(self, request):
        """
        One row per (vessel, time) inside the requested window.
        """

        lat = self.num[P.LAT_COL]
        lon = self.num[P.LON_COL]

        mask = (
            (self.secs >= request["startTimestamp"])
            &
            (self.secs <= request["endTimestamp"])
        )

        box = [
            request.get(k)
            for k in (
                "minLat",
                "maxLat",
                "minLon",
                "maxLon"
            )
        ]

        if all(b is not None for b in box):

            mask &= (
                (lat > box[0])
                &
                (lat < box[1])
                &
                (lon > box[2])
                &
                (lon < box[3])
            )

        if request.get("vesselTypes"):

            mask &= np.isin(
                self.text[P.TYPE_COL],
                [
                    str(t)
                    for t in request["vesselTypes"]
                ]
            )

        idx = np.flatnonzero(mask)

        if idx.size:

            keep = np.ones(
                idx.size,
                dtype=bool
            )

            keep[1:] = (
                (
                    self.vcode[idx][1:]
                    != self.vcode[idx][:-1]
                )
                |
                (
                    self.secs[idx][1:]
                    != self.secs[idx][:-1]
                )
            )

            idx = idx[keep]

            idx = idx[
                np.lexsort(
                    (
                        -self.secs[idx],
                        self.vcode[idx]
                    )
                )
            ]

        n, t = self.num, self.text

        return [
            {
                "vesselName": t[P.NAME_COL][i],
                "callSign": t[P.CALLSIGN_COL][i],
                "imoNumber": _id_text(t[P.IMO_COL][i]),
                "mmsiNumber": _id_text(t[P.MMSI_COL][i]),
                "flag": t[P.FLAG_COL][i],

                "vesselType": t[P.TYPE_COL][i],

                "vesselLength": float(n[P.LENGTH_COL][i]),
                "vesselBreadth": 0.0,

                "speed": float(n[P.SOG_COL][i]),
                "course": float(n[P.COG_COL][i]),
                "heading": float(n[P.HOG_COL][i]),

                "latitudeDegrees": float(lat[i]),
                "longitudeDegrees": float(lon[i]),

                "timeStamp": self.ts.iloc[i].isoformat(),
                "epochTime": self._epoch(i),

                "vesselId": self.vessel[i],

                "grossTonnage": float(n[P.GROSS_COL][i]),
                "netTonnage": 0.0,
                "deadWeight": 0.0,
            }
            for i in idx[
                :int(request.get("limit", 10000))
            ]
        ]


@lru_cache
def load_table(path: str, naive_tz: str = "UTC") -> PingTable:
    return PingTable(Path(path), naive_tz)


class FilePingSource:

    def __init__(self, table: PingTable):
        self.table = table

    def query_vessel_ping_history(self, request):

        return self.table.ping_history(
            request["vesselID"],
            request["currentTimestamp"],
            int(request.get("limit", 60))
        )

    def query_vessel_ping_future(self, request):

        if request.get("includeFuture") is False:
            return []

        return self.table.ping_future(
            request["vesselID"],
            request["currentTimestamp"]
        )


class FileHistorySource:

    def __init__(self, table: PingTable):
        self.table = table

    def query_vessel_history(self, request):
        return self.table.window(request)
