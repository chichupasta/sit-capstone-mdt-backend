# Imports
import math
import numpy as np
from dataclasses import dataclass

# AIS data column names
class AIS:
    NAME_COL:       str = 'name'
    CALLSIGN_COL:   str = 'callSign'
    IMO_COL:        str = 'imoNumber'
    FLAG_COL:       str = 'flag'
    LENGTH_COL:     str = 'length'
    TYPE_COL:       str = 'type'
    GROSS_COL:      str = 'grossTonnage'
    MMSI_COL:       str = 'mmsiNumber'
    LAT_COL:        str = 'latitudeDegrees'
    LON_COL:        str = 'longitudeDegrees'
    SOG_COL:        str = 'speedOverGround'
    SOW_COL:        str = 'speedOverWater'
    COG_COL:        str = 'courseOverGround'
    COW_COL:        str = 'courseOverWater'
    HOG_COL:        str = 'headingOverGround'
    HOW_COL:        str = 'headingOverWater'
    TIMESTAMP_COL:  str = 'timeStamp'
    EPOCH_COL:      str = 'epochTime'

    ROUND_PRECISION = {
        LAT_COL: 8,
        LON_COL: 8,
        SOG_COL: 5,
        SOW_COL: 5,
        COG_COL: 5,
        COW_COL: 5,
        HOG_COL: 5,
        HOW_COL: 5
    }


# Misc Constants
VESSEL_KEY_COL:         str = 'vesselKey'       # column name for vessel key when grouped
VESSEL_KEY_TYPE_COL:    str = 'vesselKeyType'   # column name for vessel key type when grouped

USE_COG_RADIANS: bool = True                # boolean for cog data in rad/deg

MAX_GAP_MINUTES:        int = 15    # max amount of minutes gap for interpolation
MAX_GAP_BETWEEN_PINGS:  int = 2     # ma amount of SECONDS gap between pings of a vessel

STRAIGHT_MAX_RAD_PER_MIN = math.radians(1.0)   # ≈ 0.017453
HARD_MIN_RAD_PER_MIN     = math.radians(5.0)   # ≈ 0.087266

MODEL_VERSION = "7"


@dataclass(frozen=True)
class Range:
    min: float
    max: float

class LIMITS:
    LATITUDE    = Range(-1.0, 5.0)
    LONGITUDE   = Range(98.0, 110.0)
    SOG         = Range(0, 60)
    COG         = Range(0, (2 * np.pi))

class POSTGRESQL:
    NAME_COL:               str = 'name'
    CALLSIGN_COL:           str = 'call_sign'
    IMO_COL:                str = 'imo_number'
    FLAG_COL:               str = 'flag'
    LENGTH_COL:             str = 'length'
    TYPE_COL:               str = 'type'
    GROSS_COL:              str = 'gross_tonnage'
    MMSI_COL:               str = 'mmsi_number'
    LAT_COL:                str = 'latitude_degrees'
    LON_COL:                str = 'longitude_degrees'
    SOG_COL:                str = 'speed_over_ground'
    SOW_COL:                str = 'speed_over_water'
    COG_COL:                str = 'course_over_ground'
    COW_COL:                str = 'course_over_water'
    HOG_COL:                str = 'heading_over_ground'
    HOW_COL:                str = 'heading_over_water'
    TIMESTAMP_COL:          str = 'time_stamp'
    VESSEL_KEY_COL:         str = 'vessel_key'
    VESSEL_KEY_TYPE_COL:    str = 'vessel_key_type'
    GEOM_COL:               str = 'geom'
    EPOCH_COL:              str = 'epoch_time'

    # Feature engineered columns
    NEAREST_FAIRWAY_COL:        str = 'nearest_fairway'
    DIST_FAIRWAY_COL:           str = 'distance_fairway'
    ACCEL_COL:                  str = 'acceleration'
    ANG_ACCEL_COL:              str = 'angular_acceleration'
    VEL_X_COL:                  str = 'velocity_x'
    VEL_Y_COL:                  str = 'velocity_y'
    ROT_COL:                    str = 'rate_of_turn'
    ROT_CONSISTENCY:            str = 'rot_consistency'
    ROT_SLOPE:                  str = 'rot_slope'
    TURN_DURATION_PINGS_COL:    str = 'turn_duration_pings'

    # constants.py — POSTGRESQL namespace
    HEADING_DEV_TRAFFIC_COL:    str = "heading_deviation_from_traffic"
    HEADING_CONSISTENCY_COL:    str = "heading_consistency"
    SOG_ANOMALY_COL:            str = "sog_anomaly"
    LOG_TRAFFIC_COL:            str = "log_traffic_count"
    HAS_TRAFFIC_COL:            str = "has_traffic_data"
    TRAFFIC_CONFIDENCE_COL:     str = "traffic_confidence"

    # Intermediate features (used for calculating other features)
    TYPICAL_HEADING:            str = "typical_heading"
    GRID_TYPICAL_SOG:           str = "grid_typical_sog"
    GRID_SOG_SPREAD:            str = "grid_sog_spread"
    PING_COUNT:                 str = "ping_count"
    VESSEL_COUNT:               str = "vessel_count"


class DATABASE:
    class AIS:
        SCHEMA = "ais"
        VESSEL_PINGS_TABLE = "vessel_pings_updated"

    class ML:
        SCHEMA = "ml"
        FEATURES_TABLE = "training_dataset_updated"

    class GIS:
        SCHEMA = "gis_data"
        FAIRWAY_TABLE = "fairways"
        TRAFFIC_GRID_TABLE = "traffic_grid"


class FORMAT:
    PARQUET:    str = '.parquet'
    CSV:        str = '.csv'


class EKF:
    MINUTES:            str = 'minutes'
    LAT:                str = 'lat'
    LON:                str = 'lon'
    SOG:                str = 'sog'
    COG:                str = 'cog'
    HOG:                str = 'hog'
    UNCERTAINTY_DEG2:   str = 'uncertainty_deg2'
    UNCERTAINTY_KM:     str = 'uncertainty_km'
    COVARIANCE:         str = 'covariance'
    BASE_TIMESTAMP:     str = 'base_timestamp'


class GROUND_TRUTH:
    PRED_TIMESTAMP:         str = 'timestamp_pred'
    MINUTES_AHEAD:          str = 'minutes_ahead'
    PRED_LAT:               str = 'pred_lat'
    PRED_LON:               str = 'pred_lon'
    PRED_SOG:               str = 'pred_sog'
    PRED_COG:               str = 'pred_cog'
    ACTUAL_LAT:             str = 'actual_lat'
    ACTUAL_LON:             str = 'actual_lon'
    ACTUAL_SOG:             str = 'actual_sog'
    ACTUAL_COG:             str = 'actual_cog'
    RESIDUAL_LAT:           str = 'residual_lat'
    RESIDUAL_LON:           str = 'residual_lon'
    RESIDUAL_SOG:           str = 'residual_sog'
    RESIDUAL_COG:           str = 'residual_cog'
    UNCERTAINTY:            str = 'uncertainty_km'
    NUM_PINGS:              str = 'num_pings_used'
    OMEGA_EFF:              str = 'omega_eff'  # NEW — for the filtered turn rate at prediction horizon
    EXPECTED_HEADING_CHANGE:    str = 'expected_heading_change'
    TRAFFIC_CORRECTION_SIGNAL:  str = 'traffic_correction_signal'
