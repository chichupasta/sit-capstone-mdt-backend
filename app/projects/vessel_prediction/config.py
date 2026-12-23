from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class VesselSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_source:    Literal["db", "http", "file"] = "db"        # where pings come from
    file_timezone:  str = "UTC"                                 # file source: time zone of the database session (SHOW timezone)
    data_file:      str = ""                                    # file source: empty = models/vessel_prediction/data/pings.parquet
    feature_source: Literal["db", "file"] = "db"                # fairway / traffic grid lookups
    upstream_cog_degrees:   bool = False                        # true if incoming cog is in degrees
    data_api_url:           str = "http://data-backend:8000"
    data_api_key:           str = ""
    data_api_timeout:       float = 10.0
    results_url:            str = ""                            # empty = do not push predictions anywhere
    results_api_key:        str = ""


@lru_cache
def get_vessel_settings() -> VesselSettings:
    return VesselSettings()
