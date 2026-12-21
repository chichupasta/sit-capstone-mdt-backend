"""
Settings shared by every project. Project-specific settings live in the project's own config.py.
"""
from functools  import lru_cache
from pathlib    import Path
from typing     import List

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]      # the servers/folders


class Settings(BaseSettings):
    # Reads environment variables first, then ".env" in the folder you start the server from.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_version:        str = "dev"
    log_level:          str = "INFO"
    api_key:            str = ""                    # empty = no key required
    max_concurrent:     int = 4                     # requests allowed to work at once
    enabled_projects:   str = "vessel_prediction"   # comma separated folder names in app/projects
    legacy_routes:      bool = True                 # keep the old URLs (e.g. /trajectory-prediction)
    models_dir:         Path = BASE_DIR / "models"

    # Default PostgreSQL connection. A project needing another database builds its own Database(...)
    db_host: str = "localhost"
    db_port: int = 5433
    db_name: str = "your_database"
    db_user: str = "your_user"
    db_password: str = ""
    db_pool_min: int = 1
    db_pool_max: int = 8
    db_pool_timeout: float = 10.0           # seconds to wait for a free connection

    @property
    def project_names(self) -> List[str]:
        return [p.strip() for p in self.enabled_projects.split(",") if p.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
