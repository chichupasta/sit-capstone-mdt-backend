"""
Loads everything heavy ONCE at startup and hands it to requests.
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, Request

from app.core.config import get_settings
from . import constants
from .config import get_vessel_settings
from .ml.model_io import load_model_bundle
from .ml.tcn_checkpoint import load_tcn_checkpoint
from .ml.tcn_live_features import min_history_rows

logger = logging.getLogger(__name__)


@dataclass
class VesselContext:
    pings:      Any     # repository: ping history / future (SQL or HTTP)
    history:    Any     # repository: vessels in a time window
    features:   Any     # fairway / traffic lookups: Database or StaticLayers
    xgb_model:  Any
    xgb_feature_names: Any
    xgb_category_maps: Any
    xgb_gating: Any
    tcn:        Any
    tcn_history_rows: int
    tcn_gating: Any = None  # see tcn_tuning.gate_sweep
    tcn_max_correction_km: Optional[float] = None


def _must_exist(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    return str(path)


def load_context() -> VesselContext:
    v = constants.MODEL_VERSION
    root = get_settings().models_dir / "vessel_prediction"
    xgb_dir, tcn_dir = root / f"xgb_v{v}", root / f"tcn_search_v{v}"

    logger.info("Loading XGBoost model v%s from %s", v, xgb_dir)
    bundle = load_model_bundle(model_path=_must_exist(xgb_dir / f"xgb_v{v}.json"),
                               meta_path=_must_exist(xgb_dir / f"xgb_v{v}_meta.joblib"))
    tcn = load_tcn_checkpoint(ckpt_path=_must_exist(tcn_dir / "tcn_best.pt"))
    rows = min_history_rows(loaded=tcn)
    logger.info("TCN loaded: seq_len=%d, needs >= %d contiguous pings", tcn.seq_len, rows)

    source = get_vessel_settings().data_source
    # file
    if source == "file":
        from .repositories.file_source import FileHistorySource, FilePingSource, load_table
        data_file = get_vessel_settings().data_file or str(root / "data" / "pings.parquet")
        table = load_table(data_file, get_vessel_settings().file_timezone)
        pings, history = FilePingSource(table), FileHistorySource(table)
    # http
    elif source == "http":
        from .repositories.http import HttpHistorySource, HttpPingSource
        pings, history = HttpPingSource(), HttpHistorySource()
    # db
    else:
        from .repositories.history_sql import VesselHistoryQuery
        from .repositories.pings_sql import VesselTrajectoryPredictionQuery
        pings, history = VesselTrajectoryPredictionQuery(), VesselHistoryQuery()

    if get_vessel_settings().feature_source == "file":
        from .repositories.static_layers import StaticLayers
        features = StaticLayers(root / "layers" / "static_layers.json.gz")
    else:
        from app.db.postgres import Database
        features = Database()

    return VesselContext(pings=pings, history=history, features=features,
                         xgb_model=bundle.model, xgb_feature_names=bundle.feature_names,
                         xgb_category_maps=bundle.category_maps, xgb_gating=bundle.gating_kwargs(),
                         tcn=tcn, tcn_history_rows=rows)


def get_context(request: Request) -> VesselContext:
    ctx = getattr(request.app.state, "vessel", None)
    if ctx is None:
        raise HTTPException(503, "Vessel models are not loaded.")
    return ctx
