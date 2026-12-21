from . import constants
from .config import get_vessel_settings
from .router import legacy_router, router

PREFIX = "/vessel"


def startup(app):
    from . import registry          # loads models; runs once when the server starts
    app.state.vessel = registry.load_context()
    return {"modelVersion": constants.MODEL_VERSION, "dataSource": get_vessel_settings().data_source}


def shutdown(app):
    app.state.vessel = None
