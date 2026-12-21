"""HTTP only: validate input, call the service, return. Each endpoint is registered under its new
URL (/vessel/...) and under its old URL, so existing clients keep working."""
from fastapi import APIRouter, BackgroundTasks, Depends
from fastapi.encoders import jsonable_encoder

from app.core.concurrency import limited
from app.core.security import require_key
from . import delivery, service
from .config import get_vessel_settings
from .registry import VesselContext, get_context
from .schemas import HistoryRequest, IntegrationRequest, PredictionRequest

router = APIRouter(tags=["vessel-prediction"], dependencies=[Depends(require_key)])
legacy_router = APIRouter(include_in_schema=False, dependencies=[Depends(require_key)])


# exclude_none matters: the SQL code checks `'minLat' in request`, so unset fields must be absent.
@limited
def vessel_history(body: HistoryRequest, ctx: VesselContext = Depends(get_context)):
    return service.history(ctx, body.model_dump(exclude_none=True))


@limited
def trajectory_xgb(body: PredictionRequest, ctx: VesselContext = Depends(get_context)):
    return service.predict_xgb(ctx, body.model_dump(exclude_none=True))


@limited
def trajectory_tcn(body: PredictionRequest, ctx: VesselContext = Depends(get_context)):
    return service.predict_tcn(ctx, body.model_dump(exclude_none=True))


@limited
def integration_predict(body: IntegrationRequest, background: BackgroundTasks,
                        ctx: VesselContext = Depends(get_context)):
    payload = jsonable_encoder(service.integrate(ctx, body.model_dump(exclude_none=True)))
    if get_vessel_settings().results_url:
        background.add_task(delivery.deliver, payload)
    return payload


for new_path, old_path, fn in [
    ("/history",         "/vessel-history",              vessel_history),
    ("/trajectory",      "/trajectory-prediction",       trajectory_xgb),
    ("/trajectory-tcn",  "/trajectory-prediction-tcn",   trajectory_tcn),
    ("/predict",         "/integration/predict",         integration_predict),
]:
    router.add_api_route(new_path, fn, methods=["POST"])
    legacy_router.add_api_route(old_path, fn, methods=["POST"])
