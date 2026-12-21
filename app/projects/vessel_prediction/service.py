"""The prediction flow. No HTTP in here: it takes plain dicts and raises AppError subclasses."""
from uuid import uuid4

import pandas as pd

from app.core.errors import NotFoundError, UnprocessableError
from . import constants
from .ml import ekf
from .ml.hybrid_ekf_tcn import DEFAULT_HORIZONS, do_ekf_with_tcn
from .ml.tcn_live_features import (DEFAULT_GAP_RESET_S, build_live_features, clean_pings,
                                   segment_start_positions)
from .registry import VesselContext

AIS = constants.AIS


def history(ctx: VesselContext, req: dict) -> dict:
    vessels = ctx.history.query_vessel_history(req)
    return {"vessels": vessels, "totalCount": len(vessels), "inRadians": constants.USE_COG_RADIANS}


def predict_xgb(ctx: VesselContext, req: dict) -> dict:
    minutes_ahead = req.get("minutesAhead")
    if isinstance(minutes_ahead, (int, float)):
        minutes_ahead = [minutes_ahead]

    pings_history = ctx.pings.query_vessel_ping_history(req)
    pings_future = ctx.pings.query_vessel_ping_future(req)
    if not pings_history:
        raise NotFoundError("No ping history for this vessel.")

    df = pd.DataFrame(pings_history)
    last = df.iloc[-1]
    with ctx.pings.db.cursor() as (conn, cur):
        extra_payload = ekf.fetch_fairway_and_traffic_features_single(
            cur=cur, lat=last[AIS.LAT_COL], lon=last[AIS.LON_COL])

    response = ekf.do_ekf_with_model(
        df=df, minutes_ahead=minutes_ahead, xgb_model=ctx.xgb_model,
        xgb_feature_names=ctx.xgb_feature_names, xgb_category_maps=ctx.xgb_category_maps,
        extra_payload=extra_payload, gating_kwargs=ctx.xgb_gating)
    response["trajectory"]["future"] = pings_future
    return response


def predict_tcn(ctx: VesselContext, req: dict) -> dict:
    minutes = req.get("minutesAhead")
    if minutes is None:
        minutes = list(DEFAULT_HORIZONS)
    elif isinstance(minutes, (int, float)):
        minutes = [minutes]
    minutes = [int(m) for m in minutes]          # feature_df is filtered with ==, so use ints

    req = {**req}
    req.setdefault("limit", ctx.tcn_history_rows + 10)    # the old default of 60 could be too few
    pings_history = ctx.pings.query_vessel_ping_history(req)
    pings_future = ctx.pings.query_vessel_ping_future(req)
    if not pings_history:
        raise NotFoundError("No ping history for this vessel.")

    try:
        # Clean once; the SAME frame must go to the feature builder and the EKF.
        ais = clean_pings(pd.DataFrame(pings_history))
        seg_start = segment_start_positions(ais[AIS.TIMESTAMP_COL], DEFAULT_GAP_RESET_S)
        lo = max(len(ais) - ctx.tcn_history_rows, int(seg_start[-1]))
        trail = ais.iloc[lo:].reset_index(drop=True)
        if len(trail) < ctx.tcn_history_rows:
            raise UnprocessableError(
                f"Need >= {ctx.tcn_history_rows} contiguous pings for the TCN, got {len(trail)}.")

        with ctx.pings.db.cursor() as (conn, cur):
            lf = build_live_features(cur, trail, minutes, ctx.tcn, assume_clean=True)
        response = do_ekf_with_tcn(
            df=trail, feature_df=lf.feature_df, loaded=ctx.tcn, minutes_ahead=minutes,
            gating_params=ctx.tcn_gating, max_correction_km=ctx.tcn_max_correction_km)
    except ValueError as e:      # too little history, no usable pings, missing feature columns
        raise UnprocessableError(str(e)) from e

    response["trajectory"]["future"] = pings_future
    return response


def integrate(ctx: VesselContext, req: dict) -> dict:
    """Predict for another backend and wrap the result with an id so it can be matched later."""
    model = req.get("model", "xgb")
    if model == "tcn":
        prediction = predict_tcn(ctx, req)
    else:
        prediction = predict_xgb(ctx, {"minutesAhead": list(DEFAULT_HORIZONS), **req})
    return {"requestId": str(req.get("requestId") or uuid4()), "vesselID": req["vesselID"],
            "currentTimestamp": req["currentTimestamp"], "model": model, "prediction": prediction}
