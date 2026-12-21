#!/usr/bin/env python3
"""
model_io.py

The train/serve CONTRACT in one place:

  * which feature columns keep NaN (XGBoost's native missing-value handling) and which are
    zero-filled  -> apply_null_policy()   (used by the trainer AND by serving)
  * which coordinate frame the model's two outputs are in (lat/lon vs along/cross) and at what scale
  * the gating params tuned on validation (deadband / cap / skip_when_no_traffic)
  * saving / loading all of that together

The frame and null policy are written INTO the booster (Booster.set_attr -> stored in the model
file), so a model can't be served with the wrong contract just because someone forgot to pass a
flag: whatever loads the model reads the contract off the model.  A model with no such attributes
is a legacy (<= v5) model: lat/lon targets, every NaN zero-filled -- exactly how it was trained.

(If you already have a model_bundle.py in your repo -- ekf.py's docstrings mention one -- fold this
in there; nothing here depends on it.)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

import app.projects.vessel_prediction.constants as constants
from app.projects.vessel_prediction.ml.gating import GatingParams
from app.projects.vessel_prediction.ml.residual_frame import FRAME_LATLON, TARGET_SCALE_M, to_frame_metres

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Null policy
# --------------------------------------------------------------------------

# "No traffic data here" / "not enough ping history" is different from a real 0 for these:
# (heading_deviation = 0 means "exactly on the lane's heading"; rot_consistency = 0 means
# "sign flipped every ping").  They stay NaN so XGBoost's learned default direction handles them.
NO_ZERO_FILL_FEATURES: Tuple[str, ...] = (
    constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL,
    constants.POSTGRESQL.SOG_ANOMALY_COL,
    constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL,
    constants.POSTGRESQL.ROT_CONSISTENCY,
    constants.POSTGRESQL.ROT_SLOPE,
)

NULL_POLICY_NATIVE = "native_nan"       # v6+: NO_ZERO_FILL_FEATURES keep NaN, everything else -> 0
NULL_POLICY_ZERO_ALL = "zero_fill_all"  # <= v5: the blanket .fillna(0) the old trainer actually applied


def apply_null_policy(X: pd.DataFrame, numeric_cols: Sequence[str], policy: str = NULL_POLICY_NATIVE) -> pd.DataFrame:
    """
    Coerce `numeric_cols` to float32 and apply the null policy IN PLACE.  The trainer and the serving
    path both call this, so the two can no longer drift apart.
    """
    if policy not in (NULL_POLICY_NATIVE, NULL_POLICY_ZERO_ALL):
        raise ValueError(f"unknown null policy {policy!r}")
    keep_nan = set(NO_ZERO_FILL_FEATURES) if policy == NULL_POLICY_NATIVE else set()
    for col in numeric_cols:
        if col not in X.columns:
            continue
        v = pd.to_numeric(X[col], errors="coerce")
        if col not in keep_nan:
            v = v.fillna(0)
        X[col] = v.astype(np.float32)
    return X


# --------------------------------------------------------------------------
# Contract stored on the model
# --------------------------------------------------------------------------

def _booster_of(model):
    if hasattr(model, "get_booster"):
        return model.get_booster()
    return model


def set_model_contract(booster, *, target_frame: str, null_policy: str,
                       target_scale_m: float = TARGET_SCALE_M, **extra: Any):
    """Write the contract into the booster (persisted by save_model).  Call AFTER slicing the booster."""
    booster.set_attr(
        target_frame=target_frame, null_policy=null_policy, target_scale_m=repr(float(target_scale_m)),
        **{k: str(v) for k, v in extra.items()},
    )
    return booster


def get_model_contract(model) -> Tuple[str, float, str]:
    """(target_frame, target_scale_m, null_policy) read off the model; legacy defaults when absent."""
    try:
        b = _booster_of(model)
        frame = b.attr("target_frame")
        scale = b.attr("target_scale_m")
        policy = b.attr("null_policy")
    except Exception:          # e.g. a legacy MultiOutputRegressor
        frame = scale = policy = None
    return (
        frame or FRAME_LATLON,
        float(scale) if scale else TARGET_SCALE_M,
        policy or NULL_POLICY_ZERO_ALL,
    )


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------

@dataclass
class ModelBundle:
    model: Any
    feature_names: List[str]
    category_maps: Dict[str, List[str]]
    gating: GatingParams
    target_frame: str = FRAME_LATLON
    target_scale_m: float = TARGET_SCALE_M
    null_policy: str = NULL_POLICY_ZERO_ALL
    meta: Dict[str, Any] = field(default_factory=dict)

    def gating_kwargs(self) -> Dict[str, Any]:
        """Drop-in for do_ekf_with_model(gating_kwargs=...) / build_xgb_correction_context(**...)."""
        return {"gating_params": self.gating.to_dict(), "skip_when_no_traffic": self.gating.skip_when_no_traffic}

    def describe(self) -> str:
        return (f"frame={self.target_frame} null_policy={self.null_policy} gating={self.gating.to_dict()} "
                f"features={len(self.feature_names)}")


def meta_path_for(model_path: str) -> str:
    p = str(model_path)
    if p.endswith(".json"):
        return p[: -len(".json")] + "_meta.joblib"
    return str(Path(p).with_name(Path(p).stem + "_meta.joblib"))


def save_model_bundle(
    booster, model_path: str, feature_names: List[str], category_maps: Dict[str, List[str]],
    gating: GatingParams, extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Writes the model file and the meta joblib.  Cheap enough to call twice (right after the fit,
    then again once the gating sweep has picked better params) -- the booster is never re-trained.
    """
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    frame, scale, policy = get_model_contract(booster)
    booster.save_model(model_path)
    meta_path = meta_path_for(model_path)
    joblib.dump(
        {
            "feature_names": feature_names,
            "category_maps": category_maps,
            "gating_params": gating.to_dict(),
            "skip_when_no_traffic": gating.skip_when_no_traffic,
            "target_frame": frame,
            "target_scale_m": scale,
            "null_policy": policy,
            **(extra_meta or {}),
        },
        meta_path,
    )
    logger.info(f"saved model -> {model_path} ; meta -> {meta_path} (frame={frame}, null_policy={policy}, gating={gating.to_dict()})")
    return model_path, meta_path


def load_model_bundle(model_path: str, meta_path: Optional[str] = None) -> ModelBundle:
    """
    Load model + feature names + category maps + gating + contract.  Works for v5 (legacy) files too.
    """
    if str(model_path).endswith(".joblib"):                       # legacy MultiOutputRegressor bundle
        raw = joblib.load(model_path)
        return ModelBundle(
            model=raw["model"], feature_names=raw["feature_names"], category_maps=raw["category_maps"],
            gating=GatingParams.from_dict(raw.get("gating_params")), meta=dict(raw),
        )

    from xgboost import XGBRegressor      # local import keeps `import model_io` light for non-xgboost callers

    meta_path = meta_path or meta_path_for(model_path)
    if not Path(meta_path).exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    meta = joblib.load(meta_path)

    model = XGBRegressor()
    model.load_model(model_path)

    frame, scale, policy = get_model_contract(model)
    meta_frame = meta.get("target_frame")
    booster_has_contract = _booster_of(model).attr("target_frame") is not None
    if booster_has_contract and meta_frame and meta_frame != frame:
        raise RuntimeError(f"model file says target_frame={frame!r} but {meta_path} says {meta_frame!r}; refusing to guess")
    if not booster_has_contract and meta_frame:                   # attrs lost (e.g. re-exported model): trust the meta
        frame = meta_frame
        scale = float(meta.get("target_scale_m", scale))
        policy = meta.get("null_policy", policy)

    gating = GatingParams.from_dict(meta.get("gating_params"))
    if "skip_when_no_traffic" in meta and "skip_when_no_traffic" not in (meta.get("gating_params") or {}):
        gating = GatingParams(**{**gating.to_dict(), "skip_when_no_traffic": bool(meta["skip_when_no_traffic"])})

    bundle = ModelBundle(
        model=model, feature_names=meta["feature_names"], category_maps=meta["category_maps"],
        gating=gating, target_frame=frame, target_scale_m=scale, null_policy=policy, meta=meta,
    )

    logger.info(f"Loaded {model_path}: {bundle.describe()}")
    return bundle


# --------------------------------------------------------------------------
# Prediction helper (offline: trainer quick-val + evaluate_model.py)
# --------------------------------------------------------------------------

def predict_raw(model, X: pd.DataFrame) -> np.ndarray:
    """Raw (n, 2) model output through the Booster (skips the sklearn wrapper's per-call validation)."""
    import xgboost
    if isinstance(model, xgboost.Booster):
        booster = model
    elif hasattr(model, "get_booster"):
        booster = model.get_booster()
    else:
        return np.asarray(model.predict(X))
    return booster.predict(xgboost.DMatrix(X, enable_categorical=True))


def predict_along_cross_m(model, X: pd.DataFrame, *, lat_deg=None, heading_rad=None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Model output -> (along_m, cross_m), whatever frame the model was trained in (read off the model).
    A legacy lat/lon model needs lat_deg (EKF predicted latitude) and heading_rad (EKF predicted COG).
    """
    frame, scale, _ = get_model_contract(model)
    return to_frame_metres(predict_raw(model, X), frame, lat_deg=lat_deg, heading_rad=heading_rad, scale_m=scale)
