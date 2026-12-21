#!/usr/bin/env python3
"""
tcn_checkpoint.py

Single owner of the on-disk checkpoint schema, shared by tcn_tuning.py
(writes) and hybrid_ekf_tcn.py (reads). Keeping both sides here means a
field can't be saved by one file and forgotten by the other.

Only tensors / lists / dicts / plain scalars are stored (numpy arrays are
converted), so checkpoints load with `torch.load(..., weights_only=True)`
-- no arbitrary-pickle execution when loading a checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from app.projects.vessel_prediction.ml.tcn_model import build_tcn
from app.projects.vessel_prediction.ml.tcn_dataset import TARGET_FRAME

CHECKPOINT_VERSION = 3  # v3: targets are along/cross-track KM (target_frame); v2 was lat/lon degrees


@dataclass
class LoadedTCN:
    model: torch.nn.Module
    feature_cols: List[str]
    norm_mean:  np.ndarray  # (C,)  feature standardization (train stats)
    norm_std:   np.ndarray  # (C,)
    y_mean:     np.ndarray  # (2,)  target standardization (train stats)
    y_std:      np.ndarray  # (2,)
    seq_len: int
    target_frame: str = TARGET_FRAME   # output channels: [along_km, cross_km]
    fairway_freq_map: Dict[str, float] = field(default_factory=dict)
    params: Dict = field(default_factory=dict)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def unscale_targets(self, pred_scaled: np.ndarray) -> np.ndarray:
        """(2, L) model output (standardized) -> (2, L) [along_km, cross_km] residual."""
        return pred_scaled * self.y_std[:, None] + self.y_mean[:, None]


def save_tcn_checkpoint(
    path: str | Path,
    *,
    state_dict: Dict[str, torch.Tensor],
    params:     Dict,
    num_inputs: int,
    seq_len:    int,
    feature_cols: List[str],
    norm_mean:  np.ndarray,
    norm_std:   np.ndarray,
    y_mean:     np.ndarray,
    y_std:      np.ndarray,
    freq_map:   Dict[str, float],
    val_km:     float,
    lat_ref_col: Optional[str] = None,   # unused since v3 (kept for call compatibility)
    target_frame: str = TARGET_FRAME,
) -> None:
    try:
        lib_version = metadata.version("pytorch-tcn")
    except metadata.PackageNotFoundError:  # pragma: no cover
        lib_version = "unknown"

    ckpt = {
        "version":      CHECKPOINT_VERSION,
        "pytorch_tcn_version": lib_version,
        "state_dict":   state_dict,
        "params":       dict(params),
        "num_inputs":   int(num_inputs),
        "seq_len":      int(seq_len),
        "feature_cols": list(feature_cols),
        "norm_mean":    torch.as_tensor(np.asarray(norm_mean), dtype=torch.float32),
        "norm_std":     torch.as_tensor(np.asarray(norm_std), dtype=torch.float32),
        "y_mean":       torch.as_tensor(np.asarray(y_mean), dtype=torch.float32),
        "y_std":        torch.as_tensor(np.asarray(y_std), dtype=torch.float32),
        "freq_map":     {str(k): float(v) for k, v in (freq_map or {}).items()},
        "val_km":       float(val_km),
        "lat_ref_col":  lat_ref_col,
        "target_frame": str(target_frame),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def load_tcn_checkpoint(
    ckpt_path: str | Path,
    device: Optional[torch.device] = None
) -> LoadedTCN:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    if ckpt.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"Checkpoint {ckpt_path} has schema version {ckpt.get('version')!r}, expected "
            f"{CHECKPOINT_VERSION}. Older checkpoints predict lat/lon residuals in degrees; v3 predicts "
            "along/cross-track km. They are not interchangeable -- re-run tcn_tuning.py."
        )

    p = ckpt["params"]
    model = build_tcn(
        num_inputs=ckpt["num_inputs"],
        kernel_size=p["kernel_size"],
        dilation_base=p["dilation_base"],
        num_levels=p["num_levels"],
        hidden_channels=p["hidden_channels"],
        dropout=0.0,  # inference: dropout off regardless of trained value
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    to_np = lambda t: t.detach().cpu().numpy().astype(np.float32)  # noqa: E731
    return LoadedTCN(
        model=model,
        feature_cols=list(ckpt["feature_cols"]),
        norm_mean=to_np(ckpt["norm_mean"]),
        norm_std=to_np(ckpt["norm_std"]),
        y_mean=to_np(ckpt["y_mean"]),
        y_std=to_np(ckpt["y_std"]),
        seq_len=int(ckpt["seq_len"]),
        target_frame=str(ckpt.get("target_frame", TARGET_FRAME)),
        fairway_freq_map=dict(ckpt.get("freq_map", {})),
        params=dict(p),
        device=device,
    )
