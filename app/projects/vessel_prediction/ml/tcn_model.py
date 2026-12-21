#!/usr/bin/env python3
"""
tcn_model.py

Thin wrapper around the `pytorch-tcn` library (pip install pytorch-tcn)
for sequence-to-sequence residual-error correction.

    Input:  (Batch, Channels_in, Sequence Length)
    Output: (Batch, 2, Sequence Length)   -- [residual_lat, residual_lon]
                                             (strictly causal: output at t
                                             only depends on inputs <= t)

What the library gives us (so we no longer hand-roll it):
  * causal, left-padded dilated Conv1d (TemporalConv1d) -- no Chomp1d
  * weight-norm / batch-norm / layer-norm options
  * residual TemporalBlocks, optional skip connections
  * `output_projection` = the 1x1 conv head that maps hidden -> 2 outputs
  * streaming `inference=True` mode (unused here, but available)

What this module still owns:
  * mapping our tuning knobs (kernel_size, dilation_base, num_levels,
    hidden_channels) onto the library's explicit `dilations=[...]` list
  * `receptive_field()`, used by the tuner to reject mismatched configs

Receptive field (each TemporalBlock has TWO causal convs, same dilation):
    RF = 1 + 2 * sum_i (kernel_size - 1) * dilation_base**i,  i = 0..levels-1
"""

from __future__ import annotations

from typing import List

import torch
from pytorch_tcn import TCN

NUM_OUTPUTS = 2  # residual_lat, residual_lon


def dilations_for(dilation_base: int, num_levels: int) -> List[int]:
    """
    [base**0, base**1, ..., base**(levels-1)] -- one entry per TemporalBlock.
    """
    return [dilation_base ** i for i in range(num_levels)]


def receptive_field(kernel_size: int, dilation_base: int, num_levels: int) -> int:
    """
    RF (in timesteps) covered by a stack with these hyperparameters.
    """
    return 1 + 2 * sum((kernel_size - 1) * d for d in dilations_for(dilation_base, num_levels))


def build_tcn(
    num_inputs: int,
    kernel_size: int    = 3,
    dilation_base: int  = 2,
    num_levels: int     = 4,
    hidden_channels: int = 64,
    dropout: float      = 0.2,
    num_outputs: int    = NUM_OUTPUTS,
    use_norm: str       = "weight_norm",
) -> TCN:
    """
    Build a causal pytorch-tcn `TCN` with a 1x1 output projection.

    The knobs the tuner varies are exactly the arguments here.
    `dilation_base` is honored by passing an explicit `dilations` list
    (the library's own default is hard-wired to powers of 2).
    """
    if kernel_size < 2:
        raise ValueError("kernel_size must be >= 2 for a dilated causal conv.")
    if num_levels < 1:
        raise ValueError("num_levels must be >= 1.")
    return TCN(
        num_inputs=num_inputs,
        num_channels=[hidden_channels] * num_levels,
        kernel_size=kernel_size,
        dilations=dilations_for(dilation_base, num_levels),
        dropout=dropout,
        causal=True,
        use_norm=use_norm,
        activation="relu",          # Rectified Linear unit (ReLU)
        # kernel_initializer="xavier_uniform",
        kernel_initializer="kaiming_uniform",
        use_skip_connections=False,
        input_shape="NCL",          # (B, C, L) in and out
        output_projection=num_outputs,
        output_activation=None,     # residuals are signed -> no output nonlinearity
    )


if __name__ == "__main__":
    model = build_tcn(num_inputs=20, kernel_size=5, dilation_base=2, num_levels=4)
    x = torch.randn(8, 20, 64)
    print("output shape:", tuple(model(x).shape))  # expect (8, 2, 64)
    print("receptive field:", receptive_field(5, 2, 4), "timesteps")
