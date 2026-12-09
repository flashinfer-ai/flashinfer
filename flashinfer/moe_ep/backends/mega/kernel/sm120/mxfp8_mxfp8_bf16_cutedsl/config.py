"""Configuration for the SM120 CuTeDSL MXFP8 x MXFP8 Split-MegaMoE backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig:
    """Static model and tuning parameters for SM120 W8A8 Split-MegaMoE.

    ``intermediate_size`` is the post-SwiGLU width. The split kernel receives
    a full gate+up width of ``2 * intermediate_size`` internally.

    Expert weights must be MXFP8 at kernel launch; supply BF16 ``MoEWeightPack``
    with ``MegaConfig.preprocess_weights=True`` (default) to quantize on the
    fly, or pass pre-quantized MXFP8 ``PrequantizedMoEWeights`` with plain E8M0
    scales to skip re-quantization.
    """

    intermediate_size: int
    top_k: int
    kernel_name: str = "sm120_mxfp8_mxfp8_bf16_cutedsl"
    kind: Literal["mxfp8_e4m3"] = "mxfp8_e4m3"
    gate_up_clamp: float | None = None
    activation_clamp: float | None = None
    fast_math: bool = True
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    enable_in_kernel_fc2_reduce: bool = False
    token_back_mode: Literal[
        "epi_warps", "standalone_warps", "reuse_dispatch_warps"
    ] = "epi_warps"
    knobs: dict | None = None
