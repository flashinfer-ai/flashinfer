# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration for the SM120 unified Fused-EP MegaMoE backend."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

KERNEL_NAME = "sm120_mxfp4_fused_ep"
ACTIVATIONS = ("mxfp8", "mxfp4")
TRANSPORTS = ("auto", "all_lsa_bar1", "hybrid_lsa_gin", "all_gin")
RETURN_CODECS = ("auto", "bf16", "int8")
TILE_MODES = (
    "auto",
    "large256",
    "tma256",
    "tma160",
    "tma128",
    "fast160",
    "mid128",
    "mid64",
    "small128",
)


@dataclass
class Sm120_Mxfp4_FusedEp_MegaMoeConfig:
    """SM120 unified Fused-EP MegaMoE backend (W4A4 MXFP4 and lossless W4A8 MXFP8).

    One persistent cooperative kernel covers 4-GPU PCIe LSA, 8-GPU direct BAR1 P2P,
    8-GPU dual-socket 4+4 LSA + GDAKI GIN (``hybrid_lsa_gin`` / ``all_gin``), and
    8-GPU 1:1 NIC GDAKI GIN topologies with automatic capability-based topology
    probing, lossless-default BF16/INT8 return codecs, native in-kernel
    ``expert_remap`` for pointer-invariant online EPLB, and CUDA-Graph-safe
    token buckets via ``compile_tokens_per_rank``.
    """

    intermediate_size: int = 2048
    top_k: int = 6
    activation: str = "mxfp8"
    transport: str = "auto"
    return_codec: str = "auto"
    tile_mode: str = "auto"
    swiglu_limit: float = 0.0
    routed_scaling_factor: float = 1.0
    scale_layout: int = 1
    num_logical_experts: Optional[int] = None
    fast_math: bool = True
    fp8_unpack_mode: int = 0
    kernel_name: str = KERNEL_NAME

    def __post_init__(self) -> None:
        if self.intermediate_size <= 0 or self.intermediate_size % 128 != 0:
            raise ValueError(
                f"intermediate_size must be a positive multiple of 128, got {self.intermediate_size}"
            )
        if not (1 <= self.top_k <= 16):
            raise ValueError(f"top_k must be in [1, 16], got {self.top_k}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {ACTIVATIONS}, got {self.activation!r}"
            )
        if self.transport not in TRANSPORTS:
            raise ValueError(
                f"transport must be one of {TRANSPORTS}, got {self.transport!r}"
            )
        if self.return_codec not in RETURN_CODECS:
            raise ValueError(
                f"return_codec must be one of {RETURN_CODECS}, got {self.return_codec!r}"
            )
        if self.tile_mode not in TILE_MODES:
            raise ValueError(
                f"tile_mode must be one of {TILE_MODES}, got {self.tile_mode!r}"
            )
        if math.isnan(self.swiglu_limit) or self.swiglu_limit < 0.0:
            raise ValueError(
                f"swiglu_limit must be >= 0.0 (0.0 = unclamped), got {self.swiglu_limit!r}"
            )
        if self.scale_layout not in (0, 1):
            raise ValueError(
                f"scale_layout must be 0 (row-major) or 1 (16x16 K128 blocked), got {self.scale_layout!r}"
            )
        if self.fp8_unpack_mode not in (-1, 0, 1):
            raise ValueError(
                f"fp8_unpack_mode must be -1 (auto), 0 (strict lossless SW), or 1 (HW), got {self.fp8_unpack_mode!r}"
            )


__all__ = [
    "ACTIVATIONS",
    "KERNEL_NAME",
    "RETURN_CODECS",
    "TILE_MODES",
    "TRANSPORTS",
    "Sm120_Mxfp4_FusedEp_MegaMoeConfig",
]
