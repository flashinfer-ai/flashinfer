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

"""Configuration for the SM120 MXFP4 x MXFP8 nosync MegaMoE kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flashinfer.moe_ep._compat import deprecated_aliases

TRANSPORTS = ("p2p", "auto", "nic")
TOKENS_PER_ITEM = (8, 16, 24, 32, 64)
# What the kernel multiplies the E2M1 weights with: MXFP8 (E4M3, UE8M0 per 32; the default), or
# MXFP4 (E2M1, UE8M0 per 32; the mma runs k64 on packed nibbles), or NVFP4 (E2M1, UE4M3 per 16
# and a per-tensor scale; the weights are NVFP4 too)
ACTIVATIONS = ("mxfp8", "mxfp4", "nvfp4")
# Format of the FC2 combine partials written back to source ranks:
# - "bf16": lossless BF16 (default).
# - "fp8": FP8 E4M3 with one fp32 scale per 128 hidden columns (~48% smaller combine payload).
# - "auto": dynamically selects lossless BF16 for weight-bound small calls and FP8 once
#   bf16_comb_bytes / weight_bytes >= 0.008 on the same workspace (zero extra windows/barriers).
COMBINE_DTYPES = ("bf16", "fp8", "auto")
COMB_DTYPES = COMBINE_DTYPES
# Up to 256 tokens per rank (e.g. M=2048 on EP8). Its pools hold max_tokens_per_rank rows per
# source rank and route slot.
MAX_TOKENS_PER_RANK = 256


@deprecated_aliases(comb_dtype="combine_dtype")
@dataclass
class Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig:
    """Static parameters of the nosync kernel (at most 256 tokens per rank).

    Deployments normally reach it through :class:`NosyncSwitchConfig`, which runs it for
    small batches and the deployment's own backend for the rest.

    ``intermediate_size`` is the post-SwiGLU width (``w13`` has ``2 * intermediate_size``
    rows, gate rows then up rows). ``swiglu_limit`` clamps the SwiGLU inputs:
    ``silu(min(gate, limit)) * clamp(up, -limit, limit)``; ``inf`` for none.

    ``transport`` selects how ranks reach each other:

    * ``"p2p"`` (default): PCIe peer-to-peer stores between every pair (torch symmetric
      memory).
    * ``"auto"``: the buffer is an NCCL window; pairs NCCL maps for load/store use
      peer-to-peer stores, the others (e.g. across CPU sockets where that path is slow) send
      over the NIC with NCCL GIN.
    * ``"nic"``: NCCL GIN for every other rank.
    * a flat tuple of ``world_size * world_size`` cells in the cake backend's encoding
      (``0`` self, ``1`` peer-to-peer, ``2`` GIN, symmetric): the transport of each pair, e.g.
      the table the cake backend resolved for this deployment (``NosyncOptions`` passes it
      on). Without a GIN cell it is ``"p2p"``; a peer-to-peer cell must be a pair NCCL maps.

    ``"auto"``, ``"nic"`` and tables with GIN cells need NCCL 2.30.7 with the Device API and a GIN-capable network;
    every rank must use the same value. Which pairs NCCL maps depends on the NICs it may use:
    with ``NCCL_IB_HCA`` naming a single NIC every pair stayed mapped on an 8x RTX 6000D host
    with ConnectX-8 PCIe switches, so ``"auto"`` sent the cross-socket pairs over P2P too;
    naming every NIC the ranks can reach each other through moved them to GIN. That host's
    GPUs store to two remote PCIe switches at once at ~1.5 GB/s (~50 GB/s to one), so there
    EP8 needs the second setting (DSV4-Flash, 128 tokens per rank: 11 ms all-P2P, 0.75 ms).

    ``activation`` is the activation format both GEMMs run in: ``"mxfp8"`` (default: W4A8) or
    ``"mxfp4"`` (W4A4: the staged inputs and the FC1 output are quantized to E2M1 with one UE8M0
    scale per 32 channels, which halves the dispatched rows and the intermediate activations and
    runs one k64 FP4 MMA where W4A8 runs two k32 ones). The weights are the same MXFP4 tensors.
    ``"nvfp4"`` is the NVFP4 recipe for weights and activations (E2M1 values, one UE4M3 scale per
    16 channels, a per-tensor scale): the weights are
    :class:`~flashinfer.moe_ep.Nvfp4MoEWeights`
    (UE4M3 block scales and a per-expert float32 multiplier per GEMM), ``input_scale`` and
    ``inter_scale`` are the per-tensor quantization multipliers (``448 * 6 / amax``; 1.0 puts
    amax / 6 straight into the UE4M3 block scales) of the layer's input and of the SwiGLU output.
    Quantizing activations to 4 bits costs accuracy against W4A8.

    ``tokens_per_item`` is the number of tokens one work item multiplies per weight load (8,
    16, 24, 32 or 64). ``None`` picks by the routed rows per local expert
    (``tokens * top_k / local_experts``): 32 from 16, else 16; beyond 8 ranks with hidden
    below 5120, 32 only above 32 (up to 16 ranks) or from 48 (W4A8) / 80 (W4A4) beyond 16
    ranks. It is an empirical default from cold-L2 sweeps on RTX 6000D, not the optimum: set it
    explicitly after sweeping a deployment's shapes.
    ``combine_dtype`` selects the wire format of FC2 combine partials returned to each token's
    source rank (the final layer output is always BF16):

    * ``"bf16"`` (default): lossless BF16 partials.
    * ``"fp8"``: FP8 E4M3 with one fp32 scale (``amax / 448``) per 128 hidden columns (~48%
      smaller combine payload, slight quantization vs BF16).
    * ``"auto"``: dynamically switches per call on the same symmetric workspace (zero extra
      windows, zero host sync, CUDA-graph safe) — lossless ``"bf16"`` while
      ``bf16_comb_bytes / weight_bytes < 0.008`` (weight-bound small decode batches), and
      ``"fp8"`` once combine traffic rises out of the HBM weight-streaming shadow.
    """

    intermediate_size: int
    top_k: int
    kernel_name: str = "sm120_mxfp4_mxfp8_bf16_nosync"
    swiglu_limit: float = 10.0
    transport: str | tuple[int, ...] = "p2p"
    tokens_per_item: int | None = None
    fast_math: bool = True
    activation: str = "mxfp8"
    combine_dtype: str = "bf16"
    input_scale: float = 1.0
    inter_scale: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.transport, (tuple, list)):
            cells = tuple(int(c) for c in self.transport)
            world = math.isqrt(len(cells))
            if (
                world * world != len(cells)
                or any(c not in (0, 1, 2) for c in cells)
                or any(
                    (cells[i * world + j] == 0) != (i == j)
                    or cells[i * world + j] != cells[j * world + i]
                    for i in range(world)
                    for j in range(world)
                )
            ):
                raise ValueError(
                    "a transport table is world_size * world_size cells, 0 on the diagonal "
                    f"only, 1 (P2P) or 2 (GIN) elsewhere, symmetric; got {self.transport!r}"
                )
            self.transport = cells
        elif self.transport not in TRANSPORTS:
            raise ValueError(
                f"transport must be one of {TRANSPORTS} or a per-pair table, "
                f"got {self.transport!r}"
            )
        if self.activation not in ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {ACTIVATIONS}, got {self.activation!r}"
            )
        if self.combine_dtype not in COMBINE_DTYPES:
            raise ValueError(
                f"combine_dtype must be one of {COMBINE_DTYPES}, got {self.combine_dtype!r}"
            )
        if not (self.input_scale > 0 and self.inter_scale > 0):
            raise ValueError("input_scale and inter_scale must be positive")
        if self.tokens_per_item is not None and (
            self.tokens_per_item not in TOKENS_PER_ITEM
        ):
            raise ValueError(
                f"tokens_per_item must be None or one of {TOKENS_PER_ITEM}, "
                f"got {self.tokens_per_item!r}"
            )
