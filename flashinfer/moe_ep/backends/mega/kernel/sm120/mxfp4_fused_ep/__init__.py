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

"""SM120 unified Fused-EP MegaMoE backend."""

from .backend import (
    FusedEpWorkspace,
    KERNEL_NAME,
    Sm120Mxfp4FusedEpMegaKernelBackend,
)
from .config import (
    ACTIVATIONS,
    RETURN_CODECS,
    TILE_MODES,
    TRANSPORTS,
    Sm120_Mxfp4_FusedEp_MegaMoeConfig,
)
from .runtime import (
    ACT_FP8,
    ACT_MXFP4,
    EpWeights,
    ReturnCodec,
    UnifiedFusedEpLayer,
    load_fused_ep_ext,
    resolve_collective_topology,
)
from .weights import (
    TransformedFusedEpWeights,
    gate_up_interleave_index,
    interleave_gate_up_inplace,
    interleave_gate_up_rows,
    pack_scales_cake_layout1,
    pack_scales_layout0,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

__all__ = [
    "ACT_FP8",
    "ACT_MXFP4",
    "ACTIVATIONS",
    "EpWeights",
    "FusedEpWorkspace",
    "KERNEL_NAME",
    "RETURN_CODECS",
    "ReturnCodec",
    "Sm120Mxfp4FusedEpMegaKernelBackend",
    "Sm120_Mxfp4_FusedEp_MegaMoeConfig",
    "TILE_MODES",
    "TRANSPORTS",
    "TransformedFusedEpWeights",
    "UnifiedFusedEpLayer",
    "gate_up_interleave_index",
    "interleave_gate_up_inplace",
    "interleave_gate_up_rows",
    "load_fused_ep_ext",
    "pack_scales_cake_layout1",
    "pack_scales_layout0",
    "preprocess_mega_weights",
    "resolve_collective_topology",
    "validate_transformed_mega_weights",
]
