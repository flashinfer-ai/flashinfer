# Copyright (c) 2025 by FlashInfer team.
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
"""CuteDSL-based Fused MoE Kernels for block-scaled FP4 compute."""

from ...cute_dsl.availability import is_cute_dsl_available

# Conditionally import CuTe-DSL kernels
if is_cute_dsl_available():
    from . import fused_moe as _fused_moe
    from .fused_moe import (
        cute_dsl_fused_moe,
        CuteDslMoEWrapper,
        CuteDslPrecomputedRouting,
        CuteDslUnfinalizedMoEOutput,
    )
    from .fused_moe import (
        cute_dsl_fused_moe_nvfp4,
        cute_dsl_fused_moe_mxfp8_mxfp4,
        CuteDslMxfp8Mxfp4MoEWrapper,
    )
    from .b12x_moe import (
        b12x_fused_moe,
        B12xMoEWrapper,
    )
    from .sm90_fused_moe import (
        cute_dsl_fused_moe_bf16,
        CuteDslBf16MoEWrapper,
    )

    from .blackwell_sm12x import (
        cute_dsl_sm12x_moe_gemm_fp8,
        cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4,
        cute_dsl_sm12x_moe_gemm_nvfp4,
        cute_dsl_sm12x_fc1_act_fp8,
        cute_dsl_sm12x_fc1_act_mxfp8_mxfp4,
        cute_dsl_sm12x_fc1_act_nvfp4,
        cute_dsl_sm12x_fc1_act_q1_fp8,
        cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4,
        cute_dsl_sm12x_fc1_act_q1_nvfp4,
        cute_dsl_sm12x_fc2_finalize_fp8,
        cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4,
        cute_dsl_sm12x_fc2_finalize_nvfp4,
        nvfp4_q0_route_triton,
    )

__all__ = [
    "is_cute_dsl_available",
]

if is_cute_dsl_available():
    __all__ += [
        "cute_dsl_fused_moe",
        "CuteDslMoEWrapper",
        "CuteDslPrecomputedRouting",
        "CuteDslUnfinalizedMoEOutput",
        "cute_dsl_fused_moe_nvfp4",
        "cute_dsl_fused_moe_mxfp8_mxfp4",
        "CuteDslMxfp8Mxfp4MoEWrapper",
        "b12x_fused_moe",
        "B12xMoEWrapper",
        "cute_dsl_fused_moe_bf16",
        "CuteDslBf16MoEWrapper",
        "cute_dsl_sm12x_moe_gemm_fp8",
        "cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4",
        "cute_dsl_sm12x_moe_gemm_nvfp4",
        "cute_dsl_sm12x_fc1_act_fp8",
        "cute_dsl_sm12x_fc1_act_mxfp8_mxfp4",
        "cute_dsl_sm12x_fc1_act_nvfp4",
        "cute_dsl_sm12x_fc1_act_q1_fp8",
        "cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4",
        "cute_dsl_sm12x_fc1_act_q1_nvfp4",
        "cute_dsl_sm12x_fc2_finalize_fp8",
        "cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4",
        "cute_dsl_sm12x_fc2_finalize_nvfp4",
        "nvfp4_q0_route_triton",
    ]
