"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""jit-cache provider operations for the SM90 CuTe-DSL fused MoE.

Both GEMMs take the problem shape, ``top_k`` and the occupancy at launch, so a
kernel is keyed by its tactic, dtype, PDL and (GEMM1) activation epilogue.
Packaged: BF16, PDL on, every GEMM1/GEMM2 tactic
:class:`~.sm90_tuner.CuteDslFusedMoESm90Runner` can offer, both finalize
modes, and the activation epilogues of the public BF16 MoE models below.
Other forms (FP16, PDL off, other activation constants) still compile on
demand into the disk cache.
"""

import torch

from ...jit.cute_dsl_aot import CuteDslAOTOperation
from ...tllm_enums import ActivationType

_ARCHS = frozenset({"sm90a"})

# (activation_type, swiglu_alpha, swiglu_beta, swiglu_limit); SiTU constants
# are model-specific and not packaged.
_ACTIVATIONS = (
    # SwiGLU: Qwen3 / Qwen3-Next / GLM / Mixtral / DeepSeek-V2 BF16 MoE.
    (ActivationType.Swiglu, None, None, None),
    # vLLM SWIGLUOAI (gpt-oss).
    (ActivationType.Swiglu, 1.702, 1.0, 7.0),
    (ActivationType.GegluTanh, None, None, None),
    (ActivationType.Relu2, None, None, None),
)


def _gemm1_configs(arch: str) -> dict:
    from .sm90_contiguous_gather_grouped_gemm_act_fusion import (
        gather_kernel_key,
        gather_kernel_name,
    )
    from .sm90_tuner import gemm1_kernel_params

    configs = {}
    for activation, alpha, beta, limit in _ACTIVATIONS:
        constants = {
            name: value
            for name, value in (
                ("swiglu_alpha", alpha),
                ("swiglu_beta", beta),
                ("swiglu_limit", limit),
            )
            if value is not None
        }
        for tile_shape_mn, swizzle_size in gemm1_kernel_params():
            key = gather_kernel_key(
                torch.bfloat16,
                torch.bfloat16,
                tile_shape_mn,
                (1, 1),
                swizzle_size,
                False,
                True,
                int(activation),
                **constants,
            )
            configs[gather_kernel_name(key)] = key
    return configs


def _gemm2_configs(arch: str) -> dict:
    from .sm90_contiguous_grouped_gemm_finalize_fusion import (
        finalize_kernel_key,
        finalize_kernel_name,
    )
    from .sm90_tuner import gemm2_kernel_params

    configs = {}
    for use_fused_finalize in (False, True):
        for tile_shape_mn, cluster_shape_mn, raster_along_m in gemm2_kernel_params():
            key = finalize_kernel_key(
                torch.bfloat16,
                torch.bfloat16,
                tile_shape_mn,
                cluster_shape_mn,
                use_fused_finalize,
                raster_along_m,
                True,
            )
            configs[finalize_kernel_name(key)] = key
    return configs


def make_sm90_moe_gemm1_spec(key):
    from .sm90_contiguous_gather_grouped_gemm_act_fusion import make_gather_spec

    return make_gather_spec(key)


def make_sm90_moe_gemm2_spec(key):
    from .sm90_contiguous_grouped_gemm_finalize_fusion import make_finalize_spec

    return make_finalize_spec(key)


SM90_MOE_AOT_OPERATIONS = (
    CuteDslAOTOperation(
        "sm90_moe_gemm1", _ARCHS, _gemm1_configs, make_sm90_moe_gemm1_spec
    ),
    CuteDslAOTOperation(
        "sm90_moe_gemm2", _ARCHS, _gemm2_configs, make_sm90_moe_gemm2_spec
    ),
)
