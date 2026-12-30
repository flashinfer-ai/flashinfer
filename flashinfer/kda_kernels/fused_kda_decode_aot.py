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

"""jit-cache provider operation for the CuTe-DSL fused KDA decode.

Shapes, the gate lower bound and the norm epsilon are runtime values, so the
kernels are keyed only by flags: state dtype, lower bound vs softplus gate,
packed T=1 metadata and the conv-state layout. All 16 ship.
"""

import itertools

from ..jit.cute_dsl_aot import CuteDslAOTOperation

_ARCHS = frozenset({"sm100a", "sm103a"})


def _configs(arch: str) -> dict:
    import torch

    from .fused_kda_decode import _kernel_spec_args

    configs = {}
    for config in itertools.product(
        ("float32", "bfloat16"), (False, True), (False, True), (False, True)
    ):
        state_dtype, *flags = config
        name, _ = _kernel_spec_args(getattr(torch, state_dtype), *flags)
        configs[name] = config
    return configs


def make_fused_kda_decode_spec(config):
    import torch

    from ..jit._cute_dsl_source import _hash_source_files
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from .fused_kda_decode import _CUTE_DSL_MODULE, _SOURCE_FILES, _kernel_spec_args

    state_dtype, use_lower_bound, packed_t1, conv_dim_first = config
    name, compile_fn = _kernel_spec_args(
        getattr(torch, state_dtype), use_lower_bound, packed_t1, conv_dim_first
    )
    return JitSpecCuteDsl(
        _CUTE_DSL_MODULE, name, compile_fn, _hash_source_files(_SOURCE_FILES)
    )


FUSED_KDA_DECODE_AOT_OPERATIONS = (
    CuteDslAOTOperation(
        "fused_kda_decode", _ARCHS, _configs, make_fused_kda_decode_spec
    ),
)
