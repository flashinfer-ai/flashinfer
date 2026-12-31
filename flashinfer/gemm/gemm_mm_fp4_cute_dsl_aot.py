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

"""jit-cache provider operation for ``mm_fp4(backend="cute-dsl")``.

The kernels key on the tactic and the L2 policy only (M/N/K and the occupancy
are launch arguments), so the forms are the tactics the runner launches,
untuned or autotuned, for the public model shapes in
``scripts/gen_cute_dsl_aot_fp4_forms.py``: the SM100 persistent and cluster
split-K kernels, plus on SM107 the SM103 and SM107 kernels. Packaged:
NVFP4, bf16 output, scalar alpha, PDL. Other forms still compile on demand.
"""

import functools

from ..jit.cute_dsl_aot import CuteDslAOTOperation

_ARCHS = frozenset({"sm100a", "sm103a", "sm107a"})


@functools.cache
def _source_sha256() -> str:
    from ..jit._cute_dsl_source import _hash_source_files
    from .gemm_mm_fp4_cute_dsl import _blockscaled_gemm_cache_key_files

    return _hash_source_files(_blockscaled_gemm_cache_key_files())


def _configs(arch: str) -> dict:
    import torch

    from .gemm_mm_fp4_cute_dsl import _blockscaled_kernel_disk_name
    from .gemm_mm_fp4_cute_dsl_aot_forms import MM_FP4_CUTE_DSL_AOT_FORMS

    configs = {}
    for form in MM_FP4_CUTE_DSL_AOT_FORMS.get(arch, ()):
        key = (*form[:8], getattr(torch, form[8]), *form[9:])
        configs[_blockscaled_kernel_disk_name(key, 1, None)] = key
    return configs


def make_mm_fp4_spec(cache_key):
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from .gemm_mm_fp4_cute_dsl import (
        _blockscaled_kernel_disk_name,
        make_mm_fp4_compile_fn,
    )

    return JitSpecCuteDsl(
        "mm_fp4",
        _blockscaled_kernel_disk_name(cache_key, 1, None),
        make_mm_fp4_compile_fn(cache_key),
        _source_sha256(),
    )


MM_FP4_CUTE_DSL_AOT_OPERATION = CuteDslAOTOperation(
    "mm_fp4", _ARCHS, _configs, make_mm_fp4_spec
)
