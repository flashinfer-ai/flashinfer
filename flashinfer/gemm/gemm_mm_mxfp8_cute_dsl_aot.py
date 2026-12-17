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

"""jit-cache provider operation for ``mm_mxfp8(backend="cute-dsl")`` (SM100).

The persistent and cluster split-K kernels key on the tactic only (M/N/K and
the occupancy are launch arguments), so one set serves every model and SKU.
Each persistent tactic ships in both tile-scheduler forms, static and cluster
launch control (CLC), because the runner picks CLC at launch for large grids.
Packaged: bf16 output with PDL, the form ``mm_mxfp8`` uses by default; fp16
output and the warp split-K runner (N/K baked in) still compile on demand.
"""

import functools
import itertools

from ..jit.cute_dsl_aot import CuteDslAOTOperation

_ARCHS = frozenset({"sm100a", "sm103a"})
# Token and weight extents the runner can see; K = 8192 admits every prefetch
# setting and split-K slice count.
_EXTENTS = (8, 16, 24, 32, 64, 128, 256, 512, 1024, 4096, 8192, 16384)
_K = 8192


def _tactics() -> list:
    """Every (tile, cluster, swap_ab, prefetch, split_k_slices) the runner can
    launch for some M/N/K, including its untuned fallbacks."""
    import cutlass

    from .gemm_base import (
        _SM100_DEFAULT_CLUSTER_SHAPE_MN,
        _SM100_DEFAULT_MMA_TILER_MN,
    )
    from .kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel as Persistent,
    )
    from .kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel as SplitK,
    )
    from .kernels.utils import (
        _CLUSTER_SHAPE_MN_CANDIDATES,
        _SM100_MMA_TILER_MN_CANDIDATES,
    )

    f8, sf = cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU
    tactics = {
        (_SM100_DEFAULT_MMA_TILER_MN, _SM100_DEFAULT_CLUSTER_SHAPE_MN, False, False, 1)
    }
    for tile, cluster, swap in itertools.product(
        _SM100_MMA_TILER_MN_CANDIDATES, _CLUSTER_SHAPE_MN_CANDIDATES, (False, True)
    ):
        if any(
            Persistent.can_implement(
                f8,
                sf,
                32,
                cutlass.BFloat16,
                tile,
                cluster,
                *((n, m) if swap else (m, n)),
                _K,
                1,
                "k",
                "k",
                "m" if swap else "n",
            )
            for m, n in itertools.product(_EXTENTS, _EXTENTS)
        ):
            tactics.update((tile, cluster, swap, pf, 1) for pf in (False, True))
    for m in _EXTENTS:
        if not SplitK.supports_m(m):
            continue
        tile = SplitK.mma_tiler_mn_for_m(m)
        tactics.add((tile, (1, 1), True, False, 1))  # warp split-K's fallback
        tactics.update(
            (tile, (1, 1), True, False, slices)
            for slices in SplitK.SUPPORTED_SPLIT_K_SLICES
            if SplitK.is_valid_tactic(m, _K, f8, slices)
        )
    return sorted(tactics)


@functools.cache
def _source_sha256() -> str:
    from ..jit._cute_dsl_source import _hash_source_files
    from .gemm_mm_fp4_cute_dsl import _blockscaled_mxfp8_gemm_cache_key_files

    return _hash_source_files(_blockscaled_mxfp8_gemm_cache_key_files())


def _configs(arch: str) -> dict:
    import torch

    from .gemm_mm_fp4_cute_dsl import (
        _mm_mxfp8_cache_key,
        _mxfp8_blockscaled_kernel_disk_name,
    )

    configs = {}
    for tile, cluster, swap, prefetch, slices in _tactics():
        # Large grids pick the CLC scheduler at launch; split-K never does.
        for clc in (False, True) if slices == 1 else (False,):
            key = _mm_mxfp8_cache_key(
                32, tile, cluster, swap, prefetch, True, torch.bfloat16, slices, clc
            )
            configs[_mxfp8_blockscaled_kernel_disk_name(key, 1, None)] = key
    return configs


def make_mm_mxfp8_spec(cache_key):
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from .gemm_mm_fp4_cute_dsl import _mxfp8_blockscaled_kernel_disk_name
    from .gemm_mm_mxfp8_precompile import make_mm_mxfp8_compile_fn

    return JitSpecCuteDsl(
        "mm_mxfp8",
        _mxfp8_blockscaled_kernel_disk_name(cache_key, 1, None),
        make_mm_mxfp8_compile_fn(cache_key),
        _source_sha256(),
    )


MM_MXFP8_CUTE_DSL_AOT_OPERATION = CuteDslAOTOperation(
    "mm_mxfp8", _ARCHS, _configs, make_mm_mxfp8_spec
)
