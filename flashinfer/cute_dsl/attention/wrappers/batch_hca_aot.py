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

"""jit-cache provider operation for the CuTe-DSL DeepSeek-V4 HCA decode.

The query length and batch are runtime values; the kernel bakes the compressed
page size, the workspace presence and the 2-CTA cluster occupancy. Shipped: the
default path (causal, non-persistent) for every compressed page size the kernel
accepts, on 148-SM parts. Other SKUs and the persistent variant JIT once and
then load from the disk cache.
"""

import itertools

from ....jit.cute_dsl_aot import CuteDslAOTOperation

# arch -> (compute capability, max_active_clusters for a 2-CTA cluster)
_TARGETS = {"sm100a": ((10, 0), 74), "sm103a": ((10, 3), 74)}
# Divisors of the 128-wide QK tile above 1.
_PAGE_SIZES = (2, 4, 8, 16, 32, 64, 128)


def _configs(arch: str) -> dict:
    configs = {}
    for page_size, workspace_is_empty in itertools.product(_PAGE_SIZES, (False, True)):
        config = (arch, page_size, workspace_is_empty)
        configs[_spec_args(config)[0]] = config
    return configs


def _spec_args(config):
    from .batch_hca import _hca_kernel_spec_args

    arch, page_size, workspace_is_empty = config
    compute_capability, max_active_clusters = _TARGETS[arch]
    return _hca_kernel_spec_args(
        page_size,
        True,
        False,
        workspace_is_empty,
        compute_capability,
        max_active_clusters,
    )


def make_hca_spec(config):
    from ....jit._cute_dsl_source import _hash_source_files
    from ....jit.cute_dsl_core import JitSpecCuteDsl
    from . import batch_hca as m

    name, compile_fn = _spec_args(config)
    return JitSpecCuteDsl(
        m._CUTE_DSL_MODULE,
        name,
        compile_fn,
        _hash_source_files(m._kernel_source_files()),
    )


HCA_DECODE_AOT_OPERATIONS = (
    CuteDslAOTOperation(
        "cute_dsl_hca_decode", frozenset(_TARGETS), _configs, make_hca_spec
    ),
)
