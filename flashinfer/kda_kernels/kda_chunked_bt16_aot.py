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

"""jit-cache provider operation for the CuTe-DSL KDA chunked prefill.

All shapes are symbolic, so the kernels are keyed only by flags. Shipped: the
state layouts of ``recurrent_kda(backend="cute-dsl")`` and
``RecurrentKDAPrefillWrapper`` (pooled state with indices, plain in/out state,
no state), with and without prefix-cache checkpoints, both state dtypes and
both beta layouts, for the default route. The gate lower bound is a runtime
argument, so one kernel serves every bound. Prebuilt kernels target the default
32-byte-aligned 256-bit state I/O path; the 16-byte-aligned fallback variant is
JIT-only.
"""

import itertools

from ..jit.cute_dsl_aot import CuteDslAOTOperation

_ARCHS = frozenset({"sm100a", "sm103a"})
# (has_state_in, has_state_out, has_state_indices)
_STATE_LAYOUTS = (
    (True, True, True),
    (True, True, False),
    (False, True, False),
    (False, False, False),
)
# (has_state_ckpt, has_checkpoint_state_indices)
_CHECKPOINTS = ((False, False), (True, False), (True, True))


def _configs(arch: str) -> dict:
    from .kda_chunked_bt16 import _unified_kernel_name

    import cutlass

    configs = {}
    for state_dtype, (s_in, s_out, s_idx), (
        ckpt,
        ckpt_idx,
    ), strided in itertools.product(
        ("Float32", "BFloat16"),
        _STATE_LAYOUTS,
        _CHECKPOINTS,
        (False, True),
    ):
        config = (state_dtype, s_in, s_out, ckpt, s_idx, ckpt_idx, strided)
        name = _unified_kernel_name(
            cutlass.BFloat16,
            getattr(cutlass, state_dtype),
            cutlass.BFloat16,
            True,
            s_in,
            s_out,
            ckpt,
            s_idx,
            ckpt_idx,
            None,
            strided,
        )
        configs[name] = config
    return configs


def make_kda_spec(config):
    import os

    import cutlass

    from ..jit._cute_dsl_source import _hash_source_files
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from . import kda_chunked_bt16

    state_dtype, s_in, s_out, ckpt, s_idx, ckpt_idx, strided = config
    name, compile_fn = kda_chunked_bt16._unified_spec_args(
        cutlass.BFloat16,
        getattr(cutlass, state_dtype),
        cutlass.BFloat16,
        True,
        s_in,
        s_out,
        ckpt,
        s_idx,
        ckpt_idx,
        None,
        strided,
    )
    return JitSpecCuteDsl(
        "kda_chunked_bt16",
        name,
        compile_fn,
        _hash_source_files((os.path.realpath(kda_chunked_bt16.__file__),)),
    )


KDA_CHUNKED_AOT_OPERATIONS = (
    CuteDslAOTOperation("kda_chunked_bt16", _ARCHS, _configs, make_kda_spec),
)
