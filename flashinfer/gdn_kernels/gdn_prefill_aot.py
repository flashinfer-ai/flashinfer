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

"""jit-cache provider operation for the Blackwell chunked GDN prefill.

Ships the specializations vLLM's FlashInfer GDN prefill compiles while it
starts: bf16 inputs, int32 ``cu_seqlens`` and slots, an indexed state pool
with and without separate write rows and with and without prefix-cache
checkpoints (int64 checkpoint starts and slots), plus the packed fp32-state
call of its first warmup pass. Pools are keyed as vLLM allocates them:
contiguous ``[V, K]`` rows of every head, 32-byte aligned. Head counts are
the per-rank (key heads, value heads) of 16 key heads with 32, 48 or 64 value
heads (the Qwen3-Next / Qwen3.5 GDN layers) at tensor parallelism 1, 2, 4 and
8, for fp32 and bf16 state pools.
"""

import itertools

import torch

from ..jit.cute_dsl_aot import CuteDslAOTOperation

_MODULE = "gdn_blackwell_prefill"
# The SM100 kernel serves SM100, SM103 and SM110; SM107 has its own class.
_VARIANTS = {
    "sm100a": "sm100",
    "sm103a": "sm100",
    "sm107a": "sm107",
    "sm110a": "sm100",
}
_ARCHS = frozenset(_VARIANTS)
_MODEL_HEADS = ((16, 32), (16, 48), (16, 64))
_TP_SIZES = (1, 2, 4, 8)
_D = 128
_POOL_INNER_STRIDES = (_D * _D, _D, 1)


def _head_pairs() -> tuple:
    return tuple(
        sorted(
            {
                (hq // tp, hv // tp)
                for (hq, hv), tp in itertools.product(_MODEL_HEADS, _TP_SIZES)
            }
        )
    )


def blackwell_runtime_supported() -> bool:
    """``chunk_gated_delta_rule`` rejects SM10x/SM11x below CUDA 13, so the
    cu12 provider wheels ship no Blackwell GDN prefill kernels."""
    return int((torch.version.cuda or "0").split(".")[0]) >= 13


def _keys(arch: str):
    """``_get_compiled_cache`` keys of ``chunk_gated_delta_rule_sm100``."""
    variant = _VARIANTS[arch]
    target_key = (0, arch.replace("sm", "sm_", 1))
    # SM107 loads the initial state with 16-byte accesses (see the runtime).
    slot_align = (32, 16) if variant == "sm107" else (32, 32)
    for HQ, HV in _head_pairs():
        common = (variant, target_key, "torch.bfloat16")
        heads = (HQ, HV, HQ >= HV, True, True)
        # Packed fp32 state, no indices: the first warmup pass.
        yield (
            common
            + ("torch.float32",)
            + heads
            + (
                False,
                False,
                "torch.int32",
                "none",
                "none",
                None,
                None,
                1,
            )
        )
        for state, ckpt in itertools.product(
            ("torch.float32", "torch.bfloat16"), (False, True)
        ):
            pool = (
                common
                + (state,)
                + heads[:-1]
                + (True, ckpt, True)
                + (
                    "torch.int32",
                    "torch.int32",
                    "torch.int64" if ckpt else "none",
                    _POOL_INNER_STRIDES,
                    _POOL_INNER_STRIDES,
                    _D,
                )
            )
            # Read rows only (the context-parallel-eligible call), then
            # separate write rows.
            yield pool
            yield pool + (("torch.int32", "none", "none", None, slot_align),)
            if ckpt:
                yield pool + (
                    (
                        "torch.int32",
                        "torch.int64",
                        "none",
                        _POOL_INNER_STRIDES,
                        slot_align,
                    ),
                )


def _configs(arch: str) -> dict:
    from .blackwell.gdn_prefill import _prefill_kernel_name

    if not blackwell_runtime_supported():
        return {}
    return {_prefill_kernel_name(*key): key for key in _keys(arch)}


def make_gdn_prefill_spec(key):
    from ..jit._cute_dsl_source import _hash_source_files
    from ..jit.cute_dsl_core import JitSpecCuteDsl
    from .blackwell import gdn_prefill

    name, compile_fn = gdn_prefill._prefill_spec_args(key)
    return JitSpecCuteDsl(
        _MODULE,
        name,
        compile_fn,
        _hash_source_files(gdn_prefill._kernel_source_files()),
    )


GDN_PREFILL_AOT_OPERATIONS = (
    CuteDslAOTOperation(_MODULE, _ARCHS, _configs, make_gdn_prefill_spec),
)
