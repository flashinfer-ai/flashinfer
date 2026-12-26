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

"""jit-cache provider operation for the fp32-state GDN MTP verify kernel.

Ships the SM90 forms that speculative-decoding verify reaches through
``gated_delta_rule_mtp`` on a contiguous fp32 state pool: K = V = 128,
``scale=None`` (1/sqrt(K)), ``use_qk_l2norm=True``,
``disable_state_update=True``, bf16 q/k/v/a/b/output, fp32 ``A_log``, bf16
``dt_bias``, int32 indices, and an intermediate-state cache of T steps.
Per (H, HV, T), the forms are the variant/tile choices the dispatcher makes
for B = 1..256. The strided 4-D pool and the ReplaySSM paths are not shipped.
"""

from ..jit.cute_dsl_core import JitSpecCuteDsl
from ..jit.cute_dsl_aot import CuteDslAOTOperation

_ARCHS = frozenset({"sm90a"})
_HEAD_DIM = 128
# (H, HV) per attention-TP rank: Qwen3-Next (16, 32) and Qwen3.5 (16, 64)
# at TP 1, 2, 4 and 8.
_HEADS = ((16, 32), (8, 16), (4, 8), (2, 4), (16, 64), (8, 32), (4, 16), (2, 8))
_DRAFT_TOKENS = (2, 3, 4)
_MAX_BATCH = 256


def _layout_key() -> tuple:
    """The runtime's dtype key for contiguous operands, from meta tensors."""
    import torch

    from .gdn_decode_mtp import _mtp_dtype_key

    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    B, T, H, HV, D = 2, 2, 2, 4, _HEAD_DIM
    indices = meta(B, dtype=torch.int32)
    return _mtp_dtype_key(
        meta(HV, dtype=torch.float32),
        meta(B, T, HV),
        meta(HV),
        meta(B, T, H, D),
        meta(B, T, H, D),
        meta(B, T, HV, D),
        meta(B, T, HV),
        meta(B, T, HV, D),
        indices,
        indices,
    )


def _cache_key(arch: str, T: int, H: int, HV: int, tile_v, vec_size, ilp, smem_v):
    target_key = (0, arch.replace("sm", "sm_", 1))
    return (
        target_key,
        T,
        H,
        HV,
        _HEAD_DIM,
        _HEAD_DIM,
        T,  # cache_steps
        True,  # disable_state_update
        False,  # use_pool_indexing
        None,  # pool_strides_key
        _HEAD_DIM**-0.5,
        True,  # use_qk_l2norm
        tile_v,
        vec_size,
        _layout_key(),
        ilp,
        smem_v,
        int(arch.removeprefix("sm")[:-2]) >= 10,  # use_packed_fma: major >= 10
        False,  # per_token_pool_scatter
        False,  # cache_replayssm
    )


def _configs(arch: str) -> dict:
    from .gdn_decode_mtp import (
        _fake_args_supported,
        _mtp_kernel_name,
        _mtp_variant,
        get_mtp_config,
    )

    configs = {}
    for H, HV in _HEADS:
        for T in _DRAFT_TOKENS:
            for B in range(1, _MAX_BATCH + 1):
                config = (
                    _mtp_variant(B, HV),
                    arch,
                    T,
                    H,
                    HV,
                    *get_mtp_config(B, T, HV, _HEAD_DIM, disable_state_update=True),
                )
                key = _cache_key(*config[1:])
                assert _fake_args_supported(key)
                configs[_mtp_kernel_name(config[0], *key)] = config
    return configs


def make_gdn_mtp_spec(config) -> JitSpecCuteDsl:
    from ..jit._cute_dsl_source import _hash_source_files
    from .gdn_decode_mtp import _CUTE_DSL_MODULE, _SOURCE_FILES, _mtp_kernel_spec_args

    variant, *rest = config
    name, compile_fn = _mtp_kernel_spec_args(variant, _cache_key(*rest))
    return JitSpecCuteDsl(
        _CUTE_DSL_MODULE, name, compile_fn, _hash_source_files(_SOURCE_FILES)
    )


GDN_MTP_AOT_OPERATIONS = (
    CuteDslAOTOperation("gdn_decode_mtp", _ARCHS, _configs, make_gdn_mtp_spec),
)
