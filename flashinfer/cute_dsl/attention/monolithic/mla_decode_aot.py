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

"""jit-cache provider operation for the CuTe-DSL monolithic MLA decode.

The kernel bakes heads, query length, the reducer shape picked from the batch
and the SM count, so only the default path of listed models ships:
``trtllm_batch_decode_with_kv_cache_mla`` with BF16 KV, page 64, uniform query
length, ``is_var_seq=True``, PDL and heuristic splits, on 148-SM parts. The
reducer shapes are those the launch path picks for batch 1..512 and every
``max_seq_len`` up to the model context. Anything else JITs once and then loads
from the disk cache.
"""

import functools
import os

from ....jit.cute_dsl_aot import CuteDslAOTOperation

# arch -> (SM count, max active 2-CTA clusters) of the 148-SM parts.
_TARGETS = {"sm100a": (148, 74), "sm103a": (148, 74)}
_PAGE_SIZE = 64
_KV_LORA_RANK = 512
_QK_ROPE_HEAD_DIM = 64
_MAX_BATCH = 512
# (heads per rank, query lengths, context tokens): tensor-parallel 8 and
# data-parallel attention heads; decode plus the MTP / draft verify length.
_MODELS = {
    "deepseek_v3": ((16, 128), (1, 2, 4), 163840),
    "kimi_k2": ((8, 64), (1, 2, 4), 262144),
    "kimi_k3": ((12, 96), (1, 8), 262144),
}


@functools.cache
def _split_counts(occupancy: int, k_tiles_max: int, num_sms: int) -> frozenset:
    """Split counts the heuristic picks for ``occupancy`` q tiles over every
    ``max_seq_len`` up to ``k_tiles_max`` KV tiles; batch, heads and q_len enter
    only through the occupancy."""
    from . import mla_decode as m

    split_fn = m._get_split_kv_and_workspace_size.__wrapped__
    return frozenset(
        split_fn(
            occupancy,
            1,
            128,
            _KV_LORA_RANK,
            num_sms,
            k_tiles * 128,
            occupancy_q_tiles=occupancy,
        )[0]
        for k_tiles in range(1, k_tiles_max + 1)
    )


@functools.cache
def _reducer_keys(num_sms: int) -> tuple:
    """(heads, q_len, reducer_d_tiles, reducer_max_splits, ws_zero) reached."""
    from . import mla_decode as m

    keys = set()
    for heads_list, q_lens, context in _MODELS.values():
        for heads in heads_list:
            for q_len in q_lens:
                _, num_q_tiles, _ = m.compute_q_tile_layout(heads, q_len)
                for batch in range(1, _MAX_BATCH + 1):
                    for split_kv in _split_counts(
                        batch * num_q_tiles, context // 128, num_sms
                    ):
                        # The workspace is empty exactly when there is one split.
                        ws_zero = split_kv == 1
                        d_tiles = (
                            1
                            if ws_zero
                            else m._get_reducer_d_tiles(
                                batch, q_len, heads, num_sms, split_kv
                            )
                        )
                        keys.add(
                            (
                                heads,
                                q_len,
                                d_tiles,
                                m._get_reducer_max_splits.__wrapped__(split_kv),
                                ws_zero,
                            )
                        )
    return tuple(sorted(keys))


def make_mla_mono_spec(config):
    import torch

    from ....jit._cute_dsl_source import _hash_source_files
    from ....jit.cute_dsl_core import JitSpecCuteDsl
    from . import mla_decode as m

    arch, (heads, q_len, d_tiles, max_splits, ws_zero) = config
    previous = os.environ.get("CUTE_DSL_ARCH")
    os.environ["CUTE_DSL_ARCH"] = arch.replace("sm", "sm_", 1)
    try:
        name, compile_fn = m._mla_kernel_spec_args(
            arch=arch.replace("sm", "sm_", 1),
            torch_dtype=torch.bfloat16,
            torch_out_dtype=torch.bfloat16,
            page_size=_PAGE_SIZE,
            kv_lora_rank=_KV_LORA_RANK,
            qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
            num_heads=heads,
            seq_len_q=q_len,
            is_persistent=False,
            is_var_seq=True,
            is_var_q=False,
            is_var_split_kv=False,
            reducer_d_tiles=d_tiles,
            reducer_max_splits=max_splits,
            skip_correction_threshold=0.0,
            is_workspace_size_zero=ws_zero,
            enable_pdl=True,
            enable_dcp=False,
            cp_world=1,
            max_active_clusters=_TARGETS[arch][1],
        )
        return JitSpecCuteDsl(
            m._CUTE_DSL_MODULE,
            name,
            compile_fn,
            _hash_source_files(m._kernel_source_files()),
        )
    finally:
        if previous is None:
            os.environ.pop("CUTE_DSL_ARCH", None)
        else:
            os.environ["CUTE_DSL_ARCH"] = previous


def _configs(arch: str) -> dict:
    configs = {}
    for key in _reducer_keys(_TARGETS[arch][0]):
        config = (arch, key)
        configs[make_mla_mono_spec(config).kernel_name] = config
    return configs


MLA_MONO_AOT_OPERATIONS = (
    CuteDslAOTOperation(
        "cute_dsl_mla_decode_monolithic",
        frozenset(_TARGETS),
        _configs,
        make_mla_mono_spec,
    ),
)
