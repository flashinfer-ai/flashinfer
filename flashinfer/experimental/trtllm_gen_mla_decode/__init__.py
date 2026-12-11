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

# Prepared, launch-only TRTLLM-GEN dense MLA decode. The public entry point is
# ``flashinfer.mla.prepare_trtllm_batch_decode_with_kv_cache_mla``; launches go
# through the stable TRTLLM-GEN MLA backend's native execution.

import math
from typing import Optional

import torch

from flashinfer.mla._batch_mla._backends.trtllm_gen_backend import (
    _SUPPORTED_MLA_DIMENSIONS,
    _BatchMLAPagedAttentionTrtllmGenBackend,
    _trtllm_gen_mla_incompatibility_reason,
    get_trtllm_gen_fmha_module,
)
from flashinfer.mla._utils import (
    _check_mla_dense_page_table_shape,
    _normalize_mla_kv_cache,
)
from flashinfer.utils import (
    _resolve_trtllm_gen_multi_ctas_kv_counter_buffer,
    device_support_pdl,
    get_compute_capability,
    get_device_sm_count,
)


class TrtllmGenMLADecodeRunner:
    """Launches dense TRTLLM-GEN MLA decode for one validated configuration.

    See :func:`flashinfer.mla.prepare_trtllm_batch_decode_with_kv_cache_mla`.
    """

    def __init__(
        self,
        workspace_buffer: torch.Tensor,
        *,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        page_size: int,
        max_batch_size: int,
        dtype: torch.dtype,
        bmm1_scale: float,
        bmm2_scale: float,
        enable_pdl: Optional[bool],
        multi_ctas_kv_counter_buffer: Optional[torch.Tensor],
    ) -> None:
        device = workspace_buffer.device
        if device.type != "cuda":
            raise ValueError("workspace_buffer must be a CUDA tensor")
        cc = get_compute_capability(device)
        if cc not in ((10, 0), (10, 3), (10, 7)):
            raise ValueError(
                f"TRTLLM-GEN MLA decode requires SM100/SM103/SM107, got SM{cc[0]}{cc[1]}"
            )
        if (kv_lora_rank, qk_rope_head_dim) not in _SUPPORTED_MLA_DIMENSIONS:
            raise ValueError(
                "Unsupported MLA dimensions (kv_lora_rank, qk_rope_head_dim) = "
                f"({kv_lora_rank}, {qk_rope_head_dim}); supported: "
                f"{sorted(_SUPPORTED_MLA_DIMENSIONS)}"
            )
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(f"dtype must be bfloat16 or float8_e4m3fn, got {dtype}")
        if reason := _trtllm_gen_mla_incompatibility_reason(num_heads, page_size):
            raise ValueError(reason)
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        for name, scale in (("bmm1_scale", bmm1_scale), ("bmm2_scale", bmm2_scale)):
            if not isinstance(scale, (int, float)) or not math.isfinite(scale):
                raise TypeError(f"{name} must be a finite Python float, got {scale!r}")

        sm_count = get_device_sm_count(device)
        self._counter_buffer = _resolve_trtllm_gen_multi_ctas_kv_counter_buffer(
            multi_ctas_kv_counter_buffer, max_batch_size, num_heads, sm_count, device
        )
        self._backend = _BatchMLAPagedAttentionTrtllmGenBackend(workspace_buffer)
        # The KV length bound is a per-launch argument of ``_execute``.
        self._backend._initialize_execution(
            native_run=get_trtllm_gen_fmha_module().trtllm_paged_attention_decode,
            sm_count=sm_count,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            page_size=page_size,
            max_seq_len=0,
            bmm1_scale=float(bmm1_scale),
            bmm2_scale=float(bmm2_scale),
            enable_pdl=device_support_pdl(device) if enable_pdl is None else enable_pdl,
        )
        head_dim = kv_lora_rank + qk_rope_head_dim
        self._query_tail = (num_heads, head_dim)
        self._page_size = page_size
        self._page_shape = (1, page_size, head_dim)
        self._kv_lora_rank = kv_lora_rank
        self._max_batch_size = max_batch_size
        self._dtype = dtype
        self._device = device

    def __call__(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            query.ndim != 4
            or query.shape[2:] != self._query_tail
            or query.dtype != self._dtype
        ):
            raise ValueError(
                f"query must be {self._dtype} [batch, q_len, *{self._query_tail}], "
                f"got {query.dtype} {tuple(query.shape)}"
            )
        kv_cache = _normalize_mla_kv_cache(kv_cache)
        if (
            kv_cache.shape[1:] != self._page_shape
            or kv_cache.dtype != self._dtype
            or kv_cache.stride(-1) != 1
        ):
            raise ValueError(
                f"kv_cache must be {self._dtype} [num_pages, *{self._page_shape}] "
                f"with unit stride in the last dimension, got {kv_cache.dtype} "
                f"{tuple(kv_cache.shape)} with strides {kv_cache.stride()}"
            )
        if block_tables.dtype != torch.int32 or seq_lens.dtype != torch.int32:
            raise ValueError("block_tables and seq_lens must be int32")
        for tensor in (query, kv_cache, block_tables, seq_lens):
            if tensor.device != self._device:
                raise ValueError(
                    f"inputs must be on {self._device}, got {tensor.device}"
                )
        # The kernel reads packed metadata, and the query flatten must be a view.
        for tensor in (query, block_tables, seq_lens):
            if not tensor.is_contiguous():
                raise ValueError("query, block_tables and seq_lens must be contiguous")
        batch_size, q_len = query.shape[:2]
        # Native kernel selection divides by these.
        if batch_size == 0 or q_len == 0 or max_seq_len <= 0:
            raise ValueError(
                "batch size, q_len and max_seq_len must be positive, got "
                f"{batch_size}, {q_len} and {max_seq_len}"
            )
        if batch_size > self._max_batch_size:
            raise ValueError(
                f"batch size {batch_size} exceeds max_batch_size {self._max_batch_size}"
            )
        _check_mla_dense_page_table_shape(
            block_tables,
            batch_size,
            self._page_size,
            uses_shared_paged_kv_idx=True,
            require_aligned_block_table=False,
        )
        if seq_lens.shape != (batch_size,):
            raise ValueError(
                f"seq_lens must have shape ({batch_size},), got {tuple(seq_lens.shape)}"
            )
        out_shape = query.shape[:-1] + (self._kv_lora_rank,)
        if out is None:
            out = torch.empty(out_shape, dtype=torch.bfloat16, device=self._device)
        elif (
            out.shape != out_shape
            or out.dtype != torch.bfloat16
            or out.device != self._device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous bfloat16 {tuple(out_shape)} on "
                f"{self._device}, got {out.dtype} {tuple(out.shape)} on {out.device}"
            )
        backend = self._backend
        backend._execute(
            query=query.flatten(0, 1),
            kv_cache=kv_cache,
            out=out,
            block_tables=block_tables,
            seq_lens=seq_lens,
            batch_size=batch_size,
            max_q_len=q_len,
            max_seq_len=max_seq_len,
            counter_buffer=self._counter_buffer,
            bmm1_scale=backend._bmm1_scale,
            bmm2_scale=backend._bmm2_scale,
            sinks=None,
            cum_seq_lens_q=None,
            skip_softmax_threshold_scale_factor=None,
            lse=None,
            lse_base_e=False,
        )
        return out
