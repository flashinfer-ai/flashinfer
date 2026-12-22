# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Compile the cuDNN paged-prefill kernels of one model config ahead of the first request.

On SM100 / SM103, ``BatchPrefillWithPagedKVCacheWrapper(backend="auto")`` declares
one cuDNN graph per short-chunk class (a batch-one graph, then class graphs from
batch 2) and exact graphs for longer chunks. The kernels behind those graphs do not
depend on the live lengths, the KV bound or the batch inside a class, so one
representative step per class compiles every kernel the config can reach. With
cuDNN-FE's persistent compiled cache, a later process loads them from disk.
"""

from typing import Dict, Optional, Sequence, Tuple

import torch

from ..api_logging import flashinfer_api

# (batch, query tokens per request): batch one and the short-chunk classes at both
# query bounds, then fresh prompts at batch one and above.
_REPRESENTATIVE_STEPS: Tuple[Tuple[int, int], ...] = (
    (1, 64),
    (1, 128),
    (2, 64),
    (2, 128),
    (1, 2048),
    (2, 2048),
)


@flashinfer_api
def precompile_cudnn_paged_prefill(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    kv_layout: str = "HND",
    causal: bool = True,
    kv_len: int = 16384,
    steps: Sequence[Tuple[int, int]] = _REPRESENTATIVE_STEPS,
    device: Optional[torch.device] = None,
) -> Dict[Tuple[int, int], str]:
    """Plan and run one representative step per graph class; returns the backend each step used.

    Steps that the auto backend routes away from cuDNN compile nothing here. Call it
    once per worker, after the cuDNN compiled cache is configured, before serving.

    Parameters
    ----------
    num_qo_heads : int
        Query/output heads of the served model, as passed to ``plan``.
    num_kv_heads : int
        Key/value heads; must divide ``num_qo_heads``.
    head_dim : int
        Head dimension of Q, K and V.
    page_size : int
        Tokens per KV-cache page.
    dtype : torch.dtype
        Q and KV-cache dtype. Default ``torch.bfloat16``.
    kv_layout : str
        ``"HND"`` (default) or ``"NHD"``, as passed to the wrapper.
    causal : bool
        Whether the served attention is causal. Default ``True``.
    kv_len : int
        KV length that short-chunk steps read. Default ``16384``: where trtllm-gen
        also serves the plan, auto takes cuDNN for short chunks only over caches
        longer than 8K.
    steps : Sequence[Tuple[int, int]]
        ``(batch, query tokens per request)`` pairs to plan and run. The default
        covers batch one and the short-chunk classes, then fresh prompts.
    device : Optional[torch.device]
        Device to compile for. Default: the current CUDA device.

    Returns
    -------
    Dict[Tuple[int, int], str]
        The backend ``backend="auto"`` chose for each step.
    """
    import flashinfer

    device = (
        torch.device("cuda", torch.cuda.current_device()) if device is None else device
    )
    pages_per_request = -(-max(kv_len, max(q for _, q in steps)) // page_size)
    max_batch = max(b for b, _ in steps)
    shape = (
        (num_kv_heads, page_size) if kv_layout == "HND" else (page_size, num_kv_heads)
    )
    kv_cache = torch.zeros(
        max_batch * pages_per_request, 2, *shape, head_dim, dtype=dtype, device=device
    )
    workspace = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    used = {}
    for batch, q_len in steps:
        # Short chunks read a long cache; longer chunks are fresh prompts.
        kv = kv_len if q_len <= 128 else q_len
        pages = -(-kv // page_size)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace, kv_layout, backend="auto"
        )
        wrapper.plan(
            torch.arange(batch + 1, dtype=torch.int32) * q_len,
            torch.arange(batch + 1, dtype=torch.int32) * pages,
            torch.arange(batch * pages, dtype=torch.int32, device=device),
            torch.full((batch,), kv - (pages - 1) * page_size, dtype=torch.int32),
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=causal,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        q = torch.zeros(
            batch * q_len, num_qo_heads, head_dim, dtype=dtype, device=device
        )
        wrapper.run(q, kv_cache)
        used[(batch, q_len)] = wrapper._backend
    torch.cuda.synchronize(device)
    return used
