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
# query bounds, chunks of a long prompt that a mixed batch carries over a long
# cache, then fresh prompts at batch one and above.
_REPRESENTATIVE_STEPS: Tuple[Tuple[int, int], ...] = (
    (1, 64),
    (1, 128),
    (2, 64),
    (2, 128),
    (2, 512),
    (4, 512),
    (4, 1024),
    (1, 2048),
    (2, 2048),
)

# Query tokens per request up to which a representative step reads a long cache.
_CHUNK_OVER_CACHE = 1024

# (batch, tokens per request) of fresh ragged prompts: short and long rows at batch one and above.
_RAGGED_STEPS: Tuple[Tuple[int, int], ...] = ((1, 128), (2, 128), (1, 2048), (4, 2048))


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
    backend: str = "auto",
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
        covers batch one, the short-chunk classes and chunks of up to 1024
        tokens over a ``kv_len`` cache, then fresh prompts.
    device : Optional[torch.device]
        Device to compile for. Default: the current CUDA device.
    backend : str
        Wrapper backend to plan with. Default ``"auto"`` compiles what auto
        routes to cuDNN; ``"cudnn"`` compiles every step on cuDNN.

    Returns
    -------
    Dict[Tuple[int, int], str]
        The backend the wrapper used for each step.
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
        # Chunks read a long cache; longer steps are fresh prompts.
        kv = kv_len if q_len <= _CHUNK_OVER_CACHE else q_len
        pages = -(-kv // page_size)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace, kv_layout, backend=backend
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


@flashinfer_api
def precompile_cudnn_ragged_prefill(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    causal: bool = True,
    steps: Sequence[Tuple[int, int]] = _RAGGED_STEPS,
    device: Optional[torch.device] = None,
    backend: str = "auto",
) -> Dict[Tuple[int, int], str]:
    """Plan and run one ragged (contiguous KV) prefill per step; returns the backend each step used.

    The ragged counterpart of :func:`precompile_cudnn_paged_prefill`: steps that the
    auto backend routes away from cuDNN compile nothing here.

    Parameters
    ----------
    num_qo_heads : int
        Query/output heads of the served model, as passed to ``plan``.
    num_kv_heads : int
        Key/value heads; must divide ``num_qo_heads``.
    head_dim : int
        Head dimension of Q, K and V.
    dtype : torch.dtype
        Q, K and V dtype. Default ``torch.bfloat16``.
    causal : bool
        Whether the served attention is causal. Default ``True``.
    steps : Sequence[Tuple[int, int]]
        ``(batch, tokens per request)`` pairs to plan and run; each request's
        query and key lengths are equal.
    device : Optional[torch.device]
        Device to compile for. Default: the current CUDA device.
    backend : str
        Wrapper backend to plan with. Default ``"auto"`` compiles what auto
        routes to cuDNN; ``"cudnn"`` compiles every step on cuDNN.

    Returns
    -------
    Dict[Tuple[int, int], str]
        The backend the wrapper used for each step.
    """
    import flashinfer

    device = (
        torch.device("cuda", torch.cuda.current_device()) if device is None else device
    )
    workspace = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    used = {}
    for batch, length in steps:
        indptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * length
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            workspace, "NHD", backend=backend
        )
        wrapper.plan(
            indptr,
            indptr,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            causal=causal,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        q = torch.zeros(
            batch * length, num_qo_heads, head_dim, dtype=dtype, device=device
        )
        kv = torch.zeros(
            batch * length, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        wrapper.run(q, kv, kv)
        used[(batch, length)] = wrapper._backend
    torch.cuda.synchronize(device)
    return used


def _pow2_up_to(lo: int, hi: int) -> Tuple[int, ...]:
    values, v = [], lo
    while v <= hi:
        values.append(v)
        v *= 2
    return tuple(values)


@flashinfer_api
def precompile_cudnn_batch_invariant(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    max_batch: int = 256,
    max_kv_len: int = 32768,
    max_prefill_len: int = 8192,
    max_prefill_tokens: int = 32768,
    device: Optional[torch.device] = None,
) -> int:
    """Compile the cuDNN kernels the ``batch_invariant=True`` wrappers can reach for one model config.

    The batch-invariant cuDNN class builds one graph per power-of-two bucket: batch and
    page span for decode, batch, query length and KV span for paged prefill, batch and
    query length for ragged prefill. Equal query lengths (dense) and different ones (THD)
    are separate graphs. The kernels depend on the bucket, not on the live lengths inside
    it, so one causal step per bucket and layout up to the given bounds compiles every
    kernel the config reaches. With cuDNN-FE's persistent compiled cache, a later process
    loads them from disk. Requests share one set of KV pages, so memory stays at
    ``max_kv_len`` tokens of KV.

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
        Q and KV dtype. Default ``torch.bfloat16``.
    max_batch : int
        Largest batch bucket. Default ``256``.
    max_kv_len : int
        Longest KV span bucket, in tokens. Default ``32768``.
    max_prefill_len : int
        Longest prefill query bucket, in tokens per request. Default ``8192``.
    max_prefill_tokens : int
        Largest prefill step, in query tokens over the batch. Default ``32768``.
    device : Optional[torch.device]
        Device to compile for. Default: the current CUDA device.

    Returns
    -------
    int
        The number of steps planned and run.
    """
    import flashinfer

    device = (
        torch.device("cuda", torch.cuda.current_device()) if device is None else device
    )
    pages = -(-max_kv_len // page_size)
    kv_cache = torch.zeros(
        pages, 2, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
    )
    workspace = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    batches = _pow2_up_to(1, max_batch)
    spans = _pow2_up_to(page_size, max_kv_len)

    def paged(batch, kv):
        n = -(-kv // page_size)
        indptr = torch.arange(batch + 1, dtype=torch.int32) * n
        indices = torch.arange(n, dtype=torch.int32, device=device).repeat(batch)
        last = torch.full((batch,), kv - (n - 1) * page_size, dtype=torch.int32)
        return indptr, indices, last

    steps = 0
    for batch in batches:
        for kv in spans:
            wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                workspace, "NHD", batch_invariant=True
            )
            wrapper.plan(
                *paged(batch, kv),
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                q_data_type=dtype,
                kv_data_type=dtype,
            )
            q = torch.zeros(batch, num_qo_heads, head_dim, dtype=dtype, device=device)
            wrapper.run(q, kv_cache)
            steps += 1
    prefill = [
        (batch, q_len)
        for q_len in _pow2_up_to(1, max_prefill_len)
        for batch in batches
        if batch * q_len <= max_prefill_tokens
    ]
    for batch, q_len in prefill:
        # Equal query lengths run dense-Q; different ones run the THD layout, a separate graph and kernel set.
        forms = [[q_len] * batch]
        if batch > 1 and q_len > 1:
            forms.append([q_len] + [q_len // 2] * (batch - 1))
        for lens in forms:
            qo_indptr = torch.tensor([0, *lens], dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            tokens = int(qo_indptr[-1])
            q = torch.zeros(tokens, num_qo_heads, head_dim, dtype=dtype, device=device)
            for kv in (s for s in spans if s >= q_len):
                wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    workspace, "NHD", batch_invariant=True
                )
                wrapper.plan(
                    qo_indptr,
                    *paged(batch, kv),
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    page_size,
                    causal=True,
                    q_data_type=dtype,
                    kv_data_type=dtype,
                )
                wrapper.run(q, kv_cache)
                steps += 1
            k = torch.zeros(tokens, num_kv_heads, head_dim, dtype=dtype, device=device)
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                workspace, "NHD", batch_invariant=True
            )
            wrapper.plan(
                qo_indptr.to(device),
                qo_indptr.to(device),
                num_qo_heads,
                num_kv_heads,
                head_dim,
                causal=True,
                q_data_type=dtype,
                kv_data_type=dtype,
            )
            wrapper.run(q, k, k)
            steps += 1
    torch.cuda.synchronize(device)
    return steps
