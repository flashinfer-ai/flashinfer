# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
import torch

from ..api_logging import flashinfer_api
from ..trace.templates.mixed_kv import paged_mixed_kv_trace


@flashinfer_api(trace=paged_mixed_kv_trace)
def paged_fp8_k_nvfp4_v_fmha(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_block_scales: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    qo_indptr: torch.Tensor,
    *,
    max_q_len: int,
    out: torch.Tensor,
    qk_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """Compute causal paged attention with FP8 keys and NVFP4 values on SM100a/103a.

    Parameters
    ----------
    q : torch.Tensor
        E4M3 queries [total_query_tokens, num_q_heads, head_dim].
    k : torch.Tensor
        E4M3 keys [num_pages, num_kv_heads, page_size, head_dim]. Head counts
        are local to this device; num_q_heads must be divisible by num_kv_heads.
    v : torch.Tensor
        Packed E2M1 values, uint8, with the same first three axes as K and
        head_dim/2 bytes per token per head. Low nibble is the even channel.
    v_block_scales : torch.Tensor
        E4M3 V scales with head_dim/16 bytes per token per head, in the
        NVFP4 cache writer's four-token interleaved scale layout.
    block_table : torch.Tensor
        Device int32 [batch, max_pages_per_sequence] physical page indices.
        Each live entry must index an allocated page; padding is ignored.
    seq_lens : torch.Tensor
        Device int32 [batch] valid KV lengths, including this call's queries.
    qo_indptr : torch.Tensor
        Device int32 [batch + 1] cumulative query offsets starting at zero.
        Queries are the final query-length positions of each sequence.
    max_q_len : int
        Host upper bound on the longest query segment. Device metadata is not
        synchronized to validate its contents, including this bound.
    out : torch.Tensor
        Caller-owned BF16 output with the same shape as q.
    qk_scale : float
        Softmax scale multiplied by the global Q and K scales.
    v_scale : float
        Global V scale in addition to the per-block scales.

    Returns
    -------
    torch.Tensor
        The supplied out tensor, filled in place.

    Notes
    -----
    Requires CUDA 13.4+ ptxas, head_dim 128 or 256, and a page size divisible
    by four. HND logical views may have padded page strides; all tensor
    innermost strides must be one and packed V must be uint16-aligned.
    No expanded global V cache, TRTLLM cubins, or host reads of device metadata.
    On SM103a, the H128/P64 HND decoder can bulk-copy packed V and scales
    into shared memory before FP8 MMA (CuTe DSL with CUDA 13 support).
    This schedule is limited to 8-64 requests, 33-1024 page-table columns,
    and 8/2 or 32/8 query/KV heads. The 8/1 schedule covers 1-64
    requests and 33-168 page-table columns. Eight query heads per KV head
    with 1, 2, 4 or 8 KV heads per rank can also use bulk decode at 1-64
    requests and 160-256 columns, or up to 512 requests at 256 columns.
    Ragged Q/O packing and optional FP32
    split reduction use graph-capturable scratch. Other shapes keep the
    Triton implementations. On SM103a, P64/H256 decode also splits the KV
    scan for 4/1, 8/1 or 16/2 rank-local heads, up to 32 requests and
    33-512 page-table columns, with at most one query slot per request.
    For 8-32 requests with contiguous head pages this uses the bulk decoder:
    it reads the packed V page once for both 128-channel FP8 MMA tiles.
    Those H256 head geometries also support 513-4096 page-table columns at
    1-32 requests. For 3/1, 6/1, 12/2 or 24/4 rank-local heads, the bulk
    decoder covers 160-4096 columns and 1-32 requests. Interleaved multi-head
    pages do not use bulk transfers.
    The split decoder uses
    `4 * tokens * Hq * splits * (D + 2)` bytes for FP32 partials.

    Examples
    --------
    A single page with all V elements equal to one (E2M1 code 2 in both
    nibbles, unit block and tensor scales) produces ones for every query::

        import torch
        from flashinfer.attention.mixed_kv import paged_fp8_k_nvfp4_v_fmha

        device = "cuda"
        fp8 = torch.float8_e4m3fn
        q = torch.zeros((2, 4, 128), device=device, dtype=fp8)
        k = torch.zeros((1, 1, 64, 128), device=device, dtype=fp8)
        v = torch.full((1, 1, 64, 64), 0x22, device=device, dtype=torch.uint8)
        sf = torch.ones((1, 1, 64, 8), device=device, dtype=fp8)
        table = torch.tensor([[0]], device=device, dtype=torch.int32)
        lens = torch.tensor([2], device=device, dtype=torch.int32)
        ptr = torch.tensor([0, 2], device=device, dtype=torch.int32)
        out = torch.empty_like(q, dtype=torch.bfloat16)
        paged_fp8_k_nvfp4_v_fmha(q, k, v, sf, table, lens, ptr, max_q_len=2,
                                 out=out, qk_scale=128**-0.5, v_scale=1.0)
        torch.testing.assert_close(out, torch.ones_like(out))
    """
    from .kernels.mixed_kv_fmha import run

    return run(
        q,
        k,
        v,
        v_block_scales,
        block_table,
        seq_lens,
        qo_indptr,
        max_q_len,
        out,
        qk_scale,
        v_scale,
    )
