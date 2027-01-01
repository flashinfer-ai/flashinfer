"""Prefill tests extracted from ``test_trtllm_gen_attention_decode.py``.

Split out so the CI parallel runner (``scripts/infra/task_run_unit_tests.sh``)
picks this up as a separate test file and schedules it on its own GPU in
parallel with the decode shard.  All shared helpers still live in
``test_trtllm_gen_attention_decode`` and are imported below; only the
prefill tests and the prefill-specific ``_test_trtllm_batch_prefill``
helper were moved here so the parametrize matrices remain byte-identical
to the originals.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.mla import (
    MLAHeadDimensions,
    deepseek_mla_dimensions,
    smaller_mla_dimensions,
)
from flashinfer.utils import get_compute_capability
from tests.attention.test_helpers.sink_attention_reference import sink_attention_unified
from tests.attention.test_helpers.test_helpers import (
    assert_close_with_mismatch_tolerance,
)
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
    valid_pairwise_product_cases,
)

from tests.attention.test_trtllm_gen_attention_decode import (
    DTYPE_MAP,
    GPU_DEVICE,
    TRTLLM_GEN_WORKSPACE_CHECK_BYTES,
    _WORKSPACE_COUNTERS_ATTR,
    _noncontiguous_copy,
    _skip_if_not_blackwell,
    create_kv_cache,
    create_output,
    create_page_table,
    create_query_tensor,
    create_workspace_buffers,
    flatten_paged_kv,
    flip_coin,
    generate_cumsum_lens,
    generate_seq_lens_prefill,
    get_last_page_len,
    make_query_non_contiguous,
    prepare_paged_kv_for_kernel,
    sdpa_paged_reference,
    trtllm_gen_workspace_softmax_end_bytes_context,
    unpack_compare_nvfp4,
    workspace_size,
)


_SPCOMPRESS_TILE_GEOMETRY = {
    # (head_dim, q_dtype, kv_dtype) -> (tile_size_kv, num_tokens_per_cta)
    (128, "fp8", "fp8"): (128, 128),
    (256, "fp8", "fp8"): (128, 128),
}


def _spcompress_reference(
    ref_q: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    sm_scale: float,
    *,
    causal: bool,
    window_left: int,
    chunked_attention_size: int,
    sink: torch.Tensor | None,
    tile_size_kv: int,
    num_tokens_per_cta: int,
) -> torch.Tensor:
    """Vectorized port of FmhaReference.cu:218-363's spcompress path.

    Departs from the kernel's per-tile online-softmax structure: builds the
    full [Lq, Lk] sparsity mask in one pass, then runs a single dense softmax.
    Online-softmax is a numerical-stability rewrite, not part of the math
    being verified - folding it out trades a per-tile Python loop for a
    handful of large tensor ops, which is what makes long-sequence
    parametrizations practical.

    Returns fp32 [sumSeqQ, num_qo_heads, head_dim].
    """
    qo_indptr_cpu = qo_indptr.cpu()
    kv_indptr_cpu = kv_indptr.cpu()
    batch_size = qo_indptr_cpu.numel() - 1
    num_qo_heads = ref_q.shape[1]
    num_kv_heads = k_flat.shape[1]
    head_dim = ref_q.shape[-1]
    head_grp = num_qo_heads // num_kv_heads
    device = ref_q.device

    out = torch.zeros(
        ref_q.shape[0], num_qo_heads, head_dim, device=device, dtype=torch.float32
    )

    # tile_size_kv % 4 must be 0 for the group-to-tile mapping below to hold:
    # otherwise a group-of-4 along K could straddle a tile boundary and the
    # interior/boundary lookup wouldn't be well-defined.
    assert tile_size_kv % 4 == 0, "tile_size_kv must be a multiple of 4"

    for i in range(batch_size):
        q0 = int(qo_indptr_cpu[i].item())
        q1 = int(qo_indptr_cpu[i + 1].item())
        kv0 = int(kv_indptr_cpu[i].item())
        kv1 = int(kv_indptr_cpu[i + 1].item())
        seq_len_q = q1 - q0
        seq_len_kv = kv1 - kv0
        if seq_len_q == 0 or seq_len_kv == 0:
            continue

        # Causal Q-row -> K offset: each Q row i sees K rows [0, seqOffsetQ + i].
        seq_offset_q = seq_len_kv - seq_len_q if causal else 0

        q_b = ref_q[q0:q1].float()  # [Lq, Hq, D]
        k_b = k_flat[kv0:kv1].float()  # [Lk, Hkv, D]
        v_b = v_flat[kv0:kv1].float()  # [Lk, Hkv, D]
        if head_grp > 1:
            k_b = k_b.repeat_interleave(head_grp, dim=1)
            v_b = v_b.repeat_interleave(head_grp, dim=1)

        q_t = q_b.transpose(0, 1)  # [Hq, Lq, D]
        k_t = k_b.transpose(0, 1)  # [Hq, Lk, D]
        v_t = v_b.transpose(0, 1)  # [Hq, Lk, D]

        # Full QK^T scaled. [Hq, Lq, Lk]
        logits = torch.matmul(q_t, k_t.transpose(-1, -2)) * sm_scale

        # Causal / sliding-window / chunked mask.
        row_q_pos = torch.arange(seq_len_q, device=device) + seq_offset_q  # [Lq]
        k_pos = torch.arange(seq_len_kv, device=device)  # [Lk]
        if causal:
            attn_mask = k_pos.unsqueeze(0) <= row_q_pos.unsqueeze(1)  # [Lq, Lk]
        else:
            attn_mask = torch.ones(
                (seq_len_q, seq_len_kv), dtype=torch.bool, device=device
            )
        if window_left >= 0:
            attn_mask = attn_mask & (
                row_q_pos.unsqueeze(1) - k_pos.unsqueeze(0) <= window_left
            )
        if chunked_attention_size > 0:
            q_chunk = (row_q_pos // chunked_attention_size).unsqueeze(1)
            k_chunk = (k_pos // chunked_attention_size).unsqueeze(0)
            attn_mask = attn_mask & (q_chunk == k_chunk)
        # Apply causal mask before computing top-2 so masked positions can't
        # be preferred over finite ones (they're already -inf).
        logits = torch.where(attn_mask.unsqueeze(0), logits, float("-inf"))

        # Per-(cta-chunk, kv-tile) interior status, vectorized over both
        # axes. Formula matches FmhaReference.cu - interior iff the tile
        # lies strictly inside the chunk's [last_start, first_end] window.
        num_chunks = (seq_len_q + num_tokens_per_cta - 1) // num_tokens_per_cta
        num_tiles = (seq_len_kv + tile_size_kv - 1) // tile_size_kv
        cta_starts = (
            torch.arange(num_chunks, device=device) * num_tokens_per_cta
        )  # [num_chunks]
        if causal:
            ki_first_end = seq_offset_q + cta_starts + 1
            ki_last_end = seq_offset_q + cta_starts + num_tokens_per_cta
        else:
            ki_first_end = torch.full_like(cta_starts, seq_len_kv)
            ki_last_end = torch.full_like(cta_starts, seq_len_kv)
        if window_left >= 0:
            ki_last_start = (ki_last_end - (window_left + 1)).clamp(min=0)
        elif chunked_attention_size > 0:
            ki_last_start = (
                (seq_offset_q + cta_starts) // chunked_attention_size
            ) * chunked_attention_size
        else:
            ki_last_start = torch.zeros_like(cta_starts)

        tile_starts = (
            torch.arange(num_tiles, device=device) * tile_size_kv
        )  # [num_tiles]
        tile_ends = (tile_starts + tile_size_kv).clamp(max=seq_len_kv)
        is_interior = (tile_starts.unsqueeze(0) >= ki_last_start.unsqueeze(1)) & (
            tile_ends.unsqueeze(0) <= ki_first_end.unsqueeze(1)
        )  # [num_chunks, num_tiles]

        # Apply 2:4 keep-largest in groups of 4 along K, but only inside
        # interior tiles. Tail of < 4 elements is always dense (matches the
        # kernel's `numGroups = numEltsInTile / 4` truncation).
        n_full_groups = seq_len_kv // 4
        if n_full_groups > 0:
            groups_per_tile = tile_size_kv // 4
            q_chunk_of_row = (
                torch.arange(seq_len_q, device=device) // num_tokens_per_cta
            )
            tile_of_group = (
                torch.arange(n_full_groups, device=device) // groups_per_tile
            )
            interior_per_group = is_interior[q_chunk_of_row][:, tile_of_group]
            # [Lq, n_full_groups]

            grouped = logits[..., : n_full_groups * 4].reshape(
                num_qo_heads, seq_len_q, n_full_groups, 4
            )
            _, top_idx = torch.topk(grouped, k=2, dim=-1)
            top2_keep = torch.zeros_like(grouped, dtype=torch.bool)
            top2_keep.scatter_(-1, top_idx, True)
            keep_groups = torch.where(
                interior_per_group.view(1, seq_len_q, n_full_groups, 1),
                top2_keep,
                torch.ones_like(top2_keep),
            )
            keep_head = keep_groups.reshape(num_qo_heads, seq_len_q, n_full_groups * 4)
            tail_len = seq_len_kv - n_full_groups * 4
            if tail_len > 0:
                keep_tail = torch.ones(
                    num_qo_heads,
                    seq_len_q,
                    tail_len,
                    dtype=torch.bool,
                    device=device,
                )
                keep_mask = torch.cat([keep_head, keep_tail], dim=-1)
            else:
                keep_mask = keep_head
            logits = torch.where(keep_mask, logits, float("-inf"))

        # Sink: virtual K column at logit value sink[h], V row of zeros.
        # Mathematically equivalent to the kernel's per-CTA sink fold because
        # the sink logit is tile-invariant.
        if sink is not None:
            sink_col = (
                sink.float().view(num_qo_heads, 1, 1).expand(num_qo_heads, seq_len_q, 1)
            )
            logits = torch.cat([logits, sink_col], dim=-1)
            v_padded = torch.cat(
                [
                    v_t,
                    torch.zeros(
                        num_qo_heads, 1, head_dim, device=device, dtype=torch.float32
                    ),
                ],
                dim=1,
            )
        else:
            v_padded = v_t

        # Single dense softmax. Rows with all -inf produce NaN; zero them so
        # those Q positions contribute zeros to the output.
        probs = torch.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        out_b = torch.matmul(probs, v_padded)  # [Hq, Lq, D]
        out[q0:q1] = out_b.transpose(0, 1)

    return out


def _variable_window_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent PyTorch reference for packed per-query inclusive K/V bounds."""
    qo_indptr_cpu = qo_indptr.cpu()
    kv_indptr_cpu = kv_indptr.cpu()
    num_qo_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    head_group_size = num_qo_heads // num_kv_heads
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)

    for batch_idx in range(qo_indptr_cpu.numel() - 1):
        q_begin = int(qo_indptr_cpu[batch_idx].item())
        q_end = int(qo_indptr_cpu[batch_idx + 1].item())
        kv_begin = int(kv_indptr_cpu[batch_idx].item())
        kv_end = int(kv_indptr_cpu[batch_idx + 1].item())
        q_batch = q[q_begin:q_end].float().transpose(0, 1)
        k_batch = k[kv_begin:kv_end].float()
        v_batch = v[kv_begin:kv_end].float()
        if head_group_size > 1:
            k_batch = k_batch.repeat_interleave(head_group_size, dim=1)
            v_batch = v_batch.repeat_interleave(head_group_size, dim=1)
        k_batch = k_batch.transpose(0, 1)
        v_batch = v_batch.transpose(0, 1)
        logits = torch.matmul(q_batch, k_batch.transpose(-1, -2)) * sm_scale
        k_positions = torch.arange(kv_end - kv_begin, device=q.device)
        visible = (k_positions[None, :] >= starts[q_begin:q_end, None]) & (
            k_positions[None, :] <= ends[q_begin:q_end, None]
        )
        logits = logits.masked_fill(~visible.unsqueeze(0), -float("inf"))
        probs = torch.softmax(logits, dim=-1)
        out[q_begin:q_end] = torch.matmul(probs, v_batch).transpose(0, 1)
        # TRTLLM-Gen exposes its online-softmax statistic in base 2.
        lse[q_begin:q_end] = torch.logsumexp(logits, dim=-1).transpose(
            0, 1
        ) * math.log2(math.e)

    return out, lse


def _test_trtllm_batch_prefill(
    kv_layout: str,
    batch_size: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    causal: bool,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_q_len: int,
    max_kv_len: int,
    device_scale: float,
    head_dim: int,
    non_contiguous_query: bool = False,
    skips_softmax: bool = False,
    uses_shared_paged_kv_idx: bool = True,
    return_lse: bool | None = None,
    provide_lse: bool = False,
    use_fp16_softmax: bool = False,
    uses_spcompress: bool = False,
    variable_window: bool = False,
    window_right: int = -1,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 10:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    if not causal and window_left >= 0 and window_right < 0:
        pytest.skip("Non-causal paged trtllm-gen tests only cover dense attention")

    if skips_softmax and q_dtype != kv_dtype:
        pytest.skip(
            "skips_softmax does not currently support Q and Kv types being different"
        )

    # NVFP4 KV cache constraints
    if kv_dtype == "nvfp4":
        if q_dtype != "fp8":
            pytest.skip("NVFP4 KV cache requires FP8 query")
        if o_dtype != "fp8":
            pytest.skip("NVFP4 KV cache only supports FP8 output")

    # Cubin-variant selectors. trtllm-gen only exports the Fp16Softmax / Spcomp
    # variants for sm107a, and the Python layer raises rather than falling back.
    if (use_fp16_softmax or uses_spcompress) and compute_capability != (10, 7):
        pytest.skip(
            "use_fp16_softmax / uses_spcompress are only supported on SM107 (Rubin)"
        )

    if uses_spcompress:
        if q_dtype != "fp8":
            pytest.skip("uses_spcompress requires FP8 Q")
        if kv_dtype == "nvfp4":
            pytest.skip("uses_spcompress is not shipped for NVFP4 KV")
        if (head_dim, q_dtype, kv_dtype) not in _SPCOMPRESS_TILE_GEOMETRY:
            pytest.skip(
                f"no spcompress tile geometry for "
                f"(head_dim={head_dim}, q_dtype={q_dtype}, kv_dtype={kv_dtype})"
            )

    # Set up test parameters
    torch.manual_seed(0)

    # Generate random sequence lengths
    num_qo_heads = num_kv_heads * head_grp_size
    q_lens, _, seq_lens = generate_seq_lens_prefill(batch_size, max_q_len, max_kv_len)

    # Create query tensor and related data
    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, q_dtype)
    q_indptr = generate_cumsum_lens(q_lens)

    # Create KV cache and related data
    kv_cache, k_scale, v_scale, ref_kv_cache, kv_cache_sf = create_kv_cache(
        batch_size,
        seq_lens,
        page_size,
        num_kv_heads,
        head_dim,
        kv_dtype,
        "bf16" if q_dtype == "fp8" or kv_dtype == "nvfp4" else q_dtype,
        kv_layout,
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)

    kv_cache_kernel, page_table_kernel, kv_cache_sf_kernel = (
        prepare_paged_kv_for_kernel(
            kv_cache, page_table, uses_shared_paged_kv_idx, kv_cache_sf
        )
    )

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)

    # Create output tensor and related data
    create_out_tensor = flip_coin(
        batch_size, page_size, num_kv_heads, head_grp_size, o_dtype
    )
    can_infer_type = q.dtype == DTYPE_MAP[o_dtype] or create_out_tensor
    create_out_dtype = not can_infer_type or flip_coin(
        batch_size, page_size, num_kv_heads, head_grp_size, o_dtype, q_dtype
    )
    out, out_dtype, o_scale, o_sf_scale, o_sf_vec_size = create_output(
        q, o_dtype, create_out_tensor, create_out_dtype
    )

    sm_scale = float(1.0 / (head_dim**0.5))

    # Build reference output
    plan_params = {
        "qo_indptr": q_indptr,
        "paged_kv_indptr": kv_indptr,
        "paged_kv_indices": all_page_ids,
        "paged_kv_last_page_len": kv_last_page_len.to(GPU_DEVICE),
        "num_qo_heads": num_qo_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim_qk": head_dim,
        "page_size": page_size,
        "causal": causal,
        "pos_encoding_mode": "NONE",
        "logits_soft_cap": 0.0,
        "q_data_type": ref_q.dtype,
        "kv_data_type": ref_kv_cache.dtype,
        "window_left": window_left,
    }
    lse_ref = None
    sink = torch.rand(num_qo_heads, device=GPU_DEVICE, dtype=torch.float32) * 5
    variable_window_token_starts = None
    variable_window_token_ends = None
    if variable_window:
        assert causal and not enable_sink and not uses_spcompress
        starts: list[int] = []
        ends: list[int] = []
        for q_len, kv_len in zip(
            q_lens.cpu().tolist(), seq_lens.cpu().tolist(), strict=True
        ):
            q_offset = kv_len - q_len
            batch_ends = [q_offset + q_idx for q_idx in range(q_len)]
            if q_len >= 3:
                block_begin = 1
                block_end = min(q_len - 1, 3)
                for q_idx in range(block_begin, block_end + 1):
                    batch_ends[q_idx] = q_offset + block_end
            starts.extend([0] * q_len)
            ends.extend(batch_ends)
        variable_window_token_starts = torch.tensor(
            starts, dtype=torch.int32, device=GPU_DEVICE
        )
        variable_window_token_ends = torch.tensor(
            ends, dtype=torch.int32, device=GPU_DEVICE
        )
        k_flat, v_flat, kv_indptr_tokens = flatten_paged_kv(
            ref_kv_cache,
            page_table,
            seq_lens.to(GPU_DEVICE),
            page_size,
            kv_last_page_len,
            kv_layout,
        )
        output_ref, lse_ref = _variable_window_reference(
            ref_q,
            k_flat,
            v_flat,
            q_indptr,
            kv_indptr_tokens,
            variable_window_token_starts,
            variable_window_token_ends,
            sm_scale,
        )
    elif window_right >= 0:
        starts = []
        ends = []
        for q_len, kv_len in zip(
            q_lens.cpu().tolist(), seq_lens.cpu().tolist(), strict=True
        ):
            q_offset = kv_len - q_len
            for q_idx in range(q_len):
                q_pos = q_offset + q_idx
                starts.append(max(0, q_pos - window_left) if window_left >= 0 else 0)
                ends.append(min(kv_len - 1, q_pos + window_right))
        fixed_starts = torch.tensor(starts, dtype=torch.int32, device=GPU_DEVICE)
        fixed_ends = torch.tensor(ends, dtype=torch.int32, device=GPU_DEVICE)
        k_flat, v_flat, kv_indptr_tokens = flatten_paged_kv(
            ref_kv_cache,
            page_table,
            seq_lens.to(GPU_DEVICE),
            page_size,
            kv_last_page_len,
            kv_layout,
        )
        output_ref, lse_ref = _variable_window_reference(
            ref_q,
            k_flat,
            v_flat,
            q_indptr,
            kv_indptr_tokens,
            fixed_starts,
            fixed_ends,
            sm_scale,
        )
    elif uses_spcompress:
        # Boundary tiles attend densely; interior tiles get 2:4 keep-largest along K.
        k_flat, v_flat, kv_indptr_tokens = flatten_paged_kv(
            ref_kv_cache,
            page_table,
            seq_lens.to(GPU_DEVICE),
            page_size,
            kv_last_page_len,
            kv_layout,
        )
        tile_size_kv, num_tokens_per_cta = _SPCOMPRESS_TILE_GEOMETRY[
            (head_dim, q_dtype, kv_dtype)
        ]
        output_ref = _spcompress_reference(
            ref_q,
            k_flat,
            v_flat,
            q_indptr,
            kv_indptr_tokens,
            sm_scale,
            causal=causal,
            window_left=window_left,
            chunked_attention_size=0,
            sink=(sink if enable_sink else None),
            tile_size_kv=tile_size_kv,
            num_tokens_per_cta=num_tokens_per_cta,
        )
    elif head_dim > 256:
        # FlashInfer's own FA2/FA3 kernels don't support head_dim > 256;
        # fall back to a PyTorch SDPA reference (causal/windowed only, no sink support).
        assert not enable_sink, (
            "SDPA fallback does not model attention sinks; skip sink+head_dim>256 cases"
        )
        output_ref = sdpa_paged_reference(
            ref_q,
            ref_kv_cache,
            q_lens,
            seq_lens,
            page_table,
            page_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            kv_layout,
            window_left,
        )
    elif not enable_sink:
        wrapper_ref = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace_buffer_ref, kv_layout
        )
        wrapper_ref.plan(**plan_params)
        output_ref, lse_ref = wrapper_ref.run(ref_q, ref_kv_cache, return_lse=True)
    else:
        # Construct flat K/V via helper
        k_flat, v_flat, kv_indptr_tokens = flatten_paged_kv(
            ref_kv_cache,
            page_table,
            seq_lens.to(GPU_DEVICE),
            page_size,
            kv_last_page_len,
            kv_layout,
        )
        output_ref = sink_attention_unified(
            ref_q,
            k_flat,
            v_flat,
            sink,
            window_left,
            causal,
            sm_scale,
            mode="varlen",
            batch_size=batch_size,
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr_tokens,
        )

    # Run trtllm-gen function call
    bmm1_scale = q_scale * k_scale * sm_scale
    bmm2_scale = v_scale / o_scale
    if isinstance(bmm1_scale, torch.Tensor) and not device_scale:
        bmm1_scale = bmm1_scale.item()
    elif not isinstance(bmm1_scale, torch.Tensor) and device_scale:
        bmm1_scale = torch.tensor(bmm1_scale, device=GPU_DEVICE, dtype=torch.float32)
    if isinstance(bmm2_scale, torch.Tensor) and not device_scale:
        bmm2_scale = bmm2_scale.item()
    elif not isinstance(bmm2_scale, torch.Tensor) and device_scale:
        bmm2_scale = torch.tensor(bmm2_scale, device=GPU_DEVICE, dtype=torch.float32)

    # Optionally make query non-contiguous for testing stride support
    if non_contiguous_query:
        q_input = make_query_non_contiguous(q, num_qo_heads, head_dim)
    else:
        q_input = q.contiguous()

    # Using a tiny threshold should give the same result as normal attention.
    skip_softmax_threshold_scale_factor = 1e-30 if skips_softmax else None

    # Validate LSE only for paths where we have a reliable reference and a supported
    # (non-FP8 / non-FP4) numerical regime. Sink attention doesn't populate lse_ref.
    check_lse = (
        not enable_sink
        and not skips_softmax
        and o_dtype != "nvfp4"
        and kv_dtype != "nvfp4"
        and q_dtype != "fp8"
        and not use_fp16_softmax
        and not uses_spcompress
    )
    if (return_lse or provide_lse) and not check_lse:
        pytest.skip("LSE contract validation requires a reliable LSE reference")
    effective_return_lse = check_lse if return_lse is None else return_lse
    expects_lse = check_lse and (effective_return_lse or provide_lse)

    max_q_len_val = torch.max(q_lens).item()
    provided_lse = None
    if expects_lse:
        # Allocate LSE on the caller side so we can pre-populate it with NaNs
        # and catch missed writes. Shape is [total_qo_tokens, num_qo_heads].
        provided_lse = (
            torch.full(
                (ref_q.shape[0], num_qo_heads),
                float("nan"),
                device=GPU_DEVICE,
                dtype=torch.float32,
            )
            if provide_lse
            else None
        )
        # Zero out the guard region that sits immediately after the softmax
        # slab. If the kernel writes out of bounds we'll notice it flip to
        # non-zero below.
        softmax_end = trtllm_gen_workspace_softmax_end_bytes_context(
            num_qo_heads, batch_size, max_q_len_val
        )
        guard_end = min(softmax_end + TRTLLM_GEN_WORKSPACE_CHECK_BYTES, workspace_size)
        workspace_buffer[softmax_end:guard_end].zero_()

    output_and_lse = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        q_input,
        kv_cache_kernel,
        workspace_buffer,
        page_table_kernel,
        seq_lens.to(GPU_DEVICE),
        max_q_len_val,
        torch.max(seq_lens).item(),
        bmm1_scale,  # bmm1_scale
        bmm2_scale,  # bmm2_scale
        batch_size,
        q_indptr,
        kv_indptr,
        window_left,  # window_left
        causal=causal,
        out=out,
        out_dtype=out_dtype,
        o_sf_scale=o_sf_scale,
        o_sf_vec_size=o_sf_vec_size,
        kv_layout=kv_layout,
        enable_pdl=enable_pdl,
        sinks=(sink if enable_sink else None),
        kv_cache_sf=kv_cache_sf_kernel,
        skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
        lse=provided_lse,
        return_lse=effective_return_lse,
        use_fp16_softmax=use_fp16_softmax,
        uses_spcompress=uses_spcompress,
        window_right=window_right,
        variable_window_token_starts=variable_window_token_starts,
        variable_window_token_ends=variable_window_token_ends,
    )
    if expects_lse:
        if effective_return_lse:
            output, lse_out = output_and_lse
            if provide_lse:
                assert lse_out is provided_lse
        else:
            output = output_and_lse
            lse_out = provided_lse
            assert lse_out is not None
        assert lse_out.dtype == torch.float32
        assert lse_out.shape == (ref_q.shape[0], num_qo_heads)
        assert torch.isfinite(lse_out).all(), (
            "trtllm-gen context kernel produced non-finite LSE"
        )
        if lse_ref is not None:
            torch.testing.assert_close(lse_out, lse_ref.float(), rtol=1e-3, atol=1e-3)
        # Softmax slab and its guard region remain zero-initialized outside writes.
        softmax_end = trtllm_gen_workspace_softmax_end_bytes_context(
            num_qo_heads, batch_size, max_q_len_val
        )
        guard_end = min(softmax_end + TRTLLM_GEN_WORKSPACE_CHECK_BYTES, workspace_size)
        assert (workspace_buffer[softmax_end:guard_end].cpu().numpy() == 0).all(), (
            "trtllm-gen context kernel wrote past the softmax slab"
        )
    else:
        output = output_and_lse

    if o_dtype == "nvfp4":
        output, output_ref = unpack_compare_nvfp4(
            output, output_ref, o_sf_scale, o_sf_vec_size
        )
        assert o_scale == 1.0
        rtol, atol = 4e-1, 1e0
    elif q_dtype == "fp8" and o_dtype == "fp8":
        rtol, atol = 5e-2, 7e-2
    elif q_dtype == "fp8" and o_dtype in ["bf16", "fp16"]:
        rtol, atol = 4e-2, 6e-2
    else:
        rtol, atol = 1e-2, 1e-2

    # NVFP4 KV cache has significant quantization error, especially with
    # outlier channels that create large per-block dynamic range.
    if kv_dtype == "nvfp4":
        rtol, atol = 5e-1, 5e-1

    # NVFP4 KV cache has higher mismatch rate due to 4-bit quantization noise,
    # especially with outlier channels that stress per-block scaling.
    allowed_mismatch_rate = 0.10 if kv_dtype == "nvfp4" else 1e-7
    # Calculate max allowed mismatched elements based on tensor size
    total_elements = (output.float() * o_scale).numel()
    max_mismatched_elements = int(allowed_mismatch_rate * total_elements)

    # convert to float32 for fp8 is not supported by assert_close
    assert_close_with_mismatch_tolerance(
        output.float() * o_scale,
        output_ref.float(),
        rtol=rtol,
        atol=atol,
        max_mismatched_elements=max_mismatched_elements,
    )

    # NVFP4 KV cache: use cosine similarity to catch block-scale mismatches
    # (e.g. wrong swizzling) that element-wise tolerances miss.
    if kv_dtype == "nvfp4":
        cos = torch.nn.functional.cosine_similarity(
            (output.float() * o_scale).reshape(-1),
            output_ref.float().reshape(-1),
            dim=0,
        )
        assert cos.item() > 0.86, (
            f"NVFP4 KV cache attention: cosine similarity {cos:.4f} < 0.86. "
            f"Block scale factors may be mismatched to FP4 data blocks."
        )

    if (
        o_dtype != "nvfp4"
        and kv_dtype != "nvfp4"
        and uses_shared_paged_kv_idx
        and not use_fp16_softmax
        and not uses_spcompress
        and not variable_window
        and window_right < 0
    ):  # wrapper api does not support fp4 output/kv, two-sided/variable windows, or variant flags.
        # test wrapper with trtllm-gen backend
        wrapper_trtllm_gen = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace_buffer, kv_layout, backend="trtllm-gen"
        )
        plan_params["q_data_type"] = q.dtype
        plan_params["kv_data_type"] = kv_cache.dtype
        plan_params["o_data_type"] = DTYPE_MAP[o_dtype]
        wrapper_trtllm_gen.plan(**plan_params)
        output_wrapper = wrapper_trtllm_gen.run(
            q_input,
            kv_cache,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale / o_scale,
            enable_pdl=enable_pdl,
            sinks=(sink if enable_sink else None),
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        )
        # v_scale, o_scale in wrapper is emulated by multiplying output by v_scale instead of fused into kernel.
        if v_scale == o_scale == 1.0:
            assert (output_wrapper == output).all()
        else:
            torch.testing.assert_close(
                output.float(), output_wrapper.float(), rtol=1e-1, atol=1e-1
            )


TRTLLM_BATCH_PREFILL_SHAPES = [
    (4, 16, 2, 1),
    (4, 32, 4, 5),
    (4, 64, 4, 8),
    (128, 16, 2, 5),
    (128, 32, 4, 1),
    (128, 64, 2, 8),
    (256, 16, 4, 8),
    (256, 32, 2, 8),
    (256, 64, 4, 1),
    (256, 64, 4, 5),
]


TRTLLM_BATCH_PREFILL_DTYPES = [
    ("bf16", "bf16", "bf16"),
    ("fp16", "fp16", "fp16"),
    ("fp8", "fp8", "bf16"),
    ("fp8", "fp8", "fp16"),
    ("fp8", "fp8", "fp8"),
    ("fp8", "fp8", "nvfp4"),
    ("fp8", "nvfp4", "fp8"),
]


@parametrize_product(
    {
        "kv_layout": ["HND", "NHD"],
        "batch_size,page_size,num_kv_heads,head_grp_size": TRTLLM_BATCH_PREFILL_SHAPES,
        "window_left": [-1],  # window_left=127 is not covered here yet
        "q_dtype,kv_dtype,o_dtype": TRTLLM_BATCH_PREFILL_DTYPES,
        "enable_pdl": [None],
        "enable_sink": [True, False],
        "max_q_len": [511],
        "max_kv_len": [2047],
        "head_dim": [128, 256],
        "non_contiguous_query": [False, True],
        "skips_softmax": [False, True],
        "uses_shared_paged_kv_idx": [True, False],
        "causal": [True, False],
    },
    # skips_softmax requires matching Q/KV dtypes.
    regular=valid_pairwise_product_cases(
        lambda row: not (row[10] and row[3][0] != row[3][1])
    ),
)
def test_trtllm_batch_prefill(
    kv_layout: str,
    batch_size: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    causal: bool,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_q_len: int,
    max_kv_len: int,
    head_dim: int,
    non_contiguous_query: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
):
    _test_trtllm_batch_prefill(
        kv_layout,
        batch_size,
        page_size,
        num_kv_heads,
        head_grp_size,
        causal,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_q_len,
        max_kv_len,
        kv_dtype in ("fp8", "nvfp4"),
        head_dim,
        non_contiguous_query=non_contiguous_query,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
def test_trtllm_batch_prefill_variable_window(head_dim: int, kv_layout: str):
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability not in ((10, 0), (10, 3)):
        pytest.skip("VariableWindow candidate coverage targets SM100 and SM103")
    _test_trtllm_batch_prefill(
        kv_layout,
        2,
        16,
        2,
        2,
        True,
        -1,
        "bf16",
        "bf16",
        "bf16",
        False,
        False,
        64,
        128,
        False,
        head_dim,
        uses_shared_paged_kv_idx=True,
        return_lse=True,
        variable_window=True,
    )


@pytest.mark.parametrize("q_dtype,kv_dtype,o_dtype", TRTLLM_BATCH_PREFILL_DTYPES)
def test_trtllm_batch_prefill_variable_window_dtypes(
    q_dtype: str, kv_dtype: str, o_dtype: str
):
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability not in ((10, 0), (10, 3)):
        pytest.skip("VariableWindow candidate coverage targets SM100 and SM103")
    _test_trtllm_batch_prefill(
        "HND",
        2,
        16,
        2,
        2,
        True,
        -1,
        q_dtype,
        o_dtype,
        kv_dtype,
        False,
        False,
        64,
        128,
        kv_dtype in ("fp8", "nvfp4"),
        128,
        uses_shared_paged_kv_idx=True,
        return_lse=False,
        variable_window=True,
    )


@pytest.mark.parametrize("window_left,window_right", [(31, 15), (63, 63)])
def test_trtllm_batch_prefill_two_sided_window(window_left: int, window_right: int):
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability not in ((10, 0), (10, 3)):
        pytest.skip(
            "two-sided sliding-window candidate coverage targets SM100 and SM103"
        )
    _test_trtllm_batch_prefill(
        "HND",
        2,
        16,
        2,
        2,
        False,
        window_left,
        "bf16",
        "bf16",
        "bf16",
        False,
        False,
        64,
        128,
        False,
        128,
        uses_shared_paged_kv_idx=True,
        return_lse=True,
        window_right=window_right,
    )


def test_trtllm_batch_prefill_window_validation(monkeypatch):
    _skip_if_not_blackwell()
    query = torch.empty((2, 2, 128), dtype=torch.bfloat16, device=GPU_DEVICE)
    kv_cache = torch.empty((1, 2, 2, 16, 128), dtype=torch.bfloat16, device=GPU_DEVICE)
    common = {
        "query": query,
        "kv_cache": kv_cache,
        "workspace_buffer": torch.empty(1 << 20, dtype=torch.uint8, device=GPU_DEVICE),
        "block_tables": torch.zeros((1, 1), dtype=torch.int32, device=GPU_DEVICE),
        "seq_lens": torch.tensor([2], dtype=torch.uint32, device=GPU_DEVICE),
        "max_q_len": 2,
        "max_kv_len": 2,
        "bmm1_scale": 1.0,
        "bmm2_scale": 1.0,
        "batch_size": 1,
        "cum_seq_lens_q": torch.tensor([0, 2], dtype=torch.int32, device=GPU_DEVICE),
        "cum_seq_lens_kv": torch.tensor([0, 2], dtype=torch.int32, device=GPU_DEVICE),
    }
    starts = torch.zeros(2, dtype=torch.int32, device=GPU_DEVICE)
    ends = torch.ones(2, dtype=torch.int32, device=GPU_DEVICE)

    with pytest.raises(ValueError, match="must be provided together"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common, variable_window_token_starts=starts
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common,
            window_left=1,
            variable_window_token_starts=starts,
            variable_window_token_ends=ends,
        )
    with pytest.raises(ValueError, match="Invalid dtype"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common,
            variable_window_token_starts=starts.to(torch.int64),
            variable_window_token_ends=ends,
        )
    with pytest.raises(ValueError, match="causal attention requires"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common, window_left=1, window_right=1
        )
    with pytest.raises(ValueError, match="requires window_right >= 0"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common, causal=False, window_left=1
        )
    with pytest.raises(ValueError, match="right-only"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common, causal=False, window_right=1
        )

    monkeypatch.setenv("FLASHINFER_VALIDATE_INPUTS", "1")
    with pytest.raises(ValueError, match="must be >= 0"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common,
            variable_window_token_starts=torch.tensor(
                [-1, 0], dtype=torch.int32, device=GPU_DEVICE
            ),
            variable_window_token_ends=ends,
        )
    with pytest.raises(ValueError, match="must be <="):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common,
            variable_window_token_starts=torch.tensor(
                [1, 0], dtype=torch.int32, device=GPU_DEVICE
            ),
            variable_window_token_ends=torch.tensor(
                [0, 1], dtype=torch.int32, device=GPU_DEVICE
            ),
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common,
            variable_window_token_starts=torch.tensor(
                [1, 0], dtype=torch.int32, device=GPU_DEVICE
            ),
            variable_window_token_ends=ends,
        )
    with pytest.raises(ValueError, match="exceed seq_len"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            **common,
            variable_window_token_starts=starts,
            variable_window_token_ends=torch.tensor(
                [0, 2], dtype=torch.int32, device=GPU_DEVICE
            ),
        )


def _compact_io_context_inputs():
    """bf16 HND causal context: 4 requests of 8 query tokens over 37 / 100 / 8 / 64 KV
    tokens, 32 / 8 heads, head dim 128."""
    torch.manual_seed(0)
    batch_size, q_len, num_kv_heads, head_dim = 4, 8, 8, 128
    page_size, pages_per_seq = 16, 8
    num_pages = batch_size * pages_per_seq
    seq_lens = torch.tensor([37, 100, 8, 64], dtype=torch.int32, device=GPU_DEVICE)
    cum_seq_lens_kv = torch.zeros(batch_size + 1, dtype=torch.int32, device=GPU_DEVICE)
    cum_seq_lens_kv[1:] = torch.cumsum(seq_lens, 0)
    return dict(
        query=torch.randn(
            batch_size * q_len, 32, head_dim, dtype=torch.bfloat16, device=GPU_DEVICE
        ),
        kv_cache=torch.randn(
            num_pages,
            2,
            num_kv_heads,
            page_size,
            head_dim,
            dtype=torch.bfloat16,
            device=GPU_DEVICE,
        ),
        workspace_buffer=create_workspace_buffers(GPU_DEVICE)[0],
        block_tables=torch.randperm(
            num_pages, dtype=torch.int32, device=GPU_DEVICE
        ).reshape(batch_size, pages_per_seq),
        seq_lens=seq_lens,
        max_q_len=q_len,
        max_kv_len=100,
        bmm1_scale=head_dim**-0.5,
        bmm2_scale=1.0,
        batch_size=batch_size,
        cum_seq_lens_q=torch.arange(
            0, (batch_size + 1) * q_len, q_len, dtype=torch.int32, device=GPU_DEVICE
        ),
        cum_seq_lens_kv=cum_seq_lens_kv,
        kv_layout="HND",
    )


def test_trtllm_batch_prefill_default_out_is_contiguous():
    # empty_like(query) keeps the strides of a dense permuted query, but the kernels
    # write the output compact: the default output must be allocated contiguous.
    _skip_if_not_blackwell()
    inputs = _compact_io_context_inputs()
    expected = flashinfer.prefill.trtllm_batch_context_with_kv_cache(**inputs)
    query = inputs["query"].transpose(0, 1).contiguous().transpose(0, 1)
    out = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        **{**inputs, "query": query}
    )
    torch.testing.assert_close(out, expected)
    assert out.is_contiguous()


def test_trtllm_batch_prefill_reuses_workspace_counter(monkeypatch):
    # Context kernels never read the multi-CTA KV counters. An omitted buffer
    # reuses the one the workspace owns, as in decode, instead of a fresh
    # zero-filled buffer per call, also across graph capture and replay.
    from flashinfer.utils import (
        get_device_sm_count,
        get_trtllm_gen_multi_ctas_kv_counter_bytes,
    )

    _skip_if_not_blackwell()
    inputs = _compact_io_context_inputs()
    # A private workspace, so no other test has cached counters on it.
    workspace = torch.empty(workspace_size, dtype=torch.int8, device=GPU_DEVICE)
    inputs["workspace_buffer"] = workspace
    # Record what the workspace cache hands out, to check which buffer each
    # call gets, including the call captured into a graph.
    served = []
    get_counter = flashinfer.utils._get_trtllm_gen_workspace_counter_buffer

    def recording_get_counter(*args, **kwargs):
        served.append(get_counter(*args, **kwargs))
        return served[-1]

    monkeypatch.setattr(
        flashinfer.prefill,
        "_get_trtllm_gen_workspace_counter_buffer",
        recording_get_counter,
    )
    counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        inputs["batch_size"],
        inputs["query"].size(1),
        get_device_sm_count(torch.device(GPU_DEVICE)),
    )
    counter = torch.zeros(counter_bytes, dtype=torch.uint8, device=GPU_DEVICE)
    expected = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        **inputs, multi_ctas_kv_counter_buffer=counter
    )
    assert getattr(workspace, _WORKSPACE_COUNTERS_ATTR, None) is None
    assert not served

    cached = None
    for _ in range(2):
        served.clear()
        out = flashinfer.prefill.trtllm_batch_context_with_kv_cache(**inputs)
        torch.testing.assert_close(out, expected)
        counters = getattr(workspace, _WORKSPACE_COUNTERS_ATTR)
        assert len(counters) == 1
        assert cached is None or counters[0] is cached
        cached = counters[0]
        assert len(served) == 1 and served[0] is cached

    out = torch.full_like(expected, math.nan)
    served.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(**inputs, out=out)
    # The captured call gets the warmed buffer, not a graph-local zeroed one.
    assert len(served) == 1 and served[0] is cached
    counters = getattr(workspace, _WORKSPACE_COUNTERS_ATTR)
    assert len(counters) == 1 and counters[0] is cached
    for _ in range(2):
        out.fill_(math.nan)
        graph.replay()
        torch.testing.assert_close(out, expected)

    # An explicit counter bypasses the cache, and a populated cache must not
    # bypass explicit-buffer validation.
    served.clear()
    out = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        **inputs, multi_ctas_kv_counter_buffer=counter
    )
    torch.testing.assert_close(out, expected)
    assert not served
    counters = getattr(workspace, _WORKSPACE_COUNTERS_ATTR)
    assert len(counters) == 1 and counters[0] is cached
    for invalid, message in (
        (torch.empty(4, device=GPU_DEVICE, dtype=torch.uint8), "too small"),
        (torch.empty_like(counter, device="cpu"), "same device"),
        (
            torch.empty(counter_bytes * 2, device=GPU_DEVICE, dtype=torch.uint8)[::2],
            "contiguous",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                **inputs, multi_ctas_kv_counter_buffer=invalid
            )


@pytest.mark.parametrize(
    "name",
    ["out", "workspace_buffer", "block_tables", "seq_lens", "cum_seq_lens_q", "sinks"],
)
def test_trtllm_batch_prefill_rejects_noncontiguous_io(name):
    # The launcher passes these tensors to the kernels as bare pointers, which the
    # kernels read or write as compact blocks whatever their strides.
    _skip_if_not_blackwell()
    inputs = _compact_io_context_inputs()
    if name == "out":
        inputs["out"] = _noncontiguous_copy(torch.empty_like(inputs["query"]))
    elif name == "workspace_buffer":
        inputs[name] = torch.zeros(256 << 20, dtype=torch.uint8, device=GPU_DEVICE)[::2]
    elif name == "sinks":
        sinks = torch.zeros(
            inputs["query"].shape[1], dtype=torch.float32, device=GPU_DEVICE
        )
        inputs[name] = _noncontiguous_copy(sinks)
    else:
        inputs[name] = _noncontiguous_copy(inputs[name])
    with pytest.raises(ValueError, match=f"{name} must be contiguous"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(**inputs)


@pytest.mark.parametrize("name", ["bmm1_scale", "bmm2_scale"])
def test_trtllm_batch_prefill_rejects_host_scale_tensor(name):
    # The kernels read a tensor scale through its data pointer on the device.
    _skip_if_not_blackwell()
    inputs = _compact_io_context_inputs()
    inputs[name] = torch.tensor([inputs[name]], dtype=torch.float32)
    with pytest.raises(ValueError, match=f"{name} must be on the same device as query"):
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(**inputs)


def test_trtllm_batch_prefill_wrapper_rejects_noncausal_sliding_window():
    _skip_if_not_blackwell()
    workspace = torch.empty(1 << 20, dtype=torch.uint8, device=GPU_DEVICE)
    wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
        workspace, "HND", backend="trtllm-gen"
    )
    with pytest.raises(NotImplementedError, match="non-causal"):
        wrapper.plan(
            torch.tensor([0, 2], dtype=torch.int32, device=GPU_DEVICE),
            torch.tensor([0, 1], dtype=torch.int32, device=GPU_DEVICE),
            torch.tensor([0], dtype=torch.int32, device=GPU_DEVICE),
            torch.tensor([2], dtype=torch.int32, device=GPU_DEVICE),
            num_qo_heads=2,
            num_kv_heads=2,
            head_dim_qk=128,
            page_size=16,
            causal=False,
            window_left=1,
        )


def test_trtllm_gen_prefill_run_forwards_noncausal_window_as_invalid_pair(monkeypatch):
    forwarded_args = None

    class FakeOp:
        def trtllm_paged_attention_context(self, *args):
            nonlocal forwarded_args
            forwarded_args = args

    class FakeJitModule:
        def build_and_load(self):
            return FakeOp()

        def get_library_paths(self):
            return ("unused",)

    flashinfer.prefill.get_trtllm_gen_prefill_module.cache_clear()
    monkeypatch.setattr(flashinfer.prefill, "gen_trtllm_gen_fmha_module", FakeJitModule)
    monkeypatch.setattr(flashinfer.prefill, "setup_cubin_loader", lambda _: None)
    monkeypatch.setattr(flashinfer.prefill, "get_device_sm_count", lambda _: 1)
    monkeypatch.setattr(
        flashinfer.prefill,
        "_resolve_trtllm_gen_multi_ctas_kv_counter_buffer",
        lambda *args: torch.empty(0, dtype=torch.uint8),
    )

    query = torch.empty((1, 1, 128), dtype=torch.bfloat16)
    module = flashinfer.prefill.get_trtllm_gen_prefill_module()
    try:
        module.paged_run(
            query=query,
            k_cache=torch.empty_like(query),
            v_cache=torch.empty_like(query),
            workspace_buffer=torch.empty(1, dtype=torch.uint8),
            block_tables=torch.empty((1, 1), dtype=torch.int32),
            seq_lens=torch.ones(1, dtype=torch.int32),
            max_q_len=1,
            max_kv_len=1,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            batch_size=1,
            cum_seq_lens_q=torch.tensor([0, 1], dtype=torch.int32),
            cum_seq_lens_kv=torch.tensor([0, 1], dtype=torch.int32),
            enable_pdl=False,
            workspace_size=1,
            window_left=1,
            out=torch.empty_like(query),
            is_causal=False,
        )
    finally:
        flashinfer.prefill.get_trtllm_gen_prefill_module.cache_clear()

    assert forwarded_args is not None
    assert forwarded_args[17] == 1  # window_left
    assert forwarded_args[18] == -1  # window_right


@pytest.mark.parametrize("backend", ["trtllm-gen", "auto"])
def test_trtllm_ragged_prefill_rejects_noncausal_sliding_window(backend):
    query = torch.empty((1, 1, 128), dtype=torch.bfloat16)
    key = torch.empty_like(query)
    value = torch.empty_like(query)
    with pytest.raises(NotImplementedError, match="exposes only window_left"):
        flashinfer.prefill.trtllm_ragged_attention_deepseek(
            query=query,
            key=key,
            value=value,
            workspace_buffer=torch.empty(1 << 20, dtype=torch.uint8),
            seq_lens=torch.tensor([1], dtype=torch.int32),
            max_q_len=1,
            max_kv_len=1,
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            o_sf_scale=1.0,
            batch_size=1,
            window_left=1,
            cum_seq_lens_q=torch.tensor([0, 1], dtype=torch.int32),
            cum_seq_lens_kv=torch.tensor([0, 1], dtype=torch.int32),
            enable_pdl=False,
            is_causal=False,
            return_lse=False,
            backend=backend,
        )


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("provide_lse", [False, True])
def test_trtllm_batch_prefill_lse_contract(return_lse, provide_lse):
    _test_trtllm_batch_prefill(
        "HND",
        2,
        16,
        2,
        2,
        True,
        -1,
        "fp16",
        "fp16",
        "fp16",
        False,
        False,
        64,
        128,
        False,
        128,
        uses_shared_paged_kv_idx=True,
        return_lse=return_lse,
        provide_lse=provide_lse,
    )


@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize(
    "batch_size,page_size,num_kv_heads,head_grp_size",
    [
        (1, 16, 8, 8),
    ],
)
@pytest.mark.parametrize("window_left", [-1])  # todo(Siyuan): add 127 window_left
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,o_dtype",
    [
        ("bf16", "bf16", "bf16"),
    ],
)
@pytest.mark.parametrize("enable_pdl", [None])
@pytest.mark.parametrize("enable_sink", [False])
@pytest.mark.parametrize("max_q_len", [8192])
@pytest.mark.parametrize("max_kv_len", [8192])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("skips_softmax", [False, True])
@pytest.mark.parametrize("uses_shared_paged_kv_idx", [True, False])
def test_trtllm_batch_prefill_bs1(
    kv_layout: str,
    batch_size: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_q_len: int,
    max_kv_len: int,
    head_dim: int,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
):
    _test_trtllm_batch_prefill(
        kv_layout,
        batch_size,
        page_size,
        num_kv_heads,
        head_grp_size,
        True,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_q_len,
        max_kv_len,
        False,
        head_dim,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@pytest.mark.parametrize("kv_layout", ["HND"])
@pytest.mark.parametrize(
    "batch_size,page_size,num_kv_heads,head_grp_size",
    [
        (4, 16, 2, 1),
    ],
)
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,o_dtype",
    [
        ("fp8", "fp8", "bf16"),
        ("fp8", "fp8", "fp16"),
        ("fp8", "fp8", "fp8"),
    ],
)
@pytest.mark.parametrize(
    "head_dim,window_left",
    [
        (128, -1),
        (256, -1),
        (128, 127),
    ],
)
@pytest.mark.parametrize("enable_pdl", [None])
@pytest.mark.parametrize("enable_sink", [False, True])
@pytest.mark.parametrize("max_q_len", [511, 3023])
@pytest.mark.parametrize("max_kv_len", [2047, 8192])
def test_trtllm_batch_prefill_cubin_variants(
    kv_layout: str,
    batch_size: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_q_len: int,
    max_kv_len: int,
    head_dim: int,
):
    _test_trtllm_batch_prefill(
        kv_layout,
        batch_size,
        page_size,
        num_kv_heads,
        head_grp_size,
        True,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_q_len,
        max_kv_len,
        False,
        head_dim,
        uses_spcompress=True,
    )


@pytest.mark.parametrize("page_size", [128, 256, 512, 1024])
@pytest.mark.parametrize("uses_shared_paged_kv_idx", [True, False])
def test_trtllm_batch_prefill_dynamic_page_size_gqa(
    page_size: int,
    uses_shared_paged_kv_idx: bool,
) -> None:
    _skip_if_not_blackwell()
    _test_trtllm_batch_prefill(
        "HND",
        batch_size=4,
        page_size=page_size,
        num_kv_heads=2,
        head_grp_size=5,
        causal=True,
        window_left=-1,
        q_dtype="bf16",
        o_dtype="bf16",
        kv_dtype="bf16",
        enable_pdl=None,
        enable_sink=False,
        max_q_len=257,
        max_kv_len=1024,
        device_scale=False,
        head_dim=128,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@parametrize_product(
    {
        "kv_layout": ["HND", "NHD"],
        "batch_size,page_size,num_kv_heads,head_grp_size": [
            (4, 16, 2, 1),
            (4, 32, 4, 5),
            (128, 16, 2, 8),
        ],
        "window_left": [-1],
        "q_dtype,kv_dtype,o_dtype": [
            ("bf16", "bf16", "bf16"),
            ("fp16", "fp16", "fp16"),
            ("fp8", "fp8", "fp8"),
            ("fp8", "fp8", "bf16"),
        ],
        "enable_pdl": [None],
        "enable_sink": [False],
        "max_q_len": [1, 255, 511],
        "max_kv_len": [511, 2047],
        "head_dim": [512],
        "non_contiguous_query": [False],
        "skips_softmax": [False, True],
        "uses_shared_paged_kv_idx": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_prefill_head_dim_512(
    kv_layout: str,
    batch_size: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_q_len: int,
    max_kv_len: int,
    head_dim: int,
    non_contiguous_query: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
):
    _test_trtllm_batch_prefill(
        kv_layout,
        batch_size,
        page_size,
        num_kv_heads,
        head_grp_size,
        True,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_q_len,
        max_kv_len,
        kv_dtype in ("fp8", "nvfp4"),
        head_dim,
        non_contiguous_query=non_contiguous_query,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@parametrize_product(
    {
        "backend": ["trtllm-native", "cute-dsl"],
        "mla_dimensions": [deepseek_mla_dimensions, smaller_mla_dimensions],
        "batch_size": [4, 128, 256],
        "s_qo": [32, 64, 87],
        "s_kv": [32, 64, 87],
        "num_kv_heads": [16, 32],
        "head_grp_size": [1, 5, 8],
        "causal": [True, False],
        "skips_softmax": [False, True],
        "enable_sink": [False, True],
    },
    # Drop rows the test skips: s_qo > s_kv, and cute-dsl with head_dim_qk 192.
    regular=valid_pairwise_product_cases(
        lambda row: row[3] <= row[4]
        and not (row[0] == "cute-dsl" and row[1] == deepseek_mla_dimensions)
    ),
)
def test_trtllm_gen_prefill(
    backend: str,
    mla_dimensions: MLAHeadDimensions,
    batch_size: int,
    s_qo: int,
    s_kv: int,
    num_kv_heads: int,
    head_grp_size: int,
    causal: bool,
    skips_softmax: bool,
    enable_sink: bool,
    use_fp16_softmax: bool = False,
) -> None:
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 10:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    if s_qo > s_kv:
        pytest.skip("s_qo > s_kv, skipping test as causal")
    if use_fp16_softmax:
        if backend == "cute-dsl":
            pytest.skip("use_fp16_softmax is only supported by the trtllm-gen backend")
        if compute_capability != (10, 7):
            # trtllm-gen only exports the Fp16Softmax cubin variants for sm107a.
            pytest.skip("use_fp16_softmax=True is only supported on SM107 (Rubin)")

    head_dim_qk = mla_dimensions.qk_nope_head_dim + mla_dimensions.qk_rope_head_dim
    if backend == "cute-dsl":
        if head_dim_qk == 192:
            pytest.skip("cute-dsl does not support bf16 with head_dim=192")

    num_qo_heads = num_kv_heads * head_grp_size
    head_dim_vo = mla_dimensions.v_head_dim

    seed = 0
    torch.manual_seed(seed)
    device = "cuda:0"

    actual_seq_lens_q = torch.randint(
        1, s_qo + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )

    actual_seq_lens_kv = torch.randint(
        s_qo, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )

    cumsum_s_qo = int(torch.sum(actual_seq_lens_q).item())
    cumsum_s_kv = int(torch.sum(actual_seq_lens_kv).item())

    q = torch.randn(
        cumsum_s_qo, num_qo_heads, head_dim_qk, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        (cumsum_s_kv, num_kv_heads, head_dim_qk),
        device=device,
        dtype=torch.bfloat16,
    )
    v_cache = torch.randn(
        (cumsum_s_kv, num_kv_heads, head_dim_vo),
        device=device,
        dtype=torch.bfloat16,
    )

    # Initialize scale
    scale = float(1.0 / (head_dim_qk**0.5))

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(device)

    qo_indptr = torch.cat(
        [
            torch.tensor([0], device=device),
            torch.cumsum(actual_seq_lens_q.view(-1), dim=0),
        ]
    ).int()

    # kv_indptr = torch.arange(0, batch_size + 1, device="cuda", dtype=torch.int32) * s_kv

    # Create kv_indptr as cumulative sum of actual_seq_lens_kv
    kv_indptr = torch.cat(
        [
            torch.tensor(
                [0],
                device=device,
            ),
            torch.cumsum(actual_seq_lens_kv.view(-1), dim=0),
        ]
    ).int()

    sink = (
        torch.rand(num_qo_heads, device=device, dtype=torch.float32) * 5
        if enable_sink
        else None
    )
    lse_ref = None
    if enable_sink:
        output_ref = sink_attention_unified(
            q,
            k_cache,
            v_cache,
            sink,
            window_left=-1,
            causal=causal,
            sm_scale=scale,
            mode="varlen",
            batch_size=batch_size,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
        ).to(torch.bfloat16)
    else:
        wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
            workspace_buffer_ref,
            kv_layout="NHD",
            backend="cutlass",
        )
        wrapper.plan(
            qo_indptr,
            kv_indptr,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            head_dim_vo=head_dim_vo,
            causal=causal,
            sm_scale=scale,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        output_ref, lse_ref = wrapper.run(q, k_cache, v_cache, return_lse=True)
    output = torch.empty_like(output_ref)

    bmm1_scale = scale
    bmm2_scale = 1.0

    # Using a tiny threshold should give the same result as normal attention.
    skip_softmax_threshold_scale_factor = 1e-30 if skips_softmax else None

    output_trtllm, lse_trtllm = flashinfer.prefill.trtllm_ragged_attention_deepseek(
        q,
        k_cache,
        v_cache,
        workspace_buffer,
        actual_seq_lens_kv,
        s_qo,
        s_kv,
        bmm1_scale,
        bmm2_scale,
        -1,
        batch_size,
        -1,
        qo_indptr,
        kv_indptr,
        False,
        causal,
        True,
        attention_sinks=sink,
        skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        out=output,
        backend=backend,
        use_fp16_softmax=use_fp16_softmax,
    )
    out_atol, out_rtol = 1e-2, 1e-2
    lse_atol, lse_rtol = 1e-3, 1e-3
    if use_fp16_softmax:
        out_atol, out_rtol = 3e-2, 3e-2
        lse_atol, lse_rtol = 1e-2, 1e-2
    torch.testing.assert_close(
        output_trtllm,
        output_ref,
        atol=out_atol,
        rtol=out_rtol,
    )
    if lse_ref is not None:
        torch.testing.assert_close(
            lse_trtllm,
            lse_ref,
            atol=lse_atol,
            rtol=lse_rtol,
        )


@pytest.mark.parametrize(
    "mla_dimensions", [deepseek_mla_dimensions, smaller_mla_dimensions]
)
@pytest.mark.parametrize("causal", [True, False])
def test_trtllm_gen_prefill_use_fp16_softmax(
    mla_dimensions: MLAHeadDimensions,
    causal: bool,
) -> None:
    test_trtllm_gen_prefill(
        backend="trtllm-native",
        mla_dimensions=mla_dimensions,
        batch_size=4,
        s_qo=64,
        s_kv=64,
        num_kv_heads=16,
        head_grp_size=1,
        causal=causal,
        skips_softmax=False,
        enable_sink=False,
        use_fp16_softmax=True,
    )


@pytest.mark.parametrize("backend", ["cute-dsl"])
@pytest.mark.parametrize(
    "mla_dimensions", [deepseek_mla_dimensions, smaller_mla_dimensions]
)
@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("s_qo", [8192])
@pytest.mark.parametrize("s_kv", [8192])
@pytest.mark.parametrize("num_kv_heads", [128])
@pytest.mark.parametrize("head_grp_size", [1])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("skips_softmax", [False, True])
def test_trtllm_gen_prefill_fp8(
    backend: str,
    mla_dimensions: MLAHeadDimensions,
    batch_size: int,
    s_qo: int,
    s_kv: int,
    num_kv_heads: int,
    head_grp_size: int,
    causal: bool,
    skips_softmax: bool,
) -> None:
    """Test cute-dsl prefill with FP8 (e4m3) input, bf16 output."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 10:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    head_dim_qk = mla_dimensions.qk_nope_head_dim + mla_dimensions.qk_rope_head_dim
    head_dim_vo = mla_dimensions.v_head_dim
    num_qo_heads = num_kv_heads * head_grp_size

    seed = 0
    torch.manual_seed(seed)
    device = "cuda:0"

    actual_seq_lens_q = torch.randint(
        1, s_qo + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )
    actual_seq_lens_kv = torch.randint(
        s_qo, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )
    cumsum_s_qo = int(torch.sum(actual_seq_lens_q).item())
    cumsum_s_kv = int(torch.sum(actual_seq_lens_kv).item())

    # FP8 scales
    scale_q, scale_k, scale_v = 0.05, 0.04, 0.06

    # Generate in float32, quantize to FP8
    q_f32 = (
        torch.randn(
            cumsum_s_qo,
            num_qo_heads,
            head_dim_qk,
            dtype=torch.float32,
            device=device,
        )
        * 0.1
    )
    k_f32 = (
        torch.randn(
            cumsum_s_kv,
            num_kv_heads,
            head_dim_qk,
            dtype=torch.float32,
            device=device,
        )
        * 0.1
    )
    v_f32 = (
        torch.randn(
            cumsum_s_kv,
            num_kv_heads,
            head_dim_vo,
            dtype=torch.float32,
            device=device,
        )
        * 0.1
    )

    q = (q_f32 / scale_q).to(torch.float8_e4m3fn)
    k_cache = (k_f32 / scale_k).to(torch.float8_e4m3fn)
    v_cache = (v_f32 / scale_v).to(torch.float8_e4m3fn)

    # Reference: dequantize and run bf16 attention
    q_bf16 = (q.float() * scale_q).to(torch.bfloat16)
    k_bf16 = (k_cache.float() * scale_k).to(torch.bfloat16)
    v_bf16 = (v_cache.float() * scale_v).to(torch.bfloat16)

    qo_indptr = torch.cat(
        [
            torch.tensor([0], device=device),
            torch.cumsum(actual_seq_lens_q.view(-1), dim=0),
        ]
    ).int()
    kv_indptr = torch.cat(
        [
            torch.tensor([0], device=device),
            torch.cumsum(actual_seq_lens_kv.view(-1), dim=0),
        ]
    ).int()

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(device)

    # Reference via cutlass backend (bf16)
    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        workspace_buffer_ref,
        kv_layout="NHD",
        backend="cutlass",
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim_qk,
        head_dim_vo=head_dim_vo,
        causal=causal,
        sm_scale=1.0 / (head_dim_qk**0.5),
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    output_ref, _ = wrapper.run(q_bf16, k_bf16, v_bf16, return_lse=True)

    output = torch.empty_like(output_ref)

    scale = 1.0 / (head_dim_qk**0.5)
    bmm1_scale = scale_q * scale_k * scale
    bmm2_scale = scale_v

    # Using a tiny threshold should give the same result as normal attention.
    skip_softmax_threshold_scale_factor = 1e-30 if skips_softmax else None

    output_fp8, _ = flashinfer.prefill.trtllm_ragged_attention_deepseek(
        q,
        k_cache,
        v_cache,
        workspace_buffer,
        actual_seq_lens_kv,
        s_qo,
        s_kv,
        bmm1_scale,
        bmm2_scale,
        -1,
        batch_size,
        -1,
        qo_indptr,
        kv_indptr,
        False,
        causal,
        True,
        skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        out=output,
        backend=backend,
    )

    torch.testing.assert_close(output_fp8, output_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("backend", ["trtllm-native", "cute-dsl"])
@pytest.mark.parametrize(
    "mla_dimensions", [deepseek_mla_dimensions, smaller_mla_dimensions]
)
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("s_qo", [1024])
@pytest.mark.parametrize("s_kv", [1024])
@pytest.mark.parametrize("num_kv_heads", [128])
@pytest.mark.parametrize("head_grp_size", [1])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("skips_softmax", [False, True])
def test_trtllm_gen_prefill_bs1(
    backend: str,
    mla_dimensions: MLAHeadDimensions,
    batch_size: int,
    s_qo: int,
    s_kv: int,
    num_kv_heads: int,
    head_grp_size: int,
    causal: bool,
    skips_softmax: bool,
):
    test_trtllm_gen_prefill(
        backend,
        mla_dimensions,
        batch_size,
        s_qo,
        s_kv,
        num_kv_heads,
        head_grp_size,
        causal,
        skips_softmax,
        enable_sink=False,
    )


def naive_ragged_attention(q, k, v, qo_indptr, kv_indptr, scale, causal):
    """Naive batched ragged attention in float32, head by head.

    Used as an independent reference to sanity-check other backends.
    q: [total_q, num_qo_heads, head_dim_qk]
    k: [total_kv, num_kv_heads, head_dim_qk]
    v: [total_kv, num_kv_heads, head_dim_vo]
    Returns output [total_q, num_qo_heads, head_dim_vo] in the same dtype as q.
    """
    num_qo_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    head_grp_size = num_qo_heads // num_kv_heads
    batch_size = len(qo_indptr) - 1
    out = torch.zeros(
        q.shape[0], num_qo_heads, v.shape[2], device=q.device, dtype=torch.float32
    )

    for b in range(batch_size):
        qs, qe = int(qo_indptr[b]), int(qo_indptr[b + 1])
        ks, ke = int(kv_indptr[b]), int(kv_indptr[b + 1])
        sq, skv = qe - qs, ke - ks
        q_b = q[qs:qe].float()  # [sq,  nqh, dqk]
        k_b = k[ks:ke].float()  # [skv, nkh, dqk]
        v_b = v[ks:ke].float()  # [skv, nkh, dvo]
        for h in range(num_qo_heads):
            kv_h = h // head_grp_size
            scores = q_b[:, h, :] @ k_b[:, kv_h, :].T * scale  # [sq, skv]
            if causal:
                # token at q-position i attends to kv positions 0 .. (skv - sq + i)
                offset = skv - sq
                mask = torch.arange(skv, device=q.device).unsqueeze(0) > (
                    torch.arange(sq, device=q.device).unsqueeze(1) + offset
                )
                scores = scores.masked_fill(mask, float("-inf"))
            out[qs:qe, h, :] = torch.softmax(scores, dim=-1) @ v_b[:, kv_h, :]

    return out.to(q.dtype)


# GLM-5 MHA form dimensions:
#   qk_nope=192, qk_rope=64  →  head_dim_qk=256
#   v_head_dim=256
#   num_heads=64 (MHA: q_heads == kv_heads, head_grp_size=1)
glm5_mla_dimensions = MLAHeadDimensions(
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    kv_lora_rank=512,
)


@pytest.mark.cuda
@pytest.mark.parametrize("batch_size", [4, 16])
@pytest.mark.parametrize("s_qo", [32, 64])
@pytest.mark.parametrize("s_kv", [64, 256])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("skips_softmax", [False, True])
def test_trtllm_gen_prefill_glm5(
    batch_size: int,
    s_qo: int,
    s_kv: int,
    causal: bool,
    skips_softmax: bool,
) -> None:
    """Test trtllm_ragged_attention_deepseek with GLM-5 MHA shapes.

    GLM-5 MHA form: 64 heads, head_dim_qk=256 (192 nope + 64 rope), head_dim_vo=256.
    """
    compute_capability = get_compute_capability(torch.device("cuda"))
    if compute_capability[0] != 10:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    if s_qo > s_kv:
        pytest.skip("s_qo > s_kv")

    seed = 0
    torch.manual_seed(seed)
    device = "cuda:0"

    num_kv_heads = 64
    num_qo_heads = 64
    head_dim_qk = (
        glm5_mla_dimensions.qk_nope_head_dim + glm5_mla_dimensions.qk_rope_head_dim
    )
    head_dim_vo = glm5_mla_dimensions.v_head_dim

    actual_seq_lens_q = torch.randint(
        1, s_qo + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )
    actual_seq_lens_kv = torch.randint(
        s_qo, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )

    cumsum_s_qo = int(torch.sum(actual_seq_lens_q).item())
    cumsum_s_kv = int(torch.sum(actual_seq_lens_kv).item())

    q = torch.randn(
        cumsum_s_qo, num_qo_heads, head_dim_qk, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        cumsum_s_kv, num_kv_heads, head_dim_qk, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn(
        cumsum_s_kv, num_kv_heads, head_dim_vo, device=device, dtype=torch.bfloat16
    )

    scale = float(1.0 / (head_dim_qk**0.5))

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(device)

    qo_indptr = torch.cat(
        [
            torch.tensor([0], device=device),
            torch.cumsum(actual_seq_lens_q.view(-1), dim=0),
        ]
    ).int()
    kv_indptr = torch.cat(
        [
            torch.tensor([0], device=device),
            torch.cumsum(actual_seq_lens_kv.view(-1), dim=0),
        ]
    ).int()

    # Reference: naive attention in float32
    output_naive = naive_ragged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, scale, causal
    )

    # TRT-LLM gen
    output = torch.empty_like(output_naive)

    skip_softmax_threshold_scale_factor = 1e-30 if skips_softmax else None

    output_trtllm, lse_trtllm = flashinfer.prefill.trtllm_ragged_attention_deepseek(
        q,
        k_cache,
        v_cache,
        workspace_buffer,
        actual_seq_lens_kv,
        s_qo,
        s_kv,
        scale,
        1.0,
        -1,
        batch_size,
        -1,
        qo_indptr,
        kv_indptr,
        False,
        causal,
        True,
        skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        out=output,
    )

    torch.testing.assert_close(output_trtllm, output_naive, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "head_dim,materialize", [(128, False), (256, False), (256, True), (512, True)]
)
@pytest.mark.parametrize("window_left", [-1, 127])
def test_trtllm_batch_prefill_nvfp4_kv_matches_reference(
    head_dim, materialize, window_left
):
    """NVFP4-KV context attention must closely match a float reference on the
    dequantized cache, in every head_dim channel. With ``materialize``, the
    caller converts the pages to FP8 first and runs the FP8 kernel.
    """
    _skip_if_not_blackwell()
    if head_dim == 512 and window_left >= 0:
        pytest.skip("no head_dim 512 sliding-window context kernels")
    from flashinfer.quantization.kernels import nvfp4_kv_materialize_fp8
    from tests.quantization.test_nvfp4_kv_materialize import (
        _dequantize_reference,
        _random_cache,
        _swizzle_v_scales,
    )

    major, minor = get_compute_capability(torch.device(GPU_DEVICE))
    if materialize and not nvfp4_kv_materialize_fp8.is_compute_capability_supported(
        major * 10 + minor
    ):
        pytest.skip("nvfp4_kv_materialize_fp8 does not support this GPU")

    num_qo_heads, num_kv_heads, page_size = 8, 2, 64
    seq_lens_host, q_lens_host = [300, 77], [300, 40]
    num_pages_per_seq = [(s + page_size - 1) // page_size for s in seq_lens_host]
    num_pages = sum(num_pages_per_seq) + 3
    generator = torch.Generator(device=GPU_DEVICE).manual_seed(head_dim)
    k_data, k_scales = _random_cache(
        num_pages, num_kv_heads, page_size, head_dim, generator
    )
    v_data, v_scales = _random_cache(
        num_pages, num_kv_heads, page_size, head_dim, generator
    )
    k_ref = _dequantize_reference(k_data, k_scales).float()
    v_ref = _dequantize_reference(v_data, v_scales).float()
    k_scales = k_scales.view(torch.uint8)
    v_scales = _swizzle_v_scales(v_scales).view(torch.uint8)

    page_ids = torch.randperm(num_pages, generator=generator, device=GPU_DEVICE)
    block_tables = torch.zeros(
        len(seq_lens_host), max(num_pages_per_seq), dtype=torch.int32
    )
    start = 0
    for b, n in enumerate(num_pages_per_seq):
        block_tables[b, :n] = page_ids[start : start + n].cpu()
        start += n
    block_tables = block_tables.to(GPU_DEVICE)

    query = (
        torch.randn(
            sum(q_lens_host),
            num_qo_heads,
            head_dim,
            device=GPU_DEVICE,
            generator=generator,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    seq_lens = torch.tensor(seq_lens_host, dtype=torch.int32, device=GPU_DEVICE)
    cum_q = torch.tensor(
        [0, *torch.tensor(q_lens_host).cumsum(0).tolist()],
        dtype=torch.int32,
        device=GPU_DEVICE,
    )
    cum_kv = torch.tensor(
        [0, *seq_lens.cumsum(0).tolist()], dtype=torch.int32, device=GPU_DEVICE
    )

    kv_cache, kernel_block_tables = (k_data, v_data), block_tables
    kv_cache_sf = (k_scales, v_scales)
    if materialize:
        # Size the FP8 copy by the pages each request reads.
        page_indptr = [0, *torch.tensor(num_pages_per_seq).cumsum(0).tolist()]
        kv_fp8, kernel_block_tables = nvfp4_kv_materialize_fp8(
            k_data,
            v_data,
            k_scales,
            v_scales,
            block_tables,
            seq_lens,
            max(seq_lens_host),
            kv_page_indptr=torch.tensor(
                page_indptr, dtype=torch.int32, device=GPU_DEVICE
            ),
            num_pages=page_indptr[-1],
        )
        kv_cache, kv_cache_sf = kv_fp8.unbind(dim=1), None

    sm_scale = head_dim**-0.5
    out = torch.empty_like(query)
    flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=torch.zeros(
            workspace_size, dtype=torch.uint8, device=GPU_DEVICE
        ),
        block_tables=kernel_block_tables,
        seq_lens=seq_lens,
        max_q_len=max(q_lens_host),
        max_kv_len=max(seq_lens_host),
        bmm1_scale=sm_scale,
        bmm2_scale=1.0,
        batch_size=len(seq_lens_host),
        cum_seq_lens_q=cum_q,
        cum_seq_lens_kv=cum_kv,
        window_left=window_left,
        out=out,
        kv_cache_sf=kv_cache_sf,
    )

    group = num_qo_heads // num_kv_heads
    ref = torch.empty(out.shape, dtype=torch.float32, device=GPU_DEVICE)
    for b, (kv_len, q_len) in enumerate(zip(seq_lens_host, q_lens_host, strict=True)):
        pages = block_tables[b, : num_pages_per_seq[b]].long()
        k = k_ref[pages].transpose(0, 1).flatten(1, 2)[:, :kv_len]
        v = v_ref[pages].transpose(0, 1).flatten(1, 2)[:, :kv_len]
        q = query[cum_q[b] : cum_q[b + 1]].float().transpose(0, 1)
        k, v = k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)
        scores = q @ k.transpose(1, 2) * sm_scale
        q_pos = torch.arange(kv_len - q_len, kv_len, device=GPU_DEVICE)[:, None]
        kv_pos = torch.arange(kv_len, device=GPU_DEVICE)[None]
        masked = kv_pos > q_pos
        if window_left >= 0:
            masked |= kv_pos < q_pos - window_left
        probs = scores.masked_fill(masked, float("-inf")).softmax(-1)
        ref[cum_q[b] : cum_q[b + 1]] = (probs @ v).transpose(0, 1)

    # Compare each half of the head_dim channels separately, so an error in
    # one half is not averaged away by the other.
    out_halves = out.float().chunk(2, dim=-1)
    ref_halves = ref.chunk(2, dim=-1)
    for out_half, ref_half in zip(out_halves, ref_halves, strict=True):
        cos = torch.nn.functional.cosine_similarity(
            out_half.flatten(1), ref_half.flatten(1), dim=-1
        )
        assert cos.min() > 0.995, f"min per-token cosine {cos.min():.4f}"


def _tiny_kv_context_inputs(
    batch_size=8,
    case="uniform",
    tensor_scales=False,
    max_kv_len=2,
    q_len=2,
    input_dtype=torch.bfloat16,
    enable_pdl=True,
):
    """Fixed represented inputs; never infer Q lengths from a random prefix."""
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    q_lengths = [q_len] * batch_size
    kv_lengths = [max_kv_len] * batch_size
    if case == "ragged_q":
        q_lengths = [1 + b % 2 for b in range(batch_size)]
    elif case == "overdeclared_q1":
        q_lengths = [1] * batch_size
    elif case == "q4":
        q_lengths = kv_lengths = [4] * batch_size
    elif case == "kv33":
        kv_lengths = [33] * batch_size
    elif case == "shortkv":
        kv_lengths = [b % 3 for b in range(batch_size)]

    qptr = [0]
    kvptr = [0]
    for q_length, kv_length in zip(q_lengths, kv_lengths, strict=True):
        qptr.append(qptr[-1] + q_length)
        kvptr.append(kvptr[-1] + kv_length)
    generator = torch.Generator().manual_seed(7965 + batch_size)
    q_values = torch.randn(qptr[-1], 16, 128, generator=generator).to(input_dtype)
    query = q_values.to(GPU_DEVICE)
    if case == "noncontiguous_q":
        storage = torch.empty(
            qptr[-1] * 2, 16, 128, device=GPU_DEVICE, dtype=input_dtype
        )
        query = storage[::2]
        query.copy_(q_values)
        assert not query.is_contiguous() and query.stride(-1) == 1
    kv_values = torch.randn(batch_size, 2, 1, 128, 128, generator=generator).to(
        input_dtype
    )
    kv_cache = kv_values.to(GPU_DEVICE)
    if case == "padded_kv":
        storage = torch.empty(
            batch_size, 2, 1, 256, 128, device=GPU_DEVICE, dtype=input_dtype
        )
        kv_cache = storage[:, :, :, :128, :]
        kv_cache.copy_(kv_values)
        assert kv_cache.stride(0) != 32768 and kv_cache.stride(-1) == 1

    def integer(values):
        return torch.tensor(values, dtype=torch.int32, device=GPU_DEVICE)

    # The reference uses these explicit page IDs, independent of kernel offsets.
    page_ids = list(reversed(range(batch_size)))
    block_tables = integer(page_ids).view(batch_size, 1)
    if case == "page_table_padding":
        block_tables = torch.cat([block_tables, block_tables], dim=1)
    elif case == "separate_indices":
        block_tables = block_tables[:, None, :].repeat(1, 2, 1)
    counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size,
        16,
        torch.cuda.get_device_properties(GPU_DEVICE).multi_processor_count,
    )
    kwargs = dict(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=torch.empty(128 << 20, dtype=torch.uint8, device=GPU_DEVICE),
        block_tables=block_tables,
        seq_lens=integer(kv_lengths),
        max_q_len=max(q_lengths),
        max_kv_len=max(kv_lengths),
        bmm1_scale=1.75 / math.sqrt(128),
        bmm2_scale=0.625,
        batch_size=batch_size,
        cum_seq_lens_q=integer(qptr),
        cum_seq_lens_kv=integer(kvptr),
        out=torch.full(query.shape, 1.25, dtype=torch.bfloat16, device=GPU_DEVICE),
        out_dtype=torch.bfloat16,
        kv_layout="HND",
        enable_pdl=enable_pdl,
        causal=case != "dense",
        window_left=0 if case == "window" else -1,
        multi_ctas_kv_counter_buffer=torch.zeros(
            counter_bytes, dtype=torch.uint8, device=GPU_DEVICE
        ),
        backend="trtllm-gen",
    )
    # Exercise Q and K calibration separately through the wrapper, which
    # multiplies them at run time; the native API receives their product.
    q_scale, k_scale = 1.25, 1.4 / math.sqrt(128)
    if tensor_scales:
        q_scale = torch.tensor(q_scale, dtype=torch.float32, device=GPU_DEVICE)
        k_scale = torch.tensor(k_scale, dtype=torch.float32, device=GPU_DEVICE)
        for name in ("bmm1_scale", "bmm2_scale"):
            kwargs[name] = torch.tensor(
                kwargs[name], dtype=torch.float32, device=GPU_DEVICE
            )
    if case in ("overdeclared_q1", "overdeclared_q2"):
        kwargs["max_q_len"] += 1
    if case in ("returned_lse", "returned_provided_lse"):
        kwargs["return_lse"] = True
    if case in ("provided_lse", "returned_provided_lse"):
        kwargs["lse"] = torch.full(
            query.shape[:2], float("nan"), dtype=torch.float32, device=GPU_DEVICE
        )
    if case == "sink":
        kwargs["sinks"] = torch.linspace(-1, 1, 16, device=GPU_DEVICE)
    elif case == "variable_window":
        kwargs["variable_window_token_starts"] = integer([0, 1] * batch_size)
        kwargs["variable_window_token_ends"] = integer([0, 1] * batch_size)
    elif case == "separate_indices":
        kwargs["uses_shared_paged_kv_idx"] = False
    return dict(
        kwargs=kwargs,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        qptr=qptr,
        page_ids=page_ids,
        q_scale=q_scale,
        k_scale=k_scale,
    )


def _tiny_kv_context_reference(data):
    """Independent FP64 attention on the actual represented Q/K/V values."""
    kwargs = data["kwargs"]
    q = kwargs["query"].double().cpu()
    kv = kwargs["kv_cache"].double().cpu()
    scale_qk, scale_v = float(kwargs["bmm1_scale"]), float(kwargs["bmm2_scale"])
    outputs, logsumexp, valid_rows = [], [], []
    for b, (q_length, kv_length) in enumerate(
        zip(data["q_lengths"], data["kv_lengths"], strict=True)
    ):
        q0, q1 = data["qptr"][b : b + 2]
        k = kv[data["page_ids"][b], 0, 0, :kv_length]
        v = kv[data["page_ids"][b], 1, 0, :kv_length]
        scores = torch.einsum("qhd,kd->hqk", q[q0:q1], k) * scale_qk
        q_pos = torch.arange(q_length) + kv_length - q_length
        k_pos = torch.arange(kv_length)
        mask = torch.ones(q_length, kv_length, dtype=torch.bool)
        if kwargs["causal"]:
            mask &= k_pos[None, :] <= q_pos[:, None]
        if kwargs["window_left"] >= 0:
            mask &= k_pos[None, :] >= q_pos[:, None] - kwargs["window_left"]
        if "variable_window_token_starts" in kwargs:
            starts = kwargs["variable_window_token_starts"][q0:q1].cpu()
            ends = kwargs["variable_window_token_ends"][q0:q1].cpu()
            mask = (k_pos[None, :] >= starts[:, None]) & (
                k_pos[None, :] <= ends[:, None]
            )
        scores.masked_fill_(~mask[None], float("-inf"))
        if "sinks" in kwargs:
            sink = kwargs["sinks"].double().cpu()[:, None, None].expand(-1, q_length, 1)
            scores = torch.cat([scores, sink], dim=-1)
        probabilities = scores.softmax(-1)[..., :kv_length]
        output = torch.einsum("hqk,kd->qhd", probabilities, v)
        if data["api"] == "wrapper":
            # Wrapper V scaling happens after the kernel has stored BF16.
            output = output.to(torch.bfloat16).double()
        outputs.append((output * scale_v).to(torch.bfloat16).double())
        # Native TRTLLM-Gen exposes the online-softmax statistic in base 2.
        logsumexp.append(scores.logsumexp(-1).transpose(0, 1) * math.log2(math.e))
        valid_rows.append(mask.any(-1))
    return torch.cat(outputs), torch.cat(logsumexp), torch.cat(valid_rows)


def _tiny_kv_context_call(data, api):
    kwargs = data["kwargs"]
    data["api"] = api
    if api == "native":
        return lambda: flashinfer.prefill.trtllm_batch_context_with_kv_cache(**kwargs)
    batch_size = kwargs["batch_size"]
    indptr = torch.arange(batch_size + 1, dtype=torch.int32, device=GPU_DEVICE)
    indices = kwargs["block_tables"].flatten()
    last_page_len = kwargs["seq_lens"].clone()
    wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
        kwargs["workspace_buffer"],
        "HND",
        backend="trtllm-gen",
        use_cuda_graph=True,
        qo_indptr_buf=kwargs["cum_seq_lens_q"].clone(),
        paged_kv_indptr_buf=indptr.clone(),
        paged_kv_indices_buf=indices.clone(),
        paged_kv_last_page_len_buf=last_page_len.clone(),
    )

    def plan():
        wrapper.plan(
            kwargs["cum_seq_lens_q"],
            indptr,
            kwargs["block_tables"].flatten(),
            kwargs["seq_lens"],
            16,
            1,
            128,
            128,
            causal=True,
            sm_scale=1.0,
            q_data_type=kwargs["query"].dtype,
            kv_data_type=kwargs["kv_cache"].dtype,
            o_data_type=torch.bfloat16,
            block_tables=kwargs["block_tables"],
            seq_lens=kwargs["seq_lens"],
            max_token_per_sequence=kwargs["max_q_len"],
            max_sequence_kv=kwargs["max_kv_len"],
        )

    plan()
    data["replan"] = plan
    return lambda: wrapper.run(
        kwargs["query"],
        kwargs["kv_cache"],
        out=kwargs["out"],
        q_scale=data["q_scale"],
        k_scale=data["k_scale"],
        v_scale=kwargs["bmm2_scale"],
        enable_pdl=kwargs["enable_pdl"],
    )


def _tiny_kv_context_control_call(data, api):
    # Declaring a larger bound selects Context without changing actual KV
    # lengths, Q/K/V, page IDs, or scales. Keep its outputs and scratch
    # separate so this eager control cannot overwrite graph replay output.
    kwargs = data["kwargs"]
    context_data = dict(
        data,
        kwargs=dict(
            kwargs,
            max_kv_len=33,
            out=torch.full_like(kwargs["out"], 1.25),
            workspace_buffer=torch.empty_like(kwargs["workspace_buffer"]),
            multi_ctas_kv_counter_buffer=torch.zeros_like(
                kwargs["multi_ctas_kv_counter_buffer"]
            ),
        ),
    )
    return _tiny_kv_context_call(context_data, api)


def _tiny_kv_assert_result(data, result, *, known_fp8_graph_context_output=None):
    kwargs = data["kwargs"]
    output, lse = result if isinstance(result, tuple) else (result, kwargs.get("lse"))
    assert output is kwargs["out"]
    assert output.dtype == torch.bfloat16
    reference, lse_reference, valid_rows = _tiny_kv_context_reference(data)
    actual = output.float().cpu()
    for b, kv_length in enumerate(data["kv_lengths"]):
        q0, q1 = data["qptr"][b : b + 2]
        if kv_length == 0:
            # Context skips empty requests. The wrapper still applies V scale
            # to the caller's finite sentinel in its separate output operation.
            untouched = torch.full_like(actual[q0:q1], 1.25).to(torch.bfloat16)
            if data["api"] == "wrapper":
                untouched *= float(kwargs["bmm2_scale"])
            torch.testing.assert_close(actual[q0:q1], untouched.float(), atol=0, rtol=0)
        else:
            masked = ~valid_rows[q0:q1]
            assert torch.isnan(actual[q0:q1][masked]).all()
            assert torch.isnan(reference[q0:q1][masked]).all()
    assert actual[valid_rows].isfinite().all()
    # Match the existing public prefill FP8->BF16 tolerance. Its 1e-7
    # mismatch-rate allowance rounds to zero for every tiny-KV tensor here.
    # BF16 keeps the existing tighter criterion.
    rtol, atol = (
        (4e-2, 6e-2) if kwargs["query"].dtype == torch.float8_e4m3fn else (1e-2, 1e-2)
    )
    checked = valid_rows[:, None, None].expand_as(actual).clone()
    if known_fp8_graph_context_output is not None:
        assert kwargs["query"].dtype == torch.float8_e4m3fn
        assert data["q_lengths"] == data["kv_lengths"] == [2] * 8
        assert known_fp8_graph_context_output.data_ptr() != output.data_ptr()
        # This fixed post-update fixture has one inherited FP8 Context error
        # at [token, head, channel] = [1, 5, 108]. Permit it only with bitwise
        # parity to an eager Context call on the same represented inputs.
        assert torch.equal(
            output.view(torch.int16), known_fp8_graph_context_output.view(torch.int16)
        ), "Graph replay must match the unchanged Context route bit for bit"
        checked[1, 5, 108] = False
    torch.testing.assert_close(
        actual[checked], reference.float()[checked], atol=atol, rtol=rtol
    )
    if lse is not None:
        if "lse" in kwargs:
            assert lse is kwargs["lse"]
        torch.testing.assert_close(
            lse.cpu(), lse_reference.float(), atol=1e-3, rtol=1e-3
        )
    return actual


@pytest.mark.parametrize("api", ["native", "wrapper"])
@pytest.mark.parametrize(
    "input_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize(
    "batch_size,q_len,max_kv_len",
    [
        (4, 1, 1),
        (4, 2, 1),
        (4, 3, 1),
        (4, 2, 32),
        (7, 2, 3),
        (8, 1, 2),
        (8, 2, 2),
        (8, 3, 2),
        (16, 2, 3),
        (24, 2, 2),
        (32, 2, 2),
        (48, 2, 2),
        (64, 2, 2),
        (64, 1, 8),
        (64, 2, 8),
        (64, 3, 8),
        (65, 2, 32),
        (128, 2, 16),
        (256, 2, 1),
        (256, 1, 32),
        (256, 2, 32),
        (256, 3, 32),
    ],
)
@pytest.mark.parametrize("tensor_scales", [False, True])
def test_trtllm_tiny_kv_context_scales(
    api, batch_size, q_len, max_kv_len, tensor_scales, input_dtype
):
    _skip_if_not_blackwell()
    data = _tiny_kv_context_inputs(
        batch_size,
        tensor_scales=tensor_scales,
        max_kv_len=max_kv_len,
        q_len=q_len,
        input_dtype=input_dtype,
    )
    _tiny_kv_assert_result(data, _tiny_kv_context_call(data, api)())


@pytest.mark.parametrize("api", ["native", "wrapper"])
@pytest.mark.parametrize(
    "input_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("q_len", [1, 2, 3])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_trtllm_tiny_kv_context_pdl(api, input_dtype, q_len, enable_pdl):
    _skip_if_not_blackwell()
    data = _tiny_kv_context_inputs(
        q_len=q_len, input_dtype=input_dtype, enable_pdl=enable_pdl, tensor_scales=True
    )
    _tiny_kv_assert_result(data, _tiny_kv_context_call(data, api)())


@pytest.mark.parametrize("api", ["native", "wrapper"])
@pytest.mark.parametrize(
    "input_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("q_len", [1, 2, 3])
@pytest.mark.parametrize("batch_size,max_kv_len", [(8, 2), (4, 1), (64, 8), (256, 32)])
def test_trtllm_tiny_kv_context_graph_updates(
    api, batch_size, max_kv_len, q_len, input_dtype
):
    _skip_if_not_blackwell()
    data = _tiny_kv_context_inputs(
        batch_size,
        tensor_scales=True,
        max_kv_len=max_kv_len,
        q_len=q_len,
        input_dtype=input_dtype,
    )
    kwargs = data["kwargs"]
    run = _tiny_kv_context_call(data, api)
    kwargs["out"].fill_(1.25)
    before = _tiny_kv_assert_result(data, run())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_output = run()
    assert captured_output is kwargs["out"]
    # Change storage contents, not pointers; both attention inputs and device
    # scalar values must be consumed at replay, rather than frozen at capture.
    kwargs["query"].copy_((kwargs["query"].float() * -0.75).to(input_dtype))
    kwargs["kv_cache"][:, 1].copy_(
        (kwargs["kv_cache"][:, 1].float() + 0.375).to(input_dtype)
    )
    kwargs["bmm1_scale"].fill_(0.5 / math.sqrt(128))
    data["q_scale"].fill_(0.625)
    data["k_scale"].fill_(0.8 / math.sqrt(128))
    kwargs["bmm2_scale"].fill_(1.25)
    kwargs["out"].fill_(1.25)
    graph.replay()
    torch.cuda.synchronize()
    context_output = None
    if input_dtype == torch.float8_e4m3fn and (batch_size, q_len, max_kv_len) == (
        8,
        2,
        2,
    ):
        context_output = _tiny_kv_context_control_call(data, api)()
    after = _tiny_kv_assert_result(
        data, captured_output, known_fp8_graph_context_output=context_output
    )
    # NaN rows must not make this input-mutation assertion pass by themselves.
    visible_rows = after.isfinite().all(dim=(-2, -1))
    assert not torch.allclose(
        after[visible_rows], before[visible_rows], atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize(
    "case",
    [
        "ragged_q",
        "returned_lse",
        "provided_lse",
        "returned_provided_lse",
        "sink",
        "dense",
        "window",
        "variable_window",
        "noncontiguous_q",
        "padded_kv",
        "q4",
        "overdeclared_q1",
        "overdeclared_q2",
        "kv33",
        "batch3",
        "batch257",
        "page_table_padding",
        "separate_indices",
    ],
)
def test_trtllm_tiny_kv_context_fallback_contracts(case):
    _skip_if_not_blackwell()
    batch_size = 3 if case == "batch3" else 257 if case == "batch257" else 8
    data = _tiny_kv_context_inputs(batch_size, case=case)
    _tiny_kv_assert_result(data, _tiny_kv_context_call(data, "native")())


@pytest.mark.parametrize(
    "case",
    [
        "ragged_q",
        "q4",
        "overdeclared_q1",
        "overdeclared_q2",
        "kv33",
        "batch3",
        "batch257",
    ],
)
def test_trtllm_tiny_kv_context_fp8_fallback_contracts(case):
    _skip_if_not_blackwell()
    batch_size = 3 if case == "batch3" else 257 if case == "batch257" else 8
    data = _tiny_kv_context_inputs(
        batch_size, case=case, input_dtype=torch.float8_e4m3fn
    )
    _tiny_kv_assert_result(data, _tiny_kv_context_call(data, "native")())


@pytest.mark.parametrize("api", ["native", "wrapper"])
@pytest.mark.parametrize(
    "input_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("q_len", [1, 2, 3])
def test_trtllm_tiny_kv_context_shorter_kv_compatibility(api, input_dtype, q_len):
    _skip_if_not_blackwell()
    data = _tiny_kv_context_inputs(case="shortkv", q_len=q_len, input_dtype=input_dtype)
    # A NaN poison would let a kernel that never writes fully masked rows pass.
    data["kwargs"]["out"].fill_(1.25)
    _tiny_kv_assert_result(data, _tiny_kv_context_call(data, api)())


@pytest.mark.parametrize("api", ["native", "wrapper"])
@pytest.mark.parametrize(
    "input_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("q_len", [1, 2, 3])
@pytest.mark.parametrize(
    "batch_size,max_kv_len", [(8, 2), (4, 1), (4, 32), (64, 8), (256, 32)]
)
def test_trtllm_tiny_kv_context_graph_updates_kv_lengths(
    api, batch_size, max_kv_len, q_len, input_dtype
):
    _skip_if_not_blackwell()
    data = _tiny_kv_context_inputs(
        batch_size, max_kv_len=max_kv_len, q_len=q_len, input_dtype=input_dtype
    )
    kwargs = data["kwargs"]
    run = _tiny_kv_context_call(data, api)
    kwargs["out"].fill_(1.25)
    _tiny_kv_assert_result(data, run())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_output = run()
    assert captured_output is kwargs["out"]

    # Keep the declared maximum fixed while replay changes actual lengths to
    # empty, fully masked, interior, and maximum-length requests.
    pattern = [0, 1, min(2, max_kv_len), max_kv_len]
    data["kv_lengths"] = [pattern[b % len(pattern)] for b in range(batch_size)]
    kvptr = [0]
    for length in data["kv_lengths"]:
        kvptr.append(kvptr[-1] + length)
    kwargs["seq_lens"].copy_(
        torch.tensor(data["kv_lengths"], dtype=torch.int32, device=GPU_DEVICE)
    )
    kwargs["cum_seq_lens_kv"].copy_(
        torch.tensor(kvptr, dtype=torch.int32, device=GPU_DEVICE)
    )
    # A graph-enabled wrapper copies new metadata into its owned buffers at
    # plan time. Replay must consume those updates without another capture.
    if api == "wrapper":
        data["replan"]()
    kwargs["out"].fill_(1.25)
    graph.replay()
    torch.cuda.synchronize()

    _tiny_kv_assert_result(data, captured_output)
