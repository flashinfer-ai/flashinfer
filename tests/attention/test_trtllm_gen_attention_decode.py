import inspect
import math
import os
import re
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Union

import pytest
import torch
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)
from tests.quantization.test_helpers.utils_fp4 import (
    cast_from_fp4,
    recover_swizzled_scales,
    ref_fp4_quant,
)
from tests.attention.test_helpers.test_helpers import (
    assert_close_with_mismatch_tolerance,
)
import einops
from tests.attention.test_helpers.sink_attention_reference import sink_attention_unified
from flashinfer.fp4_quantization import nvfp4_quantize_paged_kv_cache

import flashinfer
from flashinfer.utils import (
    FP4Tensor,
    _get_trtllm_gen_workspace_counter_buffer,
    ceil_div,
    get_compute_capability,
    get_device_sm_count,
    get_trtllm_gen_multi_ctas_kv_counter_bytes,
    round_up,
)

pytestmark = pytest.mark.long_running

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
    "nvfp4": "nvfp4",
}

GPU_DEVICE = "cuda:0"

global_workspace_buffer = None  # can.be empty initialized
global_trtllm_gen_fmha_workspace_buffer = None
workspace_size = 256 * 1024 * 1024

# Size of the guard region we zero past the softmax slab.
TRTLLM_GEN_WORKSPACE_CHECK_BYTES = 1 * 1024 * 1024
_WORKSPACE_COUNTERS_ATTR = "_flashinfer_trtllm_gen_multi_ctas_kv_counter_buffers"


def _trtllm_gen_softmax_slab_bytes(
    num_qo_heads: int, batch_size: int, max_q_len: int
) -> int:
    """Upper bound matching the C++ launcher's tile-aware sizing.

    The C++ launcher allocates ``sizeof(float2) * softmax_slots`` bytes, i.e. 8 bytes per
    slot, where ``softmax_slots = num_qo_heads * batch_size * round_up(max_q_len, 256)``.
    """
    rounded_max_q_len = ((max_q_len + 255) // 256) * 256
    return 8 * num_qo_heads * batch_size * rounded_max_q_len  # sizeof(float2) == 8


def trtllm_gen_workspace_softmax_end_bytes_context(
    num_qo_heads: int, batch_size: int, max_q_len: int
) -> int:
    """End offset of the softmax slab in the context-mode workspace layout [softmax|scratch].

    Context mode does not reserve the 8MB counter prefix that generation mode uses, so the
    softmax slab starts at workspace offset 0.
    """
    return _trtllm_gen_softmax_slab_bytes(num_qo_heads, batch_size, max_q_len)


def trtllm_gen_workspace_softmax_end_bytes_decode(
    num_qo_heads: int, batch_size: int, max_q_len: int
) -> int:
    """End offset of the softmax slab in the generation-mode workspace layout [softmax|scratch]."""
    return _trtllm_gen_softmax_slab_bytes(num_qo_heads, batch_size, max_q_len)


def _skip_if_not_blackwell() -> None:
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 10:
        pytest.skip(
            "Dynamic tokensPerPage tests require SM100 or SM103 Blackwell GPUs."
        )


def flip_coin(*args, **kwargs):
    # Use any test parameters to deterministically decide branch
    # This makes test configurations go through different paths
    param_tuple = args + tuple(sorted(kwargs.items()))
    hash_value = hash(param_tuple)
    return (hash_value % 2) == 0


def to_float8(x: torch.Tensor, dtype: torch.dtype = torch.float8_e4m3fn):
    finfo = torch.finfo(dtype)
    min_val, max_val = x.aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-12)
    scale = finfo.max / amax * 0.1
    x_scl_sat = (x * scale).clamp(min=finfo.min, max=finfo.max)
    return x_scl_sat.to(dtype), scale.float().reciprocal()


def generate_seq_lens_prefill(batch_size: int, max_q_len: int, max_in_kv_len: int):
    q_lens = torch.randint(1, max_q_len + 1, (batch_size,), dtype=torch.int32)
    q_lens[-1] = max_q_len
    in_kv_lens = torch.randint(0, max_in_kv_len + 1, (batch_size,), dtype=torch.int)
    in_kv_lens[-1] = max_in_kv_len
    seq_lens = q_lens + in_kv_lens
    return q_lens, in_kv_lens, seq_lens


def generate_seq_lens_decode(
    batch_size: int,
    q_len_per_req: int | None,
    max_in_kv_len: int,
    max_q_len: int | None,
):
    if q_len_per_req is not None:
        assert max_q_len is None, "Can not specify both q_len_per_req and max_q_len."
        q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)
    else:
        assert max_q_len is not None, "Must specify either q_len_per_req or max_q_len."
        q_lens = torch.randint(1, max_q_len + 1, (batch_size,), dtype=torch.int32)
    in_kv_lens = torch.randint(0, max_in_kv_len + 1, (batch_size,), dtype=torch.int)
    in_kv_lens[-1] = max_in_kv_len
    seq_lens = q_lens + in_kv_lens
    return q_lens, in_kv_lens, seq_lens


def generate_cumsum_lens(lens: torch.Tensor):
    return torch.cat(
        [
            torch.tensor([0], dtype=torch.int32, device=GPU_DEVICE),
            torch.cumsum(lens.to(GPU_DEVICE), dim=0, dtype=torch.int32),
        ]
    )


def create_query_tensor(
    q_lens: torch.Tensor, num_qo_heads: int, head_dim: int, q_dtype: str
):
    q = torch.randn(
        int(torch.sum(q_lens).item()),
        num_qo_heads,
        head_dim,
        dtype=torch.bfloat16 if q_dtype == "fp8" else DTYPE_MAP[q_dtype],
        device=GPU_DEVICE,
    )
    if q_dtype == "fp8":
        q, q_scale = to_float8(q)
        # Reference implementation have functional issue or low precision with fp8, use bfloat16 and fake-quantization instead.
        ref_q = q.bfloat16() * q_scale
    else:
        q_scale = 1.0
        ref_q = q

    return q, q_scale, ref_q


def create_kv_cache(
    batch_size: int,
    seq_lens: torch.Tensor,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: str,
    ref_kv_dtype: str,
    kv_layout: str = "HND",
):
    # Create separate K and V caches
    max_seq_len = torch.max(seq_lens).item()
    num_pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_pages = num_pages_per_seq * batch_size
    ref_kv_dtype_torch = DTYPE_MAP[ref_kv_dtype]
    if kv_dtype not in ("fp8", "nvfp4"):
        assert kv_dtype == ref_kv_dtype, (
            "kv_dtype and ref_kv_dtype must be the same for non-fp8/nvfp4 kv_cache"
        )

    # Create cache with appropriate layout
    if kv_layout == "HND":
        # HND layout: [num_pages, num_kv_heads, page_size, head_dim]
        k_cache = torch.randn(
            num_pages,
            num_kv_heads,
            page_size,
            head_dim,
            dtype=ref_kv_dtype_torch,
            device=GPU_DEVICE,
        )
        v_cache = torch.randn(
            num_pages,
            num_kv_heads,
            page_size,
            head_dim,
            dtype=ref_kv_dtype_torch,
            device=GPU_DEVICE,
        )
    else:  # NHD layout
        # NHD layout: [num_pages, page_size, num_kv_heads, head_dim]
        k_cache = torch.randn(
            num_pages,
            page_size,
            num_kv_heads,
            head_dim,
            dtype=ref_kv_dtype_torch,
            device=GPU_DEVICE,
        )
        v_cache = torch.randn(
            num_pages,
            page_size,
            num_kv_heads,
            head_dim,
            dtype=ref_kv_dtype_torch,
            device=GPU_DEVICE,
        )

    kv_cache_sf = None
    # Convert K and V separately to fp8 if needed
    if kv_dtype == "fp8":
        k_cache, k_scale = to_float8(k_cache)
        v_cache, v_scale = to_float8(v_cache)
        # use high precision and fake-quantization for reference to avoid precision/functional issue
        ref_kv_cache = torch.stack(
            [
                k_cache.to(ref_kv_dtype_torch) * k_scale,
                v_cache.to(ref_kv_dtype_torch) * v_scale,
            ],
            dim=1,
        )
        kv_cache = torch.stack([k_cache, v_cache], dim=1)
    elif kv_dtype == "nvfp4":
        # Add outlier channels to stress per-block scaling.
        outlier_start = head_dim // 4
        outlier_end = outlier_start + min(16, head_dim // 8)
        k_cache[..., outlier_start:outlier_end] *= 30.0
        v_cache[..., outlier_start:outlier_end] *= 2.0
        # Reference is the unquantized BF16 data (with outliers applied)
        ref_kv_cache = torch.stack([k_cache, v_cache], dim=1)
        kv_cache, kv_cache_sf, k_scale, v_scale = nvfp4_quantize_paged_kv_cache(
            k_cache, v_cache, kv_layout=kv_layout
        )
    else:
        k_scale = v_scale = 1.0
        ref_kv_cache = torch.stack([k_cache, v_cache], dim=1)
        kv_cache = torch.stack([k_cache, v_cache], dim=1)

    return kv_cache, k_scale, v_scale, ref_kv_cache, kv_cache_sf


def create_page_table(batch_size: int, seq_lens: torch.Tensor, page_size: int):
    page_per_seq = (seq_lens + page_size - 1) // page_size
    max_num_pages_per_seq = int(torch.max(page_per_seq).item())

    # Generate random but unique page IDs for all sequences
    total_pages_needed = int(torch.sum(page_per_seq).item())
    all_page_ids = torch.randperm(
        total_pages_needed, dtype=torch.int32, device=GPU_DEVICE
    )

    # Generate unique page IDs for all sequences
    page_tables = torch.zeros(
        (batch_size, max_num_pages_per_seq), dtype=torch.int32, device=GPU_DEVICE
    )

    # Populate page tables and track page assignments
    page_id = 0
    for i in range(batch_size):
        num_pages_needed = page_per_seq[i]
        page_tables[i, :num_pages_needed] = all_page_ids[
            page_id : page_id + num_pages_needed
        ]
        page_id += num_pages_needed
    return page_tables, all_page_ids, page_per_seq


def prepare_paged_kv_for_kernel(
    kv_cache: Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]],
    page_table: torch.Tensor,
    uses_shared_paged_kv_idx: bool,
    kv_cache_sf: Union[tuple[torch.Tensor, torch.Tensor], None] = None,
) -> tuple[
    Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
    Union[tuple[torch.Tensor, torch.Tensor], None],
]:
    """Convert shared-page KV cache layout to separate-page layout for TRT-LLM.

    When uses_shared_paged_kv_idx is True (FlashInfer/vLLM style), returns the
    original tensors unchanged.

    When False (TRT-LLM style), interleaves K and V pages so original page p
    becomes K at index 2*p and V at 2*p+1, and builds a
    [batch_size, 2, maxPages] page table where dim 1 distinguishes K (0) and V (1).
    Returns the reshaped cache as a (cache, cache) tuple so both K and V share
    the same base pointer.  Block scales, if provided, are interleaved the same
    way since the kernel uses the same page indices to access them.

    Returns:
        (kv_cache_arg, page_table, kv_cache_sf) ready to pass to the kernel.
    """
    if uses_shared_paged_kv_idx:
        return kv_cache, page_table, kv_cache_sf

    def _interleave_kv(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Stack [num_pages,...] K and V along dim-1 then flatten to [2*num_pages,...]."""
        return torch.stack([k, v], dim=1).reshape(k.shape[0] * 2, *k.shape[1:])

    if isinstance(kv_cache, tuple):
        k_cache, v_cache = kv_cache
        interleaved = _interleave_kv(k_cache, v_cache)
    else:
        num_pages = kv_cache.shape[0]
        interleaved = kv_cache.reshape(num_pages * 2, *kv_cache.shape[2:])

    trtllm_page_table = torch.stack([2 * page_table, 2 * page_table + 1], dim=1)

    if kv_cache_sf is not None:
        k_sf, v_sf = kv_cache_sf
        interleaved_sf = _interleave_kv(k_sf, v_sf)
        kv_cache_sf = (interleaved_sf, interleaved_sf)

    return (interleaved, interleaved), trtllm_page_table, kv_cache_sf


def flatten_paged_kv(
    ref_kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
    kv_last_page_len: torch.Tensor,
    kv_layout: str = "HND",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build flat K/V and token-level indptr from paged KV cache and page table."""
    device = ref_kv_cache.device
    batch_size = int(page_table.shape[0])
    num_pages_per_seq = int(page_table.shape[1])

    # Vectorized page gather for flattening.
    seq_lens_dev = seq_lens.to(device)
    pages = ref_kv_cache[page_table.reshape(-1).long()]  # [B*P, 2, ...]
    if kv_layout == "HND":
        # page layout: [num_kv_heads, page_size, head_dim]
        k_tokens = einops.rearrange(
            pages[:, 0], "(b p) h s d -> b (p s) h d", b=batch_size
        )
        v_tokens = einops.rearrange(
            pages[:, 1], "(b p) h s d -> b (p s) h d", b=batch_size
        )
    else:  # NHD layout
        # page layout: [page_size, num_kv_heads, head_dim]
        k_tokens = einops.rearrange(
            pages[:, 0], "(b p) s h d -> b (p s) h d", b=batch_size
        )
        v_tokens = einops.rearrange(
            pages[:, 1], "(b p) s h d -> b (p s) h d", b=batch_size
        )
    token_idx = torch.arange(num_pages_per_seq * page_size, device=device)
    valid = token_idx.unsqueeze(0) < seq_lens_dev.unsqueeze(1)  # [B, P*page_size]
    k_flat = k_tokens[valid]
    v_flat = v_tokens[valid]
    kv_indptr_tokens = torch.cat(
        [
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.cumsum(seq_lens, dim=0, dtype=torch.int32),
        ]
    )
    return k_flat, v_flat, kv_indptr_tokens


def create_workspace_buffers(device: torch.device):
    # Lazily initialize and reuse global workspace buffers
    global global_workspace_buffer, global_trtllm_gen_fmha_workspace_buffer
    if global_workspace_buffer is None:
        global_workspace_buffer = torch.empty(
            workspace_size, dtype=torch.int8, device=device
        )
    if global_trtllm_gen_fmha_workspace_buffer is None:
        global_trtllm_gen_fmha_workspace_buffer = torch.empty(
            workspace_size, dtype=torch.int8, device=device
        )
    return global_trtllm_gen_fmha_workspace_buffer, global_workspace_buffer


def create_output(
    q: torch.Tensor, o_dtype: str, create_out_tensor: bool, create_out_dtype: bool
):
    if o_dtype == "fp8":
        o_scale = torch.rand(1).item() * 0.5 + 0.5  # Scale range: 0.5 ~ 1.0
    else:
        o_scale = 1.0
    o_sf_scale = (
        300 if o_dtype == "nvfp4" else None
    )  # choose a value to make error smaller by testing.
    o_sf_vec_size = 16 if o_dtype == "nvfp4" else None

    if create_out_tensor:
        if o_dtype == "nvfp4":
            fp4_out_shape = q.shape[:-1] + (ceil_div(q.shape[-1], 2),)

            extra_size = torch.randint(0, 256, (1,)).item()

            fp4_out_scale_shape = (
                round_up(q.shape[0] + extra_size, 128),
                round_up(q.shape[1] * q.shape[2] // o_sf_vec_size, 4),
            )

            out_scale_factor = torch.empty(
                fp4_out_scale_shape, dtype=torch.float8_e4m3fn, device=q.device
            )
            rounded_extra_size = fp4_out_scale_shape[0] - q.shape[0]
            o_sf_start_index = (
                torch.randint(0, rounded_extra_size, (1,)).item()
                if rounded_extra_size > 0
                else 0
            )
            out_data = torch.empty(fp4_out_shape, dtype=torch.uint8, device=q.device)
            out = FP4Tensor(out_data, out_scale_factor, o_sf_start_index)
        else:
            out = torch.empty_like(q, dtype=DTYPE_MAP[o_dtype])
    else:
        out = None
    out_dtype = DTYPE_MAP[o_dtype] if create_out_dtype else None
    return out, out_dtype, o_scale, o_sf_scale, o_sf_vec_size


def get_last_page_len(seq_lens, page_size):
    kv_last_page_len = seq_lens % page_size
    kv_last_page_len[kv_last_page_len == 0] = page_size
    return kv_last_page_len


def unpack_compare_nvfp4(
    output: FP4Tensor,
    output_ref: torch.Tensor,
    o_sf_scale: float,
    o_sf_vec_size: int,
    sf_rtol: float = 2e-1,
    sf_atol: float = 2e-1,
    rmse_tol: float = 0.3,
):
    output_ref, out_scale_factor_ref = ref_fp4_quant(
        output_ref, o_sf_scale, o_sf_vec_size
    )

    output_unpacked = cast_from_fp4(output.data)
    out_scale_factor = recover_swizzled_scales(
        output.scale,
        output_unpacked.shape[0],
        math.prod(list(output_unpacked.shape[1:])),
        o_sf_vec_size,
        output.scale_start_index,
    )

    torch.testing.assert_close(
        out_scale_factor.float().reshape(out_scale_factor_ref.shape),
        out_scale_factor_ref.float(),
        rtol=sf_rtol,
        atol=sf_atol,
    )
    rmse = torch.sqrt(torch.mean((output_unpacked.float() - output_ref.float()) ** 2))
    assert rmse.item() < rmse_tol
    return output_unpacked, output_ref


def generate_causal_mask(
    batch_size: int,
    q_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Generate causal attention mask for speculative decoding.

    Parameters
    ----------
    batch_size : int
        Batch size
    q_seq_len : int
        Query sequence length (number of speculative decoding tokens)
    device : torch.device
        Target device for the mask tensor

    Returns
    -------
    torch.Tensor
        Causal mask with shape [batch_size, q_seq_len, mask_size_per_row]
        where mask_size_per_row = divUp(q_seq_len, 32) * 2 (in uint16_t units).
        Data type: torch.uint16

    """
    num_packed_masks_per_token = (q_seq_len + 31) // 32

    q_indices = torch.arange(q_seq_len, device=device, dtype=torch.int32).unsqueeze(1)
    kv_indices = torch.arange(q_seq_len, device=device, dtype=torch.int32).unsqueeze(0)

    causal_bool_mask = kv_indices <= q_indices

    padded_seq_len = num_packed_masks_per_token * 32
    if padded_seq_len > q_seq_len:
        padding = torch.zeros(
            q_seq_len, padded_seq_len - q_seq_len, device=device, dtype=torch.bool
        )
        causal_bool_mask = torch.cat([causal_bool_mask, padding], dim=1)

    causal_bool_mask = causal_bool_mask.view(q_seq_len, num_packed_masks_per_token, 32)

    bit_positions = torch.tensor(
        [1 << i for i in range(32)], device=device, dtype=torch.int64
    )

    mask_uint32 = (
        (causal_bool_mask.to(torch.int64) * bit_positions).sum(dim=-1).to(torch.uint32)
    )

    mask_uint32 = (
        mask_uint32.unsqueeze(0)
        .expand(batch_size, q_seq_len, num_packed_masks_per_token)
        .contiguous()
    )

    mask_uint16 = mask_uint32.view(torch.uint16)

    return mask_uint16


def sdpa_paged_reference(
    ref_q: torch.Tensor,
    ref_kv_cache: torch.Tensor,
    q_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_layout: str,
    window_left: int,
):
    """Pure PyTorch SDPA reference for head dims unsupported by FlashInfer kernels.

    ref_kv_cache layout:
      HND: [num_pages, 2, num_kv_heads, page_size, head_dim]
      NHD: [num_pages, 2, page_size, num_kv_heads, head_dim]
    """
    sm_scale = 1.0 / (head_dim**0.5)
    batch_size = q_lens.shape[0]
    q_indptr = torch.cat(
        [
            torch.zeros(1, dtype=q_lens.dtype, device=q_lens.device),
            torch.cumsum(q_lens, dim=0),
        ]
    )
    outputs = []
    for b in range(batch_size):
        q_start = q_indptr[b].item()
        q_end = q_indptr[b + 1].item()
        q_b = ref_q[q_start:q_end]  # [q_len, num_qo_heads, head_dim]
        s_len = seq_lens[b].item()
        num_pages = (s_len + page_size - 1) // page_size

        # Gather KV from paged cache
        page_ids = page_table[b, :num_pages]
        kv_pages = ref_kv_cache[page_ids]
        k_pages = kv_pages[:, 0]  # K half
        v_pages = kv_pages[:, 1]  # V half

        if kv_layout == "HND":
            # k_pages: [num_pages, num_kv_heads, page_size, head_dim]
            # transpose to [num_pages, page_size, num_kv_heads, head_dim] then flatten pages
            k_flat = k_pages.permute(0, 2, 1, 3).reshape(-1, num_kv_heads, head_dim)[
                :s_len
            ]
            v_flat = v_pages.permute(0, 2, 1, 3).reshape(-1, num_kv_heads, head_dim)[
                :s_len
            ]
        else:  # NHD
            # k_pages: [num_pages, page_size, num_kv_heads, head_dim]
            k_flat = k_pages.reshape(-1, num_kv_heads, head_dim)[:s_len]
            v_flat = v_pages.reshape(-1, num_kv_heads, head_dim)[:s_len]

        # k_flat, v_flat: [s_len, num_kv_heads, head_dim]
        q_len = q_b.shape[0]
        head_grp = num_qo_heads // num_kv_heads

        # Expand KV for GQA: [s_len, num_qo_heads, head_dim]
        k_exp = (
            k_flat.unsqueeze(2)
            .expand(-1, num_kv_heads, head_grp, -1)
            .reshape(s_len, num_qo_heads, head_dim)
        )
        v_exp = (
            v_flat.unsqueeze(2)
            .expand(-1, num_kv_heads, head_grp, -1)
            .reshape(s_len, num_qo_heads, head_dim)
        )

        # Transpose to [num_qo_heads, seq_len, head_dim] for SDPA
        q_t = q_b.transpose(0, 1).float()  # [num_qo_heads, q_len, head_dim]
        k_t = k_exp.transpose(0, 1).float()  # [num_qo_heads, s_len, head_dim]
        v_t = v_exp.transpose(0, 1).float()  # [num_qo_heads, s_len, head_dim]

        # Build causal mask: query position i can attend to kv position j if j <= (s_len - q_len) + i
        kv_offset = s_len - q_len
        q_pos = torch.arange(q_len, device=q_b.device).unsqueeze(1) + kv_offset
        k_pos = torch.arange(s_len, device=q_b.device).unsqueeze(0)
        causal_mask = k_pos <= q_pos  # [q_len, s_len]
        if window_left >= 0:
            causal_mask = causal_mask & (q_pos - k_pos <= window_left)
        attn_mask = causal_mask.unsqueeze(0).expand(num_qo_heads, -1, -1)

        out_b = torch.nn.functional.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            attn_mask=attn_mask,
            scale=sm_scale,
        )
        outputs.append(
            out_b.transpose(0, 1).to(ref_q.dtype)
        )  # [q_len, num_qo_heads, head_dim]

    return torch.cat(outputs, dim=0)


def _test_trtllm_batch_decode(
    backend: str,
    kv_layout: str,
    batch_size: int,
    q_len_per_req: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    device_scale: bool = False,
    max_q_len: int | None = None,
    non_contiguous_query: bool = False,
    skips_softmax: bool = False,
    uses_shared_paged_kv_idx: bool = True,
    return_lse: bool | None = None,
    provide_lse: bool = False,
    use_bmm1_scale_log2: bool = False,
    reuse_multi_ctas_kv_counter_buffer: bool = False,
) -> None:
    """
    Common function for testing trtllm-gen decode.

    Combinations of parameters are tested in test_trtllm_batch_decode() and test_trtllm_batch_decode_...()
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))

    # Check GPU architecture requirements for different backends
    if backend == "trtllm-gen" and compute_capability[0] != 10:
        pytest.skip("trtllm-gen backend requires SM100 and SM103 GPUs.")
    if backend == "xqa" and compute_capability[0] < 9:
        pytest.skip("xqa backend requires SM90+ GPUs.")

    if backend == "xqa" and skips_softmax:
        pytest.skip("xqa backend does not support skips_softmax")

    if skips_softmax and q_dtype != kv_dtype:
        pytest.skip(
            "skips_softmax does not currently support Q and Kv types being different"
        )

    # xqa backend doesn't support nvfp4 output
    if backend == "xqa" and o_dtype == "nvfp4":
        pytest.skip("xqa backend does not support nvfp4 output")

    if backend == "xqa" and q_dtype == "fp8":
        pytest.skip("xqa backend only supports fp16 and bf16 query")

    # XQA backend doesn't support non-shared page indices
    if backend == "xqa" and not uses_shared_paged_kv_idx:
        pytest.skip("xqa backend does not support non-shared page indices")

    if backend == "trtllm-gen" and o_dtype == "fp8" and q_dtype != "fp8":
        pytest.skip("trtllm-gen backend only supports fp8 output for fp8 query")

    # NVFP4 KV cache constraints
    if kv_dtype == "nvfp4":
        if backend != "trtllm-gen":
            pytest.skip("NVFP4 KV cache only supported by trtllm-gen backend")
        if q_dtype != "fp8":
            pytest.skip("NVFP4 KV cache requires FP8 query")
        if o_dtype != "fp8":
            pytest.skip("NVFP4 KV cache only supports FP8 output")
        pass

    # Set up test parameters
    torch.manual_seed(0)

    # Generate random sequence lengths
    num_qo_heads = num_kv_heads * head_grp_size
    q_lens, in_kv_lens, seq_lens = generate_seq_lens_decode(
        batch_size, q_len_per_req, max_in_kv_len, max_q_len
    )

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

    kv_cache_arg, page_table_kernel, kv_cache_sf_kernel = prepare_paged_kv_for_kernel(
        kv_cache, page_table, uses_shared_paged_kv_idx, kv_cache_sf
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
        "indptr": kv_indptr,
        "indices": all_page_ids,
        "last_page_len": kv_last_page_len.to(GPU_DEVICE),
        "num_qo_heads": num_qo_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "page_size": page_size,
        "pos_encoding_mode": "NONE",
        "kv_data_type": ref_kv_cache.dtype,
        "q_data_type": ref_q.dtype,
        "window_left": window_left,
    }
    lse_ref = None
    sink = torch.rand(num_qo_heads, device=GPU_DEVICE, dtype=torch.float32) * 5
    if head_dim > 256:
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
        if q_len_per_req is not None and q_len_per_req == 1:
            wrapper_ref = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
                workspace_buffer_ref, kv_layout, use_tensor_cores=True
            )
            wrapper_ref.plan(**plan_params)
            output_ref, lse_ref = wrapper_ref.run(ref_q, ref_kv_cache, return_lse=True)

        else:
            # speculative decoding test
            wrapper_ref = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
                workspace_buffer_ref, kv_layout
            )
            plan_params_prefill = plan_params.copy()
            plan_params_prefill.update(
                {
                    "qo_indptr": q_indptr,
                    "paged_kv_indptr": plan_params_prefill.pop("indptr"),
                    "paged_kv_indices": plan_params_prefill.pop("indices"),
                    "paged_kv_last_page_len": plan_params_prefill.pop("last_page_len"),
                    "head_dim_qk": plan_params_prefill.pop("head_dim"),
                    "causal": True,
                    "logits_soft_cap": 0.0,
                }
            )
            wrapper_ref.plan(**plan_params_prefill)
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
            True,
            sm_scale,
            mode="varlen",
            batch_size=batch_size,
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr_tokens,
        )

    if q_len_per_req and q_len_per_req > 1:
        # only used for xqa speculative decoding
        mask = generate_causal_mask(batch_size, q_len_per_req, GPU_DEVICE)
    else:
        mask = None

    # Run decode function call with specified backend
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
    bmm1_scale_log2 = None
    if use_bmm1_scale_log2:
        if backend != "trtllm-gen":
            pytest.skip("bmm1_scale_log2 is only supported by trtllm-gen")
        raw_bmm1_scale = (
            float(bmm1_scale.item())
            if isinstance(bmm1_scale, torch.Tensor)
            else float(bmm1_scale)
        )
        bmm1_scale_workspace = torch.tensor(
            [raw_bmm1_scale, raw_bmm1_scale * math.log2(math.e)],
            device=GPU_DEVICE,
            dtype=torch.float32,
        )
        bmm1_scale_log2 = bmm1_scale_workspace.narrow(0, 1, 1)
        if isinstance(bmm1_scale, torch.Tensor):
            # Poison the tensor bmm1_scale so precedence is output-observable: the
            # result only matches the reference (computed from sm_scale above) if the
            # log2 override takes priority over this tensor. Safe because bmm1_scale
            # has no consumer after the API call under test.
            bmm1_scale = bmm1_scale * 7.0

    # Optionally make query non-contiguous for testing stride support
    if non_contiguous_query:
        q_input = make_query_non_contiguous(q, num_qo_heads, head_dim)
    else:
        q_input = q.contiguous()

    # Using a tiny threshold should give the same result as normal attention.
    skip_softmax_threshold_scale_factor = 1e-30 if skips_softmax else None

    # LSE is only wired through the trtllm-gen path; the xqa backend doesn't support it.
    check_lse = (
        backend == "trtllm-gen"
        and not enable_sink
        and not skips_softmax
        and o_dtype != "nvfp4"
        and kv_dtype != "nvfp4"
        and q_dtype != "fp8"
    )
    if (return_lse or provide_lse) and not check_lse:
        pytest.skip("LSE contract validation requires a reliable LSE reference")
    effective_return_lse = check_lse if return_lse is None else return_lse
    expects_lse = check_lse and (effective_return_lse or provide_lse)

    if max_q_len is not None:
        max_q_len_val = max_q_len
    elif q_len_per_req is not None:
        max_q_len_val = q_len_per_req
    else:
        max_q_len_val = torch.max(q_lens).item()

    provided_lse = None
    if expects_lse:
        provided_lse = (
            torch.full(
                (q.shape[0], num_qo_heads),
                float("nan"),
                device=GPU_DEVICE,
                dtype=torch.float32,
            )
            if provide_lse
            else None
        )
        softmax_end = trtllm_gen_workspace_softmax_end_bytes_decode(
            num_qo_heads, batch_size, max_q_len_val
        )
        guard_end = min(softmax_end + TRTLLM_GEN_WORKSPACE_CHECK_BYTES, workspace_size)
        workspace_buffer[softmax_end:guard_end].zero_()

    multi_ctas_kv_counter_buffer = None
    if reuse_multi_ctas_kv_counter_buffer:
        assert backend == "trtllm-gen"
        counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
            batch_size,
            num_qo_heads,
            get_device_sm_count(torch.device(GPU_DEVICE)),
        )
        multi_ctas_kv_counter_buffer = torch.zeros(
            counter_bytes, dtype=torch.uint8, device=GPU_DEVICE
        )

    output_and_lse = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        q_input,
        kv_cache_arg,
        workspace_buffer,
        page_table_kernel,
        seq_lens.to(GPU_DEVICE),
        torch.max(seq_lens).item(),
        bmm1_scale,
        bmm2_scale,
        window_left,  # window_left
        out=out,
        out_dtype=out_dtype,
        o_sf_scale=o_sf_scale,
        o_sf_vec_size=o_sf_vec_size,
        sinks=(sink if enable_sink else None),
        kv_layout=kv_layout,
        enable_pdl=enable_pdl,
        backend=backend,
        q_len_per_req=q_len_per_req,
        o_scale=o_scale,
        mask=mask,
        max_q_len=max_q_len if max_q_len is not None else None,
        cum_seq_lens_q=q_indptr if max_q_len is not None else None,
        skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        kv_cache_sf=kv_cache_sf_kernel,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
        lse=provided_lse,
        return_lse=effective_return_lse,
        bmm1_scale_log2=bmm1_scale_log2,
        multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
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
        assert lse_out.shape == (q.shape[0], num_qo_heads)
        assert torch.isfinite(lse_out).all(), (
            "trtllm-gen decode kernel produced non-finite LSE"
        )
        if lse_ref is not None:
            # Reference is computed on ref_q (with possibly different token count when padded);
            # compare on overlapping token slice.
            n = min(lse_out.shape[0], lse_ref.shape[0])
            lse_atol = 1.2e-2 if kv_dtype == "fp8" else 3e-3
            torch.testing.assert_close(
                lse_out[:n], lse_ref[:n].float(), rtol=1e-3, atol=lse_atol
            )
        softmax_end = trtllm_gen_workspace_softmax_end_bytes_decode(
            num_qo_heads, batch_size, max_q_len_val
        )
        guard_end = min(softmax_end + TRTLLM_GEN_WORKSPACE_CHECK_BYTES, workspace_size)
        assert (workspace_buffer[softmax_end:guard_end] == 0).all().item(), (
            "trtllm-gen decode kernel wrote past the softmax slab"
        )
    else:
        output = output_and_lse

    if o_dtype == "nvfp4":
        output, output_ref = unpack_compare_nvfp4(
            output, output_ref, o_sf_scale, o_sf_vec_size
        )
        assert o_scale == 1.0
        rtol, atol = 3e-1, 1e0
    elif q_dtype == "fp8" and o_dtype == "fp8":
        rtol, atol = 5e-2, 7e-2
    elif q_dtype == "fp8" and o_dtype in ["bf16", "fp16"]:
        rtol, atol = 4e-2, 7e-2
    else:
        rtol, atol = 1e-2, 1e-2

    if backend == "xqa" and kv_dtype == "fp8":
        atol = 1e-1
        rtol = 1e-1

    # NVFP4 KV cache has significant quantization error, especially with
    # outlier channels that create large per-block dynamic range.
    if kv_dtype == "nvfp4":
        rtol, atol = 5e-1, 5e-1

    # convert to float32 for fp8 is not supported by assert_close
    # relax rtol and atol for speculative decoding test
    if (q_len_per_req and q_len_per_req > 1) or (max_q_len and max_q_len > 1):
        rtol, atol = rtol * 2, atol * 2

    # NVFP4 KV cache has higher mismatch rate due to 4-bit quantization noise,
    # especially with outlier channels that stress per-block scaling.
    allowed_mismatch_rate = 0.10 if kv_dtype == "nvfp4" else 5e-5
    # Calculate max allowed mismatched elements based on tensor size
    total_elements = (output.float() * o_scale).numel()
    max_mismatched_elements = int(allowed_mismatch_rate * total_elements)

    assert_close_with_mismatch_tolerance(
        output.float() * o_scale,
        output_ref.float(),
        rtol=rtol,
        atol=atol,
        max_mismatched_elements=max_mismatched_elements,
    )

    if reuse_multi_ctas_kv_counter_buffer:
        assert multi_ctas_kv_counter_buffer is not None
        assert torch.count_nonzero(multi_ctas_kv_counter_buffer).item() == 0
        reused_out = torch.empty_like(output)

        def run_with_counter(counter):
            return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q_input,
                kv_cache_arg,
                workspace_buffer,
                page_table_kernel,
                seq_lens.to(GPU_DEVICE),
                torch.max(seq_lens).item(),
                bmm1_scale,
                bmm2_scale,
                window_left,
                out=reused_out,
                out_dtype=out_dtype,
                o_sf_scale=o_sf_scale,
                o_sf_vec_size=o_sf_vec_size,
                sinks=(sink if enable_sink else None),
                kv_layout=kv_layout,
                enable_pdl=enable_pdl,
                backend=backend,
                q_len_per_req=q_len_per_req,
                o_scale=o_scale,
                mask=mask,
                max_q_len=max_q_len if max_q_len is not None else None,
                cum_seq_lens_q=q_indptr if max_q_len is not None else None,
                skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
                kv_cache_sf=kv_cache_sf_kernel,
                uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
                bmm1_scale_log2=bmm1_scale_log2,
                multi_ctas_kv_counter_buffer=counter,
            )

        expected = output.float() * o_scale
        assert torch.isfinite(expected).all()
        cached = None
        for counter in (
            multi_ctas_kv_counter_buffer,
            None,
            None,
            multi_ctas_kv_counter_buffer,
        ):
            before = tuple(getattr(workspace_buffer, _WORKSPACE_COUNTERS_ATTR, ()))
            reused_out.fill_(math.nan)
            reused_output = run_with_counter(counter)
            assert reused_output.data_ptr() == reused_out.data_ptr()
            actual = reused_output.float() * o_scale
            assert torch.isfinite(actual).all()
            assert_close_with_mismatch_tolerance(
                actual,
                expected,
                rtol=rtol,
                atol=atol,
                max_mismatched_elements=max_mismatched_elements,
            )
            current = getattr(workspace_buffer, _WORKSPACE_COUNTERS_ATTR, ())
            if counter is None:
                if cached is not None:
                    assert current[-1] is cached
                cached = current[-1]
            else:
                assert len(current) == len(before)
                assert all(a is b for a, b in zip(current, before, strict=True))
                assert torch.count_nonzero(counter).item() == 0
        assert torch.count_nonzero(cached).item() == 0

        # A populated default cache must not bypass explicit-buffer validation.
        for invalid, message in (
            (torch.empty(4, device=GPU_DEVICE, dtype=torch.uint8), "too small"),
            (
                torch.empty_like(multi_ctas_kv_counter_buffer, device="cpu"),
                "same device",
            ),
            (
                torch.empty(counter_bytes * 2, device=GPU_DEVICE, dtype=torch.uint8)[
                    ::2
                ],
                "contiguous",
            ),
        ):
            with pytest.raises(ValueError, match=message):
                run_with_counter(invalid)

    # NVFP4 KV cache: use cosine similarity instead of element-wise comparison.
    # Cosine similarity is scale-invariant, which is important because the
    # FP4→FP8 dequant path introduces a global scale factor.  More critically,
    # it reliably catches block-scale mismatches (e.g. wrong swizzling) that
    # element-wise tolerances miss when values happen to be small.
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

    # Only test wrapper with trtllm-gen backend
    if (
        o_dtype != "nvfp4"
        and kv_dtype != "nvfp4"
        and backend == "trtllm-gen"
        and q_len_per_req
        is not None  # only test for the case all requests have the same q_len
        and uses_shared_paged_kv_idx
    ):  # wrapper api does not support fp4 output/kv or separate KV page indices yet.
        # test wrapper with trtllm-gen backend
        wrapper_trtllm_gen = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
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
            q_len_per_req=q_len_per_req,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        )
        # v_scale is fused into the kernel; bmm1 scale is formed in a different order.
        if v_scale == o_scale == 1.0:
            assert (output_wrapper == output).all()
        else:
            wrapper_rtol = 1.3e-1 if o_dtype == "fp8" else 1e-1
            # todo(Yingyi): fix precision issue with this test
            if not (
                q_dtype == "fp8"
                and kv_dtype == "fp8"
                and o_dtype == "fp8"
                and batch_size == 256
                and q_len_per_req == 3
                and page_size == 64
                and num_kv_heads == 4
                and head_grp_size == 5
            ):
                torch.testing.assert_close(
                    output.float(),
                    output_wrapper.float(),
                    rtol=wrapper_rtol,
                    atol=1e-1,
                )
            else:
                assert_close_with_mismatch_tolerance(
                    output.float(),
                    output_wrapper.float(),
                    rtol=wrapper_rtol,
                    atol=1e-1,
                    max_mismatched_elements=5,
                )
        # A caller-provided out= buffer must hold the v-scaled result.
        out_buf = torch.empty_like(output_wrapper)
        output_wrapper_out = wrapper_trtllm_gen.run(
            q_input,
            kv_cache,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale / o_scale,
            enable_pdl=enable_pdl,
            sinks=(sink if enable_sink else None),
            q_len_per_req=q_len_per_req,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            out=out_buf,
        )
        assert output_wrapper_out.data_ptr() == out_buf.data_ptr()
        assert (out_buf.float() == output_wrapper.float()).all()


@pytest.mark.parametrize("q_len_per_req", [1, 2])
def test_trtllm_batch_decode_same_dtype_gqa_grouping(q_len_per_req: int):
    _test_trtllm_batch_decode(
        backend="trtllm-gen",
        kv_layout="HND",
        batch_size=4,
        q_len_per_req=q_len_per_req,
        page_size=32,
        num_kv_heads=2,
        head_grp_size=8,
        window_left=-1,
        q_dtype="bf16",
        o_dtype="bf16",
        kv_dtype="bf16",
        enable_pdl=None,
        enable_sink=False,
        max_in_kv_len=110,
        head_dim=128,
    )


@pytest.mark.parametrize(
    (
        "q_dtype",
        "kv_dtype",
        "num_qo_heads",
        "num_kv_heads",
        "q_len_per_req",
        "entry",
        "refused",
    ),
    [
        ("bf16", "bf16", 128, 1, 1, "function", False),
        ("bf16", "bf16", 256, 2, 1, "function", False),
        ("bf16", "bf16", 128, 1, 2, "function", False),
        ("fp16", "fp8", 16, 1, 1, "function", False),
        ("bf16", "bf16", 128, 1, 1, "wrapper", False),
        ("bf16", "bf16", 256, 1, 1, "function", True),
        ("bf16", "bf16", 512, 2, 1, "function", True),
        ("bf16", "bf16", 384, 2, 1, "function", True),
        ("bf16", "bf16", 256, 1, 2, "function", True),
        ("fp16", "fp8", 32, 1, 1, "function", True),
        ("fp8", "nvfp4", 32, 1, 1, "function", True),
        ("bf16", "bf16", 256, 1, 1, "wrapper", True),
        ("fp16", "fp8", 32, 1, 1, "wrapper", True),
    ],
)
def test_trtllm_batch_decode_query_heads_per_kv_head(
    q_dtype: str,
    kv_dtype: str,
    num_qo_heads: int,
    num_kv_heads: int,
    q_len_per_req: int,
    entry: str,
    refused: bool,
):
    # A generation kernel holds all query heads of a KV head in one CTA: up to 128, and up to
    # 16 for the FP16-query / FP8-KV and single-token NVFP4-KV kernels. A larger group used to
    # be split across CTAs, which faulted the device or returned wrong heads. It is refused
    # before the launch; groups that fit still match the reference.
    if get_compute_capability(torch.device(GPU_DEVICE))[0] != 10:
        pytest.skip("trtllm-gen decode requires SM100 or SM103 GPUs")
    torch.manual_seed(0)
    head_dim, page_size = 128, 16
    kv_lens = [37, 300, 5, 160]
    batch_size = len(kv_lens)
    pages_per_seq = [ceil_div(kv_len, page_size) for kv_len in kv_lens]
    num_pages = sum(pages_per_seq) + 3
    page_offsets = [0]
    for n in pages_per_seq:
        page_offsets.append(page_offsets[-1] + n)
    kv_indptr = torch.tensor(page_offsets, dtype=torch.int32, device=GPU_DEVICE)
    kv_indices = torch.randperm(num_pages, device=GPU_DEVICE).to(torch.int32)
    kv_indices = kv_indices[: page_offsets[-1]]
    block_tables = torch.zeros(
        batch_size, max(pages_per_seq), dtype=torch.int32, device=GPU_DEVICE
    )
    for b in range(batch_size):
        block_tables[b, : pages_per_seq[b]] = kv_indices[
            page_offsets[b] : page_offsets[b + 1]
        ]
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=GPU_DEVICE)
    cache_shape = (num_pages, num_kv_heads, page_size, head_dim)
    k_cache = torch.randn(cache_shape, device=GPU_DEVICE)
    v_cache = torch.randn(cache_shape, device=GPU_DEVICE)
    query = torch.randn(
        batch_size * q_len_per_req, num_qo_heads, head_dim, device=GPU_DEVICE
    ).to(DTYPE_MAP[q_dtype])
    sm_scale = 1.0 / math.sqrt(head_dim)
    out_dtype = DTYPE_MAP[q_dtype]
    extra = {}
    if kv_dtype == "nvfp4":
        kv_cache, extra["kv_cache_sf"], k_scale, v_scale = (
            nvfp4_quantize_paged_kv_cache(
                k_cache.bfloat16(), v_cache.bfloat16(), kv_layout="HND"
            )
        )
    else:
        k_cache = k_cache.to(DTYPE_MAP[kv_dtype])
        v_cache = v_cache.to(DTYPE_MAP[kv_dtype])
        kv_cache, k_scale, v_scale = (k_cache, v_cache), 1.0, 1.0
    workspace_buffer = create_workspace_buffers(GPU_DEVICE)[0]

    def run():
        if entry == "function":
            return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                query,
                kv_cache,
                workspace_buffer,
                block_tables,
                seq_lens,
                max(kv_lens),
                bmm1_scale=float(k_scale) * sm_scale,
                bmm2_scale=float(v_scale),
                out_dtype=out_dtype,
                backend="trtllm-gen",
                q_len_per_req=q_len_per_req,
                **extra,
            )
        wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            workspace_buffer, "HND", backend="trtllm-gen"
        )
        last_page_len = [
            kv_len - (pages_per_seq[b] - 1) * page_size
            for b, kv_len in enumerate(kv_lens)
        ]
        wrapper.plan(
            kv_indptr,
            kv_indices,
            torch.tensor(last_page_len, dtype=torch.int32, device=GPU_DEVICE),
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=query.dtype,
            kv_data_type=k_cache.dtype,
            o_data_type=out_dtype,
        )
        return wrapper.run(query, kv_cache)

    if refused:
        with pytest.raises(RuntimeError, match="query heads per KV head"):
            run()
        torch.cuda.synchronize()
        return

    output = run().float()
    reference = []
    for b, kv_len in enumerate(kv_lens):
        pages = block_tables[b, : pages_per_seq[b]].long()
        k = k_cache[pages].float().transpose(1, 2).reshape(-1, num_kv_heads, head_dim)
        v = v_cache[pages].float().transpose(1, 2).reshape(-1, num_kv_heads, head_dim)
        q = query[b * q_len_per_req : (b + 1) * q_len_per_req].float()
        q = q.view(q_len_per_req, num_kv_heads, -1, head_dim)
        scores = torch.einsum("qhgd,khd->hgqk", q, k[:kv_len]) * sm_scale
        q_pos = torch.arange(kv_len - q_len_per_req, kv_len, device=GPU_DEVICE)
        causal = torch.arange(kv_len, device=GPU_DEVICE)[None, :] > q_pos[:, None]
        probs = scores.masked_fill(causal, float("-inf")).softmax(-1)
        reference.append(
            torch.einsum("hgqk,khd->qhgd", probs, v[:kv_len]).reshape(
                q_len_per_req, num_qo_heads, head_dim
            )
        )
    torch.testing.assert_close(output, torch.cat(reference), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    ("q_len_per_req", "head_grp_size"),
    [(1, 5), (2, 5), (5, 8), (2, 16), (16, 8)],
)
def test_trtllm_batch_decode_nvfp4_gqa(
    q_len_per_req: int, head_grp_size: int, enable_pdl: bool, head_dim: int
):
    # Cover single-token decode and grouped Swaps/Keeps selection so the pinned
    # artifact must provide the requested NVFP4 kernels.
    _test_trtllm_batch_decode(
        backend="trtllm-gen",
        kv_layout="HND",
        batch_size=4,
        q_len_per_req=q_len_per_req,
        page_size=64,
        num_kv_heads=2,
        head_grp_size=head_grp_size,
        window_left=-1,
        q_dtype="fp8",
        o_dtype="fp8",
        kv_dtype="nvfp4",
        enable_pdl=enable_pdl,
        enable_sink=True,
        max_in_kv_len=110,
        head_dim=head_dim,
    )


# Cross both head dimensions with every sampled configuration; keep a normal
# softmax case so mixed-dtype configurations survive the softmax-mode skip.
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("skips_softmax", [False, True])
@parametrize_product(
    {
        "backend": ["trtllm-gen"],
        "kv_layout": ["HND", "NHD"],
        "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size": [
            (4, 1, 16, 2, 1),
            (4, 1, 32, 2, 5),
            (4, 2, 64, 2, 5),
            (4, 3, 32, 2, 5),
            (4, 3, 64, 2, 1),
            (4, 4, 64, 4, 1),
            (4, 5, 64, 4, 8),
            (128, 1, 64, 2, 5),
            (128, 2, 32, 4, 1),
            (128, 3, 16, 4, 8),
            (128, 4, 16, 2, 5),
            (128, 5, 16, 2, 5),
            (256, 1, 64, 4, 8),
            (256, 2, 16, 2, 8),
            (256, 3, 64, 4, 5),
            (256, 4, 32, 2, 8),
            (256, 5, 32, 2, 1),
        ],
        "window_left": [-1, 127],
        "q_dtype,kv_dtype,o_dtype": [
            ("bf16", "bf16", "bf16"),
            ("fp16", "fp16", "fp16"),
            ("bf16", "fp8", "bf16"),
            ("fp16", "fp8", "fp16"),
            ("bf16", "fp8", "fp8"),
            ("fp16", "fp8", "fp8"),
            ("fp8", "fp8", "bf16"),
            ("fp8", "fp8", "fp16"),
            ("fp8", "fp8", "fp8"),
            ("fp8", "fp8", "nvfp4"),
            ("fp8", "nvfp4", "fp8"),
        ],
        "enable_pdl": [True, False, None],
        "enable_sink": [True, False],
        "max_in_kv_len": [110],
        "non_contiguous_query": [False, True],
        "uses_shared_paged_kv_idx": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode(
    backend: str,
    kv_layout: str,
    batch_size: int,
    q_len_per_req: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    non_contiguous_query: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
):
    # xqa backend does not support non-contiguous query yet
    if backend == "xqa" and non_contiguous_query:
        pytest.skip("xqa backend does not support non-contiguous query")

    # General set of tests for trtllm-gen decode
    _test_trtllm_batch_decode(
        backend,
        kv_layout,
        batch_size,
        q_len_per_req,
        page_size,
        num_kv_heads,
        head_grp_size,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_in_kv_len,
        head_dim,
        kv_dtype in ("fp8", "nvfp4"),
        non_contiguous_query=non_contiguous_query,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@pytest.mark.parametrize(
    "max_in_kv_len", [64, 256], ids=["window-does-not-bind", "window-binds"]
)
def test_trtllm_batch_decode_sliding_window_accuracy(max_in_kv_len: int) -> None:
    """Check accuracy on both sides of the causal-window kernel-selection boundary."""
    _test_trtllm_batch_decode(
        backend="trtllm-gen",
        kv_layout="HND",
        batch_size=2,
        q_len_per_req=1,
        page_size=16,
        num_kv_heads=2,
        head_grp_size=1,
        window_left=127,
        q_dtype="bf16",
        o_dtype="bf16",
        kv_dtype="bf16",
        enable_pdl=False,
        enable_sink=False,
        max_in_kv_len=max_in_kv_len,
        head_dim=128,
    )


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("provide_lse", [False, True])
def test_trtllm_batch_decode_lse_contract(return_lse, provide_lse):
    _test_trtllm_batch_decode(
        "trtllm-gen",
        "HND",
        2,
        1,
        16,
        2,
        2,
        -1,
        "fp16",
        "fp16",
        "fp16",
        False,
        False,
        128,
        128,
        device_scale=False,
        uses_shared_paged_kv_idx=True,
        return_lse=return_lse,
        provide_lse=provide_lse,
    )


# device_scale=True exercises the precedence branch where a tensor ``bmm1_scale``
# is also supplied and the log2 override must take priority. kv_dtype="fp8" covers
# the motivating FP8 KV use case (#3500).
@pytest.mark.parametrize("device_scale", [False, True])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,o_dtype",
    [
        ("bf16", "bf16", "bf16"),
        ("bf16", "fp8", "bf16"),
    ],
)
def test_trtllm_batch_decode_bmm1_scale_log2(q_dtype, kv_dtype, o_dtype, device_scale):
    _test_trtllm_batch_decode(
        "trtllm-gen",
        "HND",
        2,
        1,
        16,
        2,
        2,
        -1,
        q_dtype,
        o_dtype,
        kv_dtype,
        False,
        False,
        128,
        128,
        device_scale=device_scale,
        uses_shared_paged_kv_idx=True,
        use_bmm1_scale_log2=True,
    )


def _compact_io_decode_inputs():
    """bf16 HND decode of 4 requests (37 / 100 / 1 / 64 tokens), 32 / 8 heads, head dim 128."""
    torch.manual_seed(0)
    batch_size, num_kv_heads, head_dim, page_size, pages_per_seq = 4, 8, 128, 16, 8
    num_pages = batch_size * pages_per_seq
    return dict(
        query=torch.randn(
            batch_size, 32, head_dim, dtype=torch.bfloat16, device=GPU_DEVICE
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
        seq_lens=torch.tensor([37, 100, 1, 64], dtype=torch.int32, device=GPU_DEVICE),
        max_seq_len=100,
        bmm1_scale=head_dim**-0.5,
        bmm2_scale=1.0,
        kv_layout="HND",
        backend="trtllm-gen",
    )


def _noncontiguous_copy(x: torch.Tensor) -> torch.Tensor:
    """x's values in a view that is not contiguous: every other element of a 1-D
    buffer, or a window of a buffer whose rows are twice as long."""
    if x.dim() == 1:
        return torch.stack([x, torch.zeros_like(x)], -1)[:, 0]
    wide = torch.zeros(*x.shape[:-1], 2 * x.shape[-1], dtype=x.dtype, device=x.device)
    wide[..., : x.shape[-1]] = x
    return wide[..., : x.shape[-1]]


def test_trtllm_batch_decode_default_out_is_contiguous():
    # empty_like(query) keeps the strides of a dense permuted query, but the kernels
    # write the output compact: the default output must be allocated contiguous.
    _skip_if_not_blackwell()
    inputs = _compact_io_decode_inputs()
    expected = flashinfer.decode.trtllm_batch_decode_with_kv_cache(**inputs)
    query = inputs["query"].transpose(0, 1).contiguous().transpose(0, 1)
    out = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        **{**inputs, "query": query}
    )
    torch.testing.assert_close(out, expected)
    assert out.is_contiguous()


@pytest.mark.parametrize(
    "name",
    [
        "out",
        "out_scale_factor",
        "workspace_buffer",
        "block_tables",
        "seq_lens",
        "cum_seq_lens_q",
        "sinks",
    ],
)
def test_trtllm_batch_decode_rejects_noncontiguous_io(name):
    # The launcher passes these tensors to the kernels as bare pointers, which the
    # kernels read or write as compact blocks whatever their strides.
    _skip_if_not_blackwell()
    inputs = _compact_io_decode_inputs()
    query = inputs["query"]
    if name == "out":
        inputs["out"] = _noncontiguous_copy(torch.empty_like(query))
    elif name == "out_scale_factor":
        query = query.to(torch.float8_e4m3fn)
        scale = torch.zeros(
            round_up(query.shape[0], 128),
            round_up(query.shape[1] * query.shape[2] // 16, 4),
            dtype=torch.float8_e4m3fn,
            device=GPU_DEVICE,
        )
        data = torch.empty(
            *query.shape[:-1],
            query.shape[-1] // 2,
            dtype=torch.uint8,
            device=GPU_DEVICE,
        )
        inputs.update(
            query=query,
            kv_cache=inputs["kv_cache"].to(torch.float8_e4m3fn),
            out=FP4Tensor(data, _noncontiguous_copy(scale)),
            o_sf_scale=300.0,
            o_sf_vec_size=16,
        )
    elif name == "workspace_buffer":
        inputs[name] = torch.zeros(256 << 20, dtype=torch.uint8, device=GPU_DEVICE)[::2]
    elif name == "cum_seq_lens_q":
        cum_seq_lens_q = torch.arange(5, dtype=torch.int32, device=GPU_DEVICE)
        inputs.update(
            q_len_per_req=None,
            max_q_len=1,
            cum_seq_lens_q=_noncontiguous_copy(cum_seq_lens_q),
        )
    elif name == "sinks":
        sinks = torch.zeros(query.shape[1], dtype=torch.float32, device=GPU_DEVICE)
        inputs[name] = _noncontiguous_copy(sinks)
    else:
        inputs[name] = _noncontiguous_copy(inputs[name])
    with pytest.raises(ValueError, match=f"{name} must be contiguous"):
        flashinfer.decode.trtllm_batch_decode_with_kv_cache(**inputs)


@pytest.mark.parametrize("name", ["bmm1_scale", "bmm2_scale"])
def test_trtllm_batch_decode_rejects_host_scale_tensor(name):
    # The kernels read a tensor scale through its data pointer on the device.
    _skip_if_not_blackwell()
    inputs = _compact_io_decode_inputs()
    inputs[name] = torch.tensor([inputs[name]], dtype=torch.float32)
    with pytest.raises(ValueError, match=f"{name} must be on the same device as query"):
        flashinfer.decode.trtllm_batch_decode_with_kv_cache(**inputs)


def test_bf16q_fp8kv_transform_mode_kwarg_exists():
    signature = inspect.signature(flashinfer.decode.trtllm_batch_decode_with_kv_cache)
    parameter = signature.parameters["bf16q_fp8kv_transform_mode"]
    assert parameter.default is None
    assert parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("k_only", 1),
        ("separate_kv", 2),
    ],
)
def test_bf16q_fp8kv_transform_mode_mapping(mode, expected):
    assert flashinfer.decode._get_bf16q_fp8kv_transform_mode(mode) == expected


def test_bf16q_fp8kv_transform_mode_rejects_invalid_value():
    with pytest.raises(ValueError, match="bf16q_fp8kv_transform_mode"):
        flashinfer.decode._get_bf16q_fp8kv_transform_mode("split_kv")
    with pytest.raises(ValueError, match="bf16q_fp8kv_transform_mode"):
        flashinfer.decode._get_bf16q_fp8kv_transform_mode("full")


def test_bf16q_fp8kv_transform_modes_run():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for this attention test")
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("This attention test requires SM100 or SM103 GPUs")

    batch_size = 1
    q_len = 1
    num_kv_heads = 1
    num_qo_heads = 8
    head_dim = 64
    page_size = 32
    kv_len = 1024
    num_pages = kv_len // page_size

    torch.manual_seed(0)
    query = (
        torch.randn(
            batch_size * q_len,
            num_qo_heads,
            head_dim,
            device=GPU_DEVICE,
            dtype=torch.bfloat16,
        )
        * 0.1
    )
    key_bf16 = (
        torch.randn(
            num_pages,
            num_kv_heads,
            page_size,
            head_dim,
            device=GPU_DEVICE,
            dtype=torch.bfloat16,
        )
        * 0.1
    )
    value_bf16 = (
        torch.randn(
            num_pages,
            num_kv_heads,
            page_size,
            head_dim,
            device=GPU_DEVICE,
            dtype=torch.bfloat16,
        )
        * 0.1
    )
    key_fp8, key_scale = to_float8(key_bf16)
    value_fp8, value_scale = to_float8(value_bf16)
    kv_cache = torch.stack([key_fp8, value_fp8], dim=1).contiguous()
    block_tables = torch.arange(
        num_pages, device=GPU_DEVICE, dtype=torch.int32
    ).reshape(batch_size, num_pages)
    seq_lens = torch.full((batch_size,), kv_len, device=GPU_DEVICE, dtype=torch.int32)
    workspace = torch.empty(workspace_size, dtype=torch.int8, device=GPU_DEVICE)

    outputs = {}
    outputs["default"] = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        query,
        kv_cache,
        workspace,
        block_tables,
        seq_lens,
        kv_len,
        bmm1_scale=float(key_scale.item()) / math.sqrt(head_dim),
        bmm2_scale=float(value_scale.item()),
        backend="trtllm-gen",
        q_len_per_req=q_len,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(outputs["default"]).all()

    workspace.zero_()
    wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", backend="trtllm-gen"
    )
    kv_indptr = torch.tensor([0, num_pages], device=GPU_DEVICE, dtype=torch.int32)
    kv_indices = torch.arange(num_pages, device=GPU_DEVICE, dtype=torch.int32)
    kv_last_page_len = torch.full(
        (batch_size,), page_size, device=GPU_DEVICE, dtype=torch.int32
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=query.dtype,
        kv_data_type=kv_cache.dtype,
        o_data_type=torch.bfloat16,
        q_len_per_req=q_len,
    )
    outputs["wrapper_default"] = wrapper.run(
        query,
        kv_cache,
        q_len_per_req=q_len,
        q_scale=1.0 / math.sqrt(head_dim),
        k_scale=float(key_scale.item()),
        v_scale=float(value_scale.item()),
    )
    torch.cuda.synchronize()
    assert torch.isfinite(outputs["wrapper_default"]).all()

    for mode in ("k_only", "separate_kv"):
        workspace.zero_()
        outputs[mode] = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query,
            kv_cache,
            workspace,
            block_tables,
            seq_lens,
            kv_len,
            bmm1_scale=float(key_scale.item()) / math.sqrt(head_dim),
            bmm2_scale=float(value_scale.item()),
            backend="trtllm-gen",
            q_len_per_req=q_len,
            bf16q_fp8kv_transform_mode=mode,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(outputs[mode]).all()

    torch.testing.assert_close(
        outputs["default"].float(),
        outputs["separate_kv"].float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        outputs["wrapper_default"].float(),
        outputs["separate_kv"].float(),
        rtol=5e-2,
        atol=5e-2,
    )
    torch.testing.assert_close(
        outputs["k_only"].float(),
        outputs["separate_kv"].float(),
        rtol=5e-2,
        atol=5e-2,
    )


@parametrize_product(
    {
        "kv_layout": ["HND"],
        "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size": [
            (1, 1, 16, 8, 8),
            (1, 1, 32, 8, 8),
        ],
        "window_left": [-1],
        "q_dtype,kv_dtype,o_dtype": [("fp8", "fp8", "fp8")],
        "enable_pdl": [None],
        "enable_sink": [False],
        "max_in_kv_len": [4096, 8192],
        "head_dim": [128],
        "device_scale": [True, False],
        "skips_softmax": [False, True],
        "uses_shared_paged_kv_idx": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode_bs1(
    kv_layout: str,
    batch_size: int,
    q_len_per_req: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    device_scale: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
) -> None:
    # Small number of test cases for batch size 1
    _test_trtllm_batch_decode(
        "trtllm-gen",
        kv_layout,
        batch_size,
        q_len_per_req,
        page_size,
        num_kv_heads,
        head_grp_size,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_in_kv_len,
        head_dim,
        device_scale,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


def test_trtllm_batch_decode_gpt_oss_counter_reuse():
    _test_trtllm_batch_decode(
        backend="trtllm-gen",
        kv_layout="HND",
        batch_size=1,
        q_len_per_req=1,
        page_size=16,
        num_kv_heads=8,
        head_grp_size=8,
        window_left=-1,
        q_dtype="fp8",
        o_dtype="fp8",
        kv_dtype="fp8",
        enable_pdl=None,
        enable_sink=False,
        max_in_kv_len=8192,
        head_dim=64,
        device_scale=False,
        skips_softmax=False,
        uses_shared_paged_kv_idx=True,
        reuse_multi_ctas_kv_counter_buffer=True,
    )


@pytest.mark.parametrize(
    "stream_lookup", ["raw", "fallback", "missing_metadata", "growth"]
)
def test_trtllm_workspace_counter_release_after_stream_handoff(
    monkeypatch, stream_lookup
):
    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        pytest.skip("Allocator probes require asynchronous CUDA launches")
    # Isolate allocator lifetime from the native semaphore kernel: a read of
    # the counter is sufficient, and probes never overwrite recycled storage.
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    torch.cuda._sleep(1)
    torch.zeros(16, device=device, dtype=torch.uint8).sum()
    torch.cuda.synchronize()
    if stream_lookup == "fallback":
        monkeypatch.setattr(flashinfer.utils, "_get_current_raw_stream", None)
    allocation_stream = torch.cuda.Stream()
    use_stream = (
        torch.cuda.current_stream()
        if stream_lookup == "missing_metadata"
        else torch.cuda.Stream()
    )
    batch = 1
    with torch.cuda.stream(use_stream):
        workspace = torch.zeros(4096, device=device, dtype=torch.uint8)
        if stream_lookup == "growth":
            # Grow on A after allocating on B: the larger counter must keep
            # its own origin, not inherit the old allocation's stream.
            initial_size = _get_trtllm_gen_workspace_counter_buffer(
                workspace, 1, 16, sm_count, device
            ).numel()
            batch = initial_size // (4 * 16) + 1
    allocation_stream.wait_stream(use_stream)
    with torch.cuda.stream(allocation_stream):
        counter = _get_trtllm_gen_workspace_counter_buffer(
            workspace, batch, 16, sm_count, device
        )
    pointer, size = counter.data_ptr(), counter.numel()
    counter_ref = weakref.ref(counter)
    if stream_lookup == "missing_metadata":
        # An unknown origin must not be mistaken for the default stream (0).
        delattr(counter, "_flashinfer_trtllm_gen_counter_allocation_stream")
    use_stream.wait_stream(allocation_stream)
    read_ready, complete = torch.cuda.Event(), torch.cuda.Event()

    def enqueue_read():
        with torch.cuda.stream(use_stream):
            reused = _get_trtllm_gen_workspace_counter_buffer(
                workspace, batch, 16, sm_count, device
            )
            assert reused.data_ptr() == pointer
            # Bounded GPU work creates a pending-use window. Events below verify
            # that the read has not started when allocator reuse is inspected.
            torch.cuda._sleep(500_000_000)
            read_ready.record()
            observed = reused.sum()
            complete.record()
            return observed

    if stream_lookup == "raw":
        with ThreadPoolExecutor(max_workers=1) as executor:
            observed = executor.submit(enqueue_read).result()
    else:
        observed = enqueue_read()
    del counter
    workspace = None

    probes = []
    pending_probes = 0
    reused_while_pending = False
    with torch.cuda.stream(allocation_stream):
        for _ in range(64):
            if read_ready.query():
                break
            probe = torch.empty(size, device=device, dtype=torch.uint8)
            probes.append(probe)
            if not read_ready.query():
                pending_probes += 1
                if probe.data_ptr() == pointer:
                    reused_while_pending = True
                    break
    # Complete the harmless read before any assertion or probe release.
    complete.synchronize()
    assert counter_ref() is None
    assert pending_probes > 0, "allocator probes missed the pending-read window"
    assert not reused_while_pending, "cached counter storage reused before pending read"
    assert observed.item() == 0


def test_trtllm_workspace_counter_deepcopy_starts_a_new_cache():
    device = torch.device(GPU_DEVICE)
    sm_count = get_device_sm_count(device)
    allocation_stream, copy_stream = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(allocation_stream):
        workspace = torch.zeros(16, device=device, dtype=torch.uint8)
        original = _get_trtllm_gen_workspace_counter_buffer(
            workspace, 1, 16, sm_count, device
        )
        original.fill_(7)

    copy_stream.wait_stream(allocation_stream)
    with torch.cuda.stream(copy_stream):
        copied_workspace = deepcopy(workspace)
    inherited = tuple(getattr(copied_workspace, _WORKSPACE_COUNTERS_ATTR, ()))

    allocation_stream.wait_stream(copy_stream)
    with torch.cuda.stream(allocation_stream):
        counter = _get_trtllm_gen_workspace_counter_buffer(
            copied_workspace, 1, 16, sm_count, device
        )
        assert all(counter.data_ptr() != old.data_ptr() for old in inherited)
        assert torch.count_nonzero(counter).item() == 0
        assert (
            _get_trtllm_gen_workspace_counter_buffer(
                copied_workspace, 1, 16, sm_count, device
            )
            is counter
        )
        assert (
            _get_trtllm_gen_workspace_counter_buffer(workspace, 1, 16, sm_count, device)
            is original
        )


def test_trtllm_workspace_counter_graph_ownership_and_growth():
    device = torch.device(GPU_DEVICE)
    sm_count = get_device_sm_count(device)
    owners = [torch.empty(1, device=device) for _ in range(2)]
    graphs, outputs, refs, sizes = [], [], [], []
    for value, owner in enumerate(owners, start=1):
        counter = _get_trtllm_gen_workspace_counter_buffer(
            owner, 1, 16, sm_count, device
        )
        counter.fill_(value)
        counter.sum()  # Warm up the harmless read before capture.
        torch.cuda.synchronize()
        warmed_pointer = counter.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            counter = _get_trtllm_gen_workspace_counter_buffer(
                owner, 1, 16, sm_count, device
            )
            assert counter.data_ptr() == warmed_pointer
            output = counter.sum()
        graphs.append(graph)
        outputs.append(output)
        refs.append(weakref.ref(counter))
        sizes.append(counter.numel())
        del counter

    # Keep each graph's original allocation alive when one workspace grows.
    grown = _get_trtllm_gen_workspace_counter_buffer(
        owners[0], sizes[0] // (4 * 16) + 1, 16, sm_count, device
    )
    assert grown.numel() > sizes[0]
    assert all(ref() is not None for ref in refs)
    assert refs[0]().data_ptr() != refs[1]().data_ptr()
    assert grown.data_ptr() != refs[0]().data_ptr()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for graph, stream in zip(graphs, streams, strict=True):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for value, (output, size) in enumerate(zip(outputs, sizes, strict=True), start=1):
        assert output.item() == value * size


@pytest.mark.parametrize("warm_cache", [False, True], ids=["cold", "undersized"])
def test_trtllm_workspace_counter_capture_first_isolation(warm_cache):
    device = torch.device(GPU_DEVICE)
    sm_count = get_device_sm_count(device)
    owner = torch.empty(1, device=device)
    num_qo_heads = 16
    batch_size = 1
    warm_bytes = 0
    if warm_cache:
        warm = _get_trtllm_gen_workspace_counter_buffer(
            owner, 2, num_qo_heads, sm_count, device
        )
        warm_bytes = warm.numel()
        batch_size = warm_bytes // (4 * num_qo_heads) + 1
    required_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        batch_size, num_qo_heads, sm_count
    )
    if warm_cache:
        # Choose a size that distinguishes exact allocation from eager doubling.
        assert warm_bytes < required_bytes < 2 * warm_bytes
    cache_before = tuple(getattr(owner, _WORKSPACE_COUNTERS_ATTR, ()))

    torch.zeros(16, device=device, dtype=torch.uint8).sum()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _get_trtllm_gen_workspace_counter_buffer(
            owner, batch_size, num_qo_heads, sm_count, device
        )
        observed = captured.sum()
    assert captured.numel() == required_bytes
    cache_after = tuple(getattr(owner, _WORKSPACE_COUNTERS_ATTR, ()))
    assert len(cache_after) == len(cache_before)
    assert all(a is b for a, b in zip(cache_after, cache_before, strict=True))

    # The capture's zero has not executed; eager use needs its own initialized storage.
    eager = _get_trtllm_gen_workspace_counter_buffer(
        owner, batch_size, num_qo_heads, sm_count, device
    )
    assert eager.numel() == max(required_bytes, 2 * warm_bytes)
    assert eager.data_ptr() != captured.data_ptr()
    assert torch.count_nonzero(eager).item() == 0
    eager.fill_(7)
    graph.replay()
    assert observed.item() == 0
    assert torch.all(eager == 7).item()


# Keep a normal-softmax case for every sampled mixed-dtype configuration.
@pytest.mark.parametrize("skips_softmax", [False, True])
@parametrize_product(
    {
        "kv_layout": ["HND"],
        "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size": [
            (4, 1, 16, 2, 1),
            (4, 1, 32, 2, 5),
            (4, 3, 64, 2, 1),
            (4, 4, 64, 4, 1),
            (128, 3, 16, 4, 8),
            (128, 4, 16, 2, 5),
            (256, 4, 32, 2, 8),
            (256, 5, 32, 2, 1),
        ],
        "window_left": [-1],
        "q_dtype,kv_dtype,o_dtype": [
            ("bf16", "bf16", "bf16"),
            ("fp16", "fp16", "fp16"),
            ("fp8", "fp8", "fp16"),
            ("fp8", "fp8", "fp8"),
            ("fp8", "fp8", "nvfp4"),
            ("fp8", "nvfp4", "fp8"),
        ],
        "enable_pdl": [None],
        "enable_sink": [False],
        "max_in_kv_len": [110],
        "head_dim": [256],
        "device_scale": [True, False],
        "uses_shared_paged_kv_idx": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode_head_dim_256(
    kv_layout: str,
    batch_size: int,
    q_len_per_req: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    device_scale: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
):
    # Small number of test cases for head_dim = 256
    _test_trtllm_batch_decode(
        "trtllm-gen",
        kv_layout,
        batch_size,
        q_len_per_req,
        page_size,
        num_kv_heads,
        head_grp_size,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_in_kv_len,
        head_dim,
        device_scale,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@parametrize_product(
    {
        "kv_layout": ["HND"],
        "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size": [
            (1, 1, 16, 2, 1),
            (1, 1, 32, 2, 5),
            (1, 3, 64, 2, 1),
            (1, 4, 64, 4, 1),
            (32, 4, 16, 2, 8),
            (32, 8, 16, 2, 8),
            (32, 16, 16, 2, 8),
        ],
        "window_left": [-1],
        "q_dtype,kv_dtype,o_dtype": [
            ("bf16", "bf16", "bf16"),
            ("fp8", "fp8", "fp8"),
        ],
        "enable_pdl": [None],
        "enable_sink": [False],
        "max_in_kv_len": [4096, 8192, 16384, 32768, 65536, 131072],
        "head_dim": [128],
        "device_scale": [True, False],
        "skips_softmax": [False],
        "uses_shared_paged_kv_idx": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode_long_sequence_length(
    kv_layout: str,
    batch_size: int,
    q_len_per_req: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    device_scale: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
) -> None:
    # Small number of test cases for long sequence length
    _test_trtllm_batch_decode(
        "trtllm-gen",
        kv_layout,
        batch_size,
        q_len_per_req,
        page_size,
        num_kv_heads,
        head_grp_size,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_in_kv_len,
        head_dim,
        device_scale,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@parametrize_product(
    {
        "page_size": [128, 256, 512, 1024],
        "q_len_per_req": [1, 2],
        "window_left": [-1, 127],
        "uses_shared_paged_kv_idx": [True, False],
        "head_grp_size": [1, 5],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode_dynamic_page_size(
    page_size: int,
    q_len_per_req: int,
    window_left: int,
    uses_shared_paged_kv_idx: bool,
    head_grp_size: int,
) -> None:
    _skip_if_not_blackwell()
    _test_trtllm_batch_decode(
        "trtllm-gen",
        "HND",
        batch_size=4,
        q_len_per_req=q_len_per_req,
        page_size=page_size,
        num_kv_heads=2,
        head_grp_size=head_grp_size,
        window_left=window_left,
        q_dtype="bf16",
        o_dtype="bf16",
        kv_dtype="bf16",
        enable_pdl=None,
        enable_sink=False,
        max_in_kv_len=1024,
        head_dim=128,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


@parametrize_product(
    {
        "kv_layout": ["HND"],
        "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size": [
            (4, 1, 16, 2, 1),
            (4, 1, 32, 2, 5),
            (4, 3, 64, 4, 1),
            (128, 3, 16, 4, 8),
            (1, 6, 64, 2, 8),
            (4, 8, 64, 2, 8),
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
        "max_in_kv_len": [110, 4096, 8192],
        "head_dim": [512],
        "device_scale": [True, False],
        "skips_softmax": [False, True],
        "uses_shared_paged_kv_idx": [True, False],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode_head_dim_512(
    kv_layout: str,
    batch_size: int,
    q_len_per_req: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    device_scale: bool,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
):
    _test_trtllm_batch_decode(
        "trtllm-gen",
        kv_layout,
        batch_size,
        q_len_per_req,
        page_size,
        num_kv_heads,
        head_grp_size,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_in_kv_len,
        head_dim,
        device_scale,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


def test_trtllm_batch_decode_reduction_indexing():
    """Regression coverage for packed-Q offsets and causal KV tile extent."""
    compute_capability = get_compute_capability(torch.device(GPU_DEVICE))
    if compute_capability[0] != 10:
        pytest.skip("trtllm-gen backend requires SM100 or SM103 GPUs.")

    q_len_per_req = 6
    page_size = 16
    num_qo_heads = 8
    num_kv_heads = 1
    head_dim = 512
    dtype = torch.bfloat16

    # The first case isolates the packed Q/O request offset. The second uses
    # variable sequence lengths so the long request raises mMaxNumCtasKv while
    # the short request crosses a 128-token KV-tile boundary. Zero Q/K and a
    # tile-coded V make a missing reduction contribution deterministic.
    cases = (
        ("packed_qo_offset", [4096, 4096, 4096, 4096], False),
        ("causal_kv_extent", [2052, 8192], True),
    )

    for case_name, seq_len_values, use_tile_coded_v in cases:
        batch_size = len(seq_len_values)
        max_seq_len = max(seq_len_values)
        max_pages = (max_seq_len + page_size - 1) // page_size
        seq_lens = torch.tensor(seq_len_values, dtype=torch.int32)
        q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)
        page_table = torch.arange(
            batch_size * max_pages, dtype=torch.int32, device=GPU_DEVICE
        ).view(batch_size, max_pages)

        if use_tile_coded_v:
            query = torch.zeros(
                batch_size * q_len_per_req,
                num_qo_heads,
                head_dim,
                dtype=dtype,
                device=GPU_DEVICE,
            )
            kv_cache = torch.zeros(
                batch_size * max_pages,
                2,
                num_kv_heads,
                page_size,
                head_dim,
                dtype=dtype,
                device=GPU_DEVICE,
            )
            tile_values = (
                torch.arange(max_pages * page_size, device=GPU_DEVICE)
                .div(128, rounding_mode="floor")
                .to(dtype)
                .view(max_pages, page_size, 1)
            )
            for request_idx in range(batch_size):
                page_start = request_idx * max_pages
                kv_cache[page_start : page_start + max_pages, 1, 0] = tile_values
        else:
            torch.manual_seed(1234)
            query_one = (
                torch.randn(
                    q_len_per_req,
                    num_qo_heads,
                    head_dim,
                    dtype=dtype,
                    device=GPU_DEVICE,
                )
                / 4
            )
            query = query_one.repeat(batch_size, 1, 1).contiguous()
            kv_one = (
                torch.randn(
                    max_pages,
                    2,
                    num_kv_heads,
                    page_size,
                    head_dim,
                    dtype=dtype,
                    device=GPU_DEVICE,
                )
                / 4
            )
            kv_cache = kv_one.repeat(batch_size, 1, 1, 1, 1).contiguous()

        output_ref = sdpa_paged_reference(
            query,
            kv_cache,
            q_lens,
            seq_lens,
            page_table,
            page_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            "HND",
            -1,
        )
        workspace_buffer = torch.zeros(
            256 * 1024 * 1024, dtype=torch.int8, device=GPU_DEVICE
        )
        output = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=query,
            kv_cache=kv_cache,
            workspace_buffer=workspace_buffer,
            block_tables=page_table,
            seq_lens=seq_lens.to(GPU_DEVICE),
            max_seq_len=max_seq_len,
            bmm1_scale=head_dim**-0.5,
            bmm2_scale=1.0,
            window_left=-1,
            kv_layout="HND",
            backend="trtllm-gen",
            q_len_per_req=q_len_per_req,
        )

        try:
            torch.testing.assert_close(
                output.float(), output_ref.float(), rtol=0.0, atol=1e-3
            )
        except AssertionError as error:
            raise AssertionError(f"{case_name} failed: {error}") from error


def make_query_non_contiguous(
    q: torch.Tensor, num_qo_heads: int, head_dim: int
) -> torch.Tensor:
    """
    Create a non-contiguous version of the query tensor.
    Create a (N, H, 2*D) tensor and slice the first D dimensions: x[..., :D]
    This produces a non-contiguous view with the same data.
    """
    n, h, d = q.shape
    # Create a larger tensor with 2*D in the last dimension
    large_tensor = torch.zeros(n, h, 2 * d, dtype=q.dtype, device=q.device)
    large_tensor[..., :d] = q
    # Slice to get non-contiguous query (only last dim is contiguous)
    q_non_contiguous = large_tensor[..., :d]
    assert not q_non_contiguous.is_contiguous(), "Query should be non-contiguous"
    return q_non_contiguous


# Keep a normal-softmax case for every sampled mixed-dtype configuration.
@pytest.mark.parametrize("skips_softmax", [False, True])
@parametrize_product(
    {
        "backend": ["trtllm-gen"],
        "kv_layout": ["HND", "NHD"],
        "batch_size,max_q_len,page_size,num_kv_heads,head_grp_size,head_dim": [
            (4, 1, 16, 2, 1, 128),
            (4, 1, 32, 2, 5, 128),
            (4, 2, 64, 2, 5, 128),
            (4, 3, 32, 2, 5, 128),
            (4, 3, 64, 2, 1, 128),
            (4, 4, 64, 4, 1, 128),
            (4, 5, 64, 4, 8, 128),
            # Iterate over head_dim 128, 256 for these configs to simplify
            *[(bs, 4, 64, 4, 16, hd) for bs in [4, 8, 16, 32] for hd in [128, 256]],
            (128, 1, 64, 2, 5, 128),
            (128, 2, 32, 4, 1, 128),
            (128, 3, 16, 4, 8, 128),
            (128, 4, 16, 2, 5, 128),
            (128, 5, 16, 2, 5, 128),
            (256, 1, 64, 4, 8, 256),
            (256, 2, 16, 2, 8, 256),
            (256, 3, 64, 4, 5, 256),
            (256, 4, 32, 2, 8, 256),
            (256, 16, 32, 2, 8, 256),
        ],
        "window_left": [-1, 127],
        "q_dtype,kv_dtype,o_dtype": [
            ("bf16", "bf16", "bf16"),
            ("fp16", "fp16", "fp16"),
            ("bf16", "fp8", "bf16"),
            ("fp16", "fp8", "fp16"),
            ("bf16", "fp8", "fp8"),
            ("fp16", "fp8", "fp8"),
            ("fp8", "fp8", "bf16"),
            ("fp8", "fp8", "fp16"),
            ("fp8", "fp8", "fp8"),
            ("fp8", "fp8", "nvfp4"),
        ],
        "enable_pdl": [True, False, None],
        "enable_sink": [True, False],
        "max_in_kv_len": [110],
        "uses_shared_paged_kv_idx": [False, True],
    },
    regular=pairwise_product_cases,
)
def test_trtllm_batch_decode_spec(
    backend: str,
    kv_layout: str,
    batch_size: int,
    max_q_len: int,
    page_size: int,
    num_kv_heads: int,
    head_grp_size: int,
    window_left: int,
    q_dtype: str,
    o_dtype: str,
    kv_dtype: str,
    enable_pdl: bool,
    enable_sink: bool,
    max_in_kv_len: int,
    head_dim: int,
    skips_softmax: bool,
    uses_shared_paged_kv_idx: bool,
) -> None:
    _test_trtllm_batch_decode(
        backend,
        kv_layout,
        batch_size,
        None,  # q_len_per_req
        page_size,
        num_kv_heads,
        head_grp_size,
        window_left,
        q_dtype,
        o_dtype,
        kv_dtype,
        enable_pdl,
        enable_sink,
        max_in_kv_len,
        head_dim,
        max_q_len=max_q_len,
        skips_softmax=skips_softmax,
        uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
    )


# Multi-wave KV split (opt-in): with FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT=1, when one wave
# of CTAs gives at most 2 KV splits, trtllm-gen uses up to 4 waves when each raised split has
# enough mainloop work (fmhaKernels.cuh); =2 is
# tested further below. Unset keeps the stock one-wave split. The 32/2-head cases have base
# CTAs = 2 x batch (one Q CTA per request), so one-wave splits are SMs // (2 x batch).
MULTI_WAVE_KV_SPLIT_ENV = "FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT"
_MULTI_WAVE_SENTINEL = 0x5A


def _multi_wave_sm_count() -> int:
    compute_capability = get_compute_capability(torch.device(GPU_DEVICE))
    if compute_capability[0] != 10:
        pytest.skip("trtllm-gen backend requires SM100 or SM103 GPUs.")
    return get_device_sm_count(torch.device(GPU_DEVICE))


def _multi_wave_inputs(
    batch_size: int,
    q_len: int,
    num_kv_heads: int,
    head_grp_size: int,
    head_dim: int,
    q_dtype: str,
    kv_dtype: str,
    max_kv_len: int,
    page_size: int = 16,
):
    """Deterministic paged-KV decode inputs with mixed KV lengths."""
    torch.manual_seed(0)
    num_qo_heads = num_kv_heads * head_grp_size
    q_lens = torch.full((batch_size,), q_len, dtype=torch.int32)
    seq_lens = torch.randint(
        max(q_len, max_kv_len // 8), max_kv_len + 1, (batch_size,), dtype=torch.int32
    )
    seq_lens[-1] = max_kv_len
    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, q_dtype)
    kv_cache, k_scale, v_scale, ref_kv_cache, _ = create_kv_cache(
        batch_size, seq_lens, page_size, num_kv_heads, head_dim, kv_dtype, "bf16"
    )
    page_table, _, _ = create_page_table(batch_size, seq_lens, page_size)
    return dict(
        q=q,
        ref_q=ref_q,
        kv_cache=kv_cache,
        ref_kv_cache=ref_kv_cache,
        page_table=page_table,
        q_lens=q_lens,
        seq_lens=seq_lens,
        page_size=page_size,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        q_len=q_len,
        bmm1_scale=float(q_scale * k_scale) * head_dim**-0.5,
        bmm2_scale=float(v_scale),
    )


def _multi_wave_decode(
    inp,
    workspace_buffer,
    window_left=-1,
    max_seq_len=None,
    return_lse=False,
    counter_buffer=None,
):
    return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        query=inp["q"],
        kv_cache=inp["kv_cache"],
        workspace_buffer=workspace_buffer,
        block_tables=inp["page_table"],
        seq_lens=inp["seq_lens"].to(GPU_DEVICE),
        max_seq_len=max_seq_len or int(inp["seq_lens"].max().item()),
        bmm1_scale=inp["bmm1_scale"],
        bmm2_scale=inp["bmm2_scale"],
        window_left=window_left,
        out_dtype=torch.bfloat16,
        kv_layout="HND",
        backend="trtllm-gen",
        q_len_per_req=inp["q_len"],
        return_lse=return_lse,
        multi_ctas_kv_counter_buffer=counter_buffer,
    )


def _assert_multi_wave_matches_fp32_reference(inp, output, q_dtype, window_left=-1):
    # sdpa_paged_reference computes in fp32 from the dequantized Q/K/V.
    output_ref = sdpa_paged_reference(
        inp["ref_q"],
        inp["ref_kv_cache"],
        inp["q_lens"],
        inp["seq_lens"],
        inp["page_table"],
        inp["page_size"],
        inp["num_qo_heads"],
        inp["num_kv_heads"],
        inp["head_dim"],
        "HND",
        window_left,
    )
    rtol, atol = (4e-2, 7e-2) if q_dtype == "fp8" else (1e-2, 1e-2)
    if inp["q_len"] > 1:
        rtol, atol = rtol * 2, atol * 2
    assert_close_with_mismatch_tolerance(
        output.float(),
        output_ref.float(),
        rtol=rtol,
        atol=atol,
        max_mismatched_elements=int(5e-5 * output.numel()),
    )
    return output_ref


def _sentinel_workspace(num_bytes: int, offset: int = 0):
    """A workspace view at `offset` into a sentinel-filled buffer that has a guard tail."""
    storage = torch.full(
        (offset + num_bytes + TRTLLM_GEN_WORKSPACE_CHECK_BYTES,),
        _MULTI_WAVE_SENTINEL,
        dtype=torch.int8,
        device=GPU_DEVICE,
    )
    return storage, storage[offset : offset + num_bytes]


def _untouched(region: torch.Tensor) -> bool:
    return bool((region == _MULTI_WAVE_SENTINEL).all().item())


def _multi_wave_scratch_bytes(sm_count, total_ctas, step_q, head_dim_per_cta_v):
    """Scratch bytes the launcher checks for a multi-wave split (fitsMultiCtasKvScratch).

    The callers pass the cubin's stepQ and headDimPerCtaV, which Python cannot read. The
    exact-capacity cases fail by design if a cubin has other values.
    """
    stats_bytes = max(sm_count, total_ctas) * step_q * 8
    partial_o_bytes = total_ctas * step_q * head_dim_per_cta_v * 2
    return stats_bytes + partial_o_bytes


def _multi_wave_cases(m: int) -> dict:
    """Decode cases for SM count m. expect: what the opt-in run does versus the default run.

    engaged: more CTAs than SMs. unchanged: the same launch as default (bitwise).
    cga_gmem: engaged, and the CGA candidate falls back to Gmem on occupancy.
    capped: engaged, but the mainloop guard admits fewer splits than the four-wave budget.
    """
    cases = {}

    def add(name, expect, batch_size, q_len=1, **kw):
        cfg = dict(batch_size=batch_size, q_len=q_len, head_grp_size=16, head_dim=128)
        # Keep capacity and reselection fixtures long enough to use the full split budget.
        cfg.update(q_dtype="fp8", kv_dtype="fp8", max_kv_len=65536, window_left=-1)
        cfg.update(
            page_size=16, workspace_bytes=None, misalign=0, lse=False, expect=expect
        )
        cfg.update(kw)
        cases[name] = cfg

    # fp32-reference shapes. KV is fp8 and out is bf16. Head 512 with 16/2 heads and q_len 6:
    # keepsMmaAb Q64, headDimPerCtaV 256, separate reducer, base CTAs = 4 x batch.
    for k0 in (1, 2):
        for q_len in (1, 6):
            for q_dtype in ("fp8", "bf16"):
                batch_size = m // 4 + (1 if k0 == 1 else 0)
                name = f"one_wave_{k0}-q{q_len}-{q_dtype}q"
                add(name, "engaged", batch_size, q_len, q_dtype=q_dtype)
    add("tuned_max_3", "unchanged", m // 4 + 1, max_kv_len=768)
    add("window_1023", "unchanged", m // 4 + 1, window_left=1023)
    add("mainloop_capped", "capped", m // 4 + 1, max_kv_len=18432)
    add("window_2047_bf16q", "unchanged", m // 4 + 1, q_dtype="bf16", window_left=2047)
    add(
        "window_2047_native_bf16",
        "unchanged",
        max(1, m // 3),
        num_kv_heads=4,
        head_grp_size=8,
        head_dim=64,
        page_size=64,
        q_dtype="bf16",
        kv_dtype="bf16",
        window_left=2047,
    )
    # Mainloop-limited partial increases must improve CTA-wave utilization: reject a sparse
    # final wave and a grid with exactly the stock fill, even though the mainloops are long.
    for suffix, batch_size, max_kv_len in (
        ("wave_tail", max(1, m // 9), 32768),
        ("equal_fill", max(1, m // 5), 16384),
    ):
        add(
            f"mainloop_capped_{suffix}",
            "unchanged",
            batch_size,
            num_kv_heads=4,
            head_grp_size=8,
            head_dim=64,
            page_size=64,
            q_dtype="bf16",
            kv_dtype="bf16",
            max_kv_len=max_kv_len,
        )
    head512 = dict(
        q_len=6, head_grp_size=8, head_dim=512, max_kv_len=16384, page_size=64
    )
    add("head512-one_wave_1", "engaged", m // 8 + 1, **head512)
    add("head512-base_2x_sms", "engaged", m // 2, **head512)
    add("base_2x_sms", "unchanged", m, max_kv_len=2048)
    add("base_over_2x_sms", "unchanged", m + 1, max_kv_len=2048)  # 4 waves give 1 split
    # One wave gives 4 splits; and short KV that binds tunedMax with tile-search probes.
    add("parity", "unchanged", m // 8)
    add("parity_tile_search", "unchanged", 4, q_len=4, max_kv_len=1024)
    # Capacity: q_len 6, bf16, keepsMmaAb Q128 (stepQ 128, headDimPerCtaV 128). One wave gives
    # 1 split, so stock writes no scratch. With LSE, the workspace starts 8 bytes past a 16-byte
    # boundary and the launcher pads 8 bytes before the softmax stats.
    batch_size = m // 4 + 1
    need = _multi_wave_scratch_bytes(
        m, (4 * m // (2 * batch_size)) * 2 * batch_size, 128, 128
    )
    for lse in (False, True):
        misalign = 8 if lse else 0
        lse_bytes = (
            _trtllm_gen_softmax_slab_bytes(32, batch_size, 6)
            + TRTLLM_GEN_WORKSPACE_CHECK_BYTES
            if lse
            else 0
        )
        for short in (False, True):
            add(
                f"capacity-{'lse_misaligned' if lse else 'no_lse'}-"
                f"{'one_byte_short' if short else 'exact'}",
                "unchanged" if short else "engaged",
                batch_size,
                6,
                q_dtype="bf16",
                kv_dtype="bf16",
                workspace_bytes=misalign + lse_bytes + need - int(short),
                misalign=misalign,
                lse=lse,
                scratch_start=misalign + lse_bytes,
            )
    # swapsMmaAb Q16 (stepQ 16): one wave gives 2 splits (CGA). The multi-wave grid exceeds CGA
    # occupancy, so the candidate reselects GmemReduction.
    batch_size = m // 4
    need = _multi_wave_scratch_bytes(
        m, (4 * m // (2 * batch_size)) * 2 * batch_size, 16, 128
    )
    add("cga_reselection_fits", "cga_gmem", batch_size, workspace_bytes=need)
    add(
        "cga_reselection_one_byte_short",
        "unchanged",
        batch_size,
        workspace_bytes=need - 1,
    )
    return cases


def _multi_wave_case_inputs(cfg: dict):
    return _multi_wave_inputs(
        cfg["batch_size"],
        cfg["q_len"],
        cfg.get("num_kv_heads", 2),
        cfg["head_grp_size"],
        cfg["head_dim"],
        cfg["q_dtype"],
        cfg["kv_dtype"],
        cfg["max_kv_len"],
        page_size=cfg["page_size"],
    )


_MULTI_WAVE_FINAL_LAUNCH = re.compile(
    r"final launch: kernelName = (\S+), multiCtasKvMode = (\d+), "
    r"numCtasX = (\d+), numCtasY = (\d+), numCtasZ = (\d+)"
)
_MULTI_CTAS_KV_DISABLED, _GMEM_REDUCTION, _CGA_SMEM_REDUCTION = (
    0,
    1,
    3,
)  # MultiCtasKvMode


def _multi_wave_worker(cases: dict, out_path: str) -> None:
    """Subprocess body: one decode call per case, in order, so the log has one launch per case."""
    results = {}
    for case, cfg in cases.items():
        inp = _multi_wave_case_inputs(cfg)
        num_bytes = cfg["workspace_bytes"] or workspace_size
        storage, workspace_buffer = _sentinel_workspace(num_bytes, cfg["misalign"])
        assert workspace_buffer.data_ptr() % 16 == cfg["misalign"]
        result = _multi_wave_decode(
            inp, workspace_buffer, window_left=cfg["window_left"], return_lse=cfg["lse"]
        )
        output = result[0] if cfg["lse"] else result
        torch.cuda.synchronize()
        checks = {"tail": _untouched(storage[cfg["misalign"] + num_bytes :])}
        if "scratch_start" in cfg:
            start = cfg["scratch_start"]
            checks["scratch"] = _untouched(workspace_buffer[start:])
            guard = workspace_buffer[
                max(0, start - TRTLLM_GEN_WORKSPACE_CHECK_BYTES) : start
            ]
            checks["lse_guard"] = not cfg["lse"] or _untouched(guard)
        results[case] = (output.cpu(), checks)
        del inp, storage, workspace_buffer, result
    torch.save(results, out_path)


def _run_multi_wave_worker(
    cases: dict, out_path: str, flag: Union[str, None], worker="_multi_wave_worker"
) -> dict:
    """Run `worker` in a subprocess with the flag set to `flag` (None: unset)."""
    env = dict(os.environ, FLASHINFER_LOG_LEVEL="DEBUG")
    env.pop(MULTI_WAVE_KV_SPLIT_ENV, None)
    if flag is not None:
        env[MULTI_WAVE_KV_SPLIT_ENV] = flag
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    script = (
        f"from tests.attention.test_trtllm_gen_attention_decode import {worker}\n"
        f"{worker}({cases!r}, {out_path!r})\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    # One final-launch line per decode call; a capacity retry logs only its launched attempt.
    # A worker that makes several calls for a case saves their count under "launches"; the
    # calls of one case must launch identically.
    launches = iter(_MULTI_WAVE_FINAL_LAUNCH.findall(result.stdout))
    saved = torch.load(out_path)
    counts = saved.pop("launches", {})
    runs = {}
    for case in cases:
        group = [next(launches, None) for _ in range(counts.get(case, 1))]
        assert None not in group and len(set(group)) == 1, (case, group)
        name, mode, x, y, z = group[0]
        runs[case] = (*saved[case], name, int(mode), int(x) * int(y) * int(z))
    assert next(launches, None) is None, result.stdout[-2000:]
    return runs


@pytest.fixture(scope="module")
def multi_wave_runs(tmp_path_factory):
    # The env is read once per process: one subprocess per setting runs every case.
    sm_count = _multi_wave_sm_count()
    cases = _multi_wave_cases(sm_count)
    out_dir = tmp_path_factory.mktemp("multi_wave")
    runs = {
        opt_in: _run_multi_wave_worker(
            cases, str(out_dir / f"{opt_in}.pt"), "1" if opt_in else None
        )
        for opt_in in (False, True)
    }
    return sm_count, cases, runs


@pytest.mark.parametrize("case", list(_multi_wave_cases(148)))
def test_trtllm_batch_decode_multi_wave_kv_split(case: str, multi_wave_runs) -> None:
    sm_count, cases, runs = multi_wave_runs
    cfg = cases[case]
    output, checks, name, mode, num_ctas = runs[True][case]
    stock_output, stock_checks, stock_name, stock_mode, stock_num_ctas = runs[False][
        case
    ]
    for run_checks in (checks, stock_checks):
        assert run_checks["tail"], f"{case}: decode wrote past the workspace"
        assert run_checks.get("lse_guard", True), (
            f"{case}: decode wrote into the LSE guard"
        )

    # Unset: the stock one-wave split. Multi-CTA never launches more CTAs than SMs.
    assert stock_mode == _MULTI_CTAS_KV_DISABLED or stock_num_ctas <= sm_count
    if "scratch_start" in cfg:
        assert stock_checks["scratch"], (
            "default run wrote partials for a one-split shape"
        )

    # Opt-in.
    if cfg["expect"] == "unchanged":
        # The split is unchanged, or the multi-wave split did not fit: exactly the stock launch.
        assert (name, mode, num_ctas) == (stock_name, stock_mode, stock_num_ctas)
        assert torch.equal(output, stock_output)
    else:
        # More CTAs than SMs and than the stock launch, with multi-CTA KV on.
        assert num_ctas > max(sm_count, stock_num_ctas), (num_ctas, stock_num_ctas)
        assert mode != _MULTI_CTAS_KV_DISABLED
        if cfg["expect"] == "capped":
            base_ctas = 2 * cfg["batch_size"]
            assert num_ctas < (4 * sm_count // base_ctas) * base_ctas
        if "scratch_start" in cfg:
            assert not checks["scratch"], (
                "multi-wave split did not run at exact capacity"
            )
        if cfg["expect"] == "cga_gmem":
            assert (stock_mode, mode) == (_CGA_SMEM_REDUCTION, _GMEM_REDUCTION), (
                name,
                mode,
            )

    # Both runs match an fp32 reference (sdpa_paged_reference on the dequantized Q/K/V).
    inp = _multi_wave_case_inputs(cfg)
    for out in (output, stock_output):
        _assert_multi_wave_matches_fp32_reference(
            inp, out.to(GPU_DEVICE), cfg["q_dtype"], cfg["window_left"]
        )


# Wave fill (FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT=2): when one wave of CTAs gives 1..15 KV
# splits, the split is chosen by wave fill (_wave_fill_splits) and may use up to 8 waves. Base
# CTAs above the SM count keep the =1 rule; one-wave splits >= 16 stay stock.
_WAVE_FILL_LONG_KV = 16 * 4096
_WAVE_FILL_INVALID_FLAGS = ("", "0", "3", "12", "2 ", "true")


def _wave_fill_splits(m: int, base: int, window: int) -> int:
    """The split =2 picks for `base` base CTAs on m SMs when one wave gives 1..15 splits.

    Mirrors computeCtaAndClusterConfig without the tuned maximum, which does not bind for the
    fp8-Q cases that check the exact split.
    """
    one_wave = m // base
    assert 1 <= one_wave < 16, (m, base)
    if one_wave > 8:
        splits = min(16, 4 * m // base)
        return (
            splits if splits > one_wave and -(-window // splits) >= 4096 else one_wave
        )

    def slots(splits):
        return -(-base * splits // m) * m

    last = fullest = one_wave
    for splits in range(one_wave + 1, 17):
        if base * splits > 8 * m or -(-window // splits) < 4096:
            break
        last = splits
        if splits * slots(fullest) > fullest * slots(splits):
            fullest = splits
    return next(
        s
        for s in range(last, one_wave - 1, -1)
        if s == one_wave or 5 * s * slots(fullest) >= 4 * fullest * slots(s)
    )


def _batch_for_one_wave(m: int, lo: int, hi: int, largest: bool = False):
    """A batch whose one-wave split m // (2 x batch) is in [lo, hi], or None.

    The smallest such batch, or the largest with `largest`.
    """
    batches = [b for b in range(1, m + 1) if lo <= m // (2 * b) <= hi]
    return (max(batches) if largest else min(batches)) if batches else None


def _wave_fill_cases(m: int) -> dict:
    """Decode cases for SM count m. expect: what the =2 run does.

    rule: the split of _wave_fill_splits (stock launch if it is the one-wave split).
    unchanged: the stock launch (bitwise). as_flag_1: the =1 launch (bitwise).
    engages: the rule must raise the split here. differs_from_flag_1: =1 launches otherwise.
    exact: check the CTA count (q_len 1, fp8 Q).
    """
    cases = {}
    long_kv = _WAVE_FILL_LONG_KV

    def add(name, expect, batch_size, q_len=1, **kw):
        cfg = dict(batch_size=batch_size, q_len=q_len, head_grp_size=16, head_dim=128)
        cfg.update(q_dtype="fp8", kv_dtype="fp8", max_kv_len=long_kv, window_left=-1)
        cfg.update(
            page_size=16, workspace_bytes=None, misalign=0, lse=False, expect=expect
        )
        cfg.update(max_seq_len=None, graph=False, engages=False, exact=True)
        cfg.update(differs_from_flag_1=False, base=2 * (batch_size or 0))
        cfg.update(kw)
        if expect == "rule" and batch_size:
            window = cfg["max_seq_len"] or cfg["max_kv_len"]
            cfg["splits"] = _wave_fill_splits(m, cfg["base"], window)
        cases[name] = cfg

    one_wave = {k: _batch_for_one_wave(m, k, k, largest=True) for k in range(1, 16)}
    # Every one-wave split of the fill branch (1..8) and of the 4-wave branch (9..15). On 148 and
    # 152 SMs, one_wave_5 takes split 16 at a fill of exactly 4/5 of the fullest, and one_wave_7
    # rejects 16 for its fill.
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15):
        add(f"one_wave_{k}", "rule", one_wave[k], engages=True)
    add("one_wave_1-smallest", "rule", _batch_for_one_wave(m, 1, 1), engages=True)
    one_wave_16 = _batch_for_one_wave(m, 16, 31, largest=True)
    add("one_wave_16", "unchanged", one_wave_16)
    # Base CTAs above the SM count: the =1 rule (4 waves), engaged or not.
    add("base_over_sms", "as_flag_1", m // 2 + 1)
    add("base_2x_sms", "as_flag_1", m, max_kv_len=2048)
    add("base_over_2x_sms", "as_flag_1", m + 1, max_kv_len=2048)
    # =2 raises a one-wave split of 1 to 8 waves where =1 uses 4. Both modes keep the stock
    # split when the effective window is too short to amortize multi-wave reduction.
    cases["one_wave_1"]["differs_from_flag_1"] = True
    add("one_wave_1-kv_2048", "unchanged", one_wave[1], max_kv_len=2048)
    # The window per split, ceil(window / split), must be >= 4096: 4095 x split + 1 is the
    # shortest window that allows a split. The fill branch then stops at that split.
    b4, b9 = one_wave[4], one_wave[9]
    s4 = _wave_fill_splits(m, 2 * b4, long_kv) if b4 else 0
    s9 = _wave_fill_splits(m, 2 * b9, long_kv) if b9 else 0
    add("one_wave_4-window_min", "rule", b4, max_kv_len=4095 * s4 + 1, engages=True)
    add("one_wave_4-window_short", "rule", b4, max_kv_len=4095 * s4)
    add("one_wave_9-window_min", "rule", b9, max_kv_len=4095 * s9 + 1, engages=True)
    add("one_wave_9-window_short", "unchanged", b9, max_kv_len=4095 * s9)
    add("one_wave_4-sliding_window", "unchanged", b4, window_left=1023)
    # Head 512 with 16/2 heads and q_len 6: separate reducer, base CTAs = 4 x batch; at base
    # CTAs = SMs the split uses 8 waves.
    head512 = dict(head_grp_size=8, head_dim=512, page_size=64)
    add("head512-one_wave_1", "rule", m // 8 + 1, 6, base=4 * (m // 8 + 1), **head512)
    add("head512-eight_waves", "rule", m // 4, 6, base=4 * (m // 4), **head512)
    cases["head512-eight_waves"]["engages"] = True
    # Numerics: multi-token Q, bf16 Q and LSE. With bf16 Q and 768-token KV the tuned maximum
    # binds, and the window is too short to raise the split.
    add("one_wave_4-q6", "rule", b4, 6, exact=False, engages=True)
    add("one_wave_4-bf16q", "rule", b4, q_dtype="bf16", exact=False, engages=True)
    add("one_wave_4-bf16q-kv_768", "unchanged", b4, q_dtype="bf16", max_kv_len=768)
    add("one_wave_4-lse", "rule", b4, lse=True, engages=True)
    # max_seq_len above the KV lengths (as under CUDA graphs): most splits get no KV.
    add("one_wave_4-loose_bound", "rule", b4, max_kv_len=4096, max_seq_len=long_kv)
    cases["one_wave_4-loose_bound"]["engages"] = True
    # CUDA graph captured at max_seq_len with a caller-owned counter buffer, replayed three
    # times with other KV lengths: the counters must return to zero after every launch.
    add("one_wave_2-graph", "rule", one_wave[2], max_seq_len=long_kv, graph=True)
    cases["one_wave_2-graph"]["engages"] = True
    # Scratch capacity of the raised split (swapsMmaAb Q16: stepQ 16, headDimPerCtaV 128).
    need = _multi_wave_scratch_bytes(m, s4 * 2 * (b4 or 0), 16, 128)
    for short in (False, True):
        add(
            f"one_wave_4-capacity_{'one_byte_short' if short else 'exact'}",
            "unchanged" if short else "rule",
            b4,
            workspace_bytes=need - int(short),
            scratch_start=0,
            engages=not short,
        )
        # The same with LSE, the workspace 8 bytes past a 16-byte boundary (the launcher pads
        # 8 bytes before the softmax stats).
        lse_bytes = (
            _trtllm_gen_softmax_slab_bytes(32, b4 or 0, 1)
            + TRTLLM_GEN_WORKSPACE_CHECK_BYTES
        )
        add(
            f"one_wave_4-capacity_lse_misaligned-{'one_byte_short' if short else 'exact'}",
            "unchanged" if short else "rule",
            b4,
            workspace_bytes=8 + lse_bytes + need - int(short),
            misalign=8,
            lse=True,
            scratch_start=8 + lse_bytes,
            engages=not short,
        )
    # Scratch capacity of the eight-wave head-512 split (separate reducer; keepsMmaAb Q64:
    # stepQ 64, headDimPerCtaV 256).
    head512_cfg = cases["head512-eight_waves"]
    need = _multi_wave_scratch_bytes(
        m, head512_cfg.get("splits", 0) * head512_cfg["base"], 64, 256
    )
    for short in (False, True):
        add(
            f"head512-eight_waves-capacity_{'one_byte_short' if short else 'exact'}",
            "unchanged" if short else "rule",
            m // 4,
            6,
            base=4 * (m // 4),
            workspace_bytes=need - int(short),
            scratch_start=0,
            engages=not short,
            **head512,
        )
    return cases


def _wave_fill_decode(inp, workspace_buffer, cfg, counter_buffer=None):
    return _multi_wave_decode(
        inp,
        workspace_buffer,
        window_left=cfg["window_left"],
        max_seq_len=cfg["max_seq_len"],
        return_lse=cfg["lse"],
        counter_buffer=counter_buffer,
    )


def _wave_fill_worker(cases: dict, out_path: str) -> None:
    """Subprocess body for the =2 cases: _multi_wave_worker plus LSE, a given max_seq_len, and
    CUDA graph capture (calls: eager, capture, then one eager call per replay)."""
    results, launches = {}, {}
    for case, cfg in cases.items():
        inp = _multi_wave_case_inputs(cfg)
        if cfg["graph"]:
            inp["seq_lens"] = inp["seq_lens"].to(GPU_DEVICE)
        num_bytes = cfg["workspace_bytes"] or workspace_size
        storage, workspace_buffer = _sentinel_workspace(num_bytes, cfg["misalign"])

        result = _wave_fill_decode(inp, workspace_buffer, cfg)
        output, lse = result if cfg["lse"] else (result, None)
        replay = None
        if cfg["graph"]:
            counters = torch.zeros(
                get_trtllm_gen_multi_ctas_kv_counter_bytes(
                    cfg["batch_size"], 2 * cfg["head_grp_size"], _multi_wave_sm_count()
                ),
                dtype=torch.uint8,
                device=GPU_DEVICE,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = _wave_fill_decode(inp, workspace_buffer, cfg, counters)
            generator = torch.Generator().manual_seed(1)
            replay = []
            for hi in (cfg["max_kv_len"] // 16, cfg["max_kv_len"], 64):
                new_lens = torch.randint(
                    1,
                    hi + 1,
                    (cfg["batch_size"],),
                    dtype=torch.int32,
                    generator=generator,
                )
                inp["seq_lens"].copy_(new_lens)
                graph.replay()
                torch.cuda.synchronize()
                replayed, zeroed = captured.cpu(), bool((counters == 0).all().item())
                eager = _wave_fill_decode(inp, workspace_buffer, cfg, counters)
                torch.cuda.synchronize()
                replay.append((replayed, eager.cpu(), new_lens, zeroed))
            launches[case] = 2 + len(replay)
            del graph, captured, eager, counters
        torch.cuda.synchronize()
        checks = {"tail": _untouched(storage[cfg["misalign"] + num_bytes :])}
        if "scratch_start" in cfg:
            start = cfg["scratch_start"]
            checks["scratch"] = _untouched(workspace_buffer[start:])
            guard = workspace_buffer[
                max(0, start - TRTLLM_GEN_WORKSPACE_CHECK_BYTES) : start
            ]
            checks["lse_guard"] = not cfg["lse"] or _untouched(guard)
        results[case] = (
            output.cpu(),
            None if lse is None else lse.cpu(),
            checks,
            replay,
        )
        del inp, storage, workspace_buffer, result
    results["launches"] = launches
    torch.save(results, out_path)


@pytest.fixture(scope="module")
def wave_fill_runs(tmp_path_factory):
    # The flag is read once per process: one subprocess per value runs every case.
    sm_count = _multi_wave_sm_count()
    cases = _wave_fill_cases(sm_count)
    runnable = {name: cfg for name, cfg in cases.items() if cfg["batch_size"]}
    out_dir = tmp_path_factory.mktemp("wave_fill")
    runs = {
        flag: _run_multi_wave_worker(
            runnable, str(out_dir / f"flag_{flag}.pt"), flag, "_wave_fill_worker"
        )
        for flag in (None, "1", "2")
    }
    return sm_count, cases, runs


def _assert_wave_fill_matches_fp32_reference(inp, output, cfg) -> None:
    output = output.to(GPU_DEVICE).float()
    output_ref = _assert_multi_wave_matches_fp32_reference(
        inp, output, cfg["q_dtype"], cfg["window_left"]
    ).float()
    # Long-KV outputs are ~1e-2, under the fp8 atol, so the elementwise check alone
    # would accept an all-zero output.
    rel_err = ((output - output_ref).norm() / output_ref.norm()).item()
    assert rel_err < (0.1 if cfg["q_dtype"] == "fp8" else 0.05), rel_err


@pytest.mark.parametrize("case", list(_wave_fill_cases(148)))
def test_trtllm_batch_decode_wave_fill_kv_split(case: str, wave_fill_runs) -> None:
    sm_count, cases, runs = wave_fill_runs
    cfg = cases[case]
    if not cfg["batch_size"]:
        pytest.skip(f"no batch gives this case's one-wave split on {sm_count} SMs")
    run, stock, flag_1 = runs["2"][case], runs[None][case], runs["1"][case]
    output, lse, checks, replay, name, mode, num_ctas = run
    for each in (run, stock, flag_1):
        assert each[2]["tail"], f"{case}: decode wrote past the workspace"
        assert each[2].get("lse_guard", True), (
            f"{case}: decode wrote into the LSE guard"
        )
        for replayed, eager, _, zeroed in each[3] or ():
            assert zeroed, "graph replay left the multi-CTA KV counters nonzero"
            assert torch.equal(replayed, eager), (
                "graph replay differs from eager decode"
            )

    expect = cfg["expect"]
    if expect == "rule":
        raised = cfg["splits"] > sm_count // cfg["base"]
        expect = "engaged" if raised else "unchanged"
    if cfg["engages"]:
        assert expect == "engaged", f"{case} does not raise the split on {sm_count} SMs"
    if cfg["differs_from_flag_1"]:
        assert (name, mode, num_ctas) != flag_1[4:], case

    if expect in ("unchanged", "as_flag_1"):
        same = stock if expect == "unchanged" else flag_1
        assert (name, mode, num_ctas) == same[4:]
        assert torch.equal(output, same[0])
        if cfg["lse"]:
            assert torch.equal(lse, same[1])
    else:
        assert mode != _MULTI_CTAS_KV_DISABLED
        assert num_ctas > stock[6], (num_ctas, stock[6])
        if cfg["exact"]:
            assert num_ctas == cfg["splits"] * cfg["base"], (num_ctas, cfg["splits"])
        if "scratch_start" in cfg:
            assert not checks["scratch"], "raised split did not run at exact capacity"
        if cfg["lse"]:
            # The fp8-Q LSE has no reliable fp32 reference; the stock split is the reference.
            assert torch.isfinite(lse).all()
            torch.testing.assert_close(lse, stock[1], rtol=1e-3, atol=1.2e-2)

    inp = _multi_wave_case_inputs(cfg)
    _assert_wave_fill_matches_fp32_reference(inp, output, cfg)
    for _, eager, new_lens, _ in replay or ():
        inp["seq_lens"] = new_lens
        _assert_wave_fill_matches_fp32_reference(inp, eager, cfg)


@pytest.fixture(scope="module")
def wave_fill_flag_runs(tmp_path_factory):
    sm_count = _multi_wave_sm_count()
    cases = {"one_wave_1": _wave_fill_cases(sm_count)["one_wave_1"]}
    out_dir = tmp_path_factory.mktemp("wave_fill_flags")
    flags = (None, "1", "2", *_WAVE_FILL_INVALID_FLAGS)
    return {
        flag: _run_multi_wave_worker(
            cases, str(out_dir / f"flag_{i}.pt"), flag, "_wave_fill_worker"
        )["one_wave_1"]
        for i, flag in enumerate(flags)
    }


@pytest.mark.parametrize("flag", _WAVE_FILL_INVALID_FLAGS)
def test_trtllm_batch_decode_wave_fill_flag_values(flag: str, wave_fill_flag_runs):
    # Only the exact strings "1" and "2" opt in; any other value keeps the stock split.
    runs = wave_fill_flag_runs
    assert len({runs[None][4:], runs["1"][4:], runs["2"][4:]}) == 3
    assert runs[flag][4:] == runs[None][4:]
    assert torch.equal(runs[flag][0], runs[None][0])


def test_trtllm_batch_decode_rejects_undersized_workspace():
    # The stock split writes its split-KV partials to the rest of the workspace. With 8
    # head groups one wave gives SMs // 8 > 16 KV splits, and 98304 tokens are too long
    # for the 16-split CGA clamp, so they are reduced through global memory. A workspace
    # too small for them raises before the launch instead of being written past its end;
    # the size the error names is enough and is the smallest that is.
    if _multi_wave_sm_count() // 8 <= 16:
        pytest.skip("needs more than 16 one-wave KV splits")
    if os.environ.get(MULTI_WAVE_KV_SPLIT_ENV):
        pytest.skip("checks the stock split")
    inp = _multi_wave_inputs(1, 1, 8, 4, 128, "bf16", "bf16", 98304)
    reference = _multi_wave_decode(inp, create_workspace_buffers(GPU_DEVICE)[0])
    storage, workspace_buffer = _sentinel_workspace(4096)
    with pytest.raises(RuntimeError, match="Increase the workspace buffer size") as e:
        _multi_wave_decode(inp, workspace_buffer)
    torch.cuda.synchronize()
    assert _untouched(storage[4096:]), "decode wrote past the workspace"
    need = int(re.search(r"with size (\d+),", str(e.value)).group(1))
    storage, workspace_buffer = _sentinel_workspace(need)
    output = _multi_wave_decode(inp, workspace_buffer)
    torch.cuda.synchronize()
    assert _untouched(storage[need:]), "decode wrote past the workspace"
    assert torch.equal(output, reference)
    with pytest.raises(RuntimeError, match="Increase the workspace buffer size"):
        _multi_wave_decode(inp, _sentinel_workspace(need - 1)[1])
