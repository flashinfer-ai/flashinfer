import pytest
import torch
from tests.attention.test_helpers.sink_attention_reference import sink_attention_unified
from tests.infra.test_helpers.parametrize import (
    parametrize_product,
    pairwise_product_cases,
)

import flashinfer
from flashinfer import SfLayout
from flashinfer.jit.xqa import sm90_m16_spec_dec_eligible
from flashinfer.utils import get_compute_capability, get_device_sm_count
from flashinfer.fp4_quantization import (
    nvfp4_quantize,
    e2m1_and_ufp8sf_scale_to_float,
)

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
}

GPU_DEVICE = "cuda:0"

global_workspace_buffer = None  # can be empty initialized
global_xqa_workspace_buffer = None  # must be zero initialized
workspace_size = 256 * 1024 * 1024


def to_float8(x, dtype=torch.float8_e4m3fn):
    finfo = torch.finfo(dtype)
    min_val, max_val = x.aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-12)
    scale = finfo.max / amax * 0.1
    x_scl_sat = (x * scale).clamp(min=finfo.min, max=finfo.max)
    return x_scl_sat.to(dtype), scale.float().reciprocal()


def to_nvfp4(x):
    # Get the amax
    min_val, max_val = x.float().aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-12)
    # The global scale, which is amax / (448. * 6.)
    global_scale = amax / (448.0 * 6.0)
    global_scale_inv = 1.0 / global_scale
    # Global sf is 1 for now.
    val, sf = nvfp4_quantize(x, global_scale_inv, sfLayout=SfLayout.layout_linear)
    return val, sf.reshape(*val.shape[:-1], sf.shape[-1]), global_scale


def nvfp4_to_float(x, sf, global_sf):
    x_flatten = x.reshape(-1, x.shape[-1])
    sf_flatten = sf.reshape(-1, sf.shape[-1])
    x_dq_flatten = e2m1_and_ufp8sf_scale_to_float(
        x_flatten, sf_flatten, global_sf, sf_vec_size=16, is_sf_swizzled_layout=False
    )
    return x_dq_flatten.reshape(*x.shape[:-1], -1).to(GPU_DEVICE)


def generate_seq_lens_decode(batch_size, q_len_per_req, max_in_kv_len):
    q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)
    in_kv_lens = torch.randint(0, max_in_kv_len + 1, (batch_size,), dtype=torch.int)
    in_kv_lens[-1] = max_in_kv_len
    seq_lens = q_lens + in_kv_lens
    return q_lens, in_kv_lens, seq_lens


def generate_cumsum_lens(lens):
    return torch.cat(
        [
            torch.tensor([0], dtype=torch.int32, device=GPU_DEVICE),
            torch.cumsum(lens.to(GPU_DEVICE), dim=0, dtype=torch.int32),
        ]
    )


def create_query_tensor(q_lens, num_qo_heads, head_dim, q_dtype):
    q = torch.randn(
        torch.sum(q_lens).item(),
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
    batch_size,
    seq_lens,
    page_size,
    num_kv_heads,
    head_dim,
    kv_dtype,
    ref_kv_dtype,
    kv_layout="NHD",
):
    # Create separate K and V caches with specified layout (NHD or HND)
    max_seq_len = torch.max(seq_lens).item()
    num_pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_pages = num_pages_per_seq * batch_size
    ref_kv_dtype_torch = DTYPE_MAP[ref_kv_dtype]
    if kv_dtype != "fp8" and kv_dtype != "nvfp4":
        assert kv_dtype == ref_kv_dtype, (
            "kv_dtype and ref_kv_dtype must be the same for non-fp8 kv_cache"
        )

    # Create cache with specified layout
    if kv_layout == "NHD":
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
    else:  # HND layout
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

    k_global_scale = None
    v_global_scale = None
    # Convert K and V separately to fp8 if needed
    if kv_dtype == "fp8":
        k_cache, k_scale = to_float8(k_cache / 4.0)
        v_cache, v_scale = to_float8(v_cache / 4.0)
        # use high precision and fake-quantization for reference to avoid precision/functional issue
        ref_kv_cache = torch.stack(
            [
                k_cache.to(ref_kv_dtype_torch) * k_scale,
                v_cache.to(ref_kv_dtype_torch) * v_scale,
            ],
            dim=1,
        )
    elif kv_dtype == "nvfp4":
        k_cache, k_scale, k_global_scale = to_nvfp4(k_cache)
        v_cache, v_scale, v_global_scale = to_nvfp4(v_cache)
        k_cache_dq = nvfp4_to_float(k_cache, k_scale, k_global_scale)
        v_cache_dq = nvfp4_to_float(v_cache, v_scale, v_global_scale)
        ref_kv_cache = torch.stack(
            [
                k_cache_dq.to(ref_kv_dtype_torch),
                v_cache_dq.to(ref_kv_dtype_torch),
            ],
            dim=1,
        )
    else:
        k_scale = v_scale = 1.0
        ref_kv_cache = torch.stack([k_cache, v_cache], dim=1)
    # Combine K and V into interleaved format for the API
    kv_cache = torch.stack([k_cache, v_cache], dim=1)

    return kv_cache, k_scale, v_scale, k_global_scale, v_global_scale, ref_kv_cache


def create_page_table(batch_size, seq_lens, page_size):
    # Ensure seq_lens is on GPU and calculate page_per_seq on GPU
    seq_lens = seq_lens.to(GPU_DEVICE)
    page_per_seq = (seq_lens + page_size - 1) // page_size
    max_num_pages_per_seq = torch.max(page_per_seq).item()

    # Generate sequential page IDs
    total_pages_needed = torch.sum(page_per_seq).item()
    all_page_ids = torch.arange(
        total_pages_needed, dtype=torch.int32, device=GPU_DEVICE
    )

    # Use cumsum to create page offsets for each sequence
    page_offsets = torch.cat(
        [
            torch.tensor([0], device=GPU_DEVICE, dtype=torch.int32),
            torch.cumsum(page_per_seq[:-1], dim=0, dtype=torch.int32),
        ]
    )

    # Create page tables using broadcasting
    page_idx_range = torch.arange(
        max_num_pages_per_seq, device=GPU_DEVICE, dtype=torch.int32
    ).unsqueeze(0)
    page_tables = (
        page_offsets.unsqueeze(1) + page_idx_range
    )  # [batch_size, max_num_pages_per_seq]

    return page_tables, all_page_ids, page_per_seq


def flatten_paged_kv(
    ref_kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
    kv_last_page_len: torch.Tensor,
    kv_layout: str = "NHD",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build flat K/V and token-level indptr from paged KV cache and page table.

    Supports both NHD and HND layouts.
    Optimized to avoid loops using vectorized operations.
    """
    device = ref_kv_cache.device
    batch_size = int(page_table.shape[0])

    # Calculate number of pages per sequence
    page_per_seq = (seq_lens + page_size - 1) // page_size
    max_pages = int(page_per_seq.max().item())

    # Gather all pages at once using advanced indexing
    # page_table shape: [batch_size, max_pages]
    if kv_layout == "NHD":
        # ref_kv_cache: [num_pages_total, 2, page_size, num_heads, head_dim]
        # Gather: [batch_size, max_pages, page_size, num_heads, head_dim]
        k_pages = ref_kv_cache[
            page_table, 0
        ]  # [batch_size, max_pages, page_size, num_heads, head_dim]
        v_pages = ref_kv_cache[page_table, 1]
    else:  # HND
        # ref_kv_cache: [num_pages_total, 2, num_heads, page_size, head_dim]
        # Gather: [batch_size, max_pages, num_heads, page_size, head_dim]
        k_pages = ref_kv_cache[
            page_table, 0
        ]  # [batch_size, max_pages, num_heads, page_size, head_dim]
        v_pages = ref_kv_cache[page_table, 1]
        # Transpose to NHD: [batch_size, max_pages, num_heads, page_size, head_dim] -> [batch_size, max_pages, page_size, num_heads, head_dim]
        k_pages = k_pages.transpose(2, 3)
        v_pages = v_pages.transpose(2, 3)

    # Reshape to [batch_size, max_pages * page_size, num_heads, head_dim]
    num_heads = k_pages.shape[-2]
    head_dim = k_pages.shape[-1]
    k_pages = k_pages.reshape(batch_size, max_pages * page_size, num_heads, head_dim)
    v_pages = v_pages.reshape(batch_size, max_pages * page_size, num_heads, head_dim)

    # Create token indices for each sequence using vectorized operations
    # For each batch, we need to extract [:seq_len] tokens
    max_seq_len = seq_lens.max().item()
    token_idx = torch.arange(max_seq_len, device=device, dtype=torch.int32).unsqueeze(
        0
    )  # [1, max_seq_len]
    token_mask = token_idx < seq_lens.unsqueeze(1)  # [batch_size, max_seq_len]

    # Gather valid tokens for all sequences at once
    # Expand k_pages and v_pages to max_seq_len, then mask
    k_gathered = k_pages[
        :, :max_seq_len, :, :
    ]  # [batch_size, max_seq_len, num_heads, head_dim]
    v_gathered = v_pages[
        :, :max_seq_len, :, :
    ]  # [batch_size, max_seq_len, num_heads, head_dim]

    # Flatten and filter by mask
    k_gathered_flat = k_gathered.reshape(
        -1, num_heads, head_dim
    )  # [batch_size * max_seq_len, num_heads, head_dim]
    v_gathered_flat = v_gathered.reshape(-1, num_heads, head_dim)
    token_mask_flat = token_mask.reshape(-1)  # [batch_size * max_seq_len]

    # Keep only valid tokens
    k_flat = k_gathered_flat[token_mask_flat]
    v_flat = v_gathered_flat[token_mask_flat]

    kv_indptr_tokens = torch.cat(
        [
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.cumsum(seq_lens, dim=0, dtype=torch.int32),
        ]
    )
    return k_flat, v_flat, kv_indptr_tokens


def create_workspace_buffers(device):
    # Lazily initialize and reuse global workspace buffers
    global global_workspace_buffer, global_xqa_workspace_buffer
    if global_workspace_buffer is None:
        global_workspace_buffer = torch.empty(
            workspace_size, dtype=torch.int8, device=device
        )
    if global_xqa_workspace_buffer is None:
        global_xqa_workspace_buffer = torch.zeros(
            workspace_size, dtype=torch.int8, device=device
        )
    return global_xqa_workspace_buffer, global_workspace_buffer


def create_output(q, o_dtype):
    """Create output tensor for the given query and output dtype."""
    if o_dtype == "fp8":
        o_scale = torch.rand(1).item() * 0.5 + 0.5  # Scale range: 0.5 ~ 1.0
        out = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
    else:
        o_scale = 1.0
        out = torch.empty(q.shape, dtype=DTYPE_MAP[o_dtype], device=q.device)

    return out, o_scale


def get_last_page_len(seq_lens, page_size):
    """Get the valid token count in the last page for each sequence"""
    last_page_len = seq_lens % page_size
    # If the sequence length is a multiple of page_size, the last page is full
    last_page_len = torch.where(last_page_len == 0, page_size, last_page_len)
    return last_page_len


def generate_spec_dec_mask(
    batch_size: int,
    q_seq_len: int,
    device: torch.device,
    mask_mode: str = "causal",
) -> torch.Tensor:
    """Packed draft-block attention mask for speculative decoding.

    mask_mode "causal": draft token i attends to draft tokens j <= i;
    "full": every draft token attends to all draft tokens. The KV prefix is
    always fully visible. Returns [batch_size, q_seq_len,
    divUp(q_seq_len, 32) * 2] uint16.
    """
    num_packed_masks_per_token = (q_seq_len + 31) // 32

    q_indices = torch.arange(q_seq_len, device=device, dtype=torch.int32).unsqueeze(1)
    kv_indices = torch.arange(q_seq_len, device=device, dtype=torch.int32).unsqueeze(0)

    if mask_mode == "causal":
        causal_bool_mask = kv_indices <= q_indices
    elif mask_mode == "full":
        causal_bool_mask = torch.ones(
            q_seq_len, q_seq_len, device=device, dtype=torch.bool
        )
    else:
        raise ValueError(f"Unsupported spec-decode mask mode: {mask_mode}")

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


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@parametrize_product(
    {
        "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size,head_dim,spec_dec_mask_mode": [
            (*shape, mask_mode)
            for shape in [
                (4, 4, 64, 4, 2, 128),
                (4, 2, 16, 2, 4, 128),
                (4, 3, 32, 2, 6, 128),
                (4, 1, 16, 2, 1, 128),
                (4, 1, 32, 2, 5, 128),
                (128, 1, 64, 2, 6, 128),
                (256, 1, 64, 4, 8, 128),
                # 32 q heads / 2 kv heads (group ratio 16)
                (4, 1, 32, 2, 16, 128),
                (4, 4, 32, 2, 16, 128),
                # head_dim 512 (Gemma-style GQA), decode only (no spec dec)
                (4, 1, 32, 2, 4, 512),
                (4, 1, 32, 2, 5, 512),
                (16, 1, 64, 2, 8, 512),
                (4, 1, 16, 2, 16, 512),
            ]
            for mask_mode in ["causal", "full"]
            if shape[1] > 1 or mask_mode == "causal"
        ],
        "window_left": [-1, 127],
        "q_dtype,kv_dtype,o_dtype": [
            ("bf16", "bf16", "bf16"),
            ("fp16", "fp16", "fp16"),
            ("bf16", "fp8", "bf16"),
            ("fp16", "fp8", "fp16"),
            ("bf16", "fp8", "fp8"),
            ("fp16", "fp8", "fp8"),
        ],
        "enable_pdl": [True, False, None],
        "enable_sink": [True, False],
        "max_in_kv_len": [110],
        "kv_layout": ["NHD", "HND"],
    },
    regular=pairwise_product_cases,
)
def test_xqa_batch_decode(
    batch_size,
    q_len_per_req,
    page_size,
    num_kv_heads,
    head_grp_size,
    head_dim,
    window_left,
    q_dtype,
    o_dtype,
    kv_dtype,
    enable_pdl,
    enable_sink,
    max_in_kv_len,
    kv_layout,
    spec_dec_mask_mode,
):
    """Test xqa_batch_decode_with_kv_cache across layouts and mask modes."""
    # Set up test parameters
    torch.manual_seed(0)

    # Generate random sequence lengths
    num_qo_heads = num_kv_heads * head_grp_size
    q_lens, in_kv_lens, seq_lens = generate_seq_lens_decode(
        batch_size, q_len_per_req, max_in_kv_len
    )

    # Create query tensor and related data
    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, q_dtype)
    q_indptr = generate_cumsum_lens(q_lens)

    # Create KV cache and related data
    kv_cache, k_scale, v_scale, _, _, ref_kv_cache = create_kv_cache(
        batch_size,
        seq_lens,
        page_size,
        num_kv_heads,
        head_dim,
        kv_dtype,
        "bf16" if q_dtype == "fp8" else q_dtype,
        kv_layout,
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)

    # Create output tensor and related data
    out, o_scale = create_output(q, o_dtype)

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
    # With a "full" draft-block mask, every draft token attends to the whole
    # sequence (prefix + all draft tokens); since seq_lens include the draft
    # tokens, that is exactly non-causal prefill over the paged KV cache.
    ref_causal = spec_dec_mask_mode == "causal"
    if not enable_sink:
        if q_len_per_req == 1:
            wrapper_ref = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
                workspace_buffer_ref, kv_layout, use_tensor_cores=True
            )
            wrapper_ref.plan(**plan_params)
            output_ref = wrapper_ref.run(ref_q, ref_kv_cache)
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
                    "causal": ref_causal,
                    "logits_soft_cap": 0.0,
                }
            )
            wrapper_ref.plan(**plan_params_prefill)
            output_ref = wrapper_ref.run(ref_q, ref_kv_cache)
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
        sink = torch.rand(num_qo_heads, device=GPU_DEVICE, dtype=torch.float32) * 5
        output_ref = sink_attention_unified(
            ref_q,
            k_flat,
            v_flat,
            sink,
            window_left,
            ref_causal if q_len_per_req > 1 else True,
            sm_scale,
            mode="varlen",
            batch_size=batch_size,
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr_tokens,
        )

    if q_len_per_req > 1:
        mask = generate_spec_dec_mask(
            batch_size, q_len_per_req, GPU_DEVICE, spec_dec_mask_mode
        )
    else:
        mask = None

    # Run xqa_batch_decode_with_kv_cache function
    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q.contiguous(),
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        torch.max(seq_lens).item(),
        q_scale * k_scale * sm_scale,  # bmm1_scale
        v_scale / o_scale,  # bmm2_scale
        window_left,  # window_left
        out=out,
        enable_pdl=enable_pdl,
        sinks=(sink if enable_sink else None),
        kv_layout=kv_layout,
        q_len_per_req=q_len_per_req,
        o_scale=o_scale,
        mask=mask,
    )

    # Verification
    torch.testing.assert_close(
        output.float(),
        output_ref.float() / o_scale,
        rtol=1e-1 if kv_dtype == "fp8" else 1e-2,
        atol=1e-1 if kv_dtype == "fp8" else 1e-2,
    )


def generate_causal_mask(
    batch_size: int,
    q_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate causal attention mask for speculative decoding."""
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


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
def test_batch_decode_tensor_cores_mtp_preserves_fallback():
    batch_size = 4
    q_len_per_req = 2
    page_size = 16
    num_kv_heads = 2
    head_grp_size = 4
    num_qo_heads = num_kv_heads * head_grp_size
    head_dim = 128
    kv_layout = "NHD"

    torch.manual_seed(0)
    q_lens, _, seq_lens = generate_seq_lens_decode(
        batch_size, q_len_per_req, max_in_kv_len=110
    )
    q, q_scale, _ = create_query_tensor(q_lens, num_qo_heads, head_dim, "bf16")
    kv_cache, k_scale, v_scale, _, _, _ = create_kv_cache(
        batch_size,
        seq_lens,
        page_size,
        num_kv_heads,
        head_dim,
        "bf16",
        "bf16",
        kv_layout,
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)
    mask = generate_causal_mask(batch_size, q_len_per_req, GPU_DEVICE)
    sm_scale = float(1.0 / (head_dim**0.5))

    workspace_direct, workspace_wrapper = create_workspace_buffers(GPU_DEVICE)
    workspace_wrapper.zero_()
    out_direct = torch.empty_like(q)
    output_direct = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q,
        kv_cache,
        workspace_direct,
        page_table,
        seq_lens.to(GPU_DEVICE),
        torch.max(seq_lens).item(),
        q_scale * k_scale * sm_scale,
        v_scale,
        out=out_direct,
        kv_layout=kv_layout,
        q_len_per_req=q_len_per_req,
        mask=mask,
    )

    wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace_wrapper, kv_layout, use_tensor_cores=True, backend="fa2"
    )
    wrapper.plan(
        kv_indptr,
        all_page_ids,
        kv_last_page_len.to(GPU_DEVICE),
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pos_encoding_mode="NONE",
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        block_tables=page_table,
        q_len_per_req=q_len_per_req,
    )
    assert not wrapper._use_xqa_mtp_decode

    output_wrapper = wrapper.run(q, kv_cache)

    torch.testing.assert_close(
        output_wrapper.float(),
        output_direct.float(),
        rtol=1e-2,
        atol=1e-2,
    )

    workspace_implicit = torch.zeros(
        workspace_size, dtype=torch.int8, device=GPU_DEVICE
    )
    wrapper_implicit = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace_implicit, kv_layout, use_tensor_cores=True, backend="fa2"
    )
    wrapper_implicit.plan(
        kv_indptr,
        all_page_ids,
        kv_last_page_len.to(GPU_DEVICE),
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pos_encoding_mode="NONE",
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len_per_req,
    )
    assert not wrapper_implicit._use_xqa_mtp_decode

    output_wrapper_implicit = wrapper_implicit.run(q, kv_cache)

    torch.testing.assert_close(
        output_wrapper_implicit.float(),
        output_direct.float(),
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize(
    "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size",
    [
        (4, 2, 32, 2, 4),
        (4, 4, 64, 4, 2),
        (4, 5, 16, 2, 8),
        # 32 q heads / 2 kv heads (group ratio 16)
        (4, 4, 32, 2, 16),
    ],
)
@pytest.mark.parametrize("window_left", [63, 127])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,o_dtype",
    [
        ("bf16", "bf16", "bf16"),
        ("bf16", "fp8", "bf16"),
    ],
)
@pytest.mark.parametrize("enable_sink", [True, False])
@pytest.mark.parametrize("spec_dec_mask_mode", ["causal", "full"])
@pytest.mark.parametrize(
    "max_in_kv_len",
    [
        300,
        # long context engages the multi-block (split-KV) path
        30000,
    ],
)
def test_xqa_batch_decode_spec_dec_sliding_window(
    batch_size,
    q_len_per_req,
    page_size,
    num_kv_heads,
    head_grp_size,
    window_left,
    q_dtype,
    kv_dtype,
    o_dtype,
    enable_sink,
    spec_dec_mask_mode,
    max_in_kv_len,
):
    """Speculative decode with a sliding window that actually truncates
    (kv_len >> window), unlike the main test where window_left exceeds every
    sequence length. This exercises the per-row window-edge masking in the
    spec-dec kernel; tile-granular or shared-anchor windowing fails it.
    """
    test_xqa_batch_decode(
        batch_size=batch_size,
        q_len_per_req=q_len_per_req,
        page_size=page_size,
        num_kv_heads=num_kv_heads,
        head_grp_size=head_grp_size,
        head_dim=128,
        window_left=window_left,
        q_dtype=q_dtype,
        o_dtype=o_dtype,
        kv_dtype=kv_dtype,
        enable_pdl=None,
        enable_sink=enable_sink,
        max_in_kv_len=max_in_kv_len,
        kv_layout="NHD",
        spec_dec_mask_mode=spec_dec_mask_mode,
    )


def generate_ragged_spec_dec_mask(
    q_lens: torch.Tensor,
    max_q_len: int,
    device: torch.device,
    mask_mode: str = "causal",
) -> torch.Tensor:
    """Packed draft-block mask for ragged speculative decoding.

    Rows are packed by cumulative draft lengths: request i contributes
    q_lens[i] rows, each spanning its own q_lens[i] draft columns. Row
    stride is sized by max_q_len: [total_q_tokens, divUp(max_q_len,32)*2]
    uint16.
    """
    num_packed_masks_per_token = (max_q_len + 31) // 32
    padded = num_packed_masks_per_token * 32
    rows = []
    for q_len in q_lens.tolist():
        q_indices = torch.arange(q_len, device=device, dtype=torch.int32).view(-1, 1)
        kv_indices = torch.arange(padded, device=device, dtype=torch.int32).view(1, -1)
        if mask_mode == "causal":
            m = (kv_indices <= q_indices) & (kv_indices < q_len)
        elif mask_mode == "full":
            m = (kv_indices < q_len).expand(q_len, -1)
        else:
            raise ValueError(f"Unsupported spec-decode mask mode: {mask_mode}")
        rows.append(m)
    bool_mask = torch.cat(rows, dim=0).view(-1, num_packed_masks_per_token, 32)
    bit_positions = torch.tensor(
        [1 << i for i in range(32)], device=device, dtype=torch.int64
    )
    mask_uint32 = (
        (bool_mask.to(torch.int64) * bit_positions).sum(dim=-1).to(torch.uint32)
    ).contiguous()
    return mask_uint32.view(torch.uint16)


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize(
    "q_lens_pattern,page_size,num_kv_heads,head_grp_size",
    [
        # max_q_len * head_grp_size <= 32: single token block per group
        ((1, 3, 2, 4), 32, 2, 4),
        # max_q_len * head_grp_size > 32: multiple token blocks per group,
        # short requests leave whole blocks with zero valid rows
        ((5, 1, 3, 2), 16, 2, 8),
        # 32 q heads / 2 kv heads (group ratio 16)
        ((1, 4, 2, 3), 32, 2, 16),
        # zero-length draft: a request whose drafts were all rejected owns no
        # query rows and must be skipped without touching its neighbors' masks
        ((5, 0, 3, 2), 16, 2, 8),
    ],
)
@pytest.mark.parametrize("window_left", [-1, 127])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,o_dtype",
    [
        ("bf16", "bf16", "bf16"),
        ("bf16", "fp8", "bf16"),
    ],
)
@pytest.mark.parametrize("enable_sink", [True, False])
@pytest.mark.parametrize("spec_dec_mask_mode", ["causal", "full"])
@pytest.mark.parametrize(
    "max_in_kv_len",
    [
        300,
        # long context engages the multi-block (split-KV) path
        30000,
    ],
)
def test_xqa_batch_decode_ragged_q(
    q_lens_pattern,
    page_size,
    num_kv_heads,
    head_grp_size,
    window_left,
    q_dtype,
    kv_dtype,
    o_dtype,
    enable_sink,
    spec_dec_mask_mode,
    max_in_kv_len,
):
    """Ragged speculative decode: per-request draft lengths via q_cu_seq_lens,
    with q packed as [total_q_tokens, num_heads, head_dim]."""
    torch.manual_seed(0)
    head_dim = 128
    batch_size = len(q_lens_pattern)
    num_qo_heads = num_kv_heads * head_grp_size
    max_q_len = max(q_lens_pattern)

    q_lens = torch.tensor(q_lens_pattern, dtype=torch.int32)
    in_kv_lens = torch.randint(0, max_in_kv_len + 1, (batch_size,), dtype=torch.int)
    in_kv_lens[-1] = max_in_kv_len
    seq_lens = q_lens + in_kv_lens

    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, q_dtype)
    q_indptr = generate_cumsum_lens(q_lens)

    kv_cache, k_scale, v_scale, _, _, ref_kv_cache = create_kv_cache(
        batch_size,
        seq_lens,
        page_size,
        num_kv_heads,
        head_dim,
        kv_dtype,
        q_dtype,
        "NHD",
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)
    out, o_scale = create_output(q, o_dtype)
    sm_scale = float(1.0 / (head_dim**0.5))

    ref_causal = spec_dec_mask_mode == "causal"
    if not enable_sink:
        wrapper_ref = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace_buffer_ref, "NHD"
        )
        wrapper_ref.plan(
            qo_indptr=q_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=all_page_ids,
            paged_kv_last_page_len=kv_last_page_len.to(GPU_DEVICE),
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            page_size=page_size,
            causal=ref_causal,
            logits_soft_cap=0.0,
            pos_encoding_mode="NONE",
            kv_data_type=ref_kv_cache.dtype,
            q_data_type=ref_q.dtype,
            window_left=window_left,
        )
        output_ref = wrapper_ref.run(ref_q, ref_kv_cache)
        sink = None
    else:
        k_flat, v_flat, kv_indptr_tokens = flatten_paged_kv(
            ref_kv_cache,
            page_table,
            seq_lens.to(GPU_DEVICE),
            page_size,
            kv_last_page_len,
            "NHD",
        )
        sink = torch.rand(num_qo_heads, device=GPU_DEVICE, dtype=torch.float32) * 5
        output_ref = sink_attention_unified(
            ref_q,
            k_flat,
            v_flat,
            sink,
            window_left,
            ref_causal,
            sm_scale,
            mode="varlen",
            batch_size=batch_size,
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr_tokens,
        )

    mask = generate_ragged_spec_dec_mask(
        q_lens, max_q_len, GPU_DEVICE, spec_dec_mask_mode
    )

    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q.contiguous(),
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        torch.max(seq_lens).item(),
        q_scale * k_scale * sm_scale,  # bmm1_scale
        v_scale / o_scale,  # bmm2_scale
        window_left,
        out=out,
        sinks=sink,
        kv_layout="NHD",
        q_len_per_req=max_q_len,
        o_scale=o_scale,
        mask=mask,
        q_cu_seq_lens=q_indptr,
    )

    torch.testing.assert_close(
        output.float(),
        output_ref.float() / o_scale,
        rtol=1e-1 if kv_dtype == "fp8" else 1e-2,
        atol=1e-1 if kv_dtype == "fp8" else 1e-2,
    )


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [12],
    reason="XQA with NVFP4 KV is only supported on SM120/SM121 GPUs",
)
@pytest.mark.parametrize(
    "batch_size,q_len_per_req,page_size,num_kv_heads,head_grp_size",
    [
        (1, 1, 16, 2, 4),
        (1, 1, 32, 2, 4),
        (4, 4, 64, 4, 2),
        (1, 1, 64, 2, 4),
        (1, 1, 64, 2, 8),
        (1, 1, 128, 2, 4),
    ],
)
@pytest.mark.parametrize("window_left", [-1])
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,o_dtype",
    [
        ("fp16", "nvfp4", "fp16"),
        ("bf16", "nvfp4", "bf16"),
    ],
)
@pytest.mark.parametrize("enable_pdl", [False])
@pytest.mark.parametrize("enable_sink", [False])
# max_in_kv_len must exceed page_size so sequences span multiple pages; otherwise
# the scale-factor *page* stride is never exercised and the sf_layout="separate"
# case below cannot catch a wrong SF page stride.
@pytest.mark.parametrize("max_in_kv_len", [300])
@pytest.mark.parametrize("kv_layout", ["NHD"])
# "stacked": SF cache shares the torch.stack([k, v], dim=1) layout of the data
# cache, so after conversion to head units the SF strides equal the data-cache
# strides -- this passes identically with or without the SF-stride fix.
# "separate": K/V scale factors are allocated as independent contiguous tensors
# (no interleave dim), so the SF page stride differs from the data-cache page
# stride by the factor-2 stacking. This exercises the dedicated sf_stride_*
# plumbing and regresses if the kernel falls back to the data-cache strides.
@pytest.mark.parametrize("sf_layout", ["stacked", "separate"])
@pytest.mark.parametrize("spec_dec_mask_mode", ["causal", "full"])
def test_xqa_batch_decode_nvfp4_kv(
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
    kv_layout,
    sf_layout,
    spec_dec_mask_mode,
):
    """Test xqa_batch_decode_with_kv_cache function.

    This test supports both NHD and HND layouts.
    """
    if q_len_per_req == 1 and spec_dec_mask_mode == "full":
        pytest.skip("Mask is unused for q_len_per_req == 1")

    # Set up test parameters
    torch.manual_seed(0)
    head_dim = 256

    # Generate random sequence lengths
    num_qo_heads = num_kv_heads * head_grp_size
    q_lens, in_kv_lens, seq_lens = generate_seq_lens_decode(
        batch_size, q_len_per_req, max_in_kv_len
    )

    # Create query tensor and related data
    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, q_dtype)
    q_indptr = generate_cumsum_lens(q_lens)

    # Create KV cache and related data
    kv_cache, k_scale, v_scale, k_global_scale, v_global_scale, ref_kv_cache = (
        create_kv_cache(
            batch_size,
            seq_lens,
            page_size,
            num_kv_heads,
            head_dim,
            kv_dtype,
            "bf16" if q_dtype == "fp8" else q_dtype,
            kv_layout,
        )
    )

    if sf_layout == "stacked":
        # SF cache interleaved like the data cache: kv_cache_sf[:, 0/1] are
        # non-contiguous views whose head-unit strides match the data cache.
        kv_cache_sf = torch.stack([k_scale, v_scale], dim=1)
    else:
        # SF cache as two independently-allocated contiguous tensors. The SF
        # page stride (page_size * num_kv_heads * head_dim/16) no longer carries
        # the factor-2 from interleaving K and V, so it diverges from the data
        # cache page stride and exercises the separate sf_stride_* path.
        kv_cache_sf = (k_scale.contiguous(), v_scale.contiguous())

    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)

    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)

    # Create output tensor and related data
    out, o_scale = create_output(q, o_dtype)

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
    if not enable_sink:
        if q_len_per_req == 1:
            wrapper_ref = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
                workspace_buffer_ref, kv_layout, use_tensor_cores=True
            )
            wrapper_ref.plan(**plan_params)
            output_ref = wrapper_ref.run(ref_q, ref_kv_cache)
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
                    "causal": spec_dec_mask_mode == "causal",
                    "logits_soft_cap": 0.0,
                }
            )
            wrapper_ref.plan(**plan_params_prefill)
            output_ref = wrapper_ref.run(ref_q, ref_kv_cache)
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
        sink = torch.rand(num_qo_heads, device=GPU_DEVICE, dtype=torch.float32) * 5
        output_ref = sink_attention_unified(
            ref_q,
            k_flat,
            v_flat,
            sink,
            window_left,
            spec_dec_mask_mode == "causal" if q_len_per_req > 1 else True,
            sm_scale,
            mode="varlen",
            batch_size=batch_size,
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr_tokens,
        )

    if q_len_per_req > 1:
        mask = generate_spec_dec_mask(
            batch_size, q_len_per_req, GPU_DEVICE, spec_dec_mask_mode
        )
    else:
        mask = None

    # Run xqa_batch_decode_with_kv_cache function
    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q.contiguous(),
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        torch.max(seq_lens).item(),
        q_scale * k_global_scale * sm_scale,  # bmm1_scale
        v_global_scale / o_scale,  # bmm2_scale
        window_left,  # window_left
        out=out,
        enable_pdl=enable_pdl,
        sinks=(sink if enable_sink else None),
        kv_layout=kv_layout,
        q_len_per_req=q_len_per_req,
        o_scale=o_scale,
        mask=mask,
        kv_cache_sf=kv_cache_sf,
    )

    # Verification
    torch.testing.assert_close(
        output.float(),
        output_ref.float() / o_scale,
        rtol=1e-1,
        atol=1e-1,
    )


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("spec_dec_mask_mode", ["causal", "full"])
@pytest.mark.parametrize(
    "num_kv_heads,head_grp_size",
    [
        # q_len * head_grp_size <= 32: falls back to the generic kernel on SM90 fp8
        (2, 4),
        # q_len * head_grp_size > 32: stays on the SM90 fp8 kernel (mha_sm90.cu)
        (2, 16),
    ],
)
def test_xqa_batch_decode_mask_mode_deterministic(
    kv_dtype, spec_dec_mask_mode, num_kv_heads, head_grp_size
):
    """Zero Q and K make the softmax uniform, so each output row is exactly
    the mean of V over the row's visible positions. Draft V values are
    distinct powers of two, so any deviation from the requested draft mask
    shifts the output far beyond fp8 noise."""
    torch.manual_seed(0)
    batch_size, q_len, page_size = 2, 4, 16
    head_dim = 128
    num_qo_heads = num_kv_heads * head_grp_size
    prefix_lens = [21, 3]
    seq_lens = torch.tensor([p + q_len for p in prefix_lens], dtype=torch.int32)

    pages_per_seq = (int(seq_lens.max()) + page_size - 1) // page_size
    num_pages = pages_per_seq * batch_size
    # kv_cache: [num_pages, 2 (K/V), page_size, num_kv_heads, head_dim] (NHD)
    kv_cache = torch.zeros(
        num_pages,
        2,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=GPU_DEVICE,
    )
    for i in range(batch_size):
        for t in range(int(seq_lens[i])):
            val = 1.0 if t < prefix_lens[i] else 2.0 ** (t - prefix_lens[i] + 1)
            kv_cache[i * pages_per_seq + t // page_size, 1, t % page_size] = val
    if kv_dtype == "fp8":
        kv_cache = kv_cache.to(torch.float8_e4m3fn)  # all values exact in e4m3
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=GPU_DEVICE)
        .reshape(batch_size, pages_per_seq)
        .contiguous()
    )

    q = torch.zeros(
        batch_size * q_len,
        num_qo_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=GPU_DEVICE,
    )
    out, o_scale = create_output(q, "bf16")
    workspace_buffer, _ = create_workspace_buffers(GPU_DEVICE)
    mask = generate_spec_dec_mask(batch_size, q_len, GPU_DEVICE, spec_dec_mask_mode)

    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q,
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        int(seq_lens.max()),
        float(1.0 / (head_dim**0.5)),  # bmm1_scale
        1.0,  # bmm2_scale
        -1,  # window_left
        out=out,
        kv_layout="NHD",
        q_len_per_req=q_len,
        o_scale=o_scale,
        mask=mask,
    )

    expected = torch.empty(batch_size, q_len, device=GPU_DEVICE)
    for i in range(batch_size):
        for r in range(q_len):
            n_vis_draft = r + 1 if spec_dec_mask_mode == "causal" else q_len
            v_sum = prefix_lens[i] + sum(2.0 ** (j + 1) for j in range(n_vis_draft))
            expected[i, r] = v_sum / (prefix_lens[i] + n_vis_draft)
    torch.testing.assert_close(
        output.reshape(batch_size, q_len, num_qo_heads, head_dim).float(),
        expected[:, :, None, None].expand(-1, -1, num_qo_heads, head_dim),
        rtol=2e-2,
        atol=5e-2,
    )


def _run_reference_spec_dec(
    ref_q,
    ref_kv_cache,
    page_table,
    all_page_ids,
    kv_indptr,
    kv_last_page_len,
    q_indptr,
    seq_lens,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    page_size,
    window_left,
    spec_dec_mask_mode,
    enable_sink,
    kv_layout,
    workspace_buffer_ref,
):
    batch_size = int(seq_lens.shape[0])
    sm_scale = float(1.0 / (head_dim**0.5))
    ref_causal = spec_dec_mask_mode == "causal"
    if not enable_sink:
        wrapper_ref = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace_buffer_ref, kv_layout
        )
        wrapper_ref.plan(
            qo_indptr=q_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=all_page_ids,
            paged_kv_last_page_len=kv_last_page_len.to(GPU_DEVICE),
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            page_size=page_size,
            causal=ref_causal,
            logits_soft_cap=0.0,
            pos_encoding_mode="NONE",
            kv_data_type=ref_kv_cache.dtype,
            q_data_type=ref_q.dtype,
            window_left=window_left,
        )
        return wrapper_ref.run(ref_q, ref_kv_cache), None

    k_flat, v_flat, kv_indptr_tokens = flatten_paged_kv(
        ref_kv_cache,
        page_table,
        seq_lens.to(GPU_DEVICE),
        page_size,
        kv_last_page_len,
        kv_layout,
    )
    sink = torch.rand(num_qo_heads, device=GPU_DEVICE, dtype=torch.float32) * 5
    output_ref = sink_attention_unified(
        ref_q,
        k_flat,
        v_flat,
        sink,
        window_left,
        ref_causal,
        sm_scale,
        mode="varlen",
        batch_size=batch_size,
        qo_indptr=q_indptr,
        kv_indptr=kv_indptr_tokens,
    )
    return output_ref, sink


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
@pytest.mark.parametrize("window_left", [-1, 127])
def test_xqa_spec_dec_nondivisible_head_grp_sinks(dtype, window_left):
    """Verify spec-dec attention-sink head indexing when head_grp_size (6) does
    not divide M_TILESIZE (rows=42 spans 2 blocks at M=32 and 3 blocks at M=16)."""
    torch.manual_seed(0)
    q_len_per_req, page_size, num_kv_heads, head_grp_size, head_dim = 7, 32, 2, 6, 128
    num_qo_heads = num_kv_heads * head_grp_size
    seq_lens = torch.tensor([128, 30000], dtype=torch.int32)
    batch_size = int(seq_lens.shape[0])
    q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)

    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, dtype)
    q_indptr = generate_cumsum_lens(q_lens)
    kv_cache, k_scale, v_scale, _, _, ref_kv_cache = create_kv_cache(
        batch_size, seq_lens, page_size, num_kv_heads, head_dim, dtype, dtype, "NHD"
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)
    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)
    out, o_scale = create_output(q, dtype)

    output_ref, sink = _run_reference_spec_dec(
        ref_q,
        ref_kv_cache,
        page_table,
        all_page_ids,
        kv_indptr,
        kv_last_page_len,
        q_indptr,
        seq_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left,
        "causal",
        True,
        "NHD",
        workspace_buffer_ref,
    )
    mask = generate_spec_dec_mask(batch_size, q_len_per_req, GPU_DEVICE, "causal")
    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q.contiguous(),
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        int(seq_lens.max().item()),
        q_scale * k_scale * float(1.0 / (head_dim**0.5)),
        v_scale / o_scale,
        window_left,
        out=out,
        sinks=sink,
        kv_layout="NHD",
        q_len_per_req=q_len_per_req,
        o_scale=o_scale,
        mask=mask,
    )
    torch.testing.assert_close(output.float(), output_ref.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize("target_splits", [2, 3])
def test_xqa_head_dim64_four_warp_groups_split_kv(target_splits):
    """head_dim=64 uses 4 warp groups; verify split-KV reduction when
    nbSubSeqPerSeq in {2, 3} (< 4) with exact-size scratch."""
    torch.manual_seed(0)
    q_len_per_req, page_size, num_kv_heads, head_grp_size, head_dim = 4, 64, 1, 4, 64
    num_qo_heads = num_kv_heads * head_grp_size
    seq_lens = torch.tensor([128, 30000], dtype=torch.int32)
    batch_size = int(seq_lens.shape[0])
    q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)

    q_flat, _, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, "bf16")
    q_indptr = generate_cumsum_lens(q_lens)
    kv_cache, _, _, _, _, ref_kv_cache = create_kv_cache(
        batch_size, seq_lens, page_size, num_kv_heads, head_dim, "bf16", "bf16", "NHD"
    )
    k_cache, v_cache = kv_cache.unbind(dim=1)
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)
    _, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)
    output_ref, _ = _run_reference_spec_dec(
        ref_q,
        ref_kv_cache,
        page_table,
        all_page_ids,
        kv_indptr,
        kv_last_page_len,
        q_indptr,
        seq_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        -1,
        "causal",
        False,
        "NHD",
        workspace_buffer_ref,
    )

    nb_seq = batch_size * num_kv_heads * ((q_len_per_req * head_grp_size + 31) // 32)
    nb_sub_seq = target_splits * nb_seq
    scratch_elem_bytes = 32 * 8 * 16
    aligned_meta = (
        (2 * 128 * nb_sub_seq + scratch_elem_bytes - 1) // scratch_elem_bytes
    ) * scratch_elem_bytes
    scratch = torch.full(
        (aligned_meta + scratch_elem_bytes * nb_sub_seq,),
        0x5A,
        dtype=torch.uint8,
        device=GPU_DEVICE,
    )
    semaphores = torch.zeros(nb_seq, dtype=torch.uint32, device=GPU_DEVICE)
    q_5d = q_flat.view(
        batch_size, 1, q_len_per_req, num_qo_heads, head_dim
    ).contiguous()
    out_5d = torch.empty_like(q_5d)
    mask = generate_spec_dec_mask(batch_size, q_len_per_req, GPU_DEVICE, "causal")

    flashinfer.xqa(
        q_5d,
        k_cache,
        v_cache,
        page_table,
        seq_lens.to(dtype=torch.uint32, device=GPU_DEVICE).unsqueeze(1),
        out_5d,
        scratch,
        semaphores,
        num_kv_heads,
        page_size,
        kv_layout="NHD",
        q_seq_len=q_len_per_req,
        mask=mask,
    )
    torch.cuda.synchronize()
    assert bool(torch.all(semaphores == 0))
    if (
        get_device_sm_count(torch.device(device="cuda"))
        >= 2 * batch_size * num_kv_heads
    ):
        assert bool(torch.any(scratch != 0x5A))
    torch.testing.assert_close(
        out_5d.view_as(output_ref).float(), output_ref.float(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
def test_xqa_direct_buffer_validation_and_clamp():
    """Verify non-contiguous/wrong-device buffers raise ValueError, misaligned
    or tight buffers clamp safely, and SM90 FP8 clamps tight buffers."""
    torch.manual_seed(0)
    batch_size, q_len_per_req, page_size, num_kv_heads, head_grp_size, head_dim = (
        2,
        9,
        64,
        1,
        8,
        128,
    )
    num_qo_heads = num_kv_heads * head_grp_size
    seq_lens = torch.tensor([128, 30000], dtype=torch.int32)
    q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)

    q_flat, _, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, "bf16")
    q_indptr = generate_cumsum_lens(q_lens)
    kv_cache, _, _, _, _, ref_kv_cache = create_kv_cache(
        batch_size, seq_lens, page_size, num_kv_heads, head_dim, "bf16", "bf16", "NHD"
    )
    k_cache, v_cache = kv_cache.unbind(dim=1)
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)
    _, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)
    output_ref, _ = _run_reference_spec_dec(
        ref_q,
        ref_kv_cache,
        page_table,
        all_page_ids,
        kv_indptr,
        kv_last_page_len,
        q_indptr,
        seq_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        -1,
        "causal",
        False,
        "NHD",
        workspace_buffer_ref,
    )
    q_5d = q_flat.view(
        batch_size, 1, q_len_per_req, num_qo_heads, head_dim
    ).contiguous()
    out_5d = torch.empty_like(q_5d)
    mask = generate_spec_dec_mask(batch_size, q_len_per_req, GPU_DEVICE, "causal")
    seq_lens_u32 = seq_lens.to(dtype=torch.uint32, device=GPU_DEVICE).unsqueeze(1)
    valid_sem = torch.zeros(64, dtype=torch.uint32, device=GPU_DEVICE)
    valid_scratch = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=GPU_DEVICE)

    def _call(sem_buf, scr_buf):
        flashinfer.xqa(
            q_5d,
            k_cache,
            v_cache,
            page_table,
            seq_lens_u32,
            out_5d,
            scr_buf,
            sem_buf,
            num_kv_heads,
            page_size,
            kv_layout="NHD",
            q_seq_len=q_len_per_req,
            mask=mask,
        )

    for sem_buf, scr_buf, msg in (
        (
            torch.zeros(1, dtype=torch.uint32, device=GPU_DEVICE).expand(64),
            valid_scratch,
            "semaphores must be contiguous",
        ),
        (
            valid_sem,
            torch.empty(1, dtype=torch.uint8, device=GPU_DEVICE).expand(1024),
            "scratch must be contiguous",
        ),
        (
            torch.zeros(64, dtype=torch.uint32, device="cpu"),
            valid_scratch,
            "semaphores must be on the same device as output",
        ),
        (
            valid_sem,
            torch.empty(1024, dtype=torch.uint8, device="cpu"),
            "scratch must be on the same device as output",
        ),
    ):
        with pytest.raises(ValueError, match=msg):
            _call(sem_buf, scr_buf)

    for sem_buf, scr_buf, expect_split in (
        (torch.zeros(1, dtype=torch.uint32, device=GPU_DEVICE), valid_scratch, False),
        (valid_sem, torch.empty(1024, dtype=torch.uint8, device=GPU_DEVICE), False),
        (
            torch.zeros(1025, dtype=torch.uint8, device=GPU_DEVICE)[1:],
            valid_scratch,
            False,
        ),
        (
            valid_sem,
            torch.empty(16 * 1024 * 1024 + 1, dtype=torch.uint8, device=GPU_DEVICE)[1:],
            False,
        ),
        (
            valid_sem,
            torch.empty(200 * 1024, dtype=torch.uint8, device=GPU_DEVICE),
            True,
        ),
    ):
        scr_buf.fill_(0x5A)
        out_5d.zero_()
        _call(sem_buf, scr_buf)
        torch.cuda.synchronize()
        assert bool(torch.all(sem_buf == 0))
        if not expect_split:
            assert bool(torch.all(scr_buf == 0x5A))
        elif (
            get_device_sm_count(torch.device(device="cuda"))
            >= 2 * batch_size * num_kv_heads
        ):
            assert bool(torch.any(scr_buf != 0x5A))
        torch.testing.assert_close(
            out_5d.view_as(output_ref).float(), output_ref.float(), rtol=1e-2, atol=1e-2
        )

    if get_compute_capability(torch.device(device="cuda"))[0] == 9:
        q1_flat, _, ref_q1 = create_query_tensor(
            torch.ones((batch_size,), dtype=torch.int32), num_qo_heads, head_dim, "bf16"
        )
        fp8_kv, k_scale, v_scale, _, _, ref_fp8_kv = create_kv_cache(
            batch_size,
            seq_lens,
            page_size,
            num_kv_heads,
            head_dim,
            "fp8",
            "bf16",
            "NHD",
        )
        fp8_k, fp8_v = fp8_kv.unbind(dim=1)
        wrapper_ref = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            workspace_buffer_ref, "NHD", use_tensor_cores=True
        )
        wrapper_ref.plan(
            indptr=kv_indptr,
            indices=all_page_ids,
            last_page_len=kv_last_page_len.to(GPU_DEVICE),
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            pos_encoding_mode="NONE",
            kv_data_type=ref_fp8_kv.dtype,
            q_data_type=ref_q1.dtype,
            window_left=-1,
        )
        ref_fp8_out = wrapper_ref.run(ref_q1, ref_fp8_kv)
        q1_4d = q1_flat.view(batch_size, 1, num_qo_heads, head_dim).contiguous()
        out1_4d = torch.empty_like(q1_4d)
        for sem_buf, scr_buf, expect_split in (
            (
                torch.zeros(1, dtype=torch.uint32, device=GPU_DEVICE),
                valid_scratch,
                False,
            ),
            (
                torch.zeros(
                    batch_size * num_kv_heads, dtype=torch.uint32, device=GPU_DEVICE
                ),
                torch.empty(1024, dtype=torch.uint8, device=GPU_DEVICE),
                False,
            ),
            (
                torch.zeros(
                    batch_size * num_kv_heads, dtype=torch.uint32, device=GPU_DEVICE
                ),
                torch.empty(10240, dtype=torch.uint8, device=GPU_DEVICE),
                True,
            ),
        ):
            scr_buf.fill_(0x5A)
            out1_4d.zero_()
            flashinfer.xqa(
                q1_4d,
                fp8_k,
                fp8_v,
                page_table,
                seq_lens_u32,
                out1_4d,
                scr_buf,
                sem_buf,
                num_kv_heads,
                page_size,
                q_scale=float(k_scale) / float(v_scale),
                kv_scale=float(v_scale),
                kv_layout="NHD",
                q_seq_len=1,
            )
            torch.cuda.synchronize()
            assert bool(torch.all(sem_buf == 0))
            if not expect_split:
                assert bool(torch.all(scr_buf == 0x5A))
            elif (
                get_device_sm_count(torch.device(device="cuda"))
                >= 2 * batch_size * num_kv_heads
            ):
                assert bool(torch.any(scr_buf != 0x5A))
            torch.testing.assert_close(
                out1_4d.view_as(ref_fp8_out).float(),
                ref_fp8_out.float(),
                rtol=1e-1,
                atol=1e-1,
            )


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize(
    "q_len_per_req,head_grp_size,page_size,seq_lens_vals,window_left,mask_mode,kv_layout,dtype",
    [
        # Global + SWA-512 tile/window boundaries & heterogeneous lengths (rows=72)
        (9, 8, 64, (511, 513, 774, 30000), 511, "causal", "NHD", "bf16"),
        (9, 8, 64, (128, 30000), -1, "causal", "NHD", "bf16"),
        (9, 8, 64, (128, 30000), 511, "full", "HND", "fp16"),
        # Representative M16 buckets: page_size 16/128, multi-word mask, rows=80 cap
        (2, 4, 16, (128, 4096), -1, "causal", "NHD", "bf16"),
        (35, 1, 64, (128, 4096), 511, "full", "HND", "bf16"),
        (10, 8, 128, (128, 30000), 511, "causal", "NHD", "fp16"),
    ],
)
def test_xqa_sm90_spec_dec_m16_and_swa(
    q_len_per_req,
    head_grp_size,
    page_size,
    seq_lens_vals,
    window_left,
    mask_mode,
    kv_layout,
    dtype,
):
    """Representative SM90 M16 + SWA speculative-decoding correctness cases."""
    torch.manual_seed(0)
    num_kv_heads, head_dim = 2, 128
    num_qo_heads = num_kv_heads * head_grp_size
    seq_lens = torch.tensor(seq_lens_vals, dtype=torch.int32)
    batch_size = int(seq_lens.shape[0])
    q_lens = torch.full((batch_size,), q_len_per_req, dtype=torch.int32)

    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, dtype)
    q_indptr = generate_cumsum_lens(q_lens)
    kv_cache, k_scale, v_scale, _, _, ref_kv_cache = create_kv_cache(
        batch_size, seq_lens, page_size, num_kv_heads, head_dim, dtype, dtype, kv_layout
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)
    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)
    out, o_scale = create_output(q, dtype)

    output_ref, _ = _run_reference_spec_dec(
        ref_q,
        ref_kv_cache,
        page_table,
        all_page_ids,
        kv_indptr,
        kv_last_page_len,
        q_indptr,
        seq_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left,
        mask_mode,
        False,
        kv_layout,
        workspace_buffer_ref,
    )
    mask = generate_spec_dec_mask(batch_size, q_len_per_req, GPU_DEVICE, mask_mode)
    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q.contiguous(),
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        int(seq_lens.max().item()),
        q_scale * k_scale * float(1.0 / (head_dim**0.5)),
        v_scale / o_scale,
        window_left,
        out=out,
        kv_layout=kv_layout,
        q_len_per_req=q_len_per_req,
        o_scale=o_scale,
        mask=mask,
    )
    torch.testing.assert_close(output.float(), output_ref.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    get_compute_capability(torch.device(device="cuda"))[0] not in [9, 10, 12],
    reason="XQA is only supported on SM90, SM100, SM120/SM121 GPUs",
)
@pytest.mark.parametrize("window_left", [-1, 511])
def test_xqa_sm90_spec_dec_ragged_q_and_cuda_graph(window_left):
    """Verify ragged-Q, M16 tight-semaphore clamp, and CUDA-graph replay with SWA."""
    torch.manual_seed(0)
    page_size, num_kv_heads, head_grp_size, head_dim = 64, 1, 8, 128
    num_qo_heads = num_kv_heads * head_grp_size

    # 1) Ragged Q with empty request (q_len=0) and heterogeneous KV lengths.
    q_lens = torch.tensor([9, 0, 5, 2], dtype=torch.int32)
    seq_lens = torch.tensor([128, 774, 4096, 30000], dtype=torch.int32)
    batch_size = int(seq_lens.shape[0])
    q, q_scale, ref_q = create_query_tensor(q_lens, num_qo_heads, head_dim, "bf16")
    q_indptr = generate_cumsum_lens(q_lens)
    kv_cache, k_scale, v_scale, _, _, ref_kv_cache = create_kv_cache(
        batch_size, seq_lens, page_size, num_kv_heads, head_dim, "bf16", "bf16", "NHD"
    )
    page_table, all_page_ids, page_per_seq = create_page_table(
        batch_size, seq_lens, page_size
    )
    kv_indptr = generate_cumsum_lens(page_per_seq)
    kv_last_page_len = get_last_page_len(seq_lens, page_size)
    workspace_buffer, workspace_buffer_ref = create_workspace_buffers(GPU_DEVICE)
    out, o_scale = create_output(q, "bf16")
    output_ref, _ = _run_reference_spec_dec(
        ref_q,
        ref_kv_cache,
        page_table,
        all_page_ids,
        kv_indptr,
        kv_last_page_len,
        q_indptr,
        seq_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left,
        "causal",
        False,
        "NHD",
        workspace_buffer_ref,
    )
    ragged_mask = generate_ragged_spec_dec_mask(q_lens, 9, GPU_DEVICE, "causal")
    output = flashinfer.decode.xqa_batch_decode_with_kv_cache(
        q.contiguous(),
        kv_cache,
        workspace_buffer,
        page_table,
        seq_lens.to(GPU_DEVICE),
        int(seq_lens.max().item()),
        q_scale * k_scale * float(1.0 / (head_dim**0.5)),
        v_scale / o_scale,
        window_left,
        out=out,
        kv_layout="NHD",
        q_len_per_req=9,
        o_scale=o_scale,
        mask=ragged_mask,
        q_cu_seq_lens=q_indptr,
    )
    torch.testing.assert_close(output.float(), output_ref.float(), rtol=1e-2, atol=1e-2)

    # 2) M32-sized semaphore clamp (12 slots vs 20 needed by M16) + CUDA-graph replay.
    cg_bs, q_len_per_req, max_seq_len = 4, 9, 30016
    cg_q_lens = torch.full((cg_bs,), q_len_per_req, dtype=torch.int32)
    cg_q_indptr = generate_cumsum_lens(cg_q_lens)
    cg_q, cg_q_scale, _ = create_query_tensor(cg_q_lens, num_qo_heads, head_dim, "bf16")
    cg_max_lens = torch.full((cg_bs,), max_seq_len, dtype=torch.int32)
    cg_kv, cg_k_scale, cg_v_scale, _, _, _ = create_kv_cache(
        cg_bs, cg_max_lens, page_size, num_kv_heads, head_dim, "bf16", "bf16", "NHD"
    )
    cg_pt, _, _ = create_page_table(cg_bs, cg_max_lens, page_size)
    cg_seq_buf = torch.tensor(
        [128, 774, 4096, 30000], dtype=torch.int32, device=GPU_DEVICE
    )
    cg_out, cg_o_scale = create_output(cg_q, "bf16")
    cg_mask = generate_spec_dec_mask(cg_bs, q_len_per_req, GPU_DEVICE, "causal")
    k_c, v_c = cg_kv.unbind(dim=1)
    m32_sem = torch.zeros(
        cg_bs * num_kv_heads * 3, dtype=torch.uint32, device=GPU_DEVICE
    )
    tight_scr = torch.full(
        (8 * 1024 * 1024,), 0x5A, dtype=torch.uint8, device=GPU_DEVICE
    )
    q_5d = cg_q.view(cg_bs, 1, q_len_per_req, num_qo_heads, head_dim).contiguous()
    out_5d = torch.empty_like(q_5d)
    flashinfer.xqa(
        q_5d,
        k_c,
        v_c,
        cg_pt,
        cg_seq_buf.to(torch.uint32).unsqueeze(1),
        out_5d,
        tight_scr,
        m32_sem,
        num_kv_heads,
        page_size,
        sliding_win_size=window_left + 1 if window_left >= 0 else 0,
        kv_layout="NHD",
        q_seq_len=q_len_per_req,
        mask=cg_mask,
    )
    torch.cuda.synchronize()
    uses_m16 = sm90_m16_spec_dec_eligible(
        torch.bfloat16, torch.bfloat16, head_dim, head_grp_size, q_len_per_req
    )
    if uses_m16:
        assert bool(torch.all(tight_scr == 0x5A))
    elif get_device_sm_count(torch.device(device="cuda")) >= 2 * cg_bs * num_kv_heads:
        assert bool(torch.any(tight_scr != 0x5A))

    cg_ws = torch.zeros(workspace_size, dtype=torch.int8, device=GPU_DEVICE)

    def _run_cg():
        flashinfer.decode.xqa_batch_decode_with_kv_cache(
            cg_q,
            cg_kv,
            cg_ws,
            cg_pt,
            cg_seq_buf,
            max_seq_len,
            cg_q_scale * cg_k_scale * float(1.0 / (head_dim**0.5)),
            cg_v_scale / cg_o_scale,
            window_left,
            out=cg_out,
            kv_layout="NHD",
            q_len_per_req=q_len_per_req,
            o_scale=cg_o_scale,
            mask=cg_mask,
        )

    s = torch.cuda.Stream(device=GPU_DEVICE)
    s.wait_stream(torch.cuda.current_stream(device=GPU_DEVICE))
    with torch.cuda.stream(s):
        _run_cg()
    torch.cuda.current_stream(device=GPU_DEVICE).wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_cg()

    new_lens = torch.tensor([774, 30000, 128, 4096], dtype=torch.int32)
    cg_q.normal_()
    cg_kv.normal_()
    cg_seq_buf.copy_(new_lens.to(GPU_DEVICE))
    cg_out.zero_()
    g.replay()
    torch.cuda.synchronize()

    pps = (new_lens + page_size - 1) // page_size
    cg_ref, _ = _run_reference_spec_dec(
        cg_q,
        cg_kv,
        cg_pt,
        torch.cat([cg_pt[i, : int(pps[i])] for i in range(cg_bs)]),
        generate_cumsum_lens(pps),
        get_last_page_len(new_lens, page_size),
        cg_q_indptr,
        new_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left,
        "causal",
        False,
        "NHD",
        workspace_buffer_ref,
    )
    torch.testing.assert_close(cg_out.float(), cg_ref.float(), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    # Run a simple test case
    test_xqa_batch_decode(
        batch_size=4,
        q_len_per_req=1,
        page_size=16,
        num_kv_heads=2,
        head_grp_size=1,
        head_dim=128,
        window_left=-1,
        q_dtype="bf16",
        kv_dtype="bf16",
        o_dtype="bf16",
        enable_pdl=True,
        enable_sink=True,
        max_in_kv_len=110,
        kv_layout="NHD",
    )
