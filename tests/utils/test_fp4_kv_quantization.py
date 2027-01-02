"""
Copyright (c) 2025 by FlashInfer team.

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

import pytest
import torch

import flashinfer

# E2M1 lookup table for reference dequantization
E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def reference_dequant(fp4_data, block_scales, global_scale_val, output_dtype):
    """Vectorized PyTorch reference dequantization."""
    M, K_packed = fp4_data.shape
    K = K_packed * 2

    lut = torch.tensor(E2M1_LUT, dtype=torch.float32)

    # Unpack FP4 nibbles: [M, K_packed] -> lo/hi [M, K_packed]
    fp4_bytes = fp4_data.cpu().to(torch.int32)
    fp4_lo = fp4_bytes & 0xF
    fp4_hi = (fp4_bytes >> 4) & 0xF

    # Interleave lo/hi to get [M, K] indices
    indices = torch.stack([fp4_lo, fp4_hi], dim=-1).reshape(M, K)
    values = lut[indices]

    # Convert block scales from FP8 E4M3 bytes to float: [M, K/16]
    scale_floats = block_scales.cpu().view(torch.float8_e4m3fn).float()

    # Expand scales to match each element: each scale covers 16 elements
    # [M, K/16] -> [M, K/16, 1] -> [M, K/16, 16] -> [M, K]
    scale_expanded = scale_floats.unsqueeze(-1).expand(M, K // 16, 16).reshape(M, K)

    output = values * scale_expanded * global_scale_val
    return output.to(output_dtype).to(fp4_data.device)


def get_compute_capability():
    props = torch.cuda.get_device_properties(0)
    return props.major * 10 + props.minor


SHAPES = [(128, 64), (256, 128), (1, 32), (2048, 2048)]
DTYPES = [torch.bfloat16, torch.float16]


def make_non_contiguous_last_dim_view(x):
    padded_shape = (x.size(0) + 1, x.size(1) + 1, x.size(2) + 1, x.size(3) + 2)
    padded = torch.empty(padded_shape, dtype=x.dtype, device=x.device)
    view = padded[1:, 1:, 1:, 1 : 1 + x.size(3)]
    view.copy_(x)
    assert not view.is_contiguous()
    assert view.stride(-1) == 1
    assert view.storage_offset() > 0
    return view


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nvfp4_kv_dequant(shape, dtype):
    """Test dequantization kernel against PyTorch reference."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    M, K = shape
    torch.manual_seed(42)

    # Generate random FP4 packed data (each byte holds 2 FP4 values, 0-15 per nibble)
    fp4_data = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device="cuda")

    # Generate random block scales as FP8 E4M3 bytes
    # Use values that are valid FP8 E4M3 (avoid NaN/Inf for stability)
    block_scales = torch.randint(1, 120, (M, K // 16), dtype=torch.uint8, device="cuda")

    global_scale_val = 0.5
    global_scale = torch.tensor([global_scale_val], dtype=torch.float32, device="cuda")

    # CUDA kernel output
    output = flashinfer.nvfp4_kv_dequantize(
        fp4_data, block_scales, global_scale, output_dtype=dtype
    )

    # Reference output
    ref = reference_dequant(fp4_data, block_scales, global_scale_val, dtype)

    torch.testing.assert_close(output.float(), ref.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("block_table_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_nvfp4_kv_dequantize_paged(kv_layout, block_table_dtype, dtype, non_contiguous):
    """Test paged NVFP4 KV dequantization against PyTorch reference."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(42)

    num_pages = 8
    page_size = 3
    batch_size = 2
    max_seq_len = 7
    num_kv_heads = 2
    k_head_dim = 64
    v_head_dim = 128
    k_scale_dim = k_head_dim // 16
    v_scale_dim = v_head_dim // 16

    k_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, k_scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, v_scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        k_cache = k_cache_nhd
        v_cache = v_cache_nhd
        k_scales = k_scales_nhd
        v_scales = v_scales_nhd
    else:
        k_cache = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales = v_scales_nhd.permute(0, 2, 1, 3).contiguous()
    if non_contiguous:
        k_cache = make_non_contiguous_last_dim_view(k_cache)
        v_cache = make_non_contiguous_last_dim_view(v_cache)
        k_scales = make_non_contiguous_last_dim_view(k_scales)
        v_scales = make_non_contiguous_last_dim_view(v_scales)

    block_tables = torch.tensor(
        [[2, 5, 1], [6, 3, 0]], dtype=block_table_dtype, device="cuda"
    )
    seq_lens = torch.tensor([7, 4], dtype=torch.int32, device="cuda")
    k_scale_val = 0.5
    v_scale_val = 0.25
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")

    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        123.0,
        dtype=dtype,
        device="cuda",
    )
    output_v = torch.full(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        123.0,
        dtype=dtype,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )

    ref_k = torch.full_like(output_k, 123.0)
    ref_v = torch.full_like(output_v, 123.0)
    for batch_idx, seq_len in enumerate(seq_lens.cpu().tolist()):
        for token_idx in range(seq_len):
            page = int(block_tables[batch_idx, token_idx // page_size].item())
            entry = token_idx % page_size
            k_rows = k_cache_nhd[page, entry]
            v_rows = v_cache_nhd[page, entry]
            k_scale_rows = k_scales_nhd[page, entry]
            v_scale_rows = v_scales_nhd[page, entry]
            ref_k[batch_idx, token_idx] = reference_dequant(
                k_rows, k_scale_rows, k_scale_val, dtype
            )
            ref_v[batch_idx, token_idx] = reference_dequant(
                v_rows, v_scale_rows, v_scale_val, dtype
            )

    assert torch.equal(output_k, ref_k)
    assert torch.equal(output_v, ref_v)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_nvfp4_kv_dequantize_paged_long_context(kv_layout):
    """Exercise a long single-request cached-prefill style page walk."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    page_size = 16
    batch_size = 1
    max_seq_len = 16674
    num_pages = (max_seq_len + page_size - 1) // page_size
    num_kv_heads = 4
    k_head_dim = 128
    v_head_dim = 128
    k_scale_dim = k_head_dim // 16
    v_scale_dim = v_head_dim // 16

    k_cache_nhd = torch.zeros(
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.zeros(
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.zeros(
        (num_pages, page_size, num_kv_heads, k_scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.zeros(
        (num_pages, page_size, num_kv_heads, v_scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        k_cache = k_cache_nhd
        v_cache = v_cache_nhd
        k_scales = k_scales_nhd
        v_scales = v_scales_nhd
    else:
        k_cache = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales = v_scales_nhd.permute(0, 2, 1, 3).contiguous()

    block_tables = torch.arange(num_pages, dtype=torch.int32, device="cuda").reshape(
        batch_size, num_pages
    )
    seq_lens = torch.tensor([max_seq_len], dtype=torch.int32, device="cuda")
    k_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        123.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.full(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        123.0,
        dtype=torch.bfloat16,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )
    torch.cuda.synchronize()

    assert torch.count_nonzero(output_k).item() == 0
    assert torch.count_nonzero(output_v).item() == 0


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    "batch_size,max_seq_len,num_kv_heads,block_table_stride",
    [
        (0, 3, 2, 1),
        (2, 0, 2, 0),
        (2, 3, 0, 1),
    ],
)
def test_nvfp4_kv_dequantize_paged_empty_output(
    kv_layout, batch_size, max_seq_len, num_kv_heads, block_table_stride
):
    """Empty output tensors should return before launching a zero-sized grid."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    page_size = 4
    num_pages = 1
    k_head_dim = 64
    v_head_dim = 128
    k_scale_dim = k_head_dim // 16
    v_scale_dim = v_head_dim // 16

    if kv_layout == "NHD":
        k_cache_shape = (num_pages, page_size, num_kv_heads, k_head_dim // 2)
        v_cache_shape = (num_pages, page_size, num_kv_heads, v_head_dim // 2)
        k_scale_shape = (num_pages, page_size, num_kv_heads, k_scale_dim)
        v_scale_shape = (num_pages, page_size, num_kv_heads, v_scale_dim)
    else:
        k_cache_shape = (num_pages, num_kv_heads, page_size, k_head_dim // 2)
        v_cache_shape = (num_pages, num_kv_heads, page_size, v_head_dim // 2)
        k_scale_shape = (num_pages, num_kv_heads, page_size, k_scale_dim)
        v_scale_shape = (num_pages, num_kv_heads, page_size, v_scale_dim)

    k_cache = torch.empty(k_cache_shape, dtype=torch.uint8, device="cuda")
    v_cache = torch.empty(v_cache_shape, dtype=torch.uint8, device="cuda")
    k_scales = torch.empty(k_scale_shape, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    v_scales = torch.empty(v_scale_shape, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    block_tables = torch.zeros(
        (batch_size, block_table_stride), dtype=torch.int32, device="cuda"
    )
    seq_lens = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
    k_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    output_k = torch.empty(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.empty(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_nvfp4_kv_dequantize_paged_stacked_cache(kv_layout, dtype):
    """Test stacked paged KV cache input for the paged NVFP4 dequant helper."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(7)

    num_pages = 5
    page_size = 4
    batch_size = 2
    max_seq_len = 6
    num_kv_heads = 2
    head_dim = 64
    scale_dim = head_dim // 16

    k_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        stacked_cache = torch.stack([k_cache_nhd, v_cache_nhd], dim=1).contiguous()
        stacked_scales = torch.stack([k_scales_nhd, v_scales_nhd], dim=1).contiguous()
    else:
        k_cache_hnd = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache_hnd = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales_hnd = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales_hnd = v_scales_nhd.permute(0, 2, 1, 3).contiguous()
        stacked_cache = torch.stack([k_cache_hnd, v_cache_hnd], dim=1).contiguous()
        stacked_scales = torch.stack([k_scales_hnd, v_scales_hnd], dim=1).contiguous()

    block_tables = torch.tensor([[1, 3], [4, 2]], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([6, 3], dtype=torch.int32, device="cuda")
    k_scale_val = 0.75
    v_scale_val = 0.5
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, head_dim),
        123.0,
        dtype=dtype,
        device="cuda",
    )
    output_v = torch.full_like(output_k, 123.0)

    flashinfer.nvfp4_kv_dequantize_paged(
        stacked_cache,
        stacked_scales,
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )

    ref_k = torch.full_like(output_k, 123.0)
    ref_v = torch.full_like(output_v, 123.0)
    for batch_idx, seq_len in enumerate(seq_lens.cpu().tolist()):
        for token_idx in range(seq_len):
            page = int(block_tables[batch_idx, token_idx // page_size].item())
            entry = token_idx % page_size
            ref_k[batch_idx, token_idx] = reference_dequant(
                k_cache_nhd[page, entry],
                k_scales_nhd[page, entry],
                k_scale_val,
                dtype,
            )
            ref_v[batch_idx, token_idx] = reference_dequant(
                v_cache_nhd[page, entry],
                v_scales_nhd[page, entry],
                v_scale_val,
                dtype,
            )

    assert torch.equal(output_k, ref_k)
    assert torch.equal(output_v, ref_v)


def test_nvfp4_kv_dequantize_paged_rejects_short_block_tables():
    """Reject page tables that cannot cover the requested output length."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    num_pages = 2
    page_size = 4
    batch_size = 1
    max_seq_len = 5
    num_kv_heads = 1
    head_dim = 64
    scale_dim = head_dim // 16

    k_cache = torch.empty(
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache = torch.empty_like(k_cache)
    k_scales = torch.empty(
        (num_pages, page_size, num_kv_heads, scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales = torch.empty_like(k_scales)
    # max_seq_len=5 and page_size=4 require two page table columns.
    block_tables = torch.zeros((batch_size, 1), dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([max_seq_len], dtype=torch.int32, device="cuda")
    k_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    output_k = torch.empty(
        (batch_size, max_seq_len, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.empty_like(output_k)

    with pytest.raises(RuntimeError, match="block_tables column count insufficient"):
        flashinfer.nvfp4_kv_dequantize_paged(
            (k_cache, v_cache),
            (k_scales, v_scales),
            block_tables,
            seq_lens,
            k_scale,
            v_scale,
            output_k,
            output_v,
            kv_layout="NHD",
        )


def test_nvfp4_kv_dequantize_paged_rejects_non_scalar_scale():
    """Reject global scale tensors with more than one element."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    num_pages = 1
    page_size = 1
    batch_size = 1
    max_seq_len = 1
    num_kv_heads = 1
    head_dim = 64
    scale_dim = head_dim // 16

    k_cache = torch.empty(
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache = torch.empty_like(k_cache)
    k_scales = torch.empty(
        (num_pages, page_size, num_kv_heads, scale_dim),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales = torch.empty_like(k_scales)
    block_tables = torch.zeros((batch_size, 1), dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([max_seq_len], dtype=torch.int32, device="cuda")
    k_scale = torch.ones((2,), dtype=torch.float32, device="cuda")
    v_scale = torch.ones((1,), dtype=torch.float32, device="cuda")
    output_k = torch.empty(
        (batch_size, max_seq_len, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.empty_like(output_k)

    with pytest.raises(ValueError, match="k_scale and v_scale must be scalar tensors"):
        flashinfer.nvfp4_kv_dequantize_paged(
            (k_cache, v_cache),
            (k_scales, v_scales),
            block_tables,
            seq_lens,
            k_scale,
            v_scale,
            output_k,
            output_v,
            kv_layout="NHD",
        )


def test_nvfp4_kv_dequant_all_e2m1_nibbles_and_edge_shapes():
    """Verify all 16 E2M1 nibbles, non-power-of-2 K, unaligned views, and M=0."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    # Pack all 16 nibble values (0..15) into 8 bytes -> 16 elements.
    nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
    packed_row = (nibbles[0::2] | (nibbles[1::2] << 4)).contiguous()
    fp4_all = packed_row.unsqueeze(0).repeat(4, 1).contiguous()
    scales_all = torch.full(
        (4, 1), 0x38, dtype=torch.uint8, device="cuda"
    )  # 1.0 in E4M3
    global_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    out = flashinfer.nvfp4_kv_dequantize(
        fp4_all, scales_all, global_scale, output_dtype=torch.bfloat16
    )
    ref = reference_dequant(
        packed_row.unsqueeze(0), scales_all[:1, 0], 1.0, torch.bfloat16
    )
    assert torch.equal(out, ref.repeat(4, 1))

    # Non-power-of-2 K and unaligned storage_offset=1 contiguous views (both input and output)
    from flashinfer.quantization.fp4_quantization import (
        get_fp4_kv_dequantization_module,
    )

    mod = get_fp4_kv_dequantization_module()
    for M, K in [(17, 48), (33, 96), (64, 192)]:
        fp4_buf = torch.randint(
            0, 256, (M * (K // 2) + 1,), dtype=torch.uint8, device="cuda"
        )
        fp4_view = fp4_buf[1:].view(M, K // 2)
        sf = torch.randint(1, 120, (M, K // 16), dtype=torch.uint8, device="cuda")
        gs = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        out_buf = torch.empty((M * K + 1,), dtype=torch.bfloat16, device="cuda")
        out_view = out_buf[1:].view(M, K)
        mod.nvfp4_kv_dequant(fp4_view, sf, gs, out_view)
        ref_unaligned = reference_dequant(fp4_view, sf, 0.5, torch.bfloat16)
        assert torch.equal(out_view, ref_unaligned)

    # M = 0 should succeed cleanly
    empty_fp4 = torch.empty((0, 32), dtype=torch.uint8, device="cuda")
    empty_sf = torch.empty((0, 4), dtype=torch.uint8, device="cuda")
    empty_out = flashinfer.nvfp4_kv_dequantize(
        empty_fp4, empty_sf, global_scale, output_dtype=torch.bfloat16
    )
    assert empty_out.shape == (0, 64)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    "k_head_dim,v_head_dim", [(128, 128), (64, 64), (192, 128), (64, 128)]
)
def test_nvfp4_kv_dequantize_paged_edge_shapes(kv_layout, k_head_dim, v_head_dim):
    """Test non-divisible num_heads, page_size=1, unequal head_dims, and ragged seq_lens."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(123)
    batch_size = 4
    max_seq_len = 17
    page_size = 1 if (k_head_dim == 128 and v_head_dim == 128) else 4
    num_kv_heads = 3
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_pages = batch_size * pages_per_seq

    k_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, k_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, v_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        k_cache, v_cache = k_cache_nhd, v_cache_nhd
        k_scales, v_scales = k_scales_nhd, v_scales_nhd
    else:
        k_cache = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales = v_scales_nhd.permute(0, 2, 1, 3).contiguous()

    perm = torch.randperm(num_pages, dtype=torch.int32, device="cuda")
    block_tables = perm.reshape(batch_size, pages_per_seq)
    seq_lens = torch.tensor(
        [0, 1, page_size + 1, max_seq_len], dtype=torch.int32, device="cuda"
    )
    k_scale_val, v_scale_val = 0.75, 0.25
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.full(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )

    ref_k = torch.full_like(output_k, 77.0)
    ref_v = torch.full_like(output_v, 77.0)
    for b, sl in enumerate(seq_lens.cpu().tolist()):
        for t in range(sl):
            page = int(block_tables[b, t // page_size].item())
            entry = t % page_size
            ref_k[b, t] = reference_dequant(
                k_cache_nhd[page, entry],
                k_scales_nhd[page, entry],
                k_scale_val,
                torch.bfloat16,
            )
            ref_v[b, t] = reference_dequant(
                v_cache_nhd[page, entry],
                v_scales_nhd[page, entry],
                v_scale_val,
                torch.bfloat16,
            )

    assert torch.equal(output_k, ref_k)
    assert torch.equal(output_v, ref_v)


def test_nvfp4_kv_dequant_exact_rounding_order():
    """Verify decoded E2M1 values multiply block_scale then global_scale bit-for-bit."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    # nibble 3 (1.5), block_scale 0x36 (0.875), global_scale 1.5260415077209473:
    # (1.5 * 0.875) * 1.5260415077209473 rounds to 2.001953125 in fp16, whereas
    # 1.5 * (0.875 * 1.5260415077209473) rounds to 2.00390625.
    packed = torch.full((1, 8), 0x33, dtype=torch.uint8, device="cuda")
    block_scales = torch.full((1, 1), 0x36, dtype=torch.uint8, device="cuda")
    global_scale = torch.tensor(
        [1.5260415077209473], dtype=torch.float32, device="cuda"
    )
    out = flashinfer.nvfp4_kv_dequantize(
        packed, block_scales, global_scale, output_dtype=torch.float16
    )
    expected_fp16 = torch.full((1, 16), 2.001953125, dtype=torch.float16, device="cuda")
    assert torch.equal(out.view(torch.uint16), expected_fp16.view(torch.uint16))


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    "k_head_dim,v_head_dim,num_kv_heads",
    [(48, 48, 48), (96, 96, 32), (128, 128, 32), (192, 128, 32)],
)
def test_nvfp4_kv_dequantize_paged_large_head_count(
    kv_layout, k_head_dim, v_head_dim, num_kv_heads
):
    """Verify all heads are written when num_heads * vecs_per_head > 256."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(321)
    batch_size, max_seq_len, page_size = 2, 4, 2
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_pages = batch_size * pages_per_seq

    k_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, k_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, v_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        k_cache, v_cache = k_cache_nhd, v_cache_nhd
        k_scales, v_scales = k_scales_nhd, v_scales_nhd
    else:
        k_cache = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales = v_scales_nhd.permute(0, 2, 1, 3).contiguous()

    block_tables = torch.arange(num_pages, dtype=torch.int32, device="cuda").reshape(
        batch_size, pages_per_seq
    )
    seq_lens = torch.tensor(
        [max_seq_len, max_seq_len - 1], dtype=torch.int32, device="cuda"
    )
    k_scale_val, v_scale_val = 0.5, 0.75
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.full(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )

    ref_k = torch.full_like(output_k, 77.0)
    ref_v = torch.full_like(output_v, 77.0)
    for b, sl in enumerate(seq_lens.cpu().tolist()):
        for t in range(sl):
            page = int(block_tables[b, t // page_size].item())
            entry = t % page_size
            ref_k[b, t] = reference_dequant(
                k_cache_nhd[page, entry],
                k_scales_nhd[page, entry],
                k_scale_val,
                torch.bfloat16,
            )
            ref_v[b, t] = reference_dequant(
                v_cache_nhd[page, entry],
                v_scales_nhd[page, entry],
                v_scale_val,
                torch.bfloat16,
            )

    assert torch.equal(output_k, ref_k)
    assert torch.equal(output_v, ref_v)


@pytest.mark.parametrize("k_head_dim,v_head_dim", [(64, 64), (64, 128)])
def test_nvfp4_kv_dequantize_paged_mixed_invalid_first_page(k_head_dim, v_head_dim):
    """Invalid page on token 0 in a multi-token CTA must not skip valid token 1."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(456)
    num_pages, page_size, num_kv_heads = 1, 1, 1
    k_cache = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, k_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, v_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    block_tables = torch.tensor([[-1, 0]], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([2], dtype=torch.int32, device="cuda")
    k_scale_val, v_scale_val = 0.5, 0.25
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (1, 2, 1, k_head_dim), 77.0, dtype=torch.bfloat16, device="cuda"
    )
    output_v = torch.full(
        (1, 2, 1, v_head_dim), 77.0, dtype=torch.bfloat16, device="cuda"
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout="NHD",
    )

    # Token 0 maps to invalid page -1 so its output sentinel stays untouched.
    assert torch.all(output_k[0, 0] == 77.0)
    assert torch.all(output_v[0, 0] == 77.0)

    ref_k1 = reference_dequant(
        k_cache[0, 0], k_scales[0, 0], k_scale_val, torch.bfloat16
    )
    ref_v1 = reference_dequant(
        v_cache[0, 0], v_scales[0, 0], v_scale_val, torch.bfloat16
    )
    assert torch.equal(output_k[0, 1], ref_k1)
    assert torch.equal(output_v[0, 1], ref_v1)


def test_nvfp4_kv_dequant_validation_and_zero_dim_edge_cases():
    """Verify stride/dtype/positive-dim guards and zero-dim / zero-page_size safety."""
    from flashinfer.quantization.fp4_quantization import (
        get_fp4_kv_dequantization_module,
    )

    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    mod = get_fp4_kv_dequantization_module()

    # Dense K=0 returns cleanly without __builtin_ctz(0) or zero-block launch.
    fp4_zero_k = torch.empty((1, 0), dtype=torch.uint8, device="cuda")
    sf_zero_k = torch.empty((1, 0), dtype=torch.uint8, device="cuda")
    gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    out_zero_k = torch.empty((1, 0), dtype=torch.bfloat16, device="cuda")
    mod.nvfp4_kv_dequant(fp4_zero_k, sf_zero_k, gs, out_zero_k)
    out_dense_zero_k = flashinfer.nvfp4_kv_dequantize(
        fp4_zero_k, sf_zero_k, gs, output_dtype=torch.bfloat16
    )
    assert out_dense_zero_k.shape == (1, 0)

    # Paged empty output with page_size=0 returns cleanly without dividing by zero.
    k_empty = torch.empty((1, 0, 1, 32), dtype=torch.uint8, device="cuda")
    v_empty = torch.empty((1, 0, 1, 32), dtype=torch.uint8, device="cuda")
    ks_empty = torch.empty((1, 0, 1, 4), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    vs_empty = torch.empty((1, 0, 1, 4), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    bt_empty = torch.empty((1, 0), dtype=torch.int32, device="cuda")
    sl_one = torch.tensor([0], dtype=torch.int32, device="cuda")
    out_k_empty = torch.empty((1, 0, 1, 64), dtype=torch.bfloat16, device="cuda")
    out_v_empty = torch.empty((1, 0, 1, 64), dtype=torch.bfloat16, device="cuda")
    mod.nvfp4_paged_kv_dequant(
        k_empty,
        v_empty,
        ks_empty,
        vs_empty,
        bt_empty,
        sl_one,
        gs,
        gs,
        out_k_empty,
        out_v_empty,
        0,
    )

    # Paged non-empty output with page_size=0 must raise cleanly.
    with pytest.raises(RuntimeError, match="page_size must be positive"):
        mod.nvfp4_paged_kv_dequant(
            k_empty,
            v_empty,
            ks_empty,
            vs_empty,
            torch.empty((1, 1), dtype=torch.int32, device="cuda"),
            torch.tensor([1], dtype=torch.int32, device="cuda"),
            gs,
            gs,
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            0,
        )

    # Paged head_dim=0 must raise cleanly instead of dividing by zero.
    k_d0 = torch.empty((1, 1, 1, 0), dtype=torch.uint8, device="cuda")
    ks_d0 = torch.empty((1, 1, 1, 0), dtype=torch.uint8, device="cuda")
    bt1 = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    sl1 = torch.ones((1,), dtype=torch.int32, device="cuda")
    out_d0 = torch.empty((1, 1, 1, 0), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="head_dim must be positive"):
        mod.nvfp4_paged_kv_dequant(
            k_d0, k_d0, ks_d0, ks_d0, bt1, sl1, gs, gs, out_d0, out_d0, 0
        )

    # Non-contiguous seq_lens (stride 2) must be rejected.
    k_ok = torch.zeros((1, 1, 1, 32), dtype=torch.uint8, device="cuda")
    ks_ok = torch.full((1, 1, 1, 4), 0x38, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    out_k_ok = torch.empty((2, 1, 1, 64), dtype=torch.bfloat16, device="cuda")
    out_v_ok = torch.empty((2, 1, 1, 64), dtype=torch.bfloat16, device="cuda")
    bt2 = torch.zeros((2, 1), dtype=torch.int32, device="cuda")
    sl_strided = torch.tensor([1, 17, 0, 17], dtype=torch.int32, device="cuda")[::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        mod.nvfp4_paged_kv_dequant(
            k_ok.expand(2, -1, -1, -1),
            k_ok.expand(2, -1, -1, -1),
            ks_ok.expand(2, -1, -1, -1),
            ks_ok.expand(2, -1, -1, -1),
            bt2,
            sl_strided,
            gs,
            gs,
            out_k_ok,
            out_v_ok,
            0,
        )

    # Last-dim non-contiguous paged cache must be rejected.
    k_noncontig = torch.zeros((1, 1, 1, 64), dtype=torch.uint8, device="cuda")[..., ::2]
    ks_noncontig = torch.full((1, 1, 1, 8), 0x38, dtype=torch.uint8, device="cuda")[
        ..., ::2
    ].view(torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="contiguous"):
        mod.nvfp4_paged_kv_dequant(
            k_noncontig,
            k_ok,
            ks_ok,
            ks_ok,
            bt1,
            sl1,
            gs,
            gs,
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            0,
        )
    with pytest.raises(RuntimeError, match="contiguous"):
        mod.nvfp4_paged_kv_dequant(
            k_ok,
            k_ok,
            ks_noncontig,
            ks_ok,
            bt1,
            sl1,
            gs,
            gs,
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            0,
        )

    # Invalid cache or scale dtypes must be rejected.
    with pytest.raises(RuntimeError, match="uint8"):
        mod.nvfp4_paged_kv_dequant(
            k_ok.float(),
            k_ok,
            ks_ok,
            ks_ok,
            bt1,
            sl1,
            gs,
            gs,
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            0,
        )
    with pytest.raises(RuntimeError, match="float8_e4m3fn or uint8"):
        mod.nvfp4_paged_kv_dequant(
            k_ok,
            k_ok,
            ks_ok.float(),
            ks_ok,
            bt1,
            sl1,
            gs,
            gs,
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, 1, 1, 64), dtype=torch.bfloat16, device="cuda"),
            0,
        )


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    "batch_size,max_seq_len,page_size,num_kv_heads,k_head_dim,v_head_dim",
    [
        (65536, 1, 1, 1, 16, 16),
        (65536, 1, 1, 1, 16, 32),
        (65537, 2, 1, 1, 48, 48),
        (70000, 4, 4, 2, 128, 128),
    ],
)
def test_nvfp4_kv_dequantize_paged_1d_fallback(
    kv_layout, batch_size, max_seq_len, page_size, num_kv_heads, k_head_dim, v_head_dim
):
    """Verify 1D fallback (batch_size > 65535) matches reference bit-for-bit."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(789)
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_pages = batch_size * pages_per_seq

    k_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, k_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, v_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        k_cache, v_cache = k_cache_nhd, v_cache_nhd
        k_scales, v_scales = k_scales_nhd, v_scales_nhd
    else:
        k_cache = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales = v_scales_nhd.permute(0, 2, 1, 3).contiguous()

    block_tables = torch.arange(num_pages, dtype=torch.int32, device="cuda").reshape(
        batch_size, pages_per_seq
    )
    seq_lens = torch.randint(
        0, max_seq_len + 1, (batch_size,), dtype=torch.int32, device="cuda"
    )
    seq_lens[0] = max_seq_len
    seq_lens[1] = 0
    if batch_size > 2:
        seq_lens[-1] = max_seq_len - 1
    k_scale_val, v_scale_val = 0.5, 0.75
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.full(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )

    # Vectorized reference check on GPU covering all active rows and untouched padding rows.
    active_mask = torch.arange(max_seq_len, device="cuda").unsqueeze(
        0
    ) < seq_lens.unsqueeze(1)
    assert torch.all(output_k[~active_mask] == 77.0)
    assert torch.all(output_v[~active_mask] == 77.0)

    # Verify active tokens in chunks to keep peak memory small.
    chunk_size = 8192
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device="cuda")
    for b0 in range(0, batch_size, chunk_size):
        b1 = min(b0 + chunk_size, batch_size)
        mask = active_mask[b0:b1]
        b_idx, t_idx = mask.nonzero(as_tuple=True)
        if b_idx.numel() == 0:
            continue
        abs_b = b_idx + b0
        pages = block_tables[abs_b, t_idx // page_size].to(torch.long)
        entries = t_idx % page_size
        for out_t, cache_nhd, sf_nhd, gs_val, hd in [
            (output_k, k_cache_nhd, k_scales_nhd, k_scale_val, k_head_dim),
            (output_v, v_cache_nhd, v_scales_nhd, v_scale_val, v_head_dim),
        ]:
            fp4 = cache_nhd[pages, entries].reshape(-1, hd // 2).to(torch.int32)
            sf = sf_nhd[pages, entries].reshape(-1, hd // 16).float()
            vals = lut[
                torch.stack([fp4 & 0xF, (fp4 >> 4) & 0xF], dim=-1).reshape(-1, hd)
            ]
            sf_exp = sf.unsqueeze(-1).expand(-1, -1, 16).reshape(-1, hd)
            ref_vals = (vals * sf_exp * gs_val).to(torch.bfloat16).reshape(-1, hd)
            assert torch.equal(out_t[abs_b, t_idx].reshape(-1, hd), ref_vals)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("k_head_dim,v_head_dim", [(4096, 4096), (4096, 256)])
def test_nvfp4_kv_dequantize_paged_head_dim_gt_2048(kv_layout, k_head_dim, v_head_dim):
    """Verify paged dequantization for head_dim > 2048 (vecs_per_head > BLOCK_SIZE)."""
    cc = get_compute_capability()
    if cc < 80:
        pytest.skip(f"SM{cc} does not support FP8 E4M3 (requires SM80+)")

    torch.manual_seed(987)
    batch_size, max_seq_len, page_size, num_kv_heads = 3, 4, 2, 2
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_pages = batch_size * pages_per_seq

    k_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, k_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache_nhd = torch.randint(
        0,
        256,
        (num_pages, page_size, num_kv_heads, v_head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
    )
    k_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, k_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    v_scales_nhd = torch.randint(
        1,
        120,
        (num_pages, page_size, num_kv_heads, v_head_dim // 16),
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)

    if kv_layout == "NHD":
        k_cache, v_cache = k_cache_nhd, v_cache_nhd
        k_scales, v_scales = k_scales_nhd, v_scales_nhd
    else:
        k_cache = k_cache_nhd.permute(0, 2, 1, 3).contiguous()
        v_cache = v_cache_nhd.permute(0, 2, 1, 3).contiguous()
        k_scales = k_scales_nhd.permute(0, 2, 1, 3).contiguous()
        v_scales = v_scales_nhd.permute(0, 2, 1, 3).contiguous()

    block_tables = torch.arange(num_pages, dtype=torch.int32, device="cuda").reshape(
        batch_size, pages_per_seq
    )
    seq_lens = torch.tensor([4, 0, 3], dtype=torch.int32, device="cuda")
    k_scale_val, v_scale_val = 0.5, 0.25
    k_scale = torch.tensor([k_scale_val], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([v_scale_val], dtype=torch.float32, device="cuda")
    output_k = torch.full(
        (batch_size, max_seq_len, num_kv_heads, k_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output_v = torch.full(
        (batch_size, max_seq_len, num_kv_heads, v_head_dim),
        77.0,
        dtype=torch.bfloat16,
        device="cuda",
    )

    flashinfer.nvfp4_kv_dequantize_paged(
        (k_cache, v_cache),
        (k_scales, v_scales),
        block_tables,
        seq_lens,
        k_scale,
        v_scale,
        output_k,
        output_v,
        kv_layout=kv_layout,
    )

    ref_k = torch.full_like(output_k, 77.0)
    ref_v = torch.full_like(output_v, 77.0)
    for b, sl in enumerate(seq_lens.cpu().tolist()):
        for t in range(sl):
            page = int(block_tables[b, t // page_size].item())
            entry = t % page_size
            ref_k[b, t] = reference_dequant(
                k_cache_nhd[page, entry],
                k_scales_nhd[page, entry],
                k_scale_val,
                torch.bfloat16,
            )
            ref_v[b, t] = reference_dequant(
                v_cache_nhd[page, entry],
                v_scales_nhd[page, entry],
                v_scale_val,
                torch.bfloat16,
            )

    assert torch.equal(output_k, ref_k)
    assert torch.equal(output_v, ref_v)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nvfp4_kv_quant(shape, dtype):
    """Test quantization kernel output shapes and basic validity."""
    cc = get_compute_capability()
    if cc < 80 or 90 <= cc < 100:
        pytest.skip(f"SM{cc} does not support NVFP4 quantization (SM8x or SM100+)")

    M, K = shape
    torch.manual_seed(42)

    input_data = torch.randn((M, K), dtype=dtype, device="cuda")
    global_scale_val = 1.0
    global_scale = torch.tensor([global_scale_val], dtype=torch.float32, device="cuda")

    fp4_output, block_scales = flashinfer.nvfp4_kv_quantize(input_data, global_scale)

    # Check shapes
    assert fp4_output.shape == (M, K // 2)
    assert fp4_output.dtype == torch.uint8
    assert block_scales.shape == (M, K // 16)
    assert block_scales.dtype == torch.uint8

    # Check that FP4 values are in valid range (each nibble 0-15)
    assert (fp4_output <= 255).all()


def skip_unless_sm8x():
    cc = get_compute_capability()
    if cc // 10 != 8:
        pytest.skip(f"SM{cc}: the SM8x quantization path checks its inputs")


@pytest.mark.parametrize(
    "global_scale",
    [torch.empty(0), torch.ones(1, dtype=torch.float16)],
    ids=["empty", "float16"],
)
def test_nvfp4_kv_quant_rejects_bad_global_scale(global_scale):
    skip_unless_sm8x()
    x = torch.randn((4, 32), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="global_scale must be a float32 tensor"):
        flashinfer.nvfp4_kv_quantize(x, global_scale.cuda())


def test_nvfp4_kv_quant_rejects_misaligned_input():
    skip_unless_sm8x()
    M, K = 4, 32
    x = torch.randn(1 + M * K, dtype=torch.bfloat16, device="cuda")[1:].view(M, K)
    assert x.is_contiguous() and x.data_ptr() % 4 == 2
    global_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="4-byte aligned"):
        flashinfer.nvfp4_kv_quantize(x, global_scale)


def test_nvfp4_kv_quant_empty_input():
    """No rows return empty outputs without launching a zero-sized grid."""
    skip_unless_sm8x()
    x = torch.empty((0, 16), dtype=torch.bfloat16, device="cuda")
    global_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    fp4_output, block_scales = flashinfer.nvfp4_kv_quantize(x, global_scale)
    assert fp4_output.shape == (0, 8) and block_scales.shape == (0, 1)
    # A failed launch would surface in the next kernel launch check.
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nvfp4_kv_roundtrip(shape, dtype):
    """Test quantize -> dequantize roundtrip error is within FP4 precision."""
    cc = get_compute_capability()
    if cc < 80 or 90 <= cc < 100:
        pytest.skip(f"SM{cc} does not support NVFP4 quantization (SM8x or SM100+)")

    M, K = shape
    torch.manual_seed(42)

    input_data = torch.randn((M, K), dtype=dtype, device="cuda")
    # Use global_scale=1.0 to avoid FP8 E4M3 block scale underflow
    global_scale_val = 1.0
    global_scale = torch.tensor([global_scale_val], dtype=torch.float32, device="cuda")

    # Quantize
    fp4_output, block_scales = flashinfer.nvfp4_kv_quantize(input_data, global_scale)

    # Dequantize
    reconstructed = flashinfer.nvfp4_kv_dequantize(
        fp4_output, block_scales, global_scale, output_dtype=dtype
    )

    # FP4 E2M1 has very limited precision (only 16 representable values),
    # so we check relative error with generous tolerance
    input_float = input_data.float()
    recon_float = reconstructed.float()

    # Compute per-element relative error where input is non-negligible
    mask = input_float.abs() > 1e-6
    if mask.any():
        rel_error = (input_float[mask] - recon_float[mask]).abs() / input_float[
            mask
        ].abs().clamp(min=1e-6)
        # FP4 quantization can have up to ~50% relative error for some values,
        # but on average should be much better
        assert rel_error.mean() < 0.5, (
            f"Mean relative error too high: {rel_error.mean():.4f}"
        )

    # Also check that the overall cosine similarity is reasonable
    cos_sim = torch.nn.functional.cosine_similarity(
        input_float.flatten().unsqueeze(0),
        recon_float.flatten().unsqueeze(0),
    )
    assert cos_sim > 0.8, f"Cosine similarity too low: {cos_sim:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
