import subprocess
import sys
import textwrap

import pytest
import torch

import flashinfer
from flashinfer.fp4_quantization import e2m1_and_ufp8sf_scale_to_float
from flashinfer.testing import is_compute_sanitizer_active
from flashinfer.utils import get_compute_capability


def _nvfp4_dequant_linear(packed, scales, global_scale):
    packed_flat = packed.reshape(-1, packed.shape[-1])
    scales_flat = scales.reshape(-1, scales.shape[-1]).view(torch.uint8)
    global_scale_tensor = torch.tensor(
        [global_scale], dtype=torch.float32, device=packed.device
    )
    dequant = e2m1_and_ufp8sf_scale_to_float(
        packed_flat,
        scales_flat,
        global_scale_tensor,
        sf_vec_size=16,
        is_sf_swizzled_layout=False,
    )
    return dequant.reshape(*packed.shape[:-1], packed.shape[-1] * 2).to(packed.device)


def _assert_nvfp4_quantized_close(actual, expected):
    actual_f = actual.float().flatten()
    expected_f = expected.float().flatten()
    mask = expected_f.abs() > 1e-6
    if mask.any():
        rel_error = (actual_f[mask] - expected_f[mask]).abs() / expected_f[mask].abs()
        assert rel_error.mean() < 0.3
    cos_sim = torch.nn.functional.cosine_similarity(
        actual_f.unsqueeze(0), expected_f.unsqueeze(0)
    )
    assert cos_sim > 0.9


def _skip_if_fp8_e4m3_scale_unsupported():
    major, minor = get_compute_capability(torch.device("cuda:0"))
    if major < 8:
        pytest.skip(f"SM{major}{minor} does not support FP8 E4M3 scale tensors")


def _make_small_nvfp4_append_inputs(device="cuda:0"):
    _skip_if_fp8_e4m3_scale_unsupported()

    nnz_kv = 1
    num_kv_heads = 1
    head_dim = 64
    page_size = 1
    max_num_pages = 1
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)
    k_cache = torch.zeros(
        max_num_pages,
        page_size,
        num_kv_heads,
        head_dim // 2,
        dtype=torch.uint8,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        max_num_pages,
        page_size,
        num_kv_heads,
        head_dim // 16,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_scales = torch.zeros_like(k_scales)
    return k_append, v_append, k_cache, v_cache, k_scales, v_scales


@pytest.mark.parametrize("contiguous", [True, False])
def test_append_paged_kv_cache(contiguous):
    nnz_kv = 100
    num_kv_heads = 32
    head_dim = 128

    if contiguous:
        k_append = torch.randn(nnz_kv, num_kv_heads, head_dim).half().to(0)
        v_append = torch.randn(nnz_kv, num_kv_heads, head_dim).half().to(0)
    else:
        kv_append = torch.randn(nnz_kv, 2, num_kv_heads, head_dim).half().to(0)
        k_append = kv_append[:, 0]
        v_append = kv_append[:, 1]
    # 45 + 8 + 25 + 22 = nnz_kv
    kv_append_length = torch.tensor([45, 8, 25, 22], dtype=torch.int32, device="cuda:0")
    kv_append_indptr = torch.cat(
        [torch.zeros(1).int().to(0), torch.cumsum(kv_append_length, dim=0)]
    ).int()

    max_num_pages = 1000
    page_size = 16
    paged_kv_cache = (
        torch.randn(max_num_pages, 2, page_size, num_kv_heads, head_dim).half().to(0)
    )
    num_pages_per_req = torch.tensor([3, 1, 2, 2], dtype=torch.int32, device="cuda:0")
    kv_page_indptr = torch.cat(
        [torch.zeros(1).int().to(0), torch.cumsum(num_pages_per_req, dim=0)]
    ).int()
    # use first 8 pages in the paged-kv
    kv_page_indices = torch.arange(8, dtype=torch.int32, device="cuda:0")
    # 45 = (3 - 1) * 16 + 13
    # 8 = (1 - 1) * 16 + 8
    # 25 = (2 - 1) * 16 + 9
    # 22 = (2 - 1) * 16 + 6
    kv_last_page_len = torch.tensor([13, 8, 9, 6], dtype=torch.int32, device="cuda:0")
    batch_indices, positions = flashinfer.get_batch_indices_positions(
        kv_append_indptr,
        flashinfer.get_seq_lens(kv_page_indptr, kv_last_page_len, page_size),
        nnz_kv,
    )

    flashinfer.append_paged_kv_cache(
        k_append,
        v_append,
        batch_indices,
        positions,
        paged_kv_cache,
        kv_page_indices,
        kv_page_indptr,
        kv_last_page_len,
    )


@pytest.mark.parametrize(
    "key_dtype, value_dtype, k_cache_dtype, v_cache_dtype, message",
    [
        # bf16 K/V into an FP8 cache, written without quantizing first.
        (
            torch.bfloat16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            "paged_k_cache dtype must match append_key dtype",
        ),
        (
            torch.float16,
            torch.bfloat16,
            torch.float16,
            torch.float16,
            "append_key and append_value must have the same dtype",
        ),
        (
            torch.float16,
            torch.float16,
            torch.bfloat16,
            torch.float16,
            "paged_k_cache dtype must match append_key dtype",
        ),
        (
            torch.float16,
            torch.float16,
            torch.float16,
            torch.bfloat16,
            "paged_v_cache dtype must match append_value dtype",
        ),
        (
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
            torch.float8_e5m2,
            "paged_k_cache dtype must match append_key dtype",
        ),
    ],
    ids=[
        "bf16_into_e4m3_cache",
        "key_value_mismatch",
        "k_cache_mismatch",
        "v_cache_mismatch",
        "e4m3_into_e5m2_cache",
    ],
)
def test_append_paged_kv_cache_rejects_dtype_mismatch(
    key_dtype, value_dtype, k_cache_dtype, v_cache_dtype, message
):
    if torch.float8_e4m3fn in (key_dtype, k_cache_dtype):
        major, minor = get_compute_capability(torch.device("cuda:0"))
        if major < 8:
            pytest.skip(f"SM{major}{minor} does not support FP8 E4M3 tensors")

    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 128
    page_size = 16
    k_append = torch.ones(
        nnz_kv, num_kv_heads, head_dim, dtype=key_dtype, device="cuda:0"
    )
    v_append = torch.ones(
        nnz_kv, num_kv_heads, head_dim, dtype=value_dtype, device="cuda:0"
    )
    k_cache = torch.zeros(
        1, page_size, num_kv_heads, head_dim, dtype=k_cache_dtype, device="cuda:0"
    )
    v_cache = torch.zeros(
        1, page_size, num_kv_heads, head_dim, dtype=v_cache_dtype, device="cuda:0"
    )
    # One request of nnz_kv new tokens in page 0.
    batch_indices = torch.zeros(nnz_kv, dtype=torch.int32, device="cuda:0")
    positions = torch.arange(nnz_kv, dtype=torch.int32, device="cuda:0")
    kv_page_indices = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    kv_page_indptr = torch.tensor([0, 1], dtype=torch.int32, device="cuda:0")
    kv_last_page_len = torch.tensor([nnz_kv], dtype=torch.int32, device="cuda:0")

    with pytest.raises(RuntimeError, match=message):
        flashinfer.append_paged_kv_cache(
            k_append,
            v_append,
            batch_indices,
            positions,
            (k_cache, v_cache),
            kv_page_indices,
            kv_page_indptr,
            kv_last_page_len,
        )

    assert not k_cache.view(torch.uint8).any()
    assert not v_cache.view(torch.uint8).any()


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("contiguous", [True, False])
def test_nvfp4_quantize_append_paged_kv_cache(kv_layout, dtype, head_dim, contiguous):
    _skip_if_fp8_e4m3_scale_unsupported()

    torch.manual_seed(42)
    nnz_kv = 100
    num_kv_heads = 32
    page_size = 16
    max_num_pages = 1000

    if contiguous:
        k_append = torch.randn(
            nnz_kv, num_kv_heads, head_dim, device="cuda:0", dtype=dtype
        )
        v_append = torch.randn_like(k_append)
    else:
        kv_append = torch.randn(
            nnz_kv, 2, num_kv_heads, head_dim, device="cuda:0", dtype=dtype
        )
        k_append = kv_append[:, 0]
        v_append = kv_append[:, 1]

    if kv_layout == "NHD":
        packed_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 2)
        scale_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 16)
    else:
        packed_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 2)
        scale_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 16)

    k_cache = torch.zeros(packed_shape, dtype=torch.uint8, device="cuda:0")
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(scale_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
    v_scales = torch.zeros_like(k_scales)

    kv_append_length = torch.tensor([45, 8, 25, 22], dtype=torch.int32, device="cuda:0")
    kv_append_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device="cuda:0"),
            torch.cumsum(kv_append_length, dim=0),
        ]
    )
    num_pages_per_req = torch.tensor([3, 1, 2, 2], dtype=torch.int32, device="cuda:0")
    kv_page_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device="cuda:0"),
            torch.cumsum(num_pages_per_req, dim=0),
        ]
    )
    kv_page_indices = torch.arange(8, dtype=torch.int32, device="cuda:0")
    kv_last_page_len = torch.tensor([13, 8, 9, 6], dtype=torch.int32, device="cuda:0")
    batch_indices, positions = flashinfer.get_batch_indices_positions(
        kv_append_indptr,
        flashinfer.get_seq_lens(kv_page_indptr, kv_last_page_len, page_size),
        nnz_kv,
    )

    k_scale = 1.0
    v_scale = 1.0
    flashinfer.nvfp4_quantize_append_paged_kv_cache(
        k_append,
        v_append,
        batch_indices,
        positions,
        (k_cache, v_cache),
        (k_scales, v_scales),
        kv_page_indices,
        kv_page_indptr,
        kv_last_page_len,
        k_scale,
        v_scale,
        kv_layout=kv_layout,
    )

    k_dequant = _nvfp4_dequant_linear(k_cache, k_scales, k_scale)
    v_dequant = _nvfp4_dequant_linear(v_cache, v_scales, v_scale)

    batch_indices_cpu = batch_indices.cpu()
    positions_cpu = positions.cpu()
    kv_page_indptr_cpu = kv_page_indptr.cpu()
    kv_page_indices_cpu = kv_page_indices.cpu()
    for i in range(nnz_kv):
        batch_idx = int(batch_indices_cpu[i].item())
        pos = int(positions_cpu[i].item())
        page_offset = pos // page_size
        entry_idx = pos % page_size
        page_id = int(
            kv_page_indices_cpu[int(kv_page_indptr_cpu[batch_idx]) + page_offset].item()
        )
        if kv_layout == "NHD":
            k_actual = k_dequant[page_id, entry_idx]
            v_actual = v_dequant[page_id, entry_idx]
        else:
            k_actual = k_dequant[page_id, :, entry_idx]
            v_actual = v_dequant[page_id, :, entry_idx]
        _assert_nvfp4_quantized_close(k_actual, k_append[i])
        _assert_nvfp4_quantized_close(v_actual, v_append[i])


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
    kv_layout, dtype, head_dim, contiguous, slot_dtype
):
    _skip_if_fp8_e4m3_scale_unsupported()

    torch.manual_seed(42)
    nnz_kv = 100
    padded_nnz_kv = 112
    num_kv_heads = 32
    page_size = 16
    max_num_pages = 1000

    if contiguous:
        k_append = torch.randn(
            padded_nnz_kv, num_kv_heads, head_dim, device="cuda:0", dtype=dtype
        )
        v_append = torch.randn_like(k_append)
    else:
        kv_append = torch.randn(
            padded_nnz_kv, 2, num_kv_heads, head_dim, device="cuda:0", dtype=dtype
        )
        k_append = kv_append[:, 0]
        v_append = kv_append[:, 1]

    if kv_layout == "NHD":
        packed_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 2)
        scale_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 16)
    else:
        packed_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 2)
        scale_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 16)

    k_cache = torch.zeros(packed_shape, dtype=torch.uint8, device="cuda:0")
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(scale_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
    v_scales = torch.zeros_like(k_scales)

    slot_mapping = torch.randperm(
        max_num_pages * page_size, device="cuda:0", dtype=slot_dtype
    )[:nnz_kv]
    slot_mapping[3] = -1
    slot_mapping[71] = -1

    k_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
    v_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_cache, v_cache),
        (k_scales, v_scales),
        k_scale,
        v_scale,
        kv_layout=kv_layout,
    )

    k_dequant = _nvfp4_dequant_linear(k_cache, k_scales, float(k_scale.item()))
    v_dequant = _nvfp4_dequant_linear(v_cache, v_scales, float(v_scale.item()))
    if kv_layout == "HND":
        k_dequant = k_dequant.transpose(1, 2).contiguous()
        v_dequant = v_dequant.transpose(1, 2).contiguous()
    k_dequant = k_dequant.reshape(max_num_pages * page_size, num_kv_heads, head_dim)
    v_dequant = v_dequant.reshape(max_num_pages * page_size, num_kv_heads, head_dim)

    valid = slot_mapping >= 0
    valid_slots = slot_mapping[valid].long()
    _assert_nvfp4_quantized_close(k_dequant[valid_slots], k_append[:nnz_kv][valid])
    _assert_nvfp4_quantized_close(v_dequant[valid_slots], v_append[:nnz_kv][valid])


def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_4over6():
    _skip_if_fp8_e4m3_scale_unsupported()
    torch.manual_seed(0)
    kv = torch.randn(2, 16, 4, 128, device="cuda:0", dtype=torch.bfloat16)
    slots = torch.arange(16, device="cuda:0")
    errors = []
    for recipe in (None, flashinfer.NVFP44Over6Config(err_mode="MSE")):
        cache = torch.zeros(1, 2, 16, 4, 64, dtype=torch.uint8, device="cuda:0")
        sf = torch.zeros(1, 2, 16, 4, 8, dtype=torch.float8_e4m3fn, device="cuda:0")
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            *kv, slots, cache, sf, 1.0, 1.0, nvfp4_4over6=recipe
        )
        diff = _nvfp4_dequant_linear(cache, sf, 1.0)[0] - kv.float()
        errors.append(diff.unflatten(-1, (-1, 16)).square().sum(-1))
    assert (errors[1] <= errors[0] * (1 + 1e-5) + 1e-7).all()
    assert (errors[1] < errors[0] * (1 - 1e-3)).any()


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_page_size_one(
    kv_layout,
):
    _skip_if_fp8_e4m3_scale_unsupported()

    torch.manual_seed(42)
    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 1
    max_num_pages = 8
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        packed_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 2)
        scale_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 16)
    else:
        packed_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 2)
        scale_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 16)

    k_cache = torch.zeros(packed_shape, dtype=torch.uint8, device="cuda:0")
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(scale_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
    v_scales = torch.zeros_like(k_scales)
    slot_mapping = torch.tensor([0, 3, 5, -1], dtype=torch.int32, device="cuda:0")
    k_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
    v_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")

    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_cache, v_cache),
        (k_scales, v_scales),
        k_scale,
        v_scale,
        kv_layout=kv_layout,
    )

    k_dequant = _nvfp4_dequant_linear(k_cache, k_scales, float(k_scale.item()))
    v_dequant = _nvfp4_dequant_linear(v_cache, v_scales, float(v_scale.item()))
    if kv_layout == "HND":
        k_dequant = k_dequant.transpose(1, 2).contiguous()
        v_dequant = v_dequant.transpose(1, 2).contiguous()
    k_dequant = k_dequant.reshape(max_num_pages * page_size, num_kv_heads, head_dim)
    v_dequant = v_dequant.reshape(max_num_pages * page_size, num_kv_heads, head_dim)

    valid = slot_mapping >= 0
    valid_slots = slot_mapping[valid].long()
    _assert_nvfp4_quantized_close(k_dequant[valid_slots], k_append[valid])
    _assert_nvfp4_quantized_close(v_dequant[valid_slots], v_append[valid])


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_out_of_range(
    kv_layout, slot_dtype
):
    _skip_if_fp8_e4m3_scale_unsupported()

    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 2
    max_num_pages = 2
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        packed_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 2)
        scale_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 16)
    else:
        packed_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 2)
        scale_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 16)

    k_cache = torch.full(packed_shape, 123, dtype=torch.uint8, device="cuda:0")
    v_cache = torch.full(packed_shape, 45, dtype=torch.uint8, device="cuda:0")
    k_scales = torch.zeros(scale_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
    v_scales = torch.zeros_like(k_scales)
    k_cache_before = k_cache.clone()
    v_cache_before = v_cache.clone()
    k_scales_before = k_scales.clone()
    v_scales_before = v_scales.clone()
    capacity = max_num_pages * page_size
    slot_mapping = torch.tensor(
        [capacity, capacity + 1, -1, capacity + 8],
        dtype=slot_dtype,
        device="cuda:0",
    )

    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_cache, v_cache),
        (k_scales, v_scales),
        1.0,
        torch.ones(1, dtype=torch.float32),
        kv_layout=kv_layout,
    )

    assert torch.equal(k_cache, k_cache_before)
    assert torch.equal(v_cache, v_cache_before)
    assert torch.equal(k_scales, k_scales_before)
    assert torch.equal(v_scales, v_scales_before)


@pytest.mark.parametrize("bad_scale", [0.0, -1.0, float("nan")])
def test_nvfp4_quantize_append_paged_kv_cache_rejects_bad_scale(bad_scale):
    k_append, v_append, k_cache, v_cache, k_scales, v_scales = (
        _make_small_nvfp4_append_inputs()
    )

    with pytest.raises(ValueError, match="positive finite global decode scale"):
        flashinfer.nvfp4_quantize_append_paged_kv_cache(
            k_append,
            v_append,
            torch.zeros(1, dtype=torch.int32, device="cuda:0"),
            torch.zeros(1, dtype=torch.int32, device="cuda:0"),
            (k_cache, v_cache),
            (k_scales, v_scales),
            torch.zeros(1, dtype=torch.int32, device="cuda:0"),
            torch.tensor([0, 1], dtype=torch.int32, device="cuda:0"),
            torch.ones(1, dtype=torch.int32, device="cuda:0"),
            bad_scale,
            1.0,
        )


def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_rejects_bad_scale():
    k_append, v_append, k_cache, v_cache, k_scales, v_scales = (
        _make_small_nvfp4_append_inputs()
    )
    slot_mapping = torch.zeros(1, dtype=torch.int32, device="cuda:0")

    with pytest.raises(ValueError, match="positive finite global decode scale"):
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            (k_cache, v_cache),
            (k_scales, v_scales),
            0.0,
            1.0,
        )

    with pytest.raises(ValueError, match="positive finite global decode scale"):
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            (k_cache, v_cache),
            (k_scales, v_scales),
            1.0,
            torch.tensor([-1.0], dtype=torch.float32),
        )


@pytest.mark.parametrize("k_scale", [1.0, torch.ones(1, dtype=torch.float32)])
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_rejects_capture_temp_scale(
    k_scale,
    monkeypatch,
):
    k_append, v_append, k_cache, v_cache, k_scales, v_scales = (
        _make_small_nvfp4_append_inputs()
    )
    slot_mapping = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    v_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: True, raising=False
    )

    with pytest.raises(ValueError, match="CUDA graph capture"):
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            (k_cache, v_cache),
            (k_scales, v_scales),
            k_scale,
            v_scale,
        )


@pytest.mark.gpu_resources(count=2)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_capture_check_uses_append_device(
    monkeypatch,
):
    target_device = torch.device("cuda:1")
    previous_device = torch.cuda.current_device()
    torch.cuda.set_device(0)
    k_append, v_append, k_cache, v_cache, k_scales, v_scales = (
        _make_small_nvfp4_append_inputs(device=target_device)
    )
    slot_mapping = torch.zeros(1, dtype=torch.int32, device=target_device)
    v_scale = torch.ones(1, dtype=torch.float32, device=target_device)

    def is_current_stream_capturing():
        return torch.cuda.current_device() == target_device.index

    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        is_current_stream_capturing,
        raising=False,
    )

    try:
        with pytest.raises(ValueError, match="CUDA graph capture"):
            flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
                k_append,
                v_append,
                slot_mapping,
                (k_cache, v_cache),
                (k_scales, v_scales),
                1.0,
                v_scale,
            )
    finally:
        torch.cuda.set_device(previous_device)


def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_cuda_graph_capture():
    k_append, v_append, k_cache, v_cache, k_scales, v_scales = (
        _make_small_nvfp4_append_inputs()
    )
    slot_mapping = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    k_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
    v_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")

    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_cache, v_cache),
        (k_scales, v_scales),
        k_scale,
        v_scale,
    )
    torch.cuda.synchronize()

    # CUDA scales are checked in the kernel, so an eager append must not sync.
    torch.cuda.set_sync_debug_mode("error")
    try:
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            (k_cache, v_cache),
            (k_scales, v_scales),
            k_scale,
            v_scale,
        )
    finally:
        torch.cuda.set_sync_debug_mode(0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            (k_cache, v_cache),
            (k_scales, v_scales),
            k_scale,
            v_scale,
        )
    graph.replay()
    torch.cuda.synchronize()


@pytest.mark.skipif(
    is_compute_sanitizer_active(),
    reason="the append below makes the kernel execute its `trap;` guard on purpose, "
    "which compute-sanitizer reports as errors and slows past this test's timeout",
)
@pytest.mark.parametrize(
    "mode, bad_scale",
    [("eager", 0.0), ("eager", -1.0), ("eager", float("nan")), ("graph", 0.0)],
)
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_bad_cuda_scale(
    mode, bad_scale
):
    _skip_if_fp8_e4m3_scale_unsupported()

    script = textwrap.dedent(
        """
        import sys

        import torch

        import flashinfer
        from flashinfer.utils import get_compute_capability

        major, minor = get_compute_capability(torch.device("cuda:0"))
        if major < 8:
            print(f"SKIP_FP8_UNSUPPORTED_SM{major}{minor}", flush=True)
            sys.exit(0)
        mode, bad_value = sys.argv[1], float(sys.argv[2])

        nnz_kv = 1
        num_kv_heads = 1
        head_dim = 64
        page_size = 1
        max_num_pages = 1
        k_append = torch.randn(
            nnz_kv, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
        )
        v_append = torch.randn_like(k_append)
        k_cache = torch.zeros(
            max_num_pages,
            page_size,
            num_kv_heads,
            head_dim // 2,
            dtype=torch.uint8,
            device="cuda:0",
        )
        v_cache = torch.zeros_like(k_cache)
        k_scales = torch.zeros(
            max_num_pages,
            page_size,
            num_kv_heads,
            head_dim // 16,
            dtype=torch.float8_e4m3fn,
            device="cuda:0",
        )
        v_scales = torch.zeros_like(k_scales)
        slot_mapping = torch.zeros(1, dtype=torch.int32, device="cuda:0")
        good_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
        bad_scale = torch.tensor([bad_value], dtype=torch.float32, device="cuda:0")

        def append(k_scale):
            flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
                k_append,
                v_append,
                slot_mapping,
                (k_cache, v_cache),
                (k_scales, v_scales),
                k_scale,
                good_scale,
            )

        append(good_scale)
        torch.cuda.synchronize()

        graph = None
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                append(bad_scale)

        print("BEGIN_BAD_SCALE_TEST", flush=True)
        try:
            if graph is None:
                append(bad_scale)
            else:
                graph.replay()
            torch.cuda.synchronize()
        except RuntimeError as exc:
            if "CUDA error" not in str(exc):
                raise
            print(
                f"EXPECTED_CUDA_ERROR {type(exc).__name__}: {exc}",
                flush=True,
            )
            sys.exit(0)

        print("BAD_SCALE_APPEND_SUCCEEDED", flush=True)
        sys.exit(2)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, mode, str(bad_scale)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if "SKIP_FP8_UNSUPPORTED" in result.stdout:
        pytest.skip(result.stdout.strip())
    assert "BEGIN_BAD_SCALE_TEST" in result.stdout, result.stdout + result.stderr
    assert "EXPECTED_CUDA_ERROR" in result.stdout, result.stdout + result.stderr
    assert result.returncode == 0 or result.returncode < 0, (
        result.stdout + result.stderr
    )


def test_nvfp4_quantize_append_paged_kv_cache_empty_append_noop():
    _skip_if_fp8_e4m3_scale_unsupported()

    num_kv_heads = 1
    head_dim = 64
    page_size = 1
    max_num_pages = 1
    k_append = torch.empty(
        0, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    v_append = torch.empty_like(k_append)
    k_cache = torch.full(
        (max_num_pages, page_size, num_kv_heads, head_dim // 2),
        123,
        dtype=torch.uint8,
        device="cuda:0",
    )
    v_cache = torch.full_like(k_cache, 45)
    k_scales = torch.zeros(
        max_num_pages,
        page_size,
        num_kv_heads,
        head_dim // 16,
        dtype=torch.float8_e4m3fn,
        device="cuda:0",
    )
    v_scales = torch.zeros_like(k_scales)
    k_cache_before = k_cache.clone()
    v_cache_before = v_cache.clone()
    k_scales_before = k_scales.clone()
    v_scales_before = v_scales.clone()

    flashinfer.nvfp4_quantize_append_paged_kv_cache(
        k_append,
        v_append,
        torch.empty(0, dtype=torch.int32, device="cuda:0"),
        torch.empty(0, dtype=torch.int32, device="cuda:0"),
        (k_cache, v_cache),
        (k_scales, v_scales),
        torch.empty(0, dtype=torch.int32, device="cuda:0"),
        torch.zeros(1, dtype=torch.int32, device="cuda:0"),
        torch.empty(0, dtype=torch.int32, device="cuda:0"),
        1.0,
        1.0,
    )

    assert torch.equal(k_cache, k_cache_before)
    assert torch.equal(v_cache, v_cache_before)
    assert torch.equal(k_scales, k_scales_before)
    assert torch.equal(v_scales, v_scales_before)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_nvfp4_quantize_append_paged_kv_cache_with_slot_mapping_all_negative(
    kv_layout, slot_dtype
):
    _skip_if_fp8_e4m3_scale_unsupported()

    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 1
    max_num_pages = 4
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        packed_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 2)
        scale_shape = (max_num_pages, page_size, num_kv_heads, head_dim // 16)
    else:
        packed_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 2)
        scale_shape = (max_num_pages, num_kv_heads, page_size, head_dim // 16)

    k_cache = torch.full(packed_shape, 123, dtype=torch.uint8, device="cuda:0")
    v_cache = torch.full(packed_shape, 45, dtype=torch.uint8, device="cuda:0")
    k_scales = torch.zeros(scale_shape, dtype=torch.float8_e4m3fn, device="cuda:0")
    v_scales = torch.zeros_like(k_scales)
    k_cache_before = k_cache.clone()
    v_cache_before = v_cache.clone()
    k_scales_before = k_scales.clone()
    v_scales_before = v_scales.clone()
    slot_mapping = torch.full((nnz_kv,), -1, dtype=slot_dtype, device="cuda:0")
    k_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
    v_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")

    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_cache, v_cache),
        (k_scales, v_scales),
        k_scale,
        v_scale,
        kv_layout=kv_layout,
    )

    assert torch.equal(k_cache, k_cache_before)
    assert torch.equal(v_cache, v_cache_before)
    assert torch.equal(k_scales, k_scales_before)
    assert torch.equal(v_scales, v_scales_before)


def _fp8_pth_scale_ref(x, fp8_max):
    # per-(row, head) absmax scale, mirroring the kernel's fmaxf(amax / fp8_max, 1e-12)
    return (x.abs().float().amax(dim=-1) / fp8_max).clamp(min=1e-12)


def _fp8_pth_to_slot_major(x, kv_layout):
    # NHD [pages, page_size, nkv, ...] / HND [pages, nkv, page_size, ...] ->
    # slot-major [pages * page_size, nkv, ...]
    if kv_layout == "HND":
        x = x.transpose(1, 2).contiguous()
    return x.reshape(-1, *x.shape[2:])


def _fp8_pth_carve_sf(slot, head_dim):
    # Carve the float32 scale view out of the inline slot (matches the read path).
    return slot[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_pth_quantize_append_paged_kv_cache_with_slot_mapping(
    kv_layout, dtype, head_dim, slot_dtype, fp8_dtype
):
    device = "cuda:0"
    if dtype == torch.bfloat16 and get_compute_capability(torch.device(device))[0] < 8:
        pytest.skip("Native BF16 input requires SM80 or newer")
    torch.manual_seed(42)
    nnz_kv = 16
    num_kv_heads = 4
    page_size = 4
    max_num_pages = 8
    fp8_max = 448.0 if fp8_dtype == torch.float8_e4m3fn else 57344.0

    k_append = torch.randn(nnz_kv, num_kv_heads, head_dim, device=device, dtype=dtype)
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        slot_shape = (max_num_pages, page_size, num_kv_heads, head_dim + 16)
    else:
        slot_shape = (max_num_pages, num_kv_heads, page_size, head_dim + 16)
    k_slot = torch.zeros(slot_shape, dtype=torch.uint8, device=device)
    v_slot = torch.zeros_like(k_slot)

    capacity = max_num_pages * page_size
    slot_mapping = torch.randperm(capacity, device=device)[:nnz_kv].to(slot_dtype)
    slot_mapping[5] = -1  # one padded row

    flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_slot, v_slot),
        (_fp8_pth_carve_sf(k_slot, head_dim), _fp8_pth_carve_sf(v_slot, head_dim)),
        kv_layout=kv_layout,
        kv_data_type=fp8_dtype,
    )

    k_data = _fp8_pth_to_slot_major(k_slot[..., :head_dim].view(fp8_dtype), kv_layout)
    v_data = _fp8_pth_to_slot_major(v_slot[..., :head_dim].view(fp8_dtype), kv_layout)
    k_sf = _fp8_pth_to_slot_major(_fp8_pth_carve_sf(k_slot, head_dim), kv_layout)
    v_sf = _fp8_pth_to_slot_major(_fp8_pth_carve_sf(v_slot, head_dim), kv_layout)

    valid = slot_mapping >= 0
    valid_slots = slot_mapping[valid].long()

    # Scales match the per-(token, head) absmax reference within 1 ulp.
    assert torch.allclose(
        k_sf[valid_slots],
        _fp8_pth_scale_ref(k_append[:nnz_kv][valid], fp8_max),
        rtol=2e-7,
        atol=0.0,
    )
    assert torch.allclose(
        v_sf[valid_slots],
        _fp8_pth_scale_ref(v_append[:nnz_kv][valid], fp8_max),
        rtol=2e-7,
        atol=0.0,
    )

    # FP8 data matches a reference re-quantized with the written scale.
    k_ref = (k_append[:nnz_kv][valid].float() / k_sf[valid_slots].unsqueeze(-1)).to(
        fp8_dtype
    )
    v_ref = (v_append[:nnz_kv][valid].float() / v_sf[valid_slots].unsqueeze(-1)).to(
        fp8_dtype
    )
    assert (k_data[valid_slots] == k_ref).float().mean().item() > 0.995
    assert (v_data[valid_slots] == v_ref).float().mean().item() > 0.995

    # Dequant round-trip recovers the input to within FP8 precision.
    cos_floor = 0.999 if fp8_dtype == torch.float8_e4m3fn else 0.95
    for data, sf, src in ((k_data, k_sf, k_append), (v_data, v_sf, v_append)):
        deq = data[valid_slots].float() * sf[valid_slots].unsqueeze(-1)
        target = src[:nnz_kv][valid].float().flatten().unsqueeze(0)
        cos = torch.nn.functional.cosine_similarity(deq.flatten().unsqueeze(0), target)
        assert cos.item() > cos_floor


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_fp8_pth_quantize_append_paged_kv_cache_with_slot_mapping_all_negative(
    kv_layout, slot_dtype
):
    device = "cuda:0"
    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 1
    max_num_pages = 4
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        slot_shape = (max_num_pages, page_size, num_kv_heads, head_dim + 16)
    else:
        slot_shape = (max_num_pages, num_kv_heads, page_size, head_dim + 16)
    k_slot = torch.full(slot_shape, 0xAB, dtype=torch.uint8, device=device)
    v_slot = torch.full_like(k_slot, 0xCD)
    slot_mapping = torch.full((nnz_kv,), -1, dtype=slot_dtype, device=device)
    k_before, v_before = k_slot.clone(), v_slot.clone()

    flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_slot, v_slot),
        (_fp8_pth_carve_sf(k_slot, head_dim), _fp8_pth_carve_sf(v_slot, head_dim)),
        kv_layout=kv_layout,
        kv_data_type="e4m3",
    )

    assert torch.equal(k_slot, k_before)
    assert torch.equal(v_slot, v_before)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_fp8_pth_quantize_append_paged_kv_cache_with_slot_mapping_out_of_range(
    kv_layout, slot_dtype
):
    device = "cuda:0"
    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 2
    max_num_pages = 2
    capacity = max_num_pages * page_size
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        slot_shape = (max_num_pages, page_size, num_kv_heads, head_dim + 16)
    else:
        slot_shape = (max_num_pages, num_kv_heads, page_size, head_dim + 16)
    k_slot = torch.full(slot_shape, 0xAB, dtype=torch.uint8, device=device)
    v_slot = torch.full_like(k_slot, 0xCD)
    slot_mapping = torch.tensor(
        [capacity, capacity + 1, -1, capacity + 8], dtype=slot_dtype, device=device
    )
    k_before, v_before = k_slot.clone(), v_slot.clone()

    flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_slot, v_slot),
        (_fp8_pth_carve_sf(k_slot, head_dim), _fp8_pth_carve_sf(v_slot, head_dim)),
        kv_layout=kv_layout,
        kv_data_type="e4m3",
    )

    assert torch.equal(k_slot, k_before)
    assert torch.equal(v_slot, v_before)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_fp8_pth_quantize_append_paged_kv_cache_with_slot_mapping_pad_untouched(
    kv_layout,
):
    device = "cuda:0"
    nnz_kv = 2
    num_kv_heads = 1
    head_dim = 128
    page_size = 2
    max_num_pages = 1
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        slot_shape = (max_num_pages, page_size, num_kv_heads, head_dim + 16)
    else:
        slot_shape = (max_num_pages, num_kv_heads, page_size, head_dim + 16)
    k_slot = torch.full(slot_shape, 0xAB, dtype=torch.uint8, device=device)
    v_slot = torch.full_like(k_slot, 0xCD)
    slot_mapping = torch.arange(nnz_kv, dtype=torch.int32, device=device)

    flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_slot, v_slot),
        (_fp8_pth_carve_sf(k_slot, head_dim), _fp8_pth_carve_sf(v_slot, head_dim)),
        kv_layout=kv_layout,
        kv_data_type="e4m3",
    )

    # The 12 pad bytes after the scale stay at the sentinel; the data region was written.
    assert bool((k_slot[..., head_dim + 4 : head_dim + 16] == 0xAB).all())
    assert bool((v_slot[..., head_dim + 4 : head_dim + 16] == 0xCD).all())
    assert not bool((k_slot[..., :head_dim] == 0xAB).all())


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_fp8_pth_quantize_append_paged_kv_cache_with_slot_mapping_page_size_one(
    kv_layout,
):
    device = "cuda:0"
    torch.manual_seed(42)
    nnz_kv = 4
    num_kv_heads = 2
    head_dim = 64
    page_size = 1
    max_num_pages = 8
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)

    if kv_layout == "NHD":
        slot_shape = (max_num_pages, page_size, num_kv_heads, head_dim + 16)
    else:
        slot_shape = (max_num_pages, num_kv_heads, page_size, head_dim + 16)
    k_slot = torch.zeros(slot_shape, dtype=torch.uint8, device=device)
    v_slot = torch.zeros_like(k_slot)
    slot_mapping = torch.tensor([0, 3, 5, -1], dtype=torch.int32, device=device)

    flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
        k_append,
        v_append,
        slot_mapping,
        (k_slot, v_slot),
        (_fp8_pth_carve_sf(k_slot, head_dim), _fp8_pth_carve_sf(v_slot, head_dim)),
        kv_layout=kv_layout,
        kv_data_type="e4m3",
    )

    k_data = _fp8_pth_to_slot_major(
        k_slot[..., :head_dim].view(torch.float8_e4m3fn), kv_layout
    )
    k_sf = _fp8_pth_to_slot_major(_fp8_pth_carve_sf(k_slot, head_dim), kv_layout)
    valid = slot_mapping >= 0
    valid_slots = slot_mapping[valid].long()
    assert torch.allclose(
        k_sf[valid_slots],
        _fp8_pth_scale_ref(k_append[valid], 448.0),
        rtol=2e-7,
        atol=0.0,
    )
    deq = k_data[valid_slots].float() * k_sf[valid_slots].unsqueeze(-1)
    cos = torch.nn.functional.cosine_similarity(
        deq.flatten().unsqueeze(0), k_append[valid].float().flatten().unsqueeze(0)
    )
    assert cos.item() > 0.999


def test_fp8_pth_quantize_append_paged_kv_cache_rejects_bad_inputs():
    device = "cuda:0"
    head_dim = 64
    num_kv_heads = 1
    page_size = 1
    max_num_pages = 1
    k_append = torch.randn(
        1, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)
    slot_mapping = torch.zeros(1, dtype=torch.int32, device=device)

    def make_slots():
        shape = (max_num_pages, page_size, num_kv_heads, head_dim + 16)
        k_slot = torch.zeros(shape, dtype=torch.uint8, device=device)
        v_slot = torch.zeros_like(k_slot)
        return (k_slot, v_slot), (
            _fp8_pth_carve_sf(k_slot, head_dim),
            _fp8_pth_carve_sf(v_slot, head_dim),
        )

    # append must be fp16/bf16
    slots, sf = make_slots()
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append.float(), v_append, slot_mapping, slots, sf, kv_layout="NHD"
        )
    # slot_mapping must be int32/int64
    slots, sf = make_slots()
    with pytest.raises(ValueError, match="int32 or int64"):
        flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append, v_append, slot_mapping.float(), slots, sf, kv_layout="NHD"
        )
    # cache must be uint8
    k_f = torch.zeros(
        max_num_pages, page_size, num_kv_heads, head_dim + 16, device=device
    )
    v_f = torch.zeros_like(k_f)
    with pytest.raises(ValueError, match="uint8"):
        flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            (k_f, v_f),
            (_fp8_pth_carve_sf(k_f, head_dim), _fp8_pth_carve_sf(v_f, head_dim)),
            kv_layout="NHD",
        )
    # sf must be float32
    slots, sf = make_slots()
    k_sf_bad = torch.zeros(
        max_num_pages, page_size, num_kv_heads, device=device, dtype=torch.float16
    )
    with pytest.raises(ValueError, match="float32"):
        flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append, v_append, slot_mapping, slots, (k_sf_bad, sf[1]), kv_layout="NHD"
        )
    # kv_data_type must be e4m3/e5m2
    slots, sf = make_slots()
    with pytest.raises(ValueError, match="kv_data_type"):
        flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
            k_append,
            v_append,
            slot_mapping,
            slots,
            sf,
            kv_layout="NHD",
            kv_data_type="fp16",
        )


@pytest.mark.parametrize("head_dim", [64, 512])
def test_fp8_pth_quantize_append_paged_kv_cache_with_slot_mapping_cuda_graph_capture(
    head_dim,
):
    device = "cuda:0"
    nnz_kv = 4
    num_kv_heads = 2
    page_size = 1
    max_num_pages = 4
    k_append = torch.randn(
        nnz_kv, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    v_append = torch.randn_like(k_append)
    k_slot = torch.zeros(
        max_num_pages,
        page_size,
        num_kv_heads,
        head_dim + 16,
        dtype=torch.uint8,
        device=device,
    )
    v_slot = torch.zeros_like(k_slot)
    slot_mapping = torch.arange(nnz_kv, dtype=torch.int32, device=device)
    kv_cache_sf = (
        _fp8_pth_carve_sf(k_slot, head_dim),
        _fp8_pth_carve_sf(v_slot, head_dim),
    )

    def run(k, v, k_slot, v_slot, sf):
        flashinfer.fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping(
            k,
            v,
            slot_mapping,
            (k_slot, v_slot),
            sf,
            kv_layout="NHD",
            kv_data_type="e4m3",
        )

    # Warm up, then capture.
    run(k_append, v_append, k_slot, v_slot, kv_cache_sf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(k_append, v_append, k_slot, v_slot, kv_cache_sf)

    # The graph reads the input storage in place: re-randomize it, replay, and
    # compare the result against a fresh eager run (bit-exact: the scale is
    # computed on device and the FP8 conversion is deterministic; head_dim 512
    # uses a two-warp block).
    k_append.normal_()
    v_append.normal_()
    graph.replay()
    torch.cuda.synchronize()

    k_ref_slot = torch.zeros_like(k_slot)
    v_ref_slot = torch.zeros_like(v_slot)
    run(
        k_append,
        v_append,
        k_ref_slot,
        v_ref_slot,
        (
            _fp8_pth_carve_sf(k_ref_slot, head_dim),
            _fp8_pth_carve_sf(v_ref_slot, head_dim),
        ),
    )
    torch.cuda.synchronize()
    assert torch.equal(k_slot, k_ref_slot)
    assert torch.equal(v_slot, v_ref_slot)
