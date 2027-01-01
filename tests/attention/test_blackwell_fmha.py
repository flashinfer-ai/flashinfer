import math

import pytest
import torch
from tests.attention.test_helpers.params import VARLEN_INDPTR_PARAMS

import flashinfer
from flashinfer.utils import is_sm100a_supported, is_sm110a_supported


def attention_ref(
    batch_size,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> torch.Tensor:
    qo_len = q.shape[0] // batch_size
    kv_len = k.shape[0] // batch_size
    num_qo_heads = q.shape[1]
    head_dim_qk = q.shape[2]
    head_dim_vo = v.shape[2]
    if kv_len == 0:
        o_ref = torch.zeros(
            batch_size * qo_len,
            num_qo_heads,
            head_dim_vo,
            dtype=q.dtype,
            device=q.device,
        )
        lse_ref = torch.full(
            (batch_size, qo_len, num_qo_heads),
            float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
        return o_ref, lse_ref

    logits = (
        torch.einsum(
            "bmhd,bnhd->bhmn",
            q.view(batch_size, qo_len, num_qo_heads, head_dim_qk).float(),
            k.view(batch_size, kv_len, num_qo_heads, head_dim_qk).float(),
        )
        * sm_scale
    )

    if causal:
        mask = torch.arange(kv_len - qo_len, kv_len, device=q.device).unsqueeze(
            1
        ) >= torch.arange(0, kv_len, device=q.device).unsqueeze(0)
    else:
        mask = torch.ones(qo_len, kv_len, device=q.device, dtype=torch.bool)

    logits = logits.masked_fill(mask.unsqueeze(0).unsqueeze(0) == 0, float("-inf"))
    lse_ref = torch.logsumexp(logits, -1).transpose(-1, -2)
    p = torch.softmax(logits, dim=-1)
    has_valid_key = mask.any(dim=-1, keepdim=True).unsqueeze(0).unsqueeze(0)
    p = torch.where(has_valid_key, p, torch.zeros_like(p))
    o_ref = (
        torch.einsum(
            "bhmn,bnhd->bmhd",
            p,
            v.view(batch_size, kv_len, num_qo_heads, head_dim_vo).float(),
        )
        .contiguous()
        .view(batch_size * qo_len, num_qo_heads, head_dim_vo)
        .to(q)
    )

    return o_ref, lse_ref * math.log2(math.e)


def attention_varlen_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> torch.Tensor:
    batch_size = qo_indptr.shape[0] - 1
    nnz_qo = qo_indptr[-1].item()
    o = torch.empty(nnz_qo, *q.shape[1:-1], v.shape[-1], device=q.device, dtype=q.dtype)
    lse = torch.empty(nnz_qo, q.shape[1], device=q.device, dtype=torch.float32)

    for i in range(batch_size):
        o_i, lse_i = attention_ref(
            1,
            q[qo_indptr[i] : qo_indptr[i + 1]],
            k[kv_indptr[i] : kv_indptr[i + 1]],
            v[kv_indptr[i] : kv_indptr[i + 1]],
            causal,
            sm_scale,
        )

        lse_i = lse_i.flatten(0, 1)
        o[qo_indptr[i] : qo_indptr[i + 1]] = o_i
        lse[qo_indptr[i] : qo_indptr[i + 1]] = lse_i

    return o, lse


@pytest.mark.parametrize("batch_size", [1, 2, 3, 9, 17])
@pytest.mark.parametrize("qo_len", [1, 17, 177, 377, 977])
@pytest.mark.parametrize("kv_len", [1, 17, 544, 977, 1999])
@pytest.mark.parametrize("num_qo_heads", [32])
@pytest.mark.parametrize("num_kv_heads", [8, 32])
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo,sm_scale",
    [
        (192, 128, 1.0 / math.sqrt(192)),
        (128, 128, 1.0 / math.sqrt(128)),
        (64, 64, 1.0 / math.sqrt(64)),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_blackwell_cutlass_fmha(
    batch_size,
    qo_len,
    kv_len,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    sm_scale,
    causal,
    dtype,
):
    if qo_len > kv_len and causal:
        pytest.skip("qo_len > kv_len and causal is not supported")

    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")
    torch.manual_seed(42)
    q = torch.randn(
        batch_size * qo_len, num_qo_heads, head_dim_qk, dtype=dtype, device="cuda"
    )
    qo_indptr = (
        torch.arange(0, batch_size + 1, device="cuda", dtype=torch.int32) * qo_len
    )
    k = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim_qk, dtype=dtype, device="cuda"
    )
    v = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim_vo, dtype=dtype, device="cuda"
    )
    kv_indptr = (
        torch.arange(0, batch_size + 1, device="cuda", dtype=torch.int32) * kv_len
    )

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        sm_scale=sm_scale,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o, lse = wrapper.run(q, k, v, return_lse=True)

    gqa_group_ratio = num_qo_heads // num_kv_heads
    k_repeated = torch.repeat_interleave(k, gqa_group_ratio, dim=1)
    v_repeated = torch.repeat_interleave(v, gqa_group_ratio, dim=1)
    o_ref, lse_ref = attention_ref(
        batch_size, q, k_repeated, v_repeated, causal, sm_scale
    )

    lse_ref = lse_ref.flatten(0, 1)
    if dtype == torch.half:
        torch.testing.assert_close(o, o_ref, rtol=1e-3, atol=1e-3)
    else:
        torch.testing.assert_close(o, o_ref, rtol=1e-2, atol=1e-2)

    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("indptr", VARLEN_INDPTR_PARAMS)
@pytest.mark.parametrize("num_qo_heads", [32])
@pytest.mark.parametrize("num_kv_heads", [8, 32])
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo,sm_scale",
    [
        (192, 128, 1.0 / math.sqrt(192)),
        (128, 128, 1.0 / math.sqrt(128)),
        (64, 64, 1.0 / math.sqrt(64)),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_blackwell_cutlass_varlen(
    indptr,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    sm_scale,
    causal,
    dtype,
):
    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")
    torch.manual_seed(42)
    qkv = torch.randn(
        indptr[-1],
        (
            num_qo_heads * head_dim_qk
            + num_kv_heads * head_dim_qk
            + num_kv_heads * head_dim_vo
        ),
        dtype=dtype,
        device="cuda",
    )
    q = qkv[:, : num_qo_heads * head_dim_qk].view(indptr[-1], num_qo_heads, head_dim_qk)
    k = qkv[
        :,
        num_qo_heads * head_dim_qk : num_qo_heads * head_dim_qk
        + num_kv_heads * head_dim_qk,
    ].view(indptr[-1], num_kv_heads, head_dim_qk)
    v = qkv[:, num_qo_heads * head_dim_qk + num_kv_heads * head_dim_qk :].view(
        indptr[-1], num_kv_heads, head_dim_vo
    )
    qo_indptr = torch.tensor(indptr, device="cuda", dtype=torch.int32)
    kv_indptr = qo_indptr

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        sm_scale=sm_scale,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o, lse = wrapper.run(q, k, v, return_lse=True)

    gqa_group_ratio = num_qo_heads // num_kv_heads
    k_repeated = torch.repeat_interleave(k, gqa_group_ratio, dim=1)
    v_repeated = torch.repeat_interleave(v, gqa_group_ratio, dim=1)

    o_ref, lse_ref = attention_varlen_ref(
        q, k_repeated, v_repeated, qo_indptr, kv_indptr, causal, sm_scale
    )

    if dtype == torch.half:
        torch.testing.assert_close(o, o_ref, rtol=1e-3, atol=1e-3)
    else:
        torch.testing.assert_close(o, o_ref, rtol=1e-2, atol=1e-2)

    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("qo_indptr_list", [[0, 10, 20, 30, 40, 50, 60, 100]])
@pytest.mark.parametrize("kv_indptr_list", [[0, 50, 50, 50, 50, 50, 50, 50]])
@pytest.mark.parametrize("num_qo_heads", [32])
@pytest.mark.parametrize("num_kv_heads", [8, 32])
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo,sm_scale",
    [
        (192, 128, 1.0 / math.sqrt(192)),
        (128, 128, 1.0 / math.sqrt(128)),
        (64, 64, 1.0 / math.sqrt(64)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
def test_blackwell_cutlass_qo_kv_varlen(
    qo_indptr_list,
    kv_indptr_list,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    sm_scale,
    dtype,
):
    causal = False
    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")
    torch.manual_seed(42)
    q = torch.randn(
        qo_indptr_list[-1],
        num_qo_heads,
        head_dim_qk,
        dtype=dtype,
        device="cuda",
    )
    k = torch.randn(
        kv_indptr_list[-1],
        num_kv_heads,
        head_dim_qk,
        dtype=dtype,
        device="cuda",
    )
    v = torch.randn(
        kv_indptr_list[-1],
        num_kv_heads,
        head_dim_vo,
        dtype=dtype,
        device="cuda",
    )

    qo_indptr = torch.tensor(qo_indptr_list, device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor(kv_indptr_list, device="cuda", dtype=torch.int32)

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        sm_scale=sm_scale,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o, lse = wrapper.run(q, k, v, return_lse=True)

    gqa_group_ratio = num_qo_heads // num_kv_heads
    k_repeated = torch.repeat_interleave(k, gqa_group_ratio, dim=1)
    v_repeated = torch.repeat_interleave(v, gqa_group_ratio, dim=1)

    o_ref, lse_ref = attention_varlen_ref(
        q, k_repeated, v_repeated, qo_indptr, kv_indptr, causal, sm_scale
    )

    if dtype == torch.half:
        torch.testing.assert_close(o[10:60], o_ref[10:60], rtol=1e-3, atol=1e-3)
    else:
        torch.testing.assert_close(o[10:60], o_ref[10:60], rtol=1e-2, atol=1e-2)

    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 2, 9, 12])
@pytest.mark.parametrize("qo_len", [177, 377])
@pytest.mark.parametrize("kv_len", [544, 977])
@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads",
    [
        (128, 128),  # DeepSeek-R1 MHA (Multi-head Attention for Prefill)
    ],
)
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo,sm_scale",
    [
        (
            192,
            128,
            1.0 / math.sqrt(192),
        ),  # DeepSeek-R1: qk_nope(128) + qk_rope(64) = 192, v=128
    ],
)
@pytest.mark.parametrize("causal", [False, True])
def test_blackwell_cutlass_fmha_fp8(
    batch_size,
    qo_len,
    kv_len,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    sm_scale,
    causal,
):
    if qo_len > kv_len and causal:
        pytest.skip("qo_len > kv_len and causal is not supported")

    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")

    torch.manual_seed(42)
    dtype_in = torch.float8_e4m3fn
    dtype_out = torch.bfloat16

    # Create FP8 tensors by generating half precision then converting
    q = torch.randn(
        batch_size * qo_len, num_qo_heads, head_dim_qk, dtype=torch.half, device="cuda"
    ).to(dtype_in)
    qo_indptr = (
        torch.arange(0, batch_size + 1, device="cuda", dtype=torch.int32) * qo_len
    )
    k = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim_qk, dtype=torch.half, device="cuda"
    ).to(dtype_in)
    v = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim_vo, dtype=torch.half, device="cuda"
    ).to(dtype_in)
    kv_indptr = (
        torch.arange(0, batch_size + 1, device="cuda", dtype=torch.int32) * kv_len
    )

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        sm_scale=sm_scale,
        q_data_type=dtype_in,
        kv_data_type=dtype_in,
        o_data_type=dtype_out,
    )
    o, lse = wrapper.run(q, k, v, return_lse=True)

    # Verify output is bfloat16
    assert o.dtype == dtype_out, f"Expected output dtype {dtype_out}, got {o.dtype}"

    gqa_group_ratio = num_qo_heads // num_kv_heads
    k_repeated = torch.repeat_interleave(k, gqa_group_ratio, dim=1)
    v_repeated = torch.repeat_interleave(v, gqa_group_ratio, dim=1)

    # Reference implementation with FP8 inputs, upcast to float32, output as bfloat16
    qo_len_ref = q.shape[0] // batch_size
    kv_len_ref = k_repeated.shape[0] // batch_size
    num_qo_heads_ref = q.shape[1]
    head_dim_qk_ref = q.shape[2]
    head_dim_vo_ref = v_repeated.shape[2]

    logits = (
        torch.einsum(
            "bmhd,bnhd->bhmn",
            q.view(batch_size, qo_len_ref, num_qo_heads_ref, head_dim_qk_ref).float(),
            k_repeated.view(
                batch_size, kv_len_ref, num_qo_heads_ref, head_dim_qk_ref
            ).float(),
        )
        * sm_scale
    )

    if causal:
        mask = torch.arange(
            kv_len_ref - qo_len_ref, kv_len_ref, device=q.device
        ).unsqueeze(1) >= torch.arange(0, kv_len_ref, device=q.device).unsqueeze(0)
    else:
        mask = torch.ones(qo_len_ref, kv_len_ref, device=q.device)

    logits = logits.masked_fill(mask.unsqueeze(0).unsqueeze(0) == 0, float("-inf"))
    lse_ref = torch.logsumexp(logits, -1).transpose(-1, -2)
    p = torch.softmax(logits, dim=-1)
    o_ref = (
        torch.einsum(
            "bhmn,bnhd->bmhd",
            p,
            v_repeated.view(
                batch_size, kv_len_ref, num_qo_heads_ref, head_dim_vo_ref
            ).float(),
        )
        .contiguous()
        .view(batch_size * qo_len_ref, num_qo_heads_ref, head_dim_vo_ref)
        .to(dtype_out)  # Convert to bfloat16 for FP8 output
    )
    lse_ref = (lse_ref * math.log2(math.e)).flatten(0, 1)

    # FP8 has lower precision, use relaxed tolerances
    torch.testing.assert_close(o, o_ref, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


def _assert_attention_with_empty_rows(o, lse, o_ref, lse_ref, rtol, atol):
    assert not torch.isnan(o).any(), "Output contains NaN"
    empty_mask = torch.isneginf(lse_ref)
    if empty_mask.any():
        assert (o[empty_mask] == 0).all(), "Fully-masked rows must output exact zero"
        assert torch.isneginf(lse[empty_mask]).all(), (
            "Fully-masked rows must output -inf LSE"
        )
    valid_mask = ~empty_mask
    if valid_mask.any():
        torch.testing.assert_close(
            o[valid_mask], o_ref[valid_mask], rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            lse[valid_mask], lse_ref[valid_mask], rtol=1e-3, atol=1e-3
        )


@pytest.mark.parametrize(
    "qo_len,kv_len",
    [
        (300, 128),  # mixed tile: rows 0..171 fully masked, rows 172..299 valid
        (384, 128),  # tile 0 has trip_count == 0
        (512, 128),  # tile 0 has trip_count == -1
        (768, 128),  # multiple empty tiles (trip_count <= 0) + valid tile
    ],
)
@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads",
    [
        (1, 1),  # forces an all-empty CTA via plan_kernel
        (32, 8),
    ],
)
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo",
    [
        (128, 128),
        (64, 64),
        (192, 128),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half])
def test_blackwell_cutlass_causal_qo_gt_kv(
    qo_len,
    kv_len,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    dtype,
):
    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")

    torch.manual_seed(42)
    sm_scale = 1.0 / math.sqrt(head_dim_qk)
    q = torch.randn(qo_len, num_qo_heads, head_dim_qk, dtype=dtype, device="cuda")
    k = torch.randn(kv_len, num_kv_heads, head_dim_qk, dtype=dtype, device="cuda")
    v = torch.randn(kv_len, num_kv_heads, head_dim_vo, dtype=dtype, device="cuda")
    qo_indptr = torch.tensor([0, qo_len], device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor([0, kv_len], device="cuda", dtype=torch.int32)

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        causal=True,
        sm_scale=sm_scale,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    # Pre-fill with a non-zero sentinel to verify empty/masked rows are overwritten with 0 and -inf.
    out = torch.full(
        (qo_len, num_qo_heads, head_dim_vo), 1.25, dtype=dtype, device="cuda"
    )
    lse = torch.full((qo_len, num_qo_heads), 1.25, dtype=torch.float32, device="cuda")
    o, lse = wrapper.run(q, k, v, out=out, lse=lse, return_lse=True)

    gqa_group_ratio = num_qo_heads // num_kv_heads
    o_ref, lse_ref = attention_ref(
        1,
        q,
        torch.repeat_interleave(k, gqa_group_ratio, dim=1),
        torch.repeat_interleave(v, gqa_group_ratio, dim=1),
        causal=True,
        sm_scale=sm_scale,
    )
    lse_ref = lse_ref.flatten(0, 1)

    rtol, atol = (1e-3, 1e-3) if dtype == torch.half else (1e-2, 1e-2)
    _assert_attention_with_empty_rows(o, lse, o_ref, lse_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo",
    [
        (128, 128),
        (64, 64),
        (192, 128),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half])
def test_blackwell_cutlass_empty_before_valid_varlen(
    causal,
    head_dim_qk,
    head_dim_vo,
    dtype,
):
    """Stress [empty, valid], [empty, empty, valid], and [valid, empty, valid] on the same CTA."""
    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")

    torch.manual_seed(42)
    qo_lens = [128, 256, 128, 128, 256, 512, 384, 300, 256, 128, 128, 256]
    kv_lens = [0, 256, 0, 0, 256, 128, 128, 128, 256, 0, 0, 512]
    num_qo_heads, num_kv_heads = 32, 8
    sm_scale = 1.0 / math.sqrt(head_dim_qk)

    qo_indptr_list = [0]
    for length in qo_lens:
        qo_indptr_list.append(qo_indptr_list[-1] + length)
    kv_indptr_list = [0]
    for length in kv_lens:
        kv_indptr_list.append(kv_indptr_list[-1] + length)

    total_qo = qo_indptr_list[-1]
    total_kv = kv_indptr_list[-1]
    q = torch.randn(total_qo, num_qo_heads, head_dim_qk, dtype=dtype, device="cuda")
    k = torch.randn(total_kv, num_kv_heads, head_dim_qk, dtype=dtype, device="cuda")
    v = torch.randn(total_kv, num_kv_heads, head_dim_vo, dtype=dtype, device="cuda")
    qo_indptr = torch.tensor(qo_indptr_list, device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor(kv_indptr_list, device="cuda", dtype=torch.int32)

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        sm_scale=sm_scale,
        q_data_type=dtype,
        kv_data_type=dtype,
    )

    gqa_group_ratio = num_qo_heads // num_kv_heads
    o_ref, lse_ref = attention_varlen_ref(
        q,
        torch.repeat_interleave(k, gqa_group_ratio, dim=1),
        torch.repeat_interleave(v, gqa_group_ratio, dim=1),
        qo_indptr,
        kv_indptr,
        causal=causal,
        sm_scale=sm_scale,
    )

    rtol, atol = (1e-3, 1e-3) if dtype == torch.half else (1e-2, 1e-2)
    for _ in range(5):
        out = torch.full(
            (total_qo, num_qo_heads, head_dim_vo), 1.25, dtype=dtype, device="cuda"
        )
        lse = torch.full(
            (total_qo, num_qo_heads), 1.25, dtype=torch.float32, device="cuda"
        )
        o, lse = wrapper.run(q, k, v, out=out, lse=lse, return_lse=True)
        _assert_attention_with_empty_rows(o, lse, o_ref, lse_ref, rtol=rtol, atol=atol)


def test_blackwell_cutlass_fmha_fp8_causal_empty_and_overlong_qo():
    if not is_sm100a_supported(torch.device("cuda")) and not is_sm110a_supported(
        torch.device("cuda")
    ):
        pytest.skip("only SM100A and SM110A are supported on this device")

    torch.manual_seed(42)
    qo_lens = [128, 512, 384, 300, 256]
    kv_lens = [0, 128, 128, 128, 256]
    num_qo_heads, num_kv_heads = 16, 16
    head_dim_qk, head_dim_vo = 192, 128
    sm_scale = 1.0 / math.sqrt(head_dim_qk)
    dtype_in = torch.float8_e4m3fn
    dtype_out = torch.bfloat16

    qo_indptr_list = [0]
    for length in qo_lens:
        qo_indptr_list.append(qo_indptr_list[-1] + length)
    kv_indptr_list = [0]
    for length in kv_lens:
        kv_indptr_list.append(kv_indptr_list[-1] + length)

    total_qo = qo_indptr_list[-1]
    total_kv = kv_indptr_list[-1]
    q = torch.randn(
        total_qo, num_qo_heads, head_dim_qk, dtype=torch.half, device="cuda"
    ).to(dtype_in)
    k = torch.randn(
        total_kv, num_kv_heads, head_dim_qk, dtype=torch.half, device="cuda"
    ).to(dtype_in)
    v = torch.randn(
        total_kv, num_kv_heads, head_dim_vo, dtype=torch.half, device="cuda"
    ).to(dtype_in)
    qo_indptr = torch.tensor(qo_indptr_list, device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor(kv_indptr_list, device="cuda", dtype=torch.int32)

    wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.uint8),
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
        causal=True,
        sm_scale=sm_scale,
        q_data_type=dtype_in,
        kv_data_type=dtype_in,
        o_data_type=dtype_out,
    )
    out = torch.full(
        (total_qo, num_qo_heads, head_dim_vo), 1.25, dtype=dtype_out, device="cuda"
    )
    lse = torch.full((total_qo, num_qo_heads), 1.25, dtype=torch.float32, device="cuda")
    o, lse = wrapper.run(q, k, v, out=out, lse=lse, return_lse=True)

    o_ref, lse_ref = attention_varlen_ref(
        q.to(dtype_out),
        k.to(dtype_out),
        v.to(dtype_out),
        qo_indptr,
        kv_indptr,
        causal=True,
        sm_scale=sm_scale,
    )
    _assert_attention_with_empty_rows(o, lse, o_ref, lse_ref, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    test_blackwell_cutlass_fmha_fp8(
        batch_size=9,
        qo_len=377,
        kv_len=977,
        num_qo_heads=1,
        num_kv_heads=1,
        head_dim_qk=192,
        head_dim_vo=128,
        sm_scale=1,
        causal=False,
    )
    # test_blackwell_cutlass_fmha(
    #     9,
    #     377,
    #     977,
    #     1,
    #     1,
    #     192,
    #     128,
    #     1,
    #     False,
    #     torch.bfloat16,
    # )

    # test_blackwell_cutlass_varlen(
    #     [0, 1274, 2568, 3915, 5194, 6498, 7839, 8192],
    #     32,
    #     4,
    #     128,
    #     128,
    #     1,
    #     True,
    #     torch.bfloat16,
    # )

    # test_blackwell_cutlass_qo_kv_varlen(
    #     [0, 10, 20, 30, 40, 50, 60, 100],
    #     [0, 50, 50, 50, 50, 50, 50, 50],
    #     32,
    #     8,
    #     128,
    #     128,
    #     1,
    #     torch.bfloat16,
    # )
