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

import pytest
import torch

import flashinfer
from flashinfer.utils import is_sm90a_supported

pytestmark = pytest.mark.timeout(300)


def _skip_unless_sm90a():
    if not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("SM90A is not supported")


def _make_workspace():
    return torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")


def _make_indptr(lens):
    return torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )


def _make_qkv(nq, nk, h_qo, h_kv, d_qk, d_vo, dtype, seed=42):
    torch.manual_seed(seed)
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        q = (torch.randn((nq, h_qo, d_qk), device="cuda") * 0.5).to(dtype)
        k = (torch.randn((nk, h_kv, d_qk), device="cuda") * 0.5).to(dtype)
        v = (torch.randn((nk, h_kv, d_vo), device="cuda") * 0.5).to(dtype)
        return q, k, v
    q = torch.randn((nq, h_qo, d_qk), device="cuda", dtype=dtype)
    k = torch.randn((nk, h_kv, d_qk), device="cuda", dtype=dtype)
    v = torch.randn((nk, h_kv, d_vo), device="cuda", dtype=dtype)
    return q, k, v


def _unit_scales(h_qo, h_kv):
    return (
        torch.ones((h_qo,), dtype=torch.float32, device="cuda"),
        torch.ones((h_kv,), dtype=torch.float32, device="cuda"),
        torch.ones((h_kv,), dtype=torch.float32, device="cuda"),
    )


def _fill_rows(t, start, end, val):
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        t[start:end] = torch.tensor(val, dtype=t.dtype, device=t.device)
    else:
        t[start:end] = val


def _bitwise_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _run_ragged(
    ws,
    q,
    k,
    v,
    qo_indptr,
    kv_indptr,
    causal,
    *,
    window_left=-1,
    logits_soft_cap=0.0,
    o_dtype=None,
    scales=None,
    kv_layout="NHD",
):
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws, kv_layout, backend="fa3"
    )
    plan_kwargs = {
        "causal": causal,
        "head_dim_vo": v.shape[2],
        "q_data_type": q.dtype,
        "kv_data_type": k.dtype,
        "window_left": window_left,
        "logits_soft_cap": logits_soft_cap,
    }
    if o_dtype is not None:
        plan_kwargs["o_data_type"] = o_dtype
    wrapper.plan(
        qo_indptr, kv_indptr, q.shape[1], k.shape[1], q.shape[2], **plan_kwargs
    )
    return wrapper.run(q, k, v, *scales) if scales is not None else wrapper.run(q, k, v)


def _ref_attention(q, k, v, causal):
    qo_len, num_qo_heads, d_qk = q.shape
    kv_len, num_kv_heads, _ = k.shape
    group_size = num_qo_heads // num_kv_heads
    q_f = q.float().transpose(0, 1)
    k_f = k.float().repeat_interleave(group_size, dim=1).transpose(0, 1)
    v_f = v.float().repeat_interleave(group_size, dim=1).transpose(0, 1)
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * (d_qk**-0.5)
    if causal:
        # FlashInfer uses bottom-right causal alignment: key j <= i + kv_len - qo_len.
        qi_idx = torch.arange(qo_len, device=q.device)[:, None]
        ki_idx = torch.arange(kv_len, device=q.device)[None, :]
        scores = scores.masked_fill(ki_idx > qi_idx + kv_len - qo_len, float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(probs, v_f).transpose(0, 1).to(q.dtype)


@pytest.mark.parametrize(
    "head_dim_qk,head_dim_vo,causal,qo_lens,kv_lens",
    [
        (64, 64, True, (19, 53, 37), (29, 67, 41)),
        (64, 64, False, (19, 53, 37), (29, 67, 41)),
        (128, 128, True, (19, 53, 37), (29, 67, 41)),
        # Single-token kv_len=1 and qo_len > kv_len partial tails.
        (128, 128, True, (1, 16), (1, 32)),
        (128, 128, True, (200, 16), (129, 32)),
        # Multi-Q-tile request mixing interior and partial boundary tiles.
        (128, 128, True, (260, 16), (285, 32)),
        # Empty sequence (kv_len=0) alongside a partial-tail sequence.
        (128, 128, True, (19, 16, 17), (29, 0, 41)),
        # Non-causal d=128 uses CTA_KV=192, so kv_len=128 is a partial tile.
        (128, 128, False, (16, 32, 16), (128, 64, 48)),
        (256, 256, True, (19, 53, 37), (29, 67, 41)),
        (256, 256, False, (19, 53, 37), (29, 67, 41)),
        (192, 128, True, (19, 53, 37), (29, 67, 41)),
        (192, 128, False, (19, 53, 37), (29, 67, 41)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("poison_val", [float("nan"), float("inf"), float("-inf")])
def test_hopper_fa3_ragged_v_tail_16bit(
    head_dim_qk, head_dim_vo, causal, qo_lens, kv_lens, dtype, poison_val
):
    _skip_unless_sm90a()
    ws = _make_workspace()
    qo_indptr, kv_indptr = _make_indptr(qo_lens), _make_indptr(kv_lens)
    q, k, v = _make_qkv(
        int(qo_indptr[-1]), int(kv_indptr[-1]), 8, 4, head_dim_qk, head_dim_vo, dtype
    )

    out_clean = _run_ragged(ws, q, k, v, qo_indptr, kv_indptr, causal)
    r0_q, r0_k = int(qo_indptr[1]), int(kv_indptr[1])
    out_ref = _ref_attention(q[:r0_q], k[:r0_k], v[:r0_k], causal)

    v_poison = v.clone()
    p_start = int(kv_indptr[1])
    p_end = int(kv_indptr[2]) if int(kv_indptr[2]) > p_start else int(kv_indptr[-1])
    _fill_rows(v_poison, p_start, p_end, poison_val)
    out_poison = _run_ragged(ws, q, k, v_poison, qo_indptr, kv_indptr, causal)

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    assert torch.isfinite(out_clean[:r0_q]).all()
    torch.testing.assert_close(out_clean[:r0_q], out_ref, rtol=tol, atol=tol)
    assert _bitwise_equal(out_poison[:r0_q], out_clean[:r0_q])


def test_hopper_fa3_ragged_v_tail_sensitivity_and_strided_nhd():
    _skip_unless_sm90a()
    ws = _make_workspace()
    qo_indptr, kv_indptr = _make_indptr((19, 31)), _make_indptr((29, 45))
    q, k, v = _make_qkv(
        int(qo_indptr[-1]), int(kv_indptr[-1]), 8, 4, 128, 128, torch.bfloat16, seed=7
    )
    r0_q, r0_k = int(qo_indptr[1]), int(kv_indptr[1])

    # Negative control: non-finite last valid row of request 0 must affect request 0.
    v_valid_poison = v.clone()
    _fill_rows(v_valid_poison, r0_k - 1, r0_k, float("nan"))
    out_valid = _run_ragged(ws, q, k, v_valid_poison, qo_indptr, kv_indptr, True)
    assert torch.isnan(out_valid[:r0_q]).any()

    # Non-contiguous strided NHD view backed by [H, N, D] storage.
    k_s = k.transpose(0, 1).contiguous().transpose(0, 1)
    v_s = v.transpose(0, 1).contiguous().transpose(0, 1)
    assert not v_s.is_contiguous()
    out_clean_s = _run_ragged(ws, q, k_s, v_s, qo_indptr, kv_indptr, True)
    v_s_poison = v_s.clone()
    _fill_rows(v_s_poison, r0_k, int(kv_indptr[2]), float("nan"))
    out_poison_s = _run_ragged(ws, q, k_s, v_s_poison, qo_indptr, kv_indptr, True)
    assert torch.isfinite(out_clean_s[:r0_q]).all()
    assert _bitwise_equal(out_poison_s[:r0_q], out_clean_s[:r0_q])


@pytest.mark.parametrize("window_left,logits_soft_cap", [(16, 0.0), (-1, 30.0)])
@pytest.mark.parametrize("poison_target", ["v", "k", "both"])
def test_hopper_fa3_ragged_tail_variants(window_left, logits_soft_cap, poison_target):
    _skip_unless_sm90a()
    ws = _make_workspace()
    qo_indptr, kv_indptr = _make_indptr((19, 53, 37)), _make_indptr((29, 67, 41))
    q, k, v = _make_qkv(
        int(qo_indptr[-1]), int(kv_indptr[-1]), 8, 4, 128, 128, torch.bfloat16, seed=17
    )
    opts = {"window_left": window_left, "logits_soft_cap": logits_soft_cap}
    out_clean = _run_ragged(ws, q, k, v, qo_indptr, kv_indptr, True, **opts)

    k_p, v_p = k.clone(), v.clone()
    r1_s, r1_e = int(kv_indptr[1]), int(kv_indptr[2])
    if poison_target in ("k", "both"):
        _fill_rows(k_p, r1_s, r1_e, float("nan"))
    if poison_target in ("v", "both"):
        _fill_rows(v_p, r1_s, r1_e, float("inf"))
    out_poison = _run_ragged(ws, q, k_p, v_p, qo_indptr, kv_indptr, True, **opts)

    r0_q = int(qo_indptr[1])
    assert torch.isfinite(out_clean[:r0_q]).all()
    assert _bitwise_equal(out_poison[:r0_q], out_clean[:r0_q])


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_hopper_fa3_ragged_v_tail_fp8(head_dim, causal, dtype):
    _skip_unless_sm90a()
    ws = _make_workspace()
    qo_indptr = _make_indptr((19, 53, 37))
    # For FP8 d=128, CTA_KV=192, so 128 is a partial tile too.
    kv_indptr = _make_indptr((128, 67, 41) if head_dim == 128 else (29, 67, 41))
    q, k, v = _make_qkv(
        int(qo_indptr[-1]), int(kv_indptr[-1]), 8, 4, head_dim, head_dim, dtype
    )
    scales = (
        torch.linspace(0.5, 1.2, 8, dtype=torch.float32, device="cuda"),
        torch.linspace(0.6, 1.1, 4, dtype=torch.float32, device="cuda"),
        torch.linspace(0.7, 1.3, 4, dtype=torch.float32, device="cuda"),
    )
    opts = {"o_dtype": torch.bfloat16, "scales": scales}
    out_clean = _run_ragged(ws, q, k, v, qo_indptr, kv_indptr, causal, **opts)

    r0_q, r1_s, r1_e = int(qo_indptr[1]), int(kv_indptr[1]), int(kv_indptr[2])
    assert torch.isfinite(out_clean[:r0_q]).all()
    pvals = (
        [float("nan"), float("inf"), float("-inf")]
        if dtype == torch.float8_e5m2
        else [float("nan")]
    )
    for pval in pvals:
        v_p = v.clone()
        _fill_rows(v_p, r1_s, r1_e, pval)
        out_p = _run_ragged(ws, q, k, v_p, qo_indptr, kv_indptr, causal, **opts)
        assert _bitwise_equal(out_p[:r0_q], out_clean[:r0_q])


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("kv_len0", [1, 191, 193])
def test_hopper_fa3_ragged_v_tail_fp8_last_valid_row_control(dtype, kv_len0):
    _skip_unless_sm90a()
    # Analytical check catching any off-by-one clear that drops row kv_len0 - 1
    # on the FP8 producer-side path (CTA_KV=192 for d=128).
    ws = _make_workspace()
    h_qo, h_kv, head_dim = 8, 4, 128
    qo_indptr = _make_indptr((1, 16))
    kv_indptr = _make_indptr((kv_len0, 32))
    nq, nk = int(qo_indptr[-1]), int(kv_indptr[-1])
    q = torch.zeros((nq, h_qo, head_dim), device="cuda", dtype=dtype)
    k = torch.zeros((nk, h_kv, head_dim), device="cuda", dtype=dtype)
    v = torch.zeros((nk, h_kv, head_dim), device="cuda", dtype=dtype)
    _fill_rows(v, kv_len0 - 1, kv_len0, 16.0)
    _fill_rows(v, kv_len0, nk, float("nan"))
    out = _run_ragged(
        ws,
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        True,
        o_dtype=torch.bfloat16,
        scales=_unit_scales(h_qo, h_kv),
    )
    expected = torch.full_like(out[:1], 16.0 / kv_len0)
    assert torch.isfinite(out[:1]).all()
    torch.testing.assert_close(out[:1], expected, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("poison_target", ["k", "both"])
@pytest.mark.parametrize("window_left", [-1, 16])
def test_hopper_fa3_ragged_v_tail_fp8_extra_variants(poison_target, window_left):
    _skip_unless_sm90a()
    ws = _make_workspace()
    qo_indptr, kv_indptr = _make_indptr((19, 53)), _make_indptr((128, 67))
    dtype = torch.float8_e4m3fn
    q, k, v = _make_qkv(
        int(qo_indptr[-1]), int(kv_indptr[-1]), 8, 4, 128, 128, dtype, seed=99
    )
    opts = {
        "window_left": window_left,
        "o_dtype": torch.bfloat16,
        "scales": _unit_scales(8, 4),
    }
    out_clean = _run_ragged(ws, q, k, v, qo_indptr, kv_indptr, True, **opts)
    k_p, v_p = k.clone(), v.clone()
    r1_s, r1_e = int(kv_indptr[1]), int(kv_indptr[2])
    if poison_target in ("k", "both"):
        _fill_rows(k_p, r1_s, r1_e, float("nan"))
    if poison_target == "both":
        _fill_rows(v_p, r1_s, r1_e, float("nan"))
    out_p = _run_ragged(ws, q, k_p, v_p, qo_indptr, kv_indptr, True, **opts)
    r0_q = int(qo_indptr[1])
    assert torch.isfinite(out_clean[:r0_q]).all()
    assert _bitwise_equal(out_p[:r0_q], out_clean[:r0_q])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_hopper_fa3_ragged_v_tail_persistent_wrap(dtype):
    _skip_unless_sm90a()
    ws = _make_workspace()
    batch_size = 32
    qo_lens = [17 + (i * 13) % 97 for i in range(batch_size)]
    kv_lens = [qo_lens[i] + 11 + (i * 7) % 83 for i in range(batch_size)]
    qo_indptr, kv_indptr = _make_indptr(qo_lens), _make_indptr(kv_lens)
    q, k, v = _make_qkv(
        int(qo_indptr[-1]), int(kv_indptr[-1]), 16, 4, 128, 128, dtype, seed=77
    )
    opts = (
        {"o_dtype": torch.bfloat16, "scales": _unit_scales(16, 4)}
        if dtype == torch.float8_e4m3fn
        else {}
    )
    out_clean = _run_ragged(ws, q, k, v, qo_indptr, kv_indptr, True, **opts)
    v_p = v.clone()
    for i in range(1, batch_size, 2):
        _fill_rows(v_p, int(kv_indptr[i]), int(kv_indptr[i + 1]), float("nan"))
    out_p = _run_ragged(ws, q, k, v_p, qo_indptr, kv_indptr, True, **opts)

    for i in range(0, batch_size, 2):
        s, e = int(qo_indptr[i]), int(qo_indptr[i + 1])
        assert torch.isfinite(out_clean[s:e]).all()
        assert _bitwise_equal(out_p[s:e], out_clean[s:e])


@pytest.mark.parametrize(
    "head_dim,causal,cta_kv,dtype",
    [
        (64, True, 128, torch.bfloat16),
        (128, True, 128, torch.bfloat16),
        (128, False, 192, torch.bfloat16),
        (256, True, 64, torch.bfloat16),
        (128, True, 192, torch.float8_e4m3fn),
    ],
)
def test_hopper_fa3_ragged_v_tail_single_row_boundary(head_dim, causal, cta_kv, dtype):
    _skip_unless_sm90a()
    ws = _make_workspace()
    opts = (
        {"o_dtype": torch.bfloat16, "scales": _unit_scales(8, 4)}
        if dtype == torch.float8_e4m3fn
        else {}
    )
    for kv_len0 in (cta_kv - 1, cta_kv, cta_kv + 1):
        qo_indptr = _make_indptr((16, 16))
        kv_indptr = _make_indptr((kv_len0, cta_kv + 16))
        q, k, v = _make_qkv(
            int(qo_indptr[-1]),
            int(kv_indptr[-1]),
            8,
            4,
            head_dim,
            head_dim,
            dtype,
            seed=101,
        )
        out_clean = _run_ragged(ws, q, k, v, qo_indptr, kv_indptr, causal, **opts)
        assert torch.isfinite(out_clean[:16]).all()

        offsets = [0, 1]
        if kv_len0 % cta_kv != 0:
            offsets.append(cta_kv - (kv_len0 % cta_kv) - 1)
        offsets.append(cta_kv)
        for offset in sorted(set(offsets)):
            v_p = v.clone()
            _fill_rows(v_p, kv_len0 + offset, kv_len0 + offset + 1, float("nan"))
            out_p = _run_ragged(ws, q, k, v_p, qo_indptr, kv_indptr, causal, **opts)
            assert _bitwise_equal(out_p[:16], out_clean[:16]), (
                f"d={head_dim} causal={causal} kv_len0={kv_len0} dtype={dtype} offset={offset}"
            )
