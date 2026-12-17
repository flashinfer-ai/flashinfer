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

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import flashinfer
import flashinfer.prefill as prefill_mod
from flashinfer.prefill import (
    MaskMode,
    TensorLayout,
    _get_cache_alibi_slopes_buf,
    _normalize_fa3_fp8_scale,
    get_batch_prefill_module,
)
from flashinfer.utils import is_sm90a_supported


def _skip_if_not_sm90a() -> None:
    if not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("SM90A (Hopper FA3) is required")


def _ref_ragged_attention_fp32(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    causal: bool = True,
    sm_scale: float | None = None,
    return_lse: bool = False,
):
    """Independent FP32 dequantized ragged GQA reference."""
    num_qo_heads = q_fp8.shape[1]
    num_kv_heads = k_fp8.shape[1]
    head_dim_qk = q_fp8.shape[2]
    head_dim_vo = v_fp8.shape[-1]
    group = num_qo_heads // num_kv_heads
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim_qk)

    def _to_head_vec(scale, num_heads: int) -> torch.Tensor:
        if scale is None:
            return torch.ones(num_heads, dtype=torch.float32, device=q_fp8.device)
        if isinstance(scale, torch.Tensor):
            t = scale.to(device=q_fp8.device, dtype=torch.float32)
            if t.numel() == 1:
                return t.reshape(1).expand(num_heads)
            return t.reshape(num_heads)
        return torch.full(
            (num_heads,), float(scale), dtype=torch.float32, device=q_fp8.device
        )

    sq = _to_head_vec(q_scale, num_qo_heads)
    sk = _to_head_vec(k_scale, num_kv_heads)
    sv = _to_head_vec(v_scale, num_kv_heads)

    q_f = q_fp8.float() * sq.view(1, num_qo_heads, 1)
    k_f = k_fp8.float() * sk.view(1, num_kv_heads, 1)
    v_f = v_fp8.float() * sv.view(1, num_kv_heads, 1)

    qo_cpu = qo_indptr.cpu().tolist()
    kv_cpu = kv_indptr.cpu().tolist()
    out = torch.empty(
        (q_fp8.shape[0], num_qo_heads, head_dim_vo),
        dtype=torch.float32,
        device=q_fp8.device,
    )
    lse = torch.empty(
        (q_fp8.shape[0], num_qo_heads),
        dtype=torch.float32,
        device=q_fp8.device,
    )

    for b in range(len(qo_cpu) - 1):
        qs, qe = qo_cpu[b], qo_cpu[b + 1]
        ks, ke = kv_cpu[b], kv_cpu[b + 1]
        ql, kl = qe - qs, ke - ks
        if causal and ql > kl:
            raise ValueError("reference requires q_len <= kv_len")
        qb = q_f[qs:qe].permute(1, 0, 2)
        kb = k_f[ks:ke].permute(1, 0, 2).repeat_interleave(group, dim=0)
        vb = v_f[ks:ke].permute(1, 0, 2).repeat_interleave(group, dim=0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * sm_scale
        if causal:
            q_idx = torch.arange(ql, device=q_fp8.device)[:, None]
            k_idx = torch.arange(kl, device=q_fp8.device)[None, :]
            mask = k_idx > (q_idx + kl - ql)
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        lse[qs:qe] = torch.logsumexp(scores, dim=-1).T / math.log(2)
        probs = torch.softmax(scores, dim=-1)
        out[qs:qe] = torch.matmul(probs, vb).permute(1, 0, 2)
    if return_lse:
        return out, lse
    return out


def _make_nonuniform_fp8_inputs(
    device: str,
    qo_lens: list[int],
    kv_lens: list[int],
    num_qo_heads: int = 8,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    seed: int = 1234,
    amp_qk: float = 0.8,
    amp_v: float = 0.9,
):
    """Build non-uniform FP8 inputs so softmax cannot mask a dropped scale."""
    gen = torch.Generator(device=device).manual_seed(seed)
    qo_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(qo_lens), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    kv_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(kv_lens), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    nq, nk = sum(qo_lens), sum(kv_lens)
    q = (
        torch.randn((nq, num_qo_heads, head_dim), generator=gen, device=device) * amp_qk
    ).to(torch.float8_e4m3fn)
    k = (
        torch.randn((nk, num_kv_heads, head_dim), generator=gen, device=device) * amp_qk
    ).to(torch.float8_e4m3fn)
    v = (
        torch.randn((nk, num_kv_heads, head_dim), generator=gen, device=device) * amp_v
        + 0.25
    ).to(torch.float8_e4m3fn)
    return q, k, v, qo_indptr, kv_indptr


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "scale_case",
    [
        "none_scales",
        "scalar_floats",
        "per_head_fp32_gpu",
        "per_head_q_only",
        "per_head_k_only",
        "per_head_v_only",
        "per_head_noncontig_bf16",
        "tensor_1elem_cuda_0d",
        "tensor_1elem_cuda_1d",
        "tensor_1elem_cpu_0d",
        "tensor_1elem_cpu_1d",
        "legacy_positional_args",
    ],
)
def test_fa3_fp8_ragged_prefill_scales(causal: bool, scale_case: str):
    _skip_if_not_sm90a()
    device = "cuda"
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    q, k, v, qo_indptr, kv_indptr = _make_nonuniform_fp8_inputs(
        device, [19, 53, 37], [29, 67, 41], num_qo_heads, num_kv_heads, head_dim
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="auto")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=causal,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    assert wrapper._backend == "fa3"

    sq_vec = torch.linspace(0.5, 2.25, num_qo_heads, dtype=torch.float32, device=device)
    sk_vec = torch.linspace(0.6, 1.8, num_kv_heads, dtype=torch.float32, device=device)
    sv_vec = torch.linspace(0.7, 2.4, num_kv_heads, dtype=torch.float32, device=device)
    sq_strided = sq_vec.bfloat16().repeat_interleave(2)[::2]
    sk_strided = sk_vec.half().repeat_interleave(2)[::2]
    sv_strided = sv_vec.repeat_interleave(2)[::2]
    assert not sq_strided.is_contiguous() and not sk_strided.is_contiguous()
    assert not sv_strided.is_contiguous()

    cases = {
        "none_scales": (None, None, None, False),
        "scalar_floats": (1.5, 0.75, 2.0, False),
        "per_head_fp32_gpu": (sq_vec, sk_vec, sv_vec, False),
        "per_head_q_only": (sq_vec, None, None, False),
        "per_head_k_only": (None, sk_vec, None, False),
        "per_head_v_only": (None, None, sv_vec, False),
        "per_head_noncontig_bf16": (sq_strided, sk_strided, sv_strided, False),
        "tensor_1elem_cuda_0d": (
            torch.tensor(2.0, device=device),
            torch.tensor(0.8, device=device),
            torch.tensor(1.5, device=device),
            False,
        ),
        "tensor_1elem_cuda_1d": (
            torch.tensor([1.75], device=device),
            torch.tensor([0.9], device=device),
            torch.tensor([1.25], device=device),
            False,
        ),
        "tensor_1elem_cpu_0d": (
            torch.tensor(1.5),
            torch.tensor(0.8),
            torch.tensor(1.2),
            False,
        ),
        "tensor_1elem_cpu_1d": (torch.tensor([1.5]), None, None, False),
        "legacy_positional_args": (sq_vec, sk_vec, sv_vec, True),
    }
    qs, ks, vs, use_pos = cases[scale_case]

    if use_pos:
        out = wrapper.run(q, k, v, qs, ks, vs)
    else:
        out = wrapper.run(q, k, v, q_scale=qs, k_scale=ks, v_scale=vs)

    ref = _ref_ragged_attention_fp32(
        q, k, v, qo_indptr, kv_indptr, qs, ks, vs, causal=causal
    )
    diff = (out.float() - ref).abs()
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
    )
    assert torch.isfinite(out).all()
    assert cos_sim > 0.995
    assert float(diff.mean().item()) < 0.05
    assert float(diff.max().item()) < 0.25


@pytest.mark.parametrize(
    "q_scale,k_scale,v_scale",
    [
        (2.0, 1.0, 1.0),
        (1.0, 0.5, 1.0),
        (1.0, 1.0, 1.5),
    ],
)
def test_fa3_fp8_ragged_prefill_per_scale_perturbation(
    q_scale: float, k_scale: float, v_scale: float
):
    """Verify each individual scale reaches the FA3 kernel and changes output."""
    _skip_if_not_sm90a()
    device = "cuda"
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    q, k, v, qo_indptr, kv_indptr = _make_nonuniform_fp8_inputs(
        device,
        [19, 53, 37],
        [29, 67, 41],
        num_qo_heads,
        num_kv_heads,
        head_dim,
        seed=2026,
        amp_qk=1.3,
        amp_v=1.3,
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa3")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    assert wrapper._backend == "fa3"

    out_unit, lse_unit = wrapper.run(
        q, k, v, q_scale=1.0, k_scale=1.0, v_scale=1.0, return_lse=True
    )
    out_pert, lse_pert = wrapper.run(
        q, k, v, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, return_lse=True
    )
    ref_pert, ref_lse = _ref_ragged_attention_fp32(
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        q_scale,
        k_scale,
        v_scale,
        causal=True,
        return_lse=True,
    )

    kernel_delta = float((out_pert.float() - out_unit.float()).abs().max().item())
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            out_pert.float().flatten(), ref_pert.flatten(), dim=0
        ).item()
    )
    assert torch.isfinite(out_pert).all()
    assert kernel_delta > 0.5
    assert (out_pert.float() - ref_pert).abs().mean().item() < 0.05
    assert cos_sim > 0.995
    assert (lse_pert - ref_lse).abs().mean().item() < 0.1
    if q_scale == 1.0 and k_scale == 1.0 and v_scale == 1.5:
        torch.testing.assert_close(
            out_pert.float(), 1.5 * out_unit.float(), rtol=0.02, atol=0.02
        )
        torch.testing.assert_close(lse_pert, lse_unit, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "sq,sk,sv",
    [
        (2.0, None, None),
        (None, 0.5, None),
        (None, None, 1.5),
        (2.0, 0.75, 1.5),
    ],
)
def test_fa3_fp8_ragged_run_direct_float_scales(sq, sk, sv):
    """Compare the direct and wrapper paths for independent scalar inputs."""
    _skip_if_not_sm90a()
    device = "cuda"
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    q, k, v, qo_indptr, kv_indptr = _make_nonuniform_fp8_inputs(
        device,
        [19, 53, 37],
        [29, 67, 41],
        num_qo_heads,
        num_kv_heads,
        head_dim,
        seed=2026,
        amp_qk=1.3,
        amp_v=1.3,
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa3")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    assert wrapper._backend == "fa3"

    out_unit = wrapper.run(q, k, v, q_scale=1.0, k_scale=1.0, v_scale=1.0)
    out_wrapper = wrapper.run(q, k, v, q_scale=sq, k_scale=sk, v_scale=sv)

    out_direct = torch.empty(
        (q.shape[0], num_qo_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    wrapper._cached_module.ragged_run(
        wrapper._float_workspace_buffer,
        wrapper._int_workspace_buffer,
        wrapper._plan_info,
        q,
        k,
        v,
        wrapper._qo_indptr_buf,
        wrapper._kv_indptr_buf,
        out_direct,
        None,
        MaskMode.CAUSAL.value,
        TensorLayout.NHD.value,
        -1,
        False,
        wrapper._custom_mask_buf,
        wrapper._mask_indptr_buf,
        _get_cache_alibi_slopes_buf(num_qo_heads, wrapper.device),
        wrapper._prefix_len_ptr,
        wrapper._token_pos_in_items_ptr,
        wrapper._max_item_len_ptr,
        0.0,
        1.0 / math.sqrt(head_dim),
        1.0,
        1e4,
        wrapper._token_pos_in_items_len,
        None,
        None,
        scale_q=sq,
        scale_k=sk,
        scale_v=sv,
    )
    ref_direct = _ref_ragged_attention_fp32(
        q, k, v, qo_indptr, kv_indptr, sq, sk, sv, causal=True
    )
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            out_direct.float().flatten(), ref_direct.flatten(), dim=0
        ).item()
    )
    assert torch.isfinite(out_direct).all()
    assert float((out_direct.float() - out_unit.float()).abs().max().item()) > 0.5
    torch.testing.assert_close(out_direct, out_wrapper, atol=0, rtol=0)
    assert (out_direct.float() - ref_direct).abs().mean().item() < 0.05
    assert cos_sim > 0.995


def test_fa3_fp8_ragged_prefill_scale_validation():
    _skip_if_not_sm90a()
    device = "cuda"
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    q, k, v, qo_indptr, kv_indptr = _make_nonuniform_fp8_inputs(
        device, [19, 53], [29, 67], num_qo_heads, num_kv_heads, head_dim
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa3")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )

    sq_vec = torch.ones(num_qo_heads, dtype=torch.float32, device=device)
    sk_vec = torch.ones(num_kv_heads, dtype=torch.float32, device=device)
    sv_vec = torch.ones(num_kv_heads, dtype=torch.float32, device=device)

    with pytest.raises(TypeError, match="not bool"):
        wrapper.run(q, k, v, q_scale=True)
    with pytest.raises(TypeError, match="q_scale must not be a bool tensor"):
        wrapper.run(q, k, v, q_scale=torch.tensor(True, device=device))
    with pytest.raises(TypeError, match="k_scale must not be a bool tensor"):
        wrapper.run(
            q, k, v, k_scale=torch.ones(num_kv_heads, dtype=torch.bool, device=device)
        )
    with pytest.raises(TypeError, match="None, a real number or a tensor"):
        wrapper.run(q, k, v, q_scale="2.5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite and positive"):
        wrapper.run(q, k, v, q_scale=0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        wrapper.run(q, k, v, q_scale=-1.0)
    with pytest.raises(ValueError, match="finite and positive"):
        wrapper.run(q, k, v, k_scale=float("nan"))
    with pytest.raises(ValueError, match="must be finite"):
        wrapper.run(q, k, v, v_scale=float("inf"))
    with pytest.raises(TypeError, match="dense real tensor"):
        wrapper.run(
            q,
            k,
            v,
            q_scale=torch.ones(num_qo_heads, dtype=torch.complex64, device=device),
        )
    with pytest.raises(ValueError, match="does not support kv_cache_sf"):
        wrapper.run(
            q,
            k,
            v,
            q_scale=2.0,
            k_scale=3.0,
            v_scale=4.0,
            kv_cache_sf=(torch.ones(1, device=device), torch.ones(1, device=device)),
        )
    with pytest.raises(ValueError, match="Duplicate FP8 scale argument for 'q_scale'"):
        wrapper.run(q, k, v, sq_vec, q_scale=1.5)
    with pytest.raises(ValueError, match="Duplicate FP8 scale argument for 'k_scale'"):
        wrapper.run(q, k, v, None, sk_vec, k_scale=1.5)
    with pytest.raises(ValueError, match="Duplicate FP8 scale argument for 'v_scale'"):
        wrapper.run(q, k, v, None, None, sv_vec, v_scale=2.0)
    with pytest.raises(ValueError, match="length 8"):
        wrapper.run(q, k, v, q_scale=torch.ones(3, device=device))
    with pytest.raises(ValueError, match="length 8"):
        wrapper.run(q, k, v, q_scale=torch.empty(0, device=device))
    with pytest.raises(ValueError, match="length 4"):
        wrapper.run(q, k, v, k_scale=torch.ones((2, 2), device=device))
    with pytest.raises(ValueError, match="at most 3 positional"):
        wrapper.run(q, k, v, sq_vec, sk_vec, sv_vec, sq_vec)

    out_buf = torch.empty(
        (q.shape[0], num_qo_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    with pytest.raises(NotImplementedError, match="requires NHD"):
        wrapper._cached_module.ragged_run(
            wrapper._float_workspace_buffer,
            wrapper._int_workspace_buffer,
            wrapper._plan_info,
            q,
            k.transpose(0, 1).contiguous(),
            v.transpose(0, 1).contiguous(),
            wrapper._qo_indptr_buf,
            wrapper._kv_indptr_buf,
            out_buf,
            None,
            MaskMode.CAUSAL.value,
            TensorLayout.HND.value,
            -1,
            False,
            wrapper._custom_mask_buf,
            wrapper._mask_indptr_buf,
            _get_cache_alibi_slopes_buf(num_qo_heads, wrapper.device),
            wrapper._prefix_len_ptr,
            wrapper._token_pos_in_items_ptr,
            wrapper._max_item_len_ptr,
            0.0,
            1.0 / math.sqrt(head_dim),
            1.0,
            1e4,
            wrapper._token_pos_in_items_len,
            None,
            None,
        )


def test_fa3_fp8_ragged_prefill_bf16_control():
    _skip_if_not_sm90a()
    device = "cuda"
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    qo_indptr = torch.tensor([0, 19, 72], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 29, 96], dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(42)
    q = torch.randn(
        (72, num_qo_heads, head_dim),
        generator=gen,
        device=device,
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        (96, num_kv_heads, head_dim),
        generator=gen,
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn(
        (96, num_kv_heads, head_dim),
        generator=gen,
        device=device,
        dtype=torch.bfloat16,
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa3")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    assert wrapper._backend == "fa3"
    out = wrapper.run(q, k, v)
    ref = _ref_ragged_attention_fp32(q, k, v, qo_indptr, kv_indptr, causal=True)
    assert torch.isfinite(out).all()
    assert float((out.float() - ref).abs().max().item()) < 0.05


def test_fa3_fp8_scale_normalization_and_boundaries(monkeypatch):
    """CPU-safe unit checks for scale normalization, aliasing, kv_cache_sf, and HND."""
    cpu = torch.device("cpu")

    with pytest.raises(ValueError, match="positive head count"):
        _normalize_fa3_fp8_scale(1.0, 0, cpu, "q_scale")
    with pytest.raises(TypeError, match="not bool"):
        _normalize_fa3_fp8_scale(True, 4, cpu, "q_scale")
    with pytest.raises(TypeError, match="q_scale must not be a bool tensor"):
        _normalize_fa3_fp8_scale(torch.tensor(True), 4, cpu, "q_scale")
    with pytest.raises(TypeError, match="k_scale must not be a bool tensor"):
        _normalize_fa3_fp8_scale(torch.ones(4, dtype=torch.bool), 4, cpu, "k_scale")
    with pytest.raises(TypeError, match="None, a real number or a tensor"):
        _normalize_fa3_fp8_scale("2.5", 4, cpu, "q_scale")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(0.0, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(-1.0, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(float("nan"), 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="must be finite"):
        _normalize_fa3_fp8_scale(float("inf"), 4, cpu, "v_scale")
    with pytest.raises(TypeError, match="dense real tensor"):
        _normalize_fa3_fp8_scale(
            torch.ones(4, dtype=torch.complex64), 4, cpu, "q_scale"
        )
    sparse_scale = torch.sparse_coo_tensor(
        torch.tensor([[0]]), torch.tensor([1.5]), (4,), check_invariants=True
    )
    with pytest.raises(TypeError, match="dense real tensor"):
        _normalize_fa3_fp8_scale(sparse_scale, 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="length 4"):
        _normalize_fa3_fp8_scale(torch.empty(0), 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="length 4"):
        _normalize_fa3_fp8_scale(torch.ones(3), 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="length 4"):
        _normalize_fa3_fp8_scale(torch.ones((2, 2)), 4, cpu, "v_scale")

    # Zero V scale preserved without truthiness drop; NumPy real scalar accepted.
    t_zero, s_zero = _normalize_fa3_fp8_scale(0.0, 4, cpu, "v_scale")
    assert t_zero is None and s_zero == 0.0
    t_np, s_np = _normalize_fa3_fp8_scale(np.float32(1.5), 4, cpu, "q_scale")
    assert t_np is None and type(s_np) is float and s_np == 1.5

    # Singleton expansion (0D, 2D singleton, and single-head).
    t_1elem, s_1elem = _normalize_fa3_fp8_scale(torch.tensor(1.5), 4, cpu, "v_scale")
    assert t_1elem is not None
    assert t_1elem.shape == (4,)
    assert t_1elem.dtype == torch.float32
    assert t_1elem.is_contiguous()
    torch.testing.assert_close(t_1elem, torch.full((4,), 1.5))
    assert s_1elem == 1.0

    t_2d_single, _ = _normalize_fa3_fp8_scale(torch.tensor([[2.25]]), 1, cpu, "q_scale")
    assert t_2d_single is not None and t_2d_single.shape == (1,)
    torch.testing.assert_close(t_2d_single, torch.tensor([2.25]))

    # Lazy negative view must be resolved in storage before native pointer read.
    neg_view = torch._neg_view(torch.ones(4, dtype=torch.float32))
    assert neg_view.is_neg()
    t_neg, _ = _normalize_fa3_fp8_scale(neg_view, 4, cpu, "q_scale")
    assert t_neg is not None and not t_neg.is_neg()
    torch.testing.assert_close(t_neg, torch.full((4,), -1.0))

    # Scale aliasing a writable buffer (including DLPack offset view) must be cloned.
    lse_buf = torch.full((6, 4), 1.75, dtype=torch.float32)
    aliased_scale = lse_buf[0]
    t_safe, _ = _normalize_fa3_fp8_scale(
        aliased_scale, 4, cpu, "k_scale", writes=(lse_buf,)
    )
    assert t_safe is not None
    assert t_safe.untyped_storage().data_ptr() != lse_buf.untyped_storage().data_ptr()
    torch.testing.assert_close(t_safe, torch.full((4,), 1.75))

    dlpack_alias = torch.from_dlpack(lse_buf[1])
    t_dlpack_safe, _ = _normalize_fa3_fp8_scale(
        dlpack_alias, 4, cpu, "k_scale", writes=(lse_buf,)
    )
    assert t_dlpack_safe is not None
    assert t_dlpack_safe.data_ptr() != dlpack_alias.data_ptr()
    torch.testing.assert_close(t_dlpack_safe, torch.full((4,), 1.75))

    # Wire the real get_batch_prefill_module FA3 ragged_run closure to a native FFI spy.
    ffi_calls: list[tuple] = []
    stub_native = SimpleNamespace(
        plan=lambda *a, **kw: [0],
        ragged_run=lambda *a: ffi_calls.append(a),
        paged_run=lambda *a: None,
    )
    monkeypatch.setattr(
        prefill_mod, "get_batch_prefill_uri", lambda *a, **kw: "test_fa3_fp8_unit_spy"
    )
    monkeypatch.setattr(
        prefill_mod,
        "gen_batch_prefill_module",
        lambda *a, **kw: SimpleNamespace(build_and_load=lambda: stub_native),
    )
    stub_module = get_batch_prefill_module.__wrapped__("fa3")

    wrapper = object.__new__(flashinfer.BatchPrefillWithRaggedKVCacheWrapper)
    wrapper._batch_invariant = None
    wrapper._backend = "fa3"
    wrapper._kv_layout = "NHD"
    wrapper._cached_q_data_type = torch.float8_e4m3fn
    wrapper._cached_kv_data_type = torch.float8_e4m3fn
    wrapper._cached_o_data_type = torch.bfloat16
    wrapper._qo_indptr_last = 6
    wrapper._window_left = -1
    wrapper._logits_soft_cap = None
    wrapper._sm_scale = None
    wrapper._rope_scale = None
    wrapper._rope_theta = None
    wrapper._use_token_head_sf = False
    wrapper._custom_mask_buf = None
    wrapper._mask_indptr_buf = None
    wrapper._variant_owns_mask = False
    wrapper._causal = True
    wrapper._float_workspace_buffer = torch.empty(16, dtype=torch.uint8)
    wrapper._int_workspace_buffer = torch.empty(16, dtype=torch.uint8)
    wrapper._plan_info = [0]
    wrapper._qo_indptr_buf = torch.tensor([0, 6], dtype=torch.int32)
    wrapper._kv_indptr_buf = torch.tensor([0, 10], dtype=torch.int32)
    wrapper._jit_module = None
    wrapper._prefix_len_ptr = None
    wrapper._token_pos_in_items_ptr = None
    wrapper._max_item_len_ptr = None
    wrapper._token_pos_in_items_len = 0
    wrapper.device = cpu
    wrapper._cached_module = stub_module

    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    q = torch.zeros((6, num_qo_heads, head_dim), dtype=torch.float8_e4m3fn)
    k = torch.zeros((10, num_kv_heads, head_dim), dtype=torch.float8_e4m3fn)
    v = torch.zeros((10, num_kv_heads, head_dim), dtype=torch.float8_e4m3fn)
    k_scale = torch.linspace(0.5, 2.0, num_kv_heads, dtype=torch.float16)

    # Mixed positional placeholder + keyword scales (q_scale=1.25, v_scale=0.0, unused lse dropped).
    wrapper.run(
        q,
        k,
        v,
        None,
        k_scale,
        q_scale=1.25,
        v_scale=0.0,
        lse=torch.empty(1),
        return_lse=False,
    )
    assert len(ffi_calls) == 1
    assert len(ffi_calls[0]) == 21
    assert ffi_calls[0][9] is None
    sq_t, sk_t, sv_t, sm_s, sq_s, sk_s, sv_s = ffi_calls[0][-7:]
    assert sq_t is None and sq_s == 1.25
    assert sk_t is not None and sk_t.dtype == torch.float32 and sk_s == 1.0
    torch.testing.assert_close(sk_t, k_scale.float())
    assert sv_t is None and sv_s == 0.0
    assert math.isclose(sm_s, 1.0 / math.sqrt(head_dim), rel_tol=1e-6)

    # NumPy scalar + singleton tensor scale forwarding through wrapper.
    wrapper.run(q, k, v, q_scale=np.float32(1.5), v_scale=torch.tensor(0.75))
    assert len(ffi_calls) == 2
    assert len(ffi_calls[1]) == 21
    sq_t2, sk_t2, sv_t2, _, sq_s2, sk_s2, sv_s2 = ffi_calls[1][-7:]
    assert sq_t2 is None and type(sq_s2) is float and sq_s2 == 1.5
    assert sk_t2 is None and sk_s2 == 1.0
    assert sv_t2 is not None and sv_t2.dtype == torch.float32 and sv_s2 == 1.0
    torch.testing.assert_close(sv_t2, torch.full((num_kv_heads,), 0.75))

    # Direct ragged_run with scale_q omitted and scale_k=0.5 (the core regression).
    out_direct = torch.empty((6, num_qo_heads, head_dim), dtype=torch.bfloat16)
    stub_module.ragged_run(
        wrapper._float_workspace_buffer,
        wrapper._int_workspace_buffer,
        wrapper._plan_info,
        q,
        k,
        v,
        wrapper._qo_indptr_buf,
        wrapper._kv_indptr_buf,
        out_direct,
        None,
        MaskMode.CAUSAL.value,
        TensorLayout.NHD.value,
        -1,
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        0.0,
        1.0 / math.sqrt(head_dim),
        1.0,
        1e4,
        0,
        None,
        None,
        scale_k=0.5,
    )
    assert len(ffi_calls) == 3
    assert len(ffi_calls[2]) == 21
    assert ffi_calls[2][-7:-4] == (None, None, None)
    assert ffi_calls[2][-3:] == (1.0, 0.5, 1.0)

    # Unsupported kv_cache_sf fails closed before scale arithmetic.
    with pytest.raises(ValueError, match="does not support kv_cache_sf"):
        wrapper.run(
            q,
            k,
            v,
            q_scale=2.0,
            k_scale=3.0,
            v_scale=4.0,
            kv_cache_sf=(torch.ones(1), torch.ones(1)),
        )

    # HND layout and invalid layout fail closed at the FA3 FP8 module boundary.
    wrapper._kv_layout = "HND"
    k_hnd = torch.zeros((num_kv_heads, 10, head_dim), dtype=torch.float8_e4m3fn)
    v_hnd = torch.zeros((num_kv_heads, 10, head_dim), dtype=torch.float8_e4m3fn)
    with pytest.raises(NotImplementedError, match="requires NHD"):
        wrapper.run(q, k_hnd, v_hnd, q_scale=1.25)

    with pytest.raises(ValueError, match="Invalid KV layout"):
        stub_module.ragged_run(
            wrapper._float_workspace_buffer,
            wrapper._int_workspace_buffer,
            wrapper._plan_info,
            q,
            k,
            v,
            wrapper._qo_indptr_buf,
            wrapper._kv_indptr_buf,
            out_direct,
            None,
            MaskMode.CAUSAL.value,
            99,
            -1,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            0.0,
            1.0 / math.sqrt(head_dim),
            1.0,
            1e4,
            0,
            None,
            None,
        )
