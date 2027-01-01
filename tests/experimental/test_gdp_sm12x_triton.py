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

Tests of the experimental SM12x Gated DeltaProduct (GDP) prefill backend
(``flashinfer.gdp_prefill.chunk_gated_delta_product(..., backend="triton_sm12x")``):
numerical agreement with an FP64 token-serial reference, output/final-state
buffers, state pools and public dispatch.
"""

from __future__ import annotations

import itertools
import warnings

import pytest
import torch

from flashinfer.api_logging import ExperimentalWarning
from flashinfer.gdp_prefill import chunk_gated_delta_product
from flashinfer.utils import get_compute_capability

K = 128
V = 64
SEED = 1234
O_ATOL = 1e-2
O_RTOL = 1e-2
S_ATOL = 5e-3
S_RTOL = 1e-3
L2NORM_EPS = 1e-6
SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))


def _supported() -> bool:
    return (
        torch.cuda.is_available()
        and get_compute_capability(torch.device("cuda:0")) in SUPPORTED_CAPABILITIES
    )


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="triton_sm12x GDP prefill runs on SM120/SM121 only",
)


def _l2norm_fp64(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.float64)
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + L2NORM_EPS)


def _reference(
    q,
    k,
    v,
    g,
    beta,
    n,
    lengths,
    initial_state=None,
    scale=None,
    l2norm=False,
):
    """FP64 token-serial reference; FP32 state per real token, as in the API
    contract."""
    device = q.device
    T, H, K_ = q.shape
    V_ = v.shape[-1]
    if l2norm:
        q = _l2norm_fp64(q).to(q.dtype).to(torch.float64)
        k = _l2norm_fp64(k).to(k.dtype).to(torch.float64)
    else:
        q = q.to(torch.float64)
        k = k.to(torch.float64)
    k = k.reshape(T, n, H, K_)
    v = v.to(torch.float64).reshape(T, n, H, V_)
    g64 = None if g is None else g.to(torch.float64)
    beta64 = None if beta is None else beta.to(torch.float64).reshape(T, n, H)
    scale = K_**-0.5 if scale in (None, 0.0) else float(scale)
    state = torch.zeros(len(lengths), H, K_, V_, device=device, dtype=torch.float64)
    if initial_state is not None:
        state = initial_state.to(torch.float64).transpose(2, 3).contiguous()
    out = torch.zeros(T, H, V_, device=device, dtype=torch.float64)
    row = 0
    for si, length in enumerate(lengths):
        S = state[si]
        for t in range(length):
            r = row + t
            if g64 is not None:
                S = S * g64[r][:, None, None]
            for j in range(n):
                kq = k[r, j]
                u = torch.einsum("hk,hkv->hv", kq, S)
                vn = v[r, j] - u
                if beta64 is not None:
                    vn = vn * beta64[r, j][:, None]
                S = S + torch.einsum("hk,hv->hkv", kq, vn)
            S = S.to(torch.float32).to(torch.float64)
            out[r] = scale * torch.einsum("hk,hkv->hv", q[r], S)
        state[si] = S
        row += length
    return out, state.transpose(2, 3).contiguous()


def _assert_close(actual, expected, atol, rtol, what):
    actual = actual.to(torch.float64)
    expected = expected.to(torch.float64)
    assert torch.isfinite(actual).all(), f"{what}: non-finite values"
    error = (actual - expected).abs()
    bound = atol + rtol * expected.abs()
    bad = int((error > bound).sum())
    assert bad == 0, (
        f"{what}: {bad}/{actual.numel()} elements beyond atol={atol}, "
        f"rtol={rtol}; max abs {error.max().item():.3e}"
    )


def _make(
    lens,
    n,
    H,
    dtype,
    *,
    use_g=True,
    use_beta=True,
    with_state=True,
    l2norm=False,
    gen_seed=SEED,
    Kk=K,
    Vv=V,
):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(gen_seed)
    T = sum(lens)
    q = torch.randn(T, H, Kk, device=device, generator=gen)
    k = torch.randn(T * n, H, Kk, device=device, generator=gen)
    if not l2norm:
        q = torch.nn.functional.normalize(q, dim=-1, eps=0.0)
        k = torch.nn.functional.normalize(k, dim=-1, eps=0.0)
    v = torch.randn(T * n, H, Vv, device=device, generator=gen)
    offsets = [0, *itertools.accumulate(lens)]
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    g = None
    if use_g:
        g = 1.0 - 0.8 * torch.rand(T, H, device=device, generator=gen)
    beta = None
    if use_beta:
        beta = torch.rand(T * n, H, device=device, generator=gen)
    initial = None
    if with_state:
        initial = torch.randn(len(lens), H, Vv, Kk, device=device, generator=gen) * 0.1
    return dict(
        q=q.to(dtype),
        k=k.to(dtype),
        v=v.to(dtype),
        g=g,
        beta=beta,
        initial_state=initial,
        cu=cu,
        lens=lens,
        n=n,
        H=H,
        dtype=dtype,
    )


def _run_case(c, **overrides):
    kwargs = dict(
        g=c["g"],
        beta=c["beta"],
        num_householder=c["n"],
        initial_state=c["initial_state"],
        output_final_state=True,
        cu_seqlens=c["cu"],
        use_qk_l2norm_in_kernel=overrides.pop("l2norm", False),
        backend="triton_sm12x",
    )
    kwargs.update(overrides)
    return chunk_gated_delta_product(c["q"], c["k"], c["v"], **kwargs)


@pytest.mark.parametrize(
    "n,lens,H,dtype",
    [
        (3, (96, 160, 64), 2, torch.bfloat16),
        (3, (1, 65, 200), 2, torch.float16),
        (1, (64, 33), 2, torch.bfloat16),
        (3, (64,), 2, torch.float16),
    ],
)
def test_matches_fp64_reference(n, lens, H, dtype):
    c = _make(lens, n, H, dtype)
    out, state = _run_case(c)
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=c["initial_state"],
        l2norm=False,
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    _assert_close(state, ref_state, S_ATOL, S_RTOL, "final state")


@pytest.mark.parametrize(
    "l2norm,use_g,use_beta",
    [(True, True, True), (False, False, False), (True, False, True)],
)
def test_l2norm_and_unit_gates(l2norm, use_g, use_beta):
    lens, n, H, dtype = (96, 160, 64), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype, use_g=use_g, use_beta=use_beta, l2norm=l2norm)
    out, state = _run_case(c, l2norm=l2norm)
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=c["initial_state"],
        l2norm=l2norm,
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    _assert_close(state, ref_state, S_ATOL, S_RTOL, "final state")


@pytest.mark.parametrize(
    "n,Kk,Vv",
    [(2, 32, 32), (4, 96, 64), (2, 96, 32), (4, 64, 128)],
)
def test_varied_householder_and_head_sizes(n, Kk, Vv):
    lens, H, dtype = (96, 160, 64), 2, torch.bfloat16
    c = _make(lens, n, H, dtype, Kk=Kk, Vv=Vv)
    out, state = _run_case(c)
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=c["initial_state"],
        l2norm=False,
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    _assert_close(state, ref_state, S_ATOL, S_RTOL, "final state")


def test_bf16_state_pool_round_trip():
    lens, n, H, dtype = (64, 96), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype, with_state=False)
    device = c["q"].device
    N = len(lens)
    gen = torch.Generator(device=device).manual_seed(9)
    init_pool = (torch.randn(N + 1, H, V, K, device=device, generator=gen) * 0.1).to(
        torch.bfloat16
    )
    out_pool = torch.full((N + 1, H, V, K), -7.0, device=device, dtype=torch.bfloat16)
    slots = torch.tensor([1, 2], device=device, dtype=torch.int32)
    out, state = chunk_gated_delta_product(
        c["q"],
        c["k"],
        c["v"],
        g=c["g"],
        beta=c["beta"],
        num_householder=n,
        initial_state=init_pool,
        output_final_state=True,
        cu_seqlens=c["cu"],
        state_indices=slots,
        output_state=out_pool,
        backend="triton_sm12x",
    )
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=init_pool[slots.long()],
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    _assert_close(state[1], ref_state[0], 1e-2, 1e-3, "bf16 state slot 1")
    _assert_close(state[2], ref_state[1], 1e-2, 1e-3, "bf16 state slot 2")
    assert torch.equal(state[0], torch.full_like(state[0], -7.0))


def test_bf16_initial_fp32_output_state():
    lens, n, H, dtype = (64, 96), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype)
    init_bf16 = c["initial_state"].to(torch.bfloat16)
    out_state = torch.full_like(init_bf16, -7.0, dtype=torch.float32)
    out, state = _run_case(c, initial_state=init_bf16, output_state=out_state)
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=init_bf16,
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    _assert_close(state, ref_state, S_ATOL, S_RTOL, "fp32 output state")
    assert state.dtype == torch.float32


def test_cu_seqlens_cpu_matches_device_plan():
    lens, n, H, dtype = (64, 96), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype)
    out_a, state_a = _run_case(c)
    out_b, state_b = _run_case(c, cu_seqlens_cpu=c["cu"].detach().cpu().contiguous())
    assert torch.equal(out_a, out_b)
    assert torch.equal(state_a, state_b)


def test_host_plan_follows_reused_offsets_and_householder_count():
    # Keep the same buffer, total token count and batch size. The middle
    # offset changes the real and expanded chunk boundaries independently.
    offsets = torch.empty(3, dtype=torch.int32)
    for lens, n in [((64, 96), 3), ((65, 95), 3), ((65, 95), 1)]:
        c = _make(lens, n, 2, torch.bfloat16)
        offsets.copy_(c["cu"])
        out, state = _run_case(c, cu_seqlens_cpu=offsets)
        ref_out, ref_state = _reference(
            c["q"],
            c["k"],
            c["v"],
            c["g"],
            c["beta"],
            n,
            lens,
            initial_state=c["initial_state"],
        )
        _assert_close(out, ref_out, O_ATOL, O_RTOL, "replanned output")
        _assert_close(state, ref_state, S_ATOL, S_RTOL, "replanned state")


def test_host_plan_rejects_graph_capture():
    c = _make((64, 96), 3, 2, torch.bfloat16)
    host = c["cu"].cpu()
    _run_case(c, cu_seqlens_cpu=host)
    # A warm plan may be evicted before replay. Reject even that cache hit.
    with (
        torch.cuda.graph(torch.cuda.CUDAGraph()),
        pytest.raises(ValueError, match="CUDA Graph capture"),
    ):
        _run_case(c, cu_seqlens_cpu=host)


def test_output_and_state_are_written_in_place():
    lens, n, H, dtype = (96, 160, 64), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype)
    T = sum(lens)
    out_buf = torch.full((T, H, V), -3.0, device=c["q"].device, dtype=dtype)
    state_buf = torch.full_like(c["initial_state"], -3.0)
    out, state = _run_case(c, output=out_buf, output_state=state_buf)
    assert out is out_buf and state is state_buf
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=c["initial_state"],
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    _assert_close(state, ref_state, S_ATOL, S_RTOL, "final state")


def test_state_pool_gather_scatter_and_invalid_slot():
    lens, n, H, dtype = (96, 160, 64), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype)
    device = c["q"].device
    N = len(lens)
    pool_size = N + 2
    gen = torch.Generator(device=device).manual_seed(7)
    init_pool = (
        torch.randn(pool_size, H, V, K, device=device, generator=gen) * 0.1
    ).to(torch.float32)
    out_pool = torch.full(
        (pool_size, H, V, K), -7.0, device=device, dtype=torch.float32
    )
    slots = torch.tensor([0, 2, -1], device=device, dtype=torch.int32)
    out, state = _run_case(
        c,
        initial_state=init_pool,
        output_state=out_pool,
        state_indices=slots,
    )
    assert state is out_pool
    # Sequence 2 has an invalid read slot: zero initial state; the other
    # sequences read their own pool slots (0 and 2).
    init_eff = torch.stack([init_pool[0], init_pool[2], torch.zeros_like(init_pool[0])])
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=init_eff,
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    # Written slots: 0 and 2; untouched slot 1 and invalid slot 3 keep values.
    _assert_close(state[0], ref_state[0], S_ATOL, S_RTOL, "pool slot 0")
    _assert_close(state[2], ref_state[1], S_ATOL, S_RTOL, "pool slot 2")
    assert torch.equal(state[1], torch.full_like(state[1], -7.0))
    assert torch.equal(state[3], torch.full_like(state[3], -7.0))


def test_public_dispatch_warns_experimental(monkeypatch):
    import flashinfer.api_logging as api_logging

    api_logging._WARNED_EXPERIMENTAL_BACKENDS.discard(
        ("chunk_gated_delta_product", "triton_sm12x")
    )
    lens, n, H, dtype = (64, 33), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, state = _run_case(c)
    assert out.shape == (sum(lens), H, V)
    assert state.shape == (len(lens), H, V, K)
    first = [w for w in caught if issubclass(w.category, ExperimentalWarning)]
    assert len(first) == 1
    # The warning is emitted once per (api, backend) pair.
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        _run_case(c)
    assert not any(issubclass(w.category, ExperimentalWarning) for w in again)


def test_noncontiguous_offsets_and_state_indices():
    lens, n, H, dtype = (64, 96), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype, with_state=False)
    device = c["q"].device
    # Logical [0, 64, 160] on a stride-2 view (unit stride gives [0, 7, 64]).
    cu_base = torch.tensor([0, 7, 64, 7, 160, 7], device=device, dtype=torch.int32)
    cu_view = cu_base[::2]
    assert not cu_view.is_contiguous() and cu_view.tolist() == [0, 64, 160]
    gen = torch.Generator(device=device).manual_seed(11)
    init_pool = (torch.randn(6, H, V, K, device=device, generator=gen) * 0.1).to(
        torch.float32
    )
    idx_base = torch.tensor([3, 1, 5, 1], device=device, dtype=torch.int32)
    idx_view = idx_base[::2]
    assert not idx_view.is_contiguous() and idx_view.tolist() == [3, 5]
    out_pool_a = torch.zeros(6, H, V, K, device=device, dtype=torch.float32)
    out_pool_b = torch.zeros_like(out_pool_a)
    kwargs = dict(
        g=c["g"],
        beta=c["beta"],
        num_householder=n,
        initial_state=init_pool,
        output_final_state=True,
        backend="triton_sm12x",
    )
    out_a, state_a = chunk_gated_delta_product(
        c["q"],
        c["k"],
        c["v"],
        cu_seqlens=cu_view,
        state_indices=idx_view,
        output_state=out_pool_a,
        **kwargs,
    )
    out_b, state_b = chunk_gated_delta_product(
        c["q"],
        c["k"],
        c["v"],
        cu_seqlens=c["cu"],
        state_indices=torch.tensor([3, 5], device=device, dtype=torch.int32),
        output_state=out_pool_b,
        **kwargs,
    )
    assert torch.equal(out_a, out_b)
    assert torch.equal(state_a, state_b)


def test_invalid_slot_ignores_nan_pool_rows():
    lens, n, H, dtype = (64,), 3, 2, torch.bfloat16
    c = _make(lens, n, H, dtype, with_state=False)
    device = c["q"].device
    init_pool = torch.full(
        (2, H, V, K), float("nan"), device=device, dtype=torch.float32
    )
    out_pool = torch.full((2, H, V, K), -7.0, device=device, dtype=torch.float32)
    slots = torch.tensor([-1], device=device, dtype=torch.int32)
    out, state = chunk_gated_delta_product(
        c["q"],
        c["k"],
        c["v"],
        g=c["g"],
        beta=c["beta"],
        num_householder=n,
        initial_state=init_pool,
        output_final_state=True,
        cu_seqlens=c["cu"],
        state_indices=slots,
        output_state=out_pool,
        backend="triton_sm12x",
    )
    ref_out, _ = _reference(
        c["q"],
        c["k"],
        c["v"],
        c["g"],
        c["beta"],
        n,
        lens,
        initial_state=None,
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "output")
    assert torch.isfinite(out).all()
    assert torch.equal(state, torch.full_like(state, -7.0))


def test_zero_decay_gate_resets_state_without_nan():
    lens, n, H, dtype = (32,), 2, 2, torch.bfloat16
    c = _make(lens, n, H, dtype)
    g = torch.zeros(lens[0], H, device=c["q"].device, dtype=torch.float32)
    out, state = chunk_gated_delta_product(
        c["q"],
        c["k"],
        c["v"],
        g=g,
        beta=c["beta"],
        num_householder=n,
        initial_state=c["initial_state"],
        output_final_state=True,
        cu_seqlens=c["cu"],
        backend="triton_sm12x",
    )
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    ref_out, ref_state = _reference(
        c["q"],
        c["k"],
        c["v"],
        g,
        c["beta"],
        n,
        lens,
        initial_state=c["initial_state"],
    )
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "zero-gate output")
    _assert_close(state, ref_state, S_ATOL, S_RTOL, "zero-gate state")


def test_nan_decay_gate_propagates_to_output_and_pool():
    c = _make((1,), 1, 2, torch.bfloat16)
    c["g"][0, 0] = float("nan")
    c["g"][0, 1] = -0.25
    c["k"].zero_()
    pool = c["initial_state"]
    slots = torch.tensor([0], device=pool.device, dtype=torch.int32)
    out, _ = _run_case(c, state_indices=slots, output_state=pool)
    assert torch.isnan(out[0, 0]).all() and torch.isnan(pool[0, 0]).all()
    # The other head still resets for a non-positive gate.
    assert (out[0, 1] == 0).all() and (pool[0, 1] == 0).all()


def test_zero_decay_discards_overflowing_readout_before_update():
    # q @ h exceeds FP32 range. The reset must keep the new token's update.
    c = _make((1,), 1, 1, torch.bfloat16, use_beta=False)
    c["q"].fill_(0.08837890625)
    c["initial_state"].fill_(1e38)
    c["g"].zero_()
    c["k"].zero_()
    c["v"].zero_()
    c["k"][0, 0, 0] = c["v"][0, 0, 0] = 1
    out, state = _run_case(c)
    ref_out, ref_state = _reference(
        c["q"], c["k"], c["v"], c["g"], None, 1, (1,), c["initial_state"]
    )
    assert torch.equal(out, ref_out.to(out.dtype))
    assert torch.equal(state, ref_state.float())


def test_subnormal_decay_gate_not_clamped_to_tiny():
    # With initial state 1e35 and gate 1e-40, the FP64 reference keeps 1e-5 of
    # the state. The previous finfo.tiny clamp left 1.18e-38 * 1e35 = 1.18e-3.
    # Triton's fp32 exp2 flushes the 1e-40 decay factor to zero, so the expected
    # result here is zero: assert tight bounds that reject the old tiny clamp,
    # and finite values instead of NaN.
    device = torch.device("cuda:0")
    H, Kk, Vv = 2, 128, 64
    gen = torch.Generator(device=device).manual_seed(3)
    q = torch.nn.functional.normalize(
        torch.randn(1, H, Kk, device=device, generator=gen), dim=-1, eps=0.0
    ).to(torch.bfloat16)
    k = torch.zeros(1, H, Kk, device=device, dtype=torch.bfloat16)
    v = torch.zeros(1, H, Vv, device=device, dtype=torch.bfloat16)
    g = torch.full((1, H), 1e-40, device=device, dtype=torch.float32)
    init = torch.full((1, H, Vv, Kk), 1e35, device=device, dtype=torch.float32)
    cu = torch.tensor([0, 1], device=device, dtype=torch.int32)
    out, state = chunk_gated_delta_product(
        q,
        k,
        v,
        g=g,
        beta=None,
        num_householder=1,
        initial_state=init,
        output_final_state=True,
        cu_seqlens=cu,
        backend="triton_sm12x",
    )
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    ref_out, ref_state = _reference(q, k, v, g, None, 1, (1,), initial_state=init)
    assert (state.double() - ref_state).abs().max().item() < 2e-5
    assert (out.double() - ref_out).abs().max().item() < 2e-5
    # The old finfo.tiny clamp would leave ~1.18e-3 here.
    assert state.abs().max().item() < 1e-4
    assert float(init[0, 0, 0, 0]) * torch.finfo(torch.float32).tiny > 1e-3


def test_zero_width_key_rejected():
    device = torch.device("cuda:0")
    T_len, H, n, V = 4, 2, 3, 64
    q = torch.empty((T_len, H, 0), device=device, dtype=torch.bfloat16)
    k = torch.empty((T_len * n, H, 0), device=device, dtype=torch.bfloat16)
    v = torch.empty((T_len * n, H, V), device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, T_len], device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="K must be positive"):
        chunk_gated_delta_product(
            q, k, v, num_householder=n, cu_seqlens=cu, backend="triton_sm12x"
        )


@pytest.mark.parametrize("pool", [False, True])
def test_output_and_final_state_must_be_disjoint(pool):
    c = _make((4,), 3, 1, torch.bfloat16, with_state=False)
    state = torch.zeros(3, 1, V, K, device=c["q"].device, dtype=c["dtype"])
    kwargs = {}
    if pool:
        # The second slot starts beyond the packed size of this padded view.
        state = state[::2]
        kwargs["initial_state"] = torch.zeros_like(state)
        kwargs["state_indices"] = torch.tensor([1], device=state.device)
    else:
        state = state[:1]
    output = state[-1].view(-1)[: 4 * V].view(4, 1, V)
    with pytest.raises(ValueError, match="output and output_state"):
        _run_case(c, output=output, output_state=state, **kwargs)
    assert state.count_nonzero() == 0


def test_output_aliasing_query_is_staged():
    # K == V so the output buffer can alias q.
    device = torch.device("cuda:0")
    lens, n, H = (64, 32), 3, 2
    Kk = Vv = 128
    T_len = sum(lens)
    gen = torch.Generator(device=device).manual_seed(5)
    q = torch.nn.functional.normalize(
        torch.randn(T_len, H, Kk, device=device, generator=gen),
        dim=-1,
        eps=0.0,
    ).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(T_len * n, H, Kk, device=device, generator=gen),
        dim=-1,
        eps=0.0,
    ).to(torch.bfloat16)
    v = torch.randn(T_len * n, H, Vv, device=device, generator=gen).to(torch.bfloat16)
    g = 1.0 - 0.8 * torch.rand(T_len, H, device=device, generator=gen)
    beta = torch.rand(T_len * n, H, device=device, generator=gen)
    cu = torch.tensor([0, 64, T_len], device=device, dtype=torch.int32)
    ref_out, _ = _reference(q, k, v, g, beta, n, lens, initial_state=None)
    out_alias = q.clone()
    out = chunk_gated_delta_product(
        out_alias,
        k,
        v,
        g=g,
        beta=beta,
        num_householder=n,
        cu_seqlens=cu,
        output=out_alias,
        backend="triton_sm12x",
    )
    assert out is out_alias
    _assert_close(out, ref_out, O_ATOL, O_RTOL, "aliased output")
