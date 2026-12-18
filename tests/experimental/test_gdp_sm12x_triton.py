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
):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(gen_seed)
    T = sum(lens)
    q = torch.randn(T, H, K, device=device, generator=gen)
    k = torch.randn(T * n, H, K, device=device, generator=gen)
    if not l2norm:
        q = torch.nn.functional.normalize(q, dim=-1, eps=0.0)
        k = torch.nn.functional.normalize(k, dim=-1, eps=0.0)
    v = torch.randn(T * n, H, V, device=device, generator=gen)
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
        initial = torch.randn(len(lens), H, V, K, device=device, generator=gen) * 0.1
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
    assert any(issubclass(w.category, ExperimentalWarning) for w in caught)
    # The warning is emitted once per (api, backend) pair.
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        _run_case(c)
    assert not any(issubclass(w.category, ExperimentalWarning) for w in again)
