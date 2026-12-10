# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and SM100 correctness tests for RatchetTopK (strategy='ratchet')."""

import pytest
import torch

import flashinfer
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
    _geometric_wave_ranges,
)


_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
    (10, 0),
    (10, 3),
)
_requires_sm100 = pytest.mark.skipif(
    not _HAS_SM100,
    reason="RatchetTopK CuTe DSL kernels require Blackwell (SM100/SM103)",
)


# ---------------------------------------------------------------------------
# CPU-only schedule & API contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nt", "top_k", "schedule"),
    [
        (16, 512, "fast"),
        (64, 2048, "fast"),
        (128, 2048, "fast"),
        (256, 512, "fast"),
        (512, 512, "fast"),
        (2064, 512, "fast"),
        (4096, 512, "fast"),
        (4096, 512, "legacy"),
        (512, 2048, "fast"),
        (2048, 2048, "fast"),
        (4096, 2048, "fast"),
        (4096, 2048, "legacy"),
        (1024, 1024, "fast"),
    ],
)
def test_geometric_wave_ranges_partition(nt, top_k, schedule):
    """Waves must form a disjoint, exhaustive partition of [0, nt)."""
    ranges = _geometric_wave_ranges(nt, top_k, schedule=schedule)
    assert len(ranges) >= 2
    cursor = 0
    for start, length in ranges:
        assert start == cursor
        assert length > 0
        cursor += length
    assert cursor == nt


def test_mqa_topk_wrapper_ratchet_validation():
    """Verify public FP8MQATopKWrapper argument validation for strategy='ratchet'."""
    with pytest.raises(ValueError, match="selective.*ratchet"):
        flashinfer.FP8MQATopKWrapper(
            num_heads=64,
            strategy="invalid",
            max_context_length=4096,
            max_chunk_size=16,
            max_batch_size=1,
            device="cuda",
        )

    with pytest.raises(ValueError, match="backend='cutedsl'"):
        flashinfer.FP8MQATopKWrapper(
            num_heads=64,
            strategy="ratchet",
            backend="specialized",
            max_context_length=4096,
            max_chunk_size=16,
            max_batch_size=1,
            device="cuda",
        )


# ---------------------------------------------------------------------------
# Reference FP32 scoring & exact tie-aware Top-K checker
# ---------------------------------------------------------------------------


def _fp8_reference_scores(q, k, weights, k_scale):
    """Exact FP32 MQA ReLU-weighted scores [M, N] from FP8 Q/K."""
    qf = q.float()
    kf = k.float()
    wf = weights.float()
    ks = k_scale.float()
    dots = torch.einsum("mhd,nd->mhn", qf, kf)
    weighted = torch.relu(dots) * wf.unsqueeze(-1)
    return weighted.sum(dim=1) * ks.unsqueeze(0)


def _mxfp4_unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Unpack packed uint8 MXFP4 [..., 64] -> float32 [..., 128]."""
    lut = torch.tensor(
        [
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
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out = torch.empty(
        (*packed.shape[:-1], packed.shape[-1] * 2),
        device=packed.device,
        dtype=torch.float32,
    )
    out[..., 0::2] = lut[lo.long()]
    out[..., 1::2] = lut[hi.long()]
    return out


def _ue8m0_to_float(ue8m0_u8: torch.Tensor) -> torch.Tensor:
    """Convert UE8M0 byte [..., 4] to float32 scale [..., 4]."""
    exp = ue8m0_u8.to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)


def _mxfp4_reference_scores(q, k, weights, q_scale, k_scale):
    """Exact FP32 MQA ReLU-weighted scores [M, N] from packed MXFP4 Q/K."""
    qf = _mxfp4_unpack_fp4_e2m1(q.view(torch.uint8))
    kf = _mxfp4_unpack_fp4_e2m1(k.view(torch.uint8))
    qs = _ue8m0_to_float(q_scale.view(torch.uint8).reshape(*q.shape[:2], 4))
    ks = _ue8m0_to_float(k_scale.view(torch.uint8).reshape(k.shape[0], 4))
    qf = (qf.view(*q.shape[:2], 4, 32) * qs.unsqueeze(-1)).reshape(*q.shape[:2], 128)
    kf = (kf.view(k.shape[0], 4, 32) * ks.unsqueeze(-1)).reshape(k.shape[0], 128)
    dots = torch.einsum("mhd,nd->mhn", qf, kf)
    return (torch.relu(dots) * weights.float().unsqueeze(-1)).sum(dim=1)


def _assert_exact_topk(
    indices: torch.Tensor,
    scores: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    top_k: int,
    *,
    sorted_asc: bool = False,
):
    """Verify 100% exact tie-aware Top-K membership against exact FP32 scores."""
    m = indices.shape[0]
    for r in range(m):
        s = int(starts[r].item())
        e = int(ends[r].item())
        vis = max(0, e - s)
        got = indices[r].tolist()
        if vis <= top_k:
            expected_valid = list(range(s, e))
            assert got[:vis] == expected_valid or set(got[:vis]) == set(expected_valid)
            assert all(x == -1 for x in got[vis:])
            continue

        assert all(s <= idx < e for idx in got), f"row {r}: out-of-range index"
        assert len(set(got)) == top_k, f"row {r}: duplicate indices"
        if sorted_asc:
            assert got == sorted(got), f"row {r}: output not sorted ascending"

        row_scores = scores[r, s:e]
        ref_vals, _ = torch.topk(row_scores, top_k, largest=True, sorted=True)
        kth = ref_vals[-1].item()
        got_scores = scores[r, torch.tensor(got, device=scores.device)]

        # Every returned index must have score >= kth; every strictly-greater key must be included.
        assert (got_scores >= kth - 1e-5).all(), (
            f"row {r}: min got score {got_scores.min().item()} < kth {kth}"
        )
        strictly_above = (row_scores > kth + 1e-5).nonzero(as_tuple=False).flatten() + s
        got_set = set(got)
        missing = [int(x) for x in strictly_above.tolist() if int(x) not in got_set]
        assert not missing, f"row {r}: missed {len(missing)} keys strictly above kth"


def _make_fp8_inputs(
    m, n, heads, *, seed=0, tie_fraction=0.0, weight_dtype=torch.float32
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn((m, heads, 128), generator=gen, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    k = (torch.randn((n, 128), generator=gen, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    if tie_fraction > 0.0:
        n_tie = int(n * tie_fraction)
        k[:n_tie] = k[0:1]
    weights = (torch.rand((m, heads), generator=gen, device="cuda") * 0.5 + 0.1).to(
        weight_dtype
    )
    k_scale = (
        torch.rand((n,), generator=gen, device="cuda", dtype=torch.float32) * 0.5 + 0.5
    )
    if tie_fraction > 0.0:
        n_tie = int(n * tie_fraction)
        k_scale[:n_tie] = k_scale[0]
    return q, k, weights, k_scale


def _make_mxfp4_inputs(m, n, heads=32, *, seed=0, tie_fraction=0.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randint(
        0, 256, (m, heads, 64), generator=gen, device="cuda", dtype=torch.uint8
    )
    k = torch.randint(0, 256, (n, 64), generator=gen, device="cuda", dtype=torch.uint8)
    q_scale = (
        torch.full((m, heads, 4), 127, device="cuda", dtype=torch.uint8)
        .view(torch.int32)
        .reshape(m, heads)
    )
    k_scale = (
        torch.full((n, 4), 127, device="cuda", dtype=torch.uint8)
        .view(torch.int32)
        .reshape(n)
    )
    if tie_fraction > 0.0:
        n_tie = int(n * tie_fraction)
        k[:n_tie] = k[0:1]
        k_scale[:n_tie] = k_scale[0]
    weights = (
        torch.rand((m, heads), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        + 0.1
    )
    return q, k, weights, q_scale, k_scale


# ---------------------------------------------------------------------------
# SM100 GPU correctness tests
# ---------------------------------------------------------------------------


@_requires_sm100
@pytest.mark.parametrize(
    ("heads", "top_k", "n", "tie_fraction", "deterministic", "sort", "weight_dtype"),
    [
        (64, 2048, 32768, 0.0, False, False, torch.float32),
        (64, 2048, 32768, 0.25, False, False, torch.float32),
        (64, 2048, 32768, 0.25, True, True, torch.float32),
        (32, 512, 32768, 0.0, False, False, torch.float32),
        (32, 512, 32768, 0.25, True, True, torch.bfloat16),
        (32, 2048, 32768, 0.20, False, True, torch.float32),
        (32, 2048, 65536, 0.20, False, True, torch.float32),
        (32, 2048, 65536, 0.20, True, True, torch.float32),
    ],
)
def test_ratchet_fp8_exact_and_mass_tie(
    heads, top_k, n, tie_fraction, deterministic, sort, weight_dtype
):
    """FP8 RatchetTopK must match FP32 oracle exactly on normal & mass-tie pools."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    m = 32
    q, k, weights, k_scale = _make_fp8_inputs(
        m, n, heads, seed=42, tie_fraction=tie_fraction, weight_dtype=weight_dtype
    )
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    ends[0] = 0
    ends[1] = min(128, top_k - 1)
    ends[2] = top_k + 64

    engine = RatchetTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        top_k=top_k,
        deterministic=deterministic,
        sort=sort,
    )
    out = engine.run().clone()
    torch.cuda.synchronize()

    scores = _fp8_reference_scores(q, k, weights, k_scale)
    _assert_exact_topk(out, scores, starts, ends, top_k, sorted_asc=sort)

    if deterministic:
        for _ in range(5):
            out_replay = engine.run().clone()
            torch.cuda.synchronize()
            assert torch.equal(out_replay, out), "Deterministic eager replay drifted"


@_requires_sm100
@pytest.mark.parametrize(
    ("tie_fraction", "deterministic", "sort", "math_mode"),
    [
        (0.0, False, False, "relu_fast"),
        (0.25, False, False, "relu_fast"),
        (0.25, True, True, "relu_fast"),
        (0.0, False, True, "relu_strict"),
    ],
)
def test_ratchet_mxfp4_exact_and_mass_tie(tie_fraction, deterministic, sort, math_mode):
    """MXFP4 H32 K=512 RatchetTopK must match FP32 oracle with 0 K4 on mass ties."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    m, n, top_k = 32, 32768, 512
    q, k, weights, q_scale, k_scale = _make_mxfp4_inputs(
        m, n, heads=32, seed=7, tie_fraction=tie_fraction
    )
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    ends[0] = 0
    ends[1] = 200

    engine = RatchetTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        deterministic=deterministic,
        sort=sort,
        math_mode=math_mode,
    )
    out = engine.run().clone()
    torch.cuda.synchronize()

    assert int(engine.recovery_queue[0].item()) == 0, "Expected 0 K4 fallbacks on MXFP4"
    scores = _mxfp4_reference_scores(q, k, weights, q_scale, k_scale)
    _assert_exact_topk(out, scores, starts, ends, top_k, sorted_asc=sort)

    if deterministic:
        for _ in range(5):
            out_replay = engine.run().clone()
            torch.cuda.synchronize()
            assert torch.equal(out_replay, out), "Deterministic eager replay drifted"


@_requires_sm100
@pytest.mark.parametrize("qkv_dtype", ["fp8", "mxfp4"])
def test_wrapper_strategy_ratchet_multilayer_and_cudagraph(qkv_dtype):
    """Verify FP8MQATopKWrapper(strategy='ratchet') multi-layer rebind, exact tie-aware
    parity with strategy='selective', and bitwise CUDA Graph capture/replay."""
    m, n = 32, 32768
    heads = 32
    top_k = 512

    if qkv_dtype == "fp8":
        q0, k0, w0, ks0 = _make_fp8_inputs(m, n, heads, seed=101, tie_fraction=0.20)
        q1, k1, w1, ks1 = _make_fp8_inputs(m, n, heads, seed=202, tie_fraction=0.0)
        qs0 = qs1 = None
        scores0 = _fp8_reference_scores(q0, k0, w0, ks0)
        scores1 = _fp8_reference_scores(q1, k1, w1, ks1)
    else:
        q0, k0, w0, qs0, ks0 = _make_mxfp4_inputs(
            m, n, heads, seed=101, tie_fraction=0.20
        )
        q1, k1, w1, qs1, ks1 = _make_mxfp4_inputs(
            m, n, heads, seed=202, tie_fraction=0.0
        )
        scores0 = _mxfp4_reference_scores(q0, k0, w0, qs0, ks0)
        scores1 = _mxfp4_reference_scores(q1, k1, w1, qs1, ks1)

    wrapper_r = flashinfer.FP8MQATopKWrapper(
        max_context_length=n,
        max_chunk_size=m,
        max_batch_size=1,
        device="cuda",
        num_heads=heads,
        top_k=top_k,
        qkv_dtype=qkv_dtype,
        strategy="ratchet",
        deterministic=True,
        sort=True,
    )
    wrapper_s = flashinfer.FP8MQATopKWrapper(
        max_context_length=n,
        max_chunk_size=m,
        max_batch_size=1,
        device="cuda",
        num_heads=heads,
        top_k=top_k,
        qkv_dtype=qkv_dtype,
        strategy="selective",
        deterministic=True,
        sort=True,
    )

    qo_indptr = torch.tensor([0, m], device="cuda", dtype=torch.int32)
    kv_indptr = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    wrapper_r.plan(qo_indptr, kv_indptr, num_query_rows=m)
    wrapper_s.plan(qo_indptr, kv_indptr, num_query_rows=m)

    wrapper_r.prepare_pool(k0, k_scale=ks0)
    wrapper_r.prepare_pool(k1, k_scale=ks1)
    wrapper_s.prepare_pool(k0, k_scale=ks0)
    wrapper_s.prepare_pool(k1, k_scale=ks1)

    run_kw0 = {"k_scale": ks0, **({"q_scale": qs0} if qs0 is not None else {})}
    run_kw1 = {"k_scale": ks1, **({"q_scale": qs1} if qs1 is not None else {})}

    out_r0 = wrapper_r.run(q0, w0, k0, **run_kw0).clone()
    out_r1 = wrapper_r.run(q1, w1, k1, **run_kw1).clone()
    out_s0 = wrapper_s.run(q0, w0, k0, **run_kw0).clone()
    out_s1 = wrapper_s.run(q1, w1, k1, **run_kw1).clone()
    torch.cuda.synchronize()

    # Exact tie-aware score-multiset parity on both layers (plan uses causal row ends [n-m+1 .. n])
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.arange(n - m + 1, n + 1, device="cuda", dtype=torch.int32)
    _assert_exact_topk(out_r0, scores0, starts, ends, top_k, sorted_asc=True)
    _assert_exact_topk(out_r1, scores1, starts, ends, top_k, sorted_asc=True)

    # Verify sorted score multisets match strategy='selective' 100% on both layers
    for layer_id, (sc, o_r, o_s) in enumerate(
        [(scores0, out_r0, out_s0), (scores1, out_r1, out_s1)]
    ):
        sr = torch.sort(torch.gather(sc, 1, o_r.long()), dim=1, descending=True).values
        ss = torch.sort(torch.gather(sc, 1, o_s.long()), dim=1, descending=True).values
        max_diff = (sr - ss).abs().max().item()
        assert max_diff <= 1e-4, f"Layer {layer_id} score-multiset diff {max_diff}"

    # CUDA Graph capture + replay determinism
    out_graph = torch.empty((m, top_k), device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        wrapper_r.run(q0, w0, k0, out=out_graph, **run_kw0)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        wrapper_r.run(q0, w0, k0, out=out_graph, **run_kw0)
    out_graph.fill_(-999)
    for _ in range(5):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_r0), "CUDA Graph replay drifted"


@_requires_sm100
@pytest.mark.parametrize("qkv_dtype", ["fp8", "mxfp4"])
def test_ratchet_all_tie_plateau_deterministic(qkv_dtype):
    """100% identical-score keys must produce 0 K4 and 0-drift deterministic replays."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    m, n, heads, top_k = 32, 32768, 32, 512
    if qkv_dtype == "fp8":
        q, k, weights, k_scale = _make_fp8_inputs(
            m, n, heads, seed=99, tie_fraction=1.0
        )
        q_scale = None
    else:
        q, k, weights, q_scale, k_scale = _make_mxfp4_inputs(
            m, n, heads, seed=99, tie_fraction=1.0
        )

    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    engine = RatchetTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        deterministic=True,
        sort=True,
    )
    ref = engine.run().clone()
    torch.cuda.synchronize()
    assert int(engine.recovery_queue[0].item()) == 0
    for _ in range(5):
        got = engine.run().clone()
        torch.cuda.synchronize()
        assert torch.equal(got, ref), "100% mass-tie deterministic replay drifted"
