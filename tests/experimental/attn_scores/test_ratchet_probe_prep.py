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
"""Unit, 0-violation numerical audit, and CUDA Graph tests for M1 Q_probe prep & W2 gate."""

import pytest
import torch

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
    GATE_DENSE,
    GATE_PRUNE_S8,
    GATE_PRUNE_S12,
    GATE_PRUNE_S16,
    GATE_PRUNE_S20,
    GATE_STATS_LEN,
    _HAS_TRITON,
    check_npos_shortcircuit,
    compute_k_norm,
    default_gate_mode_id,
    eval_probe_ub_reference,
    eval_w2_online_gate,
    exact_stage1_umma_shape,
    make_w02_sample_key_ids,
    prepare_q_probe,
    stage1_cost_ratio,
    validate_probe_config,
)

_HAS_CUDA_TRITON = torch.cuda.is_available() and _HAS_TRITON
_requires_cuda_triton = pytest.mark.skipif(
    not _HAS_CUDA_TRITON,
    reason="Triton GPU kernels require CUDA + Triton",
)


# ---------------------------------------------------------------------------
# CPU-only configuration & roofline contract tests
# ---------------------------------------------------------------------------


def test_exact_stage1_umma_shapes():
    assert exact_stage1_umma_shape(16, 4) == (16, 256, 1.0)
    assert exact_stage1_umma_shape(20, 4) == (12, 240, 240.0 / 256.0)
    assert exact_stage1_umma_shape(8, 4) == (32, 256, 1.0)
    assert exact_stage1_umma_shape(12, 4) == (20, 240, 240.0 / 256.0)
    assert exact_stage1_umma_shape(16, 4)[1] == 256
    assert stage1_cost_ratio(64, 16, 4) == pytest.approx(0.28, rel=1e-6)
    assert stage1_cost_ratio(64, 20, 4) == pytest.approx((20 / 64) / (240 / 256) * 1.12, rel=1e-6)
    assert default_gate_mode_id(64, 16) == GATE_PRUNE_S16
    assert default_gate_mode_id(64, 20) == GATE_PRUNE_S20
    assert default_gate_mode_id(32, 8) == GATE_PRUNE_S8
    assert default_gate_mode_id(32, 12) == GATE_PRUNE_S12


def test_validate_probe_config():
    assert validate_probe_config(64, 20, 2) == 15
    assert validate_probe_config(64, 16, 2) == 11
    assert validate_probe_config(64, 16, 1) == 13
    assert validate_probe_config(32, 12, 2) == 7
    assert validate_probe_config(32, 12, 1) == 9
    assert validate_probe_config(32, 8, 2) == 3
    with pytest.raises(ValueError):
        validate_probe_config(16, 8, 2)
    with pytest.raises(ValueError):
        validate_probe_config(32, 5, 2)


# ---------------------------------------------------------------------------
# Helpers for GPU exactness tests
# ---------------------------------------------------------------------------


def _exact_fp32_scores(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, k_scale: torch.Tensor) -> torch.Tensor:
    torch.backends.cuda.matmul.allow_tf32 = False
    dots = torch.einsum("mhd,nd->mhn", q.float(), k.float())
    return (torch.relu(dots) * w.float().unsqueeze(-1)).sum(dim=1) * k_scale.float().unsqueeze(0)


def _make_aniso_fp8_fixture(m: int, h: int, n: int, *, seed: int = 42, neg_bias: float = -0.15):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k_raw = torch.randn((n, 128), generator=gen, device="cuda") * 0.4
    q_raw = torch.randn((m, h, 128), generator=gen, device="cuda") * 0.4
    cone = torch.randn((1, 64), generator=gen, device="cuda") * 0.8
    k_raw[:, 64:] += cone
    q_raw[:, :, 64:] += cone.unsqueeze(0) * (torch.randn((m, h, 1), generator=gen, device="cuda") * 0.25 + 0.5)
    q = q_raw.to(torch.float8_e4m3fn)
    k = k_raw.to(torch.float8_e4m3fn)
    w = torch.randn((m, h), generator=gen, device="cuda", dtype=torch.float32) * 0.5 + neg_bias
    ks = torch.rand((n,), generator=gen, device="cuda", dtype=torch.float32) * 0.6 + 0.7
    scores = _exact_fp32_scores(q, k, w, ks)
    tau = torch.quantile(scores, 0.98, dim=1).to(torch.float32)
    return q, k, w, ks, tau, scores


# ---------------------------------------------------------------------------
# GPU / Triton correctness & 0-violation tests
# ---------------------------------------------------------------------------


@_requires_cuda_triton
def test_compute_k_norm_outward_exact():
    gen = torch.Generator(device="cuda").manual_seed(123)
    k = (torch.randn((4096, 128), generator=gen, device="cuda") * 2.0).to(torch.float8_e4m3fn)
    # Include exact zero row and max-magnitude row
    k[0].zero_()
    k[1].fill_(448.0)
    kn = compute_k_norm(k)
    exact = k.double().norm(dim=-1)
    assert kn.dtype == torch.float32
    assert (kn.double() >= exact).all(), "k_norm must round outward (>= exact FP64 norm)"
    assert float(kn[0].item()) == 0.0
    rel_err = ((kn.double()[1:] - exact[1:]) / exact[1:].clamp_min(1e-30)).max().item()
    assert rel_err < 5e-6


@_requires_cuda_triton
def test_npos_shortcircuit_thresholds():
    m, h = 512, 32
    d_mode = torch.full((1,), -1, device="cuda", dtype=torch.int32)
    d_stats = torch.zeros((GATE_STATS_LEN,), device="cuda", dtype=torch.int32)

    # 72% positive -> must bypass to GATE_DENSE
    w_high = torch.ones((m, h), device="cuda", dtype=torch.float32)
    w_high[:, :9] = -1.0  # 23/32 = 71.875% positive
    check_npos_shortcircuit(w_high, d_mode, d_stats, heads=h, num_slots=16, max_pos_frac=0.65)
    assert int(d_mode.item()) == GATE_DENSE
    assert int(d_stats[2].item()) * h == int(d_stats[3].item()) * 23

    # 40% positive -> must enable pruning mode
    w_low = torch.full((m, h), -1.0, device="cuda", dtype=torch.float32)
    w_low[:, :13] = 1.0  # 13/32 = 40.625% positive
    check_npos_shortcircuit(w_low, d_mode, d_stats, heads=h, num_slots=16, max_pos_frac=0.65)
    assert int(d_mode.item()) == GATE_PRUNE_S16


@_requires_cuda_triton
@pytest.mark.parametrize(
    ("heads", "num_slots", "num_neg_dirs", "use_relu_trick"),
    [
        (64, 16, 2, False),
        (64, 16, 2, True),
        (64, 20, 2, False),
        (64, 20, 2, True),
        (64, 16, 1, False),
        (32, 8, 2, False),
        (32, 12, 2, False),
        (32, 12, 1, False),
        (32, 16, 2, True),
    ],
)
def test_prepare_q_probe_zero_violations(heads, num_slots, num_neg_dirs, use_relu_trick):
    """Strict 0-violation audit across all production (H, S, L, relu_trick) configs."""
    m, n = 64, 4096
    q, k, w, ks, tau, exact_scores = _make_aniso_fp8_fixture(m, heads, n, seed=77 + num_slots)
    k_norm = compute_k_norm(k)
    prefix_tiles = torch.arange(n // 256, device="cuda", dtype=torch.int32)
    samp_ids = make_w02_sample_key_ids(prefix_tiles, num_samples=64)
    d_mode = torch.tensor([default_gate_mode_id(heads, num_slots)], device="cuda", dtype=torch.int32)

    q_probe, w_probe, guard = prepare_q_probe(
        q,
        w,
        tau,
        k,
        ks,
        samp_ids,
        d_mode,
        num_slots=num_slots,
        num_neg_dirs=num_neg_dirs,
        use_relu_trick=use_relu_trick,
    )
    ub = eval_probe_ub_reference(
        q_probe,
        w_probe,
        guard,
        k,
        ks,
        k_norm,
        num_neg_dirs=num_neg_dirs,
        use_relu_trick=use_relu_trick,
    )
    violations = int((ub < exact_scores).sum().item())
    assert violations == 0, f"Bound violated on {violations} pairs!"
    # Sanity check: bound should actively prune non-trivial keys on anisotropic input
    if (heads == 64 and num_slots == 20) or (heads == 32 and num_slots == 16):
        surv_rate = float((~(ub < tau.unsqueeze(1))).float().mean().item())
        assert surv_rate < 0.85, f"Expected active pruning, got survival={surv_rate:.3f}"


@_requires_cuda_triton
def test_prepare_q_probe_adversarial_edge_cases():
    """Verify 0 violations on all-positive, all-negative, zero-key, NaN/Inf, and negative-scale rows."""
    m, h, n, s = 32, 64, 1024, 20
    q, k, w, ks, tau, _ = _make_aniso_fp8_fixture(m, h, n, seed=999)

    # Row 0: all positive weights; Row 1: all negative weights; Row 2: only 3 positive (< m_raw=15)
    w[0] = w[0].abs() + 0.1
    w[1] = -(w[1].abs() + 0.1)
    w[2] = -(w[2].abs() + 0.1)
    w[2, :3] = 0.5
    # Row 3: NaN weight; Row 4: Inf threshold; Row 5: extreme weight
    w[3, 7] = float("nan")
    tau[4] = float("inf")
    w[5, 0] = 1e25
    # Key 0: exact zero key; Key 1: negative k_scale; Key 2: NaN k_scale
    k[0].zero_()
    ks[1] = -1.5
    ks[2] = float("nan")

    k_norm = compute_k_norm(k)
    prefix_tiles = torch.arange(n // 256, device="cuda", dtype=torch.int32)
    samp_ids = make_w02_sample_key_ids(prefix_tiles, num_samples=64)
    d_mode = torch.tensor([GATE_PRUNE_S20], device="cuda", dtype=torch.int32)

    q_probe, w_probe, guard = prepare_q_probe(
        q, w, tau, k, ks, samp_ids, d_mode, num_slots=s, num_neg_dirs=2
    )
    # Defensively flagged rows must carry +inf guard
    assert torch.isinf(guard[3, 0]) and torch.isinf(guard[4, 0]) and torch.isinf(guard[5, 0])

    ub = eval_probe_ub_reference(q_probe, w_probe, guard, k, ks, k_norm, num_neg_dirs=2)
    # Negative/NaN k_scale keys must force +inf survival across all rows
    assert torch.isinf(ub[:, 1]).all() and torch.isinf(ub[:, 2]).all()
    # Flagged rows must survive on all keys (including zero key k[0]!)
    assert torch.isinf(ub[3]).all() and torch.isinf(ub[4]).all() and torch.isinf(ub[5]).all()

    # Exact 0-violation check on all valid rows x valid keys (including all-pos, all-neg, n_pos<m_raw, zero key)
    valid_rows = [0, 1, 2] + list(range(6, m))
    valid_keys = [0] + list(range(3, n))
    exact_sub = _exact_fp32_scores(q[valid_rows], k[valid_keys], w[valid_rows], ks[valid_keys])
    ub_sub = ub[valid_rows][:, valid_keys]
    assert int((ub_sub < exact_sub).sum().item()) == 0


@_requires_cuda_triton
def test_w2_online_gate_and_cuda_graph_capture():
    """Verify W2 online gate accuracy and 100% zero-host-sync CUDA Graph capture & replay."""
    m, h, n, s = 128, 64, 16384, 20
    q, k, w, ks, tau, _ = _make_aniso_fp8_fixture(m, h, n, seed=2026)
    k_norm = compute_k_norm(k)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    w2_tiles = torch.arange(n // 256, device="cuda", dtype=torch.int32)
    samp_ids = make_w02_sample_key_ids(w2_tiles, num_samples=64)

    d_mode = torch.zeros((1,), device="cuda", dtype=torch.int32)
    d_stats = torch.zeros((GATE_STATS_LEN,), device="cuda", dtype=torch.int32)
    q_probe = torch.empty((m, s, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.empty((m, s), device="cuda", dtype=torch.float32)
    guard = torch.empty((m, 2), device="cuda", dtype=torch.float32)
    scratch = torch.empty((m, 4), device="cuda", dtype=torch.float32)
    coeff = torch.empty((m, 2, h), device="cuda", dtype=torch.float32)

    def _run_m1():
        check_npos_shortcircuit(w, d_mode, d_stats, heads=h, num_slots=s, max_pos_frac=0.65)
        prepare_q_probe(
            q, w, tau, k, ks, samp_ids, d_mode,
            num_slots=s, num_neg_dirs=2,
            q_probe_out=q_probe, w_probe_out=w_probe, guard_out=guard,
            scratch_out=scratch, coeff_out=coeff,
        )
        eval_w2_online_gate(
            q_probe, w_probe, guard, tau, starts, ends, k, ks, k_norm, w2_tiles,
            d_mode, d_stats, heads=h, num_slots=s, num_neg_dirs=2, group_size=4,
            num_sample_groups=16, num_sample_tiles=16,
        )

    # Warmup outside capture
    _run_m1()
    torch.cuda.synchronize()

    # Capture entire M1 pipeline inside a CUDA Graph (would raise if ANY host sync exists!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_m1()
    g.replay()
    torch.cuda.synchronize()

    n_surv = int(d_stats[0].item())
    n_vis = int(d_stats[1].item())
    assert n_vis > 0
    assert 0 <= n_surv <= n_vis
    assert int(d_mode.item()) in (GATE_DENSE, GATE_PRUNE_S20)


@_requires_cuda_triton
def test_h32_width_gate_replay():
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        select_h32_width,
    )

    def scalar():
        return torch.zeros(1, device="cuda", dtype=torch.int32)

    small, small_l1, small_l2, mode, large_l1, large_l2, w2 = [scalar() for _ in range(7)]
    small_stats = torch.zeros(2, device="cuda", dtype=torch.int32)
    stats = torch.zeros_like(small_stats)
    gate_f32 = torch.zeros(1, device="cuda")
    gather_four = scalar()
    args = (small, small_l1, small_l2, small_stats, mode, large_l1, large_l2, stats, gate_f32, w2, gather_four)
    select_h32_width(*args, 8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select_h32_width(*args, 8)

    # Reuse the captured graph with small, large, inherited W2 and dense decisions.
    for small_mode, large_mode, inherited, small_hits, large_hits, expected in (
        (GATE_PRUNE_S8, GATE_PRUNE_S16, 0, 2, 4, GATE_PRUNE_S8),
        (GATE_PRUNE_S8, GATE_PRUNE_S16, 0, 8, 2, GATE_PRUNE_S16),
        (GATE_PRUNE_S8, GATE_PRUNE_S16, GATE_PRUNE_S16, 1, 4, GATE_PRUNE_S16),
        (GATE_DENSE, GATE_DENSE, 0, 0, 0, GATE_DENSE),
        (GATE_PRUNE_S8, GATE_DENSE, 0, 1, 0, GATE_PRUNE_S8),
    ):
        small.fill_(small_mode)
        small_l1.fill_(small_mode)
        small_l2.zero_()
        mode.fill_(large_mode)
        large_l1.zero_()
        large_l2.fill_(large_mode)
        w2.fill_(inherited)
        gate_f32.fill_(large_mode)
        small_stats[0], small_stats[1] = small_hits, 100
        stats[0], stats[1] = large_hits, 100
        graph.replay()
        assert mode.item() == gate_f32.item() == expected
        assert stats.tolist() == [small_hits if expected == GATE_PRUNE_S8 else large_hits, 100]
        assert small_l1.item() == (small_mode if expected == GATE_PRUNE_S8 else 0)
        assert large_l2.item() == (large_mode if expected == GATE_PRUNE_S16 else 0)
        assert gather_four.item() == (large_mode if expected == GATE_PRUNE_S16 else 0)
        assert small.item() == (small_mode if expected == GATE_PRUNE_S8 else 0)


@_requires_cuda_triton
def test_retained_prefix_ids_filter_and_gate():
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        prepare_retained_prefix_samples,
    )
    m, n, top, banks, span = 19, 768, 512, 8, 72
    uniform = torch.arange(32, dtype=torch.int32, device="cuda")
    starts = torch.arange(m, dtype=torch.int32, device="cuda") + 15
    ends = 710 - 2 * starts
    prefix = torch.tensor([1, 0, 1], dtype=torch.uint8, device="cuda")
    bank = torch.full((m, 8+banks*span), -1, dtype=torch.int64, device="cuda")
    rank = torch.arange(16, device="cuda") * top // 16 + top // 32
    take = top // banks
    offset = 8 + (rank // take)*span + rank % take
    candidates = torch.tensor([35, -1, 266, 701, 674, 514, 1055, 23]*2, device="cuda")
    bank[:,offset] = (123 << 32) | (candidates & 0xffffffff)
    out = torch.full((m,32), -5, device="cuda", dtype=torch.int32)
    gate = torch.zeros(1,device="cuda",dtype=torch.int32)
    def run():
        prepare_retained_prefix_samples(bank,starts,ends,prefix,uniform,gate,out,
                                        num_keys=n,top_k=top,banks=banks,bank_span=span)
    run()
    assert (out == -5).all()
    gate.fill_(1)
    run()
    valid = (candidates >= starts[:,None]) & (candidates < ends[:,None])
    valid &= prefix[candidates.clamp(0,n-1)//256].bool()
    want = torch.where(valid,candidates[None,:].int(),uniform[None,1::2])
    torch.testing.assert_close(out[:,1::2],want)
    torch.testing.assert_close(out[:,::2],uniform[None,::2].expand(m,16))


@_requires_cuda_triton
@pytest.mark.parametrize("dirs", [1, 2])
def test_per_row_probe_samples_follow_input_row(dirs):
    torch.manual_seed(721)
    m, heads, n, s = 5, 32, 256, 16
    fp8 = torch.float8_e4m3fn
    q = torch.randn((m,heads,128),device="cuda").to(fp8)
    w = torch.randn((m,heads),device="cuda")
    tau = torch.rand(m,device="cuda")
    k = torch.randn((n,128),device="cuda").to(fp8)
    ks = torch.rand(n,device="cuda")
    gate = torch.ones(1,device="cuda",dtype=torch.int32)
    sample = torch.randint(n,(m,40),device="cuda",dtype=torch.int32)[:,:32]
    subset = torch.tensor([4,1,3],device="cuda",dtype=torch.int32)
    opts = dict(num_slots=s,num_neg_dirs=dirs,use_relu_trick=True)
    packed = prepare_q_probe(q,w,tau,k,ks,sample,gate,**opts)
    partial = prepare_q_probe(q,w,tau,k,ks,sample,gate,row_ids=subset,**opts)
    for row in (4,1,3):
        one = prepare_q_probe(q[row:row+1],w[row:row+1],tau[row:row+1],
                              k,ks,sample[row].contiguous(),gate,**opts)
        for i in range(3):
            expected = one[i].view(torch.uint8)
            assert torch.equal(packed[i][row:row+1].view(torch.uint8),expected)
            assert torch.equal(partial[i][row:row+1].view(torch.uint8),expected)
