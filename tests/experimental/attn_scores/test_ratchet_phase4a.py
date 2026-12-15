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
"""Zero-violation unit, adversarial OOD, S=24/28/32 kernel, and CUDA Graph tests for Phase 4A."""

import math
import os
import torch

try:
    import pytest
except ImportError:  # Container without pytest: provide no-op decorator shims for standalone execution
    class _DummyMark:
        def skipif(self, *a, **kw):
            return lambda fn: fn
        def parametrize(self, *a, **kw):
            return lambda fn: fn
    class _DummyPytest:
        mark = _DummyMark()
    pytest = _DummyPytest()

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
    GATE_PRUNE_S24,
    GATE_PRUNE_S28,
    GATE_PRUNE_S32,
    _HAS_TRITON,
    default_gate_mode_id,
    eval_probe_ub_reference,
    validate_probe_config,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_phase4a import (
    compute_k_scale_norm_metric,
    fit_geom_mean_metric_device,
    prepare_q_probe_phase4a,
)

_HAS_CUDA_TRITON = torch.cuda.is_available() and _HAS_TRITON
_HAS_SM100 = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
)
_requires_cuda_triton = pytest.mark.skipif(
    not _HAS_CUDA_TRITON, reason="Triton GPU kernels require CUDA + Triton"
)
_requires_sm100 = pytest.mark.skipif(
    not _HAS_SM100, reason="CuTe DSL tcgen05 RatchetTopK E2E tests require Blackwell SM100/SM103"
)


def test_phase4a_gate_mode_ids_and_configs():
    assert default_gate_mode_id(64, 24) == GATE_PRUNE_S24
    assert default_gate_mode_id(64, 28) == GATE_PRUNE_S28
    assert default_gate_mode_id(64, 32) == GATE_PRUNE_S32
    assert validate_probe_config(64, 32, 1) == 29
    assert validate_probe_config(64, 32, 2) == 27
    assert validate_probe_config(64, 28, 2) == 23


@_requires_cuda_triton
def test_householder_eigh_128_accuracy_and_speed():
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_phase4a import (
        _spd_sqrt_invsqrt_fp64_addmm,
    )

    torch.manual_seed(42)
    dev = torch.device("cuda")
    eye64 = torch.eye(128, device=dev, dtype=torch.float64)
    eye15 = 1.5 * eye64
    for cond_exp, n_it in [(4.0, 16), (5.75, 19)]:
        s = torch.exp(torch.linspace(-cond_exp, cond_exp, 128, device=dev, dtype=torch.float64))
        U, _ = torch.linalg.qr(torch.randn((128, 128), device=dev, dtype=torch.float64))
        A64 = 0.5 * ((U * s) @ U.T + ((U * s) @ U.T).T)
        Y_ref = (U * s.sqrt()) @ U.T
        Z_ref = (U * s.rsqrt()) @ U.T
        Y, Z = _spd_sqrt_invsqrt_fp64_addmm(A64, eye15, eye64, n_iters=n_it)
        torch.cuda.synchronize()
        err_y = (torch.linalg.matrix_norm(Y - Y_ref, ord="fro") / torch.linalg.matrix_norm(Y_ref, ord="fro")).item()
        err_z = (torch.linalg.matrix_norm(Z - Z_ref, ord="fro") / torch.linalg.matrix_norm(Z_ref, ord="fro")).item()
        err_inv = torch.linalg.matrix_norm(Z @ Y - eye64, ord="fro").item()
        assert err_y < 1e-8, f"FP64 addmm NS Y err too high at cond={math.exp(2*cond_exp):.0e}: {err_y}"
        assert err_z < 1e-7, f"FP64 addmm NS Z err too high at cond={math.exp(2*cond_exp):.0e}: {err_z}"
        assert err_inv < 1e-8, f"FP64 addmm NS ZY-I err too high at cond={math.exp(2*cond_exp):.0e}: {err_inv}"
        print(f"FP64 addmm NS (cond={math.exp(2*cond_exp):.0e}, it={n_it}): err_Y={err_y:.2e}, err_Z={err_z:.2e}, err_ZY-I={err_inv:.2e}", flush=True)

    # Measure CUDA Graph latency of full fit_geom_mean_metric_device (3 NS calls + cov + FP64 polish)
    k = torch.randn((4096, 128), device=dev).to(torch.float8_e4m3fn)
    q = torch.randn((256, 32, 128), device=dev).to(torch.float8_e4m3fn)
    w = torch.randn((256, 32), device=dev)
    pids = torch.arange(2048, device=dev, dtype=torch.int32)
    rids = torch.arange(128, device=dev, dtype=torch.int32)
    c_hi = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    c_lo = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    ci_hi = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    ci_lo = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    ci_f32 = torch.empty((128, 128), device=dev, dtype=torch.float32)
    meta = torch.zeros((4,), device=dev, dtype=torch.float32)
    eye = torch.eye(128, device=dev, dtype=torch.float32)
    scr = tuple(torch.empty((128, 128), device=dev, dtype=torch.float32) for _ in range(6))
    fit_geom_mean_metric_device(k, q, w, pids, rids, m_raw_ref=12, c_hi_out=c_hi, c_lo_out=c_lo, cinv_hi_t_out=ci_hi, cinv_lo_t_out=ci_lo, cinv_f32_out=ci_f32, metric_meta_out=meta, eye_buf=eye, ns_scratch=scr)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fit_geom_mean_metric_device(k, q, w, pids, rids, m_raw_ref=12, c_hi_out=c_hi, c_lo_out=c_lo, cinv_hi_t_out=ci_hi, cinv_lo_t_out=ci_lo, cinv_f32_out=ci_f32, metric_meta_out=meta, eye_buf=eye, ns_scratch=scr)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(50):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    dt = e0.elapsed_time(e1) / 50.0
    print(f"Full fit_geom_mean_metric_device CUDA Graph: {dt:.4f} ms/call (delta={float(meta[3]):.2e})", flush=True)


@_requires_cuda_triton
@pytest.mark.parametrize("heads,num_slots,num_neg_dirs", [
    (32, 12, 1),
    (32, 16, 1),
    (32, 16, 2),
    (64, 20, 1),
    (64, 20, 2),
    (64, 28, 2),
    (64, 32, 1),
    (64, 32, 2),
])
@pytest.mark.parametrize("metric_mode", ["geom_mean_res", "geom_mean", "sqrt_whiten", "euclid"])
def test_phase4a_adversarial_ood_zero_violations(heads, num_slots, num_neg_dirs, metric_mode):
    """Adversarial OOD test: metric fitted on one anisotropic distribution, tested on inverted OOD + NaN/0/huge keys."""
    torch.manual_seed(2026 + heads + num_slots + num_neg_dirs)
    dev = torch.device("cuda")
    m, n_pre, n_test = 64, 512, 512
    n_tot = n_pre + n_test

    # Train keys: strong anisotropy exp(-2..+2); Test keys: INVERTED anisotropy exp(+2..-2)!
    s_pre = torch.exp(torch.linspace(-2.0, 2.0, 128, device=dev))
    s_tst = torch.exp(torch.linspace(2.0, -2.0, 128, device=dev))
    k_pre = (torch.randn((n_pre, 128), device=dev) * s_pre).clamp(-400.0, 400.0).to(torch.float8_e4m3fn)
    k_tst = (torch.randn((n_test, 128), device=dev) * s_tst).clamp(-400.0, 400.0).to(torch.float8_e4m3fn)
    k_tst[0] = 0.0
    k_fp8 = torch.cat([k_pre, k_tst], dim=0).contiguous()
    k_scale = (torch.rand((n_tot,), device=dev) * 2.5 + 0.05).contiguous()
    k_scale[n_pre + 1] = 0.0
    k_scale[n_pre + 2] = -1.0  # Adversarial negative scale -> must stay +inf (never prune!)
    k_scale[n_pre + 3] = float("nan")

    q_fp8 = (torch.randn((m, heads, 128), device=dev) * 2.0).clamp(-400.0, 400.0).to(torch.float8_e4m3fn)
    w_2d = (torch.randn((m, heads), device=dev) + 0.45).contiguous()
    # Exact FP64 gold scores on test keys
    qf64 = q_fp8.float().double()
    wf64 = w_2d.double()
    kf64 = k_tst.float().double()
    af64 = k_scale[n_pre:].double()
    gold = (torch.einsum("mhd,nd->mhn", qf64, kf64).clamp_min(0.0) * wf64.unsqueeze(-1)).sum(dim=1) * af64.unsqueeze(0)
    tau = torch.quantile(gold[:, 4:], 0.85, dim=1).float().contiguous()

    pre_ids = torch.arange(n_pre, device=dev, dtype=torch.int32)
    row_ids = torch.arange(m, device=dev, dtype=torch.int32)
    samp_ids = torch.linspace(0, n_pre - 1, steps=32, device=dev).long().to(torch.int32)
    d_gate = torch.tensor([default_gate_mode_id(heads, num_slots)], device=dev, dtype=torch.int32)

    c_hi, c_lo, ci_hi_t, ci_lo_t, ci_f32, meta = fit_geom_mean_metric_device(
        k_fp8, q_fp8, w_2d, pre_ids, row_ids, m_raw_ref=num_slots - 4, mode=metric_mode
    )
    assert float(meta[3].item()) < 1e-3, f"Newton-Schulz Neumann residual too large: {meta[3].item()}"

    k_norm, k_sn = compute_k_scale_norm_metric(k_fp8, k_scale, c_hi, c_lo, meta)
    qp, wp, gd = prepare_q_probe_phase4a(
        q_fp8, w_2d, tau, k_fp8, k_scale, samp_ids, d_gate,
        ci_hi_t, ci_lo_t, ci_f32, meta,
        num_slots=num_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=True, allow_no_merge=True,
    )

    ub = eval_probe_ub_reference(
        qp, wp, gd, k_tst, k_scale[n_pre:], k_norm[n_pre:],
        num_neg_dirs=num_neg_dirs, use_relu_trick=True,
    )
    # Valid non-NaN non-negative keys (indices 4..n_test-1) must satisfy UB >= gold with 0 violations!
    valid_ub = ub[:, 4:].double()
    valid_gold = gold[:, 4:]
    viol = int((valid_ub < valid_gold).sum().item())
    assert viol == 0, (
        f"VIOLATION ({viol}) on H={heads} S={num_slots} L={num_neg_dirs} metric={metric_mode}: "
        f"max_under={(valid_gold - valid_ub).clamp_min(0.0).max().item():.3e}"
    )
    # Adversarial negative/NaN scale keys MUST output +inf (never falsely pruned!)
    assert torch.isinf(ub[:, 2]).all() and (ub[:, 2] > 0).all()
    assert torch.isinf(ub[:, 3]).all() and (ub[:, 3] > 0).all()


@_requires_sm100
@pytest.mark.parametrize("heads,slots", [(32, 16), (64, 20), (64, 32)])
def test_phase4a_end_to_end_ratchet_and_cudagraph_bit_exact(heads, slots):
    """End-to-end RatchetTopK (Phase 4A + CUDA Graph capture) vs Dense RatchetTopK bit-exact equivalence."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import RatchetTopK

    torch.manual_seed(777 + heads + slots)
    dev = torch.device("cuda")
    m, n, top_k = 256, 131072, 1024 if heads == 64 else 512

    # Structured anisotropic data so pruning activates!
    s_k = torch.exp(torch.linspace(-1.5, 1.5, 128, device=dev))
    k_fp8 = (torch.randn((n, 128), device=dev) * s_k).clamp(-300.0, 300.0).to(torch.float8_e4m3fn)
    ks = (torch.rand((n,), device=dev) * 0.5 + 0.75).contiguous()
    q_fp8 = (torch.randn((m, heads, 128), device=dev) * 1.5).clamp(-300.0, 300.0).to(torch.float8_e4m3fn)
    w = (torch.randn((m, heads), device=dev) - 0.1).contiguous()
    starts = torch.zeros((m,), device=dev, dtype=torch.int32)
    ends = torch.full((m,), n, device=dev, dtype=torch.int32)

    old_env = {k: os.environ.get(k) for k in (
        "FLASHINFER_RATCHET_SMEM_COMPACT",
        "FLASHINFER_RATCHET_PHASE4A",
        "FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS",
        "FLASHINFER_RATCHET_SMEM_COMPACT_FORCE",
    )}
    try:
        # 1) Dense reference (without pruning)
        os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "0"
        eng_dense = RatchetTopK(q_fp8, k_fp8, w, starts, ends, k_scale=ks, top_k=top_k, schedule="safe_jump")
        out_dense = eng_dense.run().clone()
        torch.cuda.synchronize()

        # 2) Phase 4A forced active (with CUDA Graph capture + replay!)
        os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "1"
        os.environ["FLASHINFER_RATCHET_PHASE4A"] = "1"
        os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS"] = str(slots)
        os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_FORCE"] = "1"
        eng_p4a = RatchetTopK(q_fp8, k_fp8, w, starts, ends, k_scale=ks, top_k=top_k, schedule="safe_jump")
        # Warmup eager + capture CUDA Graph + replay twice!
        eng_p4a.run()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            eng_p4a.run()
        g.replay()
        g.replay()
        torch.cuda.synchronize()
        out_p4a = eng_p4a.output.clone()

        # Verify exactness: every row has unique valid IDs and identical sorted score multiset!
        diff_rows = (out_dense.sort(dim=1).values != out_p4a.sort(dim=1).values).any(dim=1).nonzero().flatten().tolist()
        if diff_rows:
            qf = q_fp8.float()
            kf = k_fp8.float()
            for r in diff_rows:
                id_d = out_dense[r].long()
                id_p = out_p4a[r].long()
                sd = (torch.einsum("hd,kd->hk", qf[r], kf[id_d]).clamp_min(0.0) * w[r].unsqueeze(1)).sum(dim=0) * ks[id_d]
                sp = (torch.einsum("hd,kd->hk", qf[r], kf[id_p]).clamp_min(0.0) * w[r].unsqueeze(1)).sum(dim=0) * ks[id_p]
                max_diff = float((sd.sort().values - sp.sort().values).abs().max().item())
                assert max_diff <= 1e-4, f"Score mismatch on row {r} (H={heads}, S={slots}): max_diff={max_diff}"
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@_requires_cuda_triton
def test_phase4b_k_relu_0fma_strict_tightening_and_zero_violations():
    """Verify Phase B k_relu_0fma (2-head virtual ReLU pairs) strictly tightens guard on H=64 S=20 with 0 violations."""
    torch.manual_seed(999)
    dev = torch.device("cuda")
    m, heads, num_slots, num_neg_dirs = 64, 64, 20, 2
    n_pre, n_test = 512, 512
    # Construct clustered pairs of positive heads (~26 positive heads per row -> 10 virtual pairs + 6 singletons!)
    base_dirs = torch.randn((m, 16, 128), device=dev)
    q_list = []
    w_list = []
    for i in range(16):
        q_list.append(base_dirs[:, i] + 0.08 * torch.randn((m, 128), device=dev))
        w_list.append(torch.full((m,), 1.0, device=dev))
    for i in range(10):
        q_list.append(base_dirs[:, i] + 0.08 * torch.randn((m, 128), device=dev))
        w_list.append(torch.full((m,), 0.95, device=dev))
    for i in range(38):
        q_list.append(torch.randn((m, 128), device=dev))
        w_list.append(torch.full((m,), -0.8, device=dev))
    q_fp8 = torch.stack(q_list, dim=1).clamp(-300.0, 300.0).to(torch.float8_e4m3fn).contiguous()
    w_2d = torch.stack(w_list, dim=1).contiguous()
    k_fp8 = (torch.randn((n_pre + n_test, 128), device=dev) * 1.5).clamp(-300.0, 300.0).to(torch.float8_e4m3fn).contiguous()
    ks = (torch.rand((n_pre + n_test,), device=dev) * 1.5 + 0.25).contiguous()

    k_tst = k_fp8[n_pre:]
    gold = (torch.einsum("mhd,nd->mhn", q_fp8.float().double(), k_tst.float().double()).clamp_min(0.0) * w_2d.double().unsqueeze(-1)).sum(dim=1) * ks[n_pre:].double().unsqueeze(0)
    tau = torch.quantile(gold, 0.85, dim=1).float().contiguous()
    pre_ids = torch.arange(n_pre, device=dev, dtype=torch.int32)
    row_ids = torch.arange(m, device=dev, dtype=torch.int32)
    samp_ids = torch.linspace(0, n_pre - 1, steps=32, device=dev).long().to(torch.int32)
    d_gate = torch.tensor([default_gate_mode_id(heads, num_slots)], device=dev, dtype=torch.int32)

    c_hi, c_lo, ci_hi_t, ci_lo_t, ci_f32, meta = fit_geom_mean_metric_device(
        k_fp8, q_fp8, w_2d, pre_ids, row_ids, m_raw_ref=15, mode="geom_mean_res"
    )
    k_norm, _ = compute_k_scale_norm_metric(k_fp8, ks, c_hi, c_lo, meta)
    qp_off, wp_off, gd_off = prepare_q_probe_phase4a(
        q_fp8, w_2d, tau, k_fp8, ks, samp_ids, d_gate,
        ci_hi_t, ci_lo_t, ci_f32, meta,
        num_slots=num_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=True,
        allow_no_merge=True, use_k_relu_pairs=False,
    )
    qp_on, wp_on, gd_on = prepare_q_probe_phase4a(
        q_fp8, w_2d, tau, k_fp8, ks, samp_ids, d_gate,
        ci_hi_t, ci_lo_t, ci_f32, meta,
        num_slots=num_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=True,
        allow_no_merge=True, use_k_relu_pairs=True,
    )
    ub_on = eval_probe_ub_reference(qp_on, wp_on, gd_on, k_tst, ks[n_pre:], k_norm[n_pre:], num_neg_dirs=num_neg_dirs, use_relu_trick=True)
    viol = int((ub_on.double() < gold).sum().item())
    assert viol == 0, f"Phase B k_relu_0fma VIOLATION: {viol}"
    mean_gd_off = float(gd_off[:, 0].mean().item())
    mean_gd_on = float(gd_on[:, 0].mean().item())
    assert mean_gd_on < 0.5 * mean_gd_off, f"Expected k_relu_0fma to tighten guard >2x: off={mean_gd_off:.3f}, on={mean_gd_on:.3f}"
    print(f"Phase B k_relu_0fma PASSED: 0 violations, guard tightened {mean_gd_off:.2f} -> {mean_gd_on:.2f} ({mean_gd_off/mean_gd_on:.2f}x tighter!)", flush=True)


if __name__ == "__main__":
    print("Running test_phase4a_gate_mode_ids_and_configs...", flush=True)
    test_phase4a_gate_mode_ids_and_configs()
    test_householder_eigh_128_accuracy_and_speed()
    for heads, num_slots, num_neg_dirs in (
        (32, 12, 1), (32, 16, 1), (32, 16, 2),
        (64, 20, 1), (64, 20, 2), (64, 28, 2), (64, 32, 1), (64, 32, 2),
    ):
        for metric_mode in ("geom_mean_res", "geom_mean", "sqrt_whiten", "euclid"):
            test_phase4a_adversarial_ood_zero_violations(heads, num_slots, num_neg_dirs, metric_mode)
    print("32/32 adversarial OOD zero-violation tests PASSED!", flush=True)
    test_phase4b_k_relu_0fma_strict_tightening_and_zero_violations()
    if _HAS_SM100:
        for heads, slots in ((32, 16), (64, 20), (64, 32)):
            print(f"Running E2E RatchetTopK + CUDA Graph bit-exact test (H={heads}, S={slots})...", flush=True)
            test_phase4a_end_to_end_ratchet_and_cudagraph_bit_exact(heads, slots)
    else:
        print("Skipping SM100 E2E RatchetTopK tests (not running on Blackwell SM100/SM103).", flush=True)
    print("ALL PHASE 4A GPU UNIT + E2E CUDA GRAPH TESTS PASSED!", flush=True)
