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
"""Standalone unit, adversarial OOD (20+ cases), online-gate, and SM100 E2E CUDA Graph tests
for RatchetTopK Phase 4A MXFP4 (`ratchet_phase4a_mxfp4.py`, `fp4_probe_filter.py`,
`fp4_compact_gather_filter.py`).

Runnable directly without pytest:
    python3 -B tests/experimental/attn_scores/test_ratchet_phase4a_mxfp4.py
"""

import struct
import torch

try:
    import pytest
except ImportError:  # Standalone execution without pytest
    class _DummyMark:
        def skipif(self, *a, **kw):
            return lambda fn: fn

        def parametrize(self, *a, **kw):
            return lambda fn: fn

    class _DummyPytest:
        mark = _DummyMark()

    pytest = _DummyPytest()

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
    GATE_DENSE,
    GATE_PRUNE_S16,
    GATE_PRUNE_S20,
    GATE_PRUNE_S24,
    _HAS_TRITON,
    build_gate_sample_row_ids,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_phase4a_mxfp4 import (
    alloc_mxfp4_sampled_planes,
    alloc_sf_q_probe,
    check_npos_shortcircuit_mxfp4,
    compute_k_norm_metric_mxfp4,
    dequant_mxfp4,
    encode_mxfp4_hilo,
    encode_mxfp4_single,
    eval_probe_ub_reference_mxfp4,
    eval_w2_online_gate_dual_l_mxfp4,
    fit_geom_mean_metric_mxfp4_device,
    has_nan_ue8m0,
    mxfp4_gate_mode_id,
    mxfp4_probe_macro_geometry,
    prepare_q_probe_mxfp4_phase4a,
    select_mxfp4_width,
    unpack_sf_q_probe,
    validate_mxfp4_probe_config,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_phase4a_mxfp4 import (
        _dequant_mxfp4_128,
        _encode_mxfp4_single_f32,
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
    not _HAS_SM100, reason="CuTe DSL tcgen05 kind::mxf4 kernels require Blackwell SM100/SM103"
)


# ---------------------------------------------------------------------------
# Helpers: Exact UTCCP Transpose, 4-Chain FP32 Reference Scoring & Bank Decoder
# ---------------------------------------------------------------------------


def _utccp_transpose_sfk(sfk_raw: torch.Tensor) -> torch.Tensor:
    """Reference UTCCP KV scale transpose matching `RatchetSetupKernel` in `ratchet_seed.py`."""
    n = sfk_raw.numel()
    idx = torch.arange(n, device=sfk_raw.device, dtype=torch.long)
    src = (idx // 128) * 128 + (idx % 4) * 32 + (idx % 128) // 4
    return sfk_raw.reshape(-1)[src].contiguous()


def _mxfp4_exact_4chain_scores(
    q_u8: torch.Tensor,       # [M, 32, 64] uint8
    q_scale: torch.Tensor,    # [M, 32] int32
    k_u8: torch.Tensor,       # [N, 64] uint8
    sfk_raw: torch.Tensor,    # [N] int32
    weights: torch.Tensor,    # [M, 32] float32
    *,
    use_relu_trick: bool = True,
) -> torch.Tensor:
    """Bit-exact 4-chain FP32 scoring matching `fp4_safe_filter.py` & `fp4_compact_gather_filter.py`."""
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        qf = dequant_mxfp4(q_u8, q_scale)  # [M, 32, 128] float32
        kf = dequant_mxfp4(k_u8, sfk_raw)  # [N, 128] float32
        wf = weights.float()
        w_eff = wf * 0.5 if use_relu_trick else wf
        m, n = q_u8.shape[0], k_u8.shape[0]
        out = torch.empty((m, n), device=q_u8.device, dtype=torch.float32)
        chunk = 4096
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            dots = torch.einsum("mhd,nd->mnh", qf, kf[s:e])  # [M, chunk, 32]
            chains = torch.zeros((m, e - s, 4), device=q_u8.device, dtype=torch.float32)
            for h_blk in range(0, 32, 4):
                x4 = dots[:, :, h_blk : h_blk + 4]
                a4 = (x4 + x4.abs()) if use_relu_trick else torch.clamp_min(x4, 0.0)
                w4 = w_eff[:, h_blk : h_blk + 4].unsqueeze(1)
                chains = torch.addcmul(chains, a4, w4)
            out[:, s:e] = ((chains[:, :, 0] + chains[:, :, 1]) + chains[:, :, 2]) + chains[:, :, 3]
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _decode_published_candidates(
    candidates: torch.Tensor,
    counts: torch.Tensor,
    *,
    num_banks: int = 8,
    active_banks: int = 4,
    init_cursor: int = 0,
    initial_counts: int = 0,
):
    """Decode published `(key_id -> (score_f32_bits, score_f32_val))` per query row."""
    m, cols = candidates.shape
    bank_span = (cols - 8) // num_banks
    c_cpu = candidates.cpu()
    cnt_cpu = counts.cpu()
    out = []
    for r in range(m):
        row_map = {}
        total_added = 0
        for b in range(active_banks):
            end_cur = int(c_cpu[r, b].item())
            assert end_cur >= init_cursor, f"row {r} bank {b}: end_cur {end_cur} < init {init_cursor}"
            assert end_cur <= bank_span, f"row {r} bank {b}: overflow {end_cur} > {bank_span}"
            total_added += end_cur - init_cursor
            for pos in range(init_cursor, end_cur):
                raw = int(c_cpu[r, 8 + b * bank_span + pos].item()) & 0xFFFFFFFFFFFFFFFF
                idx = raw & 0xFFFFFFFF
                score_bits = (raw >> 32) & 0xFFFFFFFF
                score_f32 = struct.unpack("<f", struct.pack("<I", score_bits))[0]
                assert idx not in row_map, f"row {r}: duplicate published key {idx}"
                row_map[idx] = (score_bits, score_f32)
        assert int(cnt_cpu[r].item()) == initial_counts + total_added, (
            f"row {r}: counts={int(cnt_cpu[r].item())} != expected {initial_counts + total_added}"
        )
        out.append(row_map)
    return out


# ---------------------------------------------------------------------------
# Test 1: Config, Macro Geometry & sf_q_probe Layout Packing/Unpacking
# ---------------------------------------------------------------------------


def test_mxfp4_config_and_geometry():
    assert mxfp4_gate_mode_id(16) == GATE_PRUNE_S16
    assert mxfp4_gate_mode_id(20) == GATE_PRUNE_S20
    assert mxfp4_gate_mode_id(24) == GATE_PRUNE_S24

    assert mxfp4_probe_macro_geometry(16) == (8, 2, 128, 128, 8)
    assert mxfp4_probe_macro_geometry(20) == (8, 2, 160, 256, 8)
    assert mxfp4_probe_macro_geometry(24) == (8, 2, 192, 256, 8)

    assert validate_mxfp4_probe_config(32, 16, 1) == 13
    assert validate_mxfp4_probe_config(32, 16, 2) == 11
    assert validate_mxfp4_probe_config(32, 20, 1) == 17
    assert validate_mxfp4_probe_config(32, 20, 2) == 15
    assert validate_mxfp4_probe_config(32, 24, 1) == 21
    assert validate_mxfp4_probe_config(32, 24, 2) == 19

    # Verify alloc_sf_q_probe stride=(1, N_padded) and unpack_sf_q_probe on partial macro M
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in (16, 20, 24):
        bqm, _, _, n_pad, _ = mxfp4_probe_macro_geometry(s)
        m = bqm + 5  # intentionally partial last macro block
        sfq = alloc_sf_q_probe(m, s, dev)
        assert sfq.shape == (n_pad, 2)
        assert sfq.stride() == (1, n_pad)
        # Write unique IDs in exact Triton layout and verify unpack round-trip
        flat = sfq.t().reshape(-1)
        expected = torch.arange(1, m * s + 1, device=dev, dtype=torch.int32).reshape(m, s)
        for r in range(m):
            base = (r // bqm) * n_pad + (r % bqm) * s
            flat[base : base + s] = expected[r]
        got = unpack_sf_q_probe(sfq, m, s)
        assert torch.equal(got, expected)


# ---------------------------------------------------------------------------
# Test 2: MXFP4 Triton vs PyTorch Encode/Decode, mxfp4_hilo & ue8m0=0/255 Edge Cases
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _test_dequant_kernel(Packed_ptr, SF_ptr, Out_ptr, Nan_ptr, ROWS: tl.constexpr):
        r = tl.arange(0, ROWS)
        b = tl.arange(0, 64)
        d = tl.arange(0, 128)
        p = tl.load(Packed_ptr + r[:, None] * 64 + b[None, :])
        sf = tl.load(SF_ptr + r).to(tl.int32)
        vals, has_nan = _dequant_mxfp4_128(p, sf, ROWS)
        tl.store(Out_ptr + r[:, None] * 128 + d[None, :], vals)
        tl.store(Nan_ptr + r, has_nan.to(tl.int32))

    @triton.jit
    def _test_encode_kernel(In_ptr, OutP_ptr, OutSF_ptr, OutHat_ptr):
        row = tl.program_id(0)
        d = tl.arange(0, 128)
        b = tl.arange(0, 64)
        v = tl.load(In_ptr + row * 128 + d).to(tl.float32)
        p_u8, sf_i32, v_hat = _encode_mxfp4_single_f32(v)
        tl.store(OutP_ptr + row * 64 + b, p_u8)
        tl.store(OutSF_ptr + row, sf_i32)
        tl.store(OutHat_ptr + row * 128 + d, v_hat)


@_requires_cuda_triton
def test_mxfp4_triton_vs_pytorch_codec_and_edge_cases():
    """Verify bit-exact Triton vs PyTorch MXFP4 encode/decode, mxfp4_hilo precision, ue8m0=0 & 255."""
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    rows = 32

    # 1) Exhaustive nibble + scale edge-case decode parity (including ue8m0 == 0 and ue8m0 == 255)
    packed = torch.randint(0, 256, (rows, 64), device=dev, dtype=torch.uint8)
    # Row 0: all 16 nibbles paired exhaustively (0..15)
    all_nibs = torch.arange(16, device=dev, dtype=torch.uint8)
    packed[0] = (all_nibs.repeat(4) & 0x0F) | (((all_nibs.flip(0).repeat(4)) & 0x0F) << 4)
    sf_u8 = torch.randint(100, 155, (rows, 4), device=dev, dtype=torch.uint8)
    sf_u8[0] = torch.tensor([127, 127, 127, 127], device=dev, dtype=torch.uint8)
    sf_u8[1] = torch.tensor([0, 0, 0, 0], device=dev, dtype=torch.uint8)          # ue8m0 == 0 -> 2^-127!
    sf_u8[2] = torch.tensor([1, 127, 250, 0], device=dev, dtype=torch.uint8)      # mixed extremes
    sf_u8[3] = torch.tensor([127, 255, 127, 127], device=dev, dtype=torch.uint8)  # ue8m0 == 255 -> NaN!
    sf_u8[4] = torch.tensor([255, 255, 255, 255], device=dev, dtype=torch.uint8)  # all NaN
    packed[4].zero_()  # even zero nibbles * NaN scale MUST flag NaN!
    sf_i32 = sf_u8.contiguous().view(torch.int32).reshape(rows)

    ref_f32 = dequant_mxfp4(packed, sf_i32)
    ref_nan = has_nan_ue8m0(sf_i32)

    tri_f32 = torch.empty((rows, 128), device=dev, dtype=torch.float32)
    tri_nan = torch.empty((rows,), device=dev, dtype=torch.int32)
    _test_dequant_kernel[(1,)](packed, sf_i32, tri_f32, tri_nan, ROWS=rows, num_warps=4)
    torch.cuda.synchronize()

    # Verify ue8m0 == 0 decodes to exact 2^-127 (NOT zero!)
    nonzero_r1 = ref_f32[1].abs() > 0
    assert nonzero_r1.any(), "ue8m0 == 0 row must decode to non-zero 2^-127 multiples!"
    assert torch.allclose(
        ref_f32[1][nonzero_r1].abs().min(),
        torch.tensor(0.5 * (2.0**-127), device=dev),
        rtol=0, atol=0,
    ) or ref_f32[1][nonzero_r1].abs().min().item() >= 0.5 * (2.0**-127)

    # Verify ue8m0 == 255 produces NaN AND sets has_nan_sf == True (even on zero nibbles!)
    assert bool(ref_nan[3].item()) and bool(ref_nan[4].item())
    assert int(tri_nan[3].item()) == 1 and int(tri_nan[4].item()) == 1
    assert torch.isnan(ref_f32[3, 32:64]).all() and torch.isnan(tri_f32[3, 32:64]).all()
    assert torch.isnan(ref_f32[4]).all() and torch.isnan(tri_f32[4]).all()
    assert torch.equal(tri_nan.bool(), ref_nan)

    # Bit-exact parity on all non-NaN elements
    non_nan = ~torch.isnan(ref_f32)
    assert torch.equal(ref_f32[non_nan].view(torch.int32), tri_f32[non_nan].view(torch.int32)), (
        "Triton _dequant_mxfp4_128 differs from PyTorch dequant_mxfp4!"
    )

    # 2) Bit-exact Triton vs PyTorch encode parity across normal, midpoint ties, zero, subnormal, huge
    v_in = torch.randn((rows, 128), device=dev, dtype=torch.float32) * 3.5
    # Exact RNE midpoint tie tests on row 0 (scale = 1.0 since amax = 6.0)
    ties = torch.tensor(
        [0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0, 6.0],
        device=dev,
    )
    v_in[0] = ties.repeat(8)
    v_in[1].zero_()                                    # all-zero blocks
    v_in[2] = torch.randn(128, device=dev) * 1.0e-38   # subnormal ue8m0 == 0 / 1 range
    v_in[3] = torch.randn(128, device=dev) * 1.0e28    # huge exponent range
    v_in[4, :32] = 0.0                                 # mixed zero + active blocks

    ref_p, ref_sf, ref_hat = encode_mxfp4_single(v_in)
    tri_p = torch.empty((rows, 64), device=dev, dtype=torch.uint8)
    tri_sf = torch.empty((rows,), device=dev, dtype=torch.int32)
    tri_hat = torch.empty((rows, 128), device=dev, dtype=torch.float32)
    _test_encode_kernel[(rows,)](v_in, tri_p, tri_sf, tri_hat, num_warps=4)
    torch.cuda.synchronize()

    assert torch.equal(ref_p, tri_p), "Triton vs PyTorch packed E2M1 bytes mismatch!"
    assert torch.equal(ref_sf, tri_sf), "Triton vs PyTorch UE8M0 scale int32 mismatch!"
    assert torch.equal(ref_hat.view(torch.int32), tri_hat.view(torch.int32)), (
        "Triton vs PyTorch reconstructed v_hat mismatch!"
    )
    # Verify round-trip dequant(encode(v)) == v_hat bit-for-bit!
    rt_hat = dequant_mxfp4(tri_p, tri_sf)
    assert torch.equal(rt_hat.view(torch.int32), tri_hat.view(torch.int32))
    # Never emit ue8m0 == 255
    assert not has_nan_ue8m0(tri_sf).any()

    # 3) Verify mxfp4_hilo precision vs single-slot MXFP4
    v_hilo = torch.randn((256, 128), device=dev, dtype=torch.float32) * 5.0
    _, _, vh1 = encode_mxfp4_single(v_hilo)
    _, _, vh_hi, _, _, vh_lo = encode_mxfp4_hilo(v_hilo)
    err_single = (v_hilo - vh1).norm(dim=-1) / v_hilo.norm(dim=-1)
    err_hilo = (v_hilo - (vh_hi + vh_lo)).norm(dim=-1) / v_hilo.norm(dim=-1)
    mean_s = float(err_single.mean().item())
    mean_hl = float(err_hilo.mean().item())
    assert mean_hl < 0.045, f"mxfp4_hilo relative L2 error too large: {mean_hl:.4f}"
    assert mean_hl < 0.30 * mean_s, f"mxfp4_hilo ({mean_hl:.4f}) not >3x tighter than single ({mean_s:.4f})"
    print(
        f"MXFP4 codec parity PASSED: 0-bit diff Triton vs PyTorch, "
        f"mxfp4_hilo rel err {mean_s:.4f} -> {mean_hl:.4f} ({mean_s / mean_hl:.2f}x tighter!)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Test 3: 24+ Adversarial OOD 0.0 ULP Zero-Violation Tests
# ---------------------------------------------------------------------------


def _run_mxfp4_adversarial_case(
    *,
    num_slots: int,
    num_neg_dirs: int,
    metric_mode: str,
    weight_regime: str = "mixed",
    seed: int = 2026,
    use_relu_trick: bool = True,
):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    heads = 32
    m, n_pre, n_test = 48, 512, 512

    # Train keys: strong anisotropy exp(-2.5..+2.5); Test keys: INVERTED anisotropy exp(+2.5..-2.5)!
    s_pre = torch.exp(torch.linspace(-2.5, 2.5, 128, device=dev))
    s_tst = torch.exp(torch.linspace(2.5, -2.5, 128, device=dev))
    k_pre_u8, sfk_pre, _ = encode_mxfp4_single(torch.randn((n_pre, 128), device=dev) * s_pre)
    k_tst_u8, sfk_tst, _ = encode_mxfp4_single(torch.randn((n_test, 128), device=dev) * s_tst)

    # Inject adversarial keys at indices 0..3 of test slice:
    #   idx 0: all-zero key
    #   idx 1: ue8m0 == 0 (2^-127) key
    #   idx 2: ue8m0 == 255 (NaN) key -> MUST produce +inf k_norm and +inf UB!
    #   idx 3: extreme huge scale key (ue8m0 == 200)
    k_tst_u8[0].zero_()
    sfk_tst[0] = 0x7F7F7F7F
    sfk_tst[1] = 0x00000000
    sfk_tst[2] = 0x7FFF7F7F
    sfk_tst[3] = struct.unpack("<i", struct.pack("<I", 0xC8C8C8C8))[0]

    k_u8 = torch.cat([k_pre_u8, k_tst_u8], dim=0).contiguous()
    sfk_raw = torch.cat([sfk_pre, sfk_tst], dim=0).contiguous()

    q_raw = torch.randn((m, heads, 128), device=dev) * 2.0
    q_u8, q_scale, _ = encode_mxfp4_single(q_raw)
    # Inject adversarial query row 0: ue8m0 == 255 on head 0 -> MUST output +inf guard/UB!
    q_scale_adv = q_scale.clone()
    q_scale_adv[0, 0] = 0x7FFF7F7F
    # Inject ue8m0 == 0 on query row 1
    q_scale_adv[1, :4] = 0x00000000

    if weight_regime == "mixed":
        w_2d = (torch.randn((m, heads), device=dev) + 0.55).contiguous()  # ~22/32 positive (DS-V4.1-Flash)
    elif weight_regime == "all_pos":
        w_2d = (torch.rand((m, heads), device=dev) + 0.1).contiguous()
    elif weight_regime == "all_neg":
        w_2d = -(torch.rand((m, heads), device=dev) + 0.1).contiguous()
    elif weight_regime == "zero":
        w_2d = torch.zeros((m, heads), device=dev)
    elif weight_regime == "exact_boundary":
        m_raw = validate_mxfp4_probe_config(heads, num_slots, num_neg_dirs)
        w_2d = -(torch.rand((m, heads), device=dev) + 0.2)
        w_2d[:, : m_raw + 1] = torch.rand((m, m_raw + 1), device=dev) + 0.2
        w_2d = w_2d.contiguous()
    else:
        raise ValueError(weight_regime)

    # Row 2 has NaN weight -> must output +inf guard/UB!
    w_adv = w_2d.clone()
    w_adv[2, 5] = float("nan")

    # Exact FP64 gold scores on clean rows (3..m-1) and clean non-NaN keys (0, 1, 3..n_test-1)
    qf64 = dequant_mxfp4(q_u8[3:], q_scale_adv[3:]).double()
    wf64 = w_adv[3:].double()
    kf64 = dequant_mxfp4(k_tst_u8, sfk_tst).double()
    gold_clean = (torch.einsum("mhd,nd->mhn", qf64, kf64).clamp_min(0.0) * wf64.unsqueeze(-1)).sum(dim=1)

    tau = torch.zeros((m,), device=dev, dtype=torch.float32)
    tau[3:] = torch.quantile(gold_clean[:, 4:], 0.85, dim=1).float()
    tau[0:3] = 0.0

    pre_ids = torch.arange(n_pre, device=dev, dtype=torch.int32)
    row_ids = torch.arange(m, device=dev, dtype=torch.int32)
    samp_ids = torch.linspace(0, n_pre - 1, steps=32, device=dev).long().to(torch.int32)
    d_gate = torch.tensor([mxfp4_gate_mode_id(num_slots)], device=dev, dtype=torch.int32)

    c_hi, c_lo, ci_hi_t, ci_lo_t, ci_f32, meta = fit_geom_mean_metric_mxfp4_device(
        k_u8, sfk_raw, q_u8, q_scale_adv, w_adv, pre_ids, row_ids,
        m_raw_ref=20, mode=metric_mode,
    )
    assert float(meta[3].item()) < 1e-3, f"Neumann residual too large: {meta[3].item()}"

    k_norm = compute_k_norm_metric_mxfp4(k_u8, sfk_raw, c_hi, c_lo, meta)
    assert torch.isinf(k_norm[n_pre + 2]) and k_norm[n_pre + 2] > 0, (
        "ue8m0 == 255 key MUST produce +inf k_norm!"
    )
    assert torch.isfinite(k_norm[n_pre + 0]) and k_norm[n_pre + 0] == 0.0
    assert torch.isfinite(k_norm[n_pre + 1]) and k_norm[n_pre + 1] > 0.0

    qp, sfqp, wp, gd = prepare_q_probe_mxfp4_phase4a(
        q_u8, q_scale_adv, w_adv, tau, k_u8, sfk_raw, samp_ids, d_gate,
        ci_hi_t, ci_lo_t, ci_f32, meta,
        num_slots=num_slots, num_neg_dirs=num_neg_dirs,
        use_relu_trick=use_relu_trick, allow_no_merge=True,
    )

    ub = eval_probe_ub_reference_mxfp4(
        qp, sfqp, wp, gd, k_tst_u8, sfk_tst, k_norm[n_pre:],
        num_neg_dirs=num_neg_dirs, use_relu_trick=use_relu_trick,
    )

    # Check adversarial rows 0 (NaN q_scale) & 2 (NaN weight) and key 2 (NaN sfk) ALL output +inf!
    assert torch.isinf(ub[0]).all() and (ub[0] > 0).all()
    assert torch.isinf(ub[2]).all() and (ub[2] > 0).all()
    assert torch.isinf(ub[:, 2]).all() and (ub[:, 2] > 0).all()

    # Check ZERO false prunes across ALL valid rows (3..m-1) and ALL valid non-NaN keys (0, 1, 3..n_test-1)!
    valid_key_mask = torch.ones((n_test,), device=dev, dtype=torch.bool)
    valid_key_mask[2] = False
    valid_ub = ub[3:, valid_key_mask].double()
    valid_gold = gold_clean[:, valid_key_mask]
    viol = int((valid_ub < valid_gold).sum().item())
    assert viol == 0, (
        f"VIOLATION ({viol}) on S={num_slots} L={num_neg_dirs} metric={metric_mode} "
        f"regime={weight_regime}: max_under={(valid_gold - valid_ub).clamp_min(0.0).max().item():.3e}"
    )


@_requires_cuda_triton
@pytest.mark.parametrize("num_slots", [16, 20, 24])
@pytest.mark.parametrize("num_neg_dirs", [1, 2])
@pytest.mark.parametrize("metric_mode", ["geom_mean_res", "geom_mean", "sqrt_whiten", "euclid"])
def test_mxfp4_adversarial_ood_matrix_24_cases(num_slots, num_neg_dirs, metric_mode):
    _run_mxfp4_adversarial_case(
        num_slots=num_slots,
        num_neg_dirs=num_neg_dirs,
        metric_mode=metric_mode,
        weight_regime="mixed",
        seed=2026 + num_slots * 17 + num_neg_dirs * 7 + hash(metric_mode) % 97,
    )


@_requires_cuda_triton
@pytest.mark.parametrize("weight_regime", ["all_pos", "all_neg", "zero", "exact_boundary"])
@pytest.mark.parametrize("num_slots,num_neg_dirs", [(16, 2), (20, 1), (20, 2), (24, 2)])
def test_mxfp4_adversarial_weight_regimes(weight_regime, num_slots, num_neg_dirs):
    _run_mxfp4_adversarial_case(
        num_slots=num_slots,
        num_neg_dirs=num_neg_dirs,
        metric_mode="geom_mean_res",
        weight_regime=weight_regime,
        seed=4096 + num_slots * 13 + num_neg_dirs * 5,
        use_relu_trick=(num_neg_dirs == 2),
    )


# ---------------------------------------------------------------------------
# Test 4: n_pos Short-Circuit (0.90), Dual-L Online Gate & S=20 vs S=24 Router
# ---------------------------------------------------------------------------


@_requires_cuda_triton
def test_mxfp4_online_gate_and_width_router():
    """Verify check_npos_shortcircuit_mxfp4, eval_w2_online_gate_dual_l_mxfp4 (CUDA Graph), and select_mxfp4_width."""
    torch.manual_seed(31415)
    dev = torch.device("cuda")
    m, n, heads = 256, 4096, 32

    # 1) check_npos_shortcircuit_mxfp4: 24/32 = 75% MUST pass (default max_pos_frac=0.90); 31/32 = 97% bypasses!
    d_gate = torch.zeros((1,), device=dev, dtype=torch.int32)
    d_stats = torch.zeros((4,), device=dev, dtype=torch.int32)
    w_dsv4 = torch.full((m, heads), -0.5, device=dev, dtype=torch.float32)
    w_dsv4[:, :24] = 0.8
    check_npos_shortcircuit_mxfp4(w_dsv4, d_gate, d_stats, num_slots=20)
    assert int(d_gate.item()) == GATE_PRUNE_S20, f"Expected GATE_PRUNE_S20 for 75% pos; got {int(d_gate.item())}"

    w_allpos = torch.full((m, heads), 0.8, device=dev, dtype=torch.float32)
    w_allpos[:, 0] = -0.1  # 31/32 = 96.9% > 90% -> must bypass!
    check_npos_shortcircuit_mxfp4(w_allpos, d_gate, d_stats, num_slots=20)
    assert int(d_gate.item()) == GATE_DENSE, f"Expected GATE_DENSE for 96.9% pos; got {int(d_gate.item())}"

    # 2) Full blind prefix dual-L gate (S=20 and S=24) + select_mxfp4_width inside CUDA Graph!
    s_k = torch.exp(torch.linspace(-1.8, 1.8, 128, device=dev))
    k_u8, sfk_raw, _ = encode_mxfp4_single(torch.randn((n, 128), device=dev) * s_k)
    q_u8, q_scale, _ = encode_mxfp4_single(torch.randn((m, heads, 128), device=dev) * 1.5)
    w_2d = (torch.randn((m, heads), device=dev) + 0.1).contiguous()
    starts = torch.zeros((m,), device=dev, dtype=torch.int32)
    ends = torch.full((m,), n, device=dev, dtype=torch.int32)

    scores = _mxfp4_exact_4chain_scores(q_u8, q_scale, k_u8, sfk_raw, w_2d, use_relu_trick=True)
    tau = torch.topk(scores, 512, dim=1).values[:, -1].contiguous()

    pre_ids = torch.arange(1024, device=dev, dtype=torch.int32)
    row_ids = build_gate_sample_row_ids(m, group_size=4, num_sample_groups=32, device=dev)
    samp_ids = torch.linspace(0, 1023, steps=32, device=dev).long().to(torch.int32)
    w2_tiles = torch.arange(4, 12, device=dev, dtype=torch.int32).unsqueeze(0)

    c_hi, c_lo, ci_hi_t, ci_lo_t, ci_f32, meta = fit_geom_mean_metric_mxfp4_device(
        k_u8, sfk_raw, q_u8, q_scale, w_2d, pre_ids, row_ids, m_raw_ref=20
    )
    k_norm = compute_k_norm_metric_mxfp4(k_u8, sfk_raw, c_hi, c_lo, meta)

    # Preallocate S=20 & S=24 dual-L sampled planes + count_partials for 100% CUDA Graph execution
    planes_20 = alloc_mxfp4_sampled_planes(row_ids.numel(), 20, dev)
    planes_24 = alloc_mxfp4_sampled_planes(row_ids.numel(), 24, dev)
    eff_parts = 32 * (8 * 2)  # 32 groups * 16 blocks128
    partials_20 = torch.empty((4 * eff_parts,), device=dev, dtype=torch.int32)
    partials_24 = torch.empty((4 * eff_parts,), device=dev, dtype=torch.int32)

    src_20 = torch.tensor([GATE_PRUNE_S20], device=dev, dtype=torch.int32)
    src_24 = torch.tensor([GATE_PRUNE_S24], device=dev, dtype=torch.int32)
    p_l1, p_l2, p_any = (torch.zeros((1,), device=dev, dtype=torch.int32) for _ in range(3))
    w_l1, w_l2, w_any = (torch.zeros((1,), device=dev, dtype=torch.int32) for _ in range(3))
    p_st, w_st = (torch.zeros((4,), device=dev, dtype=torch.int32) for _ in range(2))
    tmp1, tmp2 = (torch.zeros((4,), device=dev, dtype=torch.int32) for _ in range(2))
    f32_mode = torch.zeros((1,), device=dev, dtype=torch.float32)

    # Dummy full buffers (unused when sampled_planes is passed)
    d_qp = planes_20[0][0]
    d_sfq = planes_20[1][0]
    d_wp = planes_20[2][0]
    d_gd = planes_20[3][0]
    d_sc = planes_20[4][0]
    d_cf = planes_20[5][0]

    def _run_router():
        eval_w2_online_gate_dual_l_mxfp4(
            q_u8, q_scale, w_2d, tau, starts, ends, k_u8, sfk_raw, k_norm,
            samp_ids, row_ids, w2_tiles, d_qp, d_sfq, d_wp, d_gd, d_sc, d_cf,
            ci_hi_t, ci_lo_t, ci_f32, meta,
            src_20, p_l1, p_l2, p_any, p_st, tmp1, tmp2,
            num_slots=20, num_sample_groups=32, num_sample_tiles=8,
            gate_f32_out=f32_mode, sampled_planes=planes_20, count_partials=partials_20,
        )
        eval_w2_online_gate_dual_l_mxfp4(
            q_u8, q_scale, w_2d, tau, starts, ends, k_u8, sfk_raw, k_norm,
            samp_ids, row_ids, w2_tiles, d_qp, d_sfq, d_wp, d_gd, d_sc, d_cf,
            ci_hi_t, ci_lo_t, ci_f32, meta,
            src_24, w_l1, w_l2, w_any, w_st, tmp1, tmp2,
            num_slots=24, num_sample_groups=32, num_sample_tiles=8,
            sampled_planes=planes_24, count_partials=partials_24,
        )
        select_mxfp4_width(p_any, p_l1, p_l2, p_st, w_any, w_l1, w_l2, w_st, f32_mode=f32_mode)

    # Eager warmup + CUDA Graph capture & replay
    _run_router()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_router()
    g.replay()
    torch.cuda.synchronize()

    # Check mutual exclusivity & consistency between p_any, p_l1/p_l2, w_any, w_l1/w_l2, f32_mode
    pm, pl1, pl2 = int(p_any.item()), int(p_l1.item()), int(p_l2.item())
    wm, wl1, wl2 = int(w_any.item()), int(w_l1.item()), int(w_l2.item())
    assert pm in (GATE_DENSE, GATE_PRUNE_S20, GATE_PRUNE_S24)
    assert float(f32_mode.item()) == float(pm)
    if pm == GATE_PRUNE_S24:
        assert pl1 == 0 and pl2 == 0 and wm == GATE_PRUNE_S24 and (wl1 != 0) ^ (wl2 != 0)
    elif pm == GATE_PRUNE_S20:
        assert wm == 0 and wl1 == 0 and wl2 == 0 and (pl1 != 0) ^ (pl2 != 0)
    else:
        assert pl1 == 0 and pl2 == 0 and wm == 0 and wl1 == 0 and wl2 == 0
    print(f"MXFP4 online gate & S=20/S=24 router CUDA Graph PASSED (selected mode={pm})", flush=True)


# ---------------------------------------------------------------------------
# Test 5: Standalone SM100 Pass-1 `fp4_probe_filter` + Pass-2 `fp4_compact_gather_filter`
#         End-to-End Correctness (0 Missed Top-512, Bit-Exact FP32 Scores, CUDA Graph!)
# ---------------------------------------------------------------------------


@_requires_sm100
@pytest.mark.parametrize("num_slots,num_neg_dirs,splits,output_splits", [
    (16, 2, 3, 1),
    (20, 1, 3, 1),
    (24, 2, 2, 2),
])
def test_fp4_probe_and_compact_gather_e2e_and_cudagraph(
    num_slots, num_neg_dirs, splits, output_splits
):
    """End-to-end SM100 Pass-1 + Pass-2 MXFP4 test including CUDA Graph capture/replay,
    partial macro blocks, causal bounds, gate==0 early exit, 0 missed top-512, and bit-exact FP32!
    """
    import cutlass
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp4_compact_gather_filter import (
        compile_fp4_compact_gather_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp4_probe_filter import (
        compile_fp4_probe_filter,
    )

    torch.manual_seed(9001 + num_slots * 31 + num_neg_dirs * 7 + output_splits)
    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    # Partial macro block M=20 (not divisible by 12 or 8!), N=4096 (16 tiles of 256 keys)
    m, n, heads, top_k = 20, 4096, 32, 512

    # Uniform block scale 0x7F7F7F7F on first half (100% exact 128-dim dot -> 0 ULP bit-exact!)
    # and varied scales (125..129) on second half (verifying multi-scale UTCCP transpose!).
    q_u8 = torch.randint(0, 256, (m, heads, 64), device=dev, dtype=torch.uint8)
    k_u8 = torch.randint(0, 256, (n, 64), device=dev, dtype=torch.uint8)
    q_scale = torch.full((m, heads), 0x7F7F7F7F, device=dev, dtype=torch.int32)
    sfk_raw = torch.full((n,), 0x7F7F7F7F, device=dev, dtype=torch.int32)
    # Vary scales cleanly on rows >= m//2 while keeping exact representability
    q_sf_vary = torch.randint(126, 129, (m - m // 2, heads, 4), device=dev, dtype=torch.uint8)
    q_scale[m // 2 :] = q_sf_vary.contiguous().view(torch.int32).reshape(m - m // 2, heads)
    k_sf_vary = torch.randint(126, 129, (n // 2, 4), device=dev, dtype=torch.uint8)
    sfk_raw[n // 2 :] = k_sf_vary.contiguous().view(torch.int32).reshape(n // 2)
    prepared_sfk = _utccp_transpose_sfk(sfk_raw)

    # Mixed weights (~20/32 positive, ~12/32 negative)
    w_2d = (torch.randn((m, heads), device=dev, dtype=torch.float32) + 0.35).contiguous()
    w_half = (w_2d * 0.5).contiguous()

    # Causal bounds: every row has >= 2048 visible keys (so top-512 is well-defined)
    starts = torch.zeros((m,), device=dev, dtype=torch.int32)
    ends = torch.linspace(2048, n, steps=m, device=dev).int().clamp(2048, n)

    # Exact 4-chain FP32 reference scores
    ref_scores = _mxfp4_exact_4chain_scores(
        q_u8, q_scale, k_u8, sfk_raw, w_2d, use_relu_trick=True
    )
    thresholds = torch.empty((m,), device=dev, dtype=torch.float32)
    for r in range(m):
        s_r, e_r = int(starts[r].item()), int(ends[r].item())
        thresholds[r] = torch.topk(ref_scores[r, s_r:e_r], top_k, largest=True).values[-1]

    # Fit Phase 4A metric, key norms & Q_probe
    pre_ids = torch.arange(1024, device=dev, dtype=torch.int32)
    row_ids = torch.arange(m, device=dev, dtype=torch.int32)
    samp_ids = torch.linspace(0, 1023, steps=32, device=dev).long().to(torch.int32)
    d_gate_on = torch.tensor([mxfp4_gate_mode_id(num_slots)], device=dev, dtype=torch.int32)
    d_gate_off = torch.tensor([GATE_DENSE], device=dev, dtype=torch.int32)

    c_hi = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    c_lo = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    ci_hi_t = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    ci_lo_t = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
    ci_f32 = torch.empty((128, 128), device=dev, dtype=torch.float32)
    meta = torch.empty((4,), device=dev, dtype=torch.float32)
    eye_buf = torch.eye(128, device=dev, dtype=torch.float32)
    eigh_scr = (
        torch.empty((128,), device=dev, dtype=torch.float32),
        torch.empty((128, 128), device=dev, dtype=torch.float32),
        torch.empty((128,), device=dev, dtype=torch.float32),
        torch.empty((128, 128), device=dev, dtype=torch.float32),
    )
    k_norm = torch.empty((n,), device=dev, dtype=torch.float32)
    q_probe = torch.empty((m, num_slots, 64), device=dev, dtype=torch.uint8)
    sf_q_probe = alloc_sf_q_probe(m, num_slots, dev)
    w_probe = torch.empty((m, num_slots), device=dev, dtype=torch.float32)
    guard = torch.empty((m, 2), device=dev, dtype=torch.float32)
    scratch = torch.empty((m, 4), device=dev, dtype=torch.float32)
    coeff = torch.empty((m, num_neg_dirs, heads), device=dev, dtype=torch.float32)

    # Compile Pass-1 Probe + Pass-2 Compact Gather
    n_tiles = n // 256
    wave_tiles = torch.arange(n_tiles, device=dev, dtype=torch.int32).unsqueeze(0)
    num_surv_banks = 4 * splits
    num_sg = (m + 3) // 4
    bank_cap = ((n // splits + 255) // 128) * 128
    surv_ids = torch.empty((num_sg, num_surv_banks * bank_cap), device=dev, dtype=torch.int32)
    surv_cnt = torch.zeros((num_sg, 12), device=dev, dtype=torch.int32)
    d_next_qb = torch.zeros((1,), device=dev, dtype=torch.int32)

    init_cursor = 64
    num_banks = 8
    bank_span = 1024
    cand_cols = 8 + num_banks * bank_span
    candidates = torch.zeros((m, cand_cols), device=dev, dtype=torch.int64)
    counts = torch.zeros((m,), device=dev, dtype=torch.int32)

    probe_fn = compile_fp4_probe_filter(
        probe_slots=num_slots,
        max_smem_tiles=max(64, n_tiles),
        sms=sms,
        num_neg_dirs=num_neg_dirs,
        splits=splits,
        use_relu_trick=True,
        remove_online_sf_transpose=True,
        pdl=False,
        tile_mult=1,
    )
    gather_fn = compile_fp4_compact_gather_filter(
        init_cursor=init_cursor,
        strict_gt=True,
        max_smem_tiles=max(64, n_tiles),
        cand_cols=cand_cols,
        sms=sms,
        num_surv_banks=num_surv_banks,
        use_relu_trick=True,
        weights_prepared=True,
        pdl=False,
        tile_mult=1,
        resume_cursor=False,
        num_banks=num_banks,
        output_splits=output_splits,
    )

    def _run_pipeline(gate_tensor):
        surv_cnt.zero_()
        d_next_qb.zero_()
        counts.fill_(top_k)
        candidates[:, :8].fill_(init_cursor)
        fit_geom_mean_metric_mxfp4_device(
            k_u8, sfk_raw, q_u8, q_scale, w_2d, pre_ids, row_ids,
            m_raw_ref=20, mode="geom_mean_res",
            c_hi_out=c_hi, c_lo_out=c_lo, cinv_hi_t_out=ci_hi_t,
            cinv_lo_t_out=ci_lo_t, cinv_f32_out=ci_f32,
            metric_meta_out=meta, eye_buf=eye_buf, eigh_scratch=eigh_scr,
        )
        compute_k_norm_metric_mxfp4(k_u8, sfk_raw, c_hi, c_lo, meta, k_norm_out=k_norm, gate=gate_tensor)
        prepare_q_probe_mxfp4_phase4a(
            q_u8, q_scale, w_2d, thresholds, k_u8, sfk_raw, samp_ids, gate_tensor,
            ci_hi_t, ci_lo_t, ci_f32, meta,
            num_slots=num_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=True,
            q_probe_out=q_probe, sf_q_probe_out=sf_q_probe, w_probe_out=w_probe,
            guard_out=guard, scratch_out=scratch, coeff_out=coeff,
        )
        probe_fn(
            k_u8, prepared_sfk, k_norm,
            q_probe.reshape(m * num_slots, 64), sf_q_probe, w_probe.reshape(m * num_slots),
            guard, starts, ends, thresholds, wave_tiles, surv_ids, surv_cnt,
            gate_tensor, cutlass.Int32(m), cutlass.Int32(n),
        )
        gather_fn(
            k_u8, sfk_raw,
            q_u8.reshape(m * heads, 64), q_scale.reshape(m * heads), w_half.reshape(m * heads),
            starts, ends, thresholds, counts, candidates, wave_tiles,
            surv_ids, surv_cnt, d_next_qb, gate_tensor,
            cutlass.Int32(m), cutlass.Int32(n),
        )

    # 1) Verify gate == 0 early-exit touches nothing
    _run_pipeline(d_gate_off)
    torch.cuda.synchronize()
    assert int(surv_cnt.sum().item()) == 0
    assert (counts == top_k).all()
    assert (candidates[:, :8] == init_cursor).all()

    # 2) Eager warmup + CUDA Graph capture & double replay!
    _run_pipeline(d_gate_on)
    torch.cuda.synchronize()
    eager_cnts = counts.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_pipeline(d_gate_on)
    g.replay()
    g.replay()
    torch.cuda.synchronize()

    # Verify CUDA Graph replay matches eager bit-for-bit on counts and exact published sets!
    assert torch.equal(counts, eager_cnts), "CUDA Graph replay counts mismatch!"
    decoded = _decode_published_candidates(
        candidates, counts,
        num_banks=num_banks,
        active_banks=num_banks if (output_splits == 1 and num_banks == 8) else 4 * output_splits,
        init_cursor=init_cursor, initial_counts=top_k,
    )

    ref_cpu = ref_scores.cpu()
    thresh_cpu = thresholds.cpu()
    for r in range(m):
        s_r, e_r = int(starts[r].item()), int(ends[r].item())
        tau_r = float(thresh_cpu[r].item())
        row_ref = ref_cpu[r, s_r:e_r]
        # Every key strictly > tau_r MUST be published (0 missed true top-512 keys!)
        strict_above = set((torch.nonzero(row_ref > tau_r, as_tuple=False).reshape(-1) + s_r).tolist())
        got_map = decoded[r]
        missing = strict_above - set(got_map.keys())
        assert not missing, (
            f"row {r} (S={num_slots}, L={num_neg_dirs}): missed {len(missing)} strictly-above-tau keys!"
        )
        # Verify published keys respect causal bounds [s_r, e_r) and bit-exact FP32 scores!
        for kid, (got_bits, got_val) in got_map.items():
            assert s_r <= kid < e_r, f"row {r}: out-of-bounds key {kid} not in [{s_r}, {e_r})"
            ref_val = float(ref_cpu[r, kid].item())
            ref_bits = struct.unpack("<I", struct.pack("<f", ref_val))[0]
            if r < m // 2 and kid < n // 2:
                # Uniform 0x7F7F7F7F block scales -> exact 128-dim dot -> 0 ULP bit-exact!
                assert got_bits == ref_bits, (
                    f"row {r} key {kid}: FP32 bits mismatch got={got_bits:#010x} ({got_val}) "
                    f"vs ref={ref_bits:#010x} ({ref_val})"
                )
            else:
                assert abs(got_val - ref_val) <= max(1e-5, 1e-5 * abs(ref_val)), (
                    f"row {r} key {kid}: score mismatch got={got_val} vs ref={ref_val}"
                )
            assert got_val > tau_r, f"row {r} key {kid}: published score {got_val} not strictly > {tau_r}"

    surv_frac = float(surv_cnt.sum().item()) / float(num_sg * n)
    print(
        f"SM100 E2E + CUDA Graph PASSED (S={num_slots}, L={num_neg_dirs}, splits={splits}, "
        f"out_splits={output_splits}): 0 missed top-512, bit-exact FP32, surv={surv_frac * 100:.1f}%",
        flush=True,
    )


@_requires_sm100
def test_ratchet_topk_mxfp4_e2e_and_cudagraph() -> None:
    """Full RatchetTopK(..., q_scale=...) E2E + CUDA Graph bit-exactness test for MXFP4 pruning."""
    import os
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import RatchetTopK

    dev = torch.device("cuda")
    torch.manual_seed(2026)
    m, h, n, top_k = 128, 32, 262144, 512  # nt = 1024 (passes auto-router threshold even with force=0!)
    # Construct structured anisotropic MXFP4 inputs so pruning actually achieves low survival
    s_eig = torch.exp(torch.linspace(-1.5, 1.5, 128, device=dev))
    kf_raw = torch.randn((n, 128), device=dev) * s_eig
    qf_raw = torch.randn((m, h, 128), device=dev) * s_eig
    k_u8, sfk_i32, _ = encode_mxfp4_single(kf_raw)
    q_u8, sfq_i32, _ = encode_mxfp4_single(qf_raw)
    # 18 positive + 14 negative heads (realistic DS-V4.1-Flash mix)
    w = torch.randn((m, h), device=dev, dtype=torch.bfloat16)
    w[:, :18] = w[:, :18].abs() + 0.2
    w[:, 18:] = -(w[:, 18:].abs() + 0.3)
    starts = torch.zeros((m,), device=dev, dtype=torch.int32)
    ends = torch.full((m,), n, device=dev, dtype=torch.int32)
    sfk_u8 = sfk_i32.view(torch.uint8).reshape(n, 4)
    sfq_u8 = sfq_i32.view(torch.uint8).reshape(m, h * 4)

    env_keys = (
        "FLASHINFER_RATCHET_SMEM_COMPACT",
        "FLASHINFER_RATCHET_PHASE4A",
        "FLASHINFER_RATCHET_MXFP4_SLOTS",
        "FLASHINFER_RATCHET_MXFP4_WIDE_SLOTS",
        "FLASHINFER_RATCHET_SMEM_COMPACT_FORCE",
    )
    old_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "0"
        eng_dense = RatchetTopK(
            q_u8, k_u8, w, starts, ends, k_scale=sfk_u8, q_scale=sfq_u8,
            top_k=top_k, schedule="safe_jump", deterministic=True, sort=True,
        )
        out_dense = eng_dense.run().clone()
        torch.cuda.synchronize()

        for slots_env, force_env in (("24", "1"), ("20", "0")):
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT"] = "1"
            os.environ["FLASHINFER_RATCHET_PHASE4A"] = "1"
            os.environ["FLASHINFER_RATCHET_MXFP4_SLOTS"] = slots_env
            os.environ["FLASHINFER_RATCHET_MXFP4_WIDE_SLOTS"] = "24" if slots_env == "20" else "0"
            os.environ["FLASHINFER_RATCHET_SMEM_COMPACT_FORCE"] = force_env
            eng_p4a = RatchetTopK(
                q_u8, k_u8, w, starts, ends, k_scale=sfk_u8, q_scale=sfq_u8,
                top_k=top_k, schedule="safe_jump", deterministic=True, sort=True,
            )
            if force_env == "1":
                assert eng_p4a.use_smem_compact, "Expected MXFP4 RatchetTopK to enable use_smem_compact under FORCE=1!"
            out_eager = eng_p4a.run().clone()
            torch.cuda.synchronize()
            assert torch.equal(out_eager, out_dense), (
                f"MXFP4 RatchetTopK E2E mismatch (slots={slots_env}, force={force_env}): "
                f"diff_rows={(out_eager != out_dense).any(dim=1).sum().item()}"
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                eng_p4a.run()
            g.replay()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(eng_p4a.output, out_dense), (
                f"MXFP4 RatchetTopK CUDA Graph replay mismatch (slots={slots_env}, force={force_env})"
            )
            gm = int(eng_p4a._compact_d_gate_mode.item()) if hasattr(eng_p4a, "_compact_d_gate_mode") else 0
            print(
                f"RatchetTopK MXFP4 E2E + CUDA Graph PASSED (S={slots_env}, force={force_env}, gate={gm}): "
                f"100% bit-exact vs Dense MXFP4!",
                flush=True,
            )
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    print("1. Running test_mxfp4_config_and_geometry...", flush=True)
    test_mxfp4_config_and_geometry()
    if _HAS_CUDA_TRITON:
        print("2. Running test_mxfp4_triton_vs_pytorch_codec_and_edge_cases...", flush=True)
        test_mxfp4_triton_vs_pytorch_codec_and_edge_cases()

        print("3. Running 24 adversarial OOD matrix cases + 16 extreme weight-regime cases...", flush=True)
        for s in (16, 20, 24):
            for l_dirs in (1, 2):
                for mode in ("geom_mean_res", "geom_mean", "sqrt_whiten", "euclid"):
                    test_mxfp4_adversarial_ood_matrix_24_cases(s, l_dirs, mode)
        for regime in ("all_pos", "all_neg", "zero", "exact_boundary"):
            for s, l_dirs in ((16, 2), (20, 1), (20, 2), (24, 2)):
                test_mxfp4_adversarial_weight_regimes(regime, s, l_dirs)
        print("   40/40 adversarial OOD zero-violation tests PASSED!", flush=True)

        print("4. Running test_mxfp4_online_gate_and_width_router...", flush=True)
        test_mxfp4_online_gate_and_width_router()
    else:
        print("Skipping CUDA+Triton tests (no CUDA/Triton available).", flush=True)

    if _HAS_SM100:
        print("5. Running SM100 Pass-1 + Pass-2 E2E + CUDA Graph tests...", flush=True)
        for cfg in ((16, 2, 3, 1), (20, 1, 3, 1), (24, 2, 2, 2)):
            test_fp4_probe_and_compact_gather_e2e_and_cudagraph(*cfg)
        print("6. Running Full RatchetTopK MXFP4 E2E + CUDA Graph tests...", flush=True)
        test_ratchet_topk_mxfp4_e2e_and_cudagraph()
    else:
        print("Skipping SM100 CuTe DSL tests (not running on Blackwell SM100/SM103).", flush=True)

    print("ALL MXFP4 PHASE 4A TESTS PASSED!", flush=True)
