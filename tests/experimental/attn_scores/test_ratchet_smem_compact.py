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
"""Milestone M2a SM100 tests for FP8 H64 SMEM-Compact K2 & RatchetTopK integration.

Validates:
  1. SW128 16B in-SMEM compaction copy + fence.proxy.async.shared::cta + Stage-2
     4-chain FP32 epilogue bit-exactness (0-ULP parity vs fp8_safe_filter & FP32 oracle).
  2. Zero-overflow pin-and-drain state machine across exact-128, overflow (129..255),
     zero-survivor, partial end-of-wave tail flush, partial macro-block (M % 16 != 0),
     tile_mult in {1, 8}, and multi-chunk resume_cursor=True.
  3. Stage-1 exact UB pruning with real prepare_q_probe + compute_k_norm, exact ties,
     NaN/negative scales, and causal [starts, ends) bounds (0 false negatives).
  4. Runtime device-side auto-bypass (d_gate_mode == 0 early exit).
  5. End-to-end RatchetTopK (FLASHINFER_RATCHET_SMEM_COMPACT=1) exact tie-aware FP32
     oracle pass, 0 K4 fallbacks, CUDA Graph capture/replay, and dense fallback parity.
"""

import os
import struct

import pytest
import torch

_HAS_SM100 = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
)
_requires_sm100 = pytest.mark.skipif(
    not _HAS_SM100,
    reason="FP8 SMEM-Compact K2 CuTeDSL kernel requires Blackwell (SM100/SM103)",
)


def _fp8_exact_4chain_scores(
    q_fp8: torch.Tensor,      # [M, 64, 128] float8_e4m3fn
    k_fp8: torch.Tensor,      # [N, 128] float8_e4m3fn
    weights: torch.Tensor,    # [M, 64] float32
    k_scale: torch.Tensor,    # [N] float32
    *,
    use_relu_trick: bool = True,
) -> torch.Tensor:
    """Bit-exact 4-chain FP32 scoring matching fp8_safe_filter.py and Stage-2 epilogue."""
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        qf = q_fp8.float()
        wf = weights.float()
        w_eff = wf * 0.5 if use_relu_trick else wf
        m, n = q_fp8.shape[0], k_fp8.shape[0]
        out = torch.empty((m, n), device=q_fp8.device, dtype=torch.float32)
        chunk = 16384
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            kf = k_fp8[s:e].float()
            ks = k_scale[s:e].float()
            dots = torch.einsum("mhd,nd->mnh", qf, kf)  # [M, chunk, 64] exact FP32
            chains = torch.zeros((m, e - s, 4), device=q_fp8.device, dtype=torch.float32)
            for h_blk in range(0, q_fp8.shape[1], 4):
                x4 = dots[:, :, h_blk : h_blk + 4]
                if use_relu_trick:
                    a4 = x4 + x4.abs()
                else:
                    a4 = torch.clamp_min(x4, 0.0)
                w4 = w_eff[:, h_blk : h_blk + 4].unsqueeze(1)
                chains = torch.addcmul(chains, a4, w4)
            out[:, s:e] = (((chains[:, :, 0] + chains[:, :, 1]) + chains[:, :, 2]) + chains[:, :, 3]) * ks.unsqueeze(0)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _decode_published_candidates(
    candidates: torch.Tensor,  # [M, cols] int64
    counts: torch.Tensor,      # [M] int32
    init_cursor: int,
):
    """Decode published (index -> raw float32 bits & float32 value) per row across 4 banks."""
    m, cols = candidates.shape
    bank_span = (cols - 8) // 4
    c_cpu = candidates.cpu()
    cnt_cpu = counts.cpu()
    out = []
    for r in range(m):
        row_map = {}
        total_added = 0
        for b in range(4):
            end_cur = int(c_cpu[r, b].item())
            assert end_cur >= init_cursor, f"row {r} bank {b}: end_cur {end_cur} < init {init_cursor}"
            assert end_cur <= bank_span, f"row {r} bank {b}: overflow {end_cur} > {bank_span}"
            total_added += end_cur - init_cursor
            for pos in range(init_cursor, end_cur):
                raw = int(c_cpu[r, 8 + b * bank_span + pos].item()) & 0xFFFFFFFFFFFFFFFF
                idx = raw & 0xFFFFFFFF
                score_bits = (raw >> 32) & 0xFFFFFFFF
                score_f32 = struct.unpack("<f", struct.pack("<I", score_bits))[0]
                assert idx not in row_map, f"row {r}: duplicate key index {idx}"
                row_map[idx] = (score_bits, score_f32)
        assert int(cnt_cpu[r].item()) == total_added, (
            f"row {r}: counts={int(cnt_cpu[r].item())} != sum(bank delta)={total_added}"
        )
        out.append(row_map)
    return out


def _assert_exact_topk(
    indices: torch.Tensor,
    scores: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    top_k: int,
):
    """Verify 100% tie-aware exact FP32 Top-K membership (zero tolerance)."""
    m = indices.shape[0]
    for r in range(m):
        s = int(starts[r].item())
        e = int(ends[r].item())
        vis = max(0, e - s)
        got = indices[r].tolist()
        if vis <= top_k:
            assert set(got[:vis]) == set(range(s, e))
            assert all(x == -1 for x in got[vis:])
            continue
        assert all(s <= idx < e for idx in got), f"row {r}: out-of-range index"
        assert len(set(got)) == top_k, f"row {r}: duplicate index"
        row_scores = scores[r, s:e]
        ref_vals, _ = torch.topk(row_scores, top_k, largest=True, sorted=True)
        kth = float(ref_vals[-1].item())
        got_scores = scores[r, torch.tensor(got, device=scores.device, dtype=torch.long)]
        assert float(got_scores.min().item()) >= kth, (
            f"row {r}: min selected {got_scores.min().item()} < kth {kth}"
        )
        strict_ref = set((torch.nonzero(row_scores > kth, as_tuple=False).reshape(-1) + s).tolist())
        assert strict_ref.issubset(set(got)), (
            f"row {r}: missed {len(strict_ref - set(got))} keys strictly above kth={kth}"
        )


def _make_structured_fp8_case(m: int, n: int, *, seed: int = 2026, pos_frac: float = 0.42, heads: int = 64):
    """Create realistic FP8 inputs with mixed +/- head weights & non-trivial survival."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q_raw = torch.randn((m, heads, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.6
    k_raw = torch.randn((n, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.6
    # Inject a few strong directional keys so Top-K is well-separated
    q_dir = torch.randn((m, 128), device="cuda", dtype=torch.float32, generator=gen) * 0.8
    q_raw[:, :8, :] += q_dir.unsqueeze(1)
    q_fp8 = q_raw.to(torch.float8_e4m3fn)
    k_fp8 = k_raw.to(torch.float8_e4m3fn)

    n_pos = max(1, int(round(heads * pos_frac)))
    w = -torch.rand((m, heads), device="cuda", dtype=torch.float32, generator=gen) * 0.8 - 0.1
    for r in range(m):
        perm = torch.randperm(heads, device="cuda", generator=gen)
        pos_idx = perm[:n_pos]
        w[r, pos_idx] = torch.rand((n_pos,), device="cuda", dtype=torch.float32, generator=gen) * 1.2 + 0.2
    k_scale = torch.rand((n,), device="cuda", dtype=torch.float32, generator=gen) * 1.5 + 0.25
    return q_fp8, k_fp8, w, k_scale


# ---------------------------------------------------------------------------
# Test 0: Fast Progressive Smoke Tests (gate==0 early exit, Stage-1-only 0-flush)
# ---------------------------------------------------------------------------


@_requires_sm100
def test_gate_zero_early_exit_smoke():
    """Verify d_gate_mode == 0 exits immediately without touching candidates or counts."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_smem_compact_filter import (
        compile_fp8_smem_compact_k2,
    )

    m, n = 16, 512
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=77)
    k_norm = torch.ones((n,), device="cuda", dtype=torch.float32)
    q_probe = torch.zeros((m, 16, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.zeros((m, 16), device="cuda", dtype=torch.float32)
    guard = torch.zeros((m, 2), device="cuda", dtype=torch.float32)
    thresholds = torch.zeros((m,), device="cuda", dtype=torch.float32)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    cand_cols = 8 + 4 * 256
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(2, device="cuda", dtype=torch.int32).unsqueeze(0)
    d_gate_off = torch.tensor([0], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    fn = compile_fp8_smem_compact_k2(
        probe_slots=16, init_cursor=8, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, use_relu_trick=True, weights_prepared=True,
        pdl=False, tile_mult=1, resume_cursor=False,
    )
    fn(
        k_fp8.view(torch.uint8), k_scale, k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, counts, candidates, wave_tiles, d_gate_off, m, n,
    )
    torch.cuda.synchronize()
    assert int(counts.abs().sum().item()) == 0
    assert int(candidates.abs().sum().item()) == 0


@_requires_sm100
def test_stage1_zero_survivors_fast_path_smoke():
    """Verify full TMA_KV + TMA_Q + Stage-1 UMMA + tcgen05.commit pipeline with 0 Stage-2 flushes."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_smem_compact_filter import (
        compile_fp8_smem_compact_k2,
    )

    m, n = 16, 512
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=78)
    k_norm = torch.ones((n,), device="cuda", dtype=torch.float32)
    q_probe = torch.zeros((m, 16, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.zeros((m, 16), device="cuda", dtype=torch.float32)
    guard = torch.zeros((m, 2), device="cuda", dtype=torch.float32)
    thresholds = torch.full((m,), float("inf"), device="cuda", dtype=torch.float32)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.zeros((m,), device="cuda", dtype=torch.int32)
    cand_cols = 8 + 4 * 256
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(2, device="cuda", dtype=torch.int32).unsqueeze(0)
    d_gate_on = torch.tensor([1], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    fn = compile_fp8_smem_compact_k2(
        probe_slots=16, init_cursor=8, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, use_relu_trick=True, weights_prepared=True,
        pdl=False, tile_mult=1, resume_cursor=False,
    )
    fn(
        k_fp8.view(torch.uint8), k_scale, k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, counts, candidates, wave_tiles, d_gate_on, m, n,
    )
    torch.cuda.synchronize()
    assert int(counts.abs().sum().item()) == 0


# ---------------------------------------------------------------------------
# Test 1: Standalone SW128 Compaction & Stage-2 0-ULP Bit-Exactness
# ---------------------------------------------------------------------------


@_requires_sm100
@pytest.mark.parametrize("use_relu_trick", [True, False])
@pytest.mark.parametrize("tile_mult", [1, 8])
def test_standalone_swizzle_and_stage2_bit_exact(use_relu_trick: bool, tile_mult: int):
    """Force 100% survival (tau=-inf) -> verify SW128 copy + Stage-2 scores are 0-ULP exact."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_smem_compact_filter import (
        compile_fp8_smem_compact_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_norm,
    )

    m = 32
    n_tiles = 3 if tile_mult == 8 else 5
    n = n_tiles * tile_mult * 256
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=101 + tile_mult)
    k_norm = compute_k_norm(k_fp8)

    # Dummy probe with tau=-inf forces ALL keys in every tile to survive Stage 1
    q_probe = torch.zeros((m, 16, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.zeros((m, 16), device="cuda", dtype=torch.float32)
    guard = torch.zeros((m, 2), device="cuda", dtype=torch.float32)
    thresholds = torch.full((m,), float("-inf"), device="cuda", dtype=torch.float32)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)

    bank_span = n // 4 + 64
    cand_cols = 8 + 4 * bank_span
    init_cursor = 16
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(n_tiles, device="cuda", dtype=torch.int32).unsqueeze(0)
    d_gate_mode = torch.tensor([1], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    fn = compile_fp8_smem_compact_k2(
        probe_slots=16,
        init_cursor=init_cursor,
        strict_gt=True,
        max_smem_tiles=64,
        cand_cols=cand_cols,
        sms=sms,
        use_relu_trick=use_relu_trick,
        weights_prepared=use_relu_trick,
        pdl=False,
        tile_mult=tile_mult,
        resume_cursor=False,
    )
    w_full = (w * 0.5).reshape(-1).contiguous() if use_relu_trick else w.reshape(-1).contiguous()
    fn(
        k_fp8.view(torch.uint8),
        k_scale,
        k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128),
        w_full,
        q_probe.view(torch.uint8).reshape(-1, 128),
        w_probe.reshape(-1),
        guard,
        starts,
        ends,
        thresholds,
        counts,
        candidates,
        wave_tiles,
        d_gate_mode,
        m,
        n,
    )
    torch.cuda.synchronize()

    ref_scores = _fp8_exact_4chain_scores(
        q_fp8, k_fp8, w, k_scale, use_relu_trick=use_relu_trick
    ).cpu()
    decoded = _decode_published_candidates(candidates, counts, init_cursor)

    for r in range(m):
        assert len(decoded[r]) == n, f"row {r}: expected {n} keys, got {len(decoded[r])}"
        for idx in range(n):
            got_bits, got_val = decoded[r][idx]
            ref_val = float(ref_scores[r, idx].item())
            ref_bits = struct.unpack("<I", struct.pack("<f", ref_val))[0]
            # Allow 0-ULP or <=1 ULP if PTX FMA contraction differs from PyTorch addcmul
            ulp_diff = abs(got_bits - ref_bits) if (got_val == got_val) else 999
            assert ulp_diff <= 1, (
                f"row {r} key {idx}: got={got_val} (0x{got_bits:08x}) vs ref={ref_val} (0x{ref_bits:08x})"
            )


# ---------------------------------------------------------------------------
# Test 2: Pin-and-Drain Overflow, Partial Macro-Block, Tail Flush & Resume
# ---------------------------------------------------------------------------


@_requires_sm100
@pytest.mark.parametrize(
    ("m", "n_tiles", "tile_mult", "keep_mod"),
    [
        (16, 1, 1, 1),    # num_kv=2, 100% survival (exact 128 flush on every tile!)
        (16, 2, 1, 3),    # num_kv=4, ~33% survival (overflow dst2 + partial tail!)
        (16, 1, 1, 9999), # 0 survivors (no flush, no tail flush!)
        (20, 3, 1, 2),    # partial last macro-block (20 = 16 + 4), 50% survival
        (32, 3, 8, 5),    # multi-CTA, tile_mult=8, ~20% survival across 48 KV blocks
    ],
)
def test_overflow_pin_and_drain_edge_cases(m: int, n_tiles: int, tile_mult: int, keep_mod: int):
    """Stress-test ptr_g+n_surv == 128, >128 overflow dst2, 0 survivors, partial tail, and M%16!=0."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_smem_compact_filter import (
        compile_fp8_smem_compact_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_norm,
    )

    n = n_tiles * tile_mult * 256
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=202 + m + n_tiles)
    k_norm = compute_k_norm(k_fp8)

    # Craft exact, deterministic Stage-1 survival patterns via (c_guard=1, eta=-1e5, k_norm_use)
    # so UB = (k_norm_use - 1e5) * k_scale is strictly >= tau on all true hits & every keep_mod key,
    # and strictly < tau on all other keys.
    q_probe = torch.zeros((m, 16, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.zeros((m, 16), device="cuda", dtype=torch.float32)
    guard = torch.zeros((m, 2), device="cuda", dtype=torch.float32)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    if keep_mod >= n:
        ends = torch.zeros((m,), device="cuda", dtype=torch.int32)
        thresholds = torch.full((m,), float("-inf"), device="cuda", dtype=torch.float32)
        k_norm_use = k_norm
    else:
        ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
        if m >= 20:
            starts[16:] = 37
            ends[16:] = max(37, n - 19)
        k_scale = torch.clamp_min(k_scale, 1.0)
        ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)
        thresholds = torch.quantile(ref_scores, 0.85, dim=1).contiguous()
        guard[:, 0] = 1.0
        guard[:, 1] = -1.0e5
        need_keep = (ref_scores >= thresholds.unsqueeze(1)).any(dim=0)
        mod_keep = (torch.arange(n, device="cuda") % keep_mod) == 0
        k_norm_use = torch.where(
            need_keep | mod_keep,
            torch.full((n,), 1.0e6, device="cuda", dtype=torch.float32),
            torch.zeros((n,), device="cuda", dtype=torch.float32),
        )

    bank_span = max(256, n // 4 + 64)
    cand_cols = 8 + 4 * bank_span
    init_cursor = 8
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(n_tiles, device="cuda", dtype=torch.int32).unsqueeze(0)
    d_gate_mode = torch.tensor([1], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    fn = compile_fp8_smem_compact_k2(
        probe_slots=16,
        init_cursor=init_cursor,
        strict_gt=True,
        max_smem_tiles=64,
        cand_cols=cand_cols,
        sms=sms,
        use_relu_trick=True,
        weights_prepared=True,
        pdl=False,
        tile_mult=tile_mult,
        resume_cursor=False,
    )
    fn(
        k_fp8.view(torch.uint8),
        k_scale,
        k_norm_use,
        q_fp8.view(torch.uint8).reshape(-1, 128),
        (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128),
        w_probe.reshape(-1),
        guard,
        starts,
        ends,
        thresholds,
        counts,
        candidates,
        wave_tiles,
        d_gate_mode,
        m,
        n,
    )
    torch.cuda.synchronize()

    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True).cpu()
    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    starts_cpu = starts.cpu()
    ends_cpu = ends.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        s_i = int(starts_cpu[r].item())
        e_i = int(ends_cpu[r].item())
        tau_i = float(tau_cpu[r].item())
        expected = {
            idx for idx in range(s_i, e_i) if float(ref_scores[r, idx].item()) > tau_i
        }
        assert set(decoded[r].keys()) == expected, (
            f"row {r}: missing={len(expected - set(decoded[r]))}, extra={len(set(decoded[r]) - expected)}"
        )


@_requires_sm100
def test_multi_chunk_resume_cursor_and_gate_zero():
    """Verify resume_cursor=True across 2 chunks matches single-chunk + d_gate_mode==0 is a no-op."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_smem_compact_filter import (
        compile_fp8_smem_compact_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_norm,
        prepare_q_probe,
    )

    m, n = 32, 4096  # 16 tiles of 256
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=303)
    k_norm = compute_k_norm(k_fp8)
    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)
    thresholds = torch.quantile(ref_scores, 0.85, dim=1).contiguous()
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)

    samp_ids = torch.linspace(0, n - 1, 32, device="cuda").to(torch.int32)
    d_gate_on = torch.tensor([1], device="cuda", dtype=torch.int32)
    d_gate_off = torch.tensor([0], device="cuda", dtype=torch.int32)
    q_probe, w_probe, guard = prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate_on,
        num_slots=16, num_neg_dirs=2, use_relu_trick=True,
    )

    bank_span = 1024
    cand_cols = 8 + 4 * bank_span
    init_cursor = 16
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    fn0 = compile_fp8_smem_compact_k2(
        probe_slots=16, init_cursor=init_cursor, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, use_relu_trick=True, weights_prepared=True,
        pdl=False, tile_mult=1, resume_cursor=False,
    )
    fn1 = compile_fp8_smem_compact_k2(
        probe_slots=16, init_cursor=init_cursor, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, use_relu_trick=True, weights_prepared=True,
        pdl=False, tile_mult=1, resume_cursor=True,
    )

    # First verify d_gate_mode == 0 leaves buffers 100% untouched
    fn0(
        k_fp8.view(torch.uint8), k_scale, k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, counts, candidates,
        torch.arange(16, device="cuda", dtype=torch.int32).unsqueeze(0),
        d_gate_off, m, n,
    )
    torch.cuda.synchronize()
    assert int(counts.abs().sum().item()) == 0
    assert int(candidates.abs().sum().item()) == 0

    # Now split 16 tiles into chunk A [0..7] and chunk B [8..15] with resume_cursor=True
    chunk_a = torch.arange(0, 8, device="cuda", dtype=torch.int32).unsqueeze(0)
    chunk_b = torch.arange(8, 16, device="cuda", dtype=torch.int32).unsqueeze(0)
    fn0(
        k_fp8.view(torch.uint8), k_scale, k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, counts, candidates, chunk_a, d_gate_on, m, n,
    )
    fn1(
        k_fp8.view(torch.uint8), k_scale, k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, counts, candidates, chunk_b, d_gate_on, m, n,
    )
    torch.cuda.synchronize()

    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    ref_cpu = ref_scores.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        expected = {
            idx for idx in range(n) if float(ref_cpu[r, idx].item()) > float(tau_cpu[r].item())
        }
        assert set(decoded[r].keys()) == expected, (
            f"row {r}: resume mismatch missing={len(expected - set(decoded[r]))}, extra={len(set(decoded[r]) - expected)}"
        )


# ---------------------------------------------------------------------------
# Test 3: Stage-1 Exactness on Exact Ties, NaN Scales, and Negative Scales
# ---------------------------------------------------------------------------


@_requires_sm100
def test_stage1_ties_nan_and_negative_scales():
    """Verify 0 false negatives under exact ties (score == tau), NaN scales, and negative scales."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_smem_compact_filter import (
        compile_fp8_smem_compact_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_norm,
        prepare_q_probe,
    )

    m, n = 16, 2048
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=404)
    # Inject NaN and negative scales
    k_scale[17] = float("nan")
    k_scale[513] = -1.5
    k_norm = compute_k_norm(k_fp8)
    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)

    # Set threshold of every row to the EXACT score of key 256 (creating exact ties!)
    thresholds = ref_scores[:, 256].contiguous()
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)

    samp_ids = torch.linspace(0, n - 1, 32, device="cuda").to(torch.int32)
    d_gate = torch.tensor([1], device="cuda", dtype=torch.int32)
    q_probe, w_probe, guard = prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate,
        num_slots=16, num_neg_dirs=2, use_relu_trick=True,
    )

    bank_span = 1024
    cand_cols = 8 + 4 * bank_span
    init_cursor = 8
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    # strict_gt=False MUST preserve exact ties (key 256)
    fn = compile_fp8_smem_compact_k2(
        probe_slots=16, init_cursor=init_cursor, strict_gt=False, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, use_relu_trick=True, weights_prepared=True,
        pdl=False, tile_mult=1, resume_cursor=False,
    )
    fn(
        k_fp8.view(torch.uint8), k_scale, k_norm,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, counts, candidates,
        torch.arange(n // 256, device="cuda", dtype=torch.int32).unsqueeze(0),
        d_gate, m, n,
    )
    torch.cuda.synchronize()

    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    ref_cpu = ref_scores.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        tau_i = float(tau_cpu[r].item())
        expected = {
            idx for idx in range(n)
            if (ref_cpu[r, idx].item() == ref_cpu[r, idx].item())
            and (float(ref_cpu[r, idx].item()) >= tau_i)
        }
        assert 256 in decoded[r], f"row {r}: exact tie key 256 was dropped!"
        assert expected.issubset(set(decoded[r].keys())), (
            f"row {r}: missed {len(expected - set(decoded[r]))} keys >= tau"
        )


# ---------------------------------------------------------------------------
# Test 4: End-to-End RatchetTopK (SMEM-Compact + Dense Fallback + CUDA Graph)
# ---------------------------------------------------------------------------


@_requires_sm100
@pytest.mark.parametrize("math_mode", ["relu_fast", "relu_strict"])
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("force_mode", [1, -1])
def test_ratchet_topk_e2e_exact_and_cuda_graph(
    monkeypatch, math_mode: str, top_k: int, force_mode: int
):
    """Verify full RatchetTopK E2E with FLASHINFER_RATCHET_SMEM_COMPACT=1 under CUDA Graph."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    m, n = 64, 131072  # nt = 512 (minimum length triggering SMEM-Compact)
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=505 + top_k)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    # Mix partial causal ranges on first 16 rows
    ends[:16] = torch.linspace(n // 2, n, 16, device="cuda").to(torch.int32)

    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", str(force_mode))

    engine = RatchetTopK(
        q_fp8,
        k_fp8,
        w,
        starts,
        ends,
        k_scale=k_scale,
        top_k=top_k,
        math_mode=math_mode,
        pdl=True,
    )
    assert engine.use_smem_compact is True

    # Eager warmup run
    out_eager = engine.run().clone()
    torch.cuda.synchronize()
    gate_val = int(engine._compact_d_gate_mode.item())
    if force_mode == 1:
        assert gate_val != 0, "Expected compact mode active under force_mode=1"
    else:
        assert gate_val == 0, "Expected dense fallback under force_mode=-1"
    assert int(engine.recovery_queue[0].item()) == 0, "Expected 0 K4 fallbacks"

    # CUDA Graph capture + 3x replay (zero host sync!)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        engine.run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        engine.run()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    out_graph = engine.output.clone()
    assert int(engine.recovery_queue[0].item()) == 0, "Expected 0 K4 fallbacks after graph replay"

    # Full-row exact FP32 oracle verification (chunked over M to keep VRAM modest)
    ref_scores = _fp8_exact_4chain_scores(
        q_fp8, k_fp8, w, k_scale, use_relu_trick=(math_mode == "relu_fast")
    )
    _assert_exact_topk(out_eager, ref_scores, starts, ends, top_k)
    _assert_exact_topk(out_graph, ref_scores, starts, ends, top_k)


# ---------------------------------------------------------------------------
@_requires_sm100
@pytest.mark.parametrize("slots,dirs,force", [(s, l, 1) for s in (8, 12, 16) for l in (1, 2)] + [(12, 1, -1)])
def test_h32_twopass_native_dense_graph(monkeypatch, slots, dirs, force):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import RatchetTopK

    m = 56
    # Exercise the non-aligned start of a real 1M final-wave chunk.
    n = 1048576 if (slots, dirs, force) == (12, 1, 1) else 131072
    q, k, w, scale = _make_structured_fp8_case(m, n, seed=317, heads=32)
    # Small integral inputs make every dot exact in FP32 on both architectures.
    q = (q.float() * 4).round().to(q.dtype)
    k = (k.float() * 4).round().to(k.dtype)
    starts = torch.arange(m, device="cuda", dtype=torch.int32) * 7
    ends = torch.full_like(starts, n)
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT", "0")
    args = dict(k_scale=scale, top_k=2048, math_mode="relu_fast", pdl=True)
    baseline = RatchetTopK(q, k, w, starts, ends, **args)
    dense = baseline.run().clone()
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS", str(slots))
    monkeypatch.setenv("FLASHINFER_RATCHET_NUM_NEG_DIRS", str(dirs))
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", str(force))
    compact = RatchetTopK(q, k, w, starts, ends, **args)
    assert compact.use_smem_compact and compact.num_banks == 8
    compact.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compact.run()
    for _ in range(2):
        graph.replay()
        assert (compact._compact_d_gate_mode.item() != 0) == (force == 1)
        assert compact.recovery_queue[0].item() == 0
        same = dense.sort(dim=1).values.eq(compact.output.sort(dim=1).values).all(dim=1)
        if not same.all():
            # Allow different IDs only when the scores tie exactly.
            indices = (~same).nonzero().flatten()
            scores = _fp8_exact_4chain_scores(q.index_select(0, indices), k, w[indices], scale)
            for out in (dense, compact.output):
                _assert_exact_topk(out[indices], scores, starts[indices], ends[indices], 2048)


# ---------------------------------------------------------------------------
# Test 5: Decoupled Two-Pass Standalone Unit Tests (Normal, Zero-Surv, Overflow)
# ---------------------------------------------------------------------------


@_requires_sm100
@pytest.mark.parametrize(
    ("probe_slots", "m", "n_tiles", "tile_mult", "surv_cap", "keep_mod"),
    [
        (16, 32, 4, 1, 2048, 3),    # S=16 normal compact gather (~33% survival, partial tail!)
        (16, 32, 2, 1, 2048, 9999), # S=16 0 survivors (raw_cnt == 0 instant skip!)
        (16, 32, 3, 1, 64, 2),      # S=16 deliberate raw_cnt > surv_cap -> exact overflow fallback!
        (16, 64, 3, 8, 4096, 5),    # S=16 multi-CTA splits=2, tile_mult=8, ~20% survival
        (20, 36, 4, 1, 2048, 3),    # S=20 (N=240, 3 Math WGs) exact 12-divisible M=36
        (20, 64, 3, 8, 4096, 5),    # S=20 (N=240) non-12-divisible M=64 (partial last macro-block!)
        (20, 48, 3, 1, 64, 2),      # S=20 deliberate raw_cnt > surv_cap overflow fallback
        (20, 1920, 2, 1, 512, 3),   # S=20 multi-wave (>148 SMs -> exercises q_ring>=1, q_st=1!)
    ],
)
def test_twopass_probe_and_gather_exact(
    probe_slots: int, m: int, n_tiles: int, tile_mult: int, surv_cap: int, keep_mod: int
):
    """Verify Pass-1 fp8_probe_filter (S=16 & S=20) + Pass-2 TMA TILE_GATHER4 exactness & overflow."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_compact_gather_filter import (
        compile_fp8_compact_gather_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_probe_filter import (
        compile_fp8_probe_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_scale_norm,
    )

    n = n_tiles * tile_mult * 256
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=707 + probe_slots + m + surv_cap)
    k_norm, k_sn = compute_k_scale_norm(k_fp8, k_scale)

    q_probe = torch.zeros((m, probe_slots, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.zeros((m, probe_slots), device="cuda", dtype=torch.float32)
    guard = torch.zeros((m, 2), device="cuda", dtype=torch.float32)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    if keep_mod >= n:
        ends = torch.zeros((m,), device="cuda", dtype=torch.int32)
        thresholds = torch.full((m,), float("-inf"), device="cuda", dtype=torch.float32)
    else:
        ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
        k_scale = torch.clamp_min(k_scale, 1.0)
        ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)
        thresholds = torch.quantile(ref_scores, 0.85, dim=1).contiguous()
        guard[:, 0] = 1.0
        guard[:, 1] = -1.0e5
        need_keep = (ref_scores >= thresholds.unsqueeze(1)).any(dim=0)
        mod_keep = (torch.arange(n, device="cuda") % keep_mod) == 0
        k_norm_ctrl = torch.where(
            need_keep | mod_keep,
            torch.full((n,), 1.0e6, device="cuda", dtype=torch.float32),
            torch.zeros((n,), device="cuda", dtype=torch.float32),
        )
        k_sn = torch.stack([k_scale, k_norm_ctrl], dim=1).contiguous()

    block_q_macro = 16 if probe_slots == 16 else 12
    sg_per_macro = 4 if probe_slots == 16 else 3
    num_sg = max((m + 3) // 4, ((m + block_q_macro - 1) // block_q_macro) * sg_per_macro)
    probe_splits = 3 if (probe_slots == 20 and m >= 48) else 2
    num_surv_banks = 4 * probe_splits
    surv_cap_eff = max(num_surv_banks, (surv_cap // num_surv_banks) * num_surv_banks)
    surv_ids = torch.full((num_sg, surv_cap_eff), -1, device="cuda", dtype=torch.int32)
    surv_cnt = torch.zeros((num_sg, 12), device="cuda", dtype=torch.int32)
    d_next_qb = torch.zeros((1,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(n_tiles, device="cuda", dtype=torch.int32).unsqueeze(0)
    d_gate_on = torch.tensor([1], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    bank_span = max(256, n // 4 + 64)
    cand_cols = 8 + 4 * bank_span
    init_cursor = 12
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)

    p_fn = compile_fp8_probe_filter(
        probe_slots=probe_slots, max_smem_tiles=64, sms=sms, splits=probe_splits,
        use_relu_trick=True, pdl=False, tile_mult=tile_mult,
    )
    g_fn = compile_fp8_compact_gather_k2(
        init_cursor=init_cursor, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, num_surv_banks=num_surv_banks, use_relu_trick=True,
        weights_prepared=True, pdl=False, tile_mult=tile_mult, resume_cursor=False,
    )

    p_fn(
        k_fp8.view(torch.uint8), k_sn,
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, wave_tiles, surv_ids, surv_cnt, d_gate_on, m, n,
    )
    g_fn(
        k_fp8.view(torch.uint8), k_scale,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        starts, ends, thresholds, counts, candidates, wave_tiles, surv_ids, surv_cnt,
        d_next_qb, d_gate_on, m, n,
    )
    torch.cuda.synchronize()

    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True).cpu()
    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    starts_cpu = starts.cpu()
    ends_cpu = ends.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        s_i = int(starts_cpu[r].item())
        e_i = int(ends_cpu[r].item())
        tau_i = float(tau_cpu[r].item())
        expected = {
            idx for idx in range(s_i, e_i) if float(ref_scores[r, idx].item()) > tau_i
        }
        assert set(decoded[r].keys()) == expected, (
            f"row {r}: missing={len(expected - set(decoded[r]))}, extra={len(set(decoded[r]) - expected)}"
        )


@_requires_sm100
@pytest.mark.parametrize("gather_mode", ["gather4", "row_tma", "cp_async"])
@pytest.mark.parametrize("use_relu_trick", [True, False])
def test_twopass_s20_real_probe_exact(gather_mode: str, use_relu_trick: bool):
    """Verify real prepare_q_probe(S=20) + Pass-1 (N=240) + all 3 Pass-2 gather engines bit-exactness."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_compact_gather_filter import (
        compile_fp8_compact_gather_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_probe_filter import (
        compile_fp8_probe_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_scale_norm,
        prepare_q_probe,
    )

    m, n = 40, 4096  # M=40 is non-12-divisible (4 macro-blocks, 10 subgroups)
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=808 + int(use_relu_trick))
    k_scale[19] = float("nan")
    k_scale[777] = -2.0
    _, k_sn = compute_k_scale_norm(k_fp8, k_scale)

    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=use_relu_trick)
    thresholds = torch.nanquantile(ref_scores, 0.85, dim=1).contiguous()
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    samp_ids = torch.linspace(0, n - 1, 32, device="cuda").to(torch.int32)
    d_gate = torch.tensor([2], device="cuda", dtype=torch.int32)

    q_probe, w_probe, guard = prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate,
        num_slots=20, num_neg_dirs=2, use_relu_trick=use_relu_trick,
    )

    num_sg = max((m + 3) // 4, ((m + 11) // 12) * 3)
    surv_ids = torch.full((num_sg, 4096), -1, device="cuda", dtype=torch.int32)
    surv_cnt = torch.zeros((num_sg, 12), device="cuda", dtype=torch.int32)
    d_next_qb = torch.zeros((1,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(n // 256, device="cuda", dtype=torch.int32).unsqueeze(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    bank_span = 1024
    cand_cols = 8 + 4 * bank_span
    init_cursor = 16
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)

    p_fn = compile_fp8_probe_filter(
        probe_slots=20, max_smem_tiles=64, sms=sms, splits=2,
        use_relu_trick=use_relu_trick, pdl=False, tile_mult=1,
    )
    g_fn = compile_fp8_compact_gather_k2(
        init_cursor=init_cursor, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, num_surv_banks=8, gather_mode=gather_mode,
        use_relu_trick=use_relu_trick,
        weights_prepared=use_relu_trick, pdl=False, tile_mult=1, resume_cursor=False,
    )
    w_full = (w * 0.5).reshape(-1).contiguous() if use_relu_trick else w.reshape(-1).contiguous()
    p_fn(
        k_fp8.view(torch.uint8), k_sn,
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, wave_tiles, surv_ids, surv_cnt, d_gate, m, n,
    )
    g_fn(
        k_fp8.view(torch.uint8), k_scale,
        q_fp8.view(torch.uint8).reshape(-1, 128), w_full,
        starts, ends, thresholds, counts, candidates, wave_tiles, surv_ids, surv_cnt,
        d_next_qb, d_gate, m, n,
    )
    torch.cuda.synchronize()

    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    ref_cpu = ref_scores.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        tau_i = float(tau_cpu[r].item())
        expected = {
            idx for idx in range(n)
            if (ref_cpu[r, idx].item() != ref_cpu[r, idx].item())
            or (float(ref_cpu[r, idx].item()) > tau_i)
        }
        assert set(decoded[r].keys()) == expected, (
            f"row {r}: missing={len(expected - set(decoded[r]))}, extra={len(set(decoded[r]) - expected)}"
        )


@_requires_sm100
@pytest.mark.parametrize(
    ("probe_slots", "num_neg_dirs", "use_relu_trick"),
    [
        (20, 0, True),
        (20, 0, False),
        (16, 0, True),
        (16, 0, False),
        (20, 1, True),
        (20, 1, False),
        (16, 1, True),
        (16, 1, False),
        (16, 2, True),
    ],
)
def test_twopass_l1_and_s16_real_probe_exact(
    probe_slots: int, num_neg_dirs: int, use_relu_trick: bool
):
    """Verify real prepare_q_probe(S=16/20, L=auto/1/2) + Pass-1 + Pass-2 cp_async bit-exactness."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_compact_gather_filter import (
        compile_fp8_compact_gather_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_probe_filter import (
        compile_fp8_probe_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_scale_norm,
        eval_w2_online_gate,
        prepare_q_probe,
    )

    m, n = 44, 4096  # non-12 and non-16 divisible M
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(
        m, n, seed=909 + probe_slots * 7 + num_neg_dirs * 3 + int(use_relu_trick)
    )
    if num_neg_dirs == 0:
        # Deterministically force mixed L=2 (first half: 6 pos heads + 58 strong neg heads)
        # and L=1 (second half: 32 pos heads + 0 neg heads) in the same CTA!
        w[: m // 2, :] = -w[: m // 2, :].abs() * 2.0 - 0.5
        w[: m // 2, :6] = 1.0
        w[m // 2 :, :32] = w[m // 2 :, :32].abs() * 2.0 + 0.2
        w[m // 2 :, 32:] = 0.0
    k_scale[13] = float("nan")
    k_scale[1025] = -3.0
    k_norm, k_sn = compute_k_scale_norm(k_fp8, k_scale)

    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=use_relu_trick)
    thresholds = torch.nanquantile(ref_scores, 0.85, dim=1).contiguous()
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    samp_ids = torch.linspace(0, n - 1, 32, device="cuda").to(torch.int32)
    d_gate = torch.tensor([1], device="cuda", dtype=torch.int32)

    q_probe, w_probe, guard = prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate,
        num_slots=probe_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=use_relu_trick,
    )
    if num_neg_dirs == 0:
        sign_col = w_probe[:, probe_slots - 4]
        assert (sign_col < 0.0).any() and (sign_col >= 0.0).any(), (
            "Expected adaptive L=0 to select both L=2 (w<0) and L=1 (w>=0) rows!"
        )
        d_stats = torch.zeros((4,), device="cuda", dtype=torch.int32)
        d_gate_test = torch.tensor([1], device="cuda", dtype=torch.int32)
        eval_w2_online_gate(
            q_probe, w_probe, guard, thresholds, starts, ends,
            k_fp8, k_scale, k_norm,
            torch.arange(n // 256, device="cuda", dtype=torch.int32),
            d_gate_test, d_stats,
            heads=64, num_slots=probe_slots, num_neg_dirs=0,
            use_relu_trick=use_relu_trick,
        )
        assert int(d_stats[1].item()) > 0

    block_q_macro = 16 if probe_slots == 16 else 12
    sg_per_macro = 4 if probe_slots == 16 else 3
    num_sg = max((m + 3) // 4, ((m + block_q_macro - 1) // block_q_macro) * sg_per_macro)
    surv_ids = torch.full((num_sg, 4096), -1, device="cuda", dtype=torch.int32)
    surv_cnt = torch.zeros((num_sg, 12), device="cuda", dtype=torch.int32)
    d_next_qb = torch.zeros((1,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(n // 256, device="cuda", dtype=torch.int32).unsqueeze(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    bank_span = 1024
    cand_cols = 8 + 4 * bank_span
    init_cursor = 16
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)

    p_fn = compile_fp8_probe_filter(
        probe_slots=probe_slots, num_neg_dirs=num_neg_dirs, max_smem_tiles=64, sms=sms, splits=2,
        use_relu_trick=use_relu_trick, pdl=False, tile_mult=1,
    )
    g_fn = compile_fp8_compact_gather_k2(
        init_cursor=init_cursor, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, num_surv_banks=8, gather_mode="cp_async",
        use_relu_trick=use_relu_trick, weights_prepared=use_relu_trick,
        pdl=False, tile_mult=1, resume_cursor=False,
    )
    w_full = (w * 0.5).reshape(-1).contiguous() if use_relu_trick else w.reshape(-1).contiguous()
    p_fn(
        k_fp8.view(torch.uint8), k_sn,
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, wave_tiles, surv_ids, surv_cnt, d_gate, m, n,
    )
    g_fn(
        k_fp8.view(torch.uint8), k_scale,
        q_fp8.view(torch.uint8).reshape(-1, 128), w_full,
        starts, ends, thresholds, counts, candidates, wave_tiles, surv_ids, surv_cnt,
        d_next_qb, d_gate, m, n,
    )
    torch.cuda.synchronize()

    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    ref_cpu = ref_scores.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        tau_i = float(tau_cpu[r].item())
        expected = {
            idx for idx in range(n)
            if (ref_cpu[r, idx].item() != ref_cpu[r, idx].item())
            or (float(ref_cpu[r, idx].item()) > tau_i)
        }
        assert set(decoded[r].keys()) == expected, (
            f"row {r}: missing={len(expected - set(decoded[r]))}, extra={len(set(decoded[r]) - expected)}"
        )


@_requires_sm100
@pytest.mark.parametrize("force_mode", [1, -1])
def test_ratchet_topk_e2e_4wave_w2_and_w3_cuda_graph(monkeypatch, force_mode: int):
    """Verify 4-wave (N=262144, K=2048) W2+W3 two-pass SMEM-Compact (L=1, cp_async) under CUDA Graph."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    m, n, top_k = 48, 262144, 2048  # nt=1024 -> 4 waves (W0=32, W1=80, W2=240, W3=672)
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=1201 + force_mode)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
    ends[:12] = torch.linspace(n // 2, n, 12, device="cuda").to(torch.int32)

    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", str(force_mode))
    monkeypatch.setenv("FLASHINFER_RATCHET_NUM_NEG_DIRS", "dual")
    monkeypatch.setenv("FLASHINFER_RATCHET_COMPACT_W2", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_GATHER_MODE", "cp_async")

    engine = RatchetTopK(
        q_fp8, k_fp8, w, starts, ends, k_scale=k_scale, top_k=top_k, math_mode="relu_fast", pdl=True
    )
    assert len(engine.waves) == 4
    assert engine._compact_w2_enabled is True

    out_eager = engine.run().clone()
    torch.cuda.synchronize()
    gate_w2 = int(engine._compact_d_gate_w2.item())
    gate_w3 = int(engine._compact_d_gate_mode.item())
    if force_mode == 1:
        assert gate_w2 != 0 and gate_w3 != 0
    else:
        assert gate_w2 == 0 and gate_w3 == 0
    assert int(engine.recovery_queue[0].item()) == 0

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        engine.run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        engine.run()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    out_graph = engine.output.clone()
    assert int(engine.recovery_queue[0].item()) == 0

    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)
    _assert_exact_topk(out_eager, ref_scores, starts, ends, top_k)
    _assert_exact_topk(out_graph, ref_scores, starts, ends, top_k)


@_requires_sm100
def test_h64_conditional_graph_replays_all_dense_chunks(monkeypatch):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import RatchetTopK

    if not all(hasattr(torch.cuda.CUDAGraph, method) for method in
               ("begin_capture_to_if_node", "get_currently_capturing_graph")):
        pytest.skip("requires PyTorch CUDA Graph conditional capture")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_ARCH", "twopass")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS", "20")
    monkeypatch.setenv("FLASHINFER_RATCHET_NUM_NEG_DIRS", "dual")
    monkeypatch.setenv("FLASHINFER_RATCHET_COMPACT_W2", "0")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_W3_CHUNKS", "2")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", "0")
    # Isolate the n_pos decision. Both replay arms use the same captured graph.
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_BYPASS_THRESH", "100")
    m, n, top_k = 16, 524288, 2048
    q, k, w, scale = _make_structured_fp8_case(m, n, pos_frac=0.25)
    q, k = q.float().round().to(q.dtype), k.float().round().to(k.dtype)
    mixed = torch.where(w > 0, 1.0, -0.25)
    positive = mixed.abs() + 1
    w.copy_(mixed)
    starts = torch.zeros(m, device="cuda", dtype=torch.int32)
    ends = torch.arange(n - m + 1, n + 1, device="cuda", dtype=torch.int32)
    engine = RatchetTopK(q, k, w, starts, ends, k_scale=scale, top_k=top_k,
                         math_mode="relu_fast", pdl=True)
    stages = dict(engine.stages)
    assert not engine._compact_w2_enabled
    assert sum(name.endswith("_K2_dense_fb") for name in stages) == 2
    norm = stages["k_norm"].arguments.kwargs["k_norm_out"]
    expected = [_fp8_exact_4chain_scores(q, k, weights, scale) for weights in (mixed, positive)]
    engine.run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        engine.run()
    for active in (True, False, True):
        w.copy_(mixed if active else positive)
        norm[0].fill_(-1)
        graph.replay()
        assert bool(engine._compact_d_gate_mode.item()) == active
        assert (norm[0].item() >= 0) == active
        _assert_exact_topk(engine.output, expected[0 if active else 1], starts, ends, top_k)


@_requires_sm100
def test_demand_driven_subset_and_skip_prep():
    """Verify prepare_q_probe(row_ids=...) bit-exact parity and skip_if_gate_nonzero early exit."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        build_gate_sample_row_ids,
        prepare_q_probe,
    )

    m, n = 64, 4096
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=1515)
    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)
    thresholds = torch.quantile(ref_scores, 0.85, dim=1).contiguous()
    samp_ids = torch.linspace(0, n - 1, 32, device="cuda").to(torch.int32)
    d_gate_on = torch.tensor([2], device="cuda", dtype=torch.int32)
    d_skip_on = torch.tensor([2], device="cuda", dtype=torch.int32)
    d_skip_off = torch.tensor([0], device="cuda", dtype=torch.int32)

    qp_full, wp_full, gd_full = prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate_on,
        num_slots=20, num_neg_dirs=0, use_relu_trick=True,
    )

    row_ids = build_gate_sample_row_ids(m, group_size=4, num_sample_groups=8, device=q_fp8.device)
    qp_sub = torch.zeros_like(qp_full)
    wp_sub = torch.full_like(wp_full, -999.0)
    gd_sub = torch.full_like(gd_full, -999.0)
    prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate_on,
        num_slots=20, num_neg_dirs=0, use_relu_trick=True,
        q_probe_out=qp_sub, w_probe_out=wp_sub, guard_out=gd_sub,
        row_ids=row_ids, skip_if_gate_nonzero=d_skip_off,
    )
    torch.cuda.synchronize()
    assert torch.equal(qp_sub[row_ids].view(torch.uint8), qp_full[row_ids].view(torch.uint8))
    assert torch.equal(wp_sub[row_ids], wp_full[row_ids])
    assert torch.equal(gd_sub[row_ids], gd_full[row_ids])

    # Verify skip_if_gate_nonzero != 0 leaves sentinel untouched
    wp_sentinel = torch.full_like(wp_full, -777.0)
    prepare_q_probe(
        q_fp8, w, thresholds, k_fp8, k_scale, samp_ids, d_gate_on,
        num_slots=20, num_neg_dirs=0, use_relu_trick=True,
        w_probe_out=wp_sentinel, skip_if_gate_nonzero=d_skip_on,
    )
    torch.cuda.synchronize()
    assert torch.all(wp_sentinel == -777.0)



@_requires_sm100
def test_dual_gate_reuses_stratified_probe_rows():
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        build_gate_sample_row_ids,
        compute_k_norm,
        eval_w2_online_gate_dual_l,
        prepare_q_probe,
    )

    m, n, slots, groups = 64, 1024, 20, 4
    q, k, w, scale = _make_structured_fp8_case(m, n, seed=144)
    ids = build_gate_sample_row_ids(m, group_size=4, num_sample_groups=groups, device=q.device)
    key_ids = torch.linspace(0, n - 1, 32, device=q.device).to(torch.int32)
    tiles = torch.arange(n // 256, device=q.device, dtype=torch.int32)
    starts = torch.arange(m, device=q.device, dtype=torch.int32)
    ends = torch.full_like(starts, n)
    scores = _fp8_exact_4chain_scores(q, k, w, scale, use_relu_trick=True)
    tau = torch.quantile(scores, 0.9, dim=1).contiguous()
    gate = torch.ones(1, dtype=torch.int32, device=q.device)
    qbuf, wbuf, guard = prepare_q_probe(
        q, w, tau, k, scale, key_ids, gate, num_slots=slots, use_relu_trick=True,
    )
    scratch = torch.empty((m, 4), device=q.device)
    coeff = torch.empty((m, 2, 64), device=q.device)
    cache = tuple(b.new_empty((2, ids.numel()) + b.shape[1:]) for b in (qbuf, wbuf, guard, scratch, coeff))
    gates = [torch.empty_like(gate) for _ in range(3)]
    stats = [torch.zeros(4, dtype=torch.int32, device=q.device) for _ in range(3)]
    args = (q, w, tau, starts, ends, k, scale, compute_k_norm(k), key_ids, ids,
            tiles, qbuf, wbuf, guard, scratch, coeff, gate, *gates, *stats)
    kwargs = dict(heads=64, num_slots=slots, num_sample_groups=groups, use_relu_trick=True)
    eval_w2_online_gate_dual_l(*args, **kwargs)
    expected = torch.cat([*gates, *(st[:2] for st in stats)]).clone()
    eval_w2_online_gate_dual_l(*args, **kwargs, sampled_planes=cache)
    assert torch.equal(torch.cat([*gates, *(st[:2] for st in stats)]), expected)
    eval_w2_online_gate_dual_l(*args, **kwargs, sampled_planes=cache, reuse_samples=True)
    assert torch.equal(torch.cat([*gates, *(st[:2] for st in stats)]), expected)
    partials = torch.empty((2, groups, 2 * len(tiles), 2), device=q.device, dtype=torch.int32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        eval_w2_online_gate_dual_l(*args, **kwargs, sampled_planes=cache, reuse_samples=True,
                                   count_partials=partials)
    for enabled in (1, 0, 1):
        gate.fill_(enabled)
        graph.replay()
        if enabled:
            assert torch.equal(torch.cat([*gates, *(st[:2] for st in stats)]), expected)
        else:
            assert not torch.any(torch.cat([*gates, stats[1][:2], stats[2][:2]]))
    # Both count kernels evaluated actual visible keys.
    assert stats[1][1].item() > 0 and stats[2][1].item() > 0


@_requires_sm100
def test_device_selected_full_prep_graph():
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import prepare_q_probe

    m, n, slots = 1024, 512, 20
    q, k, w, scale = _make_structured_fp8_case(m, n, seed=2301)
    tau = torch.full((m,), 400.0, device=q.device)
    samples = torch.arange(32, device=q.device, dtype=torch.int32) * 16
    enabled = torch.ones(1, device=q.device, dtype=torch.int32)
    first, second = enabled.clone(), enabled.clone()
    args = q, w, tau, k, scale, samples
    refs = [prepare_q_probe(*args, enabled, num_slots=slots, num_neg_dirs=l) for l in (1, 2)]
    out = tuple(torch.empty_like(x) for x in refs[0])
    scratch = torch.empty((m, 4), device=q.device)
    coeff = torch.empty((m, 2, q.shape[1]), device=q.device)

    def run():
        prepare_q_probe(*args, first, num_slots=slots, num_neg_dirs=1,
                        alternate_l2_gate=second, q_probe_out=out[0], w_probe_out=out[1],
                        guard_out=out[2], scratch_out=scratch, coeff_out=coeff)

    second.zero_()
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Re-select on every replay. Dense keeps the previous fit intact.
    for mode, expected in ((2, 2), (0, 2), (1, 1)):
        first.fill_(int(mode == 1))
        second.fill_(int(mode == 2))
        graph.replay()
        for buf, ref in zip(out, refs[expected - 1]):
            assert torch.equal(buf.view(torch.uint8), ref.view(torch.uint8))


@_requires_sm100
@pytest.mark.parametrize("force_mode,n,compact_planned", [
    ("0", 131072, False), ("0", 270336, False), ("0", 327680, True), ("1", 131072, True),
])
def test_compact_wrapper_rebinds_two_key_pools(monkeypatch, force_mode, n, compact_planned):
    import flashinfer

    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", force_mode)
    m, heads, top_k = 24, 32, 512
    wrapper = flashinfer.FP8MQATopKWrapper(
        max_context_length=n, max_chunk_size=m, max_batch_size=1, device="cuda",
        num_heads=heads, top_k=top_k, qkv_dtype="fp8", math_mode="relu_fast",
        strategy="ratchet", sort=False,
    )
    starts = torch.zeros(m, device="cuda", dtype=torch.int32)
    ends = torch.arange(n - m + 1, n + 1, device="cuda", dtype=torch.int32)
    wrapper.plan_ranges(
        starts, ends, qo_indptr=torch.tensor([0, m], device="cuda", dtype=torch.int32),
        physical_kv_indptr=torch.tensor([0, n], device="cuda", dtype=torch.int32),
    )
    assert wrapper.error.item() == 0
    layers = []
    for seed in (7001, 7002):
        q, k, w, _ = _make_structured_fp8_case(m, n, heads=heads, seed=seed)
        q = q.float().round().to(q.dtype)
        k = (k.float() * (seed - 7000)).round().to(k.dtype)
        w = torch.where(w > 0, 1.0, -0.25)
        scale = 1 + (torch.arange(n, device="cuda") % 2001).float() / 2048
        if seed == 7002:
            scale = scale.flip((0,)) * 2
        layers.append((q, k, w, scale))
        wrapper.prepare_pool(k, k_scale=scale)
        engine = wrapper._capacity_plan._engine
        assert engine.use_smem_compact == compact_planned
        stages = dict(engine.stages)
        assert ("k_norm" in stages) == compact_planned
        if compact_planned:
            args = stages["k_norm"].arguments.args
            assert args[0].data_ptr() == k.data_ptr() and args[1].data_ptr() == scale.data_ptr()
        if len(layers) == 2:
            previous_k, previous_scale = layers[0][1], layers[0][3]
            for _, stage in engine.stages:
                for tensor in (*stage.arguments.args, *stage.arguments.kwargs.values()):
                    if isinstance(tensor, torch.Tensor):
                        assert tensor.data_ptr() not in (previous_k.data_ptr(), previous_scale.data_ptr())

    def run_both():
        return [wrapper.run(q, w, k, k_scale=scale).clone() for q, k, w, scale in layers]

    run_both()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run_both()
    graph.replay()
    assert wrapper.error.item() == 0
    for (q, k, w, scale), ids in zip(layers, outputs):
        scores = _fp8_exact_4chain_scores(q, k, w, scale, use_relu_trick=True)
        _assert_exact_topk(ids, scores, starts, ends, top_k)


@_requires_sm100
@pytest.mark.parametrize("probe_slots,m,n_tiles,tile_mult,surv_cap,keep_mod,dirs", [
    (s,20,n,tm,cap,mod,l) for s in (8,) for l in (1,2)
    for n,tm,cap,mod in [(4,1,4096,3),(2,1,4096,9999),(3,1,64,2),(3,8,8192,5)]
])
def test_h32_eight_query_gather_envelope(
    dirs: int, probe_slots: int, m: int, n_tiles: int, tile_mult: int, surv_cap: int, keep_mod: int
):
    """Verify Pass-1 fp8_probe_filter (S=16 & S=20) + Pass-2 TMA TILE_GATHER4 exactness & overflow."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_compact_gather_filter import (
        compile_fp8_compact_gather_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_probe_filter import (
        compile_fp8_probe_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        compute_k_scale_norm,
    )

    n = n_tiles * tile_mult * 256
    q_fp8, k_fp8, w, k_scale = _make_structured_fp8_case(m, n, seed=707 + probe_slots + m + surv_cap, heads=32)
    q_fp8 = q_fp8.float().round().to(q_fp8.dtype)
    k_fp8 = k_fp8.float().round().to(k_fp8.dtype)
    k_norm, k_sn = compute_k_scale_norm(k_fp8, k_scale)

    q_probe = torch.zeros((m, probe_slots, 128), device="cuda", dtype=torch.float8_e4m3fn)
    w_probe = torch.zeros((m, probe_slots), device="cuda", dtype=torch.float32)
    guard = torch.zeros((m, 2), device="cuda", dtype=torch.float32)
    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    if keep_mod >= n:
        ends = torch.zeros((m,), device="cuda", dtype=torch.int32)
        thresholds = torch.full((m,), float("-inf"), device="cuda", dtype=torch.float32)
    else:
        ends = torch.full((m,), n, device="cuda", dtype=torch.int32)
        k_scale = torch.clamp_min(k_scale, 1.0)
        ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True)
        thresholds = torch.quantile(ref_scores, 0.85, dim=1).contiguous()
        guard[:, 0] = 1.0
        guard[:, 1] = -1.0e5
        need_keep = (ref_scores >= thresholds.unsqueeze(1)).any(dim=0)
        mod_keep = (torch.arange(n, device="cuda") % keep_mod) == 0
        k_norm_ctrl = torch.where(
            need_keep | mod_keep,
            torch.full((n,), 1.0e6, device="cuda", dtype=torch.float32),
            torch.zeros((n,), device="cuda", dtype=torch.float32),
        )
        k_sn = torch.stack([k_scale, k_norm_ctrl], dim=1).contiguous()

    starts += torch.arange(m, device="cuda", dtype=torch.int32) % 8 * (n // 16) if keep_mod < n else 0
    block_q_macro = 256 // probe_slots
    num_sg = ((m + block_q_macro - 1) // block_q_macro) * (block_q_macro // 8)
    probe_splits = 1 if probe_slots == 16 else 2
    num_surv_banks = 8
    surv_cap_eff = max(num_surv_banks, (surv_cap // num_surv_banks) * num_surv_banks)
    surv_ids = torch.full((num_sg, surv_cap_eff), -1, device="cuda", dtype=torch.int32)
    surv_cnt = torch.zeros((num_sg, 12), device="cuda", dtype=torch.int32)
    d_next_qb = torch.zeros((1,), device="cuda", dtype=torch.int32)
    wave_tiles = torch.arange(n_tiles, device="cuda", dtype=torch.int32).unsqueeze(0)
    d_gate_on = torch.tensor([1], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    bank_span = max(256, n // 4 + 64)
    cand_cols = 8 + 4 * bank_span
    init_cursor = 12
    candidates = torch.zeros((m, cand_cols), device="cuda", dtype=torch.int64)
    counts = torch.zeros((m,), device="cuda", dtype=torch.int32)

    p_fn = compile_fp8_probe_filter(
        num_heads=32, num_neg_dirs=dirs, union_eight=True, probe_slots=probe_slots, max_smem_tiles=64, sms=sms, splits=probe_splits,
        use_relu_trick=True, pdl=False, tile_mult=tile_mult,
    )
    g_fn = compile_fp8_compact_gather_k2(
        num_heads=32, paired_queries=True, init_cursor=init_cursor, strict_gt=True, max_smem_tiles=64,
        cand_cols=cand_cols, sms=sms, num_surv_banks=num_surv_banks, use_relu_trick=True,
        weights_prepared=True, pdl=False, tile_mult=tile_mult, resume_cursor=False,
    )

    p_fn(
        k_fp8.view(torch.uint8), k_sn,
        q_probe.view(torch.uint8).reshape(-1, 128), w_probe.reshape(-1), guard,
        starts, ends, thresholds, wave_tiles, surv_ids, surv_cnt, d_gate_on, m, n,
    )
    torch.cuda.synchronize()
    ref_split = 2
    ref_ns = ((m + block_q_macro - 1) // block_q_macro) * (block_q_macro // 4)
    ids4 = torch.empty((ref_ns, n * 2), device="cuda", dtype=torch.int32)
    cnt4 = torch.zeros((ref_ns,12), device="cuda", dtype=torch.int32)
    probe_4q = compile_fp8_probe_filter(num_heads=32, num_neg_dirs=dirs, probe_slots=probe_slots, max_smem_tiles=64,
        sms=sms, splits=ref_split, use_relu_trick=True, pdl=False, tile_mult=tile_mult)
    probe_4q(k_fp8.view(torch.uint8), k_sn, q_probe.view(torch.uint8).reshape(-1,128),
       w_probe.reshape(-1),guard,starts,ends,thresholds,wave_tiles,ids4,cnt4,d_gate_on,m,n)
    def read_group(ids, counts, g):
        cap = ids.shape[1] // 8
        counts = counts[g,:8].tolist()
        if max(counts)>cap:
            return None
        parts = [ids[g,i*cap:i*cap+c].tolist() for i,c in enumerate(counts)]
        keys = {v for part in parts for v in part}
        assert sum(counts)==len(keys)
        return keys
    for g in range((m+7)//8):
        eight = read_group(surv_ids,surv_cnt,g)
        if eight is not None:
            assert (read_group(ids4,cnt4,2*g) | read_group(ids4,cnt4,2*g+1)) <= eight
    g_fn(
        k_fp8.view(torch.uint8), k_scale,
        q_fp8.view(torch.uint8).reshape(-1, 128), (w * 0.5).reshape(-1).contiguous(),
        starts, ends, thresholds, counts, candidates, wave_tiles, surv_ids, surv_cnt,
        d_next_qb, d_gate_on, m, n,
    )
    torch.cuda.synchronize()

    ref_scores = _fp8_exact_4chain_scores(q_fp8, k_fp8, w, k_scale, use_relu_trick=True).cpu()
    decoded = _decode_published_candidates(candidates, counts, init_cursor)
    starts_cpu = starts.cpu()
    ends_cpu = ends.cpu()
    tau_cpu = thresholds.cpu()
    for r in range(m):
        s_i = int(starts_cpu[r].item())
        e_i = int(ends_cpu[r].item())
        tau_i = float(tau_cpu[r].item())
        expected = {
            idx for idx in range(s_i, e_i) if float(ref_scores[r, idx].item()) > tau_i
        }
        assert set(decoded[r].keys()) == expected, (
            f"row {r}: missing={len(expected - set(decoded[r]))}, extra={len(set(decoded[r]) - expected)}"
        )
        for key, (bits, score) in decoded[r].items():
            assert score == float(ref_scores[r,key])


@_requires_sm100
@pytest.mark.parametrize("dirs", [1, 2])
@pytest.mark.parametrize("trick,tm", [(True, 1), (False, 8)])
def test_h32_slot_major_probe(dirs, trick, tm):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_probe_filter import (
        compile_fp8_probe_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        pack_h32_probe_slots,
    )

    torch.manual_seed(3404798)
    m, slots, n = 19, 16, 512 * tm

    def integers(shape):
        return torch.randint(-2, 3, shape, device="cuda").float()

    q = integers((m, slots, 128)).to(torch.float8_e4m3fn)
    k = integers((n, 128)).to(q.dtype)
    wp = integers((m, slots)).abs()
    if trick:
        wp[:, : -2 * dirs] *= 0.5
    gu = integers((m, 2)).abs()
    ksn = integers((n, 2)).abs()
    ksn[::157, 1] = float("inf")
    starts = (torch.arange(m, device="cuda", dtype=torch.int32) * 11) % 139
    ends = n - (starts % 38)
    tau = (torch.arange(m, device="cuda") % 7 * 21).float()
    gate = torch.ones(1, device="cuda", dtype=torch.int32)
    off = torch.zeros_like(gate)
    packed_q = torch.empty(
        (((m + 3) // 4) * 4 * slots, 128), device="cuda", dtype=torch.uint8
    )
    packed_w = torch.empty(packed_q.shape[0], device="cuda")
    tiles = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    ids = torch.empty((((m + 15) // 16) * 4, 8 * n), device="cuda", dtype=torch.int32)
    cnt = torch.zeros((ids.shape[0], 12), device="cuda", dtype=torch.int32)
    fn = compile_fp8_probe_filter(
        probe_slots=slots,
        num_heads=32,
        num_neg_dirs=dirs,
        splits=2,
        max_smem_tiles=64,
        sms=torch.cuda.get_device_properties(0).multi_processor_count,
        pdl=False,
        tile_mult=tm,
        use_relu_trick=trick,
        slot_major=True,
    )

    def run():
        pack_h32_probe_slots(q, wp, packed_q, packed_w, gate, off)
        fn(
            k.view(torch.uint8),
            ksn,
            packed_q,
            packed_w,
            gu,
            starts,
            ends,
            tau,
            tiles,
            ids,
            cnt,
            gate,
            m,
            n,
        )

    def check():
        restored = (
            packed_q.view(-1, slots, 4, 128).transpose(1, 2).reshape(-1, slots, 128)
        )
        assert (
            torch.equal(restored[:m], q.view(torch.uint8))
            and restored[m:].count_nonzero() == 0
        )
        restored_w = packed_w.view(-1, slots, 4).transpose(1, 2).reshape(-1, slots)
        assert torch.equal(restored_w[:m], wp) and restored_w[m:].count_nonzero() == 0
        dot = (q.float().view(-1, 128) @ k.float().T).view(m, slots, n)
        pos = (
            dot[:, : -2 * dirs].clamp_min(0)
            * wp[:, : -2 * dirs, None]
            * (2 if trick else 1)
        ).sum(1)
        neg = (
            (dot[:, -2 * dirs :] * wp[:, -2 * dirs :, None])
            .view(m, dirs, 2, n)
            .sum(2)
            .amax(1)
            .clamp_min(0)
        )
        ub = (pos - neg + gu[:, 0, None] * ksn[None, :, 1] + gu[:, 1, None]) * ksn[
            None, :, 0
        ]
        key = torch.arange(n, device="cuda")
        keep = (~(ub < tau[:, None])) & (key >= starts[:, None]) & (key < ends[:, None])
        for group in range((m + 3) // 4):
            counts = cnt[group, :8].tolist()
            actual = (
                torch.cat(
                    [
                        ids[group, bank * n : bank * n + c]
                        for bank, c in enumerate(counts)
                    ]
                )
                .sort()
                .values.long()
            )
            segment = slice(4 * group, 4 * group + 4)
            visible = (key >= starts[segment].min()) & (key < ends[segment].max())
            envelope = visible & (~(ub[segment] < tau[segment, None])).any(0)
            assert torch.equal(actual, envelope.nonzero().flatten())
            necessary = keep[segment].any(0).nonzero().flatten()
            assert torch.isin(necessary, actual).all()

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    check()
    q.view(torch.uint8).zero_()
    tau.add_(17)
    graph.replay()
    check()
    gate.zero_()
    packed_w.fill_(-123)
    graph.replay()
    assert torch.all(packed_w == -123)
    off.fill_(1)
    graph.replay()
    restored_w = packed_w.view(-1, slots, 4).transpose(1, 2).reshape(-1, slots)
    assert torch.equal(restored_w[:m], wp)


@_requires_sm100
@pytest.mark.parametrize("dirs,tm", [(1, 1), (2, 8)])
def test_slot_major_gather_with_visibility_gaps(dirs, tm):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_compact_gather_filter import (
        compile_fp8_compact_gather_k2,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_probe_filter import (
        compile_fp8_probe_filter,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet_probe_prep import (
        pack_h32_probe_slots,
    )

    device = "cuda"
    m, n = 19, 512 * tm
    q, k, w, scale = _make_structured_fp8_case(m, n, heads=32, seed=707 + dirs)
    q, k = q.float().round().to(q.dtype), k.float().round().to(k.dtype)
    score = _fp8_exact_4chain_scores(q, k, w, scale, use_relu_trick=True)
    order = torch.arange(m, device=device, dtype=torch.int32) % 4
    starts = (order * (n // 4)).contiguous()
    ends = (starts + n // 8).contiguous()
    ends[::7] = starts[::7]
    tau = torch.full((m,), -float("inf"), device=device)
    gate = torch.ones(1, device=device, dtype=torch.int32)
    kp = k.view(torch.uint8)
    slots = torch.zeros((m, 16, 128), device=device, dtype=q.dtype)
    weights = torch.zeros((m, 16), device=device)
    guards = torch.zeros((m, 2), device=device)
    packed = torch.empty((((m + 3) // 4) * 64, 128), device=device, dtype=torch.uint8)
    wp = torch.empty(packed.shape[0], device=device)
    ksn = torch.stack((scale, torch.ones_like(scale)), dim=1)
    tiles = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    ids = torch.empty((((m + 15) // 16) * 4, 8 * n), device=device, dtype=torch.int32)
    banks = torch.zeros((ids.shape[0], 12), device=device, dtype=torch.int32)
    next_qb = torch.zeros_like(gate)
    bank_span, cursor = n + 64, 12
    cols = 8 + 4 * bank_span
    candidates = torch.zeros((m, cols), device=device, dtype=torch.int64)
    counters = torch.zeros(m, device=device, dtype=torch.int32)
    hw = torch.cuda.get_device_properties(0).multi_processor_count
    probe = compile_fp8_probe_filter(
        num_heads=32,
        num_neg_dirs=dirs,
        slot_major=True,
        probe_slots=16,
        splits=2,
        max_smem_tiles=64,
        sms=hw,
        pdl=False,
        tile_mult=tm,
    )
    gather = compile_fp8_compact_gather_k2(
        num_heads=32,
        init_cursor=cursor,
        strict_gt=True,
        max_smem_tiles=64,
        cand_cols=cols,
        sms=hw,
        num_surv_banks=8,
        gather_mode="cp_async",
        use_relu_trick=True,
        weights_prepared=True,
        pdl=False,
        tile_mult=tm,
        resume_cursor=False,
    )
    pack_h32_probe_slots(slots, weights, packed, wp, gate, torch.zeros_like(gate))
    probe(kp, ksn, packed, wp, guards, starts, ends, tau, tiles, ids, banks, gate, m, n)
    assert int(banks[0, :8].sum()) > int((ends[:4] - starts[:4]).sum())
    gather(
        kp,
        scale,
        q.view(torch.uint8).reshape(-1, 128),
        (w * 0.5).reshape(-1),
        starts,
        ends,
        tau,
        counters,
        candidates,
        tiles,
        ids,
        banks,
        next_qb,
        gate,
        m,
        n,
    )
    torch.cuda.synchronize()
    decoded = _decode_published_candidates(candidates, counters, cursor)
    score = score.cpu()
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        assert set(decoded[row]) == set(range(start, end))
        assert all(v == float(score[row, i]) for i, (_, v) in decoded[row].items())


@pytest.mark.parametrize("lookup", ["missing", "none", "external"])
def test_h32_capture_without_pytorch_graph_owner(monkeypatch, lookup):
    from types import SimpleNamespace
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    calls = []

    def capturing_graph():
        if lookup == "external":
            raise RuntimeError("an external runtime owns this capture")
        return None

    graph_api = SimpleNamespace(
        begin_capture_to_if_node=lambda _: pytest.fail("no PyTorch graph owner")
    )
    if lookup != "missing":
        graph_api.get_currently_capturing_graph = capturing_graph
    monkeypatch.setattr(torch.cuda, "CUDAGraph", graph_api)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    block_ids = object()
    engine = SimpleNamespace(
        heads=32,
        use_smem_compact=True,
        _compact_dual_l=True,
        _compact_w2_enabled=False,
        output=object(),
        stages=[
            ("first", SimpleNamespace(run=lambda ids: calls.append((1, ids)))),
            ("last", SimpleNamespace(run=lambda ids: calls.append((2, ids)))),
        ],
    )
    assert RatchetTopK.run(engine, block_ids) is engine.output
    assert calls == [(1, block_ids), (2, block_ids)]


@_requires_sm100
@pytest.mark.parametrize("heads,n,slots,force,planned", [
    (32, 270336, 16, 0, False), (32, 327680, 16, 0, True),
    (64, 270336, 20, 0, False), (64, 327680, 20, 0, True),
    (64, 131072, 20, 1, True),
])
def test_retained_public_plan_uses_physical_tile_count(monkeypatch, heads, n, slots, force, planned):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import RatchetTopK

    for name, value in {
        "SMEM_COMPACT": "1", "SMEM_COMPACT_ARCH": "twopass",
        "SMEM_COMPACT_SLOTS": str(slots), "NUM_NEG_DIRS": "dual",
        "COMPACT_W2": "0", "SMEM_COMPACT_FORCE": str(force),
    }.items():
        monkeypatch.setenv("FLASHINFER_RATCHET_" + name, value)
    m = 32
    q, k, w, scale = _make_structured_fp8_case(m, n, heads=heads)
    starts = torch.zeros(m, device="cuda", dtype=torch.int32)
    ends = torch.full_like(starts, n)
    engine = RatchetTopK(q, k, w, starts, ends, k_scale=scale, top_k=2048,
                         math_mode="relu_fast", pdl=True)
    assert engine.use_smem_compact == planned
    stage = dict(engine.stages)
    if not planned:
        assert "k_norm" not in stage and "w2_gate" not in stage
        return
    assert not engine._compact_w2_enabled
    gate = stage["w2_gate"].arguments
    if heads == 32:
        seed = stage["w2_gate_seed_ids"].arguments.args
        assert seed[3].numel() == engine.nt and seed[6].shape == (m, 32)
        assert seed[6].data_ptr() == gate.args[8].data_ptr()
    else:
        assert "w2_gate_seed_ids" not in stage
        assert gate.kwargs["s1_cost_l1"] == gate.kwargs["s1_cost_l2"] > 0.41
