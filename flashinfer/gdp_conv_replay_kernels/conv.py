# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ring-aware conv: the separate conv kernel in front of the replay GDP (gdp.py).

What one call does, for every (request r, head h) item (one CTA per item):
  * the causal conv of vLLM's spec-decode causal_conv1d_update with width 4, no bias, SiLU on every conv channel (V, K
    and Q): z_t = sum_j w[c, j] * seq[t + j][c] over seq = [3 conv-state taps, x_0 .. x_{T-1}], y_t = SiLU(z_t), in
    FP32;
  * K (3 rows of 128 per token): y / sqrt(sum(y^2) + 1e-6) in FP32 -> K ring slot (ring_start + P + t) mod R (banked:
    the request's bank);
  * Q (one row of 128): scale * y / sqrt(sum(y^2) + 1e-6) -> per-step Q buffer [B, H, T, 128];
  * V (3 x 64): y -> per-step V buffer [B, H, T, 192];
  * the conv-state update (raw BF16 bits): rows (ring_start + hist_len + 3 + t) mod R_c <- x_t, t < n (see "Conv-state
    position" below);
  * the gate prep: the spare CTAs compute the head's log_alpha [B, T, H] and beta [B, T, H, 3] (FP32) from the raw
    in_proj a / b logits, with the fixed roundings of _ptx.py "gate math".
Every stored value is rounded once (RN) from FP32. Tokens t >= valid_len are computed on in-bounds rows of the padded
x allocation but never stored; padding rows (state_indices <= null_block_id, default -1) and valid_len == 0 rows are
not touched.

Conv-state position: the row of token position q is q mod R_c (R_c >= T + 2). The position of x_0 is ring_start +
hist_len + CONV_POS_OFFSET (3), where ring_start is the logical position of history entry 0 (any ring_start >= 0). The
kernel reduces it mod R_c, and the K slot ring_start + hist_len mod R, with constant moduli, so R_c need not divide R.
All-zero metadata reads its taps from rows 0..2 (gdp_conv_replay's "fresh after prefill"). In the kernel the row is
(ring_start + hist_len) mod R_c, then + 3 by one conditional subtract. Why R_c >= T + 2: it keeps positions b + P + 1 ..
b + P + T + 2 in distinct rows, so the next call's 3 taps survive for any accepted count >= 1; at R_c = T + 2 the last
token's row is this call's tap-0 row, which is read before it is stored.

Numerics: conv_math.py (fma.rn.f32.bf16 conv, SiLU = silu_pair(silu), packed-FMA sum of squares, butterfly, rsqrt).
The norm sees the FP32 SiLU output (no BF16 rounding of y first), unlike vLLM's l2norm on its BF16-stored conv output.

Physical layouts (row-major, 16-B aligned):
  x            [B*T, pitch] BF16 view of the in_proj output starting at the V channel block; channel blocks in
               householder-major order (conv_math) V [3, H, 64] | K [3, H, 128] | Q [H, 128] (704*H conv channels;
               conv_math.v_run / k_run / q_run); token (r, t) is row r*T + t
  conv_weight  [704*H, 4] BF16, same channel order, w[c, 0] multiplies the oldest tap
  conv_state   [lines, R_c, 704*H] BF16 (channel-contiguous rows); line = conv_state_indices[r]; each line dense, any
               16-B multiple line stride (compiled in when not dense: line_stride)
  q_buf        [B, H, T, 128];  v_buf [B, H, T, 192];  k_ring [pool, H, R, 3, 128]   (FP16; k_ring: each slot
               dense, any 16-B multiple slot stride, compiled in when not dense: k_slot_stride)
  metadata     int32 [B]: state_indices (K-ring pool slot; <= null_block_id = padding row), conv_state_indices
               (conv-state line), ring_start, hist_len (P), valid_len (n); bank_words (banked: ring_bank; canonical:
               unread)

Thread map (vec = `channels_per_thread` channels per thread, 2 BF16 per 32-bit word):
  threads [0, 4*128/vec): the four 128-channel rows Q, K u0, K u1, K u2 (128/vec lanes each, warp-aligned, so a row's
  sum of squares is a log2(128/vec)-step butterfly); then 192/vec V lanes; the remaining lanes of the last warp
  (8 for vec 8, 16 for vec 4) issue the L2 prefetch. vec 8: 96 threads, 16-B vectors; vec 4: 192 threads, 8-B vectors.
Tokens are computed in groups of `token_chain_group` independent chains, so the special-function and shuffle latencies
of two tokens overlap.

Compile-time options (speed-only except silu, g_clamp and null_block_id; vec 4 sums the K / Q norms in another order
than vec 8, so K / Q may differ by 1 ulp between the two):
  trigger                "entry" (see PDL below) or "none".
  channels_per_thread    4 | 8 (vec).
  token_chain_group      tokens per independent compute chain (default 2).
  min_blocks             the CTAs-per-SM hint.
  ring_layout, flush_min   "canonical" or "banked" K ring (gdp_stages.GdpStages.ring_layout); flush_min is compiled in
                         for banked.
  line_stride, k_slot_stride   pool slot strides of conv_state / k_ring, compiled in when the tensor is not dense.
  input_staging          "regs": x rows and taps are loaded into registers; "smem": they land in SMEM by cp.async and
                         each token group reads its window back.
  l2_store_hints         L2 store policy: outputs evict_last, conv-state rows per conv_state_store_hint.
  conv_state_store_hint  with l2_store_hints, the L2 hint on the conv-state row stores: "evict_first" | "none".
  taps_before_pdl_wait   the conv-state tap loads are issued before the PDL wait (they are not a predecessor's output).
  shape                  (H, x row pitch) as compile-time constants instead of kernel arguments (prepare_conv's
                         static_shape).
  codegen_options        code-shape options of the hoisted path (CODEGEN_OPTIONS below); any non-empty set compiles
                         that path. Same values as the plain path.
  silu                   "ex2rcp" (this kernel's default) or "tanh" (gdp_conv_replay's default): conv_math.silu_pair.
                         Changes output values (the SiLU form).
  g_clamp                None, or c > 0: the gate prep's log_alpha = max(log_alpha, -c) in FP32. Changes output
                         values.
  null_block_id          int >= -1: rows with state_indices <= null_block_id are padding (not read or written).
                         Changes which rows are written.
  taps_evict_first       plain regs path (input_staging "regs", no codegen options, taps not before the PDL wait): the
                         conv-state tap loads carry an L2 evict_first policy.
  kq_fp8                 the FP8 path: K and Q rows are stored as E4M3 codes (k_ring / q_buf as bytes) on the constant
                         grid 1/448 (KQ_FIXED_SCALE: code = RNE(y x fl(rsqrt(sum y^2 + EPS) x 448)), no row amax, no
                         stored row scales: k_scale / q_scale are accepted and neither read nor written).
                         kq_dump (test only) also stores the FP32 values before the quantizer.
  meta_early             (no record table) the request's six metadata words are gathered in one batch at kernel entry
                         and the record words a caller table would carry (x_0's conv row, the K window's first slot) are
                         derived there; every path then runs its record form. Default off (16-bit and FP8 rows
                         without it compile the code without the early gathers). Pays on the plain regs path, where the metadata
                         loads otherwise sit behind the role branch and the bank word behind the active test; the
                         hoisted path already gathers the six words at entry (its derivation stays after the weight
                         loads there, which the entry derivation loses).
  gate_prep_vec          the gate prep uses vector loads and stores (set by run_conv when H, ab_offset and the A_log /
                         dt_bias alignment allow it); without it, the scalar form loads every input of the thread's
                         heads before any math or store. Both forms: GATE_PREP_HEADS = 2 heads per thread.

L2 prefetch (`l2_prefetch_ahead` > 0): the spare lanes bulk-prefetch the x rows and conv-state tap rows of item
`item + l2_prefetch_ahead`; one CTA lifetime later that item's loads hit L2. No data is consumed from it.

PDL: `pdl_wait` executes griddepcontrol.wait after the metadata and weight loads and before the first x load.
`trigger="entry"` executes griddepcontrol.launch_dependents first thing, so a PDL-launched GDP can run its pre-wait
work while the conv runs. The dependent must griddepcontrol.wait before reading q_buf / k_ring / v_buf.

Host policy (resolve_config; thresholds in items = B * H, SMALL_ITEMS and PREFETCH_MIN_ITEMS below): up to 640 items
vec 4; up to 4096 items vec 8; above, vec 8 with the L2 prefetch 2 x #SM CTAs ahead. The dispatch can override
channels_per_thread, token_chain_group, l2_prefetch_ahead and min_blocks.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T as IRT, dsl_user_op
from cutlass.cute.runtime import make_fake_stream, make_ptr
import cutlass.utils as utils

from ._umma import U
from ._ptx import layout_pad  # layout_pad (bench only)
from ._ptx import (_fma, nvvm_intrinsic, l2_policy, load_hint, log_alpha_of, log_alpha_bf16_half,
                   pack_e4m3x2_rn, pack_e4m3_rowpair_rn, prefetch_l2, sigmoid_of, sigmoid_bf16_half)
from .conv_math import (C_HEAD, CONV_POS_OFFSET, DK, DV, NU, SILU_MODES, WIDTH, butterfly_sums, conv_silu, k_run,
                        l2norm_scale, q_run, sum_squares, v_run)
from .gdp_stages import DEFAULT_FLUSH_MIN
from .host import QCodeMulChecked, check_conv_inputs, compile_arch, compile_ffi, is_slot_dense, slot_stride
from .ops import gload, gstore, gstore_l2_hint, gmem_scalar, sel, sload, stage_g2s

# Pointer element types of the compiled arguments: Float16 for FP16 tensors, Int32 otherwise. The kernel addresses
# every pointer by byte (toint), so the element type only types the parameter.
_PTR_DTYPE = {torch.float16: Float16}
E4M3_MAX = 448.0
E4M3_AMAX_FLOOR = 448.0 * 2.0 ** -117      # the FP8 contract's amax floor (gdp_stages.E4M3_AMAX_FLOOR)
# Fixed K / Q grid: K / Q codes on ONE constant scale 1/448 (L2-normalized rows: |k| <= 1, |q| <= the attention
# scale, so no row amax is needed); code = cvt.rn.satfinite.e4m3x2(fl(y x fl(inv_norm x 448))), row scale = fl32(1/448).
KQ_FIXED_SCALE = True
# Fixed-grid guard: the constant grid holds |q| <= 1, i.e. |scale| <= 1 (the attention scale 128^-0.5 in
# practice). A larger |scale| would saturate Q codes silently, so the FP8 path rejects it on the host (check_kq_fixed_scale).
KQ_FIXED_SCALE_MAX = 1.0
# Fixed K / Q grid: the T whose code words take pack_e4m3_rowpair_rn (the others keep zero-extend + shift + OR). T5 / T6
# are left out: there the rowpair form spills at B64 / B128 (64 registers, 2 LDL / 1 STL; the zero-extend form: 70 / 68
# registers, no spill).
KQ_FIXED_ROWPAIR_T = (1, 2, 3, 4, 7, 8)
# the conv option kq_rowpair_nt (FP8 separate T6 group-1 rows at H >= 20) also takes the rowpair form,
# but only in builds without a caller record table (rec / rec_aos; a 'perm' table never reaches the conv, so perm-table
# calls take it too): the group-1 T6 conv does not spill with it (64 registers, 0 LDL /
# STL). Post, separate T6 without the table: H80 B128 -0.50 % (placed, better), B64 / B512 -0.63 / -0.65 %, H20 B512
# -0.33 % (screens); H16 B640 +0.16 % (tie), H8 B1280 +0.35 % (worse): hence the H >= 20 row. With the table +1.0 % (B128):
# the option does nothing there.
# with the fixed K / Q grid the conv stores NO K / Q row scales (k_scale / q_scale are neither written nor read: the GDP
# takes the constant, GdpStages.fp8_kq_free_x / _hist). k_scale stays an accepted pool tensor whose contents are ignored
# (the stored-format contract: every K / Q row's scale is fl32(1/448), implied). False: the conv stores fl32(1/448)
# per row.
KQ_FIXED_SCALE_STORE = False
# The FP8 conv implements the fixed-grid form only (KQ_FIXED_SCALE on, KQ_FIXED_SCALE_STORE off): it has no row-amax
# quantizer and stores no row scales (gdp_stages / fused / the tests read both flags).
# The grid factor 448 rides on the row-norm scale: qk_scale = 448 (K) / fl(scale x 448) (Q), formed once per thread
# (RingConvKernel._qk_scale), so the code factor is f = fl(rsqrt(sum y^2 + EPS) x qk_scale) (the fused kernel's form,
# fused.fp8_kq_fixed_scale).
# Q codes on the full E4M3 range, code = RNE(fl(y x fl(rsqrt(sum
# y^2 + EPS) x 448))) exactly as K. The attention scale is kept out of the codes: folded into them, the largest Q code
# would be 448 |scale| ~ 40 and small Q elements would lose ~3.5 binades to E4M3 subnormals. The GDP multiplies the stored Q rows by
# the per-layer constant fl32(fl32(scale) x fl32(1/448)) where it already multiplied the Q row scale (the gate tables:
# sTargetGate for the projection / history Gram, sDecay for the new Gram's pair scale; GdpStages._q_grid_scale). The
# separate GDP takes `scale` as a new run-time Float32 (gdp.run_gdp / prepare_gdp `scale`, SeparatePair passes the
# pair's). Needs KQ_FIXED_SCALE. False: Q codes of scale x q.
KQ_Q_FULL_RANGE = True
assert KQ_FIXED_SCALE and not KQ_FIXED_SCALE_STORE, "the FP8 conv implements the kqfix form only"


# (port of the fused kernel's pair butterfly): with the fixed K / Q grid (no amax), the K / Q
# row sums of squares of a token pair by ONE transposed butterfly: at the first offset (half a row) a lane keeps token
# a's partial (lane bit clear) or token b's (set) and sends the other, the remaining offsets reduce the kept one; one
# rsqrt per lane for both tokens, the other token's inv_norm from the first-offset partner (one shuffle). Each sum adds
# exactly the operands of butterfly_sums (+ is commutative), so inv_norm and the codes are the same bits. An odd group's
# last token keeps the plain butterfly. Only at these T (H80 post vs T8 B64 / B512 -0.3 / -0.2 %, T5 B128 -1.0 % (with the separate step-pair form there: a tie); T2 / T4
# ties with fewer instructions; T6 +1.7 % (70 -> 79 registers), T7 with the step-pair form +1.3 %; T3 / T6 / T7 off).
KQ_PAIR_BUTTERFLY_T = (2, 4, 5, 8)


# without kq_dump, the FP8 conv stores a full token group's K / Q code rows unpredicated (one num_valid >= t0 + G
# branch per group), as its 16-bit and V-role stores do. Only at these T (H80 post vs T8 B64 / B128 / B512 -0.7 / -0.2 / -0.1 %, T2 B64 -0.4 %; T4 ties with
# more instructions; T5..T7 tie or worse in the stack).
# (T7's SMEM-staged min_blocks 9 conv): T7 too. It removes the no-table build's 4 LDL / STL spill. Post,
# H80: separate T7 B128 -1.03 % (placed, better), B64 / B512 -1.8 / -0.4 %, H20 B512 -0.8 % (screens); separate + rec
# table B128 -0.21 % (placed, better), B64 -0.27 %, B512 -0.09 % (tie), H20 B512 -0.26 %; H8 B1280 -0.27 % with and
# without the table (placed, ties). Same bytes. (T6: no change at its group-1 rows.)
KQ_MASKLESS_T = (2, 7, 8)


def _kq_maskless(kq_fp8, kq_dump, tokens):
    """Trace time: the FP8 K / Q code stores take the per-group maskless form (KQ_MASKLESS_T)."""
    return kq_fp8 and tokens in KQ_MASKLESS_T and not kq_dump


def kq_q_full_range(kq_fp8=True):
    """Trace / host time: the FP8 Q codes use the full E4M3 range (code factor 448, as K) and
    the GDP applies the attention scale as the per-layer constant fl32(scale x fl32(1/448)) (KQ_Q_FULL_RANGE)."""
    return bool(kq_fp8) and KQ_FIXED_SCALE and KQ_Q_FULL_RANGE


def kq_q_grid_scale(scale):
    """the effective FP32 row scale of every stored Q row (the value the GDP multiplies Q's codes by):
    fl32(fl32(scale) x fl32(1/448)) with KQ_Q_FULL_RANGE, else the fixed K / Q grid fl32(1/448) (the attention scale is then
    inside the codes). Host-side mirror of the kernels' FMUL (GdpStages._q_grid_scale)."""
    import numpy as np
    if kq_q_full_range():
        return float(np.float32(np.float32(scale) * np.float32(1.0 / E4M3_MAX)))
    return float(np.float32(1.0 / E4M3_MAX))


def conv_q_code_mul(scale, kq_fp8):
    """The conv's (and the separate pair's) run-time Float32 argument (after the pointers / tensors): the attention
    scale on the 16-bit and row-scale paths; under KQ_Q_FULL_RANGE it is q_code_mul, the Q code factor's multiplier,
    exactly 1.0 (the Q code factor is fl(q_code_mul x 448), RingConvKernel._qk_scale: the same register allocation
    as fl(scale x 448) would, which a plain 448 immediate does not keep).
    prepare_conv's and prepare_pair's FP8 q_full functions reject any other value (host.QCodeMulChecked)."""
    return 1.0 if kq_q_full_range(kq_fp8) else float(scale)


@dsl_user_op
def _opaque_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """x through a side-effecting mov.b32 (LLVM cannot fold what follows, e.g. x x 0); fused.py's."""
    return Float32(llvm.inline_asm(IRT.f32(), [Float32(x).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,f",
                                   has_side_effects=True, is_align_stack=False, loc=loc, ip=ip))


def kq_scales_stored():
    """Whether the FP8 conv writes K / Q row scales (k_scale, the Q workspace's q_scale): False with the fixed K / Q grid and
    KQ_FIXED_SCALE_STORE False."""
    return not KQ_FIXED_SCALE or KQ_FIXED_SCALE_STORE


def check_kq_fixed_scale(scale):
    """Fixed K / Q grid: the E4M3 Q / K path takes |scale| <= KQ_FIXED_SCALE_MAX (finite); ValueError otherwise."""
    if KQ_FIXED_SCALE and not abs(float(scale)) <= KQ_FIXED_SCALE_MAX:
        raise ValueError(f"scale = {float(scale)!r}: the FP8 path stores Q on the constant E4M3 grid 1/448 (|q| <= 1) "
                         f"and needs |scale| <= {KQ_FIXED_SCALE_MAX}")


@dsl_user_op
def e4m3_rate(den: Float32, *, loc=None, ip=None) -> Float32:
    """(No kernel uses it under the fixed K / Q grid; tests/test_fp8.py checks e4m3_rate_x2.) r = 448 / den correctly rounded, as 112 / (den / 4) by rcp.approx.ftz of b = den / 4, q = 112 y and ONE
    residual correction (no Newton step on y; b negated by fneg, not 0 - b). Verified exhaustively on the GPU equal to
    IEEE div.rn 448 / den for EVERY finite FP32 den >= 448 2^-117 (form F1),
    so it returns the same bits as div_rn(112, den / 4) there."""
    b = Float32(den) * Float32(0.25)
    nb = Float32(llvm.fneg(b.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))
    y = Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rcp.approx.ftz.f", [b], loc, ip))
    q = Float32(E4M3_MAX * 0.25) * y
    e = _fma(nb, q, Float32(E4M3_MAX * 0.25), loc, ip)
    return _fma(e, y, q, loc, ip)


def e4m3_rate_x2(den0, den1):
    """kq_fp8: e4m3_rate of two tokens' den in packed FP32x2 form (FMUL2 / FFMA2; rcp.approx.ftz per lane): every lane
    is the same IEEE operation as e4m3_rate's (b = den / 4, nb = den x -1/4 = -b exactly, q = 112 y, e = fma(nb, q, 112),
    r = fma(e, y, q)), so it returns the same bits."""
    b0, b1 = cute.arch.mul_packed_f32x2((den0, den1), (Float32(0.25), Float32(0.25)))
    nb0, nb1 = cute.arch.mul_packed_f32x2((den0, den1), (Float32(-0.25), Float32(-0.25)))
    y0 = Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rcp.approx.ftz.f", [b0], None, None))
    y1 = Float32(nvvm_intrinsic(IRT.f32(), "llvm.nvvm.rcp.approx.ftz.f", [b1], None, None))
    c = Float32(E4M3_MAX * 0.25)
    q0, q1 = cute.arch.mul_packed_f32x2((c, c), (y0, y1))
    e0, e1 = cute.arch.fma_packed_f32x2((nb0, nb1), (q0, q1), (c, c))
    return cute.arch.fma_packed_f32x2((e0, e1), (y0, y1), (q0, q1))


def _runs(head_idx, heads):
    """The seven channel runs of one head in one token row (3 V runs, 3 K runs, Q): (element offset, bytes)."""
    return tuple((Int64(v_run(head_idx, u, heads)), DV * 2) for u in range(NU)) \
        + tuple((Int64(k_run(head_idx, u, heads)), DK * 2) for u in range(NU)) \
        + ((Int64(q_run(head_idx, heads)), DK * 2),)


# ---------------------------------------------------------------------------------------------------- kernel
class RingConvKernel:
    """The separate conv kernel (module docstring). Build and launch it through run_conv."""

    @property
    def live_min(self):
        """The smallest live slot, null_block_id + 1 (a compile-time int): a row is live iff state_indices >= it."""
        return self.null_block_id + 1

    def __init__(self, tokens, ring_slots, pdl_wait=True, trigger="entry", channels_per_thread=8, token_chain_group=2,
                 min_blocks=None, conv_rows=None, l2_store_hints=False, gate_prep_vec=True, input_staging="regs",
                 conv_state_store_hint="evict_first", taps_before_pdl_wait=False, shape=None, codegen_options=(),
                 silu="ex2rcp", ring_layout="canonical", flush_min=DEFAULT_FLUSH_MIN, taps_evict_first=False,
                 line_stride=None, k_slot_stride=None, null_block_id=-1, g_clamp=None, kq_fp8=False,
                 ks_slot_stride=None, kq_dump=False, work_table=None, layout_pad=0, wt_reverse=False,
                 kq_rowpair_nt=False, meta_early=False):
        if trigger not in ("none", "entry"):
            raise ValueError("trigger must be none | entry")
        if channels_per_thread not in (4, 8):
            raise ValueError("channels_per_thread must be 4 or 8")
        vec = channels_per_thread
        self.tokens, self.ring_slots = tokens, ring_slots
        if type(layout_pad) is not int or not 0 <= layout_pad <= 64:
            raise ValueError("layout_pad: an int in 0..64")
        # layout_pad (bench only): n no-ops at the kernel start (_ptx.layout_pad); 0 = off.
        self.layout_pad = layout_pad
        # the caller's work-table records (work_table.py "rec"; E4M3 K / Q only): CTA item = rank * H + head,
        # its request and metadata words from the rank's record.
        self.work_table = work_table if work_table in ("rec", "rec_aos") else None
        assert not self.work_table or kq_fp8
        self.wt_reverse = bool(wt_reverse) and self.work_table is not None   # (WT_CONV_REVERSE_T)
        # meta_early (knob; off = the code below unchanged): without a caller table, the request's six metadata words
        # (state_indices, valid_len, conv_state_indices, ring_start, hist_len, ring_bank) are gathered in one batch at
        # kernel entry (a gate-prep CTA reads request 0's, never used) and the record words a table would carry (x_0's
        # conv row, the K window's first slot) are derived there with unsigned constant moduli, as
        # work_table.build_work_table does; the kernel then takes the record path (has_rec) on every path (hoisted,
        # plain regs, plain smem), so only five words stay live instead of six. Request order (no rank mapping).
        self.meta_early = bool(meta_early) and self.work_table is None
        self.has_rec = bool(self.work_table) or self.meta_early
        # The fixed K / Q grid code words by pack_e4m3_rowpair_rn: at T in KQ_FIXED_ROWPAIR_T, and at any T with
        # kq_rowpair_nt when there is no record work table (self.work_table keeps rec / rec_aos only).
        self.kq_rowpair = tokens in KQ_FIXED_ROWPAIR_T or (bool(kq_rowpair_nt) and self.work_table is None)
        # conv-state ring rows R_c >= T + 2
        self.conv_rows = tokens + WIDTH - 2 if conv_rows is None else conv_rows
        self.l2_store_hints = l2_store_hints
        if self.conv_rows < tokens + WIDTH - 2:
            raise ValueError("conv-state rows: T + 2 or more")
        self.pdl_wait, self.trigger, self.min_blocks = pdl_wait, trigger, min_blocks
        self.vec, self.words_per_thread = vec, vec // 2  # channels / 32-bit words per thread per row
        self.lanes_per_row = DK // vec                   # lanes per 128-channel row: 16 | 32
        self.norm_threads = 4 * self.lanes_per_row       # Q, K u0, K u1, K u2: 64 | 128
        self.v_threads = NU * DV // vec                  # 24 | 48
        self.threads = self.norm_threads + 32 * ((self.v_threads + 31) // 32)   # 96 | 192
        self.first_prefetch_lane = self.norm_threads + self.v_threads           # spare lanes: 88 | 176
        self.gate_prep_vec = gate_prep_vec
        self.gate_prep_heads = GATE_PREP_HEADS
        if conv_state_store_hint not in ("evict_first", "none"):
            raise ValueError("conv_state_store_hint: first | normal")
        self.conv_state_store_hint = conv_state_store_hint
        self.taps_before_pdl_wait = taps_before_pdl_wait
        self.taps_evict_first = taps_evict_first
        # ring_layout "banked" (gdp_stages.GdpStages.ring_layout): the K window goes to slot S (bank ^ flush) +
        # (flush ? 0 : P) + t, S = R / 2, flush = P >= flush_min (compile-time); the bank word of request r is read
        # through the `bank_words` pointer (canonical: that pointer is never read).
        if ring_layout not in ("canonical", "banked"):
            raise ValueError("ring_layout: canonical | banked")
        if ring_layout == "banked" and ring_slots % 2:
            raise ValueError("ring_layout banked: R = 2 S")
        self.banked = ring_layout == "banked"
        self.flush_min = flush_min
        self.shape = shape                               # (H, x pitch) compile-time, or None
        # Pool slot strides (elements, compile-time; host.slot_stride): conv_state's line stride and k_ring's slot
        # stride, or None for a dense tensor (dense address math: R_c * 704 H / H * R * 384).
        self.line_stride, self.k_slot_stride = line_stride, k_slot_stride
        # Padding rows: state_indices <= null_block_id (compile-time int >= -1; live tests slot >= live_min).
        if int(null_block_id) < -1:
            raise ValueError("null_block_id: >= -1")
        self.null_block_id = int(null_block_id)
        self.g_clamp = g_clamp          # gate prep: log_alpha = max(log_alpha, -g_clamp) (compile-time), or None
        # kq_fp8 (the FP8 path, compile-time): Q / K rows are stored as E4M3 codes (q_buf / k_ring uint8) on the
        # the fixed K / Q grid 1/448 (_e4m3_words; no row scales stored: ks_slot_stride, k_scale's slot stride, is kept for the
        # compile key only). kq_dump (test only): the FP32 values before the quantizer to kq_dump [B, H, T, 4, 128]
        # (row 0 Q, 1..3 K u0..u2).
        self.kq_fp8, self.ks_slot_stride, self.kq_dump = bool(kq_fp8), ks_slot_stride, bool(kq_dump)
        if self.kq_dump and not self.kq_fp8:
            raise ValueError("kq_dump: kq_fp8 only")
        self.qk_bytes = 1 if self.kq_fp8 else 2         # bytes per stored Q / K element
        self.codegen_options = frozenset(codegen_options)
        unknown = self.codegen_options - CODEGEN_OPTIONS
        if unknown:
            raise ValueError(f"codegen_options: unknown {sorted(unknown)}")
        # The hoisted path is compiled when any codegen option is given ("hoisted_path" alone = that path); otherwise
        # the plain path runs (same values).
        self.codegen_path = bool(self.codegen_options)
        if silu not in SILU_MODES:
            raise ValueError(f"silu: one of {SILU_MODES}")
        self.silu = silu
        if input_staging not in ("regs", "smem"):
            raise ValueError("input_staging: regs | smem")
        self.input_staging = input_staging
        self.row_words = C_HEAD * 2 // 4                # one token row of a head (704 BF16 channels) in 32-bit words
        self.smem_bytes = (WIDTH - 1 + tokens) * self.row_words * 4 if input_staging == "smem" else 0
        self.shfl_offsets = [self.lanes_per_row >> (k + 1) for k in range(self.lanes_per_row.bit_length() - 1)]
        self.groups = [(t0, min(token_chain_group, tokens - t0)) for t0 in range(0, tokens, token_chain_group)]

    def _wt_words(self, work_table, rank, batch):
        """the record of `rank` (words 0..7): "rec" one 4-B global load per word at w * B + rank, "rec_aos" two 16-B
        global loads."""
        if self.work_table == "rec":
            return [Int32(cute.make_tensor(work_table + (w * batch + rank), cute.make_layout(1))[0])
                    for w in range(7)] + [Int32(0)]
        address = work_table.toint() + Int64(rank) * 32
        return [Int32(w) for w in gload(address, 4) + gload(address + 16, 4)]

    def _banked_slot0(self, bank_words, batch_idx, request_hist_len):
        """banked: the K window's first physical slot, S (bank ^ flush) + (flush ? 0 : P), S = R / 2."""
        bank = Int32(cute.make_tensor(bank_words + batch_idx, cute.make_layout(1))[0])
        return self._banked_slot0_of(bank, request_hist_len)

    def _banked_slot0_of(self, bank, request_hist_len):
        """_banked_slot0 from the request's loaded ring_bank word."""
        bank_slots = self.ring_slots // 2
        return cutlass.select_(request_hist_len >= self.flush_min, (bank ^ 1) * bank_slots,
                               bank * bank_slots + request_hist_len)

    def _cursor_row(self, row):
        """x_0's row (row + CONV_POS_OFFSET) mod R_c from row = (ring_start + hist_len) mod R_c, by one conditional
        subtract (R_c >= T + 2 >= 3)."""
        if not CONV_POS_OFFSET:
            return row
        row = row + CONV_POS_OFFSET
        return cutlass.select_(row >= self.conv_rows, row - self.conv_rows, row)

    def _line_elems(self, line, channels):
        """Element offset of conv-state line `line` (Int64): line * R_c * C (dense) or line * line_stride."""
        if self.line_stride is None:
            return Int64(line) * self.conv_rows * Int64(channels)
        return Int64(line) * Int64(self.line_stride)

    def _k_elems(self, slot, heads, head_idx, ring_slot, row, col):
        """Element offset (Int64) of K ring element [slot, head, ring_slot, row, col] (ring_slot None: slot 0):
        (((slot H + head) R + ring_slot) 3 + row) 128 + col (dense) or slot k_slot_stride + ((head R + ring_slot) 3 +
        row) 128 + col."""
        R = self.ring_slots
        if self.k_slot_stride is None:
            slot_rows = (Int64(slot) * heads + head_idx) * R
            if ring_slot is not None:
                slot_rows = slot_rows + ring_slot
            return (slot_rows * NU + row) * DK + col
        head_rows = Int64(head_idx) * R
        if ring_slot is not None:
            head_rows = head_rows + ring_slot
        return Int64(slot) * Int64(self.k_slot_stride) + ((head_rows * NU + row) * DK + col)

    def _load_weights(self, weight_addr):
        """This thread's conv weights: vec channels x 4 taps = 2 vec words (word 2c + j // 2 holds taps (j, j + 1) of
        channel c), vec / 2 16-B loads."""
        weight_words = []
        for i in range(self.vec // 2):
            weight_words += gload(weight_addr + 16 * i, 4)
        return weight_words

    def _tap_rows(self, conv_row0):
        """The conv-state rows of the WIDTH - 1 taps before x_0's row conv_row0: (conv_row0 - 3 + i) mod R_c."""
        R_c = self.conv_rows
        tap_rows = []
        for i in range(WIDTH - 1):
            row = conv_row0 + (R_c - (WIDTH - 1) + i)
            tap_rows.append(cutlass.select_(row >= R_c, row - R_c, row))
        return tap_rows

    def _pack(self, lo, hi):
        """Two FP32 conv outputs -> one packed FP16x2 word, lo in bits 0..15."""
        return U.pack_f16x2(lo, hi)

    # ---- the norm role's Q / K rows (16-bit, or kq_fp8 E4M3 codes)
    def _qk_scale(self, is_q, scale):
        """The norm row's factor on rsqrt(sum y^2 + EPS): scale (Q) / 1 (K); kq_fp8: the E4M3 grid factor 448 rides on
        it, fl(scale x 448) (Q; scale = q_code_mul = 1.0 on the q_full path, conv_q_code_mul) / 448 (K)."""
        if cutlass.const_expr(self.kq_fp8):
            return cutlass.select_(is_q, scale * Float32(E4M3_MAX), Float32(E4M3_MAX))
        return cutlass.select_(is_q, scale, Float32(1.0))

    def _qk_values(self, y, inv_norm):
        """The FP32 Q / K values of one token's vec channels: y x inv_norm (packed FMULs, as the FP16 store)."""
        values = []
        for c in range(0, len(y), 2):
            o0, o1 = cute.arch.mul_packed_f32x2((y[c], y[c + 1]), (inv_norm, inv_norm))
            values += [o0, o1]
        return values

    def _kq_inv_norms_pair(self, ys, vec, qk_scale):
        """kq_fp8 (KQ_PAIR_BUTTERFLY_T): per token, l2norm_scale(row sum of squares, qk_scale), the row
        sums of token pairs (2 p, 2 p + 1) by one transposed butterfly each (see KQ_PAIR_BUTTERFLY_T); same bits as
        butterfly_sums + l2norm_scale per token."""
        sums = sum_squares(ys, vec)
        G = len(sums)
        top = self.shfl_offsets[0]
        hi = (cute.arch.lane_idx() & top) != 0
        kept = []
        for p in range(G // 2):
            send = sel(hi, sums[2 * p], sums[2 * p + 1], Float32)
            keep = sel(hi, sums[2 * p + 1], sums[2 * p], Float32)
            kept.append(keep + cute.arch.shuffle_sync_bfly(send, top))
        odd = sums[G - 1] if G % 2 else None
        if G % 2:
            odd = odd + cute.arch.shuffle_sync_bfly(odd, top)
        for offset in self.shfl_offsets[1:]:
            for p in range(G // 2):
                kept[p] = kept[p] + cute.arch.shuffle_sync_bfly(kept[p], offset)
            if G % 2:
                odd = odd + cute.arch.shuffle_sync_bfly(odd, offset)
        f_k = [l2norm_scale(k, qk_scale) for k in kept]
        inv_norms = []
        for p in range(G // 2):
            f_o = cute.arch.shuffle_sync_bfly(f_k[p], top)
            inv_norms += [sel(hi, f_o, f_k[p], Float32), sel(hi, f_k[p], f_o, Float32)]
        if G % 2:
            inv_norms.append(l2norm_scale(odd, qk_scale))
        return inv_norms

    def _e4m3_words(self, o):
        """kq_fp8: one token's code words (vec / 4; keys in address order) of its FP32 values o = y x fl(inv_norm x
        448), the fixed K / Q grid's units: cvt.rn.satfinite.e4m3x2 (RNE), by pack_e4m3_rowpair_rn (F2FP + F2FP MERGE_C) at
        kq_rowpair, else zero-extend + shift + OR (the same bytes)."""
        words = []
        for c in range(0, len(o), 4):
            if cutlass.const_expr(self.kq_rowpair):
                words.append(pack_e4m3_rowpair_rn(o[c], o[c + 1], o[c + 2], o[c + 3]))
            else:
                words.append(pack_e4m3x2_rn(o[c], o[c + 1]) | (pack_e4m3x2_rn(o[c + 2], o[c + 3]) << Uint32(16)))
        return words

    def _qk_group(self, ys, G, qk_scale):
        """The norm role's per-group work before the token loop: the row sums of squares (butterfly) of the group's G
        tokens; kq_fp8: also every token's inv_norm, FP32 values and code words (returned as (words, values) per
        token; _qk_words then only picks them)."""
        vec = self.vec
        if cutlass.const_expr(self.kq_fp8):
            if cutlass.const_expr(G >= 2 and self.tokens in KQ_PAIR_BUTTERFLY_T):
                inv_norms = self._kq_inv_norms_pair(ys, vec, qk_scale)
            else:
                sum_sq = butterfly_sums(sum_squares(ys, vec), self.shfl_offsets)
                inv_norms = [l2norm_scale(sum_sq[tt], qk_scale) for tt in range(G)]
            values = [self._qk_values(ys[tt], inv_norms[tt]) for tt in range(G)]
            return [(self._e4m3_words(v), v) for v in values]
        return butterfly_sums(sum_squares(ys, vec), self.shfl_offsets)

    def _qk_words(self, group, ys, tt, qk_scale):
        """Token tt's stored words: kq_fp8 the code words of _qk_group; 16-bit the FP16x2 words of y x
        l2norm_scale(sum_sq, qk_scale) (formed here, token by token)."""
        if cutlass.const_expr(self.kq_fp8):
            return group[tt][0]
        inv_norm = l2norm_scale(group[tt], qk_scale)
        y = ys[tt]
        out_words = []
        for c in range(0, self.vec, 2):
            o0, o1 = cute.arch.mul_packed_f32x2((y[c], y[c + 1]), (inv_norm, inv_norm))
            out_words.append(self._pack(o0, o1))
        return out_words

    def _store_qk_row(self, addr, words, policy, group, tt, dump_args, t):
        """One token's Q / K row store; kq_dump: also its FP32 values (dump_args = (dump, request_head, norm_row,
        row_col)) into dump [B, H, T, 4, 128]."""
        if cutlass.const_expr(self.kq_dump):
            dump, request_head, norm_row, row_col = dump_args
            dump_addr = dump.toint() + (((request_head * self.tokens + t) * 4 + norm_row) * DK + row_col) * 4
        gstore_l2_hint(addr, words, policy)
        if cutlass.const_expr(self.kq_dump):
            values = group[tt][1]
            regs = cute.make_rmem_tensor(cute.make_layout(len(values)), Float32)
            for i in range(len(values)):
                regs[i] = values[i]
            cute.autovec_copy(regs, cute.make_tensor(cute.make_ptr(Float32, dump_addr, cute.AddressSpace.gmem,
                                                                   assumed_align=16), cute.make_layout(len(values))))

    @cute.jit
    def _load_window(self, window, t0, G, taps_xs, smem_rows, state_row_addrs, num_valid, policy_evict_first):
        """Fill `window` (dict: window row i -> its words) with rows t0 .. t0 + G + 2 not yet in it, from taps_xs (the
        register taps + x rows) or, smem_rows = (my_smem_addr, smem_row_bytes), from SMEM; with state_rows_from_window
        (state_row_addrs not None) each x row is stored to the conv state (t < num_valid) when first loaded."""
        for i in cutlass.range_constexpr(t0, t0 + G + WIDTH - 1):
            if cutlass.const_expr(i not in window):
                window[i] = (sload(smem_rows[0] + i * smem_rows[1], self.words_per_thread) if smem_rows is not None
                             else taps_xs[i])
                if cutlass.const_expr(state_row_addrs is not None and i >= WIDTH - 1):
                    if i - (WIDTH - 1) < num_valid:
                        gstore_l2_hint(state_row_addrs[i - (WIDTH - 1)], window[i], policy_evict_first)

    @staticmethod
    def threads_for(vec):
        """Threads per conv CTA at `vec`: 4 norm rows + the V lanes, warp-rounded."""
        lanes_per_row = DK // vec
        return 4 * lanes_per_row + 32 * ((NU * DV // vec + 31) // 32)

    @cute.jit
    def __call__(self, x: cute.Pointer, conv_weight: cute.Pointer, conv_state: cute.Pointer, q_buf: cute.Pointer,
                 k_ring: cute.Pointer, v_buf: cute.Pointer, state_indices: cute.Pointer,
                 conv_state_indices: cute.Pointer, ring_start: cute.Pointer, hist_len: cute.Pointer,
                 valid_len: cute.Pointer, bank_words: cute.Pointer, scale: Float32, items: Int32, heads: Int32,
                 x_pitch: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 log_alpha: cute.Pointer, beta: cute.Pointer, gate_prep_ctas: Int32, stream):
        self._launch(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, ring_start,
                     hist_len, valid_len, bank_words, scale, items, heads, x_pitch, l2_prefetch_ahead, ab_offset, a_log,
                     dt_bias, log_alpha, beta, gate_prep_ctas, stream)

    @cute.jit
    def _launch(self, x: cute.Pointer, conv_weight: cute.Pointer, conv_state: cute.Pointer, q_buf: cute.Pointer,
                k_ring: cute.Pointer, v_buf: cute.Pointer, state_indices: cute.Pointer,
                conv_state_indices: cute.Pointer, ring_start: cute.Pointer, hist_len: cute.Pointer,
                valid_len: cute.Pointer, bank_words: cute.Pointer, scale: Float32, items: Int32, heads: Int32,
                x_pitch: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32, a_log: cute.Pointer, dt_bias: cute.Pointer,
                log_alpha: cute.Pointer, beta: cute.Pointer, gate_prep_ctas: Int32, stream, k_scale=None,
                q_scale=None, dump=None, work_table=None):
        """__call__'s body. kq_fp8: q_buf / k_ring are the codes' byte buffers, k_scale / q_scale the FP32 row-scale
        tensors (unused with the fixed K / Q grid) and dump the kq_dump buffer (None otherwise: the 16-bit kernels' parameters are unchanged); FP8 builds compile
        Fp8ConvEntry, whose __call__ takes them."""
        # The kernel takes (heads, x_pitch, items), not __call__'s (items, heads, x_pitch): reordering either moves
        # the launch ABI or the kernel's parameter offsets.
        self.kernel(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, ring_start,
                    hist_len, valid_len, bank_words, scale, heads, x_pitch, items, l2_prefetch_ahead, ab_offset, a_log,
                    dt_bias, log_alpha, beta, gate_prep_ctas, k_scale, q_scale, dump, work_table).launch(
            grid=(items + gate_prep_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.pdl_wait,
            **({} if self.min_blocks is None else dict(min_blocks_per_mp=self.min_blocks)),
            **({} if not self.smem_bytes else dict(smem=self.smem_bytes)))

    @cute.kernel
    def kernel(self, x: cute.Pointer, conv_weight: cute.Pointer, conv_state: cute.Pointer, q_buf: cute.Pointer,
               k_ring: cute.Pointer, v_buf: cute.Pointer, state_indices: cute.Pointer,
               conv_state_indices: cute.Pointer, ring_start: cute.Pointer, hist_len: cute.Pointer,
               valid_len: cute.Pointer, bank_words: cute.Pointer, scale: Float32, heads: Int32, x_pitch: Int32,
               items: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32, a_log: cute.Pointer, dt_bias: cute.Pointer,
               log_alpha: cute.Pointer, beta: cute.Pointer, gate_prep_ctas: Int32, k_scale, q_scale, dump,
               work_table):
        if cutlass.const_expr(self.layout_pad):
            layout_pad(self.layout_pad)        # bench-only code-placement knob; 0 = nothing
        T, R, R_c = self.tokens, self.ring_slots, self.conv_rows
        vec, num_words = self.vec, self.words_per_thread
        if cutlass.const_expr(self.shape is not None):
            heads, x_pitch = self.shape
        if cutlass.const_expr(self.trigger == "entry"):
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        policy_evict_first = policy_evict_last = None
        if cutlass.const_expr(self.l2_store_hints):
            if cutlass.const_expr(self.conv_state_store_hint == "evict_first"):
                policy_evict_first = l2_policy("evict_first")
            policy_evict_last = l2_policy("evict_last")
        batch_idx = item // heads
        head_idx = item - batch_idx * heads
        if cutlass.const_expr(self.work_table):
            # the record of rank item // H (rank 0 for the gate-prep CTAs, never used): request, slot, lens,
            # (origin), line, x_0 row, window slot 0 (two 16-B global loads, the same address in every thread).
            rank = batch_idx
            if cutlass.const_expr(self.wt_reverse):
                rank = items // heads - 1 - batch_idx
            wt_words = self._wt_words(work_table, cutlass.select_(item < items, rank, 0), items // heads)
            batch_idx = cutlass.select_(item < items, wt_words[0], batch_idx)
            wt_slot = wt_words[1]
            wt_hist_len = wt_words[2] & Int32(0xFFFF)
            wt_valid = wt_words[2] >> 16
            wt_line = wt_words[4]
            wt_row0 = wt_words[5]
            wt_wslot = wt_words[6]
        elif cutlass.const_expr(self.meta_early):
            # meta_early: the request's metadata in one batch of gathers, then its record words (x_0's conv row,
            # window slot 0) as build_work_table derives them (b + P >= 0 by contract: unsigned moduli).
            m_req = cutlass.select_(item < items, batch_idx, 0)
            wt_slot = Int32(cute.make_tensor(state_indices + m_req, cute.make_layout(1))[0])
            wt_valid = Int32(cute.make_tensor(valid_len + m_req, cute.make_layout(1))[0])
            wt_line = Int32(cute.make_tensor(conv_state_indices + m_req, cute.make_layout(1))[0])
            m_base = Int32(cute.make_tensor(ring_start + m_req, cute.make_layout(1))[0])
            m_hist = Int32(cute.make_tensor(hist_len + m_req, cute.make_layout(1))[0])
            m_bank = Int32(0)
            if cutlass.const_expr(self.banked):
                m_bank = Int32(cute.make_tensor(bank_words + m_req, cute.make_layout(1))[0])
            m_pos = Uint32(m_base + m_hist)
            wt_row0 = self._cursor_row(Int32(m_pos - (m_pos // Uint32(R_c)) * Uint32(R_c)))
            if cutlass.const_expr(self.banked):
                wt_wslot = self._banked_slot0_of(m_bank, m_hist)
            else:
                wt_wslot = Int32(m_pos - (m_pos // Uint32(R)) * Uint32(R))
        channels = C_HEAD * heads
        if cutlass.const_expr(self.codegen_path and not self.has_rec):
            # The request's six metadata words (state_indices, valid_len, conv_state_indices, ring_start, hist_len,
            # ring_bank) at kernel entry, by every thread before the role branches (a gate-prep CTA reads request 0's),
            # so their latency overlaps the role setup instead of sitting behind the active test (B200, 12-set paired:
            # conv -0.8..-4.6 %, separate post -0.2..-1.8 % at T3 H20 B128 / T4 H10 B512 / T4 H80 B64). Like
            # every metadata read, before the PDL wait: the op's contract (README "Contract", PDL contract) requires
            # metadata complete before its PDL predecessor starts.
            meta_b = cutlass.select_(item < items, batch_idx, 0)
            top_slot = Int32(cute.make_tensor(state_indices + meta_b, cute.make_layout(1))[0])
            top_valid = Int32(cute.make_tensor(valid_len + meta_b, cute.make_layout(1))[0])
            top_line = Int32(cute.make_tensor(conv_state_indices + meta_b, cute.make_layout(1))[0])
            top_base = Int32(cute.make_tensor(ring_start + meta_b, cute.make_layout(1))[0])
            top_hist = Int32(cute.make_tensor(hist_len + meta_b, cute.make_layout(1))[0])
            top_bank = Int32(0)
            if cutlass.const_expr(self.banked):
                top_bank = Int32(cute.make_tensor(bank_words + meta_b, cute.make_layout(1))[0])
        # ---- role and channels of this thread (householder-major order: V [3, H, 64] | K [3, H, 128] | Q [H, 128])
        norm_role = tidx < self.norm_threads
        norm_row = tidx // self.lanes_per_row                    # 0 = Q, 1..3 = K u0..u2 (norm role)
        row_col = (tidx % self.lanes_per_row) * vec              # channel within the 128-channel row
        v_col = (tidx - self.norm_threads) * vec                 # channel within V's 192 (V role)
        v_role = (tidx >= self.norm_threads) & (tidx < self.first_prefetch_lane)
        norm_role = norm_role & (item < items)
        v_role = v_role & (item < items)
        is_q = norm_row == 0
        q_chan = q_run(head_idx, heads) + row_col
        k_chan = k_run(head_idx, norm_row - 1, heads) + row_col
        # v_col // 64 = the thread's update (its vec 4 / 8 channels stay inside one 64-channel run)
        v_chan = v_run(head_idx, v_col // DV, heads) + v_col % DV
        chan64 = Int64(cutlass.select_(norm_role, cutlass.select_(is_q, q_chan, k_chan), v_chan))

        prefetch_item = item + l2_prefetch_ahead
        if (tidx >= self.first_prefetch_lane) & (l2_prefetch_ahead > 0) & (prefetch_item < items):
            # ---- L2 prefetch of item + l2_prefetch_ahead by the spare lanes (uniform addresses: no waterfall)
            prefetch_batch = prefetch_item // heads
            prefetch_head = prefetch_item - prefetch_batch * heads
            if cutlass.const_expr(self.work_table):
                pf_rank = prefetch_batch
                if cutlass.const_expr(self.wt_reverse):
                    pf_rank = items // heads - 1 - prefetch_batch
                pf_words = self._wt_words(work_table, pf_rank, items // heads)
                prefetch_batch = pf_words[0]
                prefetch_line = pf_words[4]
                prefetch_row0 = pf_words[5]
                prefetch_slot = pf_words[1]
            else:
                prefetch_line = Int32(cute.make_tensor(conv_state_indices + prefetch_batch, cute.make_layout(1))[0])
                prefetch_pos = (Int32(cute.make_tensor(ring_start + prefetch_batch, cute.make_layout(1))[0])
                                + Int32(cute.make_tensor(hist_len + prefetch_batch, cute.make_layout(1))[0]))
            if cutlass.const_expr(self.pdl_wait):
                cute.arch.griddepcontrol_wait()
            for t in cutlass.range_constexpr(T):
                x_row_addr = x.toint() + (Int64(prefetch_batch) * T + t) * Int64(x_pitch) * 2
                for offset, nbytes in _runs(prefetch_head, heads):
                    prefetch_l2(x_row_addr + offset * 2, nbytes)
            # A padding row's (state_indices <= null_block_id) conv_state_indices / ring_start / hist_len need not be
            # valid: no tap hint.
            if cutlass.const_expr(not self.work_table):
                prefetch_slot = Int32(cute.make_tensor(state_indices + prefetch_batch, cute.make_layout(1))[0])
            if prefetch_slot >= self.live_min:
                for i in cutlass.range_constexpr(WIDTH - 1):
                    if cutlass.const_expr(self.work_table):
                        tap_row = prefetch_row0 + (R_c - (WIDTH - 1) + i)
                    else:
                        tap_row = (self._cursor_row(prefetch_pos - (prefetch_pos // R_c) * R_c)
                                   + (R_c - (WIDTH - 1) + i))
                    tap_row = cutlass.select_(tap_row >= R_c, tap_row - R_c, tap_row)
                    if cutlass.const_expr(self.line_stride is None):
                        tap_addr = conv_state.toint() + ((Int64(prefetch_line) * R_c + tap_row) * Int64(channels)) * 2
                    else:
                        tap_addr = conv_state.toint() + (Int64(prefetch_line) * Int64(self.line_stride)
                                                         + Int64(tap_row) * Int64(channels)) * 2
                    for offset, nbytes in _runs(prefetch_head, heads):
                        prefetch_l2(tap_addr + offset * 2, nbytes)

        if item >= items:
            # ---- gate prep: CTAs [items, items + gate_prep_ctas) do only the gate math, one thread per (token row,
            # chunk of PH = gate_prep_heads heads): FP32 results for log_alpha (PH) and beta (3 PH contiguous values),
            # as vectors on the vector path. No conv CTA does gate math.
            if cutlass.const_expr(self.pdl_wait):
                cute.arch.griddepcontrol_wait()
            PH = self.gate_prep_heads
            num_head_chunks = (heads + PH - 1) // PH
            job = (item - items) * self.threads + tidx
            token_row = job // num_head_chunks
            head_chunk = job - token_row * num_head_chunks
            if token_row < (items // heads) * T:
                head0 = head_chunk * PH
                logit_addr = x.toint() + (Int64(token_row) * Int64(x_pitch) + Int64(ab_offset) + head0) * 2
                out_index = Int64(token_row) * heads + head0
                if cutlass.const_expr(self.gate_prep_vec):
                    # PH = 2 (H and ab_offset even): 4-B logit loads, one 8-B A_log / dt_bias load each and 8-B
                    # stores.
                    b_words = [gload(logit_addr + Int64(u * heads) * 2, PH // 2) for u in range(NU)]
                    a_words = gload(logit_addr + Int64(NU * heads) * 2, PH // 2)
                    a_log_words = gload(a_log.toint() + Int64(head0) * 4, PH)
                    dt_bias_words = gload(dt_bias.toint() + Int64(head0) * 4, PH)
                    log_alpha_bits = [log_alpha_bf16_half(a_words[j // 2], j % 2, dt_bias_words[j], a_log_words[j],
                                                          self.g_clamp)
                                      for j in range(PH)]
                    gstore(log_alpha.toint() + out_index * 4, log_alpha_bits)
                    beta_bits = [sigmoid_bf16_half(b_words[k % NU][(k // NU) // 2], (k // NU) % 2)
                                 for k in range(PH * NU)]
                    for i in cutlass.range_constexpr(NU):
                        gstore(beta.toint() + (out_index * NU + PH * i) * 4, beta_bits[PH * i:PH * i + PH])
                else:
                    # Load-first: all (NU + 1) PH logits and PH A_log / dt_bias words first (heads >= H read head
                    # H - 1: in bounds, no branch), then the math, then the stores (predicated on head < H). No load
                    # follows a store, so none waits on one.
                    hs = [sel(head0 + j < heads, head0 + j, heads - 1, Int32) for j in range(PH)]
                    a_l = [gmem_scalar(BFloat16, logit_addr + (Int64(hs[j] - head0) + NU * heads) * 2, 2)[0]
                           for j in range(PH)]
                    b_l = [[gmem_scalar(BFloat16, logit_addr + (Int64(hs[j] - head0) + u * heads) * 2, 2)[0]
                            for u in range(NU)] for j in range(PH)]
                    a_log_l = [gmem_scalar(Float32, a_log.toint() + Int64(hs[j]) * 4, 4)[0] for j in range(PH)]
                    dt_bias_l = [gmem_scalar(Float32, dt_bias.toint() + Int64(hs[j]) * 4, 4)[0] for j in range(PH)]
                    la_v = [log_alpha_of(Float32(a_l[j]), Float32(dt_bias_l[j]), Float32(a_log_l[j]), self.g_clamp)
                            for j in range(PH)]
                    beta_v = [[sigmoid_of(Float32(b_l[j][u])) for u in range(NU)] for j in range(PH)]
                    for j in cutlass.range_constexpr(PH):
                        if head0 + j < heads:
                            gmem_scalar(Float32, log_alpha.toint() + (out_index + j) * 4, 4)[0] = la_v[j]
                            for u in cutlass.range_constexpr(NU):
                                gmem_scalar(Float32, beta.toint() + ((out_index + j) * NU + u) * 4, 4)[0] = \
                                    beta_v[j][u]

        if cutlass.const_expr(self.codegen_path):
            # ---- hoisted path (input_staging regs | smem, ring). Same values in the same FP order as the plain regs /
            # smem paths below; the code shape differs:
            #   hoisted_path  (always on in this path): the norm / V role branch is taken once, outside the token loop,
            #          so each role's T tokens are one straight-line block (the plain path branches per token group: a
            #          reconvergence region per group the scheduler cannot overlap) and the store predicates are per
            #          token (t < num_valid);
            #   incremental_row_addr  output and conv-state row addresses as (base, wrapped base) + t * stride: a
            #          select per token instead of the ring index arithmetic and a 64-bit multiply-add per token;
            #   unsigned_ring_mod  unsigned ring modulo (b + P >= 0 by contract) and, with R_c | R,
            #          the conv-ring row of x_0 from the K-ring slot (b + P) mod R by conditional subtracts (one
            #          division instead of two);
            #   state_rows_from_window  (smem) each x row is written to the conv state from the window registers when
            #          the token loop first loads it (no second shared-memory read of the rows after the loop).
            codegen = self.codegen_options
            use_smem = self.input_staging == "smem"
            role = norm_role | v_role
            if cutlass.const_expr(use_smem):
                smem = utils.SmemAllocator()
                sRows = smem.allocate_tensor(Uint32, cute.make_layout((WIDTH - 1 + T) * self.row_words),
                                             byte_alignment=16)
                my_smem_addr = sRows.iterator.toint() + tidx * (num_words * 4)     # this thread's slot in row 0
                smem_row_bytes = self.row_words * 4
            if role:
                if cutlass.const_expr(self.has_rec):
                    slot, num_valid, conv_line = wt_slot, wt_valid, wt_line
                else:
                    slot, num_valid, conv_line = top_slot, top_valid, top_line
                    ring_base, request_hist_len = top_base, top_hist
                    x0_pos = ring_base + request_hist_len
                active = (slot >= self.live_min) & (num_valid > 0)
                if active:
                    # (inactive / padding rows: nothing; the weights are loaded here so ptxas keeps them ahead of the
                    # x-row wait instead of sinking them into the compute block)
                    weight_words = self._load_weights(conv_weight.toint() + chan64 * (WIDTH * 2))
                    state_row_bytes = Int64(channels) * 2
                    # ---- ring positions: window_slot0 = (b + P) mod R (K ring slot of token 0),
                    #      conv_row0 = (b + P) mod R_c (conv row of x_0, before the + 3)
                    if cutlass.const_expr(self.has_rec):
                        window_slot0, conv_row0 = wt_wslot, wt_row0
                    else:
                        if cutlass.const_expr(self.banked):
                            window_slot0 = self._banked_slot0_of(top_bank, request_hist_len)
                            if cutlass.const_expr("unsigned_ring_mod" in codegen):
                                pos_u32 = Uint32(x0_pos)
                                conv_row0 = Int32(pos_u32 - (pos_u32 // Uint32(R_c)) * Uint32(R_c))
                            else:
                                conv_row0 = x0_pos - (x0_pos // R_c) * R_c
                        elif cutlass.const_expr("unsigned_ring_mod" in codegen):
                            k_pos_u32 = Uint32(ring_base + request_hist_len)
                            window_slot0 = Int32(k_pos_u32 - (k_pos_u32 // Uint32(R)) * Uint32(R))
                            if cutlass.const_expr(R % R_c == 0):
                                # R // R_c - 1 selects, unrolled at trace time (<= 7: the op caps R at 24, and R_c >= 3)
                                conv_row0 = window_slot0
                                for _k in cutlass.range_constexpr(R // R_c - 1):
                                    conv_row0 = cutlass.select_(conv_row0 >= R_c, conv_row0 - R_c, conv_row0)
                            else:
                                pos_u32 = Uint32(x0_pos)
                                conv_row0 = Int32(pos_u32 - (pos_u32 // Uint32(R_c)) * Uint32(R_c))
                        else:
                            window_slot0 = ring_base + request_hist_len
                            window_slot0 = window_slot0 - (window_slot0 // R) * R
                            conv_row0 = x0_pos - (x0_pos // R_c) * R_c
                        conv_row0 = self._cursor_row(conv_row0)    # x_0's row: (ring_start + hist_len + 3) mod R_c
                    tap_rows = self._tap_rows(conv_row0)
                    early_taps = []
                    if cutlass.const_expr(self.taps_before_pdl_wait):
                        # ---- taps_before_pdl_wait: the conv-state taps (not produced by the predecessor) before the
                        # PDL wait
                        if cutlass.const_expr(use_smem):
                            early_state_addr = conv_state.toint() + (self._line_elems(conv_line, channels)
                                                                     + chan64) * 2
                            for i in cutlass.range_constexpr(WIDTH - 1):
                                stage_g2s(early_state_addr + Int64(tap_rows[i]) * state_row_bytes,
                                          my_smem_addr + i * smem_row_bytes, num_words)
                        else:
                            early_state_addr = conv_state.toint() + (self._line_elems(conv_line, channels)
                                                                     + chan64) * 2
                            for i in cutlass.range_constexpr(WIDTH - 1):
                                early_taps.append(gload(early_state_addr + Int64(tap_rows[i]) * state_row_bytes,
                                                        num_words))
                    if cutlass.const_expr(self.pdl_wait):
                        cute.arch.griddepcontrol_wait()
                    x_addr = x.toint() + (Int64(batch_idx) * T * Int64(x_pitch) + chan64) * 2
                    x_row = Int64(x_pitch) * 2
                    state_addr = conv_state.toint() + (self._line_elems(conv_line, channels) + chan64) * 2
                    xs = []
                    if cutlass.const_expr(use_smem):
                        for t in cutlass.range_constexpr(T):
                            stage_g2s(x_addr + t * x_row, my_smem_addr + (WIDTH - 1 + t) * smem_row_bytes, num_words)
                        if cutlass.const_expr(not self.taps_before_pdl_wait):
                            for i in cutlass.range_constexpr(WIDTH - 1):
                                stage_g2s(state_addr + Int64(tap_rows[i]) * state_row_bytes,
                                          my_smem_addr + i * smem_row_bytes, num_words)
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                    else:
                        xs = [gload(x_addr + t * x_row, num_words) for t in range(T)]
                    taps = []
                    if cutlass.const_expr(not use_smem):
                        taps = (early_taps if cutlass.const_expr(self.taps_before_pdl_wait)
                                else [gload(state_addr + Int64(tap_rows[i]) * state_row_bytes, num_words)
                                      for i in range(WIDTH - 1)])
                    # ---- conv-state row addresses of tokens t < T: rows (conv_row0 + t) mod R_c
                    if cutlass.const_expr("incremental_row_addr" in codegen):
                        state_addr_lo = state_addr + Int64(conv_row0) * state_row_bytes
                        state_addr_wrapped = state_addr_lo - Int64(R_c) * state_row_bytes
                        state_row_addrs = [cutlass.select_(conv_row0 >= R_c - t, state_addr_wrapped, state_addr_lo)
                                           + Int64(t) * state_row_bytes for t in range(T)]
                    else:
                        state_row_addrs = []
                        for t in cutlass.range_constexpr(T):
                            row = conv_row0 + t
                            row = cutlass.select_(row >= R_c, row - R_c, row)
                            state_row_addrs.append(state_addr + Int64(row) * state_row_bytes)
                    request_head = Int64(batch_idx) * heads + head_idx
                    smem_rows = (my_smem_addr, smem_row_bytes) if use_smem else None
                    window_state_rows = state_row_addrs if use_smem and "state_rows_from_window" in codegen else None
                    if norm_role:
                        qk_scale = self._qk_scale(is_q, scale)
                        eb = self.qk_bytes
                        if cutlass.const_expr("incremental_row_addr" in codegen):
                            k_window = k_ring.toint() + self._k_elems(slot, heads, head_idx, window_slot0,
                                                                      norm_row - 1, row_col) * eb
                            out_addr = cutlass.select_(is_q, q_buf.toint() + ((request_head * T) * DK + row_col) * eb,
                                                       k_window)
                            out_stride = cutlass.select_(is_q, Int32(DK * eb), Int32(NU * DK * eb))
                            if cutlass.const_expr(not self.banked):
                                out_addr_wrapped = cutlass.select_(is_q, out_addr, k_window - Int64(R * NU * DK * eb))
                                first_wrapped_token = cutlass.select_(is_q, Int32(T), Int32(R) - window_slot0)
                        else:
                            q_addr = q_buf.toint() + ((request_head * T) * DK + row_col) * eb
                            k_addr = k_ring.toint() + self._k_elems(slot, heads, head_idx, None, norm_row - 1,
                                                                    row_col) * eb
                        maskless = _kq_maskless(self.kq_fp8, self.kq_dump, self.tokens)
                        window = {}
                        for t0, G in self.groups:
                            self._load_window(window, t0, G, taps + xs, smem_rows, window_state_rows, num_valid,
                                              policy_evict_first)
                            ys = conv_silu(weight_words, window, t0, G, vec, self.silu)
                            group = self._qk_group(ys, G, qk_scale)
                            pending = []
                            for tt in cutlass.range_constexpr(G):
                                t = t0 + tt
                                out_words = self._qk_words(group, ys, tt, qk_scale)
                                if cutlass.const_expr("incremental_row_addr" in codegen and self.banked):
                                    out_addr_t = out_addr + Int64(out_stride * t)
                                elif cutlass.const_expr("incremental_row_addr" in codegen):
                                    out_addr_t = cutlass.select_(first_wrapped_token <= t, out_addr_wrapped, out_addr) \
                                        + Int64(out_stride * t)
                                else:
                                    row = window_slot0 + t
                                    if cutlass.const_expr(not self.banked):
                                        row = cutlass.select_(row >= R, row - R, row)
                                    out_addr_t = cutlass.select_(is_q, q_addr + Int64(t * DK * eb),
                                                                 k_addr + Int64(row) * (NU * DK * eb))
                                if cutlass.const_expr(maskless):
                                    pending.append((out_addr_t, out_words))
                                elif t < num_valid:
                                    self._store_qk_row(out_addr_t, out_words, policy_evict_last, group, tt,
                                                       (dump, request_head, norm_row, row_col), t)
                            if cutlass.const_expr(maskless):
                                self._store_group([p[0] for p in pending], [p[1] for p in pending], t0, G, num_valid,
                                                  policy_evict_last)
                    else:
                        v_addr = v_buf.toint() + ((request_head * T) * (NU * DV) + v_col) * 2
                        window = {}
                        for t0, G in self.groups:
                            self._load_window(window, t0, G, taps + xs, smem_rows, window_state_rows, num_valid,
                                              policy_evict_first)
                            ys = conv_silu(weight_words, window, t0, G, vec, self.silu)
                            for tt in cutlass.range_constexpr(G):
                                t = t0 + tt
                                y = ys[tt]
                                out_words = [self._pack(y[c], y[c + 1]) for c in range(0, vec, 2)]
                                if t < num_valid:
                                    gstore_l2_hint(v_addr + Int64(t * NU * DV * 2), out_words, policy_evict_last)
                    if cutlass.const_expr(not (use_smem and "state_rows_from_window" in codegen)):
                        # ---- ring conv state: rows (conv_row0 + t) mod R_c <- x_t, t < num_valid (taps read above)
                        for t in cutlass.range_constexpr(T):
                            x_words = sload(my_smem_addr + (WIDTH - 1 + t) * smem_row_bytes, num_words) if use_smem \
                                else xs[t]
                            if t < num_valid:
                                gstore_l2_hint(state_row_addrs[t], x_words, policy_evict_first)

        if cutlass.const_expr(self.input_staging == "regs" and not self.codegen_path):
            if norm_role | v_role:
                # ---- metadata (not produced by the predecessor)
                if cutlass.const_expr(self.has_rec):
                    slot, conv_line, num_valid = wt_slot, wt_line, wt_valid
                else:
                    slot = Int32(cute.make_tensor(state_indices + batch_idx, cute.make_layout(1))[0])
                    conv_line = Int32(cute.make_tensor(conv_state_indices + batch_idx, cute.make_layout(1))[0])
                    ring_base = Int32(cute.make_tensor(ring_start + batch_idx, cute.make_layout(1))[0])
                    request_hist_len = Int32(cute.make_tensor(hist_len + batch_idx, cute.make_layout(1))[0])
                    num_valid = Int32(cute.make_tensor(valid_len + batch_idx, cute.make_layout(1))[0])
                    x0_pos = ring_base + request_hist_len
                # ---- weights (_load_weights)
                weight_words = self._load_weights(conv_weight.toint() + chan64 * (WIDTH * 2))
                early_taps = []
                if cutlass.const_expr(self.taps_before_pdl_wait):
                    # ---- taps_before_pdl_wait: the conv-state taps (not produced by the predecessor) before the PDL
                    # wait; inactive / padding rows read line 0 at in-range rows (never used)
                    early_active = (slot >= self.live_min) & (num_valid > 0)
                    early_state_addr = conv_state.toint() + (
                        self._line_elems(cutlass.select_(early_active, conv_line, 0), channels) + chan64) * 2
                    if cutlass.const_expr(self.has_rec):
                        early_row0 = cutlass.select_(early_active, wt_row0, self._cursor_row(Int32(1 % R_c)))
                    else:
                        early_pos = cutlass.select_(early_active, x0_pos, 1)
                        early_row0 = self._cursor_row(early_pos - (early_pos // R_c) * R_c)
                    for i in cutlass.range_constexpr(WIDTH - 1):
                        early_tap_row = early_row0 + (R_c - (WIDTH - 1) + i)
                        early_tap_row = cutlass.select_(early_tap_row >= R_c, early_tap_row - R_c, early_tap_row)
                        early_taps.append(gload(early_state_addr + Int64(early_tap_row) * (Int64(channels) * 2),
                                                num_words))
                if cutlass.const_expr(self.pdl_wait):
                    cute.arch.griddepcontrol_wait()
                # ---- x rows (independent of the metadata; t >= num_valid rows are inside the padded allocation)
                x_addr = x.toint() + (Int64(batch_idx) * T * Int64(x_pitch) + chan64) * 2
                x_row = Int64(x_pitch) * 2
                xs = [gload(x_addr + t * x_row, num_words) for t in range(T)]
                if (slot >= self.live_min) & (num_valid > 0):
                    # ---- conv-state taps (rows x0_pos - 3 .. x0_pos - 1): the only metadata-dependent loads
                    state_row_bytes = Int64(channels) * 2
                    state_addr = conv_state.toint() + (self._line_elems(conv_line, channels) + chan64) * 2
                    if cutlass.const_expr(self.has_rec):
                        conv_row0 = wt_row0
                    else:
                        conv_row0 = self._cursor_row(x0_pos - (x0_pos // R_c) * R_c)
                    tap_rows = self._tap_rows(conv_row0)
                    if cutlass.const_expr(self.taps_evict_first and not self.taps_before_pdl_wait):
                        taps_policy = l2_policy("evict_first")
                        taps = [load_hint(state_addr + Int64(tap_rows[i]) * state_row_bytes, num_words, taps_policy)
                                for i in range(WIDTH - 1)]
                    else:
                        taps = (early_taps if cutlass.const_expr(self.taps_before_pdl_wait)
                                else [gload(state_addr + Int64(tap_rows[i]) * state_row_bytes, num_words)
                                      for i in range(WIDTH - 1)])
                    window = taps + xs
                    if cutlass.const_expr(self.has_rec):
                        window_slot0 = wt_wslot
                    elif cutlass.const_expr(self.banked):
                        window_slot0 = self._banked_slot0(bank_words, batch_idx, request_hist_len)
                    else:
                        window_slot0 = ring_base + request_hist_len
                        window_slot0 = window_slot0 - (window_slot0 // R) * R
                    request_head = Int64(batch_idx) * heads + head_idx
                    q_addr = q_buf.toint() + ((request_head * T) * DK + row_col) * self.qk_bytes
                    k_addr = k_ring.toint() + self._k_elems(slot, heads, head_idx, None, norm_row - 1,
                                                            row_col) * self.qk_bytes
                    v_addr = v_buf.toint() + ((request_head * T) * (NU * DV) + v_col) * 2
                    qk_scale = self._qk_scale(is_q, scale)
                    for t0, G in self.groups:
                        self._compute_group(window, weight_words, t0, G, num_valid, norm_role, is_q, qk_scale, q_addr,
                                            k_addr, v_addr, window_slot0, policy_evict_last,
                                            (dump, request_head, norm_row, row_col))
                    # ---- ring conv state: rows (x0_pos + t) mod R_c <- x_t, t < num_valid (taps read above)
                    for t in cutlass.range_constexpr(T):
                        row = conv_row0 + t
                        row = cutlass.select_(row >= R_c, row - R_c, row)
                        if t < num_valid:
                            gstore_l2_hint(state_addr + Int64(row) * state_row_bytes, window[WIDTH - 1 + t],
                                           policy_evict_first)

        if cutlass.const_expr(self.input_staging == "smem" and not self.codegen_path):
            # ---- input_staging="smem": every thread loads its weights (prefetch lanes: in-bounds duplicates; gate-prep
            # CTAs: channel 0) and every conv-CTA thread the metadata; the role threads cp.async their x rows (after the
            # PDL wait) and conv-state tap rows into shared memory, row-major [tap0..2, x_0..x_{T-1}] x (704 channels),
            # each thread's vec channels at its own 16 B (8 B) slot; the token groups read their window rows back.
            smem = utils.SmemAllocator()
            sRows = smem.allocate_tensor(Uint32, cute.make_layout((WIDTH - 1 + T) * self.row_words), byte_alignment=16)
            my_smem_addr = sRows.iterator.toint() + tidx * (num_words * 4)         # this thread's slot in row 0
            smem_row_bytes = self.row_words * 4
            conv_cta = item < items
            slot = Int32(-1)
            num_valid = Int32(0)
            conv_line = Int32(0)
            ring_base = Int32(0)
            request_hist_len = Int32(0)
            x0_pos = Int32(0)
            if cutlass.const_expr(self.has_rec):
                if conv_cta:
                    slot, num_valid, conv_line = wt_slot, wt_valid, wt_line
            elif conv_cta:                                                   # (gate-prep CTAs: no request row)
                slot = Int32(cute.make_tensor(state_indices + batch_idx, cute.make_layout(1))[0])
                num_valid = Int32(cute.make_tensor(valid_len + batch_idx, cute.make_layout(1))[0])
                conv_line = Int32(cute.make_tensor(conv_state_indices + batch_idx, cute.make_layout(1))[0])
                ring_base = Int32(cute.make_tensor(ring_start + batch_idx, cute.make_layout(1))[0])
                request_hist_len = Int32(cute.make_tensor(hist_len + batch_idx, cute.make_layout(1))[0])
                x0_pos = ring_base + request_hist_len
            active = (slot >= self.live_min) & (num_valid > 0)
            role = norm_role | v_role
            weight_words = self._load_weights(conv_weight.toint()
                                              + cutlass.select_(conv_cta, chan64, Int64(0)) * (WIDTH * 2))
            x_row = Int64(x_pitch) * 2
            state_row_bytes = Int64(channels) * 2
            state_addr = conv_state.toint() + (self._line_elems(conv_line, channels) + chan64) * 2
            if cutlass.const_expr(self.has_rec):
                conv_row0 = cutlass.select_(conv_cta, wt_row0, self._cursor_row(Int32(0)))
            else:
                conv_row0 = self._cursor_row(x0_pos - (x0_pos // R_c) * R_c)
            if cutlass.const_expr(self.taps_before_pdl_wait):
                # ---- taps_before_pdl_wait: the tap rows' cp.async before the PDL wait (not produced by the
                # predecessor)
                if role & active:
                    for i in cutlass.range_constexpr(WIDTH - 1):
                        early_tap_row = conv_row0 + (R_c - (WIDTH - 1) + i)
                        early_tap_row = cutlass.select_(early_tap_row >= R_c, early_tap_row - R_c, early_tap_row)
                        stage_g2s(state_addr + Int64(early_tap_row) * state_row_bytes,
                                  my_smem_addr + i * smem_row_bytes, num_words)
            if cutlass.const_expr(self.pdl_wait):
                cute.arch.griddepcontrol_wait()
            x_addr = x.toint() + (Int64(batch_idx) * T * Int64(x_pitch) + chan64) * 2
            if role:
                for t in cutlass.range_constexpr(0, T):
                    stage_g2s(x_addr + t * x_row, my_smem_addr + (WIDTH - 1 + t) * smem_row_bytes, num_words)
                if cutlass.const_expr(not self.taps_before_pdl_wait):
                    if active:
                        for i in cutlass.range_constexpr(WIDTH - 1):
                            row = conv_row0 + (R_c - (WIDTH - 1) + i)
                            row = cutlass.select_(row >= R_c, row - R_c, row)
                            stage_g2s(state_addr + Int64(row) * state_row_bytes, my_smem_addr + i * smem_row_bytes,
                                      num_words)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(self.has_rec):
                window_slot0 = cutlass.select_(conv_cta, wt_wslot, Int32(0))
            elif cutlass.const_expr(self.banked):
                window_slot0 = Int32(0)
                if conv_cta:
                    window_slot0 = self._banked_slot0(bank_words, batch_idx, request_hist_len)
            else:
                window_slot0 = ring_base + request_hist_len
                window_slot0 = window_slot0 - (window_slot0 // R) * R
            request_head = Int64(batch_idx) * heads + head_idx
            q_addr = q_buf.toint() + ((request_head * T) * DK + row_col) * self.qk_bytes
            k_addr = k_ring.toint() + self._k_elems(slot, heads, head_idx, None, norm_row - 1,
                                                    row_col) * self.qk_bytes
            v_addr = v_buf.toint() + ((request_head * T) * (NU * DV) + v_col) * 2
            qk_scale = self._qk_scale(is_q, scale)
            if role & active:
                window = {}
                for t0, G in self.groups:
                    self._load_window(window, t0, G, None, (my_smem_addr, smem_row_bytes), None, num_valid, None)
                    self._compute_group(window, weight_words, t0, G, num_valid, norm_role, is_q, qk_scale, q_addr,
                                        k_addr, v_addr, window_slot0, policy_evict_last,
                                        (dump, request_head, norm_row, row_col))
                state_rows = {i: sload(my_smem_addr + i * smem_row_bytes, num_words)
                              for i in range(WIDTH - 1, WIDTH - 1 + T)}
                for t in cutlass.range_constexpr(0, T):
                    row = conv_row0 + t
                    row = cutlass.select_(row >= R_c, row - R_c, row)
                    if t < num_valid:
                        gstore_l2_hint(state_addr + Int64(row) * state_row_bytes, state_rows[WIDTH - 1 + t],
                                       policy_evict_first)

    @cute.jit
    def _compute_group(self, window, weight_words, t0, G, num_valid, norm_role, is_q, qk_scale, q_addr, k_addr, v_addr,
                       window_slot0, policy_evict_last, dump_args):
        """Plain paths: conv + SiLU of tokens t0 .. t0 + G - 1 (independent chains), then the norm role's sum of
        squares, butterflies, rsqrt and scaled Q / K stores (kq_fp8: E4M3 codes, _qk_group), or the V role's stores
        (t < num_valid). dump_args: _store_qk_row's (kq_dump only)."""
        T, R, vec = self.tokens, self.ring_slots, self.vec
        eb = self.qk_bytes
        ys = conv_silu(weight_words, window, t0, G, vec, self.silu)
        if norm_role:
            words, addrs = [], []
            group = self._qk_group(ys, G, qk_scale)
            for tt in cutlass.range_constexpr(G):
                t = t0 + tt
                words.append(self._qk_words(group, ys, tt, qk_scale))
                row = window_slot0 + t
                if cutlass.const_expr(not self.banked):
                    row = cutlass.select_(row >= R, row - R, row)
                addrs.append(cutlass.select_(is_q, q_addr + Int64(t * DK * eb), k_addr + Int64(row) * (NU * DK * eb)))
            if cutlass.const_expr(self.kq_fp8 and not _kq_maskless(self.kq_fp8, self.kq_dump, self.tokens)):
                for tt in cutlass.range_constexpr(G):
                    if t0 + tt < num_valid:
                        self._store_qk_row(addrs[tt], words[tt], policy_evict_last, group, tt, dump_args, t0 + tt)
            else:
                self._store_group(addrs, words, t0, G, num_valid, policy_evict_last)
        else:
            words, addrs = [], []
            for tt in cutlass.range_constexpr(G):
                y = ys[tt]
                words.append([self._pack(y[c], y[c + 1]) for c in range(0, vec, 2)])
                addrs.append(v_addr + Int64((t0 + tt) * NU * DV * 2))
            self._store_group(addrs, words, t0, G, num_valid, policy_evict_last)

    @cute.jit
    def _store_group(self, addrs, words, t0, G, num_valid, policy):
        """A token group's row stores: unpredicated when the whole group is valid (num_valid >= t0 + G), else per
        token (t < num_valid)."""
        if num_valid >= t0 + G:
            for tt in cutlass.range_constexpr(G):
                gstore_l2_hint(addrs[tt], words[tt], policy)
        else:
            for tt in cutlass.range_constexpr(G):
                if t0 + tt < num_valid:
                    gstore_l2_hint(addrs[tt], words[tt], policy)


class Fp8ConvEntry:
    """The compiled entry point of an FP8 (kq_fp8) RingConvKernel: __call__ is the kernel's, plus the trailing k_scale,
    q_scale, dump and work-table pointers. A class of its own, so RingConvKernel.__call__ (the 16-bit builds' entry
    point, also the one a FlashInfer disk-cache entry records) keeps its parameters."""

    def __init__(self, kernel):
        self.kernel = kernel

    @cute.jit
    def __call__(self, x: cute.Pointer, conv_weight: cute.Pointer, conv_state: cute.Pointer, q_buf: cute.Pointer,
                 k_ring: cute.Pointer, v_buf: cute.Pointer, state_indices: cute.Pointer,
                 conv_state_indices: cute.Pointer, ring_start: cute.Pointer, hist_len: cute.Pointer,
                 valid_len: cute.Pointer, bank_words: cute.Pointer, scale: Float32, items: Int32, heads: Int32,
                 x_pitch: Int32, l2_prefetch_ahead: Int32, ab_offset: Int32, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 log_alpha: cute.Pointer, beta: cute.Pointer, gate_prep_ctas: Int32, stream, k_scale=None,
                 q_scale=None, dump=None, work_table=None):
        self.kernel._launch(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices,
                            ring_start, hist_len, valid_len, bank_words, scale, items, heads, x_pitch,
                            l2_prefetch_ahead, ab_offset, a_log, dt_bias, log_alpha, beta, gate_prep_ctas, stream,
                            k_scale, q_scale, dump, work_table)


# ---------------------------------------------------------------------------------------------------- host side
_COMPILED = {}
_KERNELS = {}       # compile key -> RingConvKernel (also built into pair.SeparatePair)
# The compiled conv's arguments (prepare_conv): x, conv_weight, conv_state, q_buf, k_ring, v_buf and the six metadata
# words (state_indices, conv_state_indices, ring_start, hist_len, valid_len, bank words) as data pointers, scale (FP8 q_full:
# q_code_mul = 1.0, conv_q_code_mul), B * H,
# H, x's row pitch, l2_prefetch_ahead, ab_offset, then a_log, dt_bias, log_alpha, beta as data pointers, the gate-prep
# CTA count and the stream.
CONV_ARGS = 24
# Positions in prepare_conv's launch arguments: the int scalars (B * H, H, x pitch, l2_prefetch_ahead, ab_offset) and
# the gate-prep CTA count.
CONV_INTS_ARGS = slice(13, 18)
CONV_GATE_PREP_CTAS_ARG = 22
CONV_Q_CODE_MUL_ARG = 12    # the run-time Float32 argument's position (attention scale, or FP8 q_full q_code_mul)
LAST_LAUNCH = {}    # the last prepare_conv call's launch shape and options (introspection for tests; not thread-safe)
# Code-shape options of the hoisted path (see the kernel's hoisted-path block).
CODEGEN_OPTIONS = frozenset({"hoisted_path", "incremental_row_addr", "unsigned_ring_mod", "state_rows_from_window"})
# Default conv policy, before explicit overrides (B * H items):
#   - 4 channels per thread up to SMALL_ITEMS, 8 above it;
#   - the input L2 prefetch only above PREFETCH_MIN_ITEMS, LOOKAHEAD_PER_SM x #SM CTAs ahead. Below that cutoff the
#     prefetch slowed the measured cases.
SMALL_ITEMS = 640
PREFETCH_MIN_ITEMS = 4096
LOOKAHEAD_PER_SM = 2
# Heads per gate-prep thread (PH), vector and scalar forms. The gate-prep CTAs run last in the grid, so one thread's
# serial gate math sets the conv's tail. 2 was fastest on B200 across the tuned shapes (vector PH 4 / 8 and scalar
# PH 1 / 8 were tied or slower).
GATE_PREP_HEADS = 2
# FP8 conv (kq_fp8): the CTAs-per-SM hint of the record-table conv at FP8_MIN_BLOCKS_WT_T (prepare_conv).
FP8_MIN_BLOCKS = 9
# with the caller's work-table records ("rec" / "rec_aos") the fixed K / Q grid conv at T8 takes 76 registers
# (8 CTAs / SM at 96 threads; 72 without the table): the hint gives 72 registers, no spills, 24 fewer instructions (B200
# builds). T7 (80 registers) would spill 5 / 5 with it; T6 (70) and T <= 5 stay <= 72 unhinted.
FP8_MIN_BLOCKS_WT_T = (8,)
# with the caller's records, T in WT_CONV_REVERSE_T: the conv CTAs take the ranks in reverse (CTA item i ->
# rank B - 1 - i // H), so the conv outputs the GDP claims first (rank 0 ..) are the conv's LAST stores (still in L2
# when the GDP reads them; the GDP consumes ranks in order; ncu T8 B128: GDP DRAM read 217 -> 192 MB, write 89 -> 72
# MB). Same bytes (any rank -> CTA bijection). B200 H80 post, separate + rec: T8 B64 / B128 -0.28 / -0.16 % (placed,
# faster), T8 B512 +0.06..+0.10 %, T7 B128 -0.13 %, T6 B64 -0.20 %, T4 B128 -0.45 %, T4 B512 tie; T1 / T2 B128
# ties (+0.01..+0.10 %: off); T3 / T5 untimed (off).
WT_CONV_REVERSE_T = (4, 6, 7, 8)


def use_gate_prep_vec(heads, ab_offset, a_log_ptr, dt_bias_ptr):
    """The vector gate-prep form: H and ab_offset even, a_log and dt_bias 4 * GATE_PREP_HEADS-byte aligned. (The op's
    cached launcher repeats this test inline on gate_params' base address.)"""
    align = 4 * GATE_PREP_HEADS
    return heads % 2 == 0 and ab_offset % 2 == 0 and a_log_ptr % align == 0 and dt_bias_ptr % align == 0


def _gmem_ptr(t, dtype=None, align=16):
    return make_ptr(dtype or _PTR_DTYPE.get(t.dtype, Int32), t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def check_inputs(x, conv_weight, conv_state, q_buf, k_ring, v_buf, metadata, T, heads):
    """The conv's tensors: shapes, dtypes, layouts, 16-B alignment and one CUDA device; raises ValueError."""
    B = metadata[0].shape[0]
    check_conv_inputs(x, conv_weight, conv_state, T, heads)
    if x.shape[0] != B * T:
        raise ValueError("x must have B*T rows")
    if q_buf.shape != (B, heads, T, DK) or not q_buf.is_contiguous():
        raise ValueError("q_buf must be contiguous [B, H, T, 128]")
    if v_buf.shape != (B, heads, T, NU * DV) or not v_buf.is_contiguous():
        raise ValueError("v_buf must be contiguous [B, H, T, 192]")
    if k_ring.dim() != 5 or k_ring.shape[1] != heads or k_ring.shape[3:] != (NU, DK) or not is_slot_dense(k_ring):
        raise ValueError("k_ring must be a slot-dense [pool, H, R, 3, 128] (each slot contiguous, 16-B slot stride and "
                         "base)")
    if k_ring.shape[2] < T:
        raise ValueError("ring shorter than T")
    for m in metadata:
        if m.dtype != torch.int32 or m.shape != (B,) or not m.is_contiguous():
            raise ValueError("metadata must be contiguous int32 [B]")
    for t in (x, conv_weight, conv_state, q_buf, k_ring, v_buf, *metadata):
        if not t.is_cuda or t.device != x.device or t.data_ptr() % 16:
            raise ValueError("all tensors must be 16-B aligned CUDA tensors on one device")
    if v_buf.dtype != torch.float16:
        raise ValueError("v_buf must be FP16")
    if q_buf.dtype not in KQ_DTYPES or k_ring.dtype not in KQ_DTYPES \
            or (q_buf.dtype == torch.float16) != (k_ring.dtype == torch.float16):
        raise ValueError("q_buf and k_ring must be FP16, or both E4M3 codes (float8_e4m3fn / uint8) with their row "
                         "scales (kq_fp8)")


# Q / K storage dtypes: FP16, or E4M3 codes (float8_e4m3fn, or their uint8 view; kq_fp8).
KQ_DTYPES = (torch.float16, torch.float8_e4m3fn, torch.uint8)


def check_kq_scales(q_buf, k_ring, q_scale, k_scale):
    """kq_fp8: q_scale a contiguous FP32 [B, H, T] (one scale per q_buf row) and k_scale a slot-dense FP32 [pool, H, R,
    3] pool tensor (one per K-ring row), both 16-B aligned on q_buf's device; required iff q_buf / k_ring hold E4M3
    codes. Raises ValueError."""
    fp8 = q_buf.dtype != torch.float16
    if not fp8:
        if q_scale is not None or k_scale is not None:
            raise ValueError("q_scale / k_scale are for E4M3 Q / K (kq_fp8) only")
        return
    for name, t, shape in (("q_scale", q_scale, tuple(q_buf.shape[:3])), ("k_scale", k_scale, tuple(k_ring.shape[:4]))):
        pooled = name == "k_scale"
        if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or tuple(t.shape) != shape \
                or not (is_slot_dense(t) if pooled else t.is_contiguous()) or t.device != q_buf.device \
                or t.data_ptr() % 16:
            raise ValueError(f"{name} must be a {'slot-dense' if pooled else 'contiguous'} 16-B aligned FP32 {shape} "
                             f"tensor on q_buf's device")


def resolve_config(items, device, channels_per_thread=None, token_chain_group=None, l2_prefetch_ahead=None):
    """The launch configuration for `items` (= B*H), then explicit overrides (None = the default): vec 4 up to
    SMALL_ITEMS, else 8; token_chain_group 2; l2_prefetch_ahead 0 up to PREFETCH_MIN_ITEMS, else LOOKAHEAD_PER_SM x the
    SM count."""
    if l2_prefetch_ahead is None:
        l2_prefetch_ahead = 0 if items <= PREFETCH_MIN_ITEMS else (
            LOOKAHEAD_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count)
    return dict(channels_per_thread=(4 if items <= SMALL_ITEMS else 8) if channels_per_thread is None
                else channels_per_thread,
                token_chain_group=2 if token_chain_group is None else token_chain_group,
                l2_prefetch_ahead=l2_prefetch_ahead)


def check_gate_prep(x, a_log, dt_bias, log_alpha, beta, ab_offset, B, T, heads, vec_params=True, param_align=16):
    """The gate prep's tensors: FP32 a_log / dt_bias [H]; FP32 contiguous log_alpha [B, T, H] and beta [B, T, H, 3],
    16-B aligned. The vector path stores 8-B vectors into log_alpha / beta; a_log / dt_bias need param_align B (8)
    only with vec_params (the vector gate path), else 4 B. The logits (3H b then H a,
    BF16) sit at element offset ab_offset of every x row, inside x's storage."""
    for name, t, shape in (("a_log", a_log, (heads,)), ("dt_bias", dt_bias, (heads,)),
                           ("log_alpha", log_alpha, (B, T, heads)), ("beta", beta, (B, T, heads, NU))):
        if t.dtype != torch.float32 or tuple(t.shape) != shape or not t.is_contiguous() or not t.is_cuda \
                or t.device != x.device:
            raise ValueError(f"{name} must be a contiguous FP32 CUDA tensor of shape {shape}")
        # a_log / dt_bias are read as (4 * PH)-byte vectors (PH = GATE_PREP_HEADS FP32 values) only on the vector
        # path; the scalar path reads 4-B scalar words, so dt_bias = gate_params[1] at byte offset 4H works for any H.
        need = (param_align if vec_params else 4) if name in ("a_log", "dt_bias") else 16
        if t.data_ptr() % need:
            raise ValueError(f"{name} must be {need}-B aligned")
    if ab_offset < 0 or (B * T and x.data_ptr() + 2 * ((B * T - 1) * x.stride(0) + ab_offset + (NU + 1) * heads)
                         > x.untyped_storage().data_ptr() + x.untyped_storage().nbytes()):
        raise ValueError("the b / a logits at ab_offset must lie inside x's rows (in_proj layout)")


def run_conv(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, ring_start, hist_len,
             valid_len, **options):
    """One conv call: prepare_conv, then the launch (if B * H > 0). Returns (q_buf, k_ring, v_buf, conv_state)."""
    fn, args = prepare_conv(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices,
                            ring_start, hist_len, valid_len, **options)
    if fn is not None:
        fn(*args)
    return q_buf, k_ring, v_buf, conv_state


def prepare_conv(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, ring_start,
                 hist_len, valid_len, *, scale, tokens=8, pdl_wait=True, trigger="entry", channels_per_thread=None,
                 token_chain_group=None, l2_prefetch_ahead=None, min_blocks=None, stream=None, l2_store_hints=False,
                 a_log, dt_bias, log_alpha, beta, ab_offset=None, input_staging="regs",
                 conv_state_store_hint="evict_first", taps_before_pdl_wait=False, static_shape=False,
                 codegen_options=(), silu="ex2rcp", ring_layout="canonical", ring_bank=None,
                 flush_min=DEFAULT_FLUSH_MIN, taps_evict_first=False, null_block_id=-1, g_clamp=None,
                 kernel_only=False, q_scale=None, k_scale=None, kq_dump=None, work_table=None,
                 layout_pad=0, kq_rowpair_nt=False, meta_early=False):
    """The checks and the compiled kernel of one conv call (see the module docstring), compiled on first use.

    Returns (fn, args); fn(*args) launches it. fn is None when B * H = 0 (nothing to launch). fn is a TVM-FFI function
    (host.compile_ffi) of the kernel's arguments in CONV_ARGS order (data pointers as ints, Python int / float scalars,
    then the stream: `stream` (a CUstream or raw handle), or the current torch stream of x's device). The pointers are
    checked here only. kernel_only: return (compile key, RingConvKernel, args) instead, without compiling
    (pair.SeparatePair builds it).

    The call: conv_state is the [lines, R_c, 704H] ring. The position of x_0 is ring_start + hist_len + 3 (any
    ring_start >= 0), reduced mod R_c; the K slot is ring_start + hist_len mod R. The gate prep runs in the same launch:
    log_alpha / beta from a_log / dt_bias and the logits at ab_offset of every x row (default 704H, the in_proj row
    layout [... | V K Q conv channels | b (u, h) | a]). q_buf, k_ring, v_buf and conv_state are updated in place.

    Args:
      conv_state / k_ring   slot-dense pool tensors (host.is_slot_dense), slot strides compiled in when not dense.
      channels_per_thread / token_chain_group / l2_prefetch_ahead / min_blocks   launch overrides of resolve_config.
      static_shape           H and the x row pitch are compiled in.
      silu                  "ex2rcp" (default here) | "tanh" (the op's default; see silu_pair).
      ring_layout           "banked" (R = 2 S; flush_min compiled in): the K window goes to the request's bank
                            (gdp_stages.GdpStages.ring_layout); ring_bank = the requests' bank words, int32 [B] in
                            {0, 1}.
      null_block_id         int >= -1, compile-time (in the key when not -1): rows with state_indices <= null_block_id
                            are padding (nothing read or written).
      g_clamp               None, or c > 0; compile-time (in the key when given): the gate prep's
                            log_alpha = max(log_alpha, -c) in FP32 (one max.f32 after the gate math).
    The gate prep's form (vector or load-first scalar) follows from H, ab_offset and the a_log / dt_bias alignment
    (module docstring, gate_prep_vec).
    FP8 q_full (kq_q_full_range): args[CONV_Q_CODE_MUL_ARG] is q_code_mul = 1.0 (conv_q_code_mul) and fn is a
    host.QCodeMulChecked that raises ValueError on any other value there (fn.fn: the unchecked function).
    E4M3 Q / K (kq_fp8, in the key): q_buf [B, H, T, 128] and k_ring [pool, H, R, 3, 128] as float8_e4m3fn (or uint8)
    codes, q_scale FP32 [B, H, T] and k_scale FP32 [pool, H, R, 3] (check_kq_scales) the row-scale tensors (neither
    read nor written with the fixed K / Q grid); kq_dump (test only): FP32 [B, H, T, 4, 128], the values before the
    quantizer (row 0 Q, 1..3 K u0..u2) of the stored tokens.
    FP8 builds compile Fp8ConvEntry; its launch arguments end with the work table's pointer (None without one)."""
    T = int(tokens)
    heads = q_buf.shape[1]
    banked = ring_layout == "banked"
    if ring_layout not in ("canonical", "banked") or (banked and (ring_bank is None or k_ring.shape[2] % 2)):
        raise ValueError("ring_layout: canonical | banked (ring_bank, R = 2 S)")
    metadata = (state_indices, conv_state_indices, ring_start, hist_len, valid_len)
    # The kernel's bank_words pointer: ring_bank (banked, read per request), else ring_start (canonical, never read).
    metadata_ptrs = metadata + ((ring_bank if banked else ring_start),)
    check_inputs(x, conv_weight, conv_state, q_buf, k_ring, v_buf, metadata, T, heads)
    check_kq_scales(q_buf, k_ring, q_scale, k_scale)
    kq_fp8 = k_scale is not None
    if kq_fp8:
        check_kq_fixed_scale(scale)
    if kq_dump is not None and (not kq_fp8 or kq_dump.dtype != torch.float32 or not kq_dump.is_contiguous()
                                or tuple(kq_dump.shape) != tuple(q_buf.shape[:3]) + (4, DK)):
        raise ValueError("kq_dump: a contiguous FP32 [B, H, T, 4, 128] buffer, with E4M3 Q / K only")
    B = state_indices.shape[0]
    ab_offset = C_HEAD * heads if ab_offset is None else int(ab_offset)
    # Gate prep form: H and ab_offset even (4-B logit vectors at element offset ab_offset + head0 of a 16-B aligned
    # row, check_inputs) and a_log / dt_bias 8-B aligned (one 8-B vector each) take the vector path (PH 2); otherwise
    # the load-first scalar form (4-B words; same values). Both forms: PH = GATE_PREP_HEADS. The op's dt_bias =
    # gate_params[1] sits at byte offset 4H.
    param_align = 4 * GATE_PREP_HEADS
    gate_prep_vec = use_gate_prep_vec(heads, ab_offset, a_log.data_ptr(), dt_bias.data_ptr())
    check_gate_prep(x, a_log, dt_bias, log_alpha, beta, ab_offset, B, T, heads, vec_params=gate_prep_vec,
                    param_align=param_align)
    R = k_ring.shape[2]
    cfg = resolve_config(B * heads, x.device, channels_per_thread=channels_per_thread,
                         token_chain_group=token_chain_group, l2_prefetch_ahead=l2_prefetch_ahead)
    from .work_table import work_table_form
    wt_form = work_table_form(work_table, B, x.device, kq_fp8)
    if (kq_fp8 and min_blocks is None and T in FP8_MIN_BLOCKS_WT_T and cfg["channels_per_thread"] == 8
            and wt_form in ("rec", "rec_aos")):
        min_blocks = FP8_MIN_BLOCKS          # the record-table conv at T8 (FP8_MIN_BLOCKS_WT_T)
    capability = torch.cuda.get_device_capability(x.device)
    conv_rows = conv_state.shape[1]
    threads = RingConvKernel.threads_for(int(cfg["channels_per_thread"]))
    gate_prep_ctas = -(-B * T * (-(-heads // GATE_PREP_HEADS)) // threads) if B * heads else 0
    key = (capability, T, R, bool(pdl_wait), trigger, int(cfg["channels_per_thread"]), int(cfg["token_chain_group"]),
           min_blocks, conv_rows,
           bool(l2_store_hints), bool(gate_prep_vec), input_staging, conv_state_store_hint, bool(taps_before_pdl_wait),
           (heads, int(x.stride(0))) if static_shape else None, tuple(sorted(codegen_options)), str(silu), ring_layout,
           int(flush_min) if banked else None, bool(taps_evict_first))
    # Pool slot strides (host.slot_stride; compiled in when not dense).
    line_stride, k_slot_stride = slot_stride(conv_state), slot_stride(k_ring)
    key += (line_stride, k_slot_stride)
    null_block_id = int(null_block_id)
    if null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    if null_block_id != -1:
        key += (("null_block_id", null_block_id),)
    if g_clamp is not None:
        key += (("g_clamp", float(g_clamp)),)
    layout_pad = int(layout_pad)      # bench only: in the key / kernel only when not 0
    if layout_pad:
        key += (("layout_pad", layout_pad),)
    ks_slot_stride = slot_stride(k_scale) if kq_fp8 else None
    if kq_fp8:
        key += (("kq_fp8", ks_slot_stride, kq_dump is not None),)
    # the caller's work-table records (the "rec" form only; a "perm" table is not the conv's).
    wt_rec = wt_form in ("rec", "rec_aos")
    wt_reverse = wt_rec and T in WT_CONV_REVERSE_T
    if wt_rec:
        key += (("work_table", wt_form),) + ((("wt_reverse",),) if wt_reverse else ())
    # kq_rowpair_nt (FP8 K / Q code words, builds without a record work table only (a perm table is not the
    # conv's); in the key only when it acts).
    kq_rowpair_nt = bool(kq_rowpair_nt) and kq_fp8 and not wt_rec and T not in KQ_FIXED_ROWPAIR_T
    if kq_rowpair_nt:
        key += (("kq_rowpair_nt",),)
    # meta_early (RingConvKernel; builds without a record table only; in the key only when it acts).
    # Env GDP_CONV_META_EARLY=1 forces it on every such call (tests).
    import os as _os
    meta_early = bool(meta_early or _os.environ.get("GDP_CONV_META_EARLY") == "1") and not wt_rec
    if meta_early:
        key += (("meta_early",),)
    if stream is None:
        stream = torch.cuda.current_stream(x.device).cuda_stream
    pointers = (x, conv_weight, conv_state, q_buf, k_ring, v_buf, *metadata_ptrs)
    gate_pointers = (a_log, dt_bias, log_alpha, beta)
    ints = (B * heads, heads, int(x.stride(0)), int(cfg["l2_prefetch_ahead"]), ab_offset)
    # The launch arguments (CONV_ARGS order).
    args = (*(t.data_ptr() for t in pointers), conv_q_code_mul(scale, kq_fp8), *ints,
            *(t.data_ptr() for t in gate_pointers),
            gate_prep_ctas, stream)
    if kq_fp8:
        args += (k_scale.data_ptr(), q_scale.data_ptr(), None if kq_dump is None else kq_dump.data_ptr())
        # the work table's pointer, None when off (every launch passes every parameter: host.compile_kernel)
        args += (work_table.data_ptr() if wt_rec else None,)
    if key not in _KERNELS:
        _KERNELS[key] = RingConvKernel(
            T, R, pdl_wait=pdl_wait, trigger=trigger, channels_per_thread=int(cfg["channels_per_thread"]),
            token_chain_group=int(cfg["token_chain_group"]),
            min_blocks=min_blocks, conv_rows=conv_rows, l2_store_hints=bool(l2_store_hints),
            gate_prep_vec=gate_prep_vec, input_staging=input_staging, conv_state_store_hint=conv_state_store_hint,
            taps_before_pdl_wait=bool(taps_before_pdl_wait), shape=(heads, int(x.stride(0))) if static_shape else None,
            codegen_options=tuple(codegen_options), silu=str(silu), ring_layout=ring_layout, flush_min=int(flush_min),
            taps_evict_first=bool(taps_evict_first), line_stride=line_stride, k_slot_stride=k_slot_stride,
            null_block_id=null_block_id, g_clamp=None if g_clamp is None else float(g_clamp),
            **(dict(layout_pad=layout_pad) if layout_pad else {}),
            **(dict(kq_fp8=True, ks_slot_stride=ks_slot_stride, kq_dump=kq_dump is not None) if kq_fp8 else {}),
            **(dict(work_table=wt_form, wt_reverse=wt_reverse) if wt_rec else {}),
            **(dict(kq_rowpair_nt=True) if kq_rowpair_nt else {}),
            **(dict(meta_early=True) if meta_early else {}))
    LAST_LAUNCH.update(items=B * heads, key=key, tokens=T, conv_rows=conv_rows, l2_store_hints=bool(l2_store_hints),
                       input_staging=input_staging, gate_prep_ctas=gate_prep_ctas, **cfg)
    if kernel_only:
        return key, _KERNELS[key], args
    if key not in _COMPILED:
        compile_args = (*(_gmem_ptr(t, Int32 if i >= 6 else None) for i, t in enumerate(pointers)), Float32(scale),
                        *(Int32(i) for i in ints),
                        *(_gmem_ptr(t, Float32, (param_align if gate_prep_vec else 4) if i < 2 else 16)
                          for i, t in enumerate(gate_pointers)),
                        Int32(gate_prep_ctas))
        if kq_fp8:
            # FP8: Fp8ConvEntry (the trailing row-scale / dump / work-table pointers).
            fp8_args = (_gmem_ptr(k_scale, Float32), _gmem_ptr(q_scale, Float32),
                        None if kq_dump is None else _gmem_ptr(kq_dump, Float32))
            if wt_rec:
                fp8_args += (_gmem_ptr(work_table, Int32),)
            _COMPILED[key] = compile_ffi(Fp8ConvEntry(_KERNELS[key]), compile_arch(capability), *compile_args,
                                         make_fake_stream(), *fp8_args, cache_key=("conv", key))
        else:
            _COMPILED[key] = compile_ffi(_KERNELS[key], compile_arch(capability), *compile_args, make_fake_stream(),
                                         cache_key=("conv", key))
    if not B * heads:
        return None, args
    if kq_q_full_range(kq_fp8):
        # args[CONV_Q_CODE_MUL_ARG] is q_code_mul, exactly 1.0 here (host.QCodeMulChecked).
        return QCodeMulChecked(_COMPILED[key], CONV_Q_CODE_MUL_ARG), args
    return _COMPILED[key], args


def fake_args(make_pointer):
    """Placeholder arguments for a CPU (compile-only) build: B64, H80, in_proj pitch 772 H, l2_prefetch_ahead
    3 x 148."""
    P = make_pointer
    return (P(BFloat16), P(BFloat16), P(BFloat16), P(Float16), P(Float16), P(Float16),
            *(P(Int32) for _ in range(6)), Float32(0.088), Int32(5120), Int32(80), Int32(61760), Int32(444),
            Int32(56320), *(P(Float32) for _ in range(4)), Int32(0))
