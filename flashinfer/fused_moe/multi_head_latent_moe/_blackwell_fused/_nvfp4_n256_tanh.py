# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""N=256 2-CTA NVFP4 grouped expert kernel for SM100/SM103 using tanh.approx.f32 OAI SwiGLU.

Implements fused FC1 + SwiGLU + block-16 NVFP4 quantization + FC2 for D=512, I=2048 (cluster=2):
- Computes sigmoid(1.702*g) = 0.5 * tanh(0.851*g) + 0.5 with packed FP32 FMA and tanh.approx.f32.
  Because post-restore NVFP4 gate is in 2^15 units, uses 0.851 / 32768 = 0x37d9db23.
- Preserves gate upper clip (7.0 * 2^15 = 0x48600000), up symmetric clip ([-7, +7] * 2^15),
  up bias (+1.0 * 2^15 = 0x47000000), dynamic activation gain & restore, block-16 NVFP4
  quantization, and folded integer E4M3 scale decode + rcp.approx.ftz.f32 reciprocals.
- Uses K-staged N=256 interleaved weights from ``pack_grouped_n256``.
"""

import cutlass  # noqa: I001 - Keep CuTe before CUDA bindings.
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from ._primitives import (
    _asm,
    arrive_cluster_barrier,
    ld_shared_u32,
    shared_address,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
)
from ._primitives import (
    _acquire_smem,
    _bar_address,
    _copy_sf,
    _descriptor,
    _done,
    _load_words,
    _notify,
    _release_smem,
    _take,
    _transfer,
    _tree_max,
)
from ._combine import INT8_OUT_ROW_BYTES, write_pair_oai_int8_b64_bf16
from ._primitives import (
    _A_BYTES,
    _DEFAULT_PAYLOAD,
    _EVICT_FIRST,
    _EVICT_LAST,
    _K_BYTES,
    _M,
    _META_SLOTS,
    _MIN_PAIRED_WAVES,
    _SF_BYTES,
    _SW128_DESC,
    _tcgen05_gemm,
    _read_16rows,
    _write_pair_oai,
)
from ._primitives import _grouped_stages

# Exact 512-column TMEM map: 256 acc + 32 SFA + 64 SFB (2-bank sf_n=2) + 160 Z_tmem (5 strips).
_SFA_COL = 256
_SFB_COL = 288
_Z_TMEM_COL = 352
_Z_TMEM_STRIPS = 5

# IEEE-754 FP32 bit patterns for NVFP4 2^15-scaled OAI SwiGLU with tanh.approx.f32.
_OAI_HALF_ALPHA_2P15_BITS = 0x37D9DB23  # 0.851 / 32768.0
_OAI_HALF_BITS = 0x3F000000  # 0.5
_OAI_LIMIT_2P15_BITS = 0x48600000  # 7.0 * 32768.0
_OAI_BIAS_2P15_BITS = 0x47000000  # 1.0 * 32768.0
_SF_DESC = (1 << 46) | (8 << 32)


@dsl_user_op
def _ld_shared_v4_s32(address: cutlass.Int32, *, loc=None, ip=None):
    """Load one 16-byte aligned 4-word metadata entry via a single LDS.128."""
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty, ty, ty, ty]),
        [address.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def _wait(bar, phase):
    """Relaxed cluster mbarrier wait using non-uniform bra retry (PTX ISA 9.5 §9.7.14.3)."""
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _queue_wait(bar, phase):
    """CTA-scoped acquire mbarrier wait using non-uniform bra retry (PTX ISA 9.5 §9.7.14.3)."""
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _cluster_acquire(bar, phase):
    """Cluster-scoped acquire mbarrier wait using non-uniform bra retry (PTX ISA 9.5 §9.7.14.3)."""
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _copy_sf_desc(dst, desc):
    """Issue 2-CTA scale-factor copy into TMEM using a precomputed 14-bit SMEM descriptor."""
    _asm("tcgen05.cp.cta_group::2.32x128b.warpx4 [$0], $1;", "r,l", dst, desc)


def pack_grouped_n256_tanh(wg_q, wg_sf, wu_q, wu_sf, w2_q, w2_sf):
    """Pack NVFP4 D=512, I=2048 weights (byte-identical to pack_grouped_n256)."""
    experts, inter_dim, _ = wg_q.shape
    dim = w2_q.size(1)
    if dim != 512 or inter_dim != 2048:
        raise ValueError(f"Expected D=512, I=2048, got D={dim}, I={inter_dim}")

    def pair_interleaved(gate, up):
        g = gate.view(experts, 1, 16, 4, 32, gate.size(-1))
        u = up.view(experts, 1, 16, 4, 32, up.size(-1))
        return torch.stack((g, u), dim=4).reshape(experts, 1, 16, 256, gate.size(-1))

    def split_w2(t):
        return t.view(experts, 2, 256, 1, -1).permute(0, 3, 1, 2, 4)

    first = _grouped_stages(pair_interleaved(wg_q, wu_q), pair_interleaved(wg_sf, wu_sf), 4)
    second = _grouped_stages(split_w2(w2_q), split_w2(w2_sf), 4)
    return *first, *second


@dsl_user_op
def _write_pair_oai_streamed(values, prob, out, rows, width, *, loc=None, ip=None):
    """Streamed FC2 BF16 convert + coalesced 32B STG (8 packed regs live instead of 32)."""
    code = [
        "{ .reg .f32 x, y; .reg .b64 f, xy; .reg .pred alive; .reg .b32 v<8>;",
        "mov.b64 f, {$0,$0};",
    ]
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $2, {16 * row};")
        for z in range(2):
            base_idx = 16 * row + 8 * z
            for h in range(8):
                idx = base_idx + h
                code.append(
                    f"mov.b64 xy, {{${3 + 2 * idx},${4 + 2 * idx}}}; mul.rn.f32x2 xy, xy, f; "
                    f"mov.b64 {{x,y}}, xy; cvt.rn.bf16x2.f32 v{h}, y, x;"
                )
            regs = ",".join(f"v{h}" for h in range(8))
            code.append(
                f"@alive st.global.L1::no_allocate.v8.b32 [$1+{32 * row * width + 64 * z}], {{{regs}}};"
            )
    code.append("}")
    _asm(
        " ".join(code),
        "f,l,r" + ",f" * 64,
        prob,
        out,
        rows,
        *values,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _swiglu_oai_x64_tanh(
    tm_addr,
    data,
    scale,
    gain,
    restore,
    release,
    z_in_tmem=None,
    *,
    xorsign: bool = True,
    schedule: str = "cross_blk",
    static_z_in_tmem: bool | None = None,
    fast_e4m3: bool = True,
    loc=None,
    ip=None,
):
    """x64 TMEM load + tanh.approx.f32 OAI SwiGLU (0.5*tanh(0.851*g)+0.5) + NVFP4 block-16 quant."""
    if schedule not in ("direct", "slide1", "cross_blk", "cross_blk_ring1"):
        raise ValueError(f"Unsupported schedule: {schedule}")
    slope_hi_lo = f"0x{_OAI_HALF_ALPHA_2P15_BITS:08x}{_OAI_HALF_ALPHA_2P15_BITS:08x}"
    half_hi_lo = f"0x{_OAI_HALF_BITS:08x}{_OAI_HALF_BITS:08x}"
    bias_hi_lo = f"0x{_OAI_BIAS_2P15_BITS:08x}{_OAI_BIAS_2P15_BITS:08x}"
    lim_f = f"0f{_OAI_LIMIT_2P15_BITS:08x}"
    neg_lim_f = f"0f{_OAI_LIMIT_2P15_BITS | 0x80000000:08x}"

    code = [
        "{ .reg .f32 g<32>, u<32>, h<16>, peak<16>, fac, inv, aa, ab, ta, tb;",
        ".reg .b32 bits, p<4>, sf<2>;",
        ".reg .b64 pair, factor, gx2, ux2, ax2, px2, c_slope, c_half, c_bias, c_rest, c_gain;",
        ".reg .b16 halfw; .reg .b8 nibble<4>; .reg .pred is_unit;",
        "setp.eq.f32 is_unit, $4, 0f3f800000;",
        f"mov.b64 c_slope, {slope_hi_lo};",
        f"mov.b64 c_half,  {half_hi_lo};",
        f"mov.b64 c_bias,  {bias_hi_lo};",
        "mov.b64 c_rest,  {$4,$4};",
        "mov.b64 c_gain,  {$3,$3};",
    ]
    all64 = ",".join([f"g{i}" for i in range(32)] + [f"u{i}" for i in range(32)])
    code.append(f"tcgen05.ld.sync.aligned.32x32b.x64.b32 {{{all64}}}, [$2];")
    code.append("tcgen05.wait::ld.sync.aligned;")
    code.append(
        "{ .reg .pred issue; tcgen05.fence::before_thread_sync; "
        "elect.sync _|issue, 0xffffffff; "
        "@issue mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$5]; }"
    )
    code.append("@is_unit bra.uni L_sw_start;")
    for i in range(0, 32, 2):
        code.append(
            f"mov.b64 gx2, {{g{i},g{i + 1}}}; mul.rn.f32x2 gx2, gx2, c_rest; mov.b64 {{g{i},g{i + 1}}}, gx2;"
            f" mov.b64 ux2, {{u{i},u{i + 1}}}; mul.rn.f32x2 ux2, ux2, c_rest; mov.b64 {{u{i},u{i + 1}}}, ux2;"
        )
    code.append("L_sw_start:")

    def clamp_u(ui, uj):
        if xorsign:
            return f"min.xorsign.abs.f32 {ui}, {ui}, {lim_f}; min.xorsign.abs.f32 {uj}, {uj}, {lim_f};"
        return (
            f"max.f32 {ui}, {ui}, {neg_lim_f}; max.f32 {uj}, {uj}, {neg_lim_f};"
            f" min.f32 {ui}, {ui}, {lim_f}; min.f32 {uj}, {uj}, {lim_f};"
        )

    def start_tanh(gi, gj, ui, uj):
        return (
            f"min.f32 {gi}, {gi}, {lim_f}; min.f32 {gj}, {gj}, {lim_f};"
            f" mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
            f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;"
            f" {clamp_u(ui, uj)}"
            f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{{ui},{uj}}}, ux2;"
        )

    def finish_pair(gi, gj, ui, uj, hi, hj):
        return (
            f"mov.b64 ax2, {{ta,tb}}; fma.rn.f32x2 ax2, ax2, c_half, c_half;"
            f" mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 px2, gx2, ax2;"
            f" mov.b64 ux2, {{{ui},{uj}}}; mul.rn.f32x2 pair, px2, ux2;"
            f" mov.b64 {{{hi},{hj}}}, pair;"
        )

    def scale_and_inv(blk_id, peak_reg):
        if fast_e4m3:
            # Lower clamp to 2^-6 (0x08) + satfinite upper saturation to 448.0 (0x7E) guarantees
            # a positive normal E4M3FN byte in [0x08, 0x7E]. Adding 0x48800000 = (120+25)<<23
            # reconstructs exact FP32(scale * 2^25), folding the 2^-25 factor directly into rcp.
            # Keep shl.b32 + add.u32 (not mad.lo.u32, which degrades SM103 ptxas ILP scheduling).
            return [
                f"mul.rn.f32 fac, {peak_reg}, 0f31aaaaab;",
                "max.f32 fac, fac, 0f3c800000;",
                "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
                f"cvt.u32.u16 sf{blk_id}, halfw;",
                f"shl.b32 bits, sf{blk_id}, 20; add.u32 bits, bits, 0x48800000; mov.b32 fac, bits;",
                "rcp.approx.ftz.f32 inv, fac;",
                "mov.b64 factor, {inv,inv};",
            ]
        return [
            f"mul.rn.f32 fac, {peak_reg}, 0f31aaaaab;",
            "max.f32 fac, fac, 0f3c800000; min.f32 fac, fac, 0f43e00000;",
            "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
            f"cvt.u32.u16 sf{blk_id}, halfw;",
            "cvt.rn.f16x2.e4m3x2 bits, halfw; mov.b32 {halfw,_}, bits;",
            "cvt.f32.f16 fac, halfw; rcp.approx.ftz.f32 inv, fac;",
            "mul.rn.f32 inv, inv, 0f33000000;",
            "mov.b64 factor, {inv,inv};",
        ]

    if schedule == "direct":
        for blk in range(2):
            b = blk * 16
            for p in range(8):
                i = 2 * p
                gi, gj = f"g{b + i}", f"g{b + i + 1}"
                ui, uj = f"u{b + i}", f"u{b + i + 1}"
                code.append(
                    f"min.f32 {gi}, {gi}, {lim_f}; min.f32 {gj}, {gj}, {lim_f};"
                    f" {clamp_u(ui, uj)}"
                    f" mov.b64 gx2, {{{gi},{gj}}}; mov.b64 ux2, {{{ui},{uj}}};"
                    f" mul.rn.f32x2 ax2, gx2, c_slope; add.rn.f32x2 ux2, ux2, c_bias;"
                    f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;"
                    f" mov.b64 ax2, {{ta,tb}}; fma.rn.f32x2 ax2, ax2, c_half, c_half;"
                    f" mul.rn.f32x2 px2, gx2, ax2; mul.rn.f32x2 pair, px2, ux2;"
                    f" mov.b64 {{h{i},h{i + 1}}}, pair;"
                )
            code.append(f"@is_unit bra.uni L_swq_{blk};")
            for i in range(0, 16, 2):
                code.append(
                    f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
                )
            code.append(f"L_swq_{blk}:")
            ops, peak = _tree_max([f"h{i}" for i in range(16)])
            code.extend(ops)
            code.extend(scale_and_inv(blk, peak))
            for i in range(0, 16, 2):
                code.append(
                    f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                    f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i + 1}, h{i};"
                )
                if i == 6:
                    code.append(f"mov.b32 p{2 * blk}, {{nibble0,nibble1,nibble2,nibble3}};")
                elif i == 14:
                    code.append(f"mov.b32 p{2 * blk + 1}, {{nibble0,nibble1,nibble2,nibble3}};")
    elif schedule == "slide1":
        # 1-pair-ahead sliding window per block (keeps 2 tanh ops in flight ahead of FMA/MUL).
        code.insert(1, ".reg .f32 na, nb;")
        for blk in range(2):
            b = blk * 16
            code.append(start_tanh(f"g{b}", f"g{b + 1}", f"u{b}", f"u{b + 1}"))
            for p in range(8):
                i = 2 * p
                gi, gj = f"g{b + i}", f"g{b + i + 1}"
                ui, uj = f"u{b + i}", f"u{b + i + 1}"
                if p + 1 < 8:
                    ni, nj = b + i + 2, b + i + 3
                    code.append(
                        f"min.f32 g{ni}, g{ni}, {lim_f}; min.f32 g{nj}, g{nj}, {lim_f};"
                        f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
                        f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 na, aa; tanh.approx.f32 nb, ab;"
                        f" {clamp_u(f'u{ni}', f'u{nj}')}"
                        f" mov.b64 ux2, {{u{ni},u{nj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{u{ni},u{nj}}}, ux2;"
                    )
                code.append(finish_pair(gi, gj, ui, uj, f"h{i}", f"h{i + 1}"))
                if p + 1 < 8:
                    code.append("mov.f32 ta, na; mov.f32 tb, nb;")
            code.append(f"@is_unit bra.uni L_swq_{blk};")
            for i in range(0, 16, 2):
                code.append(
                    f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
                )
            code.append(f"L_swq_{blk}:")
            ops, peak = _tree_max([f"h{i}" for i in range(16)])
            code.extend(ops)
            code.extend(scale_and_inv(blk, peak))
            for i in range(0, 16, 2):
                code.append(
                    f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                    f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i + 1}, h{i};"
                )
                if i == 6:
                    code.append(f"mov.b32 p{2 * blk}, {{nibble0,nibble1,nibble2,nibble3}};")
                elif i == 14:
                    code.append(f"mov.b32 p{2 * blk + 1}, {{nibble0,nibble1,nibble2,nibble3}};")
    elif schedule == "cross_blk_ring1":
        # Finish-then-start modulo-1 cross-block schedule (zero na/nb shift copies, frees ptxas
        # scheduling headroom while preserving blk=0 quant || blk=1 tanh interleaving).
        code.append(start_tanh("g0", "g1", "u0", "u1"))
        for p in range(8):
            i = 2 * p
            code.append(finish_pair(f"g{i}", f"g{i + 1}", f"u{i}", f"u{i + 1}", f"h{i}", f"h{i + 1}"))
            ni = i + 2 if p + 1 < 8 else 16
            code.append(start_tanh(f"g{ni}", f"g{ni + 1}", f"u{ni}", f"u{ni + 1}"))
        code.append("@is_unit bra.uni L_swq_0;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
            )
        code.append("L_swq_0:")
        ops0, peak0 = _tree_max([f"h{i}" for i in range(16)])
        code.extend(ops0)
        code.extend(scale_and_inv(0, peak0))
        for p in range(8):
            i = 2 * p
            gi, gj = f"g{16 + i}", f"g{17 + i}"
            ui, uj = f"u{16 + i}", f"u{17 + i}"
            code.append(
                f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{p % 4}, h{i + 1}, h{i};"
            )
            if p == 3:
                code.append("mov.b32 p0, {nibble0,nibble1,nibble2,nibble3};")
            elif p == 7:
                code.append("mov.b32 p1, {nibble0,nibble1,nibble2,nibble3};")
            code.append(finish_pair(gi, gj, ui, uj, f"h{i}", f"h{i + 1}"))
            if p + 1 < 8:
                ni, nj = 16 + i + 2, 16 + i + 3
                code.append(start_tanh(f"g{ni}", f"g{nj}", f"u{ni}", f"u{nj}"))
        code.append("@is_unit bra.uni L_swq_1;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
            )
        code.append("L_swq_1:")
        ops1, peak1 = _tree_max([f"h{i}" for i in range(16)])
        code.extend(ops1)
        code.extend(scale_and_inv(1, peak1))
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i + 1}, h{i};"
            )
            if i == 6:
                code.append("mov.b32 p2, {nibble0,nibble1,nibble2,nibble3};")
            elif i == 14:
                code.append("mov.b32 p3, {nibble0,nibble1,nibble2,nibble3};")
    else:
        # Cross-block continuous 16-pair sliding window: interleave blk=1 tanh+FMA into blk=0 quant tail,
        # writing blk=1 h[i..i+1] directly into dead blk=0 h[i..i+1] (0 extra h registers).
        code.insert(1, ".reg .f32 na, nb;")
        code.append(start_tanh("g0", "g1", "u0", "u1"))
        for p in range(8):
            i = 2 * p
            gi, gj, ui, uj = f"g{i}", f"g{i + 1}", f"u{i}", f"u{i + 1}"
            if p + 1 < 8:
                ni, nj = i + 2, i + 3
            else:
                ni, nj = 16, 17
            code.append(
                f"min.f32 g{ni}, g{ni}, {lim_f}; min.f32 g{nj}, g{nj}, {lim_f};"
                f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
                f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 na, aa; tanh.approx.f32 nb, ab;"
                f" {clamp_u(f'u{ni}', f'u{nj}')}"
                f" mov.b64 ux2, {{u{ni},u{nj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{u{ni},u{nj}}}, ux2;"
            )
            code.append(finish_pair(gi, gj, ui, uj, f"h{i}", f"h{i + 1}"))
            code.append("mov.f32 ta, na; mov.f32 tb, nb;")
        code.append("@is_unit bra.uni L_swq_0;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
            )
        code.append("L_swq_0:")
        ops0, peak0 = _tree_max([f"h{i}" for i in range(16)])
        code.extend(ops0)
        code.extend(scale_and_inv(0, peak0))
        # Interleave blk=0 quant (8 pairs) with blk=1 full tanh SwiGLU (8 pairs)!
        for p in range(8):
            i = 2 * p
            gi, gj = f"g{16 + i}", f"g{17 + i}"
            ui, uj = f"u{16 + i}", f"u{17 + i}"
            code.append(
                f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{p % 4}, h{i + 1}, h{i};"
            )
            if p == 3:
                code.append("mov.b32 p0, {nibble0,nibble1,nibble2,nibble3};")
            elif p == 7:
                code.append("mov.b32 p1, {nibble0,nibble1,nibble2,nibble3};")
            if p + 1 < 8:
                ni, nj = 16 + i + 2, 16 + i + 3
                code.append(
                    f"min.f32 g{ni}, g{ni}, {lim_f}; min.f32 g{nj}, g{nj}, {lim_f};"
                    f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
                    f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 na, aa; tanh.approx.f32 nb, ab;"
                    f" {clamp_u(f'u{ni}', f'u{nj}')}"
                    f" mov.b64 ux2, {{u{ni},u{nj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{u{ni},u{nj}}}, ux2;"
                )
            # h[i], h[i+1] are NOW DEAD after cvt.e2m1x2 -> write blk=1 SwiGLU directly into h[i], h[i+1]!
            code.append(finish_pair(gi, gj, ui, uj, f"h{i}", f"h{i + 1}"))
            if p + 1 < 8:
                code.append("mov.f32 ta, na; mov.f32 tb, nb;")
        code.append("@is_unit bra.uni L_swq_1;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
            )
        code.append("L_swq_1:")
        ops1, peak1 = _tree_max([f"h{i}" for i in range(16)])
        code.extend(ops1)
        code.extend(scale_and_inv(1, peak1))
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i + 1}, h{i};"
            )
            if i == 6:
                code.append("mov.b32 p2, {nibble0,nibble1,nibble2,nibble3};")
            elif i == 14:
                code.append("mov.b32 p3, {nibble0,nibble1,nibble2,nibble3};")

    code.append("shl.b32 sf1, sf1, 8; or.b32 sf0, sf0, sf1; st.shared.b16 [$1], sf0;")
    if static_z_in_tmem is True:
        code.extend(
            [
                "tcgen05.st.sync.aligned.32x32b.x4.b32 [$0], {p0,p1,p2,p3};",
                "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
                "}",
            ]
        )
        _asm(
            " ".join(code),
            "r,r,r,f,f,r",
            data,
            scale,
            tm_addr,
            gain,
            restore,
            release,
            loc=loc,
            ip=ip,
        )
    elif static_z_in_tmem is False:
        code.extend(["st.shared.v4.b32 [$0], {p0,p1,p2,p3};", "}"])
        _asm(
            " ".join(code),
            "r,r,r,f,f,r",
            data,
            scale,
            tm_addr,
            gain,
            restore,
            release,
            loc=loc,
            ip=ip,
        )
    else:
        code.extend(
            [
                "{ .reg .pred p_tm; setp.ne.s32 p_tm, $6, 0;",
                "@p_tm bra.uni L_st_tm;",
                "st.shared.v4.b32 [$0], {p0,p1,p2,p3};",
                "bra.uni L_st_done;",
                "L_st_tm:",
                "tcgen05.st.sync.aligned.32x32b.x4.b32 [$0], {p0,p1,p2,p3};",
                "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
                "L_st_done: }",
                "}",
            ]
        )
        _asm(
            " ".join(code),
            "r,r,r,f,f,r,r",
            data,
            scale,
            tm_addr,
            gain,
            restore,
            release,
            z_in_tmem,
            loc=loc,
            ip=ip,
        )


class GroupedNvfp4N256Tanh:
    """SM100/SM103 NVFP4 D=512 I=2048 OAI SwiGLU expert using tanh.approx.f32 and N=256."""

    def __init__(
        self,
        dim: int = 512,
        inter_dim: int = 2048,
        *,
        xorsign: bool = True,
        schedule: str = "cross_blk_ring1",
        adaptive_chunk4: bool = False,
        strict_z_acquire: bool = True,
        chunk_one: bool = True,
        early_sfb_strips: int = 2,
        static_pair_epilogue: bool = True,
        const_par: bool = True,
        fc2_pipe_sfb: bool = False,
        fast_e4m3: bool = True,
        two_z_bars: bool | None = None,
        prebd_fc1_fc2: bool | None = None,
        fc2_stream: bool = True,
        meta_v4: bool = True,
        unroll_fc2_prefetch: bool | None = None,
        pre_bd_ring: bool | None = None,
        pre_sf_desc: bool | None = None,
        int8_out: bool = False,
    ):
        if (dim, inter_dim) != (512, 2048):
            raise ValueError("GroupedNvfp4N256Tanh requires D=512, I=2048")
        if schedule not in ("direct", "slide1", "cross_blk", "cross_blk_ring1"):
            raise ValueError(f"Unsupported schedule: {schedule}")
        if early_sfb_strips not in (0, 1, 2):
            raise ValueError(f"Expected early_sfb_strips in (0, 1, 2), got {early_sfb_strips}")
        if fc2_pipe_sfb and early_sfb_strips != 2:
            raise ValueError("fc2_pipe_sfb requires early_sfb_strips=2")
        can_prebd = early_sfb_strips == 2 and const_par and not fc2_pipe_sfb
        if prebd_fc1_fc2 is None:
            prebd_fc1_fc2 = can_prebd
        elif prebd_fc1_fc2 and not can_prebd:
            raise ValueError("prebd_fc1_fc2 requires early_sfb_strips=2, const_par=True, fc2_pipe_sfb=False")
        if pre_bd_ring is None:
            pre_bd_ring = prebd_fc1_fc2
        elif pre_bd_ring and not prebd_fc1_fc2:
            raise ValueError("pre_bd_ring requires prebd_fc1_fc2=True")
        if pre_sf_desc is None:
            pre_sf_desc = prebd_fc1_fc2
        elif pre_sf_desc and not prebd_fc1_fc2:
            raise ValueError("pre_sf_desc requires prebd_fc1_fc2=True")
        if two_z_bars is None:
            two_z_bars = static_pair_epilogue
        elif two_z_bars and not static_pair_epilogue:
            raise ValueError("two_z_bars requires static_pair_epilogue=True")
        if unroll_fc2_prefetch is None:
            unroll_fc2_prefetch = const_par
        elif unroll_fc2_prefetch and not const_par:
            raise ValueError("unroll_fc2_prefetch requires const_par=True")
        self.dim = dim
        self.inter_dim = inter_dim
        self.xorsign = xorsign
        self.schedule = schedule
        self.adaptive_chunk4 = adaptive_chunk4
        self.strict_z_acquire = strict_z_acquire
        self.chunk_one = chunk_one
        self.early_sfb_strips = early_sfb_strips
        self.static_pair_epilogue = static_pair_epilogue
        self.const_par = const_par
        self.fc2_pipe_sfb = fc2_pipe_sfb
        self.fast_e4m3 = fast_e4m3
        self.two_z_bars = two_z_bars
        self.prebd_fc1_fc2 = prebd_fc1_fc2
        self.fc2_stream = fc2_stream
        self.meta_v4 = meta_v4
        self.unroll_fc2_prefetch = unroll_fc2_prefetch
        self.pre_bd_ring = pre_bd_ring
        self.pre_sf_desc = pre_sf_desc
        self.int8_out = int8_out
        self.nv = True
        self.oai = True
        self.cluster = 2
        self.pack = 2
        self.block = 16
        self.atoms = 4
        self.k = _K_BYTES * self.pack  # 256
        self.n = 256
        self.half = 128
        self.sf_n = 2
        self.fc1_steps = 16
        self.fc2_steps = 2
        self.steps = self.fc1_steps + self.fc2_steps  # 18
        self.xt = 2
        self.zt = 8
        self.z_bars = 2 if two_z_bars else self.zt
        self.z_tmem_col = _Z_TMEM_COL
        self.z_tmem = _Z_TMEM_STRIPS  # 5
        self.z_smem_strips = self.zt - self.z_tmem  # 3
        self.x_atoms = 8
        self.b1 = self.fc1_steps * self.xt  # 32 strips
        self.b2 = self.fc2_steps * self.zt  # 16 strips
        self.strips = self.b1 + self.b2  # 48 strips
        self.b_bytes = self.half * _K_BYTES  # 16 KiB
        self.bs_bytes = self.sf_n * self.atoms * _SF_BYTES  # 4 KiB
        self.stages = 6
        self.b_ring = 6
        self.consumer_groups = 4
        self.weight_warp = 16
        self.mma_warp = 17
        self.work_warp = 18
        self.threads = 19 * 32
        self.weight_hint = _EVICT_LAST

        # SMEM offsets (220 KiB <= 225 KiB).
        self.x_base = 0
        self.z_base = self.xt * _A_BYTES  # 32 KiB
        self.b_base = self.z_base + self.z_smem_strips * _A_BYTES  # 80 KiB
        self.xs_base = self.b_base + self.stages * self.b_bytes  # 176 KiB
        self.zs_base = self.xs_base + self.x_atoms * _SF_BYTES  # 180 KiB
        self.bs_base = self.zs_base + self.zt * self.atoms * _SF_BYTES  # 196 KiB
        self.storage = self.bs_base + self.stages * self.bs_bytes  # 220 KiB
        assert self.storage <= _DEFAULT_PAYLOAD
        assert (self.storage >> 4) < 0x4000  # Fits inside 14-bit SM100/SM103 SMEM descriptor address field.

        arrivals = []

        def reserve(*counts):
            offset = len(arrivals)
            arrivals.extend(counts)
            return offset

        self.sender_mask = 3
        self.all_mask = 3
        self.b_ready = reserve(*([2] * self.b_ring))
        self.b_free = reserve(*([1] * self.b_ring))
        self.p_ready = reserve(2)
        self.p_free = reserve(1)
        self.z_ready = reserve(*([32] * self.z_bars))
        self.z_free = reserve(1)
        self.acc_ready = reserve(1, 1)
        self.acc_free = reserve(32)
        self.q_ready = reserve(*([1] * _META_SLOTS))
        self.claim_ready = reserve(1)
        self.claim_free = reserve(1)
        self.counts = tuple(arrivals)
        self.meta_stride = 4 if meta_v4 else 3
        self.meta_words = _META_SLOTS * self.meta_stride

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mXS: cute.Tensor,
        mGain: cute.Tensor,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        rows = Int32(cute.size(mXS) // (self.dim // (self.block * 4)))
        matrix = cute.make_tensor(
            cute.recast_ptr(mX.iterator, dtype=Uint8),
            cute.make_layout((self.dim // self.pack, rows)),
        )
        tile = (_K_BYTES, _M)
        dest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(tile))
        x_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), matrix, dest, tile
        )
        b1, s1 = self._weights(mB1, mS1)
        b2, s2 = self._weights(mB2, mS2)
        self.kernel(x_atom, mXS, mGain, b1, s1, b2, s2, mEnd, mCounter, mOut).launch(
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _weights(self, mB, mS):
        weight_shape = (_K_BYTES, self.n, cute.size(mB) // (self.n * 32))
        target = (_K_BYTES, self.half, 1)
        view = cute.make_tensor(cute.recast_ptr(mB.iterator, dtype=Uint8), cute.make_layout(weight_shape))
        dest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(target))
        op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        b, _ = cpasync.make_tiled_tma_atom(op, view, dest, target)
        sf_view = cute.make_tensor(
            cute.recast_ptr(mS.iterator, dtype=Uint8), cute.make_layout((128, cute.size(mS) // 32))
        )
        sf_tile = (128, self.sf_n * self.atoms * 4)
        sf, _ = cpasync.make_tiled_tma_atom(op, sf_view, cute.make_layout(sf_tile), sf_tile)
        return b, sf

    @cute.kernel
    def kernel(self, x_atom, mXS, mGain, b1, s1, b2, s2, mEnd, mCounter, mOut):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(Uint8, cute.make_layout((self.storage,)), byte_alignment=1024)
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(Int64, cute.make_layout((len(self.counts),)), byte_alignment=16).iterator
        meta = smem.allocate_tensor(Int32, cute.make_layout((self.meta_words + 2,)), byte_alignment=16)
        holder = shared_address(meta.iterator + self.meta_words + 1)
        if warp == 0:
            cpasync.prefetch_descriptor(x_atom)
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
        if warp == self.weight_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(len(self.counts)):
                    cute.arch.mbarrier_init(bar + i, Int32(self.counts[i]))
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder))
        rows = Int32(cute.size(mXS) // (self.dim // (self.block * 4)))
        if warp == self.work_warp:
            self._schedule(_descriptor(x_atom), mXS, mEnd, mCounter, rows, base, bar, meta, rank, lane)
        elif warp == self.weight_warp:
            self._load_weights(
                _descriptor(b1), _descriptor(s1), _descriptor(b2), _descriptor(s2), base, bar, meta, rank
            )
        elif warp == self.mma_warp:
            if rank == 0:
                with cute.arch.elect_one():
                    self._compute(base, tbase, bar, meta, Int32(3))
        else:
            self._epilogue(mGain, mOut, base, tbase, bar, meta, warp, lane)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)

    @cute.jit
    def _claim(self, counter, bar, meta, rank, lane, epoch, count):
        ticket = Int32(0)
        if lane == 0:
            if rank == 0:
                _cluster_acquire(bar + self.claim_free, (epoch & 1) ^ 1)
                ticket = _take(counter.iterator.toint(), count)
                addr = _bar_address(meta.iterator + self.meta_words, Int32(1))
                ack = _bar_address(bar + self.claim_ready, Int32(1))
                _asm(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [$0], $1, [$2];",
                    "r,r,r",
                    addr,
                    ticket,
                    ack,
                )
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(bar + self.claim_ready, 4)
                _cluster_acquire(bar + self.claim_ready, epoch & 1)
                ticket = meta[self.meta_words]
                arrive_cluster_barrier(bar + self.claim_free, Int32(0))
        return cute.arch.shuffle_sync(ticket, offset=0)

    @cute.jit
    def _publish(self, bar, meta, seq, expert, begin, valid):
        with cute.arch.elect_one():
            slot = seq % _META_SLOTS
            if cutlass.const_expr(self.meta_v4):
                st_shared_v4_u32(
                    shared_address(meta.iterator) + slot * 16,
                    Uint32(expert),
                    Uint32(begin),
                    Uint32(valid),
                    Uint32(0),
                )
            else:
                meta[3 * slot] = expert
                meta[3 * slot + 1] = begin
                meta[3 * slot + 2] = valid
            cute.arch.mbarrier_arrive(bar + self.q_ready + slot)

    @cute.jit
    def _read_item(self, bar, meta, seq):
        slot = seq % _META_SLOTS
        _queue_wait(bar + self.q_ready + slot, (seq // _META_SLOTS) & 1)
        if cutlass.const_expr(self.meta_v4):
            e, b, v, _ = _ld_shared_v4_s32(shared_address(meta.iterator) + slot * 16)
            return e, b, v
        return meta[3 * slot], meta[3 * slot + 1], meta[3 * slot + 2]

    @cute.jit
    def _schedule(self, desc, mXS, mEnd, mCounter, rows, base, bar, meta, rank, lane):
        width = _M * 2
        total = cute.size(mEnd)
        if cutlass.const_expr(self.chunk_one and not self.adaptive_chunk4):
            chunk = Int32(1)
        else:
            waves = 1 + (rows - 1) // (_M * cute.arch.grid_dim()[0])
            chunk = (
                Int32(1)
                if cutlass.const_expr(self.chunk_one)
                else Int32(1) + Int32((waves % 2 == 0) & (waves >= _MIN_PAIRED_WAVES))
            )
            if cutlass.const_expr(self.adaptive_chunk4):
                if waves >= 700:
                    chunk = Int32(4)
        seq = Int32(0)
        epoch = Int32(0)
        expert = Int32(-1)
        last = Int32(0)
        first = Int32(0)
        boundary = Int32(0)
        previous = Int32(0)
        done = Int32(0)
        while done == 0:
            start = (cute.arch.block_idx()[0] // 2) * chunk
            if epoch != 0:
                prefix = (cute.arch.grid_dim()[0] // 2) * chunk
                ticket = self._claim(mCounter, bar, meta, rank, lane, epoch - 1, chunk)
                start = prefix + ticket
            for k in cutlass.range(chunk, unroll=1):
                tile = start + k
                while (tile >= boundary) & (expert + 1 < total):
                    expert += 1
                    first = last
                    last = mEnd[expert]
                    previous = boundary
                    length = last - first
                    boundary += length // width + Int32(length % width != 0)
                if tile < boundary:
                    origin = first + (tile - previous) * width
                    begin = origin + cutlass.min(rank * _M, last - origin)
                    valid = cutlass.min(Int32(_M), last - begin)
                    self._publish(bar, meta, seq, expert, begin, valid)
                    self._load_x(desc, mXS, base, bar, lane, begin, valid, seq)
                    seq += 1
                else:
                    done = Int32(1)
            epoch += 1
        if seq > 0:
            _cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))

    @cute.jit
    def _load_x(self, desc, mXS, base, bar, lane, first, valid, seq):
        _cluster_acquire(bar + self.p_free, (seq & 1) ^ 1)
        with cute.arch.elect_one():
            ready = _bar_address(bar + self.p_ready, Int32(0))
            for j in cutlass.range_constexpr(self.xt):
                _transfer(base + j * _A_BYTES, desc, (j * _K_BYTES, first), ready, None, _EVICT_FIRST)
        for word in cutlass.range_constexpr(0, self.x_atoms, 4):
            vals = []
            for i in cutlass.range_constexpr(4):
                row = lane + i * 32
                src = cutlass.max(first + cutlass.min(row, valid - 1), Int32(0))
                vals.append(_load_words(mXS.iterator.toint() + (Int64(src) * self.x_atoms + word) * 4, 4))
            for i in cutlass.range_constexpr(4):
                st_shared_v4_u32(
                    base + self.xs_base + (word + i) * _SF_BYTES + lane * 16,
                    vals[0][i],
                    vals[1][i],
                    vals[2][i],
                    vals[3][i],
                )
        _release_smem()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            _asm(
                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                "r,r",
                _bar_address(bar + self.p_ready, Int32(0)),
                Int32(self.xt * _A_BYTES),
            )

    @cute.jit
    def _fetch(self, b, s, base, bar, rank, pos, begin, count: cutlass.Constexpr):
        with cute.arch.elect_one():
            for i in cutlass.range(count, unroll=1):
                ticket = pos + i
                slot = ticket % self.b_ring
                phase = (ticket // self.b_ring) & 1
                _wait(bar + self.b_free + slot, phase ^ 1)
                full = bar + self.b_ready + slot
                ready = _bar_address(full, Int32(0))
                idx = begin + i
                dst = base + self.b_base + slot * self.b_bytes
                if rank == 0:
                    sf = base + self.bs_base + slot * self.bs_bytes
                    _transfer(sf, s, (0, idx * (self.bs_bytes // 128)), ready, self.all_mask, self.weight_hint)
                _transfer(dst, b, (0, rank * self.half, idx), ready, None, self.weight_hint)
                expected = self.b_bytes + Int32(rank == 0) * (2 * self.bs_bytes)
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    ready,
                    expected,
                )

    @cute.jit
    def _fetch_inc(self, b, s, base, bar, rank, start_k: cutlass.Constexpr, begin, count: cutlass.Constexpr):
        # Exact mod-6 ring stepping: strips=48 is a multiple of 2*b_ring=12, so slot and phase
        # reset identically at the start of every tile without integer division.
        with cute.arch.elect_one():
            slot = Int32(start_k % 6)
            phase = Int32((start_k // 6) & 1)
            for i in cutlass.range(count, unroll=1):
                _wait(bar + self.b_free + slot, phase ^ 1)
                ready = _bar_address(bar + self.b_ready + slot, Int32(0))
                idx = begin + i
                dst = base + self.b_base + slot * self.b_bytes
                if rank == 0:
                    sf = base + self.bs_base + slot * self.bs_bytes
                    _transfer(sf, s, (0, idx * (self.bs_bytes // 128)), ready, self.all_mask, self.weight_hint)
                _transfer(dst, b, (0, rank * self.half, idx), ready, None, self.weight_hint)
                expected = self.b_bytes + Int32(rank == 0) * (2 * self.bs_bytes)
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    ready,
                    expected,
                )
                slot += 1
                if slot == 6:
                    slot = Int32(0)
                    phase = phase ^ 1

    @cute.jit
    def _load_weights(self, b1, s1, b2, s2, base, bar, meta, rank):
        seq = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            if cutlass.const_expr(self.prebd_fc1_fc2):
                self._fetch_inc(b1, s1, base, bar, rank, 0, expert * self.b1, self.b1)
                self._fetch_inc(b2, s2, base, bar, rank, self.b1, expert * self.b2, self.b2)
            else:
                pos = seq * self.strips
                self._fetch(b1, s1, base, bar, rank, pos, expert * self.b1, self.b1)
                self._fetch(b2, s2, base, bar, rank, pos + self.b1, expert * self.b2, self.b2)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _stage_b_sp(self, base, tbase, bar, slot, phase, strip: cutlass.Constexpr):
        _wait(bar + self.b_ready + slot, phase)
        tcgen05_fence_after()
        scales = base + self.bs_base + slot * self.bs_bytes
        bank = (strip & 1) * 4
        for i in cutlass.range_constexpr(self.atoms):
            atom_slot = bank + i
            for side in cutlass.range_constexpr(self.sf_n):
                src = scales + (side * self.atoms + i) * _SF_BYTES
                _copy_sf(tbase + _SFB_COL + 8 * atom_slot + 4 * side, src)

    @cute.jit
    def _stage_b(self, base, tbase, bar, pos, strip: cutlass.Constexpr):
        slot = pos % self.b_ring
        self._stage_b_sp(base, tbase, bar, slot, (pos // self.b_ring) & 1, strip)

    @cute.jit
    def _wait_z_ready(self, bar, seq, panel, strip: cutlass.Constexpr):
        if cutlass.const_expr(self.two_z_bars):
            if panel == 0:
                if cutlass.const_expr(strip == 0):
                    _wait(bar + self.z_ready, seq & 1)
                    _acquire_smem()
                    tcgen05_fence_after()
                elif cutlass.const_expr(strip == 7):
                    _wait(bar + self.z_ready + 1, seq & 1)
                    _acquire_smem()
                    tcgen05_fence_after()
        else:
            if panel == 0:
                _wait(bar + self.z_ready + strip, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()

    @cute.jit
    def _stage_fc2_strip_sp(self, base, tbase, bar, slot, phase, seq, panel, strip: cutlass.Constexpr):
        self._wait_z_ready(bar, seq, panel, strip)
        sf_src = base + self.zs_base + strip * self.atoms * _SF_BYTES
        bank = (strip & 1) * 4
        for i in cutlass.range_constexpr(self.atoms):
            _copy_sf(tbase + _SFA_COL + 4 * (bank + i), sf_src + i * _SF_BYTES)
        self._stage_b_sp(base, tbase, bar, slot, phase, strip)

    @cute.jit
    def _stage_fc2_strip(self, base, tbase, bar, start, seq, panel, strip: cutlass.Constexpr):
        self._wait_z_ready(bar, seq, panel, strip)
        sf_src = base + self.zs_base + strip * self.atoms * _SF_BYTES
        bank = (strip & 1) * 4
        for i in cutlass.range_constexpr(self.atoms):
            _copy_sf(tbase + _SFA_COL + 4 * (bank + i), sf_src + i * _SF_BYTES)
        self._stage_b(base, tbase, bar, start + strip, strip)

    @cute.jit
    def _stage_b_desc(self, sf_bs_desc, tbase, bar, slot, phase, strip: cutlass.Constexpr):
        _wait(bar + self.b_ready + slot, phase)
        tcgen05_fence_after()
        slot_desc = sf_bs_desc + Int64(slot * (self.bs_bytes >> 4))
        bank = (strip & 1) * 4
        for i in cutlass.range_constexpr(self.atoms):
            atom_slot = bank + i
            for side in cutlass.range_constexpr(self.sf_n):
                off16 = (side * self.atoms + i) * (_SF_BYTES >> 4)
                _copy_sf_desc(tbase + _SFB_COL + 8 * atom_slot + 4 * side, slot_desc + Int64(off16))

    @cute.jit
    def _stage_fc2_desc(self, sf_zs_desc, sf_bs_desc, tbase, bar, slot, phase, seq, panel, strip: cutlass.Constexpr):
        self._wait_z_ready(bar, seq, panel, strip)
        bank = (strip & 1) * 4
        zs_strip = sf_zs_desc + Int64(strip * self.atoms * (_SF_BYTES >> 4))
        for i in cutlass.range_constexpr(self.atoms):
            _copy_sf_desc(tbase + _SFA_COL + 4 * (bank + i), zs_strip + Int64(i * (_SF_BYTES >> 4)))
        self._stage_b_desc(sf_bs_desc, tbase, bar, slot, phase, strip)

    @cute.jit
    def _compute(self, base, tbase, bar, meta, mask):
        if cutlass.const_expr(self.prebd_fc1_fc2):
            ad0 = Int64(((base >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
            ad1 = Int64((((base + _A_BYTES) >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
            bd_base = Int64((((base + self.b_base) >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
            if cutlass.const_expr(self.pre_sf_desc):
                sf_xs_desc = Int64((((base + self.xs_base) >> 4) & 0x3FFF)) | Int64(_SF_DESC)
                sf_zs_desc = sf_xs_desc + Int64((self.zs_base - self.xs_base) >> 4)
                sf_bs_desc = sf_xs_desc + Int64((self.bs_base - self.xs_base) >> 4)
            seq = Int32(0)
            expert, _, _ = self._read_item(bar, meta, seq)
            while expert >= 0:
                _wait(bar + self.p_ready, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()
                if cutlass.const_expr(self.pre_sf_desc):
                    for j in cutlass.range_constexpr(self.x_atoms):
                        _copy_sf_desc(tbase + _SFA_COL + 4 * j, sf_xs_desc + Int64(j * (_SF_BYTES >> 4)))
                else:
                    for j in cutlass.range_constexpr(self.x_atoms):
                        _copy_sf(tbase + _SFA_COL + 4 * j, base + self.xs_base + j * _SF_BYTES)
                s0 = Int32(0)
                ph = Int32(0)
                for panel in cutlass.range(self.fc1_steps, unroll=2):
                    s1 = s0 + 1
                    if cutlass.const_expr(self.pre_sf_desc):
                        self._stage_b_desc(sf_bs_desc, tbase, bar, s0, ph, 0)
                        self._stage_b_desc(sf_bs_desc, tbase, bar, s1, ph, 1)
                    else:
                        self._stage_b_sp(base, tbase, bar, s0, ph, 0)
                        self._stage_b_sp(base, tbase, bar, s1, ph, 1)
                    # Precompute B descriptors before acc_free wait so all 8 MMAs issue back-to-back.
                    if cutlass.const_expr(self.pre_bd_ring):
                        bd0 = bd_base + Int64(s0 * (self.b_bytes >> 4))
                        bd1 = bd0 + Int64(self.b_bytes >> 4)
                    else:
                        w0 = base + self.b_base + s0 * self.b_bytes
                        w1 = w0 + self.b_bytes
                        bd0 = Int64(((w0 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
                        bd1 = Int64(((w1 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
                    _wait(bar + self.acc_free, (panel & 1) ^ 1)
                    tcgen05_fence_after()
                    for k_step in cutlass.range_constexpr(4):
                        _tcgen05_gemm(
                            tbase,
                            ad0 + Int64(k_step * 2),
                            bd0 + Int64(k_step * 2),
                            tbase + _SFA_COL + 4 * k_step,
                            tbase + _SFB_COL + 8 * k_step,
                            k_step,
                            0,
                            self.n,
                            True,
                            False,
                        )
                    _done(bar + self.b_free + s0, Int32(self.sender_mask))
                    for k_step in cutlass.range_constexpr(4):
                        _tcgen05_gemm(
                            tbase,
                            ad1 + Int64(k_step * 2),
                            bd1 + Int64(k_step * 2),
                            tbase + _SFA_COL + 4 * (4 + k_step),
                            tbase + _SFB_COL + 8 * (4 + k_step),
                            4 + k_step,
                            0,
                            self.n,
                            True,
                            False,
                        )
                    _done(bar + self.b_free + s1, Int32(self.sender_mask))
                    _done(bar + self.acc_ready + (panel & 1), mask)
                    s0 += 2
                    if s0 == 6:
                        s0 = Int32(0)
                        ph = ph ^ 1
                _done(bar + self.p_free, mask)
                # FC2 starts at strip 32 -> slot = 32 % 6 = 2, phase = (32 // 6) & 1 = 1.
                sl_p = Int32(self.b1 % 6)
                ph_p = Int32((self.b1 // 6) & 1)
                for panel in cutlass.range(self.fc2_steps, unroll=1):
                    sl0, ph0 = sl_p, ph_p
                    sl1 = sl0 + 1
                    ph1 = ph0
                    if sl1 == 6:
                        sl1 = Int32(0)
                        ph1 = ph0 ^ 1
                    if cutlass.const_expr(self.pre_sf_desc):
                        self._stage_fc2_desc(sf_zs_desc, sf_bs_desc, tbase, bar, sl0, ph0, seq, panel, 0)
                        self._stage_fc2_desc(sf_zs_desc, sf_bs_desc, tbase, bar, sl1, ph1, seq, panel, 1)
                    else:
                        self._stage_fc2_strip_sp(base, tbase, bar, sl0, ph0, seq, panel, 0)
                        self._stage_fc2_strip_sp(base, tbase, bar, sl1, ph1, seq, panel, 1)
                    if cutlass.const_expr(self.pre_bd_ring):
                        bd_pre0 = bd_base + Int64(sl0 * (self.b_bytes >> 4))
                        bd_pre1 = bd_base + Int64(sl1 * (self.b_bytes >> 4))
                    else:
                        w0 = base + self.b_base + sl0 * self.b_bytes
                        w1 = base + self.b_base + sl1 * self.b_bytes
                        bd_pre0 = Int64(((w0 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
                        bd_pre1 = Int64(((w1 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
                    _wait(bar + self.acc_free, (panel & 1) ^ 1)
                    tcgen05_fence_after()
                    sl_cur = sl0
                    ph_cur = ph0
                    for strip in cutlass.range_constexpr(self.zt):
                        bank = (strip & 1) * 4
                        if cutlass.const_expr(strip >= 2):
                            if cutlass.const_expr(self.pre_sf_desc):
                                self._stage_fc2_desc(
                                    sf_zs_desc, sf_bs_desc, tbase, bar, sl_cur, ph_cur, seq, panel, strip
                                )
                            else:
                                self._stage_fc2_strip_sp(base, tbase, bar, sl_cur, ph_cur, seq, panel, strip)
                            if cutlass.const_expr(self.pre_bd_ring):
                                bd_c = bd_base + Int64(sl_cur * (self.b_bytes >> 4))
                            else:
                                w_c = base + self.b_base + sl_cur * self.b_bytes
                                bd_c = Int64(((w_c >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
                        elif cutlass.const_expr(strip == 0):
                            bd_c = bd_pre0
                        else:
                            bd_c = bd_pre1
                        for k_step in cutlass.range_constexpr(4):
                            j = strip * 4 + k_step
                            sa = tbase + _SFA_COL + 4 * (bank + k_step)
                            sb = tbase + _SFB_COL + 8 * (bank + k_step)
                            if cutlass.const_expr(strip < self.z_tmem):
                                ad_tm = tbase + self.z_tmem_col + strip * 32 + k_step * 8
                                _tcgen05_gemm(tbase, ad_tm, bd_c + Int64(k_step * 2), sa, sb, j, 0, self.n, True, False, ts=True)
                            else:
                                lo = base + self.z_base + (strip - self.z_tmem) * _A_BYTES
                                ad = Int64(((lo >> 4) & 0x3FFF) + k_step * 2) | Int64(_SW128_DESC)
                                _tcgen05_gemm(tbase, ad, bd_c + Int64(k_step * 2), sa, sb, j, 0, self.n, True, False)
                        _done(bar + self.b_free + sl_cur, Int32(self.sender_mask))
                        sl_cur += 1
                        if sl_cur == 6:
                            sl_cur = Int32(0)
                            ph_cur = ph_cur ^ 1
                    _done(bar + self.acc_ready + (panel & 1), mask)
                    sl_p = sl_cur
                    ph_p = ph_cur
                _done(bar + self.z_free, mask)
                seq += 1
                expert, _, _ = self._read_item(bar, meta, seq)
            return
        seq = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            _wait(bar + self.p_ready, seq & 1)
            _acquire_smem()
            tcgen05_fence_after()
            pos = seq * self.strips
            step = seq * self.steps
            for j in cutlass.range_constexpr(self.x_atoms):
                _copy_sf(tbase + _SFA_COL + 4 * j, base + self.xs_base + j * _SF_BYTES)
            for panel in cutlass.range(self.fc1_steps, unroll=2):
                start = pos + panel * self.xt
                if cutlass.const_expr(self.early_sfb_strips >= 1):
                    self._stage_b(base, tbase, bar, start, 0)
                if cutlass.const_expr(self.early_sfb_strips >= 2):
                    self._stage_b(base, tbase, bar, start + 1, 1)
                if cutlass.const_expr(self.const_par):
                    _wait(bar + self.acc_free, (panel & 1) ^ 1)
                else:
                    turn = step + panel
                    _wait(bar + self.acc_free, (turn & 1) ^ 1)
                tcgen05_fence_after()
                for j in cutlass.range_constexpr(8):
                    left = j // 4
                    k_step = j % 4
                    if cutlass.const_expr(k_step == 0 and left >= self.early_sfb_strips):
                        self._stage_b(base, tbase, bar, start + left, left)
                    w = base + self.b_base + ((start + left) % self.b_ring) * self.b_bytes
                    bd = Int64(((w >> 4) & 0x3FFF) + k_step * 2) | Int64(_SW128_DESC)
                    lo = base + left * _A_BYTES
                    ad = Int64(((lo >> 4) & 0x3FFF) + k_step * 2) | Int64(_SW128_DESC)
                    sa = tbase + _SFA_COL + 4 * j
                    sb = tbase + _SFB_COL + 8 * ((left & 1) * 4 + k_step)
                    _tcgen05_gemm(tbase, ad, bd, sa, sb, j, 0, self.n, True, False)
                    if cutlass.const_expr(k_step == 3):
                        _done(bar + self.b_free + (start + left) % self.b_ring, Int32(self.sender_mask))
                if cutlass.const_expr(self.const_par):
                    _done(bar + self.acc_ready + (panel & 1), mask)
                else:
                    _done(bar + self.acc_ready + ((step + panel) & 1), mask)
            _done(bar + self.p_free, mask)
            for panel in cutlass.range(self.fc2_steps, unroll=1):
                start = pos + self.b1 + panel * self.zt
                for st_pre in cutlass.range_constexpr(self.early_sfb_strips):
                    self._stage_fc2_strip(base, tbase, bar, start, seq, panel, st_pre)
                if cutlass.const_expr(self.const_par):
                    _wait(bar + self.acc_free, (panel & 1) ^ 1)
                else:
                    turn = step + self.fc1_steps + panel
                    _wait(bar + self.acc_free, (turn & 1) ^ 1)
                tcgen05_fence_after()
                for j in cutlass.range_constexpr(32):
                    strip = j // 4
                    k_step = j % 4
                    bank = (strip & 1) * 4
                    if cutlass.const_expr(
                        k_step == 0 and (not self.fc2_pipe_sfb) and strip >= self.early_sfb_strips
                    ):
                        self._stage_fc2_strip(base, tbase, bar, start, seq, panel, strip)
                    w = base + self.b_base + ((start + strip) % self.b_ring) * self.b_bytes
                    bd = Int64(((w >> 4) & 0x3FFF) + k_step * 2) | Int64(_SW128_DESC)
                    sa = tbase + _SFA_COL + 4 * (bank + k_step)
                    sb = tbase + _SFB_COL + 8 * (bank + k_step)
                    if cutlass.const_expr(strip < self.z_tmem):
                        ad_tm = tbase + self.z_tmem_col + strip * 32 + k_step * 8
                        _tcgen05_gemm(tbase, ad_tm, bd, sa, sb, j, 0, self.n, True, False, ts=True)
                    else:
                        lo = base + self.z_base + (strip - self.z_tmem) * _A_BYTES
                        ad = Int64(((lo >> 4) & 0x3FFF) + k_step * 2) | Int64(_SW128_DESC)
                        _tcgen05_gemm(tbase, ad, bd, sa, sb, j, 0, self.n, True, False)
                    if cutlass.const_expr(k_step == 3):
                        _done(bar + self.b_free + (start + strip) % self.b_ring, Int32(self.sender_mask))
                        if cutlass.const_expr(self.fc2_pipe_sfb and strip + 2 < self.zt):
                            self._stage_fc2_strip(base, tbase, bar, start, seq, panel, strip + 2)
                if cutlass.const_expr(self.const_par):
                    _done(bar + self.acc_ready + (panel & 1), mask)
                else:
                    _done(bar + self.acc_ready + ((step + self.fc1_steps + panel) & 1), mask)
            _done(bar + self.z_free, mask)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _epilogue(self, mGain, mOut, base, tbase, bar, meta, warp, lane):
        gain = mGain[0].to(Float32)
        restore = mGain[1].to(Float32)
        prob = restore * Float32(2.0**-15)
        wg = warp // 4
        row0 = (warp % 4) * 32
        row = row0 + lane
        word = (row & 31) * 4 + (row >> 5)
        free_addr = _bar_address(bar + self.acc_free, Int32(0))
        tm = tbase + (row0 << 16) + wg * 64
        scale_base = base + self.zs_base + word * 4 + (wg & 1) * 2 + (wg >> 1) * _SF_BYTES
        tm_z_even = tbase + (row0 << 16) + self.z_tmem_col + wg * 4
        tm_z_odd = tm_z_even + 16
        sm_z_even = base + self.z_base + row * 128 + (wg ^ (row & 7)) * 16
        sm_z_odd = base + self.z_base + row * 128 + ((wg + 4) ^ (row & 7)) * 16
        first_row = row0 + (lane & 15)
        col0 = wg * 64 + (lane >> 4) * 16
        out_base = mOut.iterator.toint()
        if cutlass.const_expr(self.int8_out):
            out_sf_base = (
                out_base + (Int64(cute.size(mOut)) // Int64(INT8_OUT_ROW_BYTES)) * Int64(self.dim)
            )

        seq = Int32(0)
        expert, first, valid = self._read_item(bar, meta, seq)
        while expert >= 0:
            step = seq * self.steps
            if cutlass.const_expr(self.strict_z_acquire):
                _cluster_acquire(bar + self.z_free, (seq & 1) ^ 1)
            else:
                _wait(bar + self.z_free, (seq & 1) ^ 1)
                _acquire_smem()
            if cutlass.const_expr(self.static_pair_epilogue):
                # Static TMEM loop (tiles 0..z_tmem-1): paired even+odd panels, zero runtime branches.
                for tile in cutlass.range(self.z_tmem, unroll=1):
                    if cutlass.const_expr(self.const_par):
                        phase = (seq ^ tile) & 1
                        _wait(bar + self.acc_ready, phase)
                    else:
                        tick0 = step + tile * 2
                        _wait(bar + self.acc_ready + (tick0 & 1), (tick0 >> 1) & 1)
                    tcgen05_fence_after()
                    sc0 = scale_base + tile * (4 * _SF_BYTES)
                    _swiglu_oai_x64_tanh(
                        tm,
                        tm_z_even + tile * 32,
                        sc0,
                        gain,
                        restore,
                        free_addr,
                        xorsign=self.xorsign,
                        schedule=self.schedule,
                        static_z_in_tmem=True,
                        fast_e4m3=self.fast_e4m3,
                    )
                    if cutlass.const_expr(self.const_par):
                        _wait(bar + self.acc_ready + 1, phase)
                    else:
                        tick1 = tick0 + 1
                        _wait(bar + self.acc_ready + (tick1 & 1), (tick1 >> 1) & 1)
                    tcgen05_fence_after()
                    _swiglu_oai_x64_tanh(
                        tm,
                        tm_z_odd + tile * 32,
                        sc0 + 2 * _SF_BYTES,
                        gain,
                        restore,
                        free_addr,
                        xorsign=self.xorsign,
                        schedule=self.schedule,
                        static_z_in_tmem=True,
                        fast_e4m3=self.fast_e4m3,
                    )
                    if cutlass.const_expr(not self.two_z_bars):
                        _release_smem()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            _notify(bar + self.z_ready + tile, Int32(0))
                # Static SMEM loop (tiles z_tmem..zt-1): paired even+odd panels, zero runtime branches.
                for tile_off in cutlass.range(self.z_smem_strips, unroll=1):
                    tile = self.z_tmem + tile_off
                    if cutlass.const_expr(self.const_par):
                        phase = (seq ^ tile) & 1
                        _wait(bar + self.acc_ready, phase)
                    else:
                        tick0 = step + tile * 2
                        _wait(bar + self.acc_ready + (tick0 & 1), (tick0 >> 1) & 1)
                    tcgen05_fence_after()
                    sc0 = scale_base + tile * (4 * _SF_BYTES)
                    _swiglu_oai_x64_tanh(
                        tm,
                        sm_z_even + tile_off * _A_BYTES,
                        sc0,
                        gain,
                        restore,
                        free_addr,
                        xorsign=self.xorsign,
                        schedule=self.schedule,
                        static_z_in_tmem=False,
                        fast_e4m3=self.fast_e4m3,
                    )
                    if cutlass.const_expr(self.const_par):
                        _wait(bar + self.acc_ready + 1, phase)
                    else:
                        tick1 = tick0 + 1
                        _wait(bar + self.acc_ready + (tick1 & 1), (tick1 >> 1) & 1)
                    tcgen05_fence_after()
                    _swiglu_oai_x64_tanh(
                        tm,
                        sm_z_odd + tile_off * _A_BYTES,
                        sc0 + 2 * _SF_BYTES,
                        gain,
                        restore,
                        free_addr,
                        xorsign=self.xorsign,
                        schedule=self.schedule,
                        static_z_in_tmem=False,
                        fast_e4m3=self.fast_e4m3,
                    )
                    if cutlass.const_expr(self.two_z_bars):
                        if tile_off == self.z_smem_strips - 2:  # tile == 6 publishes strips 0..6 for FC2 overlap
                            _release_smem()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _notify(bar + self.z_ready, Int32(0))
                        elif tile_off == self.z_smem_strips - 1:  # tile == 7 publishes final strip 7
                            _release_smem()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _notify(bar + self.z_ready + 1, Int32(0))
                    else:
                        _release_smem()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            _notify(bar + self.z_ready + tile, Int32(0))
            else:
                for i in cutlass.range(self.fc1_steps, unroll=1):
                    tick = step + i
                    _wait(bar + self.acc_ready + (tick & 1), (tick >> 1) & 1)
                    tcgen05_fence_after()
                    g = i * 4 + wg
                    tile = i >> 1
                    chunk = g & 7
                    byte = g * 2
                    scale = base + self.zs_base + (byte >> 2) * _SF_BYTES + word * 4 + (byte & 3)
                    is_tm = Int32(tile < self.z_tmem)
                    sm_addr = (
                        base
                        + self.z_base
                        + (tile - self.z_tmem) * _A_BYTES
                        + row * 128
                        + (chunk ^ (row & 7)) * 16
                    )
                    tm_dst = tbase + (row0 << 16) + self.z_tmem_col + tile * 32 + chunk * 4
                    dst_addr = sm_addr + is_tm * (tm_dst - sm_addr)
                    _swiglu_oai_x64_tanh(
                        tm,
                        dst_addr,
                        scale,
                        gain,
                        restore,
                        free_addr,
                        is_tm,
                        xorsign=self.xorsign,
                        schedule=self.schedule,
                        fast_e4m3=self.fast_e4m3,
                    )
                    if (i & 1) != 0:
                        _release_smem()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            _notify(bar + self.z_ready + tile, Int32(0))
            if cutlass.const_expr(self.unroll_fc2_prefetch):
                # Statically unrolled FC2 panels + seq+1 metadata prefetch during panel 1 MMA wait:
                # normal meta[seq+1] is published before _load_x(seq+1)'s p_free wait, and the
                # terminal -1 exit sentinel is published immediately after FC1 p_free fires.
                _wait(bar + self.acc_ready, seq & 1)
                tcgen05_fence_after()
                v0 = _read_16rows(tm)
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free, Int32(0))
                if row0 < valid:
                    if cutlass.const_expr(self.int8_out):
                        r_idx = Int64(first + first_row)
                        write_pair_oai_int8_b64_bf16(
                            v0,
                            prob,
                            out_base + r_idx * self.dim + col0,
                            out_sf_base + r_idx * 16 + wg * 2,
                            valid - first_row,
                            self.dim,
                            lane,
                        )
                    else:
                        out0 = out_base + (Int64(first + first_row) * self.dim + col0) * 2
                        if cutlass.const_expr(self.fc2_stream):
                            _write_pair_oai_streamed(v0, prob, out0, valid - first_row, self.dim)
                        else:
                            _write_pair_oai(v0, prob, out0, valid - first_row, self.dim)
                n_exp, n_first, n_valid = self._read_item(bar, meta, seq + 1)
                _wait(bar + self.acc_ready + 1, seq & 1)
                tcgen05_fence_after()
                v1 = _read_16rows(tm)
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free, Int32(0))
                if row0 < valid:
                    if cutlass.const_expr(self.int8_out):
                        r_idx = Int64(first + first_row)
                        write_pair_oai_int8_b64_bf16(
                            v1,
                            prob,
                            out_base + r_idx * self.dim + (self.n + col0),
                            out_sf_base + r_idx * 16 + (4 + wg) * 2,
                            valid - first_row,
                            self.dim,
                            lane,
                        )
                    else:
                        out1 = out_base + (Int64(first + first_row) * self.dim + (self.n + col0)) * 2
                        if cutlass.const_expr(self.fc2_stream):
                            _write_pair_oai_streamed(v1, prob, out1, valid - first_row, self.dim)
                        else:
                            _write_pair_oai(v1, prob, out1, valid - first_row, self.dim)
                seq += 1
                expert, first, valid = n_exp, n_first, n_valid
            else:
                for i in cutlass.range(self.fc2_steps, unroll=1):
                    if cutlass.const_expr(self.const_par):
                        _wait(bar + self.acc_ready + i, seq & 1)
                    else:
                        tick = step + self.fc1_steps + i
                        _wait(bar + self.acc_ready + (tick & 1), (tick >> 1) & 1)
                    tcgen05_fence_after()
                    v = _read_16rows(tm)
                    tcgen05_fence_before()
                    with cute.arch.elect_one():
                        _notify(bar + self.acc_free, Int32(0))
                    if row0 < valid:
                        col = i * self.n + col0
                        if cutlass.const_expr(self.int8_out):
                            r_idx = Int64(first + first_row)
                            write_pair_oai_int8_b64_bf16(
                                v,
                                prob,
                                out_base + r_idx * self.dim + col,
                                out_sf_base + r_idx * 16 + (i * 4 + wg) * 2,
                                valid - first_row,
                                self.dim,
                                lane,
                            )
                        else:
                            out = out_base + (Int64(first + first_row) * self.dim + col) * 2
                            if cutlass.const_expr(self.fc2_stream):
                                _write_pair_oai_streamed(v, prob, out, valid - first_row, self.dim)
                            else:
                                _write_pair_oai(v, prob, out, valid - first_row, self.dim)
                seq += 1
                expert, first, valid = self._read_item(bar, meta, seq)
        if seq > 0:
            _wait(bar + self.z_free, (seq - 1) & 1)
