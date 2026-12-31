# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM103 native K=96 NVFP4 grouped expert kernel with tanh SwiGLU-OAI (256x256x96, block16).

Evaluates SM103 (`sm_103a`) native K=96 NVFP4 MMA (`tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16`,
`idesc` bit 31 = 1, `SFA_ID`/`SFB_ID` in `{0, 2}`, absolute SMEM leading-dimension descriptor bit 52 = 1)
against K=64 on the NVFP4 tanh SwiGLU-OAI track (`D=512, I=2048, oai=True`, cluster=2).

Key design properties:
- Zero-repack, zero-extra-TMA K=512 (FC1) and K=2048 (FC2) tail handling:
  All 16 E2M1 bit patterns are finite (no Inf/NaN), so setting the single tail padding scale atom
  (`atom 8` for FC1 elements 512..575, `atom 32` for FC2 elements 2048..2111) to `0x00` (+0.0) in
  both SFA and SFB with `hi = lo` on the final K=96 SMEM descriptor keeps `pack_grouped_n256`
  100% byte-identical (`32 + 16 = 48` weight strips, 0 extra HBM traffic).
- Clean FC2 TMEM/SMEM boundary (`lcm(48B, 128B) = 384B = 3 strips`):
  Zero mixed-shape MMA transitions (100% PTX ISA §9.7.18.6.2 compliant) and zero cross-TMEM/SMEM
  MMA boundary crossings via `z_tmem=6` (`6/8` strips = `16` exact K96 MMAs in TMEM, `2/8` strips = `6`
  K96 MMAs in SMEM, `stages=7` in `224.5 KiB <= 225 KiB`) or `z_tmem=3` (`3/8` strips = `8` K96 MMAs).
- Zero-spill (`REG <= 96, STACK = 0, STL = 0, LDL = 0`) streaming 2-strip FC2 ring, pinned 9-atom FC1 SFA,
  16B-aligned `meta_v4` (`LDS.128`) queue, statically unrolled FC2 epilogue with `seq+1` metadata prefetch,
  precomputed wide ring descriptors, and staggered `tanh.approx.f32` (`0x37d9db23`) SwiGLU-OAI.
"""

import cutlass  # noqa: I001 - Keep CuTe before CUDA bindings.
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import dsl_user_op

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
    _cluster_acquire,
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
from ._combine import (
    INT8_OUT_ROW_BYTES,
    read_16rows_maxabs_sm103,
    write_pair_oai_int8_b64_bf16,
    write_pair_oai_int8_b64_bf16_sm103,
)
from ._primitives import (
    _ld_shared_v4_s32,
    _swiglu_oai_x64_fast,
    _write_pair_oai_streamed,
    pack_grouped_n256,
)
from ._primitives import (
    _A_BYTES,
    _DEFAULT_PAYLOAD,
    _EVICT_FIRST,
    _EVICT_LAST,
    _K_BYTES,
    _M,
    _META_SLOTS,
    _SF_BYTES,
    _SW128_DESC,
    _tcgen05_gemm,
    _read_16rows,
)

# SM103 K=96 SMEM descriptor base: 128B swizzle + bit 52 (leading-dimension absolute byte address mode).
_SW128_WIDE_DESC = _SW128_DESC | (1 << 52)
_SF_DESC_FLAGS = (1 << 46) | (8 << 32)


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
def _spin_then_cluster_acquire(bar, phase):
    """Spin with relaxed cluster wait (zero CCTL.IVALL in retry loop), then issue 1x acquire.cluster."""
    _asm(
        "{ .reg .pred done; "
        "L_rel: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 done, [$0], $1; "
        "@!done bra L_rel; "
        "L_acq: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [$0], $1; "
        "@!done bra L_acq; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@dsl_user_op
def _load_8words_ef(address, *, loc=None, ip=None):
    """Single 256-bit streaming global load with L1::no_allocate.L2::evict_first (32B-aligned mXS row)."""
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T

    ty = T.i32()
    regs = ", ".join("$" + str(i) for i in range(8))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [address.ir_value(loc=loc, ip=ip)],
        f"ld.global.L1::no_allocate.L2::evict_first.v8.b32 {{{regs}}}, [$8];",
        "=r," * 8 + "l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(8))


@cute.jit
def _copy_sf_desc(dst, desc):
    """Issue 2-CTA scale-factor copy into TMEM using a precomputed 14-bit SMEM descriptor."""
    _asm("tcgen05.cp.cta_group::2.32x128b.warpx4 [$0], $1;", "r,l", dst, desc)


def _build_k96_groups(k_elems: int):
    """Precompute exact 2-MMA (3-atom) K=96 schedule with minimal 2-strip sliding window."""
    stride = 48
    k_bytes = k_elems // 2
    n_strips = k_bytes // 128
    span = ((k_bytes + stride - 1) // stride) * stride
    n_mmas = span // stride
    assert n_mmas % 2 == 0
    groups = []
    staged = -1
    for g in range(n_mmas // 2):
        j0 = 2 * g
        j1 = j0 + 1
        off0 = j0 * stride
        off1 = j1 * stride
        stop0 = off0 + stride
        stop1 = off1 + stride
        left0 = off0 // 128
        right0 = (stop0 - 1) // 128
        left1 = off1 // 128
        right1 = (stop1 - 1) // 128
        a0 = (off0 * 2) // 64
        assert (off0 * 2 // 16) % 4 == 0
        assert (off1 * 2 // 16) % 4 == 2
        assert (off1 * 2) // 64 == a0 + 1
        a1 = a0 + 1
        a2 = a0 + 2
        need_max = min(right1, n_strips - 1)
        new_strips = tuple(range(staged + 1, need_max + 1))
        staged = max(staged, need_max)
        retire0 = left0 if (stop0 // 128 > left0 or stop0 == span) else -1
        retire1 = left1 if (stop1 // 128 > left1 or stop1 == span) else -1
        groups.append(
            (
                g,
                j0,
                j1,
                a0,
                a1,
                a2,
                left0,
                right0,
                (off0 % 128) // 16,
                left1,
                right1,
                (off1 % 128) // 16,
                new_strips,
                retire0,
                retire1,
            )
        )
    return tuple(groups)


_FC1_K96_GROUPS = _build_k96_groups(512)
_FC2_K96_GROUPS = _build_k96_groups(2048)


@dsl_user_op
def _swiglu_oai_x64_tanh(
    tm_addr,
    data,
    scale,
    gain,
    restore,
    release,
    *,
    static_z_in_tmem: bool = True,
    fast_e4m3: bool = True,
    ring1: bool = True,
    defer_tmem_st_wait: bool = False,
    floor_fold: bool = True,
    loc=None,
    ip=None,
):
    """x64 TMEM load + cross-block sliding-window tanh.approx.f32 OAI SwiGLU + NVFP4 block-16 quant.

    Computes sigmoid(1.702 * g) = 0.5 * tanh(0.851 * g) + 0.5 using packed fma.rn.f32x2.
    After gain restoration g is in 2^15 units, so the tanh slope is 0.851 / 32768 = 0x37d9db23.
    Caller contract: mGain holds reciprocal pair [gain, 1.0 / gain] (with gain == 1 <=> restore == 1).
    """
    code = [
        "{ .reg .f32 g<32>, u<32>, h<16>, peak<16>, fac, inv, aa, ab, ta, tb;",
        ".reg .b32 bits, p<4>, sf<2>;",
        ".reg .b64 pair, factor, gx2, ux2, ax2, px2, c_slope, c_half, c_bias, c_rest, c_gain;",
        ".reg .b16 halfw; .reg .b8 nibble<4>; .reg .pred is_unit;",
        "setp.eq.f32 is_unit, $4, 0f3f800000;",
        "mov.b64 c_slope, 0x37d9db2337d9db23;",
        "mov.b64 c_half,  0x3f0000003f000000;",
        "mov.b64 c_bias,  0x4700000047000000;",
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

    def kickoff_pair(ni, nj):
        return (
            f"min.f32 g{ni}, g{ni}, 0f48600000; min.f32 g{nj}, g{nj}, 0f48600000;"
            f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
            f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;"
            f" min.xorsign.abs.f32 u{ni}, u{ni}, 0f48600000; min.xorsign.abs.f32 u{nj}, u{nj}, 0f48600000;"
        )

    def start_tanh(ni, nj):
        return (
            f"min.f32 g{ni}, g{ni}, 0f48600000; min.f32 g{nj}, g{nj}, 0f48600000;"
            f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
            f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;"
            f" min.xorsign.abs.f32 u{ni}, u{ni}, 0f48600000; min.xorsign.abs.f32 u{nj}, u{nj}, 0f48600000;"
            f" mov.b64 ux2, {{u{ni},u{nj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{u{ni},u{nj}}}, ux2;"
        )

    def finish_pair(gi, gj, ui, uj, hi, hj):
        return (
            f"mov.b64 ax2, {{ta,tb}}; fma.rn.f32x2 px2, ax2, c_half, c_half;"
            f" mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 px2, gx2, px2;"
            f" mov.b64 ux2, {{{ui},{uj}}}; mul.rn.f32x2 pair, px2, ux2; mov.b64 {{{hi},{hj}}}, pair;"
        )

    def _tree_max_opt(regs):
        ops = []
        cur = list(regs)
        while len(cur) > 1:
            nxt = []
            for idx in range(0, len(cur), 3):
                grp = cur[idx : idx + 3]
                if len(grp) == 1:
                    nxt.extend(grp)
                    continue
                if len(grp) == 2:
                    pad = "0f4a400000" if (floor_fold and len(cur) == 2) else "0f00000000"
                    grp.append(pad)
                dst = f"peak{len(ops)}"
                ops.append(f"max.abs.f32 {dst}, " + ", ".join(grp) + ";")
                nxt.append(dst)
            cur = nxt
        return ops, cur[0]

    def scale_and_inv(blk_id, peak_reg):
        if fast_e4m3:
            ops = [f"mul.rn.f32 fac, {peak_reg}, 0f31aaaaab;"]
            if not floor_fold:
                ops.append("max.f32 fac, fac, 0f3c800000;")
            ops.extend(
                [
                    "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
                    f"cvt.u32.u16 sf{blk_id}, halfw;",
                    f"shl.b32 bits, sf{blk_id}, 20; add.u32 bits, bits, 0x48800000; mov.b32 fac, bits;",
                    "rcp.approx.ftz.f32 inv, fac;",
                    "mov.b64 factor, {inv,inv};",
                ]
            )
            return ops
        ops = [f"mul.rn.f32 fac, {peak_reg}, 0f31aaaaab;"]
        if not floor_fold:
            ops.append("max.f32 fac, fac, 0f3c800000;")
        ops.extend(
            [
                "min.f32 fac, fac, 0f43e00000;",
                "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
                f"cvt.u32.u16 sf{blk_id}, halfw;",
                "cvt.rn.f16x2.e4m3x2 bits, halfw; mov.b32 {halfw,_}, bits;",
                "cvt.f32.f16 fac, halfw; rcp.approx.ftz.f32 inv, fac;",
                "mul.rn.f32 inv, inv, 0f33000000;",
                "mov.b64 factor, {inv,inv};",
            ]
        )
        return ops

    if ring1:
        code.append(start_tanh(0, 1))
        for p in range(8):
            i = 2 * p
            code.append(finish_pair(f"g{i}", f"g{i + 1}", f"u{i}", f"u{i + 1}", f"h{i}", f"h{i + 1}"))
            ni = i + 2 if p + 1 < 8 else 16
            code.append(start_tanh(ni, ni + 1))

        code.append("@is_unit bra.uni L_swq_0;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
            )
        code.append("L_swq_0:")
        ops0, peak0 = _tree_max_opt([f"h{i}" for i in range(16)])
        code.extend(ops0)
        code.extend(scale_and_inv(0, peak0))

        for p in range(8):
            i = 2 * p
            code.append(
                f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{p % 4}, h{i + 1}, h{i};"
            )
            if p == 3:
                code.append("mov.b32 p0, {nibble0,nibble1,nibble2,nibble3};")
            elif p == 7:
                code.append("mov.b32 p1, {nibble0,nibble1,nibble2,nibble3};")
            code.append(finish_pair(f"g{16 + i}", f"g{17 + i}", f"u{16 + i}", f"u{17 + i}", f"h{i}", f"h{i + 1}"))
            if p + 1 < 8:
                code.append(start_tanh(16 + i + 2, 16 + i + 3))
    else:
        code.append(kickoff_pair(0, 1))
        for p in range(8):
            i = 2 * p
            gi, gj, ui, uj = f"g{i}", f"g{i + 1}", f"u{i}", f"u{i + 1}"
            code.append(
                f"mov.b64 ax2, {{ta,tb}}; fma.rn.f32x2 px2, ax2, c_half, c_half;"
                f" mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 px2, gx2, px2;"
                f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias;"
            )
            if p + 1 < 8:
                code.append(kickoff_pair(i + 2, i + 3))
            else:
                code.append(kickoff_pair(16, 17))
            code.append(f"mul.rn.f32x2 pair, px2, ux2; mov.b64 {{h{i},h{i + 1}}}, pair;")

        code.append("@is_unit bra.uni L_swq_0;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
            )
        code.append("L_swq_0:")
        ops0, peak0 = _tree_max_opt([f"h{i}" for i in range(16)])
        code.extend(ops0)
        code.extend(scale_and_inv(0, peak0))

        for p in range(8):
            i = 2 * p
            gi, gj = f"g{16 + i}", f"g{17 + i}"
            ui, uj = f"u{16 + i}", f"u{17 + i}"
            code.append(
                f"mov.b64 ax2, {{ta,tb}}; fma.rn.f32x2 px2, ax2, c_half, c_half;"
                f" mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{p % 4}, h{i + 1}, h{i};"
            )
            if p == 3:
                code.append("mov.b32 p0, {nibble0,nibble1,nibble2,nibble3};")
            elif p == 7:
                code.append("mov.b32 p1, {nibble0,nibble1,nibble2,nibble3};")
            code.append(
                f"mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 px2, gx2, px2;"
                f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias;"
            )
            if p + 1 < 8:
                code.append(kickoff_pair(16 + i + 2, 16 + i + 3))
            code.append(f"mul.rn.f32x2 pair, px2, ux2; mov.b64 {{h{i},h{i + 1}}}, pair;")

    code.append("@is_unit bra.uni L_swq_1;")
    for i in range(0, 16, 2):
        code.append(
            f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
        )
    code.append("L_swq_1:")
    ops1, peak1 = _tree_max_opt([f"h{i}" for i in range(16)])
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
    if static_z_in_tmem:
        code.append("tcgen05.st.sync.aligned.32x32b.x4.b32 [$0], {p0,p1,p2,p3};")
        if not defer_tmem_st_wait:
            code.append("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;")
        code.append("}")
    else:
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


class GroupedNvfp4K96Tanh:
    """SM103 native K=96 NVFP4 grouped expert kernel (`D=512, I=2048, N=256, oai=True, tanh`)."""

    def __init__(
        self,
        dim: int = 512,
        inter_dim: int = 2048,
        *,
        k96_fc1: bool = True,
        k96_fc2: bool = True,
        use_tanh: bool = True,
        z_tmem: int | None = None,
        stages: int | None = None,
        fc1_pinned_sfa: bool | None = None,
        explicit_zero_tail: bool = False,
        fast_e4m3: bool = True,
        two_z_bars: bool = True,
        meta_v4: bool = True,
        unroll_fc2_prefetch: bool = True,
        pre_bd_ring: bool = True,
        sf_desc_opt: bool = True,
        drop_zfree: bool = True,
        fc2_hoist: bool = True,
        borrow_fc1_sfb2: bool = True,
        fc2_sfa2_p1: bool = True,
        unroll_zsmem: bool = True,
        ring1_tanh: bool = True,
        xs_evict_first: bool = True,
        out_int8: bool = False,
        defer_tmem_st_wait: bool = True,
        floor_fold: bool = True,
        use_ldred_int8: bool = True,
    ):
        if (dim, inter_dim) != (512, 2048):
            raise ValueError("GroupedNvfp4K96Tanh requires D=512, I=2048")
        if not isinstance(out_int8, bool):
            raise ValueError("out_int8 must be a bool")
        if not isinstance(defer_tmem_st_wait, bool):
            raise ValueError("defer_tmem_st_wait must be a bool")
        if not isinstance(floor_fold, bool):
            raise ValueError("floor_fold must be a bool")
        if not isinstance(use_ldred_int8, bool):
            raise ValueError("use_ldred_int8 must be a bool")
        if z_tmem is None:
            z_tmem = 6 if k96_fc2 else 5
        if k96_fc2:
            if z_tmem not in (3, 6):
                raise ValueError(
                    f"k96_fc2=True requires z_tmem in (3, 6) for clean 3-strip boundary, got {z_tmem}"
                )
        else:
            if z_tmem not in (3, 5):
                raise ValueError(f"k96_fc2=False requires z_tmem in (3, 5), got {z_tmem}")
        if stages is None:
            stages = 7 if (z_tmem == 6 and not explicit_zero_tail) else (6 if z_tmem in (5, 6) else 4)
        if stages < 2 or stages > 7:
            raise ValueError(f"Expected stages in 2..7, got {stages}")
        if fc1_pinned_sfa is None:
            fc1_pinned_sfa = True

        self.dim = dim
        self.inter_dim = inter_dim
        self.k96_fc1 = k96_fc1
        self.k96_fc2 = k96_fc2
        self.use_tanh = use_tanh
        self.z_tmem = z_tmem
        self.stages = stages
        self.b_ring = stages
        self.explicit_zero_tail = explicit_zero_tail
        self.fast_e4m3 = fast_e4m3
        self.two_z_bars = two_z_bars
        self.meta_v4 = meta_v4
        self.unroll_fc2_prefetch = unroll_fc2_prefetch
        self.pre_bd_ring = pre_bd_ring
        self.sf_desc_opt = sf_desc_opt
        self.drop_zfree = drop_zfree and unroll_fc2_prefetch
        self.fc2_hoist = fc2_hoist and k96_fc2
        self.borrow_fc1_sfb2 = (
            borrow_fc1_sfb2 and k96_fc1 and z_tmem == 6 and fc1_pinned_sfa and not explicit_zero_tail
        )
        self.fc2_sfa2_p1 = fc2_sfa2_p1 and k96_fc2 and z_tmem == 6
        self.unroll_zsmem = unroll_zsmem and two_z_bars and (8 - z_tmem == 2)
        self.ring1_tanh = ring1_tanh and use_tanh
        self.xs_evict_first = xs_evict_first
        self.out_int8 = out_int8
        # Defer per-panel TMEM tcgen05.wait::st ONLY when two_z_bars=True and z_tmem==6:
        # all 12 Z_tmem panels target disjoint columns [320..511] and nothing consumes Z_tmem
        # until z_ready[0] fires after tile 6 (Z6), where a single wait::st + fence drains all 12.
        self.defer_tmem_st_wait = defer_tmem_st_wait and two_z_bars and (z_tmem == 6) and use_tanh
        self.floor_fold = floor_fold
        self.use_ldred_int8 = out_int8 and use_ldred_int8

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
        self.z_smem_strips = self.zt - self.z_tmem
        self.x_atoms = 8
        self.b1 = self.fc1_steps * self.xt  # 32
        self.b2 = self.fc2_steps * self.zt  # 16
        self.strips = self.b1 + self.b2  # 48
        self.b_bytes = self.half * _K_BYTES  # 16 KiB
        self.bs_bytes = self.sf_n * self.atoms * _SF_BYTES  # 4 KiB
        self.consumer_groups = 4
        self.weight_warp = 16
        self.mma_warp = 17
        self.work_warp = 18
        self.threads = 19 * 32
        self.weight_hint = _EVICT_LAST

        if z_tmem == 6:
            self.sfa_col_fc1 = 256
            if k96_fc1:
                self.sfb_col_fc1 = 296 if fc1_pinned_sfa else 272
                self.fc1_sfa_pinned = fc1_pinned_sfa
                self.fc1_sfb_banks = 1 if fc1_pinned_sfa else 2
            else:
                self.sfb_col_fc1 = 288 if fc1_pinned_sfa else 272
                self.fc1_sfa_pinned = fc1_pinned_sfa
                self.fc1_sfb_banks = 1
            self.sfa_col_fc2 = 256
            self.sfb_col_fc2 = 272
            self.z_tmem_col = 320
            self.fc2_sfa_banks = 1  # 3 atoms
            self.fc2_sfb_banks = 2  # 6 atoms (2 banks of 3)
        elif z_tmem == 5:
            self.sfa_col_fc1 = 256
            self.sfb_col_fc1 = 296 if k96_fc1 else 288
            self.fc1_sfa_pinned = True
            self.fc1_sfb_banks = 2
            self.sfa_col_fc2 = 256
            self.sfb_col_fc2 = 288
            self.z_tmem_col = 352
            self.fc2_sfa_banks = 2
            self.fc2_sfb_banks = 2
        else:  # z_tmem == 3
            self.sfa_col_fc1 = 256
            self.sfb_col_fc1 = 304
            self.fc1_sfa_pinned = True
            self.fc1_sfb_banks = 2
            self.sfa_col_fc2 = 256
            self.sfb_col_fc2 = 304
            self.z_tmem_col = 400
            self.fc2_sfa_banks = 4
            self.fc2_sfb_banks = 4
        assert self.z_tmem_col + self.z_tmem * 32 <= 512

        # SMEM layout (all A/Z/B tiles 1024B-aligned; base aligned to 1024B).
        self.x_base = 0
        self.z_base = self.xt * _A_BYTES  # 32 KiB
        self.b_base = self.z_base + self.z_smem_strips * _A_BYTES
        cursor = self.b_base + self.stages * self.b_bytes
        if explicit_zero_tail:
            self.zero_tile_base = cursor
            cursor += _A_BYTES
        else:
            self.zero_tile_base = -1
        self.xs_base = cursor
        self.zs_base = self.xs_base + self.x_atoms * _SF_BYTES
        self.bs_base = self.zs_base + self.zt * self.atoms * _SF_BYTES
        self.zero_sf_base = self.bs_base + self.stages * self.bs_bytes
        self.storage = self.zero_sf_base + _SF_BYTES
        if self.storage > _DEFAULT_PAYLOAD:
            raise ValueError(
                f"SMEM payload {self.storage} B exceeds {_DEFAULT_PAYLOAD} B "
                f"(z_tmem={z_tmem}, stages={stages}, explicit_zero_tail={explicit_zero_tail})"
            )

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
            st_shared_v4_u32(
                base + self.zero_sf_base + lane * 16, Int32(0), Int32(0), Int32(0), Int32(0)
            )
            _release_smem()
        if cutlass.const_expr(self.explicit_zero_tail):
            if warp < 16:
                for sub in cutlass.range_constexpr(2):
                    st_shared_v4_u32(
                        base + self.zero_tile_base + (warp * 64 + sub * 32 + lane) * 16,
                        Int32(0),
                        Int32(0),
                        Int32(0),
                        Int32(0),
                    )
                _release_smem()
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
            with cute.arch.elect_one():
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
        seq = Int32(0)
        epoch = Int32(0)
        expert = Int32(-1)
        last = Int32(0)
        first = Int32(0)
        boundary = Int32(0)
        previous = Int32(0)
        done = Int32(0)
        while done == 0:
            start = cute.arch.block_idx()[0] // 2
            if epoch != 0:
                prefix = cute.arch.grid_dim()[0] // 2
                ticket = self._claim(mCounter, bar, meta, rank, lane, epoch - 1, Int32(1))
                start = prefix + ticket
            tile = start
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
            _spin_then_cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))

    @cute.jit
    def _load_x(self, desc, mXS, base, bar, lane, first, valid, seq):
        _spin_then_cluster_acquire(bar + self.p_free, (seq & 1) ^ 1)
        with cute.arch.elect_one():
            ready = _bar_address(bar + self.p_ready, Int32(0))
            for j in cutlass.range_constexpr(self.xt):
                _transfer(base + j * _A_BYTES, desc, (j * _K_BYTES, first), ready, None, _EVICT_FIRST)
        xs_ptr = mXS.iterator.toint()
        if cutlass.const_expr(self.xs_evict_first):
            if (xs_ptr & Int64(31)) == Int64(0):
                vals = []
                for i in cutlass.range_constexpr(4):
                    row = lane + i * 32
                    src = cutlass.max(first + cutlass.min(row, valid - 1), Int32(0))
                    vals.append(_load_8words_ef(xs_ptr + Int64(src) * 32))
                for w in cutlass.range_constexpr(8):
                    st_shared_v4_u32(
                        base + self.xs_base + w * _SF_BYTES + lane * 16,
                        vals[0][w],
                        vals[1][w],
                        vals[2][w],
                        vals[3][w],
                    )
            else:
                for word in cutlass.range_constexpr(0, self.x_atoms, 4):
                    vals = []
                    for i in cutlass.range_constexpr(4):
                        row = lane + i * 32
                        src = cutlass.max(first + cutlass.min(row, valid - 1), Int32(0))
                        vals.append(_load_words(xs_ptr + (Int64(src) * self.x_atoms + word) * 4, 4))
                    for i in cutlass.range_constexpr(4):
                        st_shared_v4_u32(
                            base + self.xs_base + (word + i) * _SF_BYTES + lane * 16,
                            vals[0][i],
                            vals[1][i],
                            vals[2][i],
                            vals[3][i],
                        )
        else:
            for word in cutlass.range_constexpr(0, self.x_atoms, 4):
                vals = []
                for i in cutlass.range_constexpr(4):
                    row = lane + i * 32
                    src = cutlass.max(first + cutlass.min(row, valid - 1), Int32(0))
                    vals.append(_load_words(xs_ptr + (Int64(src) * self.x_atoms + word) * 4, 4))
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
    def _fetch_ring(self, b, s, base, bar, rank, slot, phase, begin, count: cutlass.Constexpr):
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
            if slot == self.b_ring:
                slot = Int32(0)
                phase = phase ^ 1
        return slot, phase

    @cute.jit
    def _load_weights(self, b1, s1, b2, s2, base, bar, meta, rank):
        seq = Int32(0)
        slot = Int32(0)
        phase = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            slot, phase = self._fetch_ring(b1, s1, base, bar, rank, slot, phase, expert * self.b1, self.b1)
            slot, phase = self._fetch_ring(b2, s2, base, bar, rank, slot, phase, expert * self.b2, self.b2)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _step_ring(self, slot, phase):
        slot = slot + 1
        if slot == self.b_ring:
            slot = Int32(0)
            phase = phase ^ 1
        return slot, phase

    @cute.jit
    def _copy_sfb_atom(
        self,
        tbase,
        sfb_col: cutlass.Constexpr,
        dst_slot: cutlass.Constexpr,
        scales_smem,
        atom_in_strip: cutlass.Constexpr,
    ):
        for side in cutlass.range_constexpr(self.sf_n):
            src = scales_smem + (side * self.atoms + atom_in_strip) * _SF_BYTES
            _copy_sf(tbase + sfb_col + 8 * dst_slot + 4 * side, src)

    @cute.jit
    def _copy_sfb_atom_d(
        self,
        tbase,
        sfb_col: cutlass.Constexpr,
        dst_slot: cutlass.Constexpr,
        bs_desc_base,
        slot,
        atom_in_strip: cutlass.Constexpr,
    ):
        sd = bs_desc_base + Int64(slot * (self.bs_bytes >> 4))
        for side in cutlass.range_constexpr(self.sf_n):
            _copy_sf_desc(
                tbase + sfb_col + 8 * dst_slot + 4 * side,
                sd + Int64((side * self.atoms + atom_in_strip) * (_SF_BYTES >> 4)),
            )

    @cute.jit
    def _copy_sfb_zero(self, tbase, sfb_col: cutlass.Constexpr, dst_slot: cutlass.Constexpr, zero_sf_smem):
        for side in cutlass.range_constexpr(self.sf_n):
            _copy_sf(tbase + sfb_col + 8 * dst_slot + 4 * side, zero_sf_smem)

    @cute.jit
    def _copy_sfb_zero_d(self, tbase, sfb_col: cutlass.Constexpr, dst_slot: cutlass.Constexpr, zero_sf_desc):
        for side in cutlass.range_constexpr(self.sf_n):
            _copy_sf_desc(tbase + sfb_col + 8 * dst_slot + 4 * side, zero_sf_desc)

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
    def _wide_desc(self, lo, hi, off_16b: cutlass.Constexpr):
        return (
            Int64(((lo >> 4) & 0x3FFF) + off_16b)
            | (Int64((hi >> 4) & 0x3FFF) << 16)
            | Int64(_SW128_WIDE_DESC)
        )

    @cute.jit
    def _wide_ring_same(self, bd_wide_base, slot):
        step = Int64((self.b_bytes >> 4) | ((self.b_bytes >> 4) << 16))
        return bd_wide_base + Int64(slot) * step

    @cute.jit
    def _wide_ring_cross(self, bd_wide_base, sl_lo, sl_hi, off_16b: cutlass.Constexpr):
        return (
            bd_wide_base
            + Int64(sl_lo * (self.b_bytes >> 4) + off_16b)
            + (Int64(sl_hi * (self.b_bytes >> 4)) << 16)
        )

    @cute.jit
    def _compute_fc1_k96_panel(
        self,
        base,
        tbase,
        bar,
        mask,
        s0,
        ph0,
        s1,
        ph1,
        panel_par,
        b_g0: cutlass.Constexpr,
        b_g1: cutlass.Constexpr,
        b_g2: cutlass.Constexpr,
        ad_x0,
        ad_x1,
        ad_x01,
        ad_x1t,
        bd_wide_base,
        xs_desc_base,
        bs_desc_base,
        zero_sf_desc,
        use_borrow_z5: cutlass.Constexpr = False,
    ):
        """Issue one FC1 panel of 6 native SM103 K=96 MMAs with minimal live descriptor state."""
        _wait(bar + self.b_ready + s0, ph0)
        tcgen05_fence_after()
        _wait(bar + self.b_ready + s1, ph1)
        tcgen05_fence_after()

        sc0 = base + self.bs_base + s0 * self.bs_bytes
        sc1 = base + self.bs_base + s1 * self.bs_bytes
        zero_sf = base + self.zero_sf_base

        if cutlass.const_expr(self.sf_desc_opt):
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g0 + 0, bs_desc_base, s0, 0)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g0 + 1, bs_desc_base, s0, 1)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g0 + 2, bs_desc_base, s0, 2)
            if cutlass.const_expr(use_borrow_z5):
                # Panels 0..9: borrow dead Z_tmem[5] ([480..503]) as 2nd SFB bank before acc_free.
                self._copy_sfb_atom_d(tbase, 480, 0, bs_desc_base, s0, 3)
                self._copy_sfb_atom_d(tbase, 480, 1, bs_desc_base, s1, 0)
                self._copy_sfb_atom_d(tbase, 480, 2, bs_desc_base, s1, 1)
            elif cutlass.const_expr(self.fc1_sfb_banks >= 2):
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g1 + 0, bs_desc_base, s0, 3)
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g1 + 1, bs_desc_base, s1, 0)
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g1 + 2, bs_desc_base, s1, 1)
        else:
            self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g0 + 0, sc0, 0)
            self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g0 + 1, sc0, 1)
            self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g0 + 2, sc0, 2)
            if cutlass.const_expr(use_borrow_z5):
                self._copy_sfb_atom(tbase, 480, 0, sc0, 3)
                self._copy_sfb_atom(tbase, 480, 1, sc1, 0)
                self._copy_sfb_atom(tbase, 480, 2, sc1, 1)
            elif cutlass.const_expr(self.fc1_sfb_banks >= 2):
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g1 + 0, sc0, 3)
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g1 + 1, sc1, 0)
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g1 + 2, sc1, 1)

        if cutlass.const_expr(self.pre_bd_ring and not self.explicit_zero_tail):
            bd_w0 = self._wide_ring_same(bd_wide_base, s0)
            bd_w1 = self._wide_ring_same(bd_wide_base, s1)
            bd_01 = self._wide_ring_cross(bd_wide_base, s0, s1, 6)
        else:
            w0 = base + self.b_base + s0 * self.b_bytes
            w1 = base + self.b_base + s1 * self.b_bytes
            bd_w0 = self._wide_desc(w0, w0, 0)
            bd_w1 = self._wide_desc(w1, w1, 0)
            bd_01 = self._wide_desc(w0, w1, 6)

        _wait(bar + self.acc_free, panel_par ^ 1)
        tcgen05_fence_after()

        # Group 0: j=0 (atoms 0,1; byte=0) & j=1 (atoms 1,2; byte=2)
        if cutlass.const_expr(not self.fc1_sfa_pinned):
            for i in cutlass.range_constexpr(3):
                if cutlass.const_expr(self.sf_desc_opt):
                    _copy_sf_desc(tbase + self.sfa_col_fc1 + 4 * i, xs_desc_base + Int64(i * (_SF_BYTES >> 4)))
                else:
                    _copy_sf(tbase + self.sfa_col_fc1 + 4 * i, base + self.xs_base + i * _SF_BYTES)
        sa0 = tbase + self.sfa_col_fc1
        sa1 = tbase + self.sfa_col_fc1 + 4
        _tcgen05_gemm(tbase, ad_x0, bd_w0, sa0, tbase + self.sfb_col_fc1 + 8 * b_g0, 0, 0, self.n, True, True)
        _tcgen05_gemm(
            tbase,
            ad_x0 + Int64(3),
            bd_w0 + Int64(3),
            sa1,
            tbase + self.sfb_col_fc1 + 8 * (b_g0 + 1),
            1,
            2,
            self.n,
            True,
            True,
        )

        # Group 1: j=2 (atoms 3,4; byte=0) & j=3 (atoms 4,5; byte=2)
        if cutlass.const_expr(not self.fc1_sfa_pinned):
            for i in cutlass.range_constexpr(3):
                if cutlass.const_expr(self.sf_desc_opt):
                    _copy_sf_desc(tbase + self.sfa_col_fc1 + 4 * i, xs_desc_base + Int64((3 + i) * (_SF_BYTES >> 4)))
                else:
                    _copy_sf(tbase + self.sfa_col_fc1 + 4 * i, base + self.xs_base + (3 + i) * _SF_BYTES)
        sa2 = tbase + self.sfa_col_fc1 + (12 if self.fc1_sfa_pinned else 0)
        sa3 = tbase + self.sfa_col_fc1 + (16 if self.fc1_sfa_pinned else 4)
        if cutlass.const_expr(use_borrow_z5):
            # Issue j=2 from borrowed Bank 1 (480), then overlap Group 2 SFB copy into Bank 0 (296) with j=2/j=3.
            _tcgen05_gemm(tbase, ad_x01, bd_01, sa2, tbase + 480, 2, 0, self.n, True, True)
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            if cutlass.const_expr(self.sf_desc_opt):
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g2 + 0, bs_desc_base, s1, 2)
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g2 + 1, bs_desc_base, s1, 3)
                self._copy_sfb_zero_d(tbase, self.sfb_col_fc1, b_g2 + 2, zero_sf_desc)
            else:
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g2 + 0, sc1, 2)
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g2 + 1, sc1, 3)
                self._copy_sfb_zero(tbase, self.sfb_col_fc1, b_g2 + 2, zero_sf)
            _tcgen05_gemm(tbase, ad_x1 + Int64(1), bd_w1 + Int64(1), sa3, tbase + 488, 3, 2, self.n, True, True)
        else:
            if cutlass.const_expr(self.fc1_sfb_banks == 1):
                if cutlass.const_expr(self.sf_desc_opt):
                    self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g1 + 0, bs_desc_base, s0, 3)
                    self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g1 + 1, bs_desc_base, s1, 0)
                    self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g1 + 2, bs_desc_base, s1, 1)
                else:
                    self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g1 + 0, sc0, 3)
                    self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g1 + 1, sc1, 0)
                    self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g1 + 2, sc1, 1)
            _tcgen05_gemm(tbase, ad_x01, bd_01, sa2, tbase + self.sfb_col_fc1 + 8 * b_g1, 2, 0, self.n, True, True)
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            _tcgen05_gemm(
                tbase,
                ad_x1 + Int64(1),
                bd_w1 + Int64(1),
                sa3,
                tbase + self.sfb_col_fc1 + 8 * (b_g1 + 1),
                3,
                2,
                self.n,
                True,
                True,
            )
            if cutlass.const_expr(self.sf_desc_opt):
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g2 + 0, bs_desc_base, s1, 2)
                self._copy_sfb_atom_d(tbase, self.sfb_col_fc1, b_g2 + 1, bs_desc_base, s1, 3)
                self._copy_sfb_zero_d(tbase, self.sfb_col_fc1, b_g2 + 2, zero_sf_desc)
            else:
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g2 + 0, sc1, 2)
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, b_g2 + 1, sc1, 3)
                self._copy_sfb_zero(tbase, self.sfb_col_fc1, b_g2 + 2, zero_sf)

        # Group 2: j=4 (atoms 6,7; byte=0) & j=5 (atoms 7,8[zero]; byte=2)
        if cutlass.const_expr(not self.fc1_sfa_pinned):
            if cutlass.const_expr(self.sf_desc_opt):
                _copy_sf_desc(tbase + self.sfa_col_fc1 + 0, xs_desc_base + Int64(6 * (_SF_BYTES >> 4)))
                _copy_sf_desc(tbase + self.sfa_col_fc1 + 4, xs_desc_base + Int64(7 * (_SF_BYTES >> 4)))
                _copy_sf_desc(tbase + self.sfa_col_fc1 + 8, zero_sf_desc)
            else:
                _copy_sf(tbase + self.sfa_col_fc1 + 0, base + self.xs_base + 6 * _SF_BYTES)
                _copy_sf(tbase + self.sfa_col_fc1 + 4, base + self.xs_base + 7 * _SF_BYTES)
                _copy_sf(tbase + self.sfa_col_fc1 + 8, zero_sf)
        sa4 = tbase + self.sfa_col_fc1 + (24 if self.fc1_sfa_pinned else 0)
        sa5 = tbase + self.sfa_col_fc1 + (28 if self.fc1_sfa_pinned else 4)
        bd_t = (
            self._wide_desc(base + self.b_base + s1 * self.b_bytes, base + self.zero_tile_base, 7)
            if cutlass.const_expr(self.explicit_zero_tail)
            else (bd_w1 + Int64(7))
        )
        _tcgen05_gemm(
            tbase,
            ad_x1 + Int64(4),
            bd_w1 + Int64(4),
            sa4,
            tbase + self.sfb_col_fc1 + 8 * b_g2,
            4,
            0,
            self.n,
            True,
            True,
        )
        _tcgen05_gemm(
            tbase,
            ad_x1t,
            bd_t,
            sa5,
            tbase + self.sfb_col_fc1 + 8 * (b_g2 + 1),
            5,
            2,
            self.n,
            True,
            True,
        )
        _done(bar + self.b_free + s1, Int32(self.sender_mask))
        _done(bar + self.acc_ready + panel_par, mask)

    @cute.jit
    def _compute_fc1_k64_panel(self, base, tbase, bar, mask, s0, ph0, s1, ph1, panel_par, ad0, ad1, bd_base):
        """Issue one FC1 panel of 8 K=64 MMAs (for K64+K64 and K64+K96 ablations)."""
        _wait(bar + self.b_ready + s0, ph0)
        tcgen05_fence_after()
        _wait(bar + self.b_ready + s1, ph1)
        tcgen05_fence_after()
        sc0 = base + self.bs_base + s0 * self.bs_bytes
        sc1 = base + self.bs_base + s1 * self.bs_bytes
        if cutlass.const_expr(self.pre_bd_ring):
            bd0 = bd_base + Int64(s0 * (self.b_bytes >> 4))
            bd1 = bd_base + Int64(s1 * (self.b_bytes >> 4))
        else:
            w0 = base + self.b_base + s0 * self.b_bytes
            w1 = base + self.b_base + s1 * self.b_bytes
            bd0 = Int64(((w0 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
            bd1 = Int64(((w1 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
        if cutlass.const_expr(self.fc1_sfa_pinned):
            for i in cutlass.range_constexpr(4):
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, i, sc0, i)
            if cutlass.const_expr(self.fc1_sfb_banks >= 2):
                for i in cutlass.range_constexpr(4):
                    self._copy_sfb_atom(tbase, self.sfb_col_fc1, 4 + i, sc1, i)
            _wait(bar + self.acc_free, panel_par ^ 1)
            tcgen05_fence_after()
            for k_step in cutlass.range_constexpr(4):
                _tcgen05_gemm(
                    tbase,
                    ad0 + Int64(k_step * 2),
                    bd0 + Int64(k_step * 2),
                    tbase + self.sfa_col_fc1 + 4 * k_step,
                    tbase + self.sfb_col_fc1 + 8 * k_step,
                    k_step,
                    0,
                    self.n,
                    True,
                    False,
                )
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            if cutlass.const_expr(self.fc1_sfb_banks == 1):
                for i in cutlass.range_constexpr(4):
                    self._copy_sfb_atom(tbase, self.sfb_col_fc1, i, sc1, i)
            sfb_off_1 = 4 if self.fc1_sfb_banks >= 2 else 0
            for k_step in cutlass.range_constexpr(4):
                _tcgen05_gemm(
                    tbase,
                    ad1 + Int64(k_step * 2),
                    bd1 + Int64(k_step * 2),
                    tbase + self.sfa_col_fc1 + 4 * (4 + k_step),
                    tbase + self.sfb_col_fc1 + 8 * (sfb_off_1 + k_step),
                    4 + k_step,
                    0,
                    self.n,
                    True,
                    False,
                )
            _done(bar + self.b_free + s1, Int32(self.sender_mask))
            _done(bar + self.acc_ready + panel_par, mask)
        else:
            _wait(bar + self.acc_free, panel_par ^ 1)
            tcgen05_fence_after()
            for i in cutlass.range_constexpr(4):
                _copy_sf(tbase + self.sfa_col_fc1 + 4 * i, base + self.xs_base + i * _SF_BYTES)
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, i, sc0, i)
            for k_step in cutlass.range_constexpr(4):
                _tcgen05_gemm(
                    tbase,
                    ad0 + Int64(k_step * 2),
                    bd0 + Int64(k_step * 2),
                    tbase + self.sfa_col_fc1 + 4 * k_step,
                    tbase + self.sfb_col_fc1 + 8 * k_step,
                    k_step,
                    0,
                    self.n,
                    True,
                    False,
                )
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            for i in cutlass.range_constexpr(4):
                _copy_sf(tbase + self.sfa_col_fc1 + 4 * i, base + self.xs_base + (4 + i) * _SF_BYTES)
                self._copy_sfb_atom(tbase, self.sfb_col_fc1, i, sc1, i)
            for k_step in cutlass.range_constexpr(4):
                _tcgen05_gemm(
                    tbase,
                    ad1 + Int64(k_step * 2),
                    bd1 + Int64(k_step * 2),
                    tbase + self.sfa_col_fc1 + 4 * k_step,
                    tbase + self.sfb_col_fc1 + 8 * k_step,
                    4 + k_step,
                    0,
                    self.n,
                    True,
                    False,
                )
            _done(bar + self.b_free + s1, Int32(self.sender_mask))
            _done(bar + self.acc_ready + panel_par, mask)

    @cute.jit
    def _compute_fc2_k96_panel(
        self,
        base,
        tbase,
        bar,
        mask,
        slot,
        phase,
        seq,
        panel,
        bd_wide_base,
        zs_desc_base,
        bs_desc_base,
        zero_sf_desc,
    ):
        """Issue one FC2 panel of 22 native SM103 K=96 MMAs using a 2-strip sliding window (4 ring regs)."""
        sl_a, ph_a = slot, phase
        sl_b, ph_b = self._step_ring(sl_a, ph_a)
        zero_sf = base + self.zero_sf_base

        self._wait_z_ready(bar, seq, panel, 0)
        self._wait_z_ready(bar, seq, panel, 1)
        _wait(bar + self.b_ready + sl_a, ph_a)
        tcgen05_fence_after()
        _wait(bar + self.b_ready + sl_b, ph_b)
        tcgen05_fence_after()

        if cutlass.const_expr(not self.fc2_hoist):
            if panel == 0:
                _wait(bar + self.acc_free, Int32(1))
                tcgen05_fence_after()

        if cutlass.const_expr(self.fc2_hoist):
            for k_a in cutlass.range_constexpr(3):
                if cutlass.const_expr(self.sf_desc_opt):
                    _copy_sf_desc(tbase + self.sfa_col_fc2 + 4 * k_a, zs_desc_base + Int64(k_a * (_SF_BYTES >> 4)))
                else:
                    _copy_sf(tbase + self.sfa_col_fc2 + 4 * k_a, base + self.zs_base + k_a * _SF_BYTES)

        sc_a = base + self.bs_base + sl_a * self.bs_bytes
        sc_b = base + self.bs_base + sl_b * self.bs_bytes
        if cutlass.const_expr(self.sf_desc_opt):
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 0, bs_desc_base, sl_a, 0)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 1, bs_desc_base, sl_a, 1)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 2, bs_desc_base, sl_a, 2)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 3, bs_desc_base, sl_a, 3)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 4, bs_desc_base, sl_b, 0)
            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 5, bs_desc_base, sl_b, 1)
        else:
            self._copy_sfb_atom(tbase, self.sfb_col_fc2, 0, sc_a, 0)
            self._copy_sfb_atom(tbase, self.sfb_col_fc2, 1, sc_a, 1)
            self._copy_sfb_atom(tbase, self.sfb_col_fc2, 2, sc_a, 2)
            self._copy_sfb_atom(tbase, self.sfb_col_fc2, 3, sc_a, 3)
            self._copy_sfb_atom(tbase, self.sfb_col_fc2, 4, sc_b, 0)
            self._copy_sfb_atom(tbase, self.sfb_col_fc2, 5, sc_b, 1)

        if cutlass.const_expr(self.fc2_hoist):
            _wait(bar + self.acc_free, (panel & 1) ^ 1)
            tcgen05_fence_after()
        else:
            if panel != 0:
                _wait(bar + self.acc_free, Int32(0))
                tcgen05_fence_after()

        # Zero-duplication 2-bank SFA on panel == 1 (z_tmem == 6): odd groups reuse dead Z_tmem[0] [320..331]
        # after j=0 completes under PTX ISA 9.5 same-warp tcgen05.mma -> tcgen05.cp ordering.
        sfa_odd_taddr = tbase + Int32(self.sfa_col_fc2) + (panel & 1) * Int32(64)

        for grp_idx in cutlass.range_constexpr(len(_FC2_K96_GROUPS)):
            (
                g,
                j0,
                j1,
                a0,
                a1,
                a2,
                left0,
                right0,
                off0_16b,
                left1,
                right1,
                off1_16b,
                new_strips,
                retire0,
                retire1,
            ) = _FC2_K96_GROUPS[grp_idx]

            for ns_i in cutlass.range_constexpr(len(new_strips)):
                ns = new_strips[ns_i]
                if cutlass.const_expr(ns >= 2):
                    self._wait_z_ready(bar, seq, panel, ns)
                    if cutlass.const_expr(ns == left0):
                        _wait(bar + self.b_ready + sl_a, ph_a)
                    else:
                        _wait(bar + self.b_ready + sl_b, ph_b)
                    tcgen05_fence_after()

            sfa_base_slot = (g % self.fc2_sfa_banks) * 3
            cur_sfa_taddr = (
                sfa_odd_taddr
                if cutlass.const_expr(self.fc2_sfa2_p1 and (g % 2 == 1))
                else (tbase + Int32(self.sfa_col_fc2 + 4 * sfa_base_slot))
            )
            atoms3 = (a0, a1, a2)
            if cutlass.const_expr(not (g == 0 and self.fc2_hoist)):
                for k_a in cutlass.range_constexpr(3):
                    atom_id = atoms3[k_a]
                    if cutlass.const_expr(self.sf_desc_opt):
                        if cutlass.const_expr(atom_id < 32):
                            _copy_sf_desc(
                                cur_sfa_taddr + Int32(4 * k_a),
                                zs_desc_base + Int64(atom_id * (_SF_BYTES >> 4)),
                            )
                        else:
                            _copy_sf_desc(cur_sfa_taddr + Int32(4 * k_a), zero_sf_desc)
                    else:
                        if cutlass.const_expr(atom_id < 32):
                            _copy_sf(
                                cur_sfa_taddr + Int32(4 * k_a),
                                base + self.zs_base + atom_id * _SF_BYTES,
                            )
                        else:
                            _copy_sf(cur_sfa_taddr + Int32(4 * k_a), zero_sf)

            sfb_base_slot = (g % self.fc2_sfb_banks) * 3
            if cutlass.const_expr(g >= 2):
                for k_a in cutlass.range_constexpr(3):
                    atom_id = atoms3[k_a]
                    if cutlass.const_expr(atom_id < 32):
                        st_idx = atom_id // 4
                        in_st = atom_id % 4
                        sc_sl = sl_a if cutlass.const_expr(st_idx == left0) else sl_b
                        if cutlass.const_expr(self.sf_desc_opt):
                            self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, sfb_base_slot + k_a, bs_desc_base, sc_sl, in_st)
                        else:
                            sc_ptr = base + self.bs_base + sc_sl * self.bs_bytes
                            self._copy_sfb_atom(tbase, self.sfb_col_fc2, sfb_base_slot + k_a, sc_ptr, in_st)
                    else:
                        if cutlass.const_expr(self.sf_desc_opt):
                            self._copy_sfb_zero_d(tbase, self.sfb_col_fc2, sfb_base_slot + k_a, zero_sf_desc)
                        else:
                            self._copy_sfb_zero(tbase, self.sfb_col_fc2, sfb_base_slot + k_a, zero_sf)

            sa_0 = cur_sfa_taddr
            sa_1 = cur_sfa_taddr + Int32(4)
            sb_0 = tbase + self.sfb_col_fc2 + 8 * sfb_base_slot
            sb_1 = tbase + self.sfb_col_fc2 + 8 * (sfb_base_slot + 1)

            if cutlass.const_expr(self.pre_bd_ring and not self.explicit_zero_tail):
                bd_0 = (
                    (self._wide_ring_same(bd_wide_base, sl_a) + Int64(off0_16b))
                    if cutlass.const_expr(right0 == left0)
                    else self._wide_ring_cross(bd_wide_base, sl_a, sl_b, off0_16b)
                )
            else:
                w_a = base + self.b_base + sl_a * self.b_bytes
                w_b = base + self.b_base + sl_b * self.b_bytes
                bd_0 = (
                    self._wide_desc(w_a, w_a, off0_16b)
                    if cutlass.const_expr(right0 == left0)
                    else self._wide_desc(w_a, w_b, off0_16b)
                )
            if cutlass.const_expr(left0 < self.z_tmem):
                ad_tm0 = tbase + self.z_tmem_col + j0 * 12
                _tcgen05_gemm(tbase, ad_tm0, bd_0, sa_0, sb_0, j0, 0, self.n, True, True, ts=True)
            else:
                z_l0 = base + self.z_base + (left0 - self.z_tmem) * _A_BYTES
                z_r0 = base + self.z_base + (right0 - self.z_tmem) * _A_BYTES
                ad_0 = self._wide_desc(z_l0, z_r0, off0_16b)
                _tcgen05_gemm(tbase, ad_0, bd_0, sa_0, sb_0, j0, 0, self.n, True, True)
            if cutlass.const_expr(retire0 >= 0):
                _done(bar + self.b_free + sl_a, Int32(self.sender_mask))

            if cutlass.const_expr(self.pre_bd_ring and not self.explicit_zero_tail):
                sl_l1 = sl_a if cutlass.const_expr(left1 == left0) else sl_b
                if cutlass.const_expr(right1 < self.zt and right1 != left1):
                    bd_1 = self._wide_ring_cross(bd_wide_base, sl_l1, sl_b, off1_16b)
                else:
                    bd_1 = self._wide_ring_same(bd_wide_base, sl_l1) + Int64(off1_16b)
            else:
                w_a = base + self.b_base + sl_a * self.b_bytes
                w_b = base + self.b_base + sl_b * self.b_bytes
                w_l1 = w_a if cutlass.const_expr(left1 == left0) else w_b
                if cutlass.const_expr(right1 < self.zt):
                    w_r1 = w_a if cutlass.const_expr(right1 == left0) else w_b
                else:
                    w_r1 = (base + self.zero_tile_base) if cutlass.const_expr(self.explicit_zero_tail) else w_l1
                bd_1 = self._wide_desc(w_l1, w_r1, off1_16b)
            if cutlass.const_expr(left1 < self.z_tmem):
                ad_tm1 = tbase + self.z_tmem_col + j1 * 12
                _tcgen05_gemm(tbase, ad_tm1, bd_1, sa_1, sb_1, j1, 2, self.n, True, True, ts=True)
            else:
                z_l1 = base + self.z_base + (left1 - self.z_tmem) * _A_BYTES
                if cutlass.const_expr(right1 < self.zt):
                    z_r1 = base + self.z_base + (right1 - self.z_tmem) * _A_BYTES
                else:
                    z_r1 = (base + self.zero_tile_base) if cutlass.const_expr(self.explicit_zero_tail) else z_l1
                ad_1 = self._wide_desc(z_l1, z_r1, off1_16b)
                _tcgen05_gemm(tbase, ad_1, bd_1, sa_1, sb_1, j1, 2, self.n, True, True)
            if cutlass.const_expr(retire1 >= 0):
                _done(bar + self.b_free + sl_a, Int32(self.sender_mask))

            if cutlass.const_expr(retire0 >= 0 or retire1 >= 0):
                sl_a, ph_a = sl_b, ph_b
                if cutlass.const_expr(g < 10):
                    sl_b, ph_b = self._step_ring(sl_a, ph_a)

        _done(bar + self.acc_ready + (panel & 1), mask)
        return sl_a, ph_a

    @cute.jit
    def _compute_fc2_k64_panel(self, base, tbase, bar, mask, slot, phase, seq, panel, bd_base):
        """Issue one FC2 panel of 32 K=64 MMAs (for K64+K64 and K96+K64 ablations)."""
        sl0, ph0 = slot, phase
        sl1, ph1 = self._step_ring(sl0, ph0)
        self._wait_z_ready(bar, seq, panel, 0)
        self._wait_z_ready(bar, seq, panel, 1)
        _wait(bar + self.b_ready + sl0, ph0)
        tcgen05_fence_after()
        _wait(bar + self.b_ready + sl1, ph1)
        tcgen05_fence_after()
        if cutlass.const_expr(self.pre_bd_ring):
            bd_pre0 = bd_base + Int64(sl0 * (self.b_bytes >> 4))
            bd_pre1 = bd_base + Int64(sl1 * (self.b_bytes >> 4))
        else:
            w0 = base + self.b_base + sl0 * self.b_bytes
            w1 = base + self.b_base + sl1 * self.b_bytes
            bd_pre0 = Int64(((w0 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
            bd_pre1 = Int64(((w1 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)

        if cutlass.const_expr(self.k96_fc1):
            if panel == 0:
                _wait(bar + self.acc_free, Int32(1))
                tcgen05_fence_after()
        pre_slots = (sl0, sl1)
        for pre_st in cutlass.range_constexpr(2):
            pre_sl = pre_slots[pre_st]
            sf_src = base + self.zs_base + pre_st * self.atoms * _SF_BYTES
            sc_ptr = base + self.bs_base + pre_sl * self.bs_bytes
            bank = (pre_st & 1) * 4
            for i in cutlass.range_constexpr(self.atoms):
                _copy_sf(tbase + self.sfa_col_fc2 + 4 * (bank + i), sf_src + i * _SF_BYTES)
                self._copy_sfb_atom(tbase, self.sfb_col_fc2, bank + i, sc_ptr, i)
        if cutlass.const_expr(self.k96_fc1):
            if panel != 0:
                _wait(bar + self.acc_free, Int32(0))
                tcgen05_fence_after()
        else:
            _wait(bar + self.acc_free, (panel & 1) ^ 1)
            tcgen05_fence_after()

        sl_cur, ph_cur = sl0, ph0
        for strip in cutlass.range_constexpr(self.zt):
            bank = (strip & 1) * 4
            if cutlass.const_expr(strip >= 2):
                self._wait_z_ready(bar, seq, panel, strip)
                _wait(bar + self.b_ready + sl_cur, ph_cur)
                tcgen05_fence_after()
                sf_src = base + self.zs_base + strip * self.atoms * _SF_BYTES
                sc_ptr = base + self.bs_base + sl_cur * self.bs_bytes
                for i in cutlass.range_constexpr(self.atoms):
                    _copy_sf(tbase + self.sfa_col_fc2 + 4 * (bank + i), sf_src + i * _SF_BYTES)
                    self._copy_sfb_atom(tbase, self.sfb_col_fc2, bank + i, sc_ptr, i)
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
                sa = tbase + self.sfa_col_fc2 + 4 * (bank + k_step)
                sb = tbase + self.sfb_col_fc2 + 8 * (bank + k_step)
                if cutlass.const_expr(strip < self.z_tmem):
                    ad_tm = tbase + self.z_tmem_col + strip * 32 + k_step * 8
                    _tcgen05_gemm(tbase, ad_tm, bd_c + Int64(k_step * 2), sa, sb, j, 0, self.n, True, False, ts=True)
                else:
                    lo = base + self.z_base + (strip - self.z_tmem) * _A_BYTES
                    ad = Int64(((lo >> 4) & 0x3FFF) + k_step * 2) | Int64(_SW128_DESC)
                    _tcgen05_gemm(tbase, ad, bd_c + Int64(k_step * 2), sa, sb, j, 0, self.n, True, False)
            _done(bar + self.b_free + sl_cur, Int32(self.sender_mask))
            sl_cur, ph_cur = self._step_ring(sl_cur, ph_cur)
        _done(bar + self.acc_ready + (panel & 1), mask)
        return sl_cur, ph_cur

    @cute.jit
    def _compute(self, base, tbase, bar, meta, mask):
        x0 = base
        x1 = base + _A_BYTES
        b_base_16b = ((base + self.b_base) >> 4) & 0x3FFF
        bd_base = Int64(b_base_16b) | Int64(_SW128_DESC)
        bd_wide_base = Int64(b_base_16b) | (Int64(b_base_16b) << 16) | Int64(_SW128_WIDE_DESC)
        sf_flags = Int64(_SF_DESC_FLAGS)
        xs_desc_base = Int64(((base + self.xs_base) >> 4) & 0x3FFF) | sf_flags
        zs_desc_base = Int64(((base + self.zs_base) >> 4) & 0x3FFF) | sf_flags
        bs_desc_base = Int64(((base + self.bs_base) >> 4) & 0x3FFF) | sf_flags
        zero_sf_desc = Int64(((base + self.zero_sf_base) >> 4) & 0x3FFF) | sf_flags

        if cutlass.const_expr(self.k96_fc1):
            ad_x0 = self._wide_desc(x0, x0, 0)
            ad_x1 = self._wide_desc(x1, x1, 0)
            ad_x01 = self._wide_desc(x0, x1, 6)
            ad_x1t = (
                self._wide_desc(x1, base + self.zero_tile_base, 7)
                if cutlass.const_expr(self.explicit_zero_tail)
                else (ad_x1 + Int64(7))
            )
        else:
            ad0 = Int64(((x0 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
            ad1 = Int64(((x1 >> 4) & 0x3FFF)) | Int64(_SW128_DESC)

        seq = Int32(0)
        slot = Int32(0)
        phase = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            _wait(bar + self.p_ready, seq & 1)
            _acquire_smem()
            tcgen05_fence_after()
            if cutlass.const_expr(self.fc1_sfa_pinned):
                if cutlass.const_expr(self.sf_desc_opt):
                    for j in cutlass.range_constexpr(self.x_atoms):
                        _copy_sf_desc(
                            tbase + self.sfa_col_fc1 + 4 * j,
                            xs_desc_base + Int64(j * (_SF_BYTES >> 4)),
                        )
                    if cutlass.const_expr(self.k96_fc1):
                        _copy_sf_desc(tbase + self.sfa_col_fc1 + 4 * 8, zero_sf_desc)
                else:
                    for j in cutlass.range_constexpr(self.x_atoms):
                        _copy_sf(tbase + self.sfa_col_fc1 + 4 * j, base + self.xs_base + j * _SF_BYTES)
                    if cutlass.const_expr(self.k96_fc1):
                        _copy_sf(tbase + self.sfa_col_fc1 + 4 * 8, base + self.zero_sf_base)

            if cutlass.const_expr(self.borrow_fc1_sfb2):
                # Panels 0..9 (5 even+odd pairs): borrow dead Z_tmem[5] ([480..503]) as 2nd SFB bank.
                for _ in cutlass.range(5, unroll=1):
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(0), 0, 0, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, True,
                    )
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(1), 0, 0, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, True,
                    )
                # Panels 10..15 (3 even+odd pairs): 1-bank SFB at [296..319] (Z_tmem[5] live from panel 10!).
                for _ in cutlass.range(3, unroll=1):
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(0), 0, 0, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, False,
                    )
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(1), 0, 0, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, False,
                    )
            elif cutlass.const_expr(self.k96_fc1 and self.fc1_sfb_banks == 1):
                for _ in cutlass.range(self.fc1_steps // 2, unroll=1):
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(0), 0, 0, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, False,
                    )
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(1), 0, 0, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, False,
                    )
            elif cutlass.const_expr(self.k96_fc1):
                for _ in cutlass.range(self.fc1_steps // 2, unroll=1):
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(0), 0, 3, 0,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, False,
                    )
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k96_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(1), 3, 0, 3,
                        ad_x0, ad_x1, ad_x01, ad_x1t, bd_wide_base, xs_desc_base, bs_desc_base, zero_sf_desc, False,
                    )
            else:
                for _ in cutlass.range(self.fc1_steps // 2, unroll=1):
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k64_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(0), ad0, ad1, bd_base
                    )
                    s0, ph0 = slot, phase
                    s1, ph1 = self._step_ring(s0, ph0)
                    slot, phase = self._step_ring(s1, ph1)
                    self._compute_fc1_k64_panel(
                        base, tbase, bar, mask, s0, ph0, s1, ph1, Int32(1), ad0, ad1, bd_base
                    )
            _done(bar + self.p_free, mask)

            for panel in cutlass.range(self.fc2_steps, unroll=1):
                if cutlass.const_expr(self.k96_fc2):
                    slot, phase = self._compute_fc2_k96_panel(
                        base,
                        tbase,
                        bar,
                        mask,
                        slot,
                        phase,
                        seq,
                        panel,
                        bd_wide_base,
                        zs_desc_base,
                        bs_desc_base,
                        zero_sf_desc,
                    )
                else:
                    slot, phase = self._compute_fc2_k64_panel(
                        base, tbase, bar, mask, slot, phase, seq, panel, bd_base
                    )
            if cutlass.const_expr(not self.drop_zfree):
                _done(bar + self.z_free, mask)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _epilogue_swiglu(self, tm, dst, sc, gain, restore, free_addr, in_tmem: cutlass.Constexpr):
        if cutlass.const_expr(self.use_tanh):
            _swiglu_oai_x64_tanh(
                tm,
                dst,
                sc,
                gain,
                restore,
                free_addr,
                static_z_in_tmem=in_tmem,
                fast_e4m3=self.fast_e4m3,
                ring1=self.ring1_tanh,
                defer_tmem_st_wait=self.defer_tmem_st_wait and in_tmem,
                floor_fold=self.floor_fold,
            )
        else:
            _swiglu_oai_x64_fast(
                tm,
                dst,
                sc,
                gain,
                restore,
                free_addr,
                xorsign=True,
                cross_blk=True,
                static_z_in_tmem=in_tmem,
                fast_e4m3=self.fast_e4m3,
            )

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
        col0 = wg * 64 + (lane >> 4) * (32 if self.use_ldred_int8 else 16)
        out_base = mOut.iterator.toint()
        if cutlass.const_expr(self.out_int8):
            total_rows = Int64(cute.size(mOut)) // Int64(INT8_OUT_ROW_BYTES)
            out_sf_base = out_base + total_rows * Int64(self.dim)

        seq = Int32(0)
        expert, first, valid = self._read_item(bar, meta, seq)
        while expert >= 0:
            if cutlass.const_expr(not self.drop_zfree):
                _spin_then_cluster_acquire(bar + self.z_free, (seq & 1) ^ 1)
            for tile in cutlass.range(self.z_tmem, unroll=1):
                phase = (seq ^ tile) & 1
                _wait(bar + self.acc_ready, phase)
                tcgen05_fence_after()
                sc0 = scale_base + tile * (4 * _SF_BYTES)
                self._epilogue_swiglu(tm, tm_z_even + tile * 32, sc0, gain, restore, free_addr, True)
                _wait(bar + self.acc_ready + 1, phase)
                tcgen05_fence_after()
                self._epilogue_swiglu(tm, tm_z_odd + tile * 32, sc0 + 2 * _SF_BYTES, gain, restore, free_addr, True)
                if cutlass.const_expr(not self.two_z_bars):
                    _release_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        _notify(bar + self.z_ready + tile, Int32(0))
            if cutlass.const_expr(self.unroll_zsmem):
                for tile_off in cutlass.range_constexpr(2):
                    tile = self.z_tmem + tile_off
                    phase = (seq ^ tile) & 1
                    _wait(bar + self.acc_ready, phase)
                    tcgen05_fence_after()
                    sc0 = scale_base + tile * (4 * _SF_BYTES)
                    self._epilogue_swiglu(tm, sm_z_even + tile_off * _A_BYTES, sc0, gain, restore, free_addr, False)
                    _wait(bar + self.acc_ready + 1, phase)
                    tcgen05_fence_after()
                    self._epilogue_swiglu(
                        tm, sm_z_odd + tile_off * _A_BYTES, sc0 + 2 * _SF_BYTES, gain, restore, free_addr, False
                    )
                    if cutlass.const_expr(self.defer_tmem_st_wait and tile_off == 0):
                        _asm("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;", "")
                    _release_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        _notify(bar + self.z_ready + tile_off, Int32(0))
            else:
                for tile_off in cutlass.range(self.z_smem_strips, unroll=1):
                    tile = self.z_tmem + tile_off
                    phase = (seq ^ tile) & 1
                    _wait(bar + self.acc_ready, phase)
                    tcgen05_fence_after()
                    sc0 = scale_base + tile * (4 * _SF_BYTES)
                    self._epilogue_swiglu(tm, sm_z_even + tile_off * _A_BYTES, sc0, gain, restore, free_addr, False)
                    _wait(bar + self.acc_ready + 1, phase)
                    tcgen05_fence_after()
                    self._epilogue_swiglu(
                        tm, sm_z_odd + tile_off * _A_BYTES, sc0 + 2 * _SF_BYTES, gain, restore, free_addr, False
                    )
                    if cutlass.const_expr(not self.two_z_bars):
                        _release_smem()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            _notify(bar + self.z_ready + tile, Int32(0))
                    else:
                        if tile == 6:
                            if cutlass.const_expr(self.defer_tmem_st_wait):
                                _asm("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;", "")
                            _release_smem()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _notify(bar + self.z_ready, Int32(0))
                        elif tile == 7:
                            _release_smem()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                _notify(bar + self.z_ready + 1, Int32(0))
            if cutlass.const_expr(self.unroll_fc2_prefetch):
                _wait(bar + self.acc_ready, seq & 1)
                tcgen05_fence_after()
                if cutlass.const_expr(self.use_ldred_int8):
                    v0, r0_0, r0_1 = read_16rows_maxabs_sm103(tm)
                else:
                    v0 = _read_16rows(tm)
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free, Int32(0))
                if row0 < valid:
                    if cutlass.const_expr(self.use_ldred_int8):
                        r_idx = Int64(first + first_row)
                        write_pair_oai_int8_b64_bf16_sm103(
                            v0,
                            r0_0,
                            r0_1,
                            prob,
                            out_base + r_idx * self.dim + col0,
                            out_sf_base + r_idx * 16 + wg * 2,
                            valid - first_row,
                            self.dim,
                            lane,
                        )
                    elif cutlass.const_expr(self.out_int8):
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
                        _write_pair_oai_streamed(v0, prob, out0, valid - first_row, self.dim)
                n_exp, n_first, n_valid = self._read_item(bar, meta, seq + 1)
                if cutlass.const_expr(self.drop_zfree):
                    # Acquire cluster-wide completion of all FC2 Z reads BEFORE STG.256 (zero z_free STG drain).
                    _spin_then_cluster_acquire(bar + self.acc_ready + 1, seq & 1)
                else:
                    _wait(bar + self.acc_ready + 1, seq & 1)
                tcgen05_fence_after()
                if cutlass.const_expr(self.use_ldred_int8):
                    v1, r1_0, r1_1 = read_16rows_maxabs_sm103(tm)
                else:
                    v1 = _read_16rows(tm)
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free, Int32(0))
                if row0 < valid:
                    if cutlass.const_expr(self.use_ldred_int8):
                        r_idx = Int64(first + first_row)
                        write_pair_oai_int8_b64_bf16_sm103(
                            v1,
                            r1_0,
                            r1_1,
                            prob,
                            out_base + r_idx * self.dim + (self.n + col0),
                            out_sf_base + r_idx * 16 + (4 + wg) * 2,
                            valid - first_row,
                            self.dim,
                            lane,
                        )
                    elif cutlass.const_expr(self.out_int8):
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
                        _write_pair_oai_streamed(v1, prob, out1, valid - first_row, self.dim)
                seq += 1
                expert, first, valid = n_exp, n_first, n_valid
            else:
                for i in cutlass.range_constexpr(self.fc2_steps):
                    _wait(bar + self.acc_ready + i, seq & 1)
                    tcgen05_fence_after()
                    if cutlass.const_expr(self.use_ldred_int8):
                        values, r_0, r_1 = read_16rows_maxabs_sm103(tm)
                    else:
                        values = _read_16rows(tm)
                    tcgen05_fence_before()
                    with cute.arch.elect_one():
                        _notify(bar + self.acc_free, Int32(0))
                    if row0 < valid:
                        if cutlass.const_expr(self.use_ldred_int8):
                            r_idx = Int64(first + first_row)
                            write_pair_oai_int8_b64_bf16_sm103(
                                values,
                                r_0,
                                r_1,
                                prob,
                                out_base + r_idx * self.dim + (i * self.n + col0),
                                out_sf_base + r_idx * 16 + (i * 4 + wg) * 2,
                                valid - first_row,
                                self.dim,
                                lane,
                            )
                        elif cutlass.const_expr(self.out_int8):
                            r_idx = Int64(first + first_row)
                            write_pair_oai_int8_b64_bf16(
                                values,
                                prob,
                                out_base + r_idx * self.dim + (i * self.n + col0),
                                out_sf_base + r_idx * 16 + (i * 4 + wg) * 2,
                                valid - first_row,
                                self.dim,
                                lane,
                            )
                        else:
                            out = out_base + (Int64(first + first_row) * self.dim + (i * self.n + col0)) * 2
                            _write_pair_oai_streamed(values, prob, out, valid - first_row, self.dim)
                seq += 1
                expert, first, valid = self._read_item(bar, meta, seq)
        if cutlass.const_expr(not self.drop_zfree):
            if seq > 0:
                _wait(bar + self.z_free, (seq - 1) & 1)


__all__ = ["GroupedNvfp4K96Tanh", "pack_grouped_n256"]
