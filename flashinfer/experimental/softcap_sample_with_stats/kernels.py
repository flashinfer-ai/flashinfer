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

Fused softcap + softmax statistics + Gumbel-max sampling over a 262144-column vocabulary, as
one persistent CuTe-DSL kernel for SM90 (H100 / H200).

Layout: a cooperative launch of G row groups x CN=8 CTAs (one 1024-thread CTA per SM,
G = min(R, #SMs // 8): 128 of an H200's 132 SMs). A group owns one row at a time (each CTA a
contiguous 1/8 of V) and walks rows persistently, staging the next row's bf16 logits with
cp.async. Each thread owns 32 columns (4 chunks of 8); their exps stay in a shared-memory ring
until the bf16 probabilities are stored, so HBM sees each logit read once and each probability
written once.

Per row:
  ref     warp maximum of y: each thread's y_max from the max.bf16x2 maximum of its 32 logits
          (same op sequence as the per-column softcap, so maximal columns get d = y - ref == 0
          exactly), then redux.sync max over the warp.
  columns y = cap*inv*log2(e)*tanh.approx(l/cap), e = 2^(y - ref), z += e, s += (y-ref)*e,
          argmax key min(bits(d) + slot), Philox4x32-10 (one call per 4 columns) -> log2(u) ->
          Gumbel key max(bits(e / -log2 u) with (31 - slot) in its low 5 bits).
  reduce  warp (redux keys, shuffle sums) -> CTA (smem, reducer warp) -> group: each CTA writes
          one record of (value, tag) 64-bit words to global memory; one poller warp per CTA
          collects the group's 8 records of the row into shared memory behind an mbarrier.
  slots   warp partials and the record copy are double-buffered by row parity; reuse is ordered
          by mbarriers: [p] (reducer: partials consumed + poller: records copied) is waited on by
          every warp before its next partial write of that parity, and [2 + p] (one arrival per
          warp after reading the copy) is waited on by the poller before overwriting it.
  finish  after three chunks of the next row (5-slot exp ring + 2 chunks held in registers):
          M, Z from the 8 records; p = e * 2^(ref - M) / Z -> bf16 -> 16-byte stores; rank 0
          writes argmax / sample / entropy. A second per-request kernel exits immediately for
          t >= 0.25 and recomputes only cold-request entropy with the ex2 + rcp softcap identity.
  release the record of row iteration `it` carries the tag it + 1. The CTA that finishes last
          (an acq_rel completion counter in the workspace) zeroes every record and the counter,
          so each launch starts from a zeroed workspace and needs no host-side epoch: launches
          can be replayed from a CUDA graph.

Up to four helper CTAs run a two-pass row kernel on the SMs the cooperative grid leaves idle,
overlapped with it by programmatic dependent launch.
"""

import math

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

V = 262144
CN = 8  # CTAs per row group
SLICE = V // CN  # 32768 columns per CTA
NT = 1024  # threads per CTA
NW = NT // 32  # warps per CTA
CH = 8  # columns per 16-byte chunk
NCH = SLICE // (NT * CH)  # chunks per thread (4)
LOG2E = 1.4426950408889634

PHILOX_A = 0xD2511F53
PHILOX_B = 0xCD9E8D57
PHILOX_KA = 0x9E3779B9
PHILOX_KB = 0xBB67AE85


def _f32hex(v):
    import struct

    return "0f%08X" % struct.unpack("<I", struct.pack("<f", v))[0]


def _asm(ret_types, args, text, cons, side=False, loc=None, ip=None):
    if ret_types is None:
        llvm.inline_asm(
            None,
            args,
            text,
            cons,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return None
    if len(ret_types) == 1:
        return llvm.inline_asm(
            ret_types[0],
            args,
            text,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    res = llvm.inline_asm(
        llvm.StructType.get_literal(ret_types),
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        llvm.extractvalue(t, res, [i], loc=loc, ip=ip) for i, t in enumerate(ret_types)
    ]


# ----------------------------------------------------------------------------------------------
# PTX helpers
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def st_v4(
    addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None
):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def softcap8(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    rcap: Float32,
    kk: Float32,
    *,
    loc=None,
    ip=None,
):
    """8 packed bf16 logits -> y = K * tanh.approx(l / cap)."""
    lines = ["{", ".reg .b32 t<8>;", ".reg .f32 a<8>;"]
    for i in range(4):
        lines.append(f"shl.b32 t{2 * i}, ${8 + i}, 16;")
        lines.append(f"and.b32 t{2 * i + 1}, ${8 + i}, 0xFFFF0000;")
    for j in range(8):
        lines.append(f"mov.b32 a{j}, t{j};")
        lines.append(f"mul.rn.f32 a{j}, a{j}, $12;")
        lines.append(f"tanh.approx.f32 a{j}, a{j};")
        lines.append(f"mul.rn.f32 ${j}, a{j}, $13;")
    lines.append("}")
    r = _asm(
        [T.f32()] * 8,
        [Uint32(x).ir_value(loc=loc, ip=ip) for x in (w0, w1, w2, w3)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (rcap, kk)],
        "\n".join(lines),
        ",".join(["=f"] * 8 + ["r"] * 4 + ["f"] * 2),
        loc=loc,
        ip=ip,
    )
    return [Float32(v) for v in r]


@dsl_user_op
def softcap8_exact(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    c2: Float32,
    kk: Float32,
    m2k: Float32,
    *,
    loc=None,
    ip=None,
):
    lines = ["{", ".reg .b32 t<8>;", ".reg .f32 a<8>;"]
    for i in range(4):
        lines.append(f"shl.b32 t{2 * i}, ${8 + i}, 16;")
        lines.append(f"and.b32 t{2 * i + 1}, ${8 + i}, 0xFFFF0000;")
    for j in range(8):
        lines.append(f"mov.b32 a{j}, t{j};")
        lines.append(f"mul.rn.f32 a{j}, a{j}, $12;")
        lines.append(f"ex2.approx.ftz.f32 a{j}, a{j};")
        lines.append(f"add.rn.f32 a{j}, a{j}, 0f3F800000;")
        lines.append(f"rcp.approx.ftz.f32 a{j}, a{j};")
        lines.append(f"fma.rn.f32 ${j}, a{j}, $14, $13;")
    lines.append("}")
    r = _asm(
        [T.f32()] * 8,
        [Uint32(x).ir_value(loc=loc, ip=ip) for x in (w0, w1, w2, w3)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (c2, kk, m2k)],
        "\n".join(lines),
        ",".join(["=f"] * 8 + ["r"] * 4 + ["f"] * 3),
        loc=loc,
        ip=ip,
    )
    return [Float32(v) for v in r]


def _philox_ptx(cin, keys0, keys1, outs):
    """Philox4x32-10 on counter (cin, 0, 0, 0); keys0[r], keys1[r] are round r's key words
    (k0 + r * 0x9E3779B9, k1 + r * 0xBB67AE85). Emits PTX using regs c0..c3, l0, l1, h0, h1."""
    # Exact round-zero specialization: the input counter is (cin,0,0,0) and seed < 2^31 makes
    # key1[0] = seed >> 32 = 0, so the second multiply and both xor chains collapse to moves.
    L = [
        f"mul.wide.u32 w0, {cin}, {PHILOX_A};",
        "mov.b64 {l0, h0}, w0;",
        f"mov.b32 c0, {keys0[0]};",
        "mov.b32 c1, 0;",
        "mov.b32 c2, h0;",
        "mov.b32 c3, l0;",
    ]
    for rnd in range(1, 10):
        L.append(f"mul.wide.u32 w0, c0, {PHILOX_A};")
        L.append(f"mul.wide.u32 w1, c2, {PHILOX_B};")
        L.append("mov.b64 {l0, h0}, w0;")
        L.append("mov.b64 {l1, h1}, w1;")
        L.append("xor.b32 c0, h1, c1;")
        L.append(f"xor.b32 c0, c0, {keys0[rnd]};")
        L.append("xor.b32 c2, h0, c3;")
        L.append(f"xor.b32 c2, c2, {keys1[rnd]};")
        L.append("mov.b32 c1, l1;")
        L.append("mov.b32 c3, l0;")
    for i in range(4):
        L.append(f"mov.b32 {outs[i]}, c{i};")
    return L


# log2(u) for one Philox output word g0 (Triton uint_to_uniform_float + clamp), L <= 0.
_C1 = 1.0 / math.log(2.0)
_LOG2U_TAIL = [
    # o -> int32 fold -> u = float(i) * 4.6566127342e-10f (0x2FFFFFFF, one ulp below 2^-31), clamped
    "shr.u32 g1, g0, 31;",
    "add.s32 g1, g1, g0;",  # o<0: o+1 = -(~o), so |float(o+1)| == float(~o) exactly
    "cvt.rn.f32.s32 u, g1;",
    "abs.f32 u, u;",
    # Bit-identical to max(RN(u*c), 1e-20): nonzero integer u*c is a multiple of 2^-55 and never
    # a rounding midpoint, while adding 1e-20 supplies the clamp exactly when u is zero.
    "fma.rn.f32 u, u, 0f2FFFFFFF, 0f1E3CE508;",
    "setp.gt.f32 pp, u, 0f3F7E0000;",
    "lg2.approx.ftz.f32 lu, u;",
    # near one, lg2.approx has poor relative accuracy: log2(u) ~= (u-1)/ln(2) (one predicated FMA)
    f"@pp fma.rn.f32 lu, u, {_f32hex(_C1)}, {_f32hex(-_C1)};",
]


@dsl_user_op
def ex2(a: Float32, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lg2(a: Float32, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [
                Float32(hi).ir_value(loc=loc, ip=ip),
                Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f2u(a: Float32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u2f(a: Uint32, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Uint32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_v4(laddr: Int32, *, loc=None, ip=None):
    r = _asm(
        [T.i32()] * 4,
        [Int32(laddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        side=True,
        loc=loc,
        ip=ip,
    )
    return [Uint32(v) for v in r]


@dsl_user_op
def ld_shared_v2(laddr: Int32, *, loc=None, ip=None):
    r = _asm(
        [T.i32()] * 2,
        [Int32(laddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
        side=True,
        loc=loc,
        ip=ip,
    )
    return [Uint32(v) for v in r]


@dsl_user_op
def st_shared_v4(
    laddr: Int32, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None
):
    _asm(
        None,
        [Int32(laddr).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v2(laddr: Int32, a: Uint32, b: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [
            Int32(laddr).ir_value(loc=loc, ip=ip),
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_i64(addr: Int64, v: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v).ir_value(loc=loc, ip=ip)],
        "st.global.b64 [$0], $1;",
        "l,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_f32(addr: Int64, v: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_f32(addr: Int64, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_v4(addr: Int64, *, loc=None, ip=None):
    r = _asm(
        [T.i32()] * 4,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Uint32(v) for v in r]


@dsl_user_op
def ld_shared_f32(addr: Int32, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            side=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_f32(addr: Int32, v: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async16(saddr: Int32, gaddr: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.wait_group 0;", "", loc=loc, ip=ip)


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.commit_group;", "", loc=loc, ip=ip)


@dsl_user_op
def cp_async_wait(n: int, *, loc=None, ip=None):
    _asm(None, [], f"cp.async.wait_group {n};", "", loc=loc, ip=ip)


@dsl_user_op
def ld_global_u32(addr: Int64, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            side=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_u32(addr: Int64, v: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_add_acq_rel_u32(addr: Int64, v: Uint32, *, loc=None, ip=None):
    """GPU-scope acq_rel atomic add; returns the previous value."""
    return Uint32(
        _asm(
            [T.i32()],
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            side=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_u32(addr: Int32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_u32(addr: Int32, v: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


def _round_keys(rk, pSeed, seed_from_tensor):
    """Philox4x32-10 round keys (k0 + r * 0x9E3779B9, k1 + r * 0xBB67AE85) for key = (seed, 0).

    Host seed: the 20 words are launch parameters (constant bank). Device seed: k0 is the low
    32 bits of the int64 at pSeed, read once per thread; the k1 words are compile-time constants.
    Index 10 (round 0's k1 = 0) is never read: the round-zero Philox step is specialized for it.
    """
    if const_expr(seed_from_tensor):
        k0 = ld_global_u32(pSeed)
        return (
            [k0 + Uint32((r * PHILOX_KA) & 0xFFFFFFFF) for r in range(10)]
            + [Uint32(0)]
            + [Uint32((r * PHILOX_KB) & 0xFFFFFFFF) for r in range(1, 10)]
        )
    return [Uint32(rk[i]) for i in range(20)]


@dsl_user_op
def gumbel_L4(cnt: Uint32, rk, *, loc=None, ip=None):
    """Philox4x32-10 at counter cnt (round keys rk[0:10] / rk[10:20]) -> 4 uniforms u ->
    L = log2(u) <= 0, with a linear near-one correction for lg2.approx."""
    L = [
        "{",
        ".reg .b32 c0, c1, c2, c3, l0, l1, h0, h1, g0, g1;",
        ".reg .b64 w0, w1;",
        ".reg .f32 u, lu;",
        ".reg .pred pp;",
    ]
    L += _philox_ptx(
        "$4",
        [f"${5 + r}" for r in range(10)],
        [None] + [f"${14 + r}" for r in range(1, 10)],
        ["c0", "c1", "c2", "c3"],
    )
    for j in range(4):
        L.append(f"mov.b32 g0, c{j};")
        L += _LOG2U_TAIL
        L.append(f"mov.f32 ${j}, lu;")
    L.append("}")
    r = _asm(
        [T.f32()] * 4,
        [Uint32(cnt).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in rk[:10]]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in rk[11:]],
        "\n".join(L),
        ",".join(["=f"] * 4 + ["r"] * 20),
        loc=loc,
        ip=ip,
    )
    return [Float32(v) for v in r]


@dsl_user_op
def bmax2(a: Uint32, b: Uint32, *, loc=None, ip=None):
    """packed bf16x2 max"""
    return Uint32(
        _asm(
            [T.i32()],
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "max.bf16x2 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def softcap_ref(w: Uint32, rcap: Float32, kk: Float32, *, loc=None, ip=None):
    """y of the larger of the two packed bf16 logits of w, with exactly softcap8's operations."""
    return Float32(
        _asm(
            [T.f32()],
            [Uint32(w).ir_value(loc=loc, ip=ip)]
            + [Float32(x).ir_value(loc=loc, ip=ip) for x in (rcap, kk)],
            "{\n.reg .b32 t0, t1;\n.reg .f32 a, b;\n"
            "shl.b32 t0, $1, 16;\nand.b32 t1, $1, 0xFFFF0000;\n"
            "mov.b32 a, t0;\nmov.b32 b, t1;\nmax.f32 a, a, b;\n"
            "mul.rn.f32 a, a, $2;\ntanh.approx.f32 a, a;\n"
            "mul.rn.f32 $0, a, $3;\n}",
            "=f,r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def softcap_raw_direct(raw: Float32, rcap: Float32, kk: Float32, *, loc=None, ip=None):
    """Direct-tanh softcap of a scalar raw maximum, in the same fp32 operation order."""
    return Float32(
        _asm(
            [T.f32()],
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (raw, rcap, kk)],
            "{\n.reg .f32 a;\nmul.rn.f32 a, $1, $2;\n"
            "tanh.approx.f32 a, a;\nmul.rn.f32 $0, a, $3;\n}",
            "=f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def packed_bf16_max_f32(w: Uint32, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Uint32(w).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 lo, hi;\n.reg .f32 a, b;\n"
            "shl.b32 lo, $1, 16;\nand.b32 hi, $1, 0xffff0000;\n"
            "mov.b32 a, lo;\nmov.b32 b, hi;\nmax.f32 $0, a, b;\n}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def softcap_raw_exact(
    raw: Float32, c2: Float32, kk: Float32, m2k: Float32, *, loc=None, ip=None
):
    return Float32(
        _asm(
            [T.f32()],
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (raw, c2, kk, m2k)],
            "{\n.reg .f32 a;\nmul.rn.f32 a, $1, $2;\n"
            "ex2.approx.ftz.f32 a, a;\nadd.rn.f32 a, a, 0f3f800000;\n"
            "rcp.approx.ftz.f32 a, a;\nfma.rn.f32 $0, a, $4, $3;\n}",
            "=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fix_owned_max_precomputed(
    z: Float32,
    s: Float32,
    delta: Float32,
    e: Float32,
    col: Int32,
    winner: Int32,
    temp: Float32,
    *,
    loc=None,
    ip=None,
):
    """Replace one direct maximum's contribution using its already-issued exact-softcap exp."""
    r = _asm(
        [T.f32(), T.f32()],
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (z, s, delta, e)]
        + [Int32(x).ir_value(loc=loc, ip=ip) for x in (col, winner)]
        + [Float32(temp).ir_value(loc=loc, ip=ip)],
        "{\n.reg .f32 zn, sn;\n.reg .pred p, q;\n"
        "add.rn.f32 zn, $5, -1.0;\nadd.rn.f32 zn, $2, zn;\n"
        "fma.rn.f32 sn, $4, $5, $3;\nsetp.ne.f32 q, $8, 0f00000000;\n"
        "setp.eq.and.s32 p, $6, $7, q;\n"
        "selp.f32 $0, zn, $2, p;\nselp.f32 $1, sn, $3, p;\n}",
        "=f,=f,f,f,f,f,r,r,f",
        loc=loc,
        ip=ip,
    )
    return Float32(r[0]), Float32(r[1])


@dsl_user_op
def store_owned_exp(
    aE: Int32,
    sb0: Int32,
    amk: Uint32,
    col: Int32,
    winner: Int32,
    efix: Float32,
    temp: Float32,
    *,
    loc=None,
    ip=None,
):
    """Update the deferred exp-ring element belonging to the warp's corrected maximum."""
    _asm(
        None,
        [
            Int32(aE).ir_value(loc=loc, ip=ip),
            Int32(sb0).ir_value(loc=loc, ip=ip),
            Uint32(amk).ir_value(loc=loc, ip=ip),
            Int32(col).ir_value(loc=loc, ip=ip),
            Int32(winner).ir_value(loc=loc, ip=ip),
            Float32(efix).ir_value(loc=loc, ip=ip),
            Float32(temp).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .b32 slot, ch, elem, half, ring, off, addr;\n.reg .pred p, q;\n"
        "and.b32 slot, $2, 31;\nshr.u32 ch, slot, 3;\nand.b32 elem, slot, 7;\n"
        "shr.u32 half, elem, 2;\nand.b32 elem, elem, 3;\nadd.s32 ring, $1, ch;\n"
        f"setp.ge.s32 p, ring, {NSE};\n@p sub.s32 ring, ring, {NSE};\n"
        f"mul.lo.s32 off, ring, {2 * NT * 16};\nmad.lo.s32 off, half, {NT * 16}, off;\n"
        "mad.lo.s32 off, elem, 4, off;\nadd.s32 addr, $0, off;\n"
        "setp.eq.s32 p, $3, $4;\nsetp.ne.f32 q, $6, 0f00000000;\nand.pred p, p, q;\n"
        "@p st.shared.f32 [addr], $5;\n}",
        "r,r,r,r,r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def amkey_min(key: Uint32, d: Float32, idx: int, *, loc=None, ip=None):
    """min(key, bits(d) + idx) as unsigned: d == +0 (an element equal to the thread maximum) gives
    the key idx, every d < 0 gives a key >= 2^31, so the minimum is the lowest index at the max."""
    return Uint32(
        _asm(
            [T.i32()],
            [Uint32(key).ir_value(loc=loc, ip=ip), Float32(d).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nmov.b32 t, $2;\n"
            f"add.u32 t, t, {idx};\nmin.u32 $0, $1, t;\n}}",
            "=r,r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def skey(e: Float32, L: Float32, idx: int, *, loc=None, ip=None):
    """Gumbel-max key of one column: ratio q = e / (-L) = 2^(y - ref) / E' >= 0 with its low 5 bits
    replaced by (31 - idx), so the unsigned maximum over keys selects the largest ratio and, among
    ratios equal to within 2^-18 relative, the lowest column."""
    return Uint32(
        _asm(
            [T.i32()],
            [Float32(e).ir_value(loc=loc, ip=ip), Float32(L).ir_value(loc=loc, ip=ip)],
            "{\n.reg .f32 r;\n.reg .b32 t;\n"
            "rcp.approx.ftz.f32 r, $2;\nmul.f32 r, $1, r;\nneg.f32 r, r;\n"
            "mov.b32 t, r;\n"
            f"and.b32 t, t, 0xFFFFFFE0;\nor.b32 $0, t, {31 - idx};\n}}",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def umax2(a: Uint32, b: Uint32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
            "max.u32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def umax3(a: Uint32, b: Uint32, c: Uint32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c)],
            "{\n.reg .b32 t;\nmax.u32 t, $1, $2;\nmax.u32 $0, t, $3;\n}",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_tagged3(
    addr: Int64, a: Uint32, b: Uint32, c: Uint32, tag: Uint32, *, loc=None, ip=None
):
    """Three (value, tag) 64-bit words at addr (16-byte aligned): each word is written by one
    naturally aligned 64-bit access, so a reader that sees the tag also sees its value."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, tag)],
        "{\n.reg .b64 x, y, z;\nmov.b64 x, {$1, $4};\nmov.b64 y, {$2, $4};\n"
        "mov.b64 z, {$3, $4};\nst.volatile.global.v2.b64 [$0], {x, y};\n"
        "st.volatile.global.b64 [$0+16], z;\n}",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_tagged6(addr: Int64, tag: Uint32, *, loc=None, ip=None):
    """Poll a 64-byte record of six (value, tag) words until every tag matches; return values."""
    r = _asm(
        [T.i32()] * 6,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(tag).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 t0, t1, t2, t3, t4, t5;\n.reg .b64 x0, x1, x2, x3, x4, x5;\n"
        ".reg .pred p;\n"
        "LAB_TW_${:uid}:\n"
        "ld.volatile.global.v2.b64 {x0, x1}, [$6];\n"
        "ld.volatile.global.b64 x2, [$6+16];\n"
        "ld.volatile.global.v2.b64 {x3, x4}, [$6+32];\n"
        "ld.volatile.global.b64 x5, [$6+48];\n"
        "mov.b64 {$0, t0}, x0;\nmov.b64 {$1, t1}, x1;\nmov.b64 {$2, t2}, x2;\n"
        "mov.b64 {$3, t3}, x3;\nmov.b64 {$4, t4}, x4;\nmov.b64 {$5, t5}, x5;\n"
        "setp.eq.u32 p, t0, $7;\nsetp.eq.and.u32 p, t1, $7, p;\n"
        "setp.eq.and.u32 p, t2, $7, p;\nsetp.eq.and.u32 p, t3, $7, p;\n"
        "setp.eq.and.u32 p, t4, $7, p;\nsetp.eq.and.u32 p, t5, $7, p;\n"
        "@p bra LAB_TD_${:uid};\n"
        "nanosleep.u32 32;\n"
        "bra LAB_TW_${:uid};\n"
        "LAB_TD_${:uid}:\n}",
        "=r,=r,=r,=r,=r,=r,l,r",
        side=True,
        loc=loc,
        ip=ip,
    )
    return [Uint32(v) for v in r]


@dsl_user_op
def rcp(a: Float32, *, loc=None, ip=None):
    return Float32(
        _asm(
            [T.f32()],
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def eq_or_max(v: Float32, m: Float32, i: Int32, *, loc=None, ip=None):
    """(v == m) ? i : INT_MAX"""
    return Int32(
        _asm(
            [T.i32()],
            [
                Float32(v).ir_value(loc=loc, ip=ip),
                Float32(m).ir_value(loc=loc, ip=ip),
                Int32(i).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.eq.f32 p, $1, $2;\n"
            "selp.b32 $0, $3, 2147483647, p;\n}",
            "=r,f,f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def udiv_magic(n: Int32, m: Uint32, b: Uint32, *, loc=None, ip=None):
    """n // canvas_len via a host-built unsigned reciprocal; exact for 0 <= n < 2^16."""
    return Int32(
        _asm(
            [T.i32()],
            [
                Int32(n).ir_value(loc=loc, ip=ip),
                Uint32(m).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .u32 q;\nmul.hi.u32 q, $1, $2;\nmad.lo.u32 $0, $1, $3, q;\n}",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def udiv(n: Int32, d: Int32, rd: Float32, *, loc=None, ip=None):
    """n // d for 0 <= n < 2^24, d >= 1 (rd = 1/d in fp32): float estimate + exact correction."""
    return Int32(
        _asm(
            [T.i32()],
            [
                Int32(n).ir_value(loc=loc, ip=ip),
                Int32(d).ir_value(loc=loc, ip=ip),
                Float32(rd).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .f32 f;\n.reg .s32 q, r;\n.reg .pred p;\n"
            "cvt.rn.f32.s32 f, $1;\nmul.f32 f, f, $3;\ncvt.rzi.s32.f32 q, f;\n"
            "mul.lo.s32 r, q, $2;\nsub.s32 r, $1, r;\n"
            "setp.lt.s32 p, r, 0;\n@p add.s32 q, q, -1;\n@p add.s32 r, r, $2;\n"
            "setp.ge.s32 p, r, $2;\n@p add.s32 q, q, 1;\n"
            "mov.s32 $0, q;\n}",
            "=r,r,r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mbar_wait_sleep(addr: Int32, parity: Int32, *, loc=None, ip=None):
    """mbarrier parity wait: non-blocking test + short sleep between polls."""
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred P1;\nLAB_WAIT_${:uid}:\n"
        "mbarrier.test_wait.parity.shared::cta.b64 P1, [$0], $1;\n"
        "@P1 bra.uni LAB_DONE_${:uid};\n"
        "nanosleep.u32 192;\n"
        "bra.uni LAB_WAIT_${:uid};\n"
        "LAB_DONE_${:uid}:\n}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def warp_max_f32(v: Float32, *, loc=None, ip=None):
    """Warp-wide float max via redux.sync on an order-preserving signed-int encoding."""
    return Float32(
        _asm(
            [T.f32()],
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .s32 i, t, m;\nmov.b32 i, $1;\nshr.s32 t, i, 31;\n"
            "and.b32 t, t, 2147483647;\nxor.b32 i, i, t;\n"
            "redux.sync.max.s32 m, i, 0xffffffff;\nshr.s32 t, m, 31;\n"
            "and.b32 t, t, 2147483647;\nxor.b32 m, m, t;\nmov.b32 $0, m;\n}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_max_u32(v: Uint32, *, loc=None, ip=None):
    return Uint32(
        _asm(
            [T.i32()],
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_max_nonneg_f32(v: Float32, *, loc=None, ip=None):
    """Warp max for finite nonnegative fp32 values, whose unsigned bit order is numeric order."""
    return Float32(
        _asm(
            [T.f32()],
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 i;\nmov.b32 i, $1;\n"
            "redux.sync.max.u32 i, i, 0xffffffff;\nmov.b32 $0, i;\n}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_sum_fx(z: Float32, s: Float32, *, loc=None, ip=None):
    """Warp sums in 2^-21 fixed point using Hopper redux.sync.add."""
    r = _asm(
        [T.f32(), T.f32()],
        [Float32(z).ir_value(loc=loc, ip=ip), Float32(s).ir_value(loc=loc, ip=ip)],
        "{\n.reg .f32 a, b;\n.reg .b32 i, j, si, sj;\n"
        "mul.rn.f32 a, $2, 0f4A000000;\nmul.rn.f32 b, $3, 0f4A000000;\n"
        "cvt.rni.u32.f32 i, a;\ncvt.rni.s32.f32 j, b;\n"
        "redux.sync.add.u32 si, i, 0xffffffff;\nredux.sync.add.s32 sj, j, 0xffffffff;\n"
        "cvt.rn.f32.u32 a, si;\ncvt.rn.f32.s32 b, sj;\n"
        "mul.rn.f32 $0, a, 0f35000000;\nmul.rn.f32 $1, b, 0f35000000;\n}",
        "=f,=f,f,f",
        loc=loc,
        ip=ip,
    )
    return Float32(r[0]), Float32(r[1])


@dsl_user_op
def amcol(amk: Uint32, col_base: Int32, *, loc=None, ip=None):
    """column of the argmax key's slot, or INT_MAX when the thread holds no d == 0 column
    (key >= 2^31): slot s -> col_base + (s >> 3) * NT * CH + (s & 7)"""
    return Int32(
        _asm(
            [T.i32()],
            [
                Uint32(amk).ir_value(loc=loc, ip=ip),
                Int32(col_base).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b32 s, h, l;\n.reg .pred p;\n"
            "and.b32 s, $1, 31;\nshr.u32 h, s, 3;\nand.b32 l, s, 7;\n"
            f"mad.lo.s32 h, h, {NT * CH}, l;\nadd.s32 h, h, $2;\n"
            "setp.lt.u32 p, $1, 0x80000000;\nselp.b32 $0, h, 2147483647, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def max_idx(a: Float32, ia: int, b: Float32, ib: int, *, loc=None, ip=None):
    r = _asm(
        [T.f32(), T.i32()],
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ge.f32 p, $2, $3;\nselp.f32 $0, $2, $3, p;\n"
        f"selp.b32 $1, {ia}, {ib}, p;\n}}",
        "=f,=r,f,f",
        loc=loc,
        ip=ip,
    )
    return Float32(r[0]), Int32(r[1])


@dsl_user_op
def max_idx_v(a: Float32, ia: Int32, b: Float32, ib: Int32, *, loc=None, ip=None):
    r = _asm(
        [T.f32(), T.i32()],
        [
            Float32(a).ir_value(loc=loc, ip=ip),
            Int32(ia).ir_value(loc=loc, ip=ip),
            Float32(b).ir_value(loc=loc, ip=ip),
            Int32(ib).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .pred p;\nsetp.ge.f32 p, $2, $4;\nselp.f32 $0, $2, $4, p;\n"
        "selp.b32 $1, $3, $5, p;\n}",
        "=f,=r,f,r,f,r",
        loc=loc,
        ip=ip,
    )
    return Float32(r[0]), Int32(r[1])


@dsl_user_op
def ratio_pick(
    ea: Float32, Ea: Float32, ia, eb: Float32, Eb: Float32, ib, *, loc=None, ip=None
):
    """Select the larger e/E by cross multiplication; the first operand wins exact ties."""
    ins = [Float32(v).ir_value(loc=loc, ip=ip) for v in (ea, Ea, eb, Eb)]
    cons = ["=f", "=f", "=r", "f", "f", "f", "f"]

    def iop(v, n):
        if isinstance(v, int):
            return str(v)
        ins.append(Int32(v).ir_value(loc=loc, ip=ip))
        cons.append("r")
        return f"${n}"

    na = iop(ia, len(ins) + 3)
    nb = iop(ib, len(ins) + 3)
    r = _asm(
        [T.f32(), T.f32(), T.i32()],
        ins,
        "{\n.reg .pred p;\n.reg .f32 a, b;\nmul.rn.f32 a, $3, $6;\n"
        "mul.rn.f32 b, $5, $4;\nsetp.ge.f32 p, a, b;\n"
        "selp.f32 $0, $3, $5, p;\nselp.f32 $1, $4, $6, p;\n"
        f"selp.b32 $2, {na}, {nb}, p;\n}}",
        ",".join(cons),
        loc=loc,
        ip=ip,
    )
    return Float32(r[0]), Float32(r[1]), Int32(r[2])


@dsl_user_op
def softmax_combine(
    m: Float32,
    z: Float32,
    s: Float32,
    mo: Float32,
    zo: Float32,
    so: Float32,
    *,
    loc=None,
    ip=None,
):
    r = _asm(
        [T.f32()] * 5,
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (m, z, s, mo, zo, so)],
        "{\n.reg .f32 mn, da, db, a, b, t;\nmax.f32 mn, $5, $8;\n"
        "sub.f32 da, $5, mn;\nsub.f32 db, $8, mn;\n"
        "ex2.approx.ftz.f32 a, da;\nex2.approx.ftz.f32 b, db;\n"
        "fma.rn.f32 t, da, $6, $7;\nmul.f32 t, t, a;\n"
        "fma.rn.f32 $2, db, $9, $10;\nfma.rn.f32 $2, $2, b, t;\n"
        "mul.f32 t, $6, a;\nfma.rn.f32 $1, $9, b, t;\n"
        "mov.f32 $0, mn;\nmov.f32 $3, a;\nmov.f32 $4, b;\n}",
        "=f,=f,=f,=f,=f,f,f,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return Float32(r[0]), Float32(r[1]), Float32(r[2]), Float32(r[3]), Float32(r[4])


@dsl_user_op
def upd_gt_idx(v: Float32, best: Float32, bi: Int32, ni: Int32, *, loc=None, ip=None):
    return Int32(
        _asm(
            [T.i32()],
            [
                Float32(v).ir_value(loc=loc, ip=ip),
                Float32(best).ir_value(loc=loc, ip=ip),
                Int32(bi).ir_value(loc=loc, ip=ip),
                Int32(ni).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.gt.f32 p, $1, $2;\nselp.b32 $0, $4, $3, p;\n}",
            "=r,f,f,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_min_s32(v: Int32, *, loc=None, ip=None):
    """Warp-wide signed-int minimum via Hopper's redux.sync collective."""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(v).ir_value(loc=loc, ip=ip)],
            "redux.sync.min.s32 $0, $1, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


def _shfl_f(v, off):
    return cute.arch.shuffle_sync_bfly(v, offset=off)


# ----------------------------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------------------------
NSE = 5  # exp chunk slots in shared memory (ring over rows: row it, chunk k -> (4 it + k) % 5)
HOLD = (
    1,
    2,
)  # chunks of a row whose exp is held in registers until the previous row is written
FIN = 2  # the previous row is finished (stats + probs) after this chunk of the next row


@cute.kernel
def _rowstats_kernel(
    mL: cute.Tensor,
    mT: cute.Tensor,
    mAm: cute.Tensor,
    mSm: cute.Tensor,
    mEn: cute.Tensor,
    mP: cute.Tensor,
    mX: cute.Tensor,
    mSeed: cute.Tensor,
    R: Int32,
    clm: Uint32,
    clb: Uint32,
    rk,
    c2: Float32,
    caple: Float32,
    ncl: Int32,
    nrec16: Int32,
    seed_from_tensor: cutlass.Constexpr,
):
    # The correction grid reads only immutable inputs until its final entropy store, so release it
    # immediately; its store performs griddepcontrol.wait before overwriting the main result.
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    rank = bid % CN  # column slice of the row
    cid = bid // CN  # row group
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()

    smem = cutlass.utils.SmemAllocator()
    # raw bf16 logits of the next row: slot (k, tidx) holds this thread's chunk k (16 B)
    sR = smem.allocate_tensor(
        Uint32, cute.make_layout((NCH * NT * 4,)), byte_alignment=128
    )
    # unnormalized exps (fp32): a ring of NSE chunk slots of 2 x NT x 16 B (row it, chunk k ->
    # slot (4 it + k) % NSE), half h of thread tidx's chunk at slot*2*NT*16 + h*NT*16 + tidx*16
    sE = smem.allocate_tensor(
        Float32, cute.make_layout((NSE * CH * NT,)), byte_alignment=128
    )
    # last-CTA flag of the workspace release
    sF = smem.allocate_tensor(Uint32, cute.make_layout((4,)), byte_alignment=16)
    # warp partials [2][NW][8] u32
    sW = smem.allocate_tensor(
        Uint32, cute.make_layout((2 * NW * 8,)), byte_alignment=16
    )
    # local copy of the group's records of a row [2 parities][CN][8] u32, filled by one poller warp
    sX = smem.allocate_tensor(
        Uint32, cute.make_layout((2 * CN * 8,)), byte_alignment=16
    )
    # Per-parity (M, 1/Z) computed once by the poller warp after it stages sX.  The existing
    # record-copy reuse acknowledgement protects this scale together with the matching sX slot.
    sScale = smem.allocate_tensor(Uint32, cute.make_layout((2 * 2,)), byte_alignment=16)
    mbar = smem.allocate_array(Int64, num_elems=4)
    aR = sR.iterator.toint() + tidx * 16
    aE = sE.iterator.toint() + tidx * 16
    aW = sW.iterator.toint()
    # group exchange records in global memory: [group][parity][rank] x 64 bytes, six (value, tag)
    # words: (m, z | s, argmax col | sample score, sample col); tag = iteration + 1 (a released
    # workspace is all zero, so no stale record of an earlier launch can match)
    pX0 = mX.iterator.toint()
    pX = pX0 + Int64(cid * (2 * CN * 64))
    aX = sX.iterator.toint()
    aScale = sScale.iterator.toint()
    if tidx == 0:
        # one phase per row of that parity, completed by two arrivals: the reducer once it has
        # consumed the row's warp partials, and the poller once the group records are copied
        cute.arch.mbarrier_init(mbar, 2)
        cute.arch.mbarrier_init(mbar + 1, 2)
        # [2 + p]: the parity's record copy has been read by every warp (one arrival per warp)
        cute.arch.mbarrier_init(mbar + 2, NW)
        cute.arch.mbarrier_init(mbar + 3, NW)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    pL = mL.iterator.toint()
    pP = mP.iterator.toint()
    pT = mT.iterator.toint()
    pAm = mAm.iterator.toint()
    pSm = mSm.iterator.toint()
    pEn = mEn.iterator.toint()

    rcap = c2 * Float32(0.5 / LOG2E)
    col_base = rank * SLICE + tidx * CH  # column of chunk 0 for this thread
    rkv = _round_keys(rk, mSeed.iterator.toint(), seed_from_tensor)

    # prologue: stage the first row's logits, load its temperature
    row0 = cid
    for k in cutlass.range_constexpr(NCH):
        cp_async16(
            aR + k * (NT * 16),
            pL + (Int64(row0) * V + Int64(col_base + k * NT * CH)) * 2,
        )
    cp_async_commit()
    temp_n = ld_global_f32(pT + Int64(udiv_magic(row0, clm, clb)) * 4)

    it = Int32(0)
    temp_prev = Float32(0.0)
    row_prev = Int32(0)
    ref_prev = Float32(0.0)
    sb0 = Int32(0)  # ring slot of chunk 0 of the current row: (4 it) % NSE
    # Loop-carried byte offsets for slots (sb0 + j) % NSE.  The previous row's chunks 0..3
    # occupy o1..o4 while the current row's chunks occupy o0..o3.
    o0 = Int32(0)
    o1 = Int32(1 * 2 * NT * 16)
    o2 = Int32(2 * 2 * NT * 16)
    o3 = Int32(3 * 2 * NT * 16)
    o4 = Int32(4 * 2 * NT * 16)
    for row in cutlass.range(cid, R, ncl):
        temp = temp_n
        nrow = row + ncl
        nrow_c = nrow
        if nrow >= R:
            nrow_c = row  # no next row: harmless reload of this row into the stage
        temp_n = ld_global_f32(pT + Int64(udiv_magic(nrow_c, clm, clb)) * 4)

        tclamp = cute.arch.fmax(temp, Float32(1e-10))
        inv = rcp(tclamp)
        kk = caple * inv
        m2k = kk * Float32(-2.0)
        cnt_base = Uint32(row) * Uint32(V // 4) + Uint32(col_base // 4)
        nrowL = pL + (Int64(nrow_c) * V + Int64(col_base)) * 2

        cp_async_wait_all()

        # Thread reference: the largest y among this thread's 32 columns, from the bf16 maximum of
        # its staged logits (y is computed with the same operations as for the columns, so the
        # maximal columns get d == 0 exactly). Every exp of the row is relative to it.
        wq = [ld_shared_v4(aR + k * (NT * 16)) for k in range(NCH)]
        mw = [bmax2(wq[k][0], wq[k][1]) for k in range(NCH)] + [
            bmax2(wq[k][2], wq[k][3]) for k in range(NCH)
        ]
        mw4 = [bmax2(mw[2 * i], mw[2 * i + 1]) for i in range(4)]
        # warp reference: the warp maximum of the threads' maxima (warp-uniform), so warp
        # partials need no rescaling and Gumbel keys compare directly across the warp; columns
        # more than 126 below it have probabilities < 2^-126 and flush to zero
        wr = bmax2(bmax2(mw4[0], mw4[1]), bmax2(mw4[2], mw4[3]))
        raw_ref = warp_max_f32(packed_bf16_max_f32(wr))
        ref = softcap_raw_direct(raw_ref, rcap, kk)
        ref_exact_lane = Float32(0.0)
        if lane == 0:
            ref_exact_lane = softcap_raw_exact(raw_ref, c2, kk, m2k)
        ref_exact = cute.arch.shuffle_sync(ref_exact_lane, 0)
        ref_delta = ref_exact - ref
        efix = ex2(ref_delta)

        z_t = Float32(0.0)
        s_t = Float32(0.0)
        sc_p = Float32(0.0)
        amk = Uint32(0xFFFFFFFF)
        smk = Uint32(0)
        e_hold = [None] * NCH
        for k in cutlass.range_constexpr(NCH):
            w = ld_shared_v4(aR + k * (NT * 16))
            yy = softcap8(w[0], w[1], w[2], w[3], rcap, kk)
            cp_async16(aR + k * (NT * 16), nrowL + Int64(k * NT * CH * 2))
            dv = [yy[j] - ref for j in range(CH)]
            ev = [ex2(dv[j]) for j in range(CH)]
            zc = ((ev[0] + ev[1]) + (ev[2] + ev[3])) + (
                (ev[4] + ev[5]) + (ev[6] + ev[7])
            )
            sa = dv[0] * ev[0]
            sb_ = dv[1] * ev[1]
            for j in cutlass.range_constexpr(1, 4):
                sa = sa + dv[2 * j] * ev[2 * j]
                sb_ = sb_ + dv[2 * j + 1] * ev[2 * j + 1]
            sc_ = sa + sb_
            for j in cutlass.range_constexpr(CH):
                amk = amkey_min(amk, dv[j], k * CH + j)
            cnt = cnt_base + Uint32((k * NT * CH) // 4)
            Ls = gumbel_L4(cnt, rkv) + gumbel_L4(cnt + Uint32(1), rkv)
            kq = [skey(ev[j], Ls[j], k * CH + j) for j in range(CH)]
            kc = umax3(
                umax3(kq[0], kq[1], kq[2]),
                umax3(kq[3], kq[4], kq[5]),
                umax2(kq[6], kq[7]),
            )
            if const_expr(k == 0):
                z_t = zc
                s_t = sc_
                smk = kc
            else:
                z_t = z_t + zc
                s_t = s_t + sc_
                smk = umax2(smk, kc)
            if const_expr(k in HOLD):
                e_hold[k] = ev
            else:
                if const_expr(k == NCH - 1):
                    # Store the second half of the previous row before this row's chunk 3 and
                    # the next row's chunk 0 reuse its two exp-ring slots.
                    if it > 0:
                        _write_probs_ks(
                            pP, row_prev, col_base, aE, (o3, o4), sc_p, (2, 3)
                        )
                _st_chunk_offset(aE, (o0, o1, o2, o3)[k], ev)
            if const_expr(k == FIN):
                # -------- finish the previous row: stats, outputs, probabilities --------
                if it > 0:
                    itp = it - 1
                    M_p, rZ_p = _finish_stats(
                        itp,
                        row_prev,
                        temp_prev,
                        pX,
                        aX,
                        aScale,
                        mbar,
                        rank,
                        tidx,
                        pAm,
                        pSm,
                        pEn,
                    )
                    sc_p = ex2(ref_prev - M_p) * rZ_p
                    _write_probs_ks(pP, row_prev, col_base, aE, (o1, o2), sc_p, (0, 1))
                for hk in HOLD:
                    _st_chunk_offset(aE, (o0, o1, o2, o3)[hk], e_hold[hk])
        cp_async_commit()

        # argmax: lowest column holding the warp maximum (d == 0); sample: largest key
        acol = amcol(amk, col_base)
        wa = warp_min_s32(acol)
        z_t, s_t = fix_owned_max_precomputed(z_t, s_t, ref_delta, efix, acol, wa, temp)
        store_owned_exp(aE, sb0, amk, acol, wa, efix, temp)
        wk = warp_max_u32(smk)
        sm_li = Int32(31) - Int32(smk & Uint32(31))
        sm_col = col_base + (sm_li >> 3) * (NT * CH) + (sm_li & 7)
        wi = warp_min_s32(sm_col if smk == wk else Int32(2147483647))
        wm = ref
        # Carry the positive Gumbel ratio above the warp.  The CTA/group flash
        # reductions rescale it with the same ex2(ref - max) factors already
        # computed for softmax, avoiding a warp-end lg2 on every row.
        wv = u2f(wk & Uint32(0xFFFFFFE0))

        # ---------------- warp reduction ----------------
        # sums over the warp (all partials share the warp reference)
        wz = z_t
        ws = s_t
        for o in cutlass.range_constexpr(5):
            off = 16 >> o
            wz = wz + _shfl_f(wz, off)
            ws = ws + _shfl_f(ws, off)
        par = it & 1
        if lane == 0:
            st_shared_v4(
                aW + (par * NW + warp) * 32, f2u(wm), f2u(wz), f2u(ws), Uint32(wa)
            )
            st_shared_v2(aW + (par * NW + warp) * 32 + 16, f2u(wv), Uint32(wi))
        if warp != REDUCER:
            cute.arch.barrier_arrive(barrier_id=1 + par, number_of_threads=NT)
        else:
            # the reducer warp waits for every warp's partial (named barrier, alternating by row
            # parity), reduces them and publishes the CTA record of the row to global memory
            cute.arch.barrier(barrier_id=1 + par, number_of_threads=NT)
            q0 = ld_shared_v4(aW + (par * NW + lane) * 32)
            q1 = ld_shared_v2(aW + (par * NW + lane) * 32 + 16)
            # the parity's partial slots are free again once every warp has passed this row's
            # finish, which waits on this arrival (orders the next writes after these reads)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mbar + par)
            cm = u2f(q0[0])
            cz = u2f(q0[1])
            cs = u2f(q0[2])
            ca = Int32(q0[3])
            cv = u2f(q1[0])
            ci = Int32(q1[1])
            gmx = warp_max_f32(cm)
            ca = warp_min_s32(eq_or_max(cm, gmx, ca))
            dc = cm - gmx
            fc = ex2(dc)
            cv = cv * fc
            gv = warp_max_f32(cv)
            ci = warp_min_s32(eq_or_max(cv, gv, ci))
            cv = gv
            cs = fc * (cs + dc * cz)
            cz = cz * fc
            for o in cutlass.range_constexpr(5):
                off = 16 >> o
                cz = cz + _shfl_f(cz, off)
                cs = cs + _shfl_f(cs, off)
            if lane == 0:
                dst = pX + Int64((par * CN + rank) * 64)
                tag = Uint32(it + 1)
                st_tagged3(dst, f2u(gmx), f2u(cz), f2u(cs), tag)
                st_tagged3(dst + Int64(32), Uint32(ca), f2u(cv), Uint32(ci), tag)

        temp_prev = temp
        row_prev = row
        ref_prev = ref
        it = it + 1
        sb0 = _slot(sb0, 4)
        o0, o1, o2, o3, o4 = o4, o0, o1, o2, o3

    # ---------------- epilogue: last row ----------------
    if it > 0:
        itp = it - 1
        M_p, rZ_p = _finish_stats(
            itp, row_prev, temp_prev, pX, aX, aScale, mbar, rank, tidx, pAm, pSm, pEn
        )
        _write_probs(pP, row_prev, col_base, aE, (o1, o2, o3, o4), ref_prev, M_p, rZ_p)

    # ---------------- release the exchange records for the next launch ----------------
    # Every read of a group record happens before its reader's CTA passes this barrier, and
    # every CTA arrives on the completion counter (release) only after it. The CTA that sees
    # the final count (acquire) has therefore observed all of the grid's record traffic, and
    # zeroes the records and the counter; the next stream-ordered launch sees zeros.
    cute.arch.barrier()
    aF = sF.iterator.toint()
    pDone = pX0 + Int64(nrec16) * 16
    if tidx == 0:
        old = atom_add_acq_rel_u32(pDone, Uint32(1))
        last = Uint32(0)
        if old == Uint32(CN * ncl - 1):
            last = Uint32(1)
        st_shared_u32(aF, last)
    cute.arch.barrier()
    if ld_shared_u32(aF) == Uint32(1):
        for i in cutlass.range(tidx, nrec16, NT):
            st_v4(pX0 + Int64(i) * 16, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        if tidx == 0:
            st_global_u32(pDone, Uint32(0))


@dsl_user_op
def _slot(s: Int32, k: int, *, loc=None, ip=None):
    """(s + k) % NSE for 0 <= s < NSE"""
    return Int32(
        _asm(
            [T.i32()],
            [Int32(s).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p;\n.reg .b32 t;\n"
            f"add.s32 t, $1, {k % NSE};\nsetp.ge.s32 p, t, {NSE};\n"
            f"@p sub.s32 t, t, {NSE};\nmov.b32 $0, t;\n}}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _st_chunk(aE: Int32, slot: Int32, ev):
    a = aE + slot * (2 * NT * 16)
    st_shared_v4(a, f2u(ev[0]), f2u(ev[1]), f2u(ev[2]), f2u(ev[3]))
    st_shared_v4(a + NT * 16, f2u(ev[4]), f2u(ev[5]), f2u(ev[6]), f2u(ev[7]))


@cute.jit
def _st_chunk_offset(aE: Int32, offset: Int32, ev):
    a = aE + offset
    st_shared_v4(a, f2u(ev[0]), f2u(ev[1]), f2u(ev[2]), f2u(ev[3]))
    st_shared_v4(a + NT * 16, f2u(ev[4]), f2u(ev[5]), f2u(ev[6]), f2u(ev[7]))


@cute.jit
def _write_probs_ks(pP, row, col_base, aE, offsets, sc, ks):
    """Write selected probability chunks from the exp ring using a precomputed row scale."""
    rowP = pP + (Int64(row) * V + Int64(col_base)) * 2
    for i, k in enumerate(ks):
        aEk = aE + offsets[i]
        qa = ld_shared_v4(aEk)
        qb = ld_shared_v4(aEk + NT * 16)
        st_v4(
            rowP + Int64(k * NT * CH * 2),
            pack_bf16x2(u2f(qa[0]) * sc, u2f(qa[1]) * sc),
            pack_bf16x2(u2f(qa[2]) * sc, u2f(qa[3]) * sc),
            pack_bf16x2(u2f(qb[0]) * sc, u2f(qb[1]) * sc),
            pack_bf16x2(u2f(qb[2]) * sc, u2f(qb[3]) * sc),
        )


@cute.jit
def _write_probs(
    pP: Int64,
    row: Int32,
    col_base: Int32,
    aE: Int32,
    offsets,
    ref: Float32,
    M: Float32,
    rZ: Float32,
):
    """probs[row, cols of this thread] = bf16(e * 2^(ref - M) / Z) from the smem exp ring (chunk k
    of that row in slot (s0 + k) % NSE)."""
    sc = ex2(ref - M) * rZ
    rowP = pP + (Int64(row) * V + Int64(col_base)) * 2
    for k in cutlass.range_constexpr(NCH):
        aEk = aE + offsets[k]
        qa = ld_shared_v4(aEk)
        qb = ld_shared_v4(aEk + NT * 16)
        st_v4(
            rowP + Int64(k * NT * CH * 2),
            pack_bf16x2(u2f(qa[0]) * sc, u2f(qa[1]) * sc),
            pack_bf16x2(u2f(qa[2]) * sc, u2f(qa[3]) * sc),
            pack_bf16x2(u2f(qb[0]) * sc, u2f(qb[1]) * sc),
            pack_bf16x2(u2f(qb[2]) * sc, u2f(qb[3]) * sc),
        )


# Warp roles (measured on H200: the warp scheduler favours low warp ids, so the serial per-row work
# goes to high-id warps that reach the row end last anyway; the two roles use different warps)
REDUCER = 31  # warp that reduces the CTA's warp partials and publishes the CTA record of a row
POLLER = (
    30  # warp that polls the group's global records and copies them to shared memory
)


@cute.jit
def _finish_stats(
    itp: Int32,
    row: Int32,
    temp: Float32,
    pX: Int64,
    aX: Int32,
    aScale: Int32,
    mbar,
    rank: Int32,
    tidx: Int32,
    pAm: Int64,
    pSm: Int64,
    pEn: Int64,
):
    """Wait for row `row`'s group partials; return (M, 1/Z) and let warp 0 of rank 0 write
    argmax / sample / entropy. One poller warp waits for the eight global records (tag =
    iteration + 1), copies them to shared memory (after every warp has released that parity's copy
    of two rows ago) and arrives on the parity's mbarrier; every warp then reads the shared copy
    and releases it."""
    par = itp & 1
    lane = cute.arch.lane_idx()
    if tidx // 32 == POLLER:
        if lane < CN:
            tag = Uint32(itp + 1)
            q = ld_tagged6(pX + Int64((par * CN + lane) * 64), tag)
            if itp >= 2:
                # every warp has read this parity's copy of two rows ago
                mbar_wait_sleep(mbar.toint() + (2 + par) * 8, ((itp >> 1) - 1) & 1)
            dst = aX + (par * CN + lane) * 32
            st_shared_v4(dst, q[0], q[1], q[2], q[3])
            st_shared_v2(dst + 16, q[4], q[5])
        cute.arch.sync_warp()
        # Compute the normalization scale once in the poller warp.  Each 8-lane subgroup reads
        # the same eight staged records and follows the exact combine order formerly repeated by
        # every warp, so the stored fp32 M and rZ are bit-identical to the per-warp result.
        lr = lane % CN
        qs = ld_shared_v2(aX + (par * CN + lr) * 32)
        ml = u2f(qs[0])
        M = ml
        for o in cutlass.range_constexpr(3):
            M = cute.arch.fmax(M, _shfl_f(M, 4 >> o))
        Z = u2f(qs[1]) * ex2(ml - M)
        for o in cutlass.range_constexpr(3):
            Z = Z + _shfl_f(Z, 4 >> o)
        rZ = rcp(Z)
        if lane == 0:
            st_shared_v2(aScale + par * 8, f2u(M), f2u(rZ))
            cute.arch.mbarrier_arrive(mbar + par)
    mbar_wait_sleep(mbar.toint() + par * 8, (itp >> 1) & 1)
    scale = ld_shared_v2(aScale + par * 8)
    M = u2f(scale[0])
    rZ = u2f(scale[1])
    if rank == 0:
        if tidx // 32 == 0:
            # Only the output warp needs the full records.  Recompute Z in the original fp32
            # order for entropy; all probability warps consume the poller's shared M/rZ scale.
            lr = lane % CN
            src_ = aX + (par * CN + lr) * 32
            q0 = ld_shared_v4(src_)
            q1 = ld_shared_v2(src_ + 16)
            mr = u2f(q0[0])
            dr = mr - M
            fr = ex2(dr)
            Z = u2f(q0[1]) * fr
            for o in cutlass.range_constexpr(3):
                Z = Z + _shfl_f(Z, 4 >> o)
            S = fr * (u2f(q0[2]) + dr * u2f(q0[1]))
            for o in cutlass.range_constexpr(3):
                S = S + _shfl_f(S, 4 >> o)
            ga = warp_min_s32(eq_or_max(mr, M, Int32(q0[3])))
            qr = u2f(q1[0]) * fr
            gv = warp_max_f32(qr)
            gi = warp_min_s32(eq_or_max(qr, gv, Int32(q1[1])))
            if lane == 0:
                if temp == Float32(0.0):
                    gi = ga
                st_global_i64(pAm + Int64(row) * 8, Int64(ga))
                st_global_i64(pSm + Int64(row) * 8, Int64(gi))
                ent = Float32(math.log(2.0)) * (lg2(Z) - S * rZ)
                st_global_f32(pEn + Int64(row) * 4, ent)
    cute.arch.sync_warp()
    if lane == 0:
        cute.arch.mbarrier_arrive(mbar + 2 + par)
    return M, rZ


NHELP_CH = V // (NT * CH)
NHELP_STAGE = 4


def _helper_chunk(w, c, rcap: Float32, kk: Float32, cnt_base: Uint32, rkv):
    yy = softcap8(w[0], w[1], w[2], w[3], rcap, kk)
    t01, i01 = max_idx(yy[0], 0, yy[1], 1)
    t23, i23 = max_idx(yy[2], 2, yy[3], 3)
    t45, i45 = max_idx(yy[4], 4, yy[5], 5)
    t67, i67 = max_idx(yy[6], 6, yy[7], 7)
    t03, i03 = max_idx_v(t01, i01, t23, i23)
    t47, i47 = max_idx_v(t45, i45, t67, i67)
    mk, fj = max_idx_v(t03, i03, t47, i47)
    dv = [yy[j] - mk for j in range(CH)]
    ev = [ex2(dv[j]) for j in range(CH)]
    zc = ((ev[0] + ev[1]) + (ev[2] + ev[3])) + ((ev[4] + ev[5]) + (ev[6] + ev[7]))
    sa = dv[0] * ev[0]
    sb = dv[1] * ev[1]
    for j in range(1, 4):
        sa = sa + dv[2 * j] * ev[2 * j]
        sb = sb + dv[2 * j + 1] * ev[2 * j + 1]
    cnt = cnt_base + Uint32(c) * Uint32(NT * CH // 4)
    Lv = gumbel_L4(cnt, rkv) + gumbel_L4(cnt + Uint32(1), rkv)
    Ep = [-Lv[j] for j in range(CH)]
    p = [
        ratio_pick(ev[2 * j], Ep[2 * j], 2 * j, ev[2 * j + 1], Ep[2 * j + 1], 2 * j + 1)
        for j in range(4)
    ]
    q0 = ratio_pick(p[0][0], p[0][1], p[0][2], p[1][0], p[1][1], p[1][2])
    q1 = ratio_pick(p[2][0], p[2][1], p[2][2], p[3][0], p[3][1], p[3][2])
    qe, qE, qi = ratio_pick(q0[0], q0[1], q0[2], q1[0], q1[1], q1[2])
    return mk, fj, zc, sa + sb, qe, qE, qi


@cute.kernel
def _helper_kernel(
    mL: cute.Tensor,
    mT: cute.Tensor,
    mAm: cute.Tensor,
    mSm: cute.Tensor,
    mEn: cute.Tensor,
    mP: cute.Tensor,
    mSeed: cute.Tensor,
    R: Int32,
    RM: Int32,
    NH: Int32,
    clm: Uint32,
    clb: Uint32,
    rk,
    c2: Float32,
    caple: Float32,
    seed_from_tensor: cutlass.Constexpr,
):
    """NH two-pass row helpers overlap the cooperative grid on the SMs it leaves idle; helper h
    owns rows RM + h, RM + h + NH, ..."""
    tidx, _, _ = cute.arch.thread_idx()
    hid, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    sR = smem.allocate_tensor(
        Uint32, cute.make_layout((NHELP_STAGE * NT * 4,)), byte_alignment=128
    )
    sW = smem.allocate_tensor(Uint32, cute.make_layout((NW * 8,)), byte_alignment=16)
    sO = smem.allocate_tensor(Uint32, cute.make_layout((4,)), byte_alignment=16)
    aR = sR.iterator.toint() + tidx * 16
    aW = sW.iterator.toint()
    aO = sO.iterator.toint()
    pL = mL.iterator.toint()
    pT = mT.iterator.toint()
    pAm = mAm.iterator.toint()
    pSm = mSm.iterator.toint()
    pEn = mEn.iterator.toint()
    pP = mP.iterator.toint()
    rcap = c2 * Float32(0.5 / LOG2E)
    rkv = _round_keys(rk, mSeed.iterator.toint(), seed_from_tensor)
    tcol = tidx * CH

    row0 = RM + hid
    if row0 < R:
        rowL0 = pL + Int64(row0) * (V * 2) + Int64(tcol * 2)
        for st in cutlass.range_constexpr(NHELP_STAGE):
            cp_async16(aR + st * (NT * 16), rowL0 + Int64(st * NT * CH * 2))
            cp_async_commit()
    for row in cutlass.range(row0, R, NH):
        temp = ld_global_f32(pT + Int64(udiv_magic(row, clm, clb)) * 4)
        inv = rcp(cute.arch.fmax(temp, Float32(1e-10)))
        kk = caple * inv
        rowL = pL + Int64(row) * (V * 2) + Int64(tcol * 2)
        nrow = row + NH
        if nrow >= R:
            nrow = row
        nrowL = pL + Int64(nrow) * (V * 2) + Int64(tcol * 2)
        cnt_base = Uint32(row) * Uint32(V // 4) + Uint32(tcol // 4)

        cp_async_wait(NHELP_STAGE - 1)
        w = ld_shared_v4(aR)
        mk, fj, zc, sc, qe, qE, qi = _helper_chunk(w, Int32(0), rcap, kk, cnt_base, rkv)
        cp_async16(aR, rowL + Int64(NHELP_STAGE * NT * CH * 2))
        cp_async_commit()
        m_t = mk
        z_t = zc
        s_t = sc
        am_li = fj
        be = qe
        bE = qE
        sm_li = qi
        for c in cutlass.range(1, NHELP_CH, unroll=1):
            cp_async_wait(NHELP_STAGE - 1)
            slot = aR + (c & (NHELP_STAGE - 1)) * (NT * 16)
            w = ld_shared_v4(slot)
            mk, fj, zc, sc, qe, qE, qi = _helper_chunk(w, c, rcap, kk, cnt_base, rkv)
            cn = c + NHELP_STAGE
            if cn >= NHELP_CH:
                cn = cn - NHELP_CH
            cp_async16(slot, rowL + Int64(cn * (NT * CH * 2)))
            cp_async_commit()
            am_li = upd_gt_idx(mk, m_t, am_li, fj + c * CH)
            m_t, z_t, s_t, fa, fb = softmax_combine(m_t, z_t, s_t, mk, zc, sc)
            be, bE, sm_li = ratio_pick(be * fa, bE, sm_li, qe * fb, qE, qi + c * CH)

        sb = m_t + lg2(be) - lg2(bE)
        am_col = (am_li >> 3) * (NT * CH) + tcol + (am_li & 7)
        sm_col = (sm_li >> 3) * (NT * CH) + tcol + (sm_li & 7)
        wm = warp_max_f32(m_t)
        wv = warp_max_f32(sb)
        wa = warp_min_s32(eq_or_max(m_t, wm, am_col))
        wi = warp_min_s32(eq_or_max(sb, wv, sm_col))
        dw = m_t - wm
        fw = ex2(dw)
        wz = z_t * fw
        ws = fw * (s_t + dw * z_t)
        for o in cutlass.range_constexpr(5):
            off = 16 >> o
            wz = wz + _shfl_f(wz, off)
            ws = ws + _shfl_f(ws, off)
        if lane == 0:
            st_shared_v4(aW + warp * 32, f2u(wm), f2u(wz), f2u(ws), Uint32(wa))
            st_shared_v2(aW + warp * 32 + 16, f2u(wv), Uint32(wi))
        cute.arch.barrier(barrier_id=1, number_of_threads=NT)
        if warp == 0:
            q0 = ld_shared_v4(aW + lane * 32)
            q1 = ld_shared_v2(aW + lane * 32 + 16)
            cm = u2f(q0[0])
            cz = u2f(q0[1])
            cs = u2f(q0[2])
            cv = u2f(q1[0])
            M = warp_max_f32(cm)
            gv = warp_max_f32(cv)
            ga = warp_min_s32(eq_or_max(cm, M, Int32(q0[3])))
            gi = warp_min_s32(eq_or_max(cv, gv, Int32(q1[1])))
            dc = cm - M
            fc = ex2(dc)
            cs = fc * (cs + dc * cz)
            cz = cz * fc
            for o in cutlass.range_constexpr(5):
                off = 16 >> o
                cz = cz + _shfl_f(cz, off)
                cs = cs + _shfl_f(cs, off)
            if lane == 0:
                rZ = rcp(cz)
                st_shared_v2(aO, f2u(M), f2u(rZ))
                if temp == Float32(0.0):
                    gi = ga
                st_global_i64(pAm + Int64(row) * 8, Int64(ga))
                st_global_i64(pSm + Int64(row) * 8, Int64(gi))
                st_global_f32(
                    pEn + Int64(row) * 4, Float32(math.log(2.0)) * (lg2(cz) - cs * rZ)
                )
        cute.arch.barrier(barrier_id=1, number_of_threads=NT)
        qo = ld_shared_v2(aO)
        M = u2f(qo[0])
        rZ = u2f(qo[1])

        rowP = pP + Int64(row) * (V * 2) + Int64(tcol * 2)
        for c in cutlass.range(NHELP_CH, unroll=1):
            cp_async_wait(NHELP_STAGE - 1)
            slot = aR + (c & (NHELP_STAGE - 1)) * (NT * 16)
            w = ld_shared_v4(slot)
            cn = c + NHELP_STAGE
            nb = rowL
            if cn >= NHELP_CH:
                cn = cn - NHELP_CH
                nb = nrowL
            cp_async16(slot, nb + Int64(cn * (NT * CH * 2)))
            cp_async_commit()
            yy = softcap8(w[0], w[1], w[2], w[3], rcap, kk)
            pv = [ex2(yy[j] - M) * rZ for j in range(CH)]
            st_v4(
                rowP + Int64(c * (NT * CH * 2)),
                pack_bf16x2(pv[0], pv[1]),
                pack_bf16x2(pv[2], pv[3]),
                pack_bf16x2(pv[4], pv[5]),
                pack_bf16x2(pv[6], pv[7]),
            )
    cp_async_wait(0)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def _cold_entropy_kernel(
    mL: cute.Tensor,
    mT: cute.Tensor,
    mEn: cute.Tensor,
    R: Int32,
    CL: Int32,
    c2: Float32,
    caple: Float32,
):
    """One warp/request; low-temperature requests recompute entropy with the exact softcap."""
    tidx, _, _ = cute.arch.thread_idx()
    req, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    pL = mL.iterator.toint()
    pT = mT.iterator.toint()
    pEn = mEn.iterator.toint()
    temp = ld_global_f32(pT + Int64(req) * 4)

    # A direct-tanh ulp is amplified by 1/t. Below 0.25, replace entropy with the exact identity.
    # The branch is warp-uniform; hot requests execute only one load/test in a single-warp CTA.
    if temp < Float32(0.25):
        inv = rcp(cute.arch.fmax(temp, Float32(1e-10)))
        kk = caple * inv
        m2k = kk * Float32(-2.0)
        row0 = req * CL
        for row in cutlass.range(row0, row0 + CL):
            raw_t = Float32(-3.402823466e38)
            for k in cutlass.range(V // (32 * CH), unroll=1):
                col = tidx * CH + k * 32 * CH
                w = ld_global_v4(pL + (Int64(row) * V + Int64(col)) * 2)
                q0 = bmax2(w[0], w[1])
                q1 = bmax2(w[2], w[3])
                raw_t = cute.arch.fmax(raw_t, packed_bf16_max_f32(bmax2(q0, q1)))
            raw_b = warp_max_f32(raw_t)
            M = softcap_raw_exact(raw_b, c2, kk, m2k)

            z_t = Float32(0.0)
            s_t = Float32(0.0)
            for k in cutlass.range(V // (32 * CH), unroll=1):
                col = tidx * CH + k * 32 * CH
                w = ld_global_v4(pL + (Int64(row) * V + Int64(col)) * 2)
                yy = softcap8_exact(w[0], w[1], w[2], w[3], c2, kk, m2k)
                dv = [yy[j] - M for j in range(CH)]
                ev = [ex2(dv[j]) for j in range(CH)]
                zc = ((ev[0] + ev[1]) + (ev[2] + ev[3])) + (
                    (ev[4] + ev[5]) + (ev[6] + ev[7])
                )
                sc = dv[0] * ev[0] + dv[1] * ev[1]
                for j in cutlass.range_constexpr(1, 4):
                    sc = sc + dv[2 * j] * ev[2 * j] + dv[2 * j + 1] * ev[2 * j + 1]
                z_t = z_t + zc
                s_t = s_t + sc
            for o in cutlass.range_constexpr(5):
                off = 16 >> o
                z_t = z_t + _shfl_f(z_t, off)
                s_t = s_t + _shfl_f(s_t, off)
            cute.arch.griddepcontrol_wait()
            if lane == 0:
                ent = Float32(math.log(2.0)) * (lg2(z_t) - s_t * rcp(z_t))
                st_global_f32(pEn + Int64(row) * 4, ent)


@cute.jit
def _rowstats_host(
    mL: cute.Tensor,
    mT: cute.Tensor,
    mAm: cute.Tensor,
    mSm: cute.Tensor,
    mEn: cute.Tensor,
    mP: cute.Tensor,
    mX: cute.Tensor,
    mSeed: cute.Tensor,
    R: Int32,
    clm: Uint32,
    clb: Uint32,
    rk,
    c2: Float32,
    caple: Float32,
    ncl: Int32,
    nrec16: Int32,
    stream: _cuda.CUstream,
    seed_from_tensor: cutlass.Constexpr,
):
    # one CTA per SM; groups of CN CTAs exchange row partials through global memory, so every CTA
    # must be co-resident (cooperative launch)
    _rowstats_kernel(
        mL,
        mT,
        mAm,
        mSm,
        mEn,
        mP,
        mX,
        mSeed,
        R,
        clm,
        clb,
        rk,
        c2,
        caple,
        ncl,
        nrec16,
        seed_from_tensor,
    ).launch(grid=[CN * ncl, 1, 1], block=[NT, 1, 1], cooperative=True, stream=stream)


@cute.jit
def _helper_host(
    mL: cute.Tensor,
    mT: cute.Tensor,
    mAm: cute.Tensor,
    mSm: cute.Tensor,
    mEn: cute.Tensor,
    mP: cute.Tensor,
    mSeed: cute.Tensor,
    R: Int32,
    RM: Int32,
    NH: Int32,
    clm: Uint32,
    clb: Uint32,
    rk,
    c2: Float32,
    caple: Float32,
    stream: _cuda.CUstream,
    seed_from_tensor: cutlass.Constexpr,
):
    _helper_kernel(
        mL,
        mT,
        mAm,
        mSm,
        mEn,
        mP,
        mSeed,
        R,
        RM,
        NH,
        clm,
        clb,
        rk,
        c2,
        caple,
        seed_from_tensor,
    ).launch(grid=[NH, 1, 1], block=[NT, 1, 1], use_pdl=True, stream=stream)


@cute.jit
def _cold_entropy_host(
    mL: cute.Tensor,
    mT: cute.Tensor,
    mEn: cute.Tensor,
    R: Int32,
    CL: Int32,
    c2: Float32,
    caple: Float32,
    stream: _cuda.CUstream,
):
    _cold_entropy_kernel(mL, mT, mEn, R, CL, c2, caple).launch(
        grid=[R // CL, 1, 1], block=[32, 1, 1], use_pdl=True, stream=stream
    )
