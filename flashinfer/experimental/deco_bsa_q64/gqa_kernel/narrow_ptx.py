# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from cutlass.cute.typing import Float32, Int32
from cutlass.cutlass_dsl import dsl_user_op

from flashinfer.cute_dsl.attention.deco_attention.common.ptx import (
    asm,
    early,
    f32,
    i32,
    tied,
)
from flashinfer.cute_dsl.attention.deco_attention.constants import (
    RESCALE_THRESHOLD,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.shared import (
    f32_literal,
)


# -------------------------------------------------------------------------------- MMA and descriptors
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.fp8pv import (
    TO_GRID,
    ULP,
    _block_sums_decl,
    _landed_bits,
)


def _block_sums_ptx_gather(y, outs, qsel):
    """_block_sums_ptx for y entries 2, 3 (and 6, 7) zero, with one shuffle level instead of two: lane q < 2 forms the
    sum of block pair q of row r as (y_q + y_(q^2)) + (y_(q^1) + y_(q^3)) (the partials of lanes q, q ^ 2, q ^ 1, q ^ 3
    of the quad), the same f16x2 additions in the same pairing and operand order as the reduce-scatter; lanes 2, 3
    take +0 (their reduce-scatter adds zeros)."""
    assert y[2] == "0" and y[3] == "0" and y[6] == "0" and y[7] == "0"
    body = [
        f"and.b32 bs_u, {qsel}, 1;",
        "setp.ne.u32 bs_p0, bs_u, 0;",
        f"and.b32 bs_u, {qsel}, 2;",
        "setp.ne.u32 bs_p1, bs_u, 0;",
    ]
    for r in range(2):
        a0, a1 = y[4 * r], y[4 * r + 1]
        body += [
            # own block pair (q & 1) and the other one
            f"selp.b32 bs_k, {a1}, {a0}, bs_p0;",
            f"selp.b32 bs_s, {a0}, {a1}, bs_p0;",
            "shfl.sync.bfly.b32 bs_z0, bs_k, 2, 0x1f, 0xffffffff;",
            "shfl.sync.bfly.b32 bs_z1, bs_s, 1, 0x1f, 0xffffffff;",
            "shfl.sync.bfly.b32 bs_z2, bs_s, 3, 0x1f, 0xffffffff;",
            "add.rn.f16x2 bs_r, bs_k, bs_z0;",
            "add.rn.f16x2 bs_z3, bs_z1, bs_z2;",
            "add.rn.f16x2 bs_t, bs_r, bs_z3;",
            "selp.b32 bs_t, 0, bs_t, bs_p1;",
            "mov.b32 {bs_l, bs_h}, bs_t;",
            "cvt.f32.f16 bs_fl, bs_l;",
            "cvt.f32.f16 bs_fh, bs_h;",
            f"cvt.rn.bf16x2.f32 {outs[r]}, bs_fh, bs_fl;",
        ]
    return body


@dsl_user_op
def pack64(acc, sc, anchor0, anchor1, path, *, loc=None, ip=None):
    """Land 64 keys into packed FP16 patterns."""
    inputs = [acc[n][e] for n in range(8) for e in range(4)] + [sc, anchor0, anchor1]
    # $0 .. $31: the packed words; then the operands: the scores, sc, the anchors and path
    acci, sci, m0i, m1i, pathi = 16, 48, 49, 50, 51
    # the offset of the landing: a score at its anchor lands on 2^T
    bias = f32_literal(_landed_bits(RESCALE_THRESHOLD) * ULP)
    body = [
        "{",
        ".reg .f32 z<32>, a, nm0, nm1, b0, b1;",
        ".reg .b32 t0, t1;",
        ".reg .b64 xx, zz, aa, bb0, bb1, cc, dd;",
        f"neg.f32 nm0, ${m0i};",
        f"neg.f32 nm1, ${m1i};",
        "LP_T: .branchtargets LP_FAST, LP_SLOW;",
        f"brx.idx.uni ${pathi}, LP_T;",
        "LP_FAST:",
        f"mul.rn.f32 a, ${sci}, {TO_GRID};",
        f"fma.rn.f32 b0, nm0, {TO_GRID}, {bias};",
        f"fma.rn.f32 b1, nm1, {TO_GRID}, {bias};",
        "mov.b64 aa, {a, a};",
        "mov.b64 bb0, {b0, b0};",
        "mov.b64 bb1, {b1, b1};",
    ]
    for n in range(8):
        for h in range(2):
            k = 4 * n + 2 * h
            body += [
                f"mov.b64 xx, {{${acci + k}, ${acci + k + 1}}};",
                f"fma.rn.f32x2 zz, xx, aa, bb{h};",
                f"mov.b64 {{z{k}, z{k + 1}}}, zz;",
            ]
    body += [
        "bra.uni LP_PACK;",
        "LP_SLOW:",
        f"mov.b64 aa, {{${sci}, ${sci}}};",
        "mov.b64 bb0, {nm0, nm0};",
        "mov.b64 bb1, {nm1, nm1};",
        f"mov.b64 cc, {{{TO_GRID}, {TO_GRID}}};",
        f"mov.b64 dd, {{{bias}, {bias}}};",
    ]
    for n in range(8):
        for h in range(2):
            k = 4 * n + 2 * h
            body += [
                f"mov.b64 xx, {{${acci + k}, ${acci + k + 1}}};",
                f"fma.rn.f32x2 zz, xx, aa, bb{h};",
                "fma.rn.f32x2 zz, zz, cc, dd;",
                f"mov.b64 {{z{k}, z{k + 1}}}, zz;",
            ]
    body.append("LP_PACK:")
    for i in range(2):
        for e in range(4):
            for j in range(2):
                n = 4 * i + 2 * j
                body += [
                    f"mov.b32 t0, z{4 * n + e};",
                    f"mov.b32 t1, z{4 * (n + 1) + e};",
                    f"cvt.pack.sat.u16.s32 ${8 * i + 2 * e + j}, t1, t0;",
                ]
    body.append("}")
    return asm(
        "\n".join(body),
        [f32(x) for x in inputs] + [i32(path)],
        [early(Int32)] * 16,
        side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def flags64(xs, *, loc=None, ip=None):
    """Classify the landed values of the selected K64 block."""
    xi = 1
    body = ["{", ".reg .b32 m<15>, t, u;", ".reg .pred p, wp;"]
    vals = [f"${xi + k}" for k in range(16)]
    c = 0
    while len(vals) > 1:
        nxt = []
        for k in range(0, len(vals), 2):
            body.append(f"max.u16x2 m{c}, {vals[k]}, {vals[k + 1]};")
            nxt.append(f"m{c}")
            c += 1
        vals = nxt
    # max(hi, lo) > THR of the max word m: hi > THR is m > THR << 16 | 0xffff, lo > THR is m << 16 > THR << 16 | 0xffff
    limit = (_landed_bits(2 * RESCALE_THRESHOLD) << 16) | 0xFFFF
    body += [
        f"shl.b32 t, {vals[0]}, 16;",
        f"setp.gt.u32 p, {vals[0]}, {limit};",
        f"setp.gt.or.u32 p, t, {limit}, p;",
        "vote.sync.any.pred wp, p, 0xffffffff;",
        "selp.s32 $0, 1, 0, wp;",
        "}",
    ]
    return asm(
        "\n".join(body), [i32(x) for x in xs], Int32, side_effects=True, loc=loc, ip=ip
    )


@dsl_user_op
def finish64(xs, l0, l1, qsel, half, *, loc=None, ip=None):
    """Pack eight P words and preserve the original mean-fragment lane mapping."""
    # $0 .. $15: the P words; then the results: the sums (li), the block sums (bsi) and the mask; then the operands:
    # xs (xi) and, behind the two tied sums, qsel
    li, bsi, maski, xi, qseli = 8, 10, 12, 13, 31
    body = [
        "{",
        ".reg .b16 hl, hh, ul, uh;",
        ".reg .b32 q<16>, y<4>, c<3>, w, mn, mm, mb, qloc, hbit;",
        ".reg .pred mp, mq0, mq1, vq0, vq1;",
    ] + _block_sums_decl()
    body.append("mov.u32 mm, 0;")
    for i in range(2):
        for e in range(4):
            # the unpack reads the two 16-bit halves of the packed word
            xa, xb = 8 * i + 2 * e, 8 * i + 2 * e + 1
            body += [
                f"cvt.rn.satfinite.e4m3x2.f16x2 hl, ${xi + xa};",
                f"cvt.rn.satfinite.e4m3x2.f16x2 hh, ${xi + xb};",
                "mov.b32 w, {hl, hh};",
                f"mov.b32 ${4 * i + e}, w;",
                "mov.b32 {ul, uh}, w;",
                f"cvt.rn.f16x2.e4m3x2 q{xa}, ul;",
                f"cvt.rn.f16x2.e4m3x2 q{xb}, uh;",
            ]
        # Start each quarter's exact byte mask when its four packed words are ready: a warp vote per quarter.
        body += [
            f"lop3.b32 mn, ${4 * i}, ${4 * i + 1}, ${4 * i + 2}, 0xfe;",
            f"or.b32 mn, mn, ${4 * i + 3};",
            f"setp.ne.u32 mq{i}, mn, 0;",
            f"vote.sync.any.pred vq{i}, mq{i}, 0xffffffff;",
        ]
    # the quarter mask: bit i set when some lane holds a nonzero P byte of quarter i (as the OR reduction gave)
    body += [
        "selp.u32 mm, 1, 0, vq0;",
        "selp.u32 mb, 2, 0, vq1;",
        f"or.b32 ${maski}, mm, mb;",
    ]
    for row in range(2):
        for i in range(2):
            b = 8 * i + 4 * row
            body += [
                f"add.rn.f16x2 c0, q{b}, q{b + 1};",
                f"add.rn.f16x2 c1, q{b + 2}, q{b + 3};",
                f"add.rn.f16x2 y{2 * row + i}, c0, c1;",
            ]
        y = 2 * row
        body += [
            f"add.rn.f16x2 c0, y{y}, y{y + 1};",
            "mov.b32 {hl, hh}, c0;",
            f"add.rn.f32.f16 ${li + row}, hl, ${li + row};",
            f"add.rn.f32.f16 ${li + row}, hh, ${li + row};",
        ]

    body += _block_sums_ptx_gather(
        ["y0", "y1", "0", "0", "y2", "y3", "0", "0"],
        [f"${bsi}", f"${bsi + 1}"],
        f"${qseli}",
    )
    body.append("}")
    r = asm(
        "\n".join(body),
        [i32(x) for x in xs]
        + [tied(li, f32(l0)), tied(li + 1, f32(l1)), i32(qsel), i32(half)],
        [early(Int32)] * 8 + [Float32] * 2 + [early(Int32)] * 3,
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return r[:8], r[8], r[9], r[10:12], r[12]


@dsl_user_op
def mma_pv_two_quarters(c, p, vaddrs, mask, *, loc=None, ip=None):
    """Add to the O words c (tied to the results) the PV of the 32-key quarters of P whose bit is set in mask.
    Each quarter is behind a warp-uniform indexed branch (brx.idx.uni) that skips its V loads and MMAs: eight ldmatrix
    (vaddrs: the V row of the lane per channel group), each four channel tiles ahead of its sixteen E4M3 MMAs."""
    # $0 .. $63: the O words; then the operands p, vaddrs and mask
    pi, vaddri, maski = 64, 72, 80
    body = ["{", ".reg .b32 v<32>, index;"]

    def load(ct, quarter):
        vv = ", ".join(f"v{4 * ct + j}" for j in range(4))
        return f"ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {{{vv}}}, [${vaddri + ct}+{quarter * 4096}];"

    for quarter in range(2):
        label = f"QPV{quarter}"
        body += [
            f"bfe.u32 index, ${maski}, {quarter}, 1;",
            f"{label}_TARGETS: .branchtargets {label}_SKIP, {label}_DO;",
            f"brx.idx.uni index, {label}_TARGETS;",
            f"{label}_DO:",
        ]
        for ct in range(4):
            body.append(load(ct, quarter))
        for ct in range(8):
            if ct + 4 < 8:
                body.append(load(ct + 4, quarter))
            a = ", ".join(f"v{4 * ct + j}" for j in range(4))
            for h in range(2):
                o = ", ".join(f"${8 * ct + 4 * h + j}" for j in range(4))
                b = ", ".join(f"${pi + 4 * quarter + 2 * h + j}" for j in range(2))
                body.append(
                    "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{{o}}}, {{{a}}}, {{{b}}}, {{{o}}};"
                )
        body.append(f"{label}_SKIP:")
    body.append("}")
    return asm(
        "\n".join(body),
        [i32(x) for x in p]
        + [i32(x) for x in vaddrs]
        + [i32(mask)]
        + [tied(i, f32(x)) for i, x in enumerate(c)],
        [early(Float32)] * 64,
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mma_output_pair(a, b, accum, fp8: bool, *, loc=None, ip=None):
    """Consume one V fragment for both independent query halves."""
    count_b = 2 if fp8 else 1
    form = (
        "kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32"
        if fp8
        else "m16n8k8.row.col.f32.bf16.bf16.f32"
    )
    av = ", ".join(f"${8 + k}" for k in range(len(a)))
    lines = ["{"]
    for part in range(2):
        cv = ", ".join(f"${4 * part + k}" for k in range(4))
        bv = ", ".join(f"${8 + len(a) + count_b * part + k}" for k in range(count_b))
        lines.append(f"mma.sync.aligned.{form} {{{cv}}}, {{{av}}}, {{{bv}}}, {{{cv}}};")
    lines.append("}")
    return asm(
        "\n".join(lines),
        [i32(word) for word in (*a, *b)]
        + [tied(k, f32(word)) for k, word in enumerate(accum)],
        [early(Float32)] * 8,
        side_effects=False,
        loc=loc,
        ip=ip,
    )
