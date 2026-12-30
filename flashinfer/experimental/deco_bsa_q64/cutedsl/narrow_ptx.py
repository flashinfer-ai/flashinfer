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

from flashinfer.experimental.deco_bsa_q64._shared.common.ptx import (
    asm,
    early,
    f32,
    i32,
    tied,
)
from flashinfer.experimental.deco_bsa_q64._shared.constants import RESCALE_THRESHOLD
from flashinfer.experimental.deco_bsa_q64._shared.sm120.ptx.shared import f32_literal


# -------------------------------------------------------------------------------- MMA and descriptors
from flashinfer.experimental.deco_bsa_q64._shared.sm120.ptx.fp8pv import (
    TO_GRID,
    ULP,
    _block_sums_decl,
    _block_sums_ptx,
    _landed_bits,
)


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
    body += [
        f"shr.u32 t, {vals[0]}, 16;",
        f"and.b32 u, {vals[0]}, 65535;",
        "max.u32 t, t, u;",
        f"setp.gt.u32 p, t, {_landed_bits(2 * RESCALE_THRESHOLD)};",
        "vote.sync.any.pred wp, p, 0xffffffff;",
        "selp.s32 $0, 1, 0, wp;",
        "}",
    ]
    return asm(
        "\n".join(body), [i32(x) for x in xs], Int32, side_effects=True, loc=loc, ip=ip
    )


RELATIVE_P_CUTOFF = 0.0008


@dsl_user_op
def finish64(
    xs,
    l0,
    l1,
    qsel,
    half,
    pv_mass_skip,
    keep_mean,
    *,
    block_sums=_block_sums_ptx,
    loc=None,
    ip=None,
):
    """Pack P, producing the PV mask and optional BF16 mean block sums."""
    # $0 .. $15: the P words; then the results: the sums (li), the block sums (bsi) and the mask; then the operands:
    # xs (xi) and, behind the two tied sums, qsel
    li, bsi, maski, xi, qseli = 8, 10, 12, 13, 31
    body = [
        "{",
        ".reg .b16 hl, hh, ul, uh;",
        ".reg .b32 q<16>, y<4>, c<3>, w, mn, mm, mb, qloc, hbit;",
        ".reg .pred mp;",
    ]
    if keep_mean:
        body += _block_sums_decl()
    if pv_mass_skip:
        body += [
            ".reg .f32 lim<2>, vlow, mass;",
            f"mul.rn.f32 lim0, ${li}, {f32_literal(RELATIVE_P_CUTOFF)};",
            f"mul.rn.f32 lim1, ${li + 1}, {f32_literal(RELATIVE_P_CUTOFF)};",
        ]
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
        if keep_mean or not pv_mass_skip:
            # With T800, bits 2 and 3 preserve the exact mask for BF16 mean compensation.
            exact_bit = (4 if pv_mass_skip else 1) << i
            body += [
                f"lop3.b32 mn, ${4 * i}, ${4 * i + 1}, ${4 * i + 2}, 0xfe;",
                f"or.b32 mn, mn, ${4 * i + 3};",
                "setp.ne.u32 mp, mn, 0;",
                f"selp.u32 mb, {exact_bit}, 0, mp;",
                "or.b32 mm, mm, mb;",
            ]
    mask_reduce = f"redux.sync.or.b32 ${maski}, mm, 0xffffffff;"
    if not pv_mass_skip:
        body.append(mask_reduce)

    def half_sums(row):
        for i in range(2):
            b = 8 * i + 4 * row
            body.extend(
                [
                    f"add.rn.f16x2 c0, q{b}, q{b + 1};",
                    f"add.rn.f16x2 c1, q{b + 2}, q{b + 3};",
                    f"add.rn.f16x2 y{2 * row + i}, c0, c1;",
                ]
            )

    def row_sum(row):
        y = 2 * row
        body.extend(
            [
                f"add.rn.f16x2 c0, y{y}, y{y + 1};",
                "mov.b32 {hl, hh}, c0;",
                f"add.rn.f32.f16 ${li + row}, hl, ${li + row};",
                f"add.rn.f32.f16 ${li + row}, hh, ${li + row};",
            ]
        )

    for row in range(2):
        half_sums(row)
        if keep_mean or not pv_mass_skip:
            row_sum(row)
    if pv_mass_skip:
        for row in range(2):
            for half_idx in range(2):
                y = 2 * row + half_idx
                body += [
                    f"mov.b32 {{ul, uh}}, y{y};",
                    "cvt.f32.f16 vlow, ul;",
                    "add.rn.f32.f16 mass, uh, vlow;",
                    f"setp.gt.f32 mp, mass, lim{row};",
                    f"@mp or.b32 mm, mm, {1 << half_idx};",
                ]
        body.append(mask_reduce)
        if not keep_mean:
            for row in range(2):
                row_sum(row)

    if keep_mean:
        body += block_sums(
            ["y0", "y1", "0", "0", "y2", "y3", "0", "0"],
            [f"${bsi}", f"${bsi + 1}"],
            f"${qseli}",
        )
    else:
        body += [f"mov.b32 ${bsi}, 0;", f"mov.b32 ${bsi + 1}, 0;"]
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
