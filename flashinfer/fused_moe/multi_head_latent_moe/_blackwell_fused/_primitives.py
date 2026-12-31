# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Shared CuTe DSL PTX primitives, TMA helpers, and weight staging for Blackwell fused NVFP4/MXFP8 MoE."""

import inspect  # noqa: I001

import cutlass
import cutlass.cute as cute  # noqa: PLR0402
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import cute as cute_ir
from cutlass._mlir.dialects import cute_nvgpu, llvm, nvvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

GROUPED_MXFP8_EXPERTS_PER_WARP = 64


_MBARRIER_HAS_SCOPE = "scope" in inspect.signature(cute.arch.mbarrier_arrive).parameters


@dsl_user_op
def arrive_cluster_barrier(mbar_ptr, peer_rank=None, *, loc=None, ip=None):
    """Publish cross-CTA data or lifetime completion with cluster scope."""
    if _MBARRIER_HAS_SCOPE:
        # Newer DSL versions default remote arrivals to CTA scope. Cross-CTA
        # handoffs must release memory effects to the whole cluster.
        cute.arch.mbarrier_arrive(
            mbar_ptr, peer_rank, scope=nvvm.MemScopeKind.CLUSTER, loc=loc, ip=ip
        )
    else:
        # DSL 4.5.2 has no scope argument and retains its remote-cluster lowering.
        cute.arch.mbarrier_arrive(mbar_ptr, peer_rank, loc=loc, ip=ip)


@dsl_user_op
def _asm(code, constraints, *args, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [arg.ir_value(loc=loc, ip=ip) for arg in args],
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(v, loc, ip):
    return cutlass.Int32(v).ir_value(loc=loc, ip=ip)


def shared_address(pointer, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def ld_shared_u32(address: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(T.i32(), [_i32(address, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                          loc=loc, ip=ip)
    return cutlass.Uint32(res)


@dsl_user_op
def st_shared_v4_u32(address: cutlass.Int32, a, b, c, d, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [_i32(address, loc, ip)] + [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tcgen05_fence_after(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "tcgen05.fence::after_thread_sync;", "", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_before(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "tcgen05.fence::before_thread_sync;", "", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _descriptor(atom, *, loc=None, ip=None):
    ptr = cute_ir.PtrType.get(Uint64.mlir_type, cute_ir.AddressSpace.generic, 64)
    op = cute_nvgpu.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    return cute_nvgpu.get_tma_desc_addr(ptr, op, loc=loc, ip=ip).toint(loc=loc, ip=ip)


@dsl_user_op
def _transfer(dst, desc, coords, barrier, mask, policy, elect=False, *, loc=None, ip=None):
    """Only elect inside a converged warp. Some callers already elected a lane to arm barriers."""
    arity = len(coords)
    group = ".multicast::cluster" if mask is not None else ""
    idx = ", ".join("$" + str(i + 4) for i in range(arity))
    extra = ", $" + str(arity + 4) if mask is not None else ""
    ptx = (
        f"cp.async.bulk.tensor.{arity}d.cta_group::2.shared::cluster.global."
        f"mbarrier::complete_tx::bytes{group}.L2::cache_hint "
        "[$0], [$1, {" + idx + "}], [$2]" + extra + ", $3;"
    )
    if elect:
        ptx = "{ .reg .pred issue; elect.sync _|issue, 0xffffffff; @issue " + ptx + " }"
    params = [dst, desc, barrier, Int64(policy), *(Int32(x) for x in coords)]
    if mask is not None:
        params.append(Uint16(mask))
    _asm(ptx, "r,l,r,l" + ",r" * arity + (",h" if mask is not None else ""), *params, loc=loc, ip=ip)


@dsl_user_op
def _take(counter, amount, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [counter.ir_value(loc=loc, ip=ip), amount.ir_value(loc=loc, ip=ip)],
            "atom.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _load_words(address, width, *, loc=None, ip=None):
    ty = T.i32()
    regs = ", ".join("$" + str(i) for i in range(width))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * width),
        [address.ir_value(loc=loc, ip=ip)],
        f"ld.global.v{width}.u32 {{{regs}}}, [${width}];",
        "=r," * width + "l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(width))


@dsl_user_op
def _read_acc(addr, gap, up_first=False, *, loc=None, ip=None):
    # Return both operands after a single TMEM wait. Output tiles use a single x64.
    ty = T.f32()
    span = 32 if gap else 64
    code = []
    # Change issue order without changing the Gate/Up register layout.
    offsets = range(0, 64, span)
    for i in reversed(offsets) if up_first else offsets:
        regs = ",".join("$" + str(j) for j in range(i, i + span))
        src = "$64" if not i else f"$64+{gap}"
        code.append(f"tcgen05.ld.sync.aligned.32x32b.x{span}.b32 {{{regs}}}, [{src}];")
    code.append("tcgen05.wait::ld.sync.aligned;")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 64),
        [addr.ir_value(loc=loc, ip=ip)],
        " ".join(code),
        "=f," * 64 + "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(64))


def _tree_max(registers):
    """Reduce absolute values in a tree without a running dependency."""
    ops = []
    while len(registers) > 1:
        reduced = []
        for i in range(0, len(registers), 3):
            group = registers[i : i + 3]
            if len(group) == 1:
                reduced.extend(group)
                continue
            if len(group) == 2:
                group.append("0f00000000")
            dst = f"peak{len(ops)}"
            ops.append(f"max.abs.f32 {dst}, " + ", ".join(group) + ";")
            reduced.append(dst)
        registers = reduced
    return ops, registers[0]


@cute.jit
def _bar_address(bar, target):
    return shared_address(cute.arch.map_dsmem_ptr(bar, target))


@cute.jit
def _cluster_acquire(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra.uni retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _release_smem():
    # Publish only the CTA's shared stores to the pair's asynchronous reads.
    _asm("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;", "")


@cute.jit
def _acquire_smem():
    _asm("fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;", "")


@cute.jit
def _notify(bar, target):
    # Ordering comes from the proxy or TMEM fence on each side of the signal.
    _asm("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$0];", "r", _bar_address(bar, target))


@cute.jit
def _done(bar, mask):
    tcgen05.commit(bar, mask, tcgen05.CtaGroup.TWO)


@cute.jit
def _copy_sf(dst, src):
    desc = Int64((src >> 4) & 0x3FFF) | Int64((1 << 46) | (8 << 32))
    _asm("tcgen05.cp.cta_group::2.32x128b.warpx4 [$0], $1;", "r,l", dst, desc)


_M = 128
_K_BYTES = 128
# A full hidden panel is a multiple of both FC1's 96 channels and FC2's K64.
_K64_INNER_ALIGNMENT = 192
_A_BYTES = _M * _K_BYTES
_SF_BYTES = 512
# Eight 128-byte output rows fit in the unused half of sixteen SW128 rows.
_TAIL_ROWS = 8
_TAIL_STRIDE = 2 * _TAIL_ROWS * _K_BYTES
_TAIL_ROW_XOR = 12
_TAIL_VECTOR_XOR = _TAIL_ROW_XOR * (_K_BYTES // 16)
_DEFAULT_PAYLOAD = 225 * 1024
_DEEP_PAYLOAD = 226 * 1024
_SW128_DESC = (2 << 61) | (1 << 46) | (64 << 32)
_META_SLOTS = 8
_MIN_PAIRED_WAVES = 6
_WEIGHT_WARP = 8
_MMA_WARP = 9
_WORK_WARP = 10
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
_EVICT_NORMAL = 0x1000000000000000


@dsl_user_op
def _tcgen05_gemm(acc, a, b, sa, sb, accumulate, byte, n, nv, wide, ts=False, *, loc=None, ip=None):
    # Each pair has 256 rows. K96 and MX select bytes in a shared word.
    code = "mxf4nvf4.block_scale.block16" if nv else "mxf8f6f4.block_scale.scale_vec::1X"
    fmt = ((1 << 7) | (1 << 10)) if nv else (1 << 23)
    desc = (1 << 28) | ((n // 8) << 17) | fmt | (byte << 29) | (byte << 4)
    if wide:
        desc -= 1 << 31
    bank = (byte << 30) if byte < 2 else (byte - 4) << 30
    source = "[$1]" if ts else "$1"
    _asm(
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        f"tcgen05.mma.cta_group::2.kind::{code} [$0], {source}, $2, $6, [$3], [$4], p; }}",
        "r,r,l,r,r,r,r" if ts else "r,l,l,r,r,r,r",
        acc,
        a,
        b,
        sa | Int32(bank),
        sb | Int32(bank),
        Int32(accumulate),
        Int32(desc),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _read_16rows(addr, *, loc=None, ip=None):
    """Read 32x64 FP32 output accumulator via 16x32bx2 so each lane holds 2 coalesced rows."""
    ty = T.f32()
    code = []
    for part in range(4):
        regs = ",".join("$" + str(16 * part + j) for j in range(16))
        base = 64 + part // 2
        code.append(f"tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {{{regs}}}, [${base}+{32 * (part % 2)}], 16;")
    code.append("tcgen05.wait::ld.sync.aligned;")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 64),
        [v.ir_value(loc=loc, ip=ip) for v in (addr, addr + (16 << 16))],
        " ".join(code),
        "=f," * 64 + "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(64))


@dsl_user_op
def _write_pair_oai(values, prob, out, rows, width, *, loc=None, ip=None):
    """Scale 2x32 FP32 outputs by uniform prob, convert to BF16, and issue coalesced 32B stores."""
    code = [
        "{ .reg .f32 x, y; .reg .b64 f, xy; .reg .pred alive; .reg .b32 v<32>;",
        "mov.b64 f, {$0,$0};",
    ]
    for i in range(32):
        code.append(
            f"mov.b64 xy, {{${3 + 2 * i},${4 + 2 * i}}}; mul.rn.f32x2 xy, xy, f; "
            f"mov.b64 {{x,y}}, xy; cvt.rn.bf16x2.f32 v{i}, y, x;"
        )
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $2, {16 * row};")
        for z in range(2):
            regs = ",".join(f"v{16 * row + 8 * z + h}" for h in range(8))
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
def _encode_nvfp4_block(words, gain, *, loc=None, ip=None):
    """Encode 16 BF16 values into 8 bytes of E2M1 + 1 byte E4M3FN scale matching _nvfp4.py."""
    code = [
        "{ .reg .f32 h<16>, peak<16>, fac, scale, inv, c32, one;",
        ".reg .b32 bits; .reg .b16 halfw; .reg .b8 n<4>; .reg .b64 gpair, factor, pair;",
        "mov.f32 c32, 0f42000000; mov.f32 one, 0f3f800000;",
        "mov.b64 factor, {c32, c32}; mov.b64 gpair, {$11, $11};",
    ]
    for i in range(8):
        code.append(f"shl.b32 h{2 * i}, ${3 + i}, 16; and.b32 h{2 * i + 1}, ${3 + i}, 0xffff0000;")
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(
            f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; "
            f"mul.rn.f32x2 pair, pair, gpair; mov.b64 {pair}, pair;"
        )
    ops, peak = _tree_max([f"h{i}" for i in range(16)])
    code.extend(ops)
    code.extend(
        [
            f"mul.rn.f32 fac, {peak}, 0f3e2aaaab;",
            "max.f32 fac, fac, 0f3c800000; min.f32 fac, fac, 0f43e00000;",
            "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
            "cvt.u32.u16 $2, halfw;",
            "cvt.rn.f16x2.e4m3x2 bits, halfw; mov.b32 {halfw,_}, bits;",
            "cvt.f32.f16 scale, halfw; div.rn.f32 inv, one, scale;",
            "mov.b64 factor, {inv, inv};",
        ]
    )
    for i in range(0, 16, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;")
        code.append(f"cvt.rn.satfinite.e2m1x2.f32 n{(i // 2) % 4}, h{i + 1}, h{i};")
        if i == 6:
            code.append("mov.b32 $0, {n0,n1,n2,n3};")
        elif i == 14:
            code.append("mov.b32 $1, {n0,n1,n2,n3};")
    code.append("}")
    ty = T.i32()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 3),
        [w.ir_value(loc=loc, ip=ip) for w in words] + [gain.ir_value(loc=loc, ip=ip)],
        " ".join(code),
        "=r,=r,=r," + ",".join(["r"] * 8) + ",f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(cutlass.Int32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(3))


def _grouped_stages(payload, scales, atoms):
    """Convert [expert, part, step, N, bytes] into consecutive K stages."""
    experts, parts, steps, width, row_bytes = payload.shape
    tiles = (row_bytes + 127) // 128
    panels = (width + 127) // 128
    pad = torch.nn.functional.pad
    if row_bytes != tiles * 128:
        payload = pad(payload, (0, tiles * 128 - row_bytes))
    scale_padding = (0, tiles * atoms * 4 - scales.size(-1), 0, panels * 128 - width)
    if any(scale_padding):
        scales = pad(scales, scale_padding)

    prefix = (experts, parts, steps)
    q = payload.reshape(*prefix, width, tiles, 128).transpose(3, 4).contiguous().flatten(2, 3)
    # Four adjacent scales make a word. Within a 128-row panel, store the
    # four words belonging to the same lane together.
    sf = scales.reshape(*prefix, panels, 4, 32, tiles, atoms, 4)
    sf = sf.permute(0, 1, 2, 6, 3, 7, 5, 4, 8).contiguous().flatten(2, 3)
    return q.flatten(1, 2), sf.flatten(1, 2)


def _pack_grouped(
    wg_q, wg_sf, wu_q, wu_sf, w2_q, w2_sf, parts, n_step, atoms, k64, *, down_step, interleave_fc1=False
):
    experts, inter_dim, _ = wg_q.shape
    dim = w2_q.size(1)
    # FC1 pairs equal gate and up halves. The NVFP4 K64 path also
    # requires whole 192-channel groups for its second projection.
    extra_i = (-inter_dim) % (192 if k64 else (n_step // 2) * parts)
    extra_d = (-dim) % down_step
    pad = torch.nn.functional.pad

    def pair(gate, up, *, scales=False):
        if extra_i:
            gate = pad(gate, (0, 0, 0, extra_i))
            up = pad(up, (0, 0, 0, extra_i))
        if interleave_fc1:
            # Apply the same permutation to payload and scales before K staging.
            # Each 32-channel group keeps its original position in Z and FC2.
            assert n_step in (128, 256) and not extra_i and parts == atoms == 1
            # Each output group has 32 gate and 32 up channels. A half
            # panel stores all its K strips together for both payload and scales.
            layout = (experts, parts, -1, n_step // 64, 32, gate.size(-1))
            return torch.cat((gate.view(layout), up.view(layout)), dim=4).flatten(3, 4)
        layout = (experts, parts, -1, n_step // 2, gate.size(-1))
        packed = torch.cat((gate.view(layout), up.view(layout)), dim=3)
        if scales and parts == 1 and atoms == 1 and extra_i:
            # The narrow FC1 tile consumes adjacent gate and up scales.
            # Each CTA still fetches its own half of the full weight tile.
            left = inter_dim % (n_step // 2)
            packed[:, :, -1, left : 2 * left].copy_(packed[:, :, -1, n_step // 2 : n_step // 2 + left])
        return packed

    def split_columns(t):
        # Masked FC1 output columns never extend the FC2 reduction.
        extra_k = 0 if atoms == 1 and parts == 1 else extra_i
        if extra_k or extra_d:
            divisor = inter_dim // t.size(-1)
            t = pad(t, (0, extra_k // divisor, 0, extra_d))
        return t.view(experts, t.size(1) // down_step, down_step, parts, -1).permute(0, 3, 1, 2, 4)

    first = _grouped_stages(pair(wg_q, wu_q), pair(wg_sf, wu_sf, scales=True), atoms)
    second = _grouped_stages(split_columns(w2_q), split_columns(w2_sf), atoms)
    return *first, *second


def pack_grouped_n256(wg_q, wg_sf, wu_q, wu_sf, w2_q, w2_sf):
    """Pack NVFP4 D=512, I=2048 weights for N=256 with 32-row interleaved gate/up groups."""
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
def _swiglu_oai_x64_fast(
    tm_addr,
    data,
    scale,
    gain,
    restore,
    release,
    z_in_tmem=None,
    *,
    xorsign: bool = True,
    cross_blk: bool = True,
    static_z_in_tmem: bool | None = None,
    fast_e4m3: bool = True,
    loc=None,
    ip=None,
):
    """Bit-exact x64 TMEM load + sliding-window EX2/RCP/FMUL2 OAI SwiGLU + NVFP4 block-16 quant."""
    code = [
        "{ .reg .f32 g<32>, u<32>, h<16>, peak<16>, fac, inv, sa, sb, ea, eb, ra, rb;",
        ".reg .b32 bits, p<4>, sf<2>;",
        ".reg .b64 pair, factor, gx2, ux2, sx2, c_alpha, c_log2e, c_one, c_bias, c_rest, c_gain;",
        ".reg .b16 halfw; .reg .b8 nibble<4>; .reg .pred is_unit;",
        "setp.eq.f32 is_unit, $4, 0f3f800000;",
        "mov.b64 c_alpha, 0xb859db23b859db23;",
        "mov.b64 c_log2e, 0x3fb8aa3b3fb8aa3b;",
        "mov.b64 c_one,   0x3f8000003f800000;",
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

    def clamp_u(ui, uj):
        if xorsign:
            return f"min.xorsign.abs.f32 {ui}, {ui}, 0f48600000; min.xorsign.abs.f32 {uj}, {uj}, 0f48600000;"
        return (
            f"max.f32 {ui}, {ui}, 0fc8600000; max.f32 {uj}, {uj}, 0fc8600000;"
            f" min.f32 {ui}, {ui}, 0f48600000; min.f32 {uj}, {uj}, 0f48600000;"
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

    if not cross_blk:
        for blk in range(2):
            b = blk * 16
            code.append(
                f"min.f32 g{b}, g{b}, 0f48600000; min.f32 g{b+1}, g{b+1}, 0f48600000;"
                f" mov.b64 gx2, {{g{b},g{b+1}}}; mul.rn.f32x2 sx2, gx2, c_alpha;"
                f" mul.rn.f32x2 sx2, sx2, c_log2e; mov.b64 {{sa,sb}}, sx2;"
                f" ex2.approx.ftz.f32 ea, sa; ex2.approx.ftz.f32 eb, sb;"
                f" {clamp_u(f'u{b}', f'u{b+1}')}"
            )
            for p in range(8):
                i = 2 * p
                gi, gj = f"g{b+i}", f"g{b+i+1}"
                ui, uj = f"u{b+i}", f"u{b+i+1}"
                code.append(
                    f"mov.b64 sx2, {{ea,eb}}; add.rn.f32x2 sx2, sx2, c_one; mov.b64 {{sa,sb}}, sx2;"
                    f" rcp.approx.ftz.f32 ra, sa; rcp.approx.ftz.f32 rb, sb;"
                    f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{{ui},{uj}}}, ux2;"
                )
                if p + 1 < 8:
                    ni, nj = b + i + 2, b + i + 3
                    code.append(
                        f"min.f32 g{ni}, g{ni}, 0f48600000; min.f32 g{nj}, g{nj}, 0f48600000;"
                        f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 sx2, gx2, c_alpha;"
                        f" mul.rn.f32x2 sx2, sx2, c_log2e; mov.b64 {{sa,sb}}, sx2;"
                        f" ex2.approx.ftz.f32 ea, sa; ex2.approx.ftz.f32 eb, sb;"
                        f" {clamp_u(f'u{ni}', f'u{nj}')}"
                    )
                code.append(
                    f"mov.b64 gx2, {{{gi},{gj}}}; mov.b64 sx2, {{ra,rb}};"
                    f" mul.rn.f32x2 sx2, gx2, sx2; mov.b64 ux2, {{{ui},{uj}}};"
                    f" mul.rn.f32x2 sx2, sx2, ux2; mov.b64 {{h{i},h{i+1}}}, sx2;"
                )
            code.append(f"@is_unit bra.uni L_swq_{blk};")
            for i in range(0, 16, 2):
                code.append(
                    f"mov.b64 sx2, {{h{i},h{i+1}}}; mul.rn.f32x2 sx2, sx2, c_gain; mov.b64 {{h{i},h{i+1}}}, sx2;"
                )
            code.append(f"L_swq_{blk}:")
            ops, peak = _tree_max([f"h{i}" for i in range(16)])
            code.extend(ops)
            code.extend(scale_and_inv(blk, peak))
            for i in range(0, 16, 2):
                code.append(
                    f"mov.b64 pair, {{h{i},h{i+1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i+1}}}, pair;"
                    f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i+1}, h{i};"
                )
                if i == 6:
                    code.append(f"mov.b32 p{2 * blk}, {{nibble0,nibble1,nibble2,nibble3}};")
                elif i == 14:
                    code.append(f"mov.b32 p{2 * blk + 1}, {{nibble0,nibble1,nibble2,nibble3}};")
    else:
        # Cross-block continuous 16-pair sliding window: interleave blk=1 ex2+rcp into blk=0 quant tail
        # using dead g0..15/u0..15 (0 extra registers).
        code.append(
            "min.f32 g0, g0, 0f48600000; min.f32 g1, g1, 0f48600000;"
            " mov.b64 gx2, {g0,g1}; mul.rn.f32x2 sx2, gx2, c_alpha;"
            " mul.rn.f32x2 sx2, sx2, c_log2e; mov.b64 {sa,sb}, sx2;"
            " ex2.approx.ftz.f32 ea, sa; ex2.approx.ftz.f32 eb, sb;"
            f" {clamp_u('u0', 'u1')}"
        )
        for p in range(8):
            i = 2 * p
            gi, gj, ui, uj = f"g{i}", f"g{i+1}", f"u{i}", f"u{i+1}"
            code.append(
                f"mov.b64 sx2, {{ea,eb}}; add.rn.f32x2 sx2, sx2, c_one; mov.b64 {{sa,sb}}, sx2;"
                f" rcp.approx.ftz.f32 ra, sa; rcp.approx.ftz.f32 rb, sb;"
                f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{{ui},{uj}}}, ux2;"
            )
            if p + 1 < 8:
                ni, nj = i + 2, i + 3
                code.append(
                    f"min.f32 g{ni}, g{ni}, 0f48600000; min.f32 g{nj}, g{nj}, 0f48600000;"
                    f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 sx2, gx2, c_alpha;"
                    f" mul.rn.f32x2 sx2, sx2, c_log2e; mov.b64 {{sa,sb}}, sx2;"
                    f" ex2.approx.ftz.f32 ea, sa; ex2.approx.ftz.f32 eb, sb;"
                    f" {clamp_u(f'u{ni}', f'u{nj}')}"
                )
            else:
                # Immediately kick off blk=1 pair 0 (g16, g17) while finishing blk=0 pair 7!
                code.append(
                    "min.f32 g16, g16, 0f48600000; min.f32 g17, g17, 0f48600000;"
                    " mov.b64 gx2, {g16,g17}; mul.rn.f32x2 sx2, gx2, c_alpha;"
                    " mul.rn.f32x2 sx2, sx2, c_log2e; mov.b64 {sa,sb}, sx2;"
                    " ex2.approx.ftz.f32 ea, sa; ex2.approx.ftz.f32 eb, sb;"
                    f" {clamp_u('u16', 'u17')}"
                )
            code.append(
                f"mov.b64 gx2, {{{gi},{gj}}}; mov.b64 sx2, {{ra,rb}};"
                f" mul.rn.f32x2 sx2, gx2, sx2; mov.b64 ux2, {{{ui},{uj}}};"
                f" mul.rn.f32x2 sx2, sx2, ux2; mov.b64 {{h{i},h{i+1}}}, sx2;"
            )
        code.append("@is_unit bra.uni L_swq_0;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 sx2, {{h{i},h{i+1}}}; mul.rn.f32x2 sx2, sx2, c_gain; mov.b64 {{h{i},h{i+1}}}, sx2;"
            )
        code.append("L_swq_0:")
        ops0, peak0 = _tree_max([f"h{i}" for i in range(16)])
        code.extend(ops0)
        code.extend(scale_and_inv(0, peak0))
        # Interleave blk=0 quant (8 pairs) with blk=1 full SwiGLU (8 pairs -> results stored in dead u0..15)!
        for p in range(8):
            i = 2 * p
            gi, gj = f"g{16 + i}", f"g{17 + i}"
            ui, uj = f"u{16 + i}", f"u{17 + i}"
            code.append(
                f"mov.b64 sx2, {{ea,eb}}; add.rn.f32x2 sx2, sx2, c_one; mov.b64 {{sa,sb}}, sx2;"
                f" rcp.approx.ftz.f32 ra, sa; rcp.approx.ftz.f32 rb, sb;"
                f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{{ui},{uj}}}, ux2;"
                f" mov.b64 pair, {{h{i},h{i+1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i+1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{p % 4}, h{i+1}, h{i};"
            )
            if p == 3:
                code.append("mov.b32 p0, {nibble0,nibble1,nibble2,nibble3};")
            elif p == 7:
                code.append("mov.b32 p1, {nibble0,nibble1,nibble2,nibble3};")
            if p + 1 < 8:
                ni, nj = 16 + i + 2, 16 + i + 3
                code.append(
                    f"min.f32 g{ni}, g{ni}, 0f48600000; min.f32 g{nj}, g{nj}, 0f48600000;"
                    f" mov.b64 gx2, {{g{ni},g{nj}}}; mul.rn.f32x2 sx2, gx2, c_alpha;"
                    f" mul.rn.f32x2 sx2, sx2, c_log2e; mov.b64 {{sa,sb}}, sx2;"
                    f" ex2.approx.ftz.f32 ea, sa; ex2.approx.ftz.f32 eb, sb;"
                    f" {clamp_u(f'u{ni}', f'u{nj}')}"
                )
            # h[i], h[i+1] are NOW DEAD after cvt.e2m1x2 -> write blk=1 SwiGLU directly into h[i], h[i+1]!
            code.append(
                f"mov.b64 gx2, {{{gi},{gj}}}; mov.b64 sx2, {{ra,rb}};"
                f" mul.rn.f32x2 sx2, gx2, sx2; mov.b64 ux2, {{{ui},{uj}}};"
                f" mul.rn.f32x2 sx2, sx2, ux2; mov.b64 {{h{i},h{i+1}}}, sx2;"
            )
        code.append("@is_unit bra.uni L_swq_1;")
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 sx2, {{h{i},h{i+1}}}; mul.rn.f32x2 sx2, sx2, c_gain; mov.b64 {{h{i},h{i+1}}}, sx2;"
            )
        code.append("L_swq_1:")
        ops1, peak1 = _tree_max([f"h{i}" for i in range(16)])
        code.extend(ops1)
        code.extend(scale_and_inv(1, peak1))
        for i in range(0, 16, 2):
            code.append(
                f"mov.b64 pair, {{h{i},h{i+1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i+1}}}, pair;"
                f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i+1}, h{i};"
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
