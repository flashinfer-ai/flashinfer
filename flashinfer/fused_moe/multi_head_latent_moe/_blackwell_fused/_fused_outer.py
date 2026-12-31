# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM103 2-CTA (and small-T 1-CTA wave-tail) tcgen05 BF16 fused outer projections."""

from __future__ import annotations

import logging  # noqa: I001
from functools import cache
from time import perf_counter

import cutlass
import cutlass.cute as cute  # noqa: PLR0402
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from ._primitives import (
    _bar_address,
    _descriptor,
    _done,
    _notify,
    _take,
    _transfer,
    _asm,
    ld_shared_u32,
    shared_address,
    tcgen05_fence_after,
    tcgen05_fence_before,
)

_LOG = logging.getLogger(__name__)

# Tile geometry: 2-CTA cluster computes 256x256x64 (128 rows/CTA, 128 B-cols/CTA, K=64 BF16 = 128 B).
_M_CTA = 128
_M_PAIR = 256
_N_CTA = 128
_N_PAIR = 256
_K_TILE = 64
_K_BYTES = _K_TILE * 2  # 128 bytes (exact SW128 swizzle atom)
_A_BYTES = _M_CTA * _K_BYTES  # 16,384 bytes
_B_BYTES = _N_CTA * _K_BYTES  # 16,384 bytes
_STAGE_BYTES = _A_BYTES + _B_BYTES  # 32,768 bytes
_STAGES = 7  # 7 * 32 KiB = 224 KiB SMEM (< 227 KiB SM103 limit)
_ACC_SLOTS = 2  # 2 * 256 = 512 TMEM columns (100% double-buffered epilogue overlap)
_META_SLOTS = 16  # Ring depth >> max TMA-to-epilogue lead (<= 3 tiles)
_SW128_DESC = (2 << 61) | (1 << 46) | (64 << 32)
# tcgen05.mma.cta_group::2.kind::f16: D=F32 (1<<4), A=BF16 (1<<7), B=BF16 (1<<10), N=256 (32<<17), M=256 (16<<24).
_BF16_IDESC = (
    (1 << 4) | (1 << 7) | (1 << 10) | ((_N_PAIR // 8) << 17) | ((_M_PAIR // 16) << 24)
)
# tcgen05.mma.cta_group::2.kind::f16: D=F32, A=BF16, B=BF16, N=192 (24<<17), M=256 (16<<24).
_N_CTA_96 = 96
_N_PAIR_192 = 192
_B_BYTES_96 = _N_CTA_96 * _K_BYTES  # 12,288 bytes
_STAGE_BYTES_192 = _A_BYTES + _B_BYTES_96  # 28,672 bytes
_STAGES_N192 = 8  # 8 * 28 KiB = 224 KiB SMEM (< 227 KiB SM103 limit)
_BF16_IDESC_2CTA_N192 = (
    (1 << 4)
    | (1 << 7)
    | (1 << 10)
    | ((_N_PAIR_192 // 8) << 17)
    | ((_M_PAIR // 16) << 24)
)
# tcgen05.mma.cta_group::1.kind::f16: D=F32, A=BF16, B=BF16, N=256 (32<<17), M=128 (8<<24).
_BF16_IDESC_1CTA = (
    (1 << 4) | (1 << 7) | (1 << 10) | ((_N_PAIR // 8) << 17) | ((_M_CTA // 16) << 24)
)
_EVICT_NORMAL = 0x1000000000000000
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
# Above 4096 rows, mRecv [W, M, width] (>64 MiB) + 32 MiB W_merge strip exceeds per-die L2;
# evicting streaming A protects W_merge (_EVICT_LAST) and epilogue residual streams.
_UNPACK_A_EF_MIN_ROWS = 4096


def _resolve_unpack_a_evict_first(
    rows: int, *, use_n192: bool, a_evict_first: bool | None
) -> bool:
    """Resolve 2-CTA unpack-merge TMA A-load L2::evict_first policy."""
    if a_evict_first is not None:
        return a_evict_first
    return True if use_n192 else (rows > _UNPACK_A_EF_MIN_ROWS)


_STAGES_1CTA = 4  # 4 * (16 KiB A + 32 KiB B) = 192 KiB SMEM (< 227 KiB SM103 limit)
_B_BYTES_1CTA = _N_PAIR * _K_BYTES  # 32,768 bytes
_STAGE_BYTES_1CTA = _A_BYTES + _B_BYTES_1CTA  # 49,152 bytes

_SPLIT_GROUP_N = 11  # 33 MiB B per strip (<= 64 MiB per-die L2), 3 strips instead of 4 (-19.3% DRAM reads)
_MERGE_GROUP_N = 8  # 32 MiB B per strip (3 exact strips of 8 N-tiles)
_MERGE_SMALL_GROUP_N = (
    12  # 48 MiB B per strip (2 exact strips) for small-T rows<=16384 with a_evict_first
)
_MERGE_SMALL_GN_MAX_ROWS = 16384
_MERGE_GROUP_N_192 = (
    16  # 48 MiB B per strip for N=192 (2 exact strips of 16 covering 32 N-tiles)
)


def _resolve_unpack_n256_group_n(
    rows: int, n_dim: int, *, a_evict_first: bool, group_n: int | None
) -> int:
    """Resolve 2-CTA 256x256 unpack-merge N-strip width."""
    if group_n is not None:
        return group_n
    if (
        a_evict_first
        and rows <= _MERGE_SMALL_GN_MAX_ROWS
        and (n_dim // _N_PAIR) % _MERGE_SMALL_GROUP_N == 0
    ):
        return _MERGE_SMALL_GROUP_N
    return _MERGE_GROUP_N


def _resolve_unpack_variant(
    rows: int,
    n_dim: int,
    sms: int,
    *,
    use_1cta: bool | None,
    use_n192: bool | None,
) -> str:
    """Resolve unpack-merge tile variant, preferring 2-CTA 256x192 ahead of 1-CTA."""
    if use_1cta is True:
        return "1cta"
    if use_n192 is True:
        return "n192"
    if use_n192 is None and _should_use_n192_unpack_merge(rows, n_dim, sms):
        return "n192"
    if use_1cta is None and _should_use_1cta_unpack_merge(rows, n_dim, sms):
        return "1cta"
    return "n256"


_TMA_WARP = 4
_MMA_WARP = 5
_THREADS = 192  # Warps 0..3: epilogue warpgroup (128 threads); Warp 4: TMA; Warp 5: MMA

# Fallback per-device self-resetting work queue for single-stream standalone calls.
# Callers running concurrent CUDA graphs/streams pass their own private 8-byte counter tensor.
_DEFAULT_COUNTERS: dict[int, torch.Tensor] = {}


def make_counter(device: torch.device | None = None) -> torch.Tensor:
    """Allocate a private 8-byte self-resetting work queue counter for concurrent graph isolation."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return torch.zeros(2, dtype=torch.int32, device=device)


def _resolve_counter(
    device: torch.device, counter: torch.Tensor | None
) -> torch.Tensor:
    if counter is not None:
        if (
            counter.device != device
            or counter.dtype != torch.int32
            or counter.shape != (2,)
            or not counter.is_contiguous()
            or counter.data_ptr() % 8
        ):
            raise ValueError(
                "Expected contiguous 8-byte aligned int32[2] counter on the same device"
            )
        return counter
    idx = device.index
    buf = _DEFAULT_COUNTERS.get(idx)
    if buf is None:
        buf = make_counter(device)
        _DEFAULT_COUNTERS[idx] = buf
    return buf


@cute.jit
def _wait_relaxed(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _wait_meta(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _wait_cta_relaxed(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _wait_cta_acquire(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@dsl_user_op
def _st_dsmem_s32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared::cluster.s32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_s32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.s32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _arrive_cta(bar, *, loc=None, ip=None):
    _asm(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [$0];",
        "r",
        shared_address(bar),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _done_1cta(bar, *, loc=None, ip=None):
    _asm(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r",
        shared_address(bar),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tma_1cta(
    dst_smem, desc, coords, mbar_addr, policy: cutlass.Constexpr, *, loc=None, ip=None
):
    if len(coords) == 2:
        _asm(
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[$0], [$1, {$2, $3}], [$4], $5;",
            "r,l,r,r,r,l",
            Int32(dst_smem),
            desc,
            Int32(coords[0]),
            Int32(coords[1]),
            Int32(mbar_addr),
            Int64(policy),
            loc=loc,
            ip=ip,
        )
    else:
        _asm(
            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
            "[$0], [$1, {$2, $3, $4}], [$5], $6;",
            "r,l,r,r,r,r,l",
            Int32(dst_smem),
            desc,
            Int32(coords[0]),
            Int32(coords[1]),
            Int32(coords[2]),
            Int32(mbar_addr),
            Int64(policy),
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _take_acqrel(counter, amount, *, loc=None, ip=None):
    """GPU-scoped acquire-release atomic add ordering prior queue claims before counter reset."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [counter.ir_value(loc=loc, ip=ip), amount.ir_value(loc=loc, ip=ip)],
            "atom.global.acq_rel.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _reset_counter(counter, *, loc=None, ip=None):
    """GPU-scoped release 64-bit reset of the 8-byte [claim, done] counter pair."""
    llvm.inline_asm(
        None,
        [counter.ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.u64 [$0], 0;",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16(acc, a_desc, b_desc, accumulate, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; "
        "tcgen05.mma.cta_group::2.kind::f16 [$0], $1, $2, $4, p; }",
        "r,l,l,r,r",
        acc,
        a_desc,
        b_desc,
        Int32(accumulate),
        Int32(_BF16_IDESC),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16_n192(acc, a_desc, b_desc, accumulate, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; "
        "tcgen05.mma.cta_group::2.kind::f16 [$0], $1, $2, $4, p; }",
        "r,l,l,r,r",
        acc,
        a_desc,
        b_desc,
        Int32(accumulate),
        Int32(_BF16_IDESC_2CTA_N192),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16_1cta(acc, a_desc, b_desc, accumulate, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $4, p; }",
        "r,l,l,r,r",
        acc,
        a_desc,
        b_desc,
        Int32(accumulate),
        Int32(_BF16_IDESC_1CTA),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _read_16rows(addr, *, loc=None, ip=None):
    """Read 32x64 FP32 TMEM tile via 16x32bx2 so each lane holds 2 coalesced rows x 32 cols."""
    ty = T.f32()
    code = []
    for part in range(4):
        regs = ",".join("$" + str(16 * part + j) for j in range(16))
        base = 64 + part // 2
        code.append(
            f"tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {{{regs}}}, [${base}+{32 * (part % 2)}], 16;"
        )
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
    return tuple(
        Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(64)
    )


@dsl_user_op
def _store_bf16_pair(
    values, out_ptr, rows_left, row_stride_elems, *, loc=None, ip=None
):
    """Convert 2x32 FP32 accumulator values to BF16 and issue 32B streaming stores (.cs)."""
    code = ["{ .reg .pred alive; .reg .b32 v<32>;"]
    for i in range(32):
        code.append(f"cvt.rn.bf16x2.f32 v{i}, ${3 + 2 * i + 1}, ${3 + 2 * i};")
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $1, {16 * row};")
        for z in range(2):
            regs = ",".join(f"v{16 * row + 8 * z + h}" for h in range(8))
            offset_bytes = 32 * row * row_stride_elems + 64 * z
            code.append(f"@alive st.global.cs.v8.b32 [$0+{offset_bytes}], {{{regs}}};")
    code.append("}")
    llvm.inline_asm(
        None,
        [
            out_ptr.ir_value(loc=loc, ip=ip),
            rows_left.ir_value(loc=loc, ip=ip),
            Int32(row_stride_elems).ir_value(loc=loc, ip=ip),
            *[v.ir_value(loc=loc, ip=ip) for v in values],
        ],
        " ".join(code),
        "l,r,r" + ",f" * 64 + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_bf16_pair_add_two(
    values,
    out_ptr,
    shared_ptr,
    specific_ptr,
    rows_left,
    row_stride_elems,
    *,
    loc=None,
    ip=None,
):
    """Compute bf16(acc) + (shared + specific) in exact BF16 RN with L2-preserving coherent I/O."""
    code = ["{ .reg .pred alive; .reg .b32 v<32>, s<16>, p<16>, t;"]
    for i in range(32):
        code.append(f"cvt.rn.bf16x2.f32 v{i}, ${5 + 2 * i + 1}, ${5 + 2 * i};")
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $3, {16 * row};")
        for z in range(2):
            offset_bytes = 32 * row * row_stride_elems + 64 * z
            s_regs = ",".join(f"s{8 * z + h}" for h in range(8))
            p_regs = ",".join(f"p{8 * z + h}" for h in range(8))
            code.append(
                f"@alive ld.global.L1::no_allocate.L2::evict_first.v8.b32 {{{s_regs}}}, [$1+{offset_bytes}];"
            )
            code.append(
                f"@alive ld.global.L1::no_allocate.L2::evict_first.v8.b32 {{{p_regs}}}, [$2+{offset_bytes}];"
            )
        for z in range(2):
            offset_bytes = 32 * row * row_stride_elems + 64 * z
            for h in range(8):
                vi = 16 * row + 8 * z + h
                si = 8 * z + h
                code.append(
                    f"@alive add.rn.bf16x2 t, s{si}, p{si}; @alive add.rn.bf16x2 v{vi}, v{vi}, t;"
                )
            v_regs = ",".join(f"v{16 * row + 8 * z + h}" for h in range(8))
            code.append(
                f"@alive st.global.L1::no_allocate.L2::evict_first.v8.b32 [$0+{offset_bytes}], {{{v_regs}}};"
            )
    code.append("}")
    llvm.inline_asm(
        None,
        [
            out_ptr.ir_value(loc=loc, ip=ip),
            shared_ptr.ir_value(loc=loc, ip=ip),
            specific_ptr.ir_value(loc=loc, ip=ip),
            rows_left.ir_value(loc=loc, ip=ip),
            Int32(row_stride_elems).ir_value(loc=loc, ip=ip),
            *[v.ir_value(loc=loc, ip=ip) for v in values],
        ],
        " ".join(code),
        "l,l,l,r,r" + ",f" * 64 + ",~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _decode_tile_nstrip(
    tile_idx, m_tiles, n_tiles: cutlass.Constexpr, group_n: cutlass.Constexpr
):
    """L2-optimal vertical N-strip swizzle with serpentine M traversal."""
    if cutlass.const_expr(group_n >= n_tiles):
        m_tile = tile_idx // n_tiles
        n_tile = tile_idx - m_tile * n_tiles
        return m_tile, n_tile
    strip_tiles = m_tiles * group_n
    strip_id = tile_idx // strip_tiles
    first_n = strip_id * group_n
    in_strip = tile_idx - strip_id * strip_tiles
    if cutlass.const_expr(n_tiles % group_n == 0):
        m_local = in_strip // group_n
        n_local = in_strip - m_local * group_n
    else:
        rem_n = n_tiles - first_n
        actual_gn = group_n if rem_n >= group_n else rem_n
        m_local = in_strip // actual_gn
        n_local = in_strip - m_local * actual_gn
    m_tile = (m_tiles - 1 - m_local) if ((strip_id & 1) != 0) else m_local
    n_tile = first_n + n_local
    return m_tile, n_tile


@cute.jit
def _publish_pair_unit(bar_meta, meta_ptr, seq, unit):
    slot = seq & (_META_SLOTS - 1)
    for r in cutlass.range_constexpr(2):
        _st_dsmem_s32(_bar_address(meta_ptr + slot, Int32(r)), unit)
        _asm(
            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];",
            "r",
            _bar_address(bar_meta + slot, Int32(r)),
        )


@cute.jit
def _read_unit(bar_meta, meta_ptr, seq):
    slot = seq & (_META_SLOTS - 1)
    phase = (seq >> 4) & 1
    _wait_meta(bar_meta + slot, phase)
    return Int32(ld_shared_u32(shared_address(meta_ptr + slot)))


@cute.jit
def _publish_cta_unit(bar_meta, meta_ptr, seq, unit):
    slot = seq & (_META_SLOTS - 1)
    _st_shared_s32(shared_address(meta_ptr + slot), unit)
    _arrive_cta(bar_meta + slot)


@cute.jit
def _read_cta_unit(bar_meta, meta_ptr, seq):
    slot = seq & (_META_SLOTS - 1)
    phase = (seq >> 4) & 1
    _wait_cta_acquire(bar_meta + slot, phase)
    return Int32(ld_shared_u32(shared_address(meta_ptr + slot)))


def _validate_stages(stages: int, max_stages: int) -> int:
    if (
        isinstance(stages, bool)
        or not isinstance(stages, int)
        or not (1 <= stages <= max_stages)
    ):
        raise ValueError(
            f"stages must be an integer in [1, {max_stages}], got {stages!r}"
        )
    return stages


def _check_out_residual_aliasing(
    out: torch.Tensor, residuals: tuple[torch.Tensor, ...]
) -> None:
    """Allow exact element-for-element aliasing (out.data_ptr == res.data_ptr) or disjoint buffers; reject shifted overlap."""
    out_lo = out.data_ptr()
    out_hi = out_lo + out.numel() * out.element_size()
    for res in residuals:
        res_lo = res.data_ptr()
        if res_lo == out_lo:
            continue
        res_hi = res_lo + res.numel() * res.element_size()
        if out_lo < res_hi and res_lo < out_hi:
            raise ValueError(
                "Shifted partial memory overlap between out and residual tensor is prohibited"
            )


class FusedSplitPackSm103:
    """Fused BF16 split projection [M, 6144] x [8192, 6144]^T -> peer-major [W, M, width]."""

    def __init__(
        self,
        peers: int,
        width: int,
        k_dim: int = 6144,
        stages: int = _STAGES,
        group_n: int = _SPLIT_GROUP_N,
    ):
        if peers not in (4, 8) or peers * width != 8192 or width % _N_PAIR != 0:
            raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) layout")
        if k_dim <= 0 or k_dim % _K_TILE != 0:
            raise ValueError("k_dim must be a positive multiple of 64")
        if group_n <= 0:
            raise ValueError("group_n must be positive")
        stages = _validate_stages(stages, _STAGES)
        self.peers = peers
        self.width = width
        self.n_dim = peers * width
        self.k_dim = k_dim
        self.k_tiles = k_dim // _K_TILE
        self.n_units = self.n_dim // _N_PAIR
        self.tiles_per_peer = width // _N_PAIR
        self.stages = stages
        self.group_n = group_n
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mA.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, rows)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.n_dim)),
        )
        a_tile = (_K_BYTES, _M_CTA)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(a_atom, b_atom, mOut, mCounter, rows, grid_ctas).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_PAIR - 1)) // _M_PAIR
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = mOut.iterator.toint()

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0 if raw0 < total_units else Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    m_cta = m_tile * _M_PAIR + rank * _M_CTA
                    n_cta = n_tile * _N_PAIR + rank * _N_CTA
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        if primed != 0:
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                        full_addr = _bar_address(bar + self.full_off + slot, Int32(0))
                        a_dst = base + slot * _STAGE_BYTES
                        b_dst = a_dst + _A_BYTES
                        k_bytes = k * _K_BYTES
                        _transfer(
                            a_dst,
                            a_desc,
                            (k_bytes, m_cta),
                            full_addr,
                            None,
                            _EVICT_NORMAL,
                        )
                        _transfer(
                            b_dst,
                            b_desc,
                            (k_bytes, n_cta),
                            full_addr,
                            None,
                            _EVICT_LAST,
                        )
                        _asm(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                            "r,r",
                            full_addr,
                            Int32(_STAGE_BYTES),
                        )
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                            primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw if raw < total_units else Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_PAIR + rank * _M_CTA
                peer = n_tile // self.tiles_per_peer
                local_n = (n_tile - peer * self.tiles_per_peer) * _N_PAIR

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                peer_base = (
                    Int64(peer) * Int64(rows) + Int64(m_cta + first_row)
                ) * self.width

                for c in cutlass.range_constexpr(4):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = local_n + c * 64 + col_lane
                        out_ptr = out_base + (peer_base + col) * 2
                        _store_bf16_pair(v, out_ptr, valid - first_row, self.width)

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acqrel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class FusedUnpackMergeSm103:
    """Fused BF16 unpack+merge [W, M, width] x [6144, 8192]^T (+ optional shared+specific) -> [M, 6144]."""

    def __init__(
        self,
        peers: int,
        width: int,
        n_dim: int = 6144,
        add_residuals: bool = True,
        stages: int = _STAGES,
        group_n: int = _MERGE_GROUP_N,
        a_evict_first: bool = False,
    ):
        if peers not in (4, 8) or peers * width != 8192 or width % _K_TILE != 0:
            raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) layout")
        if n_dim <= 0 or n_dim % _N_PAIR != 0:
            raise ValueError("n_dim must be a positive multiple of 256")
        if group_n <= 0:
            raise ValueError("group_n must be positive")
        if not isinstance(a_evict_first, bool):
            raise ValueError("a_evict_first must be a bool")
        stages = _validate_stages(stages, _STAGES)
        self.peers = peers
        self.width = width
        self.k_dim = peers * width
        self.n_dim = n_dim
        self.k_tiles = self.k_dim // _K_TILE
        self.k_tiles_per_peer = width // _K_TILE
        self.n_units = n_dim // _N_PAIR
        self.add_residuals = add_residuals
        self.stages = stages
        self.group_n = group_n
        self.a_policy = _EVICT_FIRST if a_evict_first else _EVICT_NORMAL
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS

    @cute.jit
    def __call__(
        self,
        mRecv: cute.Tensor,
        mB: cute.Tensor,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mRecv.iterator, dtype=Uint8),
            cute.make_layout((self.width * 2, rows, self.peers)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.n_dim)),
        )
        a_tile = (_K_BYTES, _M_CTA, 1)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom, b_atom, mShared, mSpecific, mOut, mCounter, rows, grid_ctas
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_PAIR - 1)) // _M_PAIR
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = mOut.iterator.toint()
        s_base = mShared.iterator.toint()
        p_base = mSpecific.iterator.toint()

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0 if raw0 < total_units else Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    m_cta = m_tile * _M_PAIR + rank * _M_CTA
                    n_cta = n_tile * _N_PAIR + rank * _N_CTA
                    for peer in cutlass.range_constexpr(self.peers):
                        peer_k_base = peer * self.width * 2
                        for lk in cutlass.range(self.k_tiles_per_peer, unroll=1):
                            if primed != 0:
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            full_addr = _bar_address(
                                bar + self.full_off + slot, Int32(0)
                            )
                            a_dst = base + slot * _STAGE_BYTES
                            b_dst = a_dst + _A_BYTES
                            lk_bytes = lk * _K_BYTES
                            _transfer(
                                a_dst,
                                a_desc,
                                (lk_bytes, m_cta, Int32(peer)),
                                full_addr,
                                None,
                                self.a_policy,
                            )
                            _transfer(
                                b_dst,
                                b_desc,
                                (peer_k_base + lk_bytes, n_cta),
                                full_addr,
                                None,
                                _EVICT_LAST,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                full_addr,
                                Int32(_STAGE_BYTES),
                            )
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                                primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw if raw < total_units else Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_PAIR + rank * _M_CTA
                n_base = n_tile * _N_PAIR

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                row_base = Int64(m_cta + first_row) * self.n_dim

                for c in cutlass.range_constexpr(4):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = n_base + c * 64 + col_lane
                        byte_off = (row_base + col) * 2
                        if cutlass.const_expr(self.add_residuals):
                            _store_bf16_pair_add_two(
                                v,
                                out_base + byte_off,
                                s_base + byte_off,
                                p_base + byte_off,
                                valid - first_row,
                                self.n_dim,
                            )
                        else:
                            _store_bf16_pair(
                                v, out_base + byte_off, valid - first_row, self.n_dim
                            )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acqrel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class FusedUnpackMerge1CtaSm103:
    """1-CTA 128x256x64 BF16 unpack+merge for small-T wave-tail rescue (bit-exact, 0 cluster sync)."""

    def __init__(
        self,
        peers: int,
        width: int,
        n_dim: int = 6144,
        add_residuals: bool = True,
        stages: int = _STAGES_1CTA,
        group_n: int = _MERGE_GROUP_N,
    ):
        if peers not in (4, 8) or peers * width != 8192 or width % _K_TILE != 0:
            raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) layout")
        if n_dim <= 0 or n_dim % _N_PAIR != 0:
            raise ValueError("n_dim must be a positive multiple of 256")
        if group_n <= 0:
            raise ValueError("group_n must be positive")
        stages = _validate_stages(stages, _STAGES_1CTA)
        self.peers = peers
        self.width = width
        self.k_dim = peers * width
        self.n_dim = n_dim
        self.k_tiles = self.k_dim // _K_TILE
        self.k_tiles_per_peer = width // _K_TILE
        self.n_units = n_dim // _N_PAIR
        self.add_residuals = add_residuals
        self.stages = stages
        self.group_n = group_n
        self.storage = stages * _STAGE_BYTES_1CTA
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS

    @cute.jit
    def __call__(
        self,
        mRecv: cute.Tensor,
        mB: cute.Tensor,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mRecv.iterator, dtype=Uint8),
            cute.make_layout((self.width * 2, rows, self.peers)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.n_dim)),
        )
        a_tile = (_K_BYTES, _M_CTA, 1)
        b_tile = (_K_BYTES, _N_PAIR)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom, b_atom, mShared, mSpecific, mOut, mCounter, rows, grid_ctas
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 4)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.sync_threads()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_CTA - 1)) // _M_CTA
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = mOut.iterator.toint()
        s_base = mShared.iterator.toint()
        p_base = mSpecific.iterator.toint()

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                raw = _take(cnt_ptr, Int32(1))
                unit_idx = raw if raw < total_units else Int32(-1)
                _publish_cta_unit(bar_meta, meta_ptr, seq, unit_idx)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    m_cta = m_tile * _M_CTA
                    n_cta = n_tile * _N_PAIR
                    for peer in cutlass.range_constexpr(self.peers):
                        peer_k_base = peer * self.width * 2
                        for lk in cutlass.range(self.k_tiles_per_peer, unroll=1):
                            if primed != 0:
                                _wait_cta_relaxed(
                                    bar + self.empty_off + slot, phase ^ 1
                                )
                            full_addr = shared_address(bar + self.full_off + slot)
                            a_dst = base + slot * _STAGE_BYTES_1CTA
                            b_dst = a_dst + _A_BYTES
                            lk_bytes = lk * _K_BYTES
                            _tma_1cta(
                                a_dst,
                                a_desc,
                                (lk_bytes, m_cta, Int32(peer)),
                                full_addr,
                                _EVICT_NORMAL,
                            )
                            _tma_1cta(
                                b_dst,
                                b_desc,
                                (peer_k_base + lk_bytes, n_cta),
                                full_addr,
                                _EVICT_LAST,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [$0], $1;",
                                "r,r",
                                full_addr,
                                Int32(_STAGE_BYTES_1CTA),
                            )
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                                primed = Int32(1)
                    seq += 1
                    raw = _take(cnt_ptr, Int32(1))
                    unit_idx = raw if raw < total_units else Int32(-1)
                    _publish_cta_unit(bar_meta, meta_ptr, seq, unit_idx)

        elif warp == _MMA_WARP:
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                local_tile = Int32(0)
                seq = Int32(0)
                unit_idx = _read_cta_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    acc_slot = local_tile & 1
                    acc_phase = (local_tile >> 1) & 1
                    if local_tile >= _ACC_SLOTS:
                        _wait_cta_relaxed(
                            bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                        )
                        tcgen05_fence_after()
                    acc = tbase + acc_slot * _N_PAIR
                    _wait_cta_relaxed(bar + self.full_off + slot, phase)
                    tcgen05_fence_after()
                    a_smem0 = base + slot * _STAGE_BYTES_1CTA
                    b_smem0 = a_smem0 + _A_BYTES
                    a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                    b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                    _mma_bf16_1cta(acc, a_d0, b_d0, 0)
                    for ks in cutlass.range_constexpr(1, 4):
                        _mma_bf16_1cta(
                            acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                        )
                    _done_1cta(bar + self.empty_off + slot)
                    slot += 1
                    if slot == self.stages:
                        slot = Int32(0)
                        phase ^= 1
                    for _k in cutlass.range(1, self.k_tiles, unroll=1):
                        _wait_cta_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem = base + slot * _STAGE_BYTES_1CTA
                        b_smem = a_smem + _A_BYTES
                        a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        for ks in cutlass.range_constexpr(4):
                            _mma_bf16_1cta(
                                acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                            )
                        _done_1cta(bar + self.empty_off + slot)
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                    _done_1cta(bar + self.acc_ready_off + acc_slot)
                    local_tile += 1
                    seq += 1
                    unit_idx = _read_cta_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_cta_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_CTA
                n_base = n_tile * _N_PAIR

                _wait_cta_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                row_base = Int64(m_cta + first_row) * self.n_dim

                for c in cutlass.range_constexpr(4):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _arrive_cta(bar + self.acc_free_off + acc_slot)
                    if row0 < valid:
                        col = n_base + c * 64 + col_lane
                        byte_off = (row_base + col) * 2
                        if cutlass.const_expr(self.add_residuals):
                            _store_bf16_pair_add_two(
                                v,
                                out_base + byte_off,
                                s_base + byte_off,
                                p_base + byte_off,
                                valid - first_row,
                                self.n_dim,
                            )
                        else:
                            _store_bf16_pair(
                                v, out_base + byte_off, valid - first_row, self.n_dim
                            )

                local_tile += 1
                seq += 1
                unit_idx = _read_cta_unit(bar_meta, meta_ptr, seq)

        cute.arch.sync_threads()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acqrel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class FusedUnpackMerge2CtaN192Sm103:
    """2-CTA 256x192x64 (stages=8) BF16 unpack+merge for small/mid-T wave-tail rescue (bit-exact)."""

    def __init__(
        self,
        peers: int,
        width: int,
        n_dim: int = 6144,
        add_residuals: bool = True,
        stages: int = _STAGES_N192,
        group_n: int = _MERGE_GROUP_N_192,
        a_evict_first: bool = True,
        peel_first: bool = True,
    ):
        if peers not in (4, 8) or peers * width != 8192 or width % _K_TILE != 0:
            raise ValueError("Expected HP4 (4x2048) or HP8 (8x1024) layout")
        if n_dim <= 0 or n_dim % _N_PAIR_192 != 0:
            raise ValueError("n_dim must be a positive multiple of 192")
        if group_n <= 0:
            raise ValueError("group_n must be positive")
        if not isinstance(a_evict_first, bool):
            raise ValueError("a_evict_first must be a bool")
        if not isinstance(peel_first, bool):
            raise ValueError("peel_first must be a bool")
        stages = _validate_stages(stages, _STAGES_N192)
        self.peers = peers
        self.width = width
        self.k_dim = peers * width
        self.n_dim = n_dim
        self.k_tiles = self.k_dim // _K_TILE
        self.k_tiles_per_peer = width // _K_TILE
        self.n_units = n_dim // _N_PAIR_192
        self.add_residuals = add_residuals
        self.stages = stages
        self.group_n = group_n
        self.a_policy = _EVICT_FIRST if a_evict_first else _EVICT_NORMAL
        self.peel_first = peel_first and (stages < self.k_tiles_per_peer)
        self.storage = stages * _STAGE_BYTES_192
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS

    @cute.jit
    def __call__(
        self,
        mRecv: cute.Tensor,
        mB: cute.Tensor,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mRecv.iterator, dtype=Uint8),
            cute.make_layout((self.width * 2, rows, self.peers)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.n_dim)),
        )
        a_tile = (_K_BYTES, _M_CTA, 1)
        b_tile = (_K_BYTES, _N_CTA_96)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom, b_atom, mShared, mSpecific, mOut, mCounter, rows, grid_ctas
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_PAIR - 1)) // _M_PAIR
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = mOut.iterator.toint()
        s_base = mShared.iterator.toint()
        p_base = mSpecific.iterator.toint()

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0 if raw0 < total_units else Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                if cutlass.const_expr(self.peel_first):
                    if unit_idx >= 0:
                        m_tile, n_tile = _decode_tile_nstrip(
                            unit_idx, m_tiles, self.n_units, self.group_n
                        )
                        m_cta = m_tile * _M_PAIR + rank * _M_CTA
                        n_cta = n_tile * _N_PAIR_192 + rank * _N_CTA_96
                        for lk0 in cutlass.range_constexpr(self.stages):
                            full_addr = _bar_address(
                                bar + self.full_off + lk0, Int32(0)
                            )
                            a_dst = base + lk0 * _STAGE_BYTES_192
                            b_dst = a_dst + _A_BYTES
                            lk_bytes = lk0 * _K_BYTES
                            _transfer(
                                a_dst,
                                a_desc,
                                (lk_bytes, m_cta, Int32(0)),
                                full_addr,
                                None,
                                self.a_policy,
                            )
                            _transfer(
                                b_dst,
                                b_desc,
                                (lk_bytes, n_cta),
                                full_addr,
                                None,
                                _EVICT_LAST,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                full_addr,
                                Int32(_STAGE_BYTES_192),
                            )
                        slot = Int32(0)
                        phase = Int32(1)
                        for lk in cutlass.range(
                            self.stages, self.k_tiles_per_peer, unroll=1
                        ):
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                            full_addr = _bar_address(
                                bar + self.full_off + slot, Int32(0)
                            )
                            a_dst = base + slot * _STAGE_BYTES_192
                            b_dst = a_dst + _A_BYTES
                            lk_bytes = lk * _K_BYTES
                            _transfer(
                                a_dst,
                                a_desc,
                                (lk_bytes, m_cta, Int32(0)),
                                full_addr,
                                None,
                                self.a_policy,
                            )
                            _transfer(
                                b_dst,
                                b_desc,
                                (lk_bytes, n_cta),
                                full_addr,
                                None,
                                _EVICT_LAST,
                            )
                            _asm(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                "r,r",
                                full_addr,
                                Int32(_STAGE_BYTES_192),
                            )
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        for peer in cutlass.range_constexpr(1, self.peers):
                            peer_k_base = peer * self.width * 2
                            for lk in cutlass.range(self.k_tiles_per_peer, unroll=1):
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                                full_addr = _bar_address(
                                    bar + self.full_off + slot, Int32(0)
                                )
                                a_dst = base + slot * _STAGE_BYTES_192
                                b_dst = a_dst + _A_BYTES
                                lk_bytes = lk * _K_BYTES
                                _transfer(
                                    a_dst,
                                    a_desc,
                                    (lk_bytes, m_cta, Int32(peer)),
                                    full_addr,
                                    None,
                                    self.a_policy,
                                )
                                _transfer(
                                    b_dst,
                                    b_desc,
                                    (peer_k_base + lk_bytes, n_cta),
                                    full_addr,
                                    None,
                                    _EVICT_LAST,
                                )
                                _asm(
                                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                    "r,r",
                                    full_addr,
                                    Int32(_STAGE_BYTES_192),
                                )
                                slot += 1
                                if slot == self.stages:
                                    slot = Int32(0)
                                    phase ^= 1
                        seq += 1
                        if rank == 0:
                            raw = _take(cnt_ptr, Int32(1))
                            u_next = raw if raw < total_units else Int32(-1)
                            _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        m_tile, n_tile = _decode_tile_nstrip(
                            unit_idx, m_tiles, self.n_units, self.group_n
                        )
                        m_cta = m_tile * _M_PAIR + rank * _M_CTA
                        n_cta = n_tile * _N_PAIR_192 + rank * _N_CTA_96
                        for peer in cutlass.range_constexpr(self.peers):
                            peer_k_base = peer * self.width * 2
                            for lk in cutlass.range(self.k_tiles_per_peer, unroll=1):
                                _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                                full_addr = _bar_address(
                                    bar + self.full_off + slot, Int32(0)
                                )
                                a_dst = base + slot * _STAGE_BYTES_192
                                b_dst = a_dst + _A_BYTES
                                lk_bytes = lk * _K_BYTES
                                _transfer(
                                    a_dst,
                                    a_desc,
                                    (lk_bytes, m_cta, Int32(peer)),
                                    full_addr,
                                    None,
                                    self.a_policy,
                                )
                                _transfer(
                                    b_dst,
                                    b_desc,
                                    (peer_k_base + lk_bytes, n_cta),
                                    full_addr,
                                    None,
                                    _EVICT_LAST,
                                )
                                _asm(
                                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                    "r,r",
                                    full_addr,
                                    Int32(_STAGE_BYTES_192),
                                )
                                slot += 1
                                if slot == self.stages:
                                    slot = Int32(0)
                                    phase ^= 1
                        seq += 1
                        if rank == 0:
                            raw = _take(cnt_ptr, Int32(1))
                            u_next = raw if raw < total_units else Int32(-1)
                            _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                else:
                    while unit_idx >= 0:
                        m_tile, n_tile = _decode_tile_nstrip(
                            unit_idx, m_tiles, self.n_units, self.group_n
                        )
                        m_cta = m_tile * _M_PAIR + rank * _M_CTA
                        n_cta = n_tile * _N_PAIR_192 + rank * _N_CTA_96
                        for peer in cutlass.range_constexpr(self.peers):
                            peer_k_base = peer * self.width * 2
                            for lk in cutlass.range(self.k_tiles_per_peer, unroll=1):
                                if primed != 0:
                                    _wait_relaxed(
                                        bar + self.empty_off + slot, phase ^ 1
                                    )
                                full_addr = _bar_address(
                                    bar + self.full_off + slot, Int32(0)
                                )
                                a_dst = base + slot * _STAGE_BYTES_192
                                b_dst = a_dst + _A_BYTES
                                lk_bytes = lk * _K_BYTES
                                _transfer(
                                    a_dst,
                                    a_desc,
                                    (lk_bytes, m_cta, Int32(peer)),
                                    full_addr,
                                    None,
                                    self.a_policy,
                                )
                                _transfer(
                                    b_dst,
                                    b_desc,
                                    (peer_k_base + lk_bytes, n_cta),
                                    full_addr,
                                    None,
                                    _EVICT_LAST,
                                )
                                _asm(
                                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                                    "r,r",
                                    full_addr,
                                    Int32(_STAGE_BYTES_192),
                                )
                                slot += 1
                                if slot == self.stages:
                                    slot = Int32(0)
                                    phase ^= 1
                                    primed = Int32(1)
                        seq += 1
                        if rank == 0:
                            raw = _take(cnt_ptr, Int32(1))
                            u_next = raw if raw < total_units else Int32(-1)
                            _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR_192
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES_192
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16_n192(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16_n192(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES_192
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16_n192(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_PAIR + rank * _M_CTA
                n_base = n_tile * _N_PAIR_192

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR_192

                valid = rows - m_cta
                row_base = Int64(m_cta + first_row) * self.n_dim

                for c in cutlass.range_constexpr(3):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 2):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = n_base + c * 64 + col_lane
                        byte_off = (row_base + col) * 2
                        if cutlass.const_expr(self.add_residuals):
                            _store_bf16_pair_add_two(
                                v,
                                out_base + byte_off,
                                s_base + byte_off,
                                p_base + byte_off,
                                valid - first_row,
                                self.n_dim,
                            )
                        else:
                            _store_bf16_pair(
                                v, out_base + byte_off, valid - first_row, self.n_dim
                            )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acqrel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


class FusedMergeSm103:
    """Fused BF16 2D merge [M, 8192] x [6144, 8192]^T + (shared + specific) -> [M, 6144]."""

    def __init__(
        self,
        k_dim: int = 8192,
        n_dim: int = 6144,
        stages: int = _STAGES,
        group_n: int = _MERGE_GROUP_N,
    ):
        if k_dim <= 0 or k_dim % _K_TILE != 0 or n_dim <= 0 or n_dim % _N_PAIR != 0:
            raise ValueError("Expected positive K % 64 == 0 and positive N % 256 == 0")
        if group_n <= 0:
            raise ValueError("group_n must be positive")
        stages = _validate_stages(stages, _STAGES)
        self.k_dim = k_dim
        self.n_dim = n_dim
        self.k_tiles = k_dim // _K_TILE
        self.n_units = n_dim // _N_PAIR
        self.stages = stages
        self.group_n = group_n
        self.storage = stages * _STAGE_BYTES
        self.full_off = 0
        self.empty_off = stages
        self.acc_ready_off = 2 * stages
        self.acc_free_off = 2 * stages + _ACC_SLOTS
        self.meta_ready_off = 2 * stages + 2 * _ACC_SLOTS
        self.num_bars = 2 * stages + 2 * _ACC_SLOTS + _META_SLOTS

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a_mat = cute.make_tensor(
            cute.recast_ptr(mA.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, rows)),
        )
        b_mat = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8),
            cute.make_layout((self.k_dim * 2, self.n_dim)),
        )
        a_tile = (_K_BYTES, _M_CTA)
        b_tile = (_K_BYTES, _N_CTA)
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(a_tile)
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(b_tile)
        )
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), a_mat, a_smem, a_tile
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), b_mat, b_smem, b_tile
        )
        self.kernel(
            a_atom, b_atom, mShared, mSpecific, mOut, mCounter, rows, grid_ctas
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom,
        b_atom,
        mShared: cute.Tensor,
        mSpecific: cute.Tensor,
        mOut: cute.Tensor,
        mCounter: cute.Tensor,
        rows: Int32,
        grid_ctas: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((self.num_bars,)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((_META_SLOTS + 1,)), byte_alignment=16
        )
        meta_ptr = meta.iterator
        holder_addr = shared_address(meta_ptr + _META_SLOTS)

        if warp == 0:
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
        if warp == _TMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(bar + self.full_off + i, 2)
                    cute.arch.mbarrier_init(bar + self.empty_off + i, 1)
                for i in cutlass.range_constexpr(_ACC_SLOTS):
                    cute.arch.mbarrier_init(bar + self.acc_ready_off + i, 1)
                    cute.arch.mbarrier_init(bar + self.acc_free_off + i, 8)
                for i in cutlass.range_constexpr(_META_SLOTS):
                    cute.arch.mbarrier_init(bar + self.meta_ready_off + i, 1)
                cute.arch.mbarrier_init_fence()
        if warp == _MMA_WARP:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder_addr,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder_addr))

        m_tiles = (rows + (_M_PAIR - 1)) // _M_PAIR
        total_units = m_tiles * self.n_units
        bar_meta = bar + self.meta_ready_off
        cnt_ptr = mCounter.iterator.toint()
        out_base = mOut.iterator.toint()
        s_base = mShared.iterator.toint()
        p_base = mSpecific.iterator.toint()

        if warp == _TMA_WARP:
            a_desc = _descriptor(a_atom)
            b_desc = _descriptor(b_atom)
            with cute.arch.elect_one():
                slot = Int32(0)
                phase = Int32(0)
                primed = Int32(0)
                seq = Int32(0)
                if rank == 0:
                    raw0 = _take(cnt_ptr, Int32(1))
                    u0 = raw0 if raw0 < total_units else Int32(-1)
                    _publish_pair_unit(bar_meta, meta_ptr, seq, u0)
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                while unit_idx >= 0:
                    m_tile, n_tile = _decode_tile_nstrip(
                        unit_idx, m_tiles, self.n_units, self.group_n
                    )
                    m_cta = m_tile * _M_PAIR + rank * _M_CTA
                    n_cta = n_tile * _N_PAIR + rank * _N_CTA
                    for k in cutlass.range(self.k_tiles, unroll=1):
                        if primed != 0:
                            _wait_relaxed(bar + self.empty_off + slot, phase ^ 1)
                        full_addr = _bar_address(bar + self.full_off + slot, Int32(0))
                        a_dst = base + slot * _STAGE_BYTES
                        b_dst = a_dst + _A_BYTES
                        k_bytes = k * _K_BYTES
                        _transfer(
                            a_dst,
                            a_desc,
                            (k_bytes, m_cta),
                            full_addr,
                            None,
                            _EVICT_NORMAL,
                        )
                        _transfer(
                            b_dst,
                            b_desc,
                            (k_bytes, n_cta),
                            full_addr,
                            None,
                            _EVICT_LAST,
                        )
                        _asm(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                            "r,r",
                            full_addr,
                            Int32(_STAGE_BYTES),
                        )
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                            primed = Int32(1)
                    seq += 1
                    if rank == 0:
                        raw = _take(cnt_ptr, Int32(1))
                        u_next = raw if raw < total_units else Int32(-1)
                        _publish_pair_unit(bar_meta, meta_ptr, seq, u_next)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        elif warp == _MMA_WARP:
            if rank == 0:
                with cute.arch.elect_one():
                    slot = Int32(0)
                    phase = Int32(0)
                    local_tile = Int32(0)
                    seq = Int32(0)
                    unit_idx = _read_unit(bar_meta, meta_ptr, seq)
                    while unit_idx >= 0:
                        acc_slot = local_tile & 1
                        acc_phase = (local_tile >> 1) & 1
                        if local_tile >= _ACC_SLOTS:
                            _wait_relaxed(
                                bar + self.acc_free_off + acc_slot, acc_phase ^ 1
                            )
                            tcgen05_fence_after()
                        acc = tbase + acc_slot * _N_PAIR
                        _wait_relaxed(bar + self.full_off + slot, phase)
                        tcgen05_fence_after()
                        a_smem0 = base + slot * _STAGE_BYTES
                        b_smem0 = a_smem0 + _A_BYTES
                        a_d0 = Int64((a_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        b_d0 = Int64((b_smem0 >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                        _mma_bf16(acc, a_d0, b_d0, 0)
                        for ks in cutlass.range_constexpr(1, 4):
                            _mma_bf16(
                                acc, a_d0 + Int64(ks * 2), b_d0 + Int64(ks * 2), 1
                            )
                        _done(bar + self.empty_off + slot, Int32(3))
                        slot += 1
                        if slot == self.stages:
                            slot = Int32(0)
                            phase ^= 1
                        for _k in cutlass.range(1, self.k_tiles, unroll=1):
                            _wait_relaxed(bar + self.full_off + slot, phase)
                            tcgen05_fence_after()
                            a_smem = base + slot * _STAGE_BYTES
                            b_smem = a_smem + _A_BYTES
                            a_d = Int64((a_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            b_d = Int64((b_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                            for ks in cutlass.range_constexpr(4):
                                _mma_bf16(
                                    acc, a_d + Int64(ks * 2), b_d + Int64(ks * 2), 1
                                )
                            _done(bar + self.empty_off + slot, Int32(3))
                            slot += 1
                            if slot == self.stages:
                                slot = Int32(0)
                                phase ^= 1
                        _done(bar + self.acc_ready_off + acc_slot, Int32(3))
                        local_tile += 1
                        seq += 1
                        unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        else:
            row0 = warp * 32
            first_row = row0 + (lane & 15)
            col_lane = (lane >> 4) * 16
            local_tile = Int32(0)
            seq = Int32(0)
            unit_idx = _read_unit(bar_meta, meta_ptr, seq)
            while unit_idx >= 0:
                acc_slot = local_tile & 1
                acc_phase = (local_tile >> 1) & 1
                m_tile, n_tile = _decode_tile_nstrip(
                    unit_idx, m_tiles, self.n_units, self.group_n
                )
                m_cta = m_tile * _M_PAIR + rank * _M_CTA
                n_base = n_tile * _N_PAIR

                _wait_relaxed(bar + self.acc_ready_off + acc_slot, acc_phase)
                tcgen05_fence_after()
                tm = tbase + (row0 << 16) + acc_slot * _N_PAIR

                valid = rows - m_cta
                row_base = Int64(m_cta + first_row) * self.n_dim

                for c in cutlass.range_constexpr(4):
                    v = _read_16rows(tm + c * 64)
                    if cutlass.const_expr(c == 3):
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            _notify(bar + self.acc_free_off + acc_slot, Int32(0))
                    if row0 < valid:
                        col = n_base + c * 64 + col_lane
                        byte_off = (row_base + col) * 2
                        _store_bf16_pair_add_two(
                            v,
                            out_base + byte_off,
                            s_base + byte_off,
                            p_base + byte_off,
                            valid - first_row,
                            self.n_dim,
                        )

                local_tile += 1
                seq += 1
                unit_idx = _read_unit(bar_meta, meta_ptr, seq)

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == _MMA_WARP:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)
        if (warp == _TMA_WARP) & (lane == 0):
            done_ctas = _take_acqrel(cnt_ptr + Int64(4), Int32(1))
            if done_ctas == grid_ctas - 1:
                _reset_counter(cnt_ptr)


@cache
def _compile_split_pack(arch, peers, width, k_dim, stages, group_n):
    def vec():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=16
        )

    counter = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (2,), assumed_align=8
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = perf_counter()
    fn = cute.compile(
        FusedSplitPackSm103(peers, width, k_dim, stages, group_n),
        vec(),
        vec(),
        vec(),
        counter,
        Int32(0),
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_split_pack peers=%s width=%s stages=%s gn=%s sm%s%s %.3f s",
        peers,
        width,
        stages,
        group_n,
        *arch,
        perf_counter() - t0,
    )
    return fn


@cache
def _compile_unpack_merge(
    arch, peers, width, n_dim, add_residuals, stages, group_n, a_evict_first=False
):
    def vec():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=16
        )

    counter = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (2,), assumed_align=8
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = perf_counter()
    fn = cute.compile(
        FusedUnpackMergeSm103(
            peers, width, n_dim, add_residuals, stages, group_n, a_evict_first
        ),
        vec(),
        vec(),
        vec(),
        vec(),
        vec(),
        counter,
        Int32(0),
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_unpack_merge peers=%s width=%s add=%s stages=%s gn=%s a_ef=%s sm%s%s %.3f s",
        peers,
        width,
        add_residuals,
        stages,
        group_n,
        int(a_evict_first),
        *arch,
        perf_counter() - t0,
    )
    return fn


@cache
def _compile_unpack_merge_1cta(
    arch, peers, width, n_dim, add_residuals, stages, group_n
):
    def vec():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=16
        )

    counter = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (2,), assumed_align=8
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = perf_counter()
    fn = cute.compile(
        FusedUnpackMerge1CtaSm103(peers, width, n_dim, add_residuals, stages, group_n),
        vec(),
        vec(),
        vec(),
        vec(),
        vec(),
        counter,
        Int32(0),
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_unpack_merge_1cta peers=%s width=%s add=%s stages=%s gn=%s sm%s%s %.3f s",
        peers,
        width,
        add_residuals,
        stages,
        group_n,
        *arch,
        perf_counter() - t0,
    )
    return fn


@cache
def _compile_unpack_merge_n192(
    arch,
    peers,
    width,
    n_dim,
    add_residuals,
    stages,
    group_n,
    a_evict_first=True,
    peel_first=True,
):
    def vec():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=16
        )

    counter = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (2,), assumed_align=8
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = perf_counter()
    fn = cute.compile(
        FusedUnpackMerge2CtaN192Sm103(
            peers,
            width,
            n_dim,
            add_residuals,
            stages,
            group_n,
            a_evict_first,
            peel_first,
        ),
        vec(),
        vec(),
        vec(),
        vec(),
        vec(),
        counter,
        Int32(0),
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_unpack_merge_n192 peers=%s width=%s add=%s stages=%s gn=%s a_ef=%s peel=%s sm%s%s %.3f s",
        peers,
        width,
        add_residuals,
        stages,
        group_n,
        int(a_evict_first),
        int(peel_first),
        *arch,
        perf_counter() - t0,
    )
    return fn


@cache
def _compile_merge_sum(arch, k_dim, n_dim, stages, group_n):
    def vec():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (cute.sym_int64(divisibility=64),), assumed_align=16
        )

    counter = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (2,), assumed_align=8
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = perf_counter()
    fn = cute.compile(
        FusedMergeSm103(k_dim, n_dim, stages, group_n),
        vec(),
        vec(),
        vec(),
        vec(),
        vec(),
        counter,
        Int32(0),
        Int32(0),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fused_merge_add_three k=%s n=%s stages=%s gn=%s sm%s%s %.3f s",
        k_dim,
        n_dim,
        stages,
        group_n,
        *arch,
        perf_counter() - t0,
    )
    return fn


def _grid_ctas(device, total_units: int) -> int:
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    max_ctas = (sms // 2) * 2
    return max(2, min(max_ctas, total_units * 2))


def _grid_ctas_1cta(device, total_units: int) -> int:
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(sms, total_units))


def _should_use_1cta_unpack_merge(rows: int, n_dim: int, sms: int) -> bool:
    """Select 1-CTA 128x256 when wave-tail quantization gives >=15% wave efficiency lift over 2-CTA."""
    if rows <= 0 or n_dim <= 0 or sms < 2 or n_dim % _N_PAIR != 0:
        return False
    n_units = n_dim // _N_PAIR
    clusters = sms // 2
    m_tiles_2 = (rows + _M_PAIR - 1) // _M_PAIR
    m_tiles_1 = (rows + _M_CTA - 1) // _M_CTA
    waves_2 = (m_tiles_2 * n_units + clusters - 1) // clusters
    waves_1 = (m_tiles_1 * n_units + sms - 1) // sms
    return (2 * waves_2 * clusters) * 100 >= (waves_1 * sms) * 115


def _should_use_n192_unpack_merge(rows: int, n_dim: int, sms: int) -> bool:
    """Select 2-CTA 256x192 (stages=8) when wave-tail lift is >=5% over 256x256 on small/mid T."""
    if (
        rows <= 0
        or n_dim <= 0
        or sms < 2
        or n_dim % _N_PAIR_192 != 0
        or n_dim % _N_PAIR != 0
    ):
        return False
    if rows > 32768:
        return False
    clusters = sms // 2
    m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
    waves_256 = (m_tiles * (n_dim // _N_PAIR) + clusters - 1) // clusters
    waves_192 = (m_tiles * (n_dim // _N_PAIR_192) + clusters - 1) // clusters
    # Each 256x192 tile computes 3/4 the FLOPs of 256x256 -> normalized waves = (3/4) * waves_192.
    # Require >=5% lift: waves_256 / (0.75 * waves_192) >= 1.05 <=> 80 * waves_256 >= 63 * waves_192.
    return (80 * waves_256) >= (63 * waves_192)


def fused_split_pack(
    x: torch.Tensor,
    weight: torch.Tensor,
    peers: int,
    *,
    out: torch.Tensor | None = None,
    counter: torch.Tensor | None = None,
    stages: int = _STAGES,
    group_n: int = _SPLIT_GROUP_N,
) -> torch.Tensor:
    """Compute F.linear(x, weight).view(M, peers, width).transpose(0, 1).contiguous() in one SM103 kernel."""
    if (
        not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or weight.device != x.device
    ):
        raise ValueError("Expected x and weight on the current CUDA device")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 inputs")
    if (
        not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError("Expected 16-byte aligned contiguous inputs")
    if x.ndim != 2 or weight.ndim != 2 or weight.size(1) != x.size(1):
        raise ValueError("Expected [M, K] and [8192, K] tensors")
    rows, k_dim = x.shape
    n_dim = weight.size(0)
    if (
        peers not in (4, 8)
        or n_dim != 8192
        or rows <= 0
        or k_dim <= 0
        or k_dim % _K_TILE != 0
    ):
        raise ValueError(
            "Expected HP4 (peers=4) or HP8 (peers=8) with N=8192, positive K%64==0, and M>0"
        )
    stages = _validate_stages(stages, _STAGES)
    if isinstance(group_n, bool) or not isinstance(group_n, int) or group_n <= 0:
        raise ValueError("group_n must be a positive integer")
    width = n_dim // peers
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    if out is None:
        out = x.new_empty((peers, rows, width))
    else:
        if (
            out.shape != (peers, rows, width)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.device != x.device
            or out.data_ptr() % 32
        ):
            raise ValueError("Invalid preallocated out tensor")
    m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
    total_units = m_tiles * (n_dim // _N_PAIR)
    grid_ctas = _grid_ctas(x.device, total_units)
    cnt = _resolve_counter(x.device, counter)
    _compile_split_pack(arch, peers, width, k_dim, stages, group_n)(
        x.view(-1), weight.view(-1), out.view(-1), cnt, rows, grid_ctas
    )
    return out


def fused_unpack_merge(
    recv: torch.Tensor,
    weight: torch.Tensor,
    shared: torch.Tensor | None = None,
    specific: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    counter: torch.Tensor | None = None,
    stages: int | None = None,
    group_n: int | None = None,
    use_1cta: bool | None = None,
    use_n192: bool | None = None,
    a_evict_first: bool | None = None,
) -> torch.Tensor:
    """Compute F.linear(recv.transpose(0, 1).contiguous().view(M, 8192), weight) (+ shared + specific).

    When ``use_1cta`` and ``use_n192`` are ``None``, automatically dispatches 2-CTA 256x192
    (wave lift >= 5% for ``rows <= 32768``), 1-CTA 128x256 (wave lift >= 15%), or 2-CTA 256x256.
    Pass ``use_1cta=False, use_n192=False`` to force the 2-CTA 256x256 path explicitly.
    ``a_evict_first`` controls TMA ``L2::evict_first`` on ``recv`` for the 2-CTA paths
    (defaults to ``True`` for 2-CTA 256x192 and ``rows > 4096`` for 2-CTA 256x256; ignored on
    auto-selected 1-CTA and rejected if combined with explicit ``use_1cta=True``).
    """
    if (
        not recv.is_cuda
        or recv.device.index != torch.cuda.current_device()
        or weight.device != recv.device
    ):
        raise ValueError("Expected recv and weight on the current CUDA device")
    if recv.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 inputs")
    if (
        not recv.is_contiguous()
        or not weight.is_contiguous()
        or recv.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError("Expected 16-byte aligned contiguous inputs")
    if recv.ndim != 3 or weight.ndim != 2:
        raise ValueError("Expected recv [peers, M, width] and weight [N, 8192]")
    peers, rows, width = recv.shape
    n_dim, k_dim = weight.shape
    if (
        (peers, width) not in ((4, 2048), (8, 1024))
        or k_dim != 8192
        or rows <= 0
        or n_dim <= 0
        or n_dim % _N_PAIR != 0
    ):
        raise ValueError(
            "Expected HP4 (4, M, 2048) or HP8 (8, M, 1024) layout with positive N%256==0"
        )
    if group_n is not None and (
        isinstance(group_n, bool) or not isinstance(group_n, int) or group_n <= 0
    ):
        raise ValueError("group_n must be a positive integer")
    if use_1cta is not None and not isinstance(use_1cta, bool):
        raise ValueError("use_1cta must be a bool or None")
    if use_n192 is not None and not isinstance(use_n192, bool):
        raise ValueError("use_n192 must be a bool or None")
    if a_evict_first is not None and not isinstance(a_evict_first, bool):
        raise ValueError("a_evict_first must be a bool or None")
    if use_1cta is True and a_evict_first is True:
        raise ValueError(
            "a_evict_first=True is only supported on 2-CTA unpack-merge paths"
        )
    if use_1cta is True and use_n192 is True:
        raise ValueError("use_1cta and use_n192 cannot both be True")
    if use_n192 is True and n_dim % _N_PAIR_192 != 0:
        raise ValueError("use_n192=True requires n_dim divisible by 192")
    add_residuals = shared is not None or specific is not None
    if add_residuals:
        if shared is None or specific is None:
            raise ValueError("Both shared and specific must be provided together")
        for t in (shared, specific):
            if (
                t.shape != (rows, n_dim)
                or t.dtype != torch.bfloat16
                or not t.is_contiguous()
                or t.device != recv.device
                or t.data_ptr() % 32
            ):
                raise ValueError(
                    "Expected 32-byte aligned contiguous BF16 [M, N] residual tensors"
                )
    arch = torch.cuda.get_device_capability(recv.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    if out is None:
        out = recv.new_empty((rows, n_dim))
    else:
        if (
            out.shape != (rows, n_dim)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.device != recv.device
            or out.data_ptr() % 32
        ):
            raise ValueError("Invalid preallocated out tensor")
        if add_residuals:
            _check_out_residual_aliasing(out, (shared, specific))
    cnt = _resolve_counter(recv.device, counter)
    s_arg = shared if add_residuals else out
    p_arg = specific if add_residuals else out
    sms = torch.cuda.get_device_properties(recv.device).multi_processor_count
    variant = _resolve_unpack_variant(
        rows, n_dim, sms, use_1cta=use_1cta, use_n192=use_n192
    )
    if variant == "1cta":
        eff_stages = _validate_stages(
            _STAGES_1CTA if stages is None else stages, _STAGES_1CTA
        )
        eff_gn = _MERGE_GROUP_N if group_n is None else group_n
        m_tiles = (rows + _M_CTA - 1) // _M_CTA
        total_units = m_tiles * (n_dim // _N_PAIR)
        grid_ctas = _grid_ctas_1cta(recv.device, total_units)
        _compile_unpack_merge_1cta(
            arch, peers, width, n_dim, add_residuals, eff_stages, eff_gn
        )(
            recv.view(-1),
            weight.view(-1),
            s_arg.view(-1),
            p_arg.view(-1),
            out.view(-1),
            cnt,
            rows,
            grid_ctas,
        )
    elif variant == "n192":
        eff_stages = _validate_stages(
            _STAGES_N192 if stages is None else stages, _STAGES_N192
        )
        eff_gn = _MERGE_GROUP_N_192 if group_n is None else group_n
        eff_a_ef = _resolve_unpack_a_evict_first(
            rows, use_n192=True, a_evict_first=a_evict_first
        )
        m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
        total_units = m_tiles * (n_dim // _N_PAIR_192)
        grid_ctas = _grid_ctas(recv.device, total_units)
        _compile_unpack_merge_n192(
            arch,
            peers,
            width,
            n_dim,
            add_residuals,
            eff_stages,
            eff_gn,
            eff_a_ef,
            True,
        )(
            recv.view(-1),
            weight.view(-1),
            s_arg.view(-1),
            p_arg.view(-1),
            out.view(-1),
            cnt,
            rows,
            grid_ctas,
        )
    else:
        eff_stages = _validate_stages(_STAGES if stages is None else stages, _STAGES)
        eff_a_ef = _resolve_unpack_a_evict_first(
            rows, use_n192=False, a_evict_first=a_evict_first
        )
        eff_gn = _resolve_unpack_n256_group_n(
            rows, n_dim, a_evict_first=eff_a_ef, group_n=group_n
        )
        m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
        total_units = m_tiles * (n_dim // _N_PAIR)
        grid_ctas = _grid_ctas(recv.device, total_units)
        _compile_unpack_merge(
            arch, peers, width, n_dim, add_residuals, eff_stages, eff_gn, eff_a_ef
        )(
            recv.view(-1),
            weight.view(-1),
            s_arg.view(-1),
            p_arg.view(-1),
            out.view(-1),
            cnt,
            rows,
            grid_ctas,
        )
    return out


def fused_merge_add_three(
    heads: torch.Tensor,
    weight: torch.Tensor,
    shared: torch.Tensor,
    specific: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    counter: torch.Tensor | None = None,
    stages: int = _STAGES,
    group_n: int = _MERGE_GROUP_N,
) -> torch.Tensor:
    """Compute F.linear(heads, weight) + (shared + specific) bit-identically in one SM103 kernel."""
    if not heads.is_cuda or heads.device.index != torch.cuda.current_device():
        raise ValueError("Expected heads on the current CUDA device")
    for t in (heads, weight):
        if (
            t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.device != heads.device
            or t.data_ptr() % 16
        ):
            raise ValueError(
                "Expected 16-byte aligned contiguous BF16 tensors on the current CUDA device"
            )
    for t in (shared, specific):
        if (
            t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.device != heads.device
            or t.data_ptr() % 32
        ):
            raise ValueError(
                "Expected 32-byte aligned contiguous BF16 residual tensors on the current CUDA device"
            )
    if heads.ndim != 2 or weight.ndim != 2 or weight.size(1) != heads.size(1):
        raise ValueError("Expected heads [M, K] and weight [N, K]")
    rows, k_dim = heads.shape
    n_dim = weight.size(0)
    if (
        rows <= 0
        or k_dim <= 0
        or k_dim % _K_TILE != 0
        or n_dim <= 0
        or n_dim % _N_PAIR != 0
    ):
        raise ValueError(
            "Expected positive rows, positive K % 64 == 0, and positive N % 256 == 0"
        )
    stages = _validate_stages(stages, _STAGES)
    if isinstance(group_n, bool) or not isinstance(group_n, int) or group_n <= 0:
        raise ValueError("group_n must be a positive integer")
    if shared.shape != (rows, n_dim) or specific.shape != (rows, n_dim):
        raise ValueError("Expected shared and specific with shape [M, N]")
    arch = torch.cuda.get_device_capability(heads.device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    if out is None:
        out = heads.new_empty((rows, n_dim))
    else:
        if (
            out.shape != (rows, n_dim)
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.device != heads.device
            or out.data_ptr() % 32
        ):
            raise ValueError("Invalid preallocated out tensor")
        _check_out_residual_aliasing(out, (shared, specific))
    m_tiles = (rows + _M_PAIR - 1) // _M_PAIR
    total_units = m_tiles * (n_dim // _N_PAIR)
    grid_ctas = _grid_ctas(heads.device, total_units)
    cnt = _resolve_counter(heads.device, counter)
    _compile_merge_sum(arch, k_dim, n_dim, stages, group_n)(
        heads.view(-1),
        weight.view(-1),
        shared.view(-1),
        specific.view(-1),
        out.view(-1),
        cnt,
        rows,
        grid_ctas,
    )
    return out
