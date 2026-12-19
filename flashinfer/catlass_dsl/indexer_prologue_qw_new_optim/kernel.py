"""CATLASS Python DSL implementation of indexer_prologue_qw."""

from __future__ import annotations

import math
import os
import weakref
from typing import Any, Callable

import torch
import torch_npu  # noqa: F401

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack


MX_GROUP_SIZE = 32
DIM = 5120
Q_LORA = 1280
N_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
MAX_T = 256 * 1024
# The current kernel keeps every K window resident and covers T with at most
# two row groups. Larger T requires chunked scheduling, which is intentionally
# not hidden behind this single-launch contract.
_MAX_SINGLE_LAUNCH_T = 512
E2M1_LUT_SHIFT = 20
E2M1_LUT_BASE_LEN = 1088
E2M1_LUT_OFFSET = 1000
E2M1_LUT_LEN = 64

# The fused kernel owns a fixed 96-row tile (2 heads per block, 16 blocks);
# T is covered by launching one tile per 96 rows.
_TILE_M = 96
# Up to 128 rows fit a 256-deep K step and five resident K-window buffers.
_MAX_TILE_M = 128
_FUSED_BLOCKS = N_HEADS // 2


def _plan(t):
    """Return `(row groups, tile height)` covering T rows in one launch.

    Small T uses the smallest safe tile and T=96 keeps its 96-row tile. Every
    larger T fills the 32 cubes with two row groups: up to 256 rows the tile
    height is the padded half; above that the tile grows past 128 rows and the
    K step is halved so both L0 operands still fit.
    """
    if t <= 0 or t > _MAX_SINGLE_LAUNCH_T:
        raise ValueError(
            f"single-launch T must be in [1,{_MAX_SINGLE_LAUNCH_T}], got {t}"
        )
    if t <= 32:
        # 32 rows is the smallest tile the epilogue can encode (one 64-lane
        # E8M0 step); a 64-row tile would pad T=1..32 with a wasted half.
        return 1, 32
    if t <= 64:
        return 1, 64
    if t <= _TILE_M:
        return 1, _TILE_M
    return 2, max(32, (t + 63) // 64 * 32)


def _build_e2m1_lut():
    codes = torch.zeros(E2M1_LUT_BASE_LEN, dtype=torch.int32)
    midpoints = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    for exponent in range(120, 133):
        for mantissa in range(8):
            value = 2.0 ** (exponent - 127) * (1.0 + mantissa / 8.0)
            codes[exponent * 8 + mantissa] = sum(
                1 for midpoint in midpoints if value >= midpoint
            )
    codes[133 * 8 :] = 7
    base = codes[E2M1_LUT_OFFSET : E2M1_LUT_OFFSET + E2M1_LUT_LEN]
    exact = base.clone()
    for index in (0, 18, 26, 34):
        exact[index] -= 1
    return base | (exact << 8)


_E2M1_LUT_CACHE: dict[str, torch.Tensor] = {}
_FRACTAL_NZ_WEIGHT_CACHE: dict[
    tuple[Any, ...],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}


def _drop_weight_cache_entry(
    key: tuple[Any, ...], ref: weakref.ReferenceType[torch.Tensor]
) -> None:
    cached = _FRACTAL_NZ_WEIGHT_CACHE.get(key)
    if cached is not None and cached[0] is ref:
        _FRACTAL_NZ_WEIGHT_CACHE.pop(key, None)


def _weight_cache_callback(
    key: tuple[Any, ...],
) -> Callable[[weakref.ReferenceType[torch.Tensor]], None]:
    def drop(ref: weakref.ReferenceType[torch.Tensor]) -> None:
        _drop_weight_cache_entry(key, ref)

    return drop


def _fractal_nz_weight(weight: torch.Tensor) -> torch.Tensor:
    """Cache an ND-to-FRACTAL_NZ conversion without retaining the weight."""
    if torch_npu.get_npu_format(weight) == 29:
        return weight
    key = (
        weight.device,
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
    )
    cached = _FRACTAL_NZ_WEIGHT_CACHE.get(key)
    # The allocator recycles addresses across shapes, so a matching data_ptr
    # may front different contents; only reuse when the very same tensor (and
    # version) is passed again, which is the static-inference case.
    if cached is not None and cached[0]() is weight and cached[1] == weight._version:
        return cached[2]
    packed = torch_npu.npu_format_cast(weight.contiguous(), 29)
    ref = weakref.ref(weight, _weight_cache_callback(key))
    _FRACTAL_NZ_WEIGHT_CACHE[key] = (ref, weight._version, packed)
    return packed


def _e2m1_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    lut = _E2M1_LUT_CACHE.get(key)
    if lut is None:
        lut = _build_e2m1_lut().to(device)
        _E2M1_LUT_CACHE[key] = lut
    return lut


@tla.jit
def _q_epilogue(cv, sin, cos, amax_ub, offsets_ub, dsc_flat, q_ub, lut, rows):
    """Apply RoPE, batch E8M0 encoding, and pack the two nibbles per byte."""
    first = tla.params.NormalStoreParams(
        store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32
    )
    packed_byte = tla.params.NormalStoreParams(
        store_dist=tla.params.StoreDist.DIST_PACK4_B32
    )
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(0, order="increase", dtype=tla.Int32)
        low = tla.cmp(lanes, 32, mode="lt")
        high = tla.cmp(lanes, 31, mode="gt")
        one = tla.full(1, dtype=tla.Int32)
        pair = tla.bitwise_xor(lanes, one)
        even = tla.cmp(tla.bitwise_and(lanes, one), 0, mode="eq")
        sign = tla.where(
            even, tla.full(-1.0, dtype=tla.Float32), tla.full(1.0, dtype=tla.Float32)
        )
        for r in tla.range(rows):
            lower = tla.tile_view(
                cv, tla.make_shape(1, 64), tla.make_coord(r, 0)
            ).load()
            upper_tile = tla.tile_view(cv, tla.make_shape(1, 64), tla.make_coord(r, 1))
            upper = upper_tile.load()
            sine = tla.tile_view(
                sin, tla.make_shape(1, 64), tla.make_coord(r, 0)
            ).load()
            cosine = tla.tile_view(
                cos, tla.make_shape(1, 64), tla.make_coord(r, 0)
            ).load()
            rotated = upper * cosine + (tla.gather(upper, pair) * sign) * sine
            lower_abs = tla.abs(lower)
            upper_abs = tla.abs(rotated)
            # Issue all four group maxima before any of their scalar stores so
            # the reductions pipeline instead of each one blocking on a write.
            amax0 = lower_abs.reduce(tla.ReductionOp.MAX, mask=low)
            amax1 = lower_abs.reduce(tla.ReductionOp.MAX, mask=high)
            amax2 = upper_abs.reduce(tla.ReductionOp.MAX, mask=low)
            amax3 = upper_abs.reduce(tla.ReductionOp.MAX, mask=high)
            upper_tile.store(rotated)
            for g in tla.range_constexpr(4):
                group_amax = tla.tile_view(
                    amax_ub, tla.make_shape(1), tla.make_coord(4 * r + g)
                )
                group_amax.store((amax0, amax1, amax2, amax3)[g], first)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

    with tla.vec.func(mode="simd"):
        one = tla.full(1, dtype=tla.Int32)
        zero = tla.full(0, dtype=tla.Int32)
        bias = tla.full(127, dtype=tla.Int32)
        mantissa_mask = tla.full(0x7FFFFF, dtype=tla.Int32)
        for reg in tla.range_constexpr(rows * 4 // 64):
            amax_reg = tla.tile_view(
                amax_ub, tla.make_shape(64), tla.make_coord(reg)
            ).load()
            bits = amax_reg.bitcast(tla.Int32)
            exp = tla.shift_right(bits, 23)
            mant = tla.bitwise_and(bits, mantissa_mask)
            # For a normal positive value, dividing by 6 then rounding its
            # scale up gives exponent - 2 with a bump above mantissa 1.5.
            bump = tla.where(tla.cmp(mant, 0x400000, mode="gt"), one, zero)
            code = tla.max(exp - 2 + bump, one)
            code = tla.where(tla.cmp(bits, 0, mode="eq"), bias, code)
            offsets_view = tla.tile_view(
                offsets_ub, tla.make_shape(64), tla.make_coord(reg)
            )
            offsets_view.store(tla.shift_left(code - bias, 3))
            dsc_view = tla.tile_view(dsc_flat, tla.make_shape(64), tla.make_coord(reg))
            dsc_view.store(code.bitcast(tla.UInt8), packed_byte)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

    with tla.vec.func(mode="simd"):
        lane = tla.arange(0, order="increase", dtype=tla.Int32)
        group = tla.shift_right(lane, 5)
        zero = tla.full(0, dtype=tla.Int32)
        eight = tla.full(8, dtype=tla.Int32)
        sixteen = tla.full(16, dtype=tla.Int32)
        mag_mask = tla.full(0x7FFFFFFF, dtype=tla.Int32)
        remainder_mask = tla.full((1 << E2M1_LUT_SHIFT) - 1, dtype=tla.Int32)
        lut_base = tla.full(E2M1_LUT_OFFSET, dtype=tla.Int32)
        upper_index = tla.full(E2M1_LUT_LEN - 1, dtype=tla.Int32)
        low_byte = tla.full(255, dtype=tla.Int32)
        for r in tla.range(rows):
            for column in tla.range_constexpr(2):
                value = tla.tile_view(
                    cv, tla.make_shape(1, 64), tla.make_coord(r, column)
                ).load()
                offsets = tla.tile_view(
                    offsets_ub, tla.make_shape(64), tla.make_coord(r // 16)
                )
                off = tla.gather(offsets, group + (r % 16) * 4 + column * 2)
                mag = tla.bitwise_and(value.bitcast(tla.Int32), mag_mask)
                bucket = tla.shift_right(mag, E2M1_LUT_SHIFT) - off
                index = tla.max(bucket - lut_base, zero)
                inexact = tla.cmp(tla.bitwise_and(mag, remainder_mask), 0, mode="ne")
                folded_code = tla.gather(lut, tla.min(index, upper_index))
                code = tla.where(
                    inexact,
                    tla.bitwise_and(folded_code, low_byte),
                    tla.shift_right(folded_code, 8),
                )
                code = tla.where(tla.cmp(bucket, lut_base, mode="lt"), zero, code)
                nibble = tla.where(
                    tla.cmp(value, 0.0, mode="lt"), tla.bitwise_or(code, eight), code
                )
                even, odd = tla.deinterleave(nibble, zero)
                packed = even + odd * sixteen
                q_packed = tla.tile_view(
                    q_ub, tla.make_shape(1, 32), tla.make_coord(r, column)
                )
                q_packed.store(packed.bitcast(tla.UInt8), packed_byte)


def _stage_w_window(
    wi, x_l1, ww_l1, gm_x, gm_ww, x_row0, head_pair, w_rows, wk, w_halves
):
    """Stage one W window: its `w_halves` `x` tiles and its `ww` strip."""
    for half in tla.range_constexpr(w_halves):
        tla.copy(
            x_l1[wi * w_halves + half],
            tla.tile_view(
                gm_x,
                tla.make_shape(w_rows, wk),
                tla.make_coord(x_row0 + half, head_pair + wi),
            ),
        )
    tla.copy(
        ww_l1[wi],
        tla.tile_view(
            gm_ww, tla.make_shape(wk, N_HEADS), tla.make_coord(head_pair + wi, 0)
        ),
    )


@tla.kernel
def ipqw_fused_kernel(
    gm_qr: tla.Tensor,
    gm_wqb: tla.Tensor,
    gm_sqr: tla.Tensor,
    gm_swqb: tla.Tensor,
    gm_x: tla.Tensor,
    gm_ww: tla.Tensor,
    gm_wp: tla.Tensor,
    gm_w: tla.Tensor,
    gm_q: tla.Tensor,
    gm_dsc: tla.Tensor,
    gm_sin: tla.Tensor,
    gm_cos: tla.Tensor,
    gm_lut: tla.Tensor,
    quant_scale: float,
    tile_m: tla.Constexpr[int] = _TILE_M,
    groups: tla.Constexpr[int] = 1,
) -> None:
    """`groups` row tiles of `tile_m` rows: 2 Q heads per block, L0C to UB hand-off."""
    m = tile_m
    rows = m // 2
    # A 128-row tile keeps a 256-deep K step double-buffered inside the 64KiB
    # L0A/L0B pair: the two slots alternate so an MTE1 fill overlaps the mmad of
    # the previous K step. A taller tile shrinks the step to keep both slots.
    qk = 256 if tla.const_expr(m <= _MAX_TILE_M) else 128
    n_slot = 2
    n_win = 5
    windows = (256, 256, 256, 256, 256)
    window_start = (0, 256, 512, 768, 1024)
    # One resident L1 buffer per K window: the whole 1280-deep K range stays in
    # L1, so no window is ever staged twice.
    depth = 5
    wk = 160
    parts = _FUSED_BLOCKS
    # Rows an AIV folds in the W reduction: 32 AIVs per row group cover a
    # 128-row tile at 4 rows each; a taller tile needs 8 so the bands still fit.
    band = 4 if tla.const_expr(m <= _MAX_TILE_M) else 8
    fp8 = tla.Float8E4M3FN
    bf16 = tla.BFloat16
    f32 = tla.Float32
    u8 = tla.UInt8

    # A is staged in the same 256-row windows as B, so the first k-step only
    # waits for 24KiB instead of the whole 120KiB. The whole window is resident;
    # `qk` only selects how much of it a single L0A slot takes.
    #
    # A tile past 128 rows halves the K step so both L0 slots still fit, and
    # every window keeps its own A and B tile: recycling a slot silently
    # corrupts this backend.
    qr_ptr = tla.allocate(depth * m * 256, fp8, tla.AddressSpace.l1, 512)
    qr_l1 = [
        tla.make_tensor(
            qr_ptr + i * m * 256,
            tla.make_layout_with_tag((m, 256), fp8, tla.arch.zN),
        )
        for i in tla.range_constexpr(depth)
    ]
    b_l1 = [
        tla.make_tensor(
            tla.allocate(256 * HEAD_DIM, fp8, tla.AddressSpace.l1, 512),
            tla.make_layout_with_tag((256, HEAD_DIM), fp8, tla.arch.nZ),
        )
        for _ in tla.range_constexpr(depth)
    ]
    # W stages over Q's A windows, which Q has already finished reading.
    stage_ptr = qr_ptr
    sqr_l1 = tla.make_tensor(
        tla.allocate(m * 40, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((m, 40), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    # Both heads' B scales are one 10KiB block: ten 1KiB copies cost far more
    # in fixed descriptor latency than in bandwidth.
    sb_l1 = tla.make_tensor(
        tla.allocate(
            2 * Q_LORA * HEAD_DIM // MX_GROUP_SIZE,
            tla.Float8E8M0,
            tla.AddressSpace.l1,
            512,
        ),
        tla.make_layout_with_tag(
            (Q_LORA // MX_GROUP_SIZE, 2 * HEAD_DIM),
            tla.Float8E8M0,
            tla.arch.nNMxScale,
        ),
    )
    # The W suffix reuses Q’s L0 operands after the last Q step.
    q_a_ptr = tla.allocate(n_slot * m * qk, fp8, tla.AddressSpace.l0a, 1024)
    q_b_ptr = tla.allocate(n_slot * qk * HEAD_DIM, fp8, tla.AddressSpace.l0b, 1024)
    q_a = [
        tla.make_tensor(
            q_a_ptr + slot * m * qk,
            tla.make_layout_with_tag((m, qk), fp8, tla.arch.zN),
        )
        for slot in tla.range_constexpr(n_slot)
    ]
    q_b = [
        tla.make_tensor(
            q_b_ptr + slot * qk * HEAD_DIM,
            tla.make_layout_with_tag((qk, HEAD_DIM), fp8, tla.arch.nZ),
        )
        for slot in tla.range_constexpr(n_slot)
    ]
    # One accumulator per head so the two heads' mmads never wait on each
    # other's L0C drain; a 256-row tile fills L0C exactly, so W's accumulator
    # aliases the Q block it overwrites only after both heads have drained.
    n_acc = 2 if tla.const_expr(m <= 256) else 1
    q_c_ptr = tla.allocate(n_acc * m * HEAD_DIM, f32, tla.AddressSpace.l0c, 1024)
    q_c = [
        tla.make_tensor(
            q_c_ptr + i * m * HEAD_DIM,
            tla.make_layout_with_tag((m, HEAD_DIM), f32, tla.arch.L0Clayout),
        )
        for i in tla.range_constexpr(n_acc)
    ]
    # W reuses Q's L0 operands, which are sized for the halved K step on a tall
    # tile; split W into row halves so `x` still lands inside that region.
    w_rows = m if tla.const_expr(m <= _MAX_TILE_M) else m // 2
    w_halves = m // w_rows
    w_c = [
        tla.make_tensor(
            q_c_ptr + half * w_rows * N_HEADS,
            tla.make_layout_with_tag((w_rows, N_HEADS), f32, tla.arch.L0Clayout),
        )
        for half in tla.range_constexpr(w_halves)
    ]
    # A 128-row tile can still afford a separate W staging block; a taller tile
    # has no L1 left, so W stages inside a block Q has already finished reading.
    # `w_a_free` orders that hand-off.
    if tla.const_expr(m > _MAX_TILE_M):
        w_l1_ptr = tla.recast_ptr(stage_ptr, dtype=bf16)
        x_l1 = [
            tla.make_tensor(
                w_l1_ptr + i * w_rows * wk,
                tla.make_layout_with_tag((w_rows, wk), bf16, tla.arch.zN),
            )
            for i in tla.range_constexpr(2 * w_halves)
        ]
        ww_l1 = [
            tla.make_tensor(
                w_l1_ptr + 2 * m * wk + i * wk * N_HEADS,
                tla.make_layout_with_tag((wk, N_HEADS), bf16, tla.arch.nZ),
            )
            for i in tla.range_constexpr(2)
        ]
    else:
        x_l1 = [
            tla.make_tensor(
                tla.allocate(w_rows * wk, bf16, tla.AddressSpace.l1, 512),
                tla.make_layout_with_tag((w_rows, wk), bf16, tla.arch.zN),
            )
            for _ in tla.range_constexpr(2 * w_halves)
        ]
        ww_l1 = [
            tla.make_tensor(
                tla.allocate(wk * N_HEADS, bf16, tla.AddressSpace.l1, 512),
                tla.make_layout_with_tag((wk, N_HEADS), bf16, tla.arch.nZ),
            )
            for _ in tla.range_constexpr(2)
        ]
    w_a = tla.make_tensor(
        tla.recast_ptr(q_a_ptr, dtype=bf16),
        tla.make_layout_with_tag((w_rows, wk), bf16, tla.arch.zN),
    )
    w_b = tla.make_tensor(
        tla.recast_ptr(q_b_ptr, dtype=bf16),
        tla.make_layout_with_tag((wk, N_HEADS), bf16, tla.arch.nZ),
    )

    cv_slots = [
        tla.allocate(rows * HEAD_DIM, f32, tla.AddressSpace.ub, 256)
        for _ in tla.range_constexpr(2)
    ]
    trig_layout = tla.make_layout(
        tla.make_shape(rows, ROPE_DIM), tla.make_stride(ROPE_DIM, 1)
    )
    sin = tla.make_tensor(
        tla.allocate(rows * ROPE_DIM, f32, tla.AddressSpace.ub, 256), trig_layout
    )
    cos = tla.make_tensor(
        tla.allocate(rows * ROPE_DIM, f32, tla.AddressSpace.ub, 256), trig_layout
    )
    scalar_count = rows * (HEAD_DIM // MX_GROUP_SIZE)
    scalar_layout = tla.make_layout(tla.make_shape(scalar_count), tla.make_stride(1))
    amax_ub = tla.make_tensor(
        tla.allocate(scalar_count, f32, tla.AddressSpace.ub, 256), scalar_layout
    )
    offsets_ub = tla.make_tensor(
        tla.allocate(scalar_count, tla.Int32, tla.AddressSpace.ub, 256), scalar_layout
    )
    # 64 scale rows per SIMD step; the tail step is padded to a full vector.
    merge_chunks = (rows + 63) // 64
    dsc_ptrs = [
        tla.allocate(merge_chunks * 256, u8, tla.AddressSpace.ub, 256)
        for _ in tla.range_constexpr(2)
    ]
    merged_ptr = tla.allocate(merge_chunks * 512, u8, tla.AddressSpace.ub, 256)
    # One E8M0 scale word per 32-row group: `scalar_count` bytes per head.
    words_in = tla.make_layout(tla.make_shape(merge_chunks * 64), tla.make_stride(1))
    words_out = tla.make_layout(tla.make_shape(merge_chunks * 128), tla.make_stride(1))
    merged_ub = tla.make_tensor(
        merged_ptr,
        tla.make_layout(tla.make_shape(rows, 8), tla.make_stride(8, 1)),
    )
    q_out_ptr = tla.allocate(rows * HEAD_DIM, u8, tla.AddressSpace.ub, 256)
    q_head_layout = tla.make_layout(
        tla.make_shape(rows, HEAD_DIM // 2), tla.make_stride(HEAD_DIM, 1)
    )
    q_group_layout = tla.make_layout(
        tla.make_shape(rows, HEAD_DIM), tla.make_stride(HEAD_DIM, 1)
    )
    lut = tla.make_tensor(
        tla.allocate(E2M1_LUT_LEN, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(E2M1_LUT_LEN), tla.make_stride(1)),
    )
    w_stage = [
        tla.allocate(band * N_HEADS, f32, tla.AddressSpace.ub, 256)
        for _ in tla.range_constexpr(parts)
    ]
    w_out_ptr = tla.allocate(band * N_HEADS, f32, tla.AddressSpace.ub, 256)
    w_band_layout = tla.make_layout(
        tla.make_shape(band, N_HEADS), tla.make_stride(N_HEADS, 1)
    )
    w_flat_layout = tla.make_layout(
        tla.make_shape(
            band * N_HEADS,
        ),
        tla.make_stride(
            1,
        ),
    )

    q_l1_valid = tla.flag("qw_qr_valid", tla.pipes.MTE2, tla.pipes.MTE1)
    constants_ready = tla.flag("qw_constants", tla.pipes.MTE2, tla.pipes.VECTOR)
    output_ready = tla.flag("qw_output_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
    band_ready = tla.flag("qw_band_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    band_done = tla.flag("qw_band_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
    w_a_free = tla.flag("qw_w_a_free", tla.pipes.MTE1, tla.pipes.MTE2)
    q_ready = (
        tla.cross_flag("qw_head0_ready", mode=2),
        tla.cross_flag("qw_head1_ready", mode=2),
    )
    w_all_aic = tla.cross_flag("qw_w_all_aic", mode=0)
    w_ready = tla.cross_flag("qw_w_ready", mode=2)
    # One mutex per resident K window: the whole 1280-deep K range is resident,
    # so no slot is ever recycled and every mutex keeps a single lock/unlock
    # cycle (a recycled slot deadlocks or corrupts on this backend).
    q_win = tuple(tla.mutex(f"qw_b{i}", id=i) for i in tla.range_constexpr(depth))
    q_ab = tuple(
        tla.mutex(f"qw_ab{i}", id=depth + i) for i in tla.range_constexpr(n_slot)
    )
    q_acc = (
        tla.mutex("qw_c0", id=depth + n_slot),
        tla.mutex("qw_c1", id=depth + n_slot + 1),
    )
    w_win = (
        tla.mutex("qw_w0", id=depth + n_slot + 2),
        tla.mutex("qw_w1", id=depth + n_slot + 3),
    )
    w_acc = tla.mutex("qw_w_c", id=depth + n_slot + 4)

    bid = tla.arch.block_idx()
    if tla.const_expr(groups == 1):
        group = 0
        block = bid
    else:
        group = bid // _FUSED_BLOCKS
        block = bid % _FUSED_BLOCKS
    with tla.cube():
        tla.copy(
            sqr_l1,
            tla.tile_view(gm_sqr, tla.make_shape(m, 40), tla.make_coord(group, 0)),
        )
        tla.copy(
            sb_l1,
            tla.get_tile(
                gm_swqb,
                tla.make_coord(0, block * 2 * HEAD_DIM),
                tla.make_shape(2 * Q_LORA // MX_GROUP_SIZE, 2 * HEAD_DIM),
            ),
        )
        tla.set_flag(q_l1_valid)

        tla.wait_flag(q_l1_valid)
        for hi in tla.range_constexpr(2):
            head = block * 2 + hi
            # One accumulator per head where L0C allows it, so head 1's
            # mmads never wait for head 0's L0C drain.
            acc = hi if n_acc == 2 else 0
            q_acc[acc].lock(pipe=tla.pipes.CUBE)
            # Every K window has its own resident L1 slot, so the consumer at
            # a step waits for the MTE2 fill of that window and the producer
            # never refills a slot a consumer already used.
            for step in tla.range_constexpr(n_win + depth - 1):
                if tla.const_expr(step >= depth - 1):
                    wi = step - (depth - 1)
                    q_win[wi % depth].lock(pipe=tla.pipes.MTE1)
                    for ki in tla.range_constexpr(windows[wi] // qk):
                        sk = qk // MX_GROUP_SIZE
                        k = window_start[wi] // qk + ki
                        slot = k % n_slot
                        q_ab[slot].lock(pipe=tla.pipes.MTE1)
                        tla.copy(
                            q_a[slot],
                            tla.tile_view(
                                qr_l1[wi % depth],
                                tla.make_shape(m, qk),
                                tla.make_coord(0, ki),
                            ),
                            scale=tla.tile_view(
                                sqr_l1,
                                tla.make_shape(m, sk),
                                tla.make_coord(0, k),
                            ),
                        )
                        tla.copy(
                            q_b[slot],
                            tla.tile_view(
                                b_l1[wi % depth],
                                tla.make_shape(qk, HEAD_DIM),
                                tla.make_coord(ki, 0),
                            ),
                            scale=tla.tile_view(
                                sb_l1,
                                tla.make_shape(sk, HEAD_DIM),
                                tla.make_coord(k, hi),
                            ),
                        )
                        q_ab[slot].unlock(pipe=tla.pipes.MTE1)
                        q_ab[slot].lock(pipe=tla.pipes.CUBE)
                        tla.mmad_mx(q_c[acc], q_a[slot], q_b[slot], init_c=(k == 0))
                        q_ab[slot].unlock(pipe=tla.pipes.CUBE)
                    q_win[wi % depth].unlock(pipe=tla.pipes.MTE1)
                if tla.const_expr(step < n_win):
                    q_win[step % depth].lock(pipe=tla.pipes.MTE2)
                    width = windows[step]
                    start_k = window_start[step]
                    if hi == 0:
                        tla.copy(
                            qr_l1[step % depth],
                            tla.get_tile(
                                gm_qr,
                                tla.make_coord(group * m, start_k),
                                tla.make_shape(m, width),
                            ),
                        )
                    tla.copy(
                        b_l1[step % depth],
                        tla.get_tile(
                            gm_wqb,
                            tla.make_coord(start_k, head * HEAD_DIM),
                            tla.make_shape(width, HEAD_DIM),
                        ),
                    )
                    q_win[step % depth].unlock(pipe=tla.pipes.MTE2)
                # W's staging is queued behind head1's last window so it
                # lands while head1 still computes, not after the last mmad.
                if tla.const_expr(step == n_win - 1 and hi == 1 and m <= _MAX_TILE_M):
                    for wi in tla.range_constexpr(2):
                        w_win[wi].lock(pipe=tla.pipes.MTE2)
                        _stage_w_window(
                            wi,
                            x_l1,
                            ww_l1,
                            gm_x,
                            gm_ww,
                            group * w_halves,
                            block * 2,
                            w_rows,
                            wk,
                            w_halves,
                        )
                        w_win[wi].unlock(pipe=tla.pipes.MTE2)
            q_acc[acc].unlock(pipe=tla.pipes.CUBE)
            q_acc[acc].lock(pipe=tla.pipes.FIX)
            tla.copy(
                tla.make_tensor(
                    cv_slots[hi],
                    tla.make_layout(
                        tla.make_shape(m, HEAD_DIM), tla.make_stride(HEAD_DIM, 1)
                    ),
                ),
                q_c[acc],
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M),
            )
            q_acc[acc].unlock(pipe=tla.pipes.FIX)
            tla.cross_core_set_flag(q_ready[hi], tla.pipes.FIX)

        # A tall tile stages W into Q's K-window block, so it must wait until
        # every window has left L1 before refilling that block.
        if tla.const_expr(m > _MAX_TILE_M):
            tla.set_flag(w_a_free)
            tla.wait_flag(w_a_free)
            for wi in tla.range_constexpr(2):
                w_win[wi].lock(pipe=tla.pipes.MTE2)
                _stage_w_window(
                    wi,
                    x_l1,
                    ww_l1,
                    gm_x,
                    gm_ww,
                    group * w_halves,
                    block * 2,
                    w_rows,
                    wk,
                    w_halves,
                )
                w_win[wi].unlock(pipe=tla.pipes.MTE2)

        # Finish W while the AIV is consuming the Q tiles. W's accumulator
        # aliases the head-0 Q accumulator, so the cube waits for that drain.
        w_acc.lock(pipe=tla.pipes.CUBE)
        q_acc[0].lock(pipe=tla.pipes.CUBE)
        for wi in tla.range_constexpr(2):
            w_win[wi].lock(pipe=tla.pipes.MTE1)
            for half in tla.range_constexpr(w_halves):
                q_ab[0].lock(pipe=tla.pipes.MTE1)
                tla.copy(w_a, x_l1[wi * w_halves + half])
                tla.copy(w_b, ww_l1[wi])
                q_ab[0].unlock(pipe=tla.pipes.MTE1)
                q_ab[0].lock(pipe=tla.pipes.CUBE)
                tla.mmad(w_c[half], w_a, w_b, init_c=(wi == 0))
                q_ab[0].unlock(pipe=tla.pipes.CUBE)
            w_win[wi].unlock(pipe=tla.pipes.MTE1)
        q_acc[0].unlock(pipe=tla.pipes.CUBE)
        w_acc.unlock(pipe=tla.pipes.CUBE)
        w_acc.lock(pipe=tla.pipes.FIX)
        for half in tla.range_constexpr(w_halves):
            tla.copy(
                tla.tile_view(
                    gm_wp,
                    tla.make_shape(w_rows, N_HEADS),
                    tla.make_coord(bid * w_halves + half, 0),
                ),
                w_c[half],
                tla.params.CopyL0C2DstParams(),
            )
        w_acc.unlock(pipe=tla.pipes.FIX)

        # The W consumer reads every block's partial. The FIX pipe publishes
        # them before the grid rendezvous and wakes the local AIVs afterward.
        tla.cross_core_set_flag(w_all_aic, tla.pipes.FIX)
        tla.cross_core_wait_flag(w_all_aic, tla.pipes.FIX)
        tla.cross_core_set_flag(w_ready, tla.pipes.FIX)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        # Each AIV owns rows [sub*rows, (sub+1)*rows) of its row group.
        row_tile = sub if tla.const_expr(groups == 1) else sub + 2 * group
        tla.copy(lut, gm_lut)
        tla.copy(
            sin,
            tla.tile_view(
                gm_sin, tla.make_shape(rows, ROPE_DIM), tla.make_coord(row_tile, 0)
            ),
        )
        tla.copy(
            cos,
            tla.tile_view(
                gm_cos, tla.make_shape(rows, ROPE_DIM), tla.make_coord(row_tile, 0)
            ),
        )
        tla.set_flag(constants_ready)
        tla.wait_flag(constants_ready)
        for hi in tla.range_constexpr(2):
            tla.cross_core_wait_flag(q_ready[hi], tla.pipes.VECTOR)
            cv = tla.make_tensor(
                cv_slots[hi],
                tla.make_layout(
                    tla.make_shape(rows, HEAD_DIM), tla.make_stride(HEAD_DIM, 1)
                ),
            )
            dsc_flat = tla.make_tensor(dsc_ptrs[hi], scalar_layout)
            q_ub = tla.make_tensor(q_out_ptr + hi * (HEAD_DIM // 2), q_head_layout)
            _q_epilogue(cv, sin, cos, amax_ub, offsets_ub, dsc_flat, q_ub, lut, rows)

        # Each word holds a row’s four scale bytes for one head.
        first_head = tla.make_tensor(
            tla.recast_ptr(dsc_ptrs[0], dtype=tla.Int32), words_in
        )
        second_head = tla.make_tensor(
            tla.recast_ptr(dsc_ptrs[1], dtype=tla.Int32), words_in
        )
        merged_words = tla.make_tensor(
            tla.recast_ptr(merged_ptr, dtype=tla.Int32), words_out
        )
        with tla.vec.func(mode="simd"):
            # 64 rows per step keeps the interleave a single 64-lane op; the
            # last step may run past `rows` but only `rows` are copied out.
            for chunk in tla.range_constexpr(merge_chunks):
                merged_first, merged_last = tla.interleave(
                    tla.tile_view(
                        first_head, tla.make_shape(64), tla.make_coord(chunk)
                    ).load(),
                    tla.tile_view(
                        second_head, tla.make_shape(64), tla.make_coord(chunk)
                    ).load(),
                )
                tla.tile_view(
                    merged_words, tla.make_shape(64), tla.make_coord(2 * chunk)
                ).store(merged_first)
                tla.tile_view(
                    merged_words, tla.make_shape(64), tla.make_coord(2 * chunk + 1)
                ).store(merged_last)
        tla.set_flag(output_ready)
        tla.wait_flag(output_ready)
        tla.copy(
            tla.tile_view(
                gm_q,
                tla.make_shape(rows, HEAD_DIM),
                tla.make_coord(row_tile, block),
            ),
            tla.make_tensor(q_out_ptr, q_group_layout),
        )
        dsc_dest = tla.make_tensor(
            gm_dsc.ptr + group * m * N_HEADS * 4 + sub * rows * N_HEADS * 4 + block * 8,
            tla.make_layout(tla.make_shape(rows, 8), tla.make_stride(N_HEADS * 4, 1)),
        )
        tla.copy(dsc_dest, merged_ub, tla.params.CopyUbToGmParams(compact=True))

        tla.cross_core_wait_flag(w_ready, tla.pipes.MTE2)
        # AIV `aiv` folds one `band`-row band of its own row group; its `parts`
        # sources are the sibling blocks that computed this row group.
        per_group = m // band
        aiv = bid * 2 + sub
        if tla.const_expr(groups == 1):
            src_local = aiv
            band_idx = aiv
            src_group = 0
        else:
            src_group = group
            src_local = (bid % _FUSED_BLOCKS) * 2 + sub
            band_idx = src_group * per_group + src_local
        if src_local < per_group:
            for part in tla.range_constexpr(parts):
                tla.copy(
                    tla.make_tensor(w_stage[part], w_band_layout),
                    tla.tile_view(
                        gm_wp,
                        tla.make_shape(band, N_HEADS),
                        tla.make_coord(
                            (src_group * parts + part) * per_group + src_local, 0
                        ),
                    ),
                )
            tla.set_flag(band_ready)
            tla.wait_flag(band_ready)
            w_vec = [tla.make_tensor(p, w_flat_layout) for p in w_stage]
            w_out = tla.make_tensor(w_out_ptr, w_flat_layout)
            with tla.vec.func(mode="simd"):
                scale = tla.full(quant_scale, f32)
                for lane_group in tla.range(band * N_HEADS // 64):
                    total = tla.tile_view(
                        w_vec[0],
                        tla.make_shape(
                            64,
                        ),
                        tla.make_coord(
                            lane_group,
                        ),
                    ).load()
                    for part in tla.range_constexpr(1, parts):
                        total = (
                            total
                            + tla.tile_view(
                                w_vec[part],
                                tla.make_shape(
                                    64,
                                ),
                                tla.make_coord(
                                    lane_group,
                                ),
                            ).load()
                        )
                    tla.tile_view(
                        w_out,
                        tla.make_shape(
                            64,
                        ),
                        tla.make_coord(
                            lane_group,
                        ),
                    ).store(total * scale)
            tla.set_flag(band_done)
            tla.wait_flag(band_done)
            tla.copy(
                tla.tile_view(
                    gm_w, tla.make_shape(band, N_HEADS), tla.make_coord(band_idx, 0)
                ),
                tla.make_tensor(w_out_ptr, w_band_layout),
            )


_FUSED_ARTIFACT: dict[tuple[int, int, int], Any] = {}
_FUSED_STAGE: dict[int, dict[str, torch.Tensor]] = {}
_GRAPH_CACHE: dict[int, tuple[tuple[Any, ...], Any, tuple[torch.Tensor, ...], Any]] = {}
_OUT_BUF: dict[tuple[Any, ...], torch.Tensor] = {}


def _cached_buffer(key, shape, dtype, device):
    """Reuse the output buffer so graph capture never allocates."""
    buf = _OUT_BUF.get(key)
    if buf is None or tuple(buf.shape) != tuple(shape) or buf.dtype != dtype:
        buf = torch.empty(shape, dtype=dtype, device=device)
        _OUT_BUF[key] = buf
    return buf


def _zeros(shape, dtype, device):
    """Allocate a zero tensor, including for dtypes missing a zero kernel."""
    if dtype == torch.float8_e4m3fn:
        return torch.zeros(shape, dtype=torch.uint8, device=device).view(dtype)
    return torch.zeros(shape, dtype=dtype, device=device)


def _bind_static(value, layout, origin_shape, element_type):
    return from_dlpack(
        value,
        layout_tag=layout,
        origin_shape=origin_shape,
        element_type=element_type,
    )


def _bind(value, layout, origin_shape, element_type):
    """Dynamic-layout binding used by the MX GEMM operands."""
    return _bind_static(value, layout, origin_shape, element_type).mark_layout_dynamic()


def _row_major(value, rows, cols, element_type):
    """Bind a static-layout `(rows, cols)` row-major buffer."""
    return _bind_static(value, tla.arch.RowMajor, (rows, cols), element_type)


def _stage_padded(t, pad_t, device_index, x, qr, descale_qr, rope_sin, rope_cos):
    """Zero-tailed row buffers so every launched row tile is fully covered."""
    stage = _FUSED_STAGE.get(device_index)
    if stage is not None and tuple(stage["qr"].shape) != (pad_t, Q_LORA):
        _FUSED_STAGE.pop(device_index, None)
        stage = None
    if stage is None:
        dev = qr.device
        stage = {
            "qr": _zeros((pad_t, Q_LORA), qr.dtype, dev),
            "dqr": _zeros((pad_t, 20, 2), descale_qr.dtype, dev),
            "x": _zeros((pad_t, DIM), x.dtype, dev),
            "sin": _zeros((pad_t, ROPE_DIM), rope_sin.dtype, dev),
            "cos": _zeros((pad_t, ROPE_DIM), rope_cos.dtype, dev),
            "q": torch.empty(
                (pad_t, N_HEADS * (HEAD_DIM // 2)), dtype=torch.uint8, device=dev
            ),
            "dsc": torch.empty(
                (pad_t, N_HEADS * (HEAD_DIM // MX_GROUP_SIZE)),
                dtype=torch.uint8,
                device=dev,
            ),
            "w": torch.empty((pad_t, N_HEADS), dtype=torch.float32, device=dev),
        }
        _FUSED_STAGE[device_index] = stage
    stage["qr"][:t].copy_(qr)
    stage["dqr"][:t].copy_(descale_qr)
    stage["x"][:t].copy_(x)
    stage["sin"][:t].copy_(rope_sin)
    stage["cos"][:t].copy_(rope_cos)
    return stage


def _run_fused(
    x,
    qr,
    wqb,
    ww,
    descale_qr,
    descale_wqb,
    rope_sin,
    rope_cos,
    softmax_scale,
    device_index,
    *,
    compile_only=False,
):
    """Launch the fused kernel once over the `groups*m`-row span covering T."""
    t = int(qr.shape[0])
    groups, m = _plan(t)
    span = groups * m
    props = torch.npu.get_device_properties(device_index)
    cube, vec = int(props.cube_core_num), int(props.vector_core_num)
    if cube < _FUSED_BLOCKS or vec < 2 * _FUSED_BLOCKS:
        raise RuntimeError(
            f"fused kernel needs {_FUSED_BLOCKS} cube and {2 * _FUSED_BLOCKS} vectors"
        )

    # A compile-only dummy must not populate the inference weight cache.
    wqb_nz = (
        torch_npu.npu_format_cast(wqb, 29) if compile_only else _fractal_nz_weight(wqb)
    )
    if span != t:
        stage = _stage_padded(
            t, span, device_index, x, qr, descale_qr, rope_sin, rope_cos
        )
        src_qr, src_dqr, src_x = stage["qr"], stage["dqr"], stage["x"]
        src_sin, src_cos = stage["sin"], stage["cos"]
        q_all, dsc_all, w_all = stage["q"], stage["dsc"], stage["w"]
    else:
        src_qr, src_dqr, src_x = qr, descale_qr, x
        src_sin, src_cos = rope_sin, rope_cos
        q_all = _cached_buffer(
            (device_index, "q_out"),
            (t, N_HEADS * (HEAD_DIM // 2)),
            torch.uint8,
            qr.device,
        )
        dsc_all = _cached_buffer(
            (device_index, "q_dsc"),
            (t, N_HEADS * (HEAD_DIM // MX_GROUP_SIZE)),
            torch.uint8,
            qr.device,
        )
        w_all = _cached_buffer(
            (device_index, "w_out"), (t, N_HEADS), torch.float32, qr.device
        )

    # Every block writes one row-group-local W partial; the AIV reduction sums
    # the `parts` blocks of its own row group.
    wp = _cached_buffer(
        (device_index, "fused_wp"),
        (groups * _FUSED_BLOCKS * m, N_HEADS),
        torch.float32,
        qr.device,
    )
    fp8 = tla.Float8E4M3FN
    wp_t = _bind_static(
        wp, tla.arch.RowMajor, (groups * _FUSED_BLOCKS * m, N_HEADS), tla.Float32
    )
    b_t = _bind(
        wqb_nz.view(torch.uint8).view(-1),
        tla.arch.nZ,
        (Q_LORA, N_HEADS * HEAD_DIM),
        fp8,
    )
    sb_t = _bind(
        descale_wqb.view(torch.uint8).reshape(N_HEADS * HEAD_DIM, 40),
        tla.arch.ColMajorMxScaleB,
        (40, N_HEADS * HEAD_DIM),
        tla.Float8E8M0,
    )
    ww_t = _bind(ww, tla.arch.ColumnMajor, (DIM, N_HEADS), tla.BFloat16)
    lut_t = _bind_static(
        _e2m1_lut(qr.device), tla.arch.RowMajor, (E2M1_LUT_LEN,), tla.Int32
    )

    def tile_args():
        return (
            _bind(
                src_qr[:span].view(torch.uint8),
                tla.arch.RowMajor,
                (span, Q_LORA),
                fp8,
            ),
            b_t,
            _bind(
                src_dqr[:span].view(torch.uint8).reshape(span, 40),
                tla.arch.RowMajorMxScaleA,
                (span, 40),
                tla.Float8E8M0,
            ),
            sb_t,
            _bind(src_x[:span], tla.arch.RowMajor, (span, DIM), tla.BFloat16),
            ww_t,
            wp_t,
            _row_major(w_all[:span], span, N_HEADS, tla.Float32),
            _row_major(q_all[:span], span, N_HEADS * (HEAD_DIM // 2), tla.UInt8),
            _row_major(
                dsc_all[:span], span, N_HEADS * (HEAD_DIM // MX_GROUP_SIZE), tla.UInt8
            ),
            _row_major(src_sin[:span], span, ROPE_DIM, tla.Float32),
            _row_major(src_cos[:span], span, ROPE_DIM, tla.Float32),
            lut_t,
        )

    key = (device_index, groups, m)
    artifact = _FUSED_ARTIFACT.get(key)
    if artifact is None:
        artifact = tla.compile(
            ipqw_fused_kernel, *tile_args(), float(softmax_scale), m, groups
        )
        _FUSED_ARTIFACT[key] = artifact
    if compile_only:
        return None
    artifact(
        *tile_args(),
        float(softmax_scale),
        block_num=groups * _FUSED_BLOCKS,
    )
    return q_all[:t], dsc_all[:t], w_all[:t]


def _fused_outputs(
    x,
    qr,
    wqb,
    ww,
    descale_qr,
    descale_wqb,
    rope_sin,
    rope_cos,
    softmax_scale,
    device_index,
):
    q_flat, dsc_flat, w = _run_fused(
        x,
        qr,
        wqb,
        ww,
        descale_qr,
        descale_wqb,
        rope_sin,
        rope_cos,
        softmax_scale,
        device_index,
    )
    t = int(qr.shape[0])
    return (
        q_flat.view(t, N_HEADS, HEAD_DIM // 2),
        dsc_flat.view(t, N_HEADS, HEAD_DIM // MX_GROUP_SIZE // 2, 2),
        w,
    )


def _validate_inputs(
    x,
    qr,
    wqb,
    ww,
    descale_qr,
    descale_wqb,
    rope_sin,
    rope_cos,
    softmax_scale,
):
    t = int(qr.shape[0])
    if t <= 0 or t > MAX_T:
        raise ValueError(f"T must be in [1,{MAX_T}], got {t}")
    if t > _MAX_SINGLE_LAUNCH_T:
        raise NotImplementedError(
            "the current single-launch kernel supports T <= "
            f"{_MAX_SINGLE_LAUNCH_T}; larger T needs chunked host scheduling"
        )

    expected = (
        ("x", x, (t, DIM)),
        ("qr", qr, (t, Q_LORA)),
        ("wqb", wqb, (N_HEADS * HEAD_DIM, Q_LORA)),
        ("ww", ww, (N_HEADS, DIM)),
        ("descale_qr", descale_qr, (t, 20, 2)),
        ("descale_wqb", descale_wqb, (N_HEADS * HEAD_DIM, 20, 2)),
        ("rope_sin", rope_sin, (t, ROPE_DIM)),
        ("rope_cos", rope_cos, (t, ROPE_DIM)),
    )
    for name, tensor, shape in expected:
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be {shape}, got {tuple(tensor.shape)}")

    q_dtypes = (torch.float8_e4m3fn, torch.uint8)
    dtypes = (
        ("x", x, (torch.bfloat16,)),
        ("qr", qr, q_dtypes),
        ("wqb", wqb, q_dtypes),
        ("ww", ww, (torch.bfloat16,)),
        ("descale_qr", descale_qr, (torch.uint8,)),
        ("descale_wqb", descale_wqb, (torch.uint8,)),
        ("rope_sin", rope_sin, (torch.float32,)),
        ("rope_cos", rope_cos, (torch.float32,)),
    )
    for name, tensor, allowed in dtypes:
        if tensor.dtype not in allowed:
            raise ValueError(f"{name} has unsupported dtype {tensor.dtype}")

    tensors = tuple(tensor for _, tensor, _ in expected)
    devices = {tensor.device for tensor in tensors}
    if any(device.type != "npu" for device in devices):
        raise ValueError("all tensor inputs must be on NPU")
    if len(devices) != 1:
        raise ValueError(f"all tensor inputs must share one NPU device, got {devices}")
    if not math.isfinite(float(softmax_scale)):
        raise ValueError("softmax_scale must be finite")
    return t


def clear_caches(*, empty_device_cache: bool = False) -> None:
    """Drop process-local graph, workspace, artifact, and conversion caches."""
    _GRAPH_CACHE.clear()
    _FUSED_STAGE.clear()
    _OUT_BUF.clear()
    _FUSED_ARTIFACT.clear()
    _FRACTAL_NZ_WEIGHT_CACHE.clear()
    _E2M1_LUT_CACHE.clear()
    if empty_device_cache:
        empty_cache = getattr(getattr(torch_npu, "npu", None), "empty_cache", None)
        if empty_cache is not None:
            empty_cache()


def compile_for_shape(t: int = 128, device_index: int = 0) -> None:
    """Compile the fused QW kernel for one T without launching it."""
    torch.npu.set_device(device_index)
    dev = f"npu:{device_index}"
    groups, m = _plan(t)
    pad_t = groups * m
    x = torch.empty((pad_t, DIM), dtype=torch.bfloat16, device=dev)
    qr = torch.empty((pad_t, Q_LORA), dtype=torch.float8_e4m3fn, device=dev)
    wqb = torch.empty(
        (N_HEADS * HEAD_DIM, Q_LORA), dtype=torch.float8_e4m3fn, device=dev
    )
    ww = torch.empty((N_HEADS, DIM), dtype=torch.bfloat16, device=dev)
    dqr = torch.empty((pad_t, 20, 2), dtype=torch.uint8, device=dev)
    dwqb = torch.empty((N_HEADS * HEAD_DIM, 20, 2), dtype=torch.uint8, device=dev)
    sin_t = torch.empty((pad_t, ROPE_DIM), dtype=torch.float32, device=dev)
    cos_t = torch.empty((pad_t, ROPE_DIM), dtype=torch.float32, device=dev)
    _run_fused(
        x,
        qr,
        wqb,
        ww,
        dqr,
        dwqb,
        sin_t,
        cos_t,
        128**-0.5,
        device_index,
        compile_only=True,
    )


def run(
    x: torch.Tensor,
    qr: torch.Tensor,
    wqb: torch.Tensor,
    ww: torch.Tensor,
    descale_qr: torch.Tensor,
    descale_wqb: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    softmax_scale: float,
):
    """Return (q, descale_q, w) for the frozen indexer prologue contract."""
    t = _validate_inputs(
        x,
        qr,
        wqb,
        ww,
        descale_qr,
        descale_wqb,
        rope_sin,
        rope_cos,
        softmax_scale,
    )
    tensors = (x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos)

    device_index = 0 if qr.device.index is None else int(qr.device.index)
    torch.npu.set_device(device_index)
    call = (x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, softmax_scale)
    if os.environ.get("IPQW_GRAPH", "1") == "0":
        return _fused_outputs(*call, device_index)
    current_stream = torch.npu.current_stream(device_index)
    key = (t, float(softmax_scale), *(item.data_ptr() for item in tensors))
    cached = _GRAPH_CACHE.get(device_index)
    if cached is not None and cached[0] == key:
        graph = cached[1]
        graph_stream = cached[3]
        graph.replay()
        current_stream.wait_stream(graph_stream)
        return cached[2]
    if cached is not None:
        _GRAPH_CACHE.pop(device_index, None)
        del cached

    _fused_outputs(*call, device_index)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    graph_stream = torch.npu.Stream(device=torch.device("npu", device_index))
    with (
        torch.npu.graph(graph, stream=graph_stream, capture_error_mode="thread_local"),
        torch.npu.stream(graph_stream),
    ):
        outputs = _fused_outputs(*call, device_index)
    _GRAPH_CACHE[device_index] = (key, graph, outputs, graph_stream)
    with torch.npu.stream(graph_stream):
        graph.replay()
    current_stream.wait_stream(graph_stream)
    return outputs
