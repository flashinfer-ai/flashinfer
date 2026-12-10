"""PRQ seed staging and register decode for the materialized NVFP4 phase kernels.

The phase kernels and the W4A16 kernel stage raw PRQ seeds in shared memory
and expand them into NVFP4 (E2M1) B fragments in registers.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    cvt_f32_to_e4m3,
    div_rn_f32,
    fmin_f32,
    fp8_e4m3_to_f32,
    cp_async4_shared_global_pred,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_shared_u16_zx,
    ld_shared_u32,
    ld_shared_u8,
    prq1_fp4_word_sel,
    prq2_fp4_word,
    prq3_fp4_word,
    st_shared_u32,
)


# PRQ2 phase pipeline.  The seeds of a task's 128 weight rows arrive by cp.async
# in row blocks of `chunks` x 16 bytes per row (8 chunks = K512 = one 128-byte
# line per row), so that consecutive lanes read whole lines.  Two slots
# alternate: block b + 1 loads while the MMA consumes block b.  Each slot also
# holds the two aligned scale words per row that cover the block's G128 scales.
# The A operand keeps its K64 ring.  The B fragments are decoded from the raw
# seeds in registers (prq2_fp4_word).
PRQ2_SCALE_SLOT_BYTES = 128 * 8  # two aligned 4-byte scale words per weight row


def _prq2_pipeline(gated: bool, tile_m: int, phase: int):
    """(seed chunks per row block, seed slots, A K64 stages) of an PRQ2 phase kernel.
    Two CTAs per SM share 100 KB of shared memory."""
    # Measured on GB10 (top-9 routed layer, N 8-512): 64-byte lines in three slots beat
    # 128-byte lines in two slots by 4-9%; 32-byte lines in six slots lose 20-30%.
    if gated:
        return 4, 2, 4
    return 4, 3, 3 if tile_m == 128 else 4


def prq2_slot_bytes(chunks: int) -> int:
    """One seed slot: 128 weight rows x chunks x 16 bytes, then the scale words."""
    return 128 * 16 * chunks + PRQ2_SCALE_SLOT_BYTES


@cute.jit
def prq2_slot_offset(row: Int32, chunk: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Byte offset of a 16-byte seed chunk in a slot.  Chunks are XOR-swizzled by
    the row's 128-byte line index so that rows q = 0..7 of a fragment load use
    distinct banks."""
    swizzle = (row // Int32(8 // chunks)) & Int32(chunks - 1)
    return row * Int32(16 * chunks) + ((chunk ^ swizzle) << Int32(4))


@cute.jit
def prq2_row_shift(
    row: Int32, k128_tiles: Int32, chunks: cutlass.Constexpr[int]
) -> Int32:
    """16-byte units by which a weight row starts after a chunks x 16-byte boundary.

    Row windows are aligned to absolute chunks x 16-byte boundaries, so that a row
    whose length is not a multiple of the window (odd K128 count, for example
    K 2688 or 640) still reads whole aligned lines.  Task row bases are multiples
    of 128, so the shift depends only on the row inside the task."""
    return (row * k128_tiles * Int32(2)) & Int32(chunks - 1)


@cute.jit
def prq2_window_count(k128_tiles: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Number of aligned row windows that cover K for every row shift."""
    units = k128_tiles * Int32(2)
    lowbit = cutlass.min(units & (Int32(0) - units), Int32(chunks))
    max_shift = Int32(chunks) - lowbit
    return (units + max_shift + Int32(chunks - 1)) // Int32(chunks)


@cute.jit
def stage_prq2_seed_block(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    k128_tiles: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
    shifted: cutlass.Constexpr[bool],
):
    """cp.async aligned row window `block` (chunks x 16 bytes per row) of 128 weight
    rows: the seeds and the aligned scale words that hold its scale bytes.  Units
    before the row start or past the end of K are not copied (never consumed)."""
    units = k128_tiles * Int32(2)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        unit = block * Int32(chunks) + chunk
        if cutlass.const_expr(shifted):
            unit = unit - prq2_row_shift(row, k128_tiles, chunks)
        src_word = (row_base + Int64(row)) * Int64(k128_tiles * Int32(8)) + Int64(
            unit * Int32(4)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (unit >= Int32(0)).to(Int32) * (unit < units).to(Int32),
        )
    # Scale bytes of row r for this window: K128 groups [first, last] of the row,
    # at bytes (row_base + r) * k128 + group.  row_base is a multiple of 128, so the
    # byte offset in the first word is (r * k128 + first) & 3.  A word is copied only
    # if it holds a needed byte, so every copy stays inside the scale plane.
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(chunks)
    if cutlass.const_expr(shifted):
        start = start - prq2_row_shift(tid, k128_tiles, chunks)
    first_unit = cutlass.max(start, Int32(0))
    last_unit = cutlass.min(start + Int32(chunks), units) - Int32(1)
    first = first_unit >> Int32(1)
    needed = (last_unit >> Int32(1)) - first + Int32(1)
    byte = (row_base + Int64(tid)) * Int64(k128_tiles) + Int64(first)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(8)
    if last_unit >= first_unit:
        cp_async_u32_shared_global(
            scale_base, get_ptr_as_int64(scale_words, byte >> Int64(2))
        )
        if (byte & Int64(3)).to(Int32) + needed > Int32(4):
            cp_async_u32_shared_global(
                scale_base + Int32(4),
                get_ptr_as_int64(scale_words, (byte >> Int64(2)) + Int64(1)),
            )


@cute.jit
def prq2_b_fragments(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    k128_tiles: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
    shifted: cutlass.Constexpr[bool],
):
    """Decode the m16n8k64 B fragments of the warp's four n8 groups from raw seeds.

    Same values as the decoded linear B rows of the NVFP4 path: B word w of weight
    row r is prq2_fp4_word(seed w of r); lane (q, c) reads words c and c + 4.  Slice
    k of row r is unit k + shift(r) of the aligned windows, in slot window % slots.
    """
    q = lane >> Int32(2)
    c = lane & Int32(3)
    if cutlass.const_expr(not shifted):
        # Rows start on window boundaries (all shifts 0): one window per slice.
        window = k64_slice // Int32(chunks)
        chunk = k64_slice % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first = window * Int32(chunks // 2)
        for g in cutlass.range_constexpr(4):
            b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
            scale_byte = ((b_row * k128_tiles + first) & Int32(3)) + (chunk >> Int32(1))
            scale = ld_shared_u8(
                slot_base + Int32(128 * 16 * chunks) + b_row * Int32(8) + scale_byte
            ).to(Uint32)
            seeds = slot_base + prq2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
            b_lo[g] = prq2_fp4_word(ld_shared_u16_zx(seeds), scale)
            b_hi[g] = prq2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
            sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)
    else:
        for g in cutlass.range_constexpr(4):
            b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
            unit = k64_slice + prq2_row_shift(b_row, k128_tiles, chunks)
            window = unit // Int32(chunks)
            chunk = unit % Int32(chunks)
            slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
            first = cutlass.max(
                window * Int32(chunks) + k64_slice - unit, Int32(0)
            ) >> Int32(1)
            scale_byte = ((b_row * k128_tiles + first) & Int32(3)) + (
                (k64_slice >> Int32(1)) - first
            )
            scale = ld_shared_u8(
                slot_base + Int32(128 * 16 * chunks) + b_row * Int32(8) + scale_byte
            ).to(Uint32)
            seeds = slot_base + prq2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
            b_lo[g] = prq2_fp4_word(ld_shared_u16_zx(seeds), scale)
            b_hi[g] = prq2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
            sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# W2-s (scale-only W2) for the PRQ A4 prefill operand: the codes stay; each K16
# block-scale byte |g| becomes T_G[|g|] = E4M3_RNE(min(6 e4m3(|g|) / (6 G), 448)),
# the ModelOpt NVFP4 scale (static range A_w, G = A_w / 2688) of a block whose
# largest code is +-6. The epilogue multiplies by alpha[e] (G over the activation
# multiplier); G itself is alpha[E + e] (fused_moe._impl.prq_a4_global_block). CPU reference:
# b12x._lib.prq_codec.w2s_scale_table (bit-exact with the AutoQuant export).
W2S_TABLE_BYTES = 128 * 4  # one u32 per |g| byte


@cute.jit
def prq_w2s_build_table(
    table: Int32, tid: Int32, threads: cutlass.Constexpr[int], g_global: cutlass.Float32
):
    """Write T_G (128 u32 entries) to shared memory; the caller syncs before use."""
    six_g = cutlass.Float32(6.0) * g_global
    for r in cutlass.range_constexpr((128 + threads - 1) // threads):
        idx = tid + Int32(r * threads)
        if idx < Int32(128):
            gval = fp8_e4m3_to_f32(Uint32(idx))
            s = fmin_f32(
                div_rn_f32(cutlass.Float32(6.0) * gval, six_g), cutlass.Float32(448.0)
            )
            st_shared_u32(table + idx * Int32(4), cvt_f32_to_e4m3(s) & Uint32(0xFF))


@cute.jit
def prq_w2s_map_word(
    w: Uint32, table: Int32, uniform: cutlass.Constexpr[bool]
) -> Uint32:
    """Map the four |g| bytes of a block-scale word through T_G. uniform: all four
    bytes are equal (G64/G128: a K64 slice lies in one scale group), one lookup."""
    out = ld_shared_u32(table + Int32(w & Uint32(0x7F)) * Int32(4))
    if cutlass.const_expr(uniform):
        out = out * Uint32(0x01010101)
    else:
        for b in cutlass.range_constexpr(1, 4):
            out = out | (
                ld_shared_u32(
                    table + Int32((w >> Uint32(8 * b)) & Uint32(0x7F)) * Int32(4)
                )
                << Uint32(8 * b)
            )
    return out


@cute.jit
def prq_w2s_sfb(sfb_w: cute.Tensor, table: Int32, uniform: cutlass.Constexpr[bool]):
    """prq_w2s_map_word on the four SFB words of a decoded m16n8k64 B fragment."""
    for g in cutlass.range_constexpr(4):
        sfb_w[g] = prq_w2s_map_word(sfb_w[g], table, uniform)


# Gemma 4 (FC2 G64, I % 128 == 64): the helpers below count K in K64 units
# (`units` per row) with `group_units` units per scale group (2 for G128, 1 for
# G64), and give rows at or past `row_limit` a zero scale (their seeds are not
# copied).  The G128 helpers above stay unchanged.


@cute.jit
def prq2_unit_shift(row: Int32, units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """prq2_row_shift for a K64 unit count per row (odd counts allowed)."""
    return (row * units) & Int32(chunks - 1)


@cute.jit
def prq2_unit_window_count(units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """prq2_window_count for a K64 unit count per row."""
    lowbit = cutlass.min(units & (Int32(0) - units), Int32(chunks))
    max_shift = Int32(chunks) - lowbit
    return (units + max_shift + Int32(chunks - 1)) // Int32(chunks)


@cute.jit
def stage_prq2_seed_block_units(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    units: Int32,
    groups: Int32,
    group_units: cutlass.Constexpr[int],
    row_limit: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
):
    """stage_prq2_seed_block for `units` K64 units and `groups` scale groups per row,
    rows < row_limit only.  (row_base * groups) % 4 must be 0 (host check)."""
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        unit = block * Int32(chunks) + chunk - prq2_unit_shift(row, units, chunks)
        src_word = (row_base + Int64(row)) * Int64(units * Int32(4)) + Int64(
            unit * Int32(4)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (unit >= Int32(0)).to(Int32)
            * (unit < units).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(chunks) - prq2_unit_shift(tid, units, chunks)
    first_unit = cutlass.max(start, Int32(0))
    last_unit = cutlass.min(start + Int32(chunks), units) - Int32(1)
    first = first_unit // Int32(group_units)
    needed = last_unit // Int32(group_units) - first + Int32(1)
    byte = (row_base + Int64(tid)) * Int64(groups) + Int64(first)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(8)
    if last_unit >= first_unit and tid < row_limit:
        cp_async_u32_shared_global(
            scale_base, get_ptr_as_int64(scale_words, byte >> Int64(2))
        )
        if (byte & Int64(3)).to(Int32) + needed > Int32(4):
            cp_async_u32_shared_global(
                scale_base + Int32(4),
                get_ptr_as_int64(scale_words, (byte >> Int64(2)) + Int64(1)),
            )


@cute.jit
def prq2_b_fragments_units(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    units: Int32,
    groups: Int32,
    group_units: cutlass.Constexpr[int],
    row_limit: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
):
    """prq2_b_fragments (shifted form) for unit counts and scale groups of
    stage_prq2_seed_block_units; rows >= row_limit decode with a zero scale."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        unit = k64_slice + prq2_unit_shift(b_row, units, chunks)
        window = unit // Int32(chunks)
        chunk = unit % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first = cutlass.max(
            window * Int32(chunks) + k64_slice - unit, Int32(0)
        ) // Int32(group_units)
        scale_byte = ((b_row * groups + first) & Int32(3)) + (
            k64_slice // Int32(group_units) - first
        )
        scale = ld_shared_u8(
            slot_base + Int32(128 * 16 * chunks) + b_row * Int32(8) + scale_byte
        ).to(Uint32)
        if b_row >= row_limit:
            scale = Uint32(0)
        seeds = slot_base + prq2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
        b_lo[g] = prq2_fp4_word(ld_shared_u16_zx(seeds), scale)
        b_hi[g] = prq2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# Small scale groups (G32, G16; P2_B32/B16).  K is counted in K64 units as above.
# A G-group covers g16 = G/16 K16 blocks; K16 block b of a row uses group b // g16.
# The m16n8k64 B fragment of lane (q, c) holds words c (K16 block c // 2) and c + 4
# (block 2 + c // 2) of the K64 slice, and the SFB word holds one UE4M3 byte per K16
# block: |scale| of that block's group.  A slot keeps, per row, the aligned scale
# words that cover the window's groups (prq2_small_group_row_bytes).


def prq2_small_group_row_bytes(group_size: int, chunks: int) -> int:
    """Scale bytes per row in a slot: the aligned words that cover one window
    (chunks K64 units), rounded up to 8 bytes.  With K % 64 == 0 a row holds a
    multiple of 4 (G16) or 2 (G32) groups, and a window starts on a K64 unit, so
    its first group is at byte offset 0 (G16) or 0/2 (G32) of an aligned word."""
    if group_size not in (16, 32):
        raise ValueError("small PRQ scale groups are G16 and G32")
    groups = 4 * chunks // (group_size // 16)
    max_offset = 0 if group_size == 16 else 2
    words = (max_offset + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def prq2_small_group_slot_bytes(chunks: int, group_size: int) -> int:
    """One seed slot for G16/G32: 128 rows x chunks x 16 seed bytes, then the scales."""
    return 128 * 16 * chunks + 128 * prq2_small_group_row_bytes(group_size, chunks)


@cute.jit
def stage_prq2_seed_block_small_groups(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    units: Int32,
    g16: cutlass.Constexpr[int],
    row_limit: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
):
    """stage_prq2_seed_block_units for G = 16 * g16 (g16 1 or 2): seeds as there, and
    the aligned scale words of row tid that hold the window's groups.  A row has
    4 * units / g16 groups; (row_base * groups) % 4 must be 0 (host check)."""
    row_bytes = prq2_small_group_row_bytes(16 * g16, chunks)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        unit = block * Int32(chunks) + chunk - prq2_unit_shift(row, units, chunks)
        src_word = (row_base + Int64(row)) * Int64(units * Int32(4)) + Int64(
            unit * Int32(4)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (unit >= Int32(0)).to(Int32)
            * (unit < units).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    groups = units * Int32(4 // g16)
    start = block * Int32(chunks) - prq2_unit_shift(tid, units, chunks)
    first_unit = cutlass.max(start, Int32(0))
    last_unit = cutlass.min(start + Int32(chunks), units) - Int32(1)
    first = first_unit * Int32(4 // g16)
    last = last_unit * Int32(4 // g16) + Int32(4 // g16 - 1)
    byte = (row_base + Int64(tid)) * Int64(groups) + Int64(first)
    word = byte >> Int64(2)
    words = (((byte & Int64(3)).to(Int32) + last - first) >> Int32(2)) + Int32(1)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(row_bytes)
    if last_unit >= first_unit and tid < row_limit:
        for w in cutlass.range_constexpr(row_bytes // 4):
            if Int32(w) < words:
                cp_async_u32_shared_global(
                    scale_base + Int32(4 * w),
                    get_ptr_as_int64(scale_words, word + Int64(w)),
                )


@cute.jit
def prq2_small_group_scales(
    scale_base: Int32,
    offset: Int32,
    k64_rel: Int32,
    c: Int32,
    g16: cutlass.Constexpr[int],
):
    """(signed scale of word c, of word c + 4, SFB word) of a K64 slice whose first
    group is byte `offset + k64_rel * 4 / g16` of the row's staged scale bytes."""
    first = offset + k64_rel * Int32(4 // g16)
    lo = ld_shared_u8(scale_base + first + (c >> Int32(1)) // Int32(g16)).to(Uint32)
    hi = ld_shared_u8(
        scale_base + first + (Int32(2) + (c >> Int32(1))) // Int32(g16)
    ).to(Uint32)
    if cutlass.const_expr(g16 == 1):
        b0 = ld_shared_u8(scale_base + first).to(Uint32)
        b1 = ld_shared_u8(scale_base + first + Int32(1)).to(Uint32)
        b2 = ld_shared_u8(scale_base + first + Int32(2)).to(Uint32)
        b3 = ld_shared_u8(scale_base + first + Int32(3)).to(Uint32)
        sfb = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
    else:
        b0 = ld_shared_u8(scale_base + first).to(Uint32)
        b1 = ld_shared_u8(scale_base + first + Int32(1)).to(Uint32)
        sfb = (b0 | (b1 << Uint32(16))) * Uint32(0x0101)
    return lo, hi, sfb & Uint32(0x7F7F7F7F)


@cute.jit
def prq2_b_fragments_small_groups(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    units: Int32,
    g16: cutlass.Constexpr[int],
    row_limit: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
):
    """prq2_b_fragments_units for stage_prq2_seed_block_small_groups (G16/G32): each
    word takes the sign of its own group; SFB holds one byte per K16 block."""
    row_bytes = prq2_small_group_row_bytes(16 * g16, chunks)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    groups = units * Int32(4 // g16)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        unit = k64_slice + prq2_unit_shift(b_row, units, chunks)
        window = unit // Int32(chunks)
        chunk = unit % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first_unit = cutlass.max(window * Int32(chunks) + k64_slice - unit, Int32(0))
        offset = (b_row * groups + first_unit * Int32(4 // g16)) & Int32(3)
        sc_lo, sc_hi, sfb = prq2_small_group_scales(
            slot_base + Int32(128 * 16 * chunks) + b_row * Int32(row_bytes),
            offset,
            k64_slice - first_unit,
            c,
            g16,
        )
        if b_row >= row_limit:
            sc_lo = Uint32(0)
            sc_hi = Uint32(0)
            sfb = Uint32(0)
        seeds = slot_base + prq2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
        b_lo[g] = prq2_fp4_word(ld_shared_u16_zx(seeds), sc_lo)
        b_hi[g] = prq2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), sc_hi)
        sfb_w[g] = sfb


# P1 (PRQ1): one uint16 seed gives 16 weights (two B words, prq1_fp4_words), so a
# row holds K/8 bytes and one 16-byte unit is K128 = one G128 scale group.  The
# windows are staged with stage_prq2_seed_block_units(units = groups = k128,
# group_units = 1, row_limit = 128); a window covers 2 * chunks K64 slices.


def prq1_max_ring(k128_tiles: int, chunks: int, slots: int) -> int:
    """Deepest A ring for P1: window w is first read at K64 slice
    2 * (w * chunks - max_shift) and is issued ring - 1 slices before that."""
    lowbit = min(k128_tiles & -k128_tiles, chunks)
    max_shift = chunks - lowbit
    return 2 * chunks * (slots - 1) - 2 * max_shift + 1


@cute.jit
def prq1_b_fragments(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    k128_tiles: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
    row_limit: Int32,
    codebook: cutlass.Constexpr[str],
):
    """P1 form of prq2_b_fragments (shifted rows allowed); rows >= row_limit
    decode with a zero scale (their seeds are not copied).

    K64 slice s of row r is the 8-byte half (s & 1) of unit (s >> 1) + shift(r).
    Lane (q, c) needs B words c and c + 4 of the slice: seeds (c >> 1) and
    (c >> 1) + 2 of that half, low word if c is even, high word if c is odd."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    odd = Uint32(0) - (c & Int32(1)).to(Uint32)
    group = k64_slice >> Int32(1)
    half = (k64_slice & Int32(1)) * Int32(8) + (c >> Int32(1)) * Int32(2)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        shift = prq2_unit_shift(b_row, k128_tiles, chunks)
        unit = group + shift
        window = unit // Int32(chunks)
        chunk = unit % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first = cutlass.max(window * Int32(chunks) - shift, Int32(0))
        scale_byte = ((b_row * k128_tiles + first) & Int32(3)) + (group - first)
        scale = ld_shared_u8(
            slot_base + Int32(128 * 16 * chunks) + b_row * Int32(8) + scale_byte
        ).to(Uint32)
        if b_row >= row_limit:
            scale = Uint32(0)
        seeds = slot_base + prq2_slot_offset(b_row, chunk, chunks) + half
        b_lo[g] = prq1_fp4_word_sel(ld_shared_u16_zx(seeds), scale, odd, codebook)
        b_hi[g] = prq1_fp4_word_sel(
            ld_shared_u16_zx(seeds + Int32(4)), scale, odd, codebook
        )
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# P1 FC2 G64 (Gemma 4 I 704): a row holds L = K/64 8-byte halves (K64 = 4 seeds =
# one G64 scale each), so rows start only 8-byte aligned.  The windows stay
# absolute and aligned (chunks x 16 bytes = 2 * chunks halves): row r starts at
# half (r * L) % (2 * chunks) of its first window.  A 16-byte chunk is copied when
# either half is inside the row (the other half may belong to a neighbor row).
# The scales of a window (up to 2 * chunks bytes) take up to three aligned words,
# so a slot keeps 16 scale bytes per row (PRQ1_HALF_SCALE_ROW_BYTES).
PRQ1_HALF_SCALE_ROW_BYTES = 16


def prq1_half_slot_bytes(chunks: int) -> int:
    """One P1 FC2 G64 seed slot: 128 rows x chunks x 16 bytes, then 16 scale bytes per row."""
    return 128 * 16 * chunks + 128 * PRQ1_HALF_SCALE_ROW_BYTES


def prq1_half_max_ring(halves: int, chunks: int, slots: int) -> int:
    """Deepest A ring for P1 FC2 G64: window w is first read at K64 slice
    w * 2 * chunks - max_shift and is issued ring - 1 slices before that."""
    window = 2 * chunks
    max_shift = window - min(halves & -halves, window)
    return window * (slots - 1) - max_shift + 1


@cute.jit
def stage_prq1_seed_block_halves(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    halves: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
):
    """cp.async aligned window `block` of 128 P1 rows of `halves` 8-byte halves
    (G64 scales, one per half).  (row_base * halves) % 8 must be 0 (row_base is a
    multiple of 128).  Copies stay inside the planes: a chunk starts at or after
    its row's window start, and a copied chunk holds a half of its row; the seed
    plane has an even half count (rows % 128 == 0)."""
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        # Row-relative half of the chunk's first 8 bytes (may be -1).
        half = (
            block * Int32(2 * chunks)
            + chunk * Int32(2)
            - prq2_unit_shift(row, halves, 2 * chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(halves * Int32(2)) + Int64(
            half * Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (half >= Int32(-1)).to(Int32) * (half < halves).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(2 * chunks) - prq2_unit_shift(tid, halves, 2 * chunks)
    first = cutlass.max(start, Int32(0))
    last = cutlass.min(start + Int32(2 * chunks), halves) - Int32(1)
    byte = (row_base + Int64(tid)) * Int64(halves) + Int64(first)
    # Bytes from the first aligned word to the last needed scale (at most 3 + 8).
    span = (byte & Int64(3)).to(Int32) + last - first + Int32(1)
    word = byte >> Int64(2)
    scale_base = (
        slot_base + Int32(128 * 16 * chunks) + tid * Int32(PRQ1_HALF_SCALE_ROW_BYTES)
    )
    if last >= first:
        cp_async_u32_shared_global(scale_base, get_ptr_as_int64(scale_words, word))
        if span > Int32(4):
            cp_async_u32_shared_global(
                scale_base + Int32(4), get_ptr_as_int64(scale_words, word + Int64(1))
            )
        if span > Int32(8):
            cp_async_u32_shared_global(
                scale_base + Int32(8), get_ptr_as_int64(scale_words, word + Int64(2))
            )


@cute.jit
def prq1_b_fragments_halves(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    halves: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
    codebook: cutlass.Constexpr[str],
):
    """P1 B fragments for stage_prq1_seed_block_halves.  K64 slice s of row r is
    absolute half a = s + shift(r): window a // (2 * chunks), chunk (a >> 1) % chunks,
    byte (a & 1) * 8; G64 scale group s."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    odd = Uint32(0) - (c & Int32(1)).to(Uint32)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        shift = prq2_unit_shift(b_row, halves, 2 * chunks)
        a = k64_slice + shift
        window = a // Int32(2 * chunks)
        chunk = (a >> Int32(1)) % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first = cutlass.max(window * Int32(2 * chunks) - shift, Int32(0))
        scale_byte = ((b_row * halves + first) & Int32(3)) + (k64_slice - first)
        scale = ld_shared_u8(
            slot_base
            + Int32(128 * 16 * chunks)
            + b_row * Int32(PRQ1_HALF_SCALE_ROW_BYTES)
            + scale_byte
        ).to(Uint32)
        seeds = (
            slot_base
            + prq2_slot_offset(b_row, chunk, chunks)
            + (a & Int32(1)) * Int32(8)
            + (c >> Int32(1)) * Int32(2)
        )
        b_lo[g] = prq1_fp4_word_sel(ld_shared_u16_zx(seeds), scale, odd, codebook)
        b_hi[g] = prq1_fp4_word_sel(
            ld_shared_u16_zx(seeds + Int32(4)), scale, odd, codebook
        )
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# P1 G32/G16 (P1_B32/B16): rows of `halves` 8-byte halves (K64 = 4 seeds = 4 K16
# blocks) in aligned windows of 2 * chunks halves, as stage_prq1_seed_block_halves,
# for FC1 and FC2 (any K % 64 == 0).  A half holds 4 / g16 scale groups; a slot
# keeps, per row, the aligned scale words that cover the window's groups
# (prq2_small_group_row_bytes with 2 * chunks K64 units).  Rows at or past
# row_limit are not copied and decode with a zero scale.


def prq1_small_group_slot_bytes(chunks: int, group_size: int) -> int:
    """One P1 G32/G16 seed slot: 128 rows x chunks x 16 seed bytes, then the scales."""
    return 128 * 16 * chunks + 128 * prq2_small_group_row_bytes(group_size, 2 * chunks)


@cute.jit
def stage_prq1_seed_block_small_groups(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    halves: Int32,
    g16: cutlass.Constexpr[int],
    row_limit: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
):
    """stage_prq1_seed_block_halves for G = 16 * g16 (g16 1 or 2) and rows <
    row_limit, plus the aligned scale words of row tid that hold the window's
    groups.  (row_base * halves) % (2 * chunks) and (row_base * groups) % 4 must
    be 0 (row_base a multiple of 64)."""
    row_bytes = prq2_small_group_row_bytes(16 * g16, 2 * chunks)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        # Row-relative half of the chunk's first 8 bytes (may be -1).
        half = (
            block * Int32(2 * chunks)
            + chunk * Int32(2)
            - prq2_unit_shift(row, halves, 2 * chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(halves * Int32(2)) + Int64(
            half * Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (half >= Int32(-1)).to(Int32)
            * (half < halves).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    per_half = 4 // g16
    groups = halves * Int32(per_half)
    start = block * Int32(2 * chunks) - prq2_unit_shift(tid, halves, 2 * chunks)
    first_half = cutlass.max(start, Int32(0))
    last_half = cutlass.min(start + Int32(2 * chunks), halves) - Int32(1)
    first = first_half * Int32(per_half)
    last = last_half * Int32(per_half) + Int32(per_half - 1)
    byte = (row_base + Int64(tid)) * Int64(groups) + Int64(first)
    word = byte >> Int64(2)
    words = (((byte & Int64(3)).to(Int32) + last - first) >> Int32(2)) + Int32(1)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(row_bytes)
    if last_half >= first_half and tid < row_limit:
        for w in cutlass.range_constexpr(row_bytes // 4):
            if Int32(w) < words:
                cp_async_u32_shared_global(
                    scale_base + Int32(4 * w),
                    get_ptr_as_int64(scale_words, word + Int64(w)),
                )


@cute.jit
def prq1_b_fragments_small_groups(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    halves: Int32,
    g16: cutlass.Constexpr[int],
    row_limit: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
    codebook: cutlass.Constexpr[str],
):
    """P1 B fragments for stage_prq1_seed_block_small_groups.  K64 slice s of row r
    is absolute half a = s + shift(r) (prq1_b_fragments_halves); words c and c + 4
    (seeds c / 2 and c / 2 + 2 of the half) take the signs of their own groups,
    and SFB holds one byte per K16 block (prq2_small_group_scales)."""
    row_bytes = prq2_small_group_row_bytes(16 * g16, 2 * chunks)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    odd = Uint32(0) - (c & Int32(1)).to(Uint32)
    groups = halves * Int32(4 // g16)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        shift = prq2_unit_shift(b_row, halves, 2 * chunks)
        a = k64_slice + shift
        window = a // Int32(2 * chunks)
        chunk = (a >> Int32(1)) % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first_half = cutlass.max(window * Int32(2 * chunks) - shift, Int32(0))
        offset = (b_row * groups + first_half * Int32(4 // g16)) & Int32(3)
        sc_lo, sc_hi, sfb = prq2_small_group_scales(
            slot_base + Int32(128 * 16 * chunks) + b_row * Int32(row_bytes),
            offset,
            k64_slice - first_half,
            c,
            g16,
        )
        if b_row >= row_limit:
            sc_lo = Uint32(0)
            sc_hi = Uint32(0)
            sfb = Uint32(0)
        seeds = (
            slot_base
            + prq2_slot_offset(b_row, chunk, chunks)
            + (a & Int32(1)) * Int32(8)
            + (c >> Int32(1)) * Int32(2)
        )
        b_lo[g] = prq1_fp4_word_sel(ld_shared_u16_zx(seeds), sc_lo, odd, codebook)
        b_hi[g] = prq1_fp4_word_sel(
            ld_shared_u16_zx(seeds + Int32(4)), sc_hi, odd, codebook
        )
        sfb_w[g] = sfb


# P3 (PRQ3): 12-bit seeds, 3 bytes (one 24-bit container) per 8 weights, so a row
# holds 3K/8 bytes: 24 per K64 slice (prq_codec.P3.seed_bytes).  The seeds are
# staged in whole aligned memory windows of `chunks` x 16 bytes (tune C5, the
# phase-kernel form of the W4A16 tune C4): 48-byte K128 row pieces filled DRAM
# sectors only in part.  Windows are 64 bytes, or 32 bytes in the gated phase 1
# (its two halves leave no room for 64-byte slots of a deep enough ring).  Row r
# starts s = (24 L r) mod window bytes into its first window (L = K/64 slices per
# row; task row bases keep the grid: 128 * 24 L and the I-tail gate offset 24 L I
# with I % 64 == 0 are multiples of 64).  Block b of a task is window b of each of
# its rows (counted from the row's first window) and goes to slot b % slots: 128
# rows x chunks x 16 bytes (prq2_slot_offset swizzle), then two aligned scale
# words per row that hold the scale groups of the slices the window touches.  A
# slice can span two windows; each 4-byte word a fragment load reads is in one.
PRQ3_SLICE_BYTES = 24
# Largest shared layout of the P2 phases (gated phase 1: 4 A stages of M64 and two
# halves of two 64-byte-line slots), which runs two CTAs per SM.
PRQ3_SHARED_LIMIT = 4 * 64 * 36 + 2 * 2 * prq2_slot_bytes(4)


def prq3_max_ring(k64_units: int, slots: int, chunks: int) -> int:
    """Deepest A ring for P3 windows of chunks x 16 bytes (0: no ring works).

    Row 0 (shift 0) reads each window last, so before slice k the first
    (24 k) // window windows are free for every row (prq3_freed_windows).  When
    that count f grows (and at slice 0), the loop issues block f + slots - 1 into
    the slot of window f - 1.  The block joins the cp.async group of A slice
    k + ring - 1 and must land before the row with the largest shift first reads
    it, at slice (window * b - max_shift) // 24."""
    window = 16 * chunks
    row_bytes = PRQ3_SLICE_BYTES * k64_units
    max_shift = window - min(row_bytes & -row_bytes, window)
    windows = (row_bytes + max_shift + window - 1) // window
    issued = {}
    for k in range(k64_units):
        freed = PRQ3_SLICE_BYTES * k // window
        if k == 0 or freed > PRQ3_SLICE_BYTES * (k - 1) // window:
            issued.setdefault(freed + slots - 1, k)
    ring = k64_units + 1
    for block in range(slots - 1, windows):
        if block not in issued:
            return 0
        first_read = max(window * block - max_shift, 0) // PRQ3_SLICE_BYTES
        ring = min(ring, first_read - issued[block] + 1)
    return ring


def prq3_pipeline(
    k64_units: int, gated: bool, stage_bytes: int, stages: int, slots: int
):
    """(window chunks, seed slots, A stages, ring bound) of a P3 phase kernel.

    Takes the P2 slot count plus one when the layout fits PRQ3_SHARED_LIMIT, else
    the P2 count; the A stages drop to the ring bound."""
    chunks = 2 if gated else 4
    halves = 2 if gated else 1
    for n in (slots + 1, slots):
        ring = prq3_max_ring(k64_units, n, chunks)
        n_stages = min(stages, ring)
        if n_stages >= 2 and (
            n_stages * stage_bytes + halves * n * prq2_slot_bytes(chunks)
            <= PRQ3_SHARED_LIMIT
        ):
            return chunks, n, n_stages, ring
    raise ValueError(f"no P3 staged layout for K = 64 * {k64_units} (gated={gated})")


@cute.jit
def prq3_row_shift(row: Int32, units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Bytes by which P3 row `row` of a task starts after a window boundary."""
    return (row * units * Int32(PRQ3_SLICE_BYTES)) & Int32(16 * chunks - 1)


@cute.jit
def prq3_window_count(units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Number of windows that cover a P3 row of `units` K64 slices for every shift."""
    row_bytes = units * Int32(PRQ3_SLICE_BYTES)
    lowbit = cutlass.min(row_bytes & (Int32(0) - row_bytes), Int32(16 * chunks))
    return (row_bytes + Int32(32 * chunks - 1) - lowbit) // Int32(16 * chunks)


@cute.jit
def prq3_freed_windows(k64_slice: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Windows that every row has read to the end before slice k64_slice (row 0
    has shift 0 and reads each window last)."""
    return (k64_slice * Int32(PRQ3_SLICE_BYTES)) // Int32(16 * chunks)


@cute.jit
def prq3_seed_addr(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    row: Int32,
    byte: Int32,
    chunks: cutlass.Constexpr[int],
) -> Int32:
    """Shared address of byte `byte` (counted from the row's first window, >= 0)
    of P3 row `row`: window byte // (16 chunks) in slot window % slots."""
    window = byte // Int32(16 * chunks)
    return (
        slots_base
        + (window % Int32(slots)) * Int32(slot_bytes)
        + prq2_slot_offset(row, (byte >> Int32(4)) & Int32(chunks - 1), chunks)
        + (byte & Int32(15))
    )


@dsl_user_op
def _funnel_shift_r(
    lo: Uint32, hi: Uint32, shift: Uint32, *, loc=None, ip=None
) -> Uint32:
    """shf.r.wrap.b32: bits [shift, shift + 32) of hi:lo (shift taken mod 32)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lo).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
                Uint32(shift).ir_value(loc=loc, ip=ip),
            ],
            "shf.r.wrap.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def stage_prq3_seed_window(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    units: Int32,
    groups: Int32,
    group_units: cutlass.Constexpr[int],
    row_limit: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
):
    """cp.async P3 window `block` (chunks x 16 aligned bytes per row) of 128 rows of
    `units` K64 slices (24 bytes each) and `groups` scale groups of `group_units`
    slices, rows < row_limit only.  row_base % 128 == 0 and (row_base * groups) %
    4 == 0.  A 16-byte chunk is copied when it holds a byte of its row; its other
    bytes belong to a neighbor row of the same plane (rows start 8-byte aligned and
    the plane ends on a window), so no copy leaves the plane."""
    row_bytes = units * Int32(PRQ3_SLICE_BYTES)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        # Row-relative byte of the chunk (a multiple of 8; may be negative).
        byte = (
            block * Int32(16 * chunks)
            + chunk * Int32(16)
            - prq3_row_shift(row, units, chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(units * Int32(6)) + Int64(
            byte >> Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (byte > Int32(-16)).to(Int32)
            * (byte < row_bytes).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(16 * chunks) - prq3_row_shift(tid, units, chunks)
    first_byte = cutlass.max(start, Int32(0))
    last_byte = cutlass.min(start + Int32(16 * chunks), row_bytes) - Int32(1)
    first = first_byte // Int32(PRQ3_SLICE_BYTES * group_units)
    needed = last_byte // Int32(PRQ3_SLICE_BYTES * group_units) - first + Int32(1)
    byte = (row_base + Int64(tid)) * Int64(groups) + Int64(first)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(8)
    if last_byte >= first_byte and tid < row_limit:
        cp_async_u32_shared_global(
            scale_base, get_ptr_as_int64(scale_words, byte >> Int64(2))
        )
        if (byte & Int64(3)).to(Int32) + needed > Int32(4):
            cp_async_u32_shared_global(
                scale_base + Int32(4),
                get_ptr_as_int64(scale_words, (byte >> Int64(2)) + Int64(1)),
            )


@cute.jit
def prq3_b_fragments(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    units: Int32,
    groups: Int32,
    group_units: cutlass.Constexpr[int],
    row_limit: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
):
    """P3 B fragments for stage_prq3_seed_window; rows >= row_limit decode with a
    zero scale.  B word w of a slice is prq3_fp4_word(container w), the 24 bits at
    byte 3w; lane (q, c) needs containers c and c + 4 (K32 groups 0 and 1 of the
    slice, 12 bytes each).  Word remap in a K32 group: low word (3c) >> 2,
    high word 1 + (c >> 1) ([1, 1, 2, 2]), shift 24c mod 32, so that both loads
    stay inside the group (containers 0 and 3 use only the low word).  The scale
    comes from the window that holds the slice's first byte."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    lo_byte = ((c * Int32(3)) >> Int32(2)) << Int32(2)
    hi_byte = (Int32(1) + (c >> Int32(1))) << Int32(2)
    shift = ((c * Int32(24)) & Int32(31)).to(Uint32)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        row_shift = prq3_row_shift(b_row, units, chunks)
        start = row_shift + k64_slice * Int32(PRQ3_SLICE_BYTES)
        window = start // Int32(16 * chunks)
        first = cutlass.max(window * Int32(16 * chunks) - row_shift, Int32(0)) // Int32(
            PRQ3_SLICE_BYTES * group_units
        )
        scale_byte = ((b_row * groups + first) & Int32(3)) + (
            k64_slice // Int32(group_units) - first
        )
        scale = ld_shared_u8(
            slots_base
            + (window % Int32(slots)) * Int32(slot_bytes)
            + Int32(128 * 16 * chunks)
            + b_row * Int32(8)
            + scale_byte
        ).to(Uint32)
        if b_row >= row_limit:
            scale = Uint32(0)
        group1 = start + Int32(12)
        b_lo[g] = prq3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + hi_byte, chunks
                    )
                ),
                shift,
            ),
            scale,
        )
        b_hi[g] = prq3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + hi_byte, chunks
                    )
                ),
                shift,
            ),
            scale,
        )
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# P3 small scale groups (G32, G16; P3_B32/B16).  Seeds use the P3 windows above.
# A window stages, per row, the aligned scale words that hold the groups of every
# slice that touches it (4 / g16 groups per K64 slice); a fragment reads the scales
# of slice k from the window that holds the slice's first byte (as prq3_b_fragments)
# and decodes one sign per B word and one SFB byte per K16 block
# (prq2_small_group_scales).  The seed ring and its bounds do not change.


def prq3_small_group_row_bytes(group_size: int, chunks: int) -> int:
    """Scale bytes per row in a P3 slot for G16/G32: the aligned words that hold
    the groups of the slices a window of chunks x 16 bytes touches, rounded up to
    8 bytes.  Window starts are 8-byte steps of the 24-byte slice grid; a row's
    groups start at byte offset 0 (G16) or 0/2 (G32) of an aligned word."""
    if group_size not in (16, 32):
        raise ValueError("small PRQ scale groups are G16 and G32")
    window = 16 * chunks
    slices = max((x + window - 1) // PRQ3_SLICE_BYTES + 1 for x in (0, 8, 16))
    groups = slices * (4 // (group_size // 16))
    max_offset = 0 if group_size == 16 else 2
    words = (max_offset + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def prq3_small_group_slot_bytes(chunks: int, group_size: int) -> int:
    """One P3 seed slot for G16/G32: 128 rows x chunks x 16 seed bytes, then the scales."""
    return 128 * 16 * chunks + 128 * prq3_small_group_row_bytes(group_size, chunks)


def prq3_small_group_pipeline(
    k64_units: int,
    gated: bool,
    stage_bytes: int,
    stages: int,
    slots: int,
    group_size: int,
):
    """prq3_pipeline for G16/G32 slots (prq3_small_group_slot_bytes): (window
    chunks, seed slots, A stages, ring bound).  Of the P2 slot count plus one and
    the P2 count, takes the layout with the most A stages (ring bound and shared
    limit), then the most slots."""
    chunks = 2 if gated else 4
    halves = 2 if gated else 1
    slot = prq3_small_group_slot_bytes(chunks, group_size)
    best = None
    for n in (slots + 1, slots):
        ring = prq3_max_ring(k64_units, n, chunks)
        n_stages = min(stages, ring)
        while (
            n_stages > 2
            and n_stages * stage_bytes + halves * n * slot > PRQ3_SHARED_LIMIT
        ):
            n_stages -= 1
        if (
            n_stages < 2
            or n_stages * stage_bytes + halves * n * slot > PRQ3_SHARED_LIMIT
        ):
            continue
        if best is None or n_stages > best[2]:
            best = (chunks, n, n_stages, ring)
    if best is None:
        raise ValueError(f"no P3 G{group_size} staged layout for K = 64 * {k64_units}")
    return best


@cute.jit
def stage_prq3_seed_window_small_groups(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    units: Int32,
    g16: cutlass.Constexpr[int],
    row_limit: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
):
    """stage_prq3_seed_window for G = 16 * g16 (g16 1 or 2): the same seed chunks,
    and the aligned scale words of row tid that hold the groups of the slices the
    window touches.  A row has 4 * units / g16 groups; (row_base * groups) % 4 must
    be 0 (row_base % 128 == 0, or the I-tail gate offset I with I % 64 == 0)."""
    row_bytes = units * Int32(PRQ3_SLICE_BYTES)
    scale_row = prq3_small_group_row_bytes(16 * g16, chunks)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        byte = (
            block * Int32(16 * chunks)
            + chunk * Int32(16)
            - prq3_row_shift(row, units, chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(units * Int32(6)) + Int64(
            byte >> Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + prq2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (byte > Int32(-16)).to(Int32)
            * (byte < row_bytes).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    groups = units * Int32(4 // g16)
    start = block * Int32(16 * chunks) - prq3_row_shift(tid, units, chunks)
    first_byte = cutlass.max(start, Int32(0))
    last_byte = cutlass.min(start + Int32(16 * chunks), row_bytes) - Int32(1)
    first = (first_byte // Int32(PRQ3_SLICE_BYTES)) * Int32(4 // g16)
    last = (last_byte // Int32(PRQ3_SLICE_BYTES)) * Int32(4 // g16) + Int32(
        4 // g16 - 1
    )
    byte = (row_base + Int64(tid)) * Int64(groups) + Int64(first)
    word = byte >> Int64(2)
    words = (((byte & Int64(3)).to(Int32) + last - first) >> Int32(2)) + Int32(1)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(scale_row)
    if last_byte >= first_byte and tid < row_limit:
        for w in cutlass.range_constexpr(scale_row // 4):
            if Int32(w) < words:
                cp_async_u32_shared_global(
                    scale_base + Int32(4 * w),
                    get_ptr_as_int64(scale_words, word + Int64(w)),
                )


@cute.jit
def prq3_b_fragments_small_groups(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    units: Int32,
    g16: cutlass.Constexpr[int],
    row_limit: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
):
    """prq3_b_fragments for stage_prq3_seed_window_small_groups (G16/G32): word c
    (K16 block c / 2) and word c + 4 (block 2 + c / 2) take the signs of their own
    groups; SFB holds one byte per K16 block."""
    scale_row = prq3_small_group_row_bytes(16 * g16, chunks)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    lo_byte = ((c * Int32(3)) >> Int32(2)) << Int32(2)
    hi_byte = (Int32(1) + (c >> Int32(1))) << Int32(2)
    shift = ((c * Int32(24)) & Int32(31)).to(Uint32)
    groups = units * Int32(4 // g16)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        row_shift = prq3_row_shift(b_row, units, chunks)
        start = row_shift + k64_slice * Int32(PRQ3_SLICE_BYTES)
        window = start // Int32(16 * chunks)
        first_slice = cutlass.max(
            window * Int32(16 * chunks) - row_shift, Int32(0)
        ) // Int32(PRQ3_SLICE_BYTES)
        offset = (b_row * groups + first_slice * Int32(4 // g16)) & Int32(3)
        sc_lo, sc_hi, sfb = prq2_small_group_scales(
            slots_base
            + (window % Int32(slots)) * Int32(slot_bytes)
            + Int32(128 * 16 * chunks)
            + b_row * Int32(scale_row),
            offset,
            k64_slice - first_slice,
            c,
            g16,
        )
        if b_row >= row_limit:
            sc_lo = Uint32(0)
            sc_hi = Uint32(0)
            sfb = Uint32(0)
        group1 = start + Int32(12)
        b_lo[g] = prq3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + hi_byte, chunks
                    )
                ),
                shift,
            ),
            sc_lo,
        )
        b_hi[g] = prq3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    prq3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + hi_byte, chunks
                    )
                ),
                shift,
            ),
            sc_hi,
        )
        sfb_w[g] = sfb
