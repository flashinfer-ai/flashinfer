"""Standalone materialized-NVFP4 FC1 kernel for dense prefill regimes.

The dynamic front-end still owns routing, input quantization, and publication
of the compact expert-major packed-A (E2M1x2) + SFA (E4M3 K/16, F8_128x4
swizzle) domain.  This kernel consumes that domain as M64xN128 tasks,
computes gate and up together in one K sweep with the SM120 native NVFP4
block-scaled QMMA (``kind::mxf4nvf4`` ``scale_vec::4X`` m16n8k64), applies
SiLU(gate)*up with the monolithic kernel's alpha semantics, and requantizes
the intermediate to NVFP4 (per-16 E4M3 block scale, ``quantize_block_fp4``
semantics) into the caller-owned intermediate workspace.

The published weight contract is the original (non-repacked) swizzled
block-scale FP4 tensors: ``w13_b`` is the packed E2M1 payload
``[w1_n, K, E]`` (K-major rows) and ``sfb_w13`` the F8_128x4-swizzled E4M3
scale plane.  Keeping the compute body separate from routing and FC2 removes
the monolithic kernel's register/shared-memory union.  The launch has a
fixed two-CTA-per-SM capacity and uses only caller-owned storage, so it is
safe to capture and replay without host reads or allocations.

Intermediate workspace layout (caller-owned ``intermediate_u32``):

- Payload plane: row-major ``[physical_row][intermediate_tiles * 16]`` u32;
  K128 slice ``t`` of a row occupies words ``[16*t, 16*t + 16)`` as packed
  E2M1 bytes (64 bytes per slice).
- Scale plane: ``[intermediate_tiles][rows_capacity][2]`` u32 appended after
  ``rows_capacity * words_per_row`` words; word pair ``2*row + {0, 1}`` of
  slice ``t`` holds the eight E4M3 block scales of that row's slice, low
  word first (k16 blocks 0..3 / 4..7).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x.moe._shared.kernels.activations import (
    GELU_TANH,
    GELU_TANH_CUBIC,
    GELU_TANH_SIGMOID_SCALE,
)
from b12x._lib.intrinsics import (
    cvt_f32_to_e4m3,
    div_rn_f32,
    fmin_f32,
    fp8_e4m3_to_f32,
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    cp_async_u32_shared_global,
    fabs_f32,
    get_ptr_as_int64,
    ld_shared_bf16_to_f32,
    ld_shared_u16_zx,
    ld_shared_u32,
    ld_shared_u8,
    nvfp4_mma_m16n8k64_f32_e2m1,
    pack_f32x2_to_bfloat2,
    quantize_block_fp4,
    nrv1_fp4_word_sel,
    nrv2_fp4_word,
    nrv3_fp4_word,
    shared_ptr_to_u32,
    st_global_u64,
    st_global_u32,
    st_global_u8,
    st_shared_u32,
)


# NRV2 phase pipeline.  The seeds of a task's 128 weight rows arrive by cp.async
# in row blocks of `chunks` x 16 bytes per row (8 chunks = K512 = one 128-byte
# line per row), so that consecutive lanes read whole lines.  Two slots
# alternate: block b + 1 loads while the MMA consumes block b.  Each slot also
# holds the two aligned scale words per row that cover the block's G128 scales.
# The A operand keeps its K64 ring.  The B fragments are decoded from the raw
# seeds in registers (nrv2_fp4_word).
NRV2_SCALE_SLOT_BYTES = 128 * 8  # two aligned 4-byte scale words per weight row


def _nrv2_pipeline(gated: bool, tile_m: int, phase: int):
    """(seed chunks per row block, seed slots, A K64 stages) of an NRV2 phase kernel.
    Two CTAs per SM share 100 KB of shared memory."""
    # Measured on GB10 (top-9 routed layer, N 8-512): 64-byte lines in three slots beat
    # 128-byte lines in two slots by 4-9%; 32-byte lines in six slots lose 20-30%.
    if gated:
        return 4, 2, 4
    return 4, 3, 3 if tile_m == 128 else 4


def nrv2_slot_bytes(chunks: int) -> int:
    """One seed slot: 128 weight rows x chunks x 16 bytes, then the scale words."""
    return 128 * 16 * chunks + NRV2_SCALE_SLOT_BYTES


@cute.jit
def nrv2_slot_offset(row: Int32, chunk: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Byte offset of a 16-byte seed chunk in a slot.  Chunks are XOR-swizzled by
    the row's 128-byte line index so that rows q = 0..7 of a fragment load use
    distinct banks."""
    swizzle = (row // Int32(8 // chunks)) & Int32(chunks - 1)
    return row * Int32(16 * chunks) + ((chunk ^ swizzle) << Int32(4))


@cute.jit
def nrv2_row_shift(
    row: Int32, k128_tiles: Int32, chunks: cutlass.Constexpr[int]
) -> Int32:
    """16-byte units by which a weight row starts after a chunks x 16-byte boundary.

    Row windows are aligned to absolute chunks x 16-byte boundaries, so that a row
    whose length is not a multiple of the window (odd K128 count, for example
    K 2688 or 640) still reads whole aligned lines.  Task row bases are multiples
    of 128, so the shift depends only on the row inside the task."""
    return (row * k128_tiles * Int32(2)) & Int32(chunks - 1)


@cute.jit
def nrv2_window_count(k128_tiles: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Number of aligned row windows that cover K for every row shift."""
    units = k128_tiles * Int32(2)
    lowbit = cutlass.min(units & (Int32(0) - units), Int32(chunks))
    max_shift = Int32(chunks) - lowbit
    return (units + max_shift + Int32(chunks - 1)) // Int32(chunks)


@cute.jit
def stage_nrv2_seed_block(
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
            unit = unit - nrv2_row_shift(row, k128_tiles, chunks)
        src_word = (row_base + Int64(row)) * Int64(k128_tiles * Int32(8)) + Int64(
            unit * Int32(4)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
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
        start = start - nrv2_row_shift(tid, k128_tiles, chunks)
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
def nrv2_b_fragments(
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
    row r is nrv2_fp4_word(seed w of r); lane (q, c) reads words c and c + 4.  Slice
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
            seeds = slot_base + nrv2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
            b_lo[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds), scale)
            b_hi[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
            sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)
    else:
        for g in cutlass.range_constexpr(4):
            b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
            unit = k64_slice + nrv2_row_shift(b_row, k128_tiles, chunks)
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
            seeds = slot_base + nrv2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
            b_lo[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds), scale)
            b_hi[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
            sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# W2-s (scale-only W2) for the NRV A4 prefill operand: the codes stay; each K16
# block-scale byte |g| becomes T_G[|g|] = E4M3_RNE(min(6 e4m3(|g|) / (6 G), 448)),
# the ModelOpt NVFP4 scale (static range A_w, G = A_w / 2688) of a block whose
# largest code is +-6. The epilogue multiplies by alpha[e] (G over the activation
# multiplier); G itself is alpha[E + e] (fused_moe._impl.nrv_a4_global_block). CPU reference:
# b12x._lib.nrv_codec.w2s_scale_table (bit-exact with the AutoQuant export).
W2S_TABLE_BYTES = 128 * 4  # one u32 per |g| byte


@cute.jit
def nrv_w2s_build_table(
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
def nrv_w2s_map_word(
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
def nrv_w2s_sfb(sfb_w: cute.Tensor, table: Int32, uniform: cutlass.Constexpr[bool]):
    """nrv_w2s_map_word on the four SFB words of a decoded m16n8k64 B fragment."""
    for g in cutlass.range_constexpr(4):
        sfb_w[g] = nrv_w2s_map_word(sfb_w[g], table, uniform)


# Gemma 4 (FC2 G64, I % 128 == 64): the helpers below count K in K64 units
# (`units` per row) with `group_units` units per scale group (2 for G128, 1 for
# G64), and give rows at or past `row_limit` a zero scale (their seeds are not
# copied).  The G128 helpers above stay unchanged.


@cute.jit
def nrv2_unit_shift(row: Int32, units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """nrv2_row_shift for a K64 unit count per row (odd counts allowed)."""
    return (row * units) & Int32(chunks - 1)


@cute.jit
def nrv2_unit_window_count(units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """nrv2_window_count for a K64 unit count per row."""
    lowbit = cutlass.min(units & (Int32(0) - units), Int32(chunks))
    max_shift = Int32(chunks) - lowbit
    return (units + max_shift + Int32(chunks - 1)) // Int32(chunks)


@cute.jit
def stage_nrv2_seed_block_units(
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
    """stage_nrv2_seed_block for `units` K64 units and `groups` scale groups per row,
    rows < row_limit only.  (row_base * groups) % 4 must be 0 (host check)."""
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        unit = block * Int32(chunks) + chunk - nrv2_unit_shift(row, units, chunks)
        src_word = (row_base + Int64(row)) * Int64(units * Int32(4)) + Int64(
            unit * Int32(4)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (unit >= Int32(0)).to(Int32)
            * (unit < units).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(chunks) - nrv2_unit_shift(tid, units, chunks)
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
def nrv2_b_fragments_units(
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
    """nrv2_b_fragments (shifted form) for unit counts and scale groups of
    stage_nrv2_seed_block_units; rows >= row_limit decode with a zero scale."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        unit = k64_slice + nrv2_unit_shift(b_row, units, chunks)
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
        seeds = slot_base + nrv2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
        b_lo[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds), scale)
        b_hi[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# Small scale groups (G32, G16; P2_B32/B16).  K is counted in K64 units as above.
# A G-group covers g16 = G/16 K16 blocks; K16 block b of a row uses group b // g16.
# The m16n8k64 B fragment of lane (q, c) holds words c (K16 block c // 2) and c + 4
# (block 2 + c // 2) of the K64 slice, and the SFB word holds one UE4M3 byte per K16
# block: |scale| of that block's group.  A slot keeps, per row, the aligned scale
# words that cover the window's groups (nrv2_small_group_row_bytes).


def nrv2_small_group_row_bytes(group_size: int, chunks: int) -> int:
    """Scale bytes per row in a slot: the aligned words that cover one window
    (chunks K64 units), rounded up to 8 bytes.  With K % 64 == 0 a row holds a
    multiple of 4 (G16) or 2 (G32) groups, and a window starts on a K64 unit, so
    its first group is at byte offset 0 (G16) or 0/2 (G32) of an aligned word."""
    if group_size not in (16, 32):
        raise ValueError("small NRV scale groups are G16 and G32")
    groups = 4 * chunks // (group_size // 16)
    max_offset = 0 if group_size == 16 else 2
    words = (max_offset + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def nrv2_small_group_slot_bytes(chunks: int, group_size: int) -> int:
    """One seed slot for G16/G32: 128 rows x chunks x 16 seed bytes, then the scales."""
    return 128 * 16 * chunks + 128 * nrv2_small_group_row_bytes(group_size, chunks)


@cute.jit
def stage_nrv2_seed_block_small_groups(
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
    """stage_nrv2_seed_block_units for G = 16 * g16 (g16 1 or 2): seeds as there, and
    the aligned scale words of row tid that hold the window's groups.  A row has
    4 * units / g16 groups; (row_base * groups) % 4 must be 0 (host check)."""
    row_bytes = nrv2_small_group_row_bytes(16 * g16, chunks)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        unit = block * Int32(chunks) + chunk - nrv2_unit_shift(row, units, chunks)
        src_word = (row_base + Int64(row)) * Int64(units * Int32(4)) + Int64(
            unit * Int32(4)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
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
    start = block * Int32(chunks) - nrv2_unit_shift(tid, units, chunks)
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
def nrv2_small_group_scales(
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
def nrv2_b_fragments_small_groups(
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
    """nrv2_b_fragments_units for stage_nrv2_seed_block_small_groups (G16/G32): each
    word takes the sign of its own group; SFB holds one byte per K16 block."""
    row_bytes = nrv2_small_group_row_bytes(16 * g16, chunks)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    groups = units * Int32(4 // g16)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        unit = k64_slice + nrv2_unit_shift(b_row, units, chunks)
        window = unit // Int32(chunks)
        chunk = unit % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first_unit = cutlass.max(window * Int32(chunks) + k64_slice - unit, Int32(0))
        offset = (b_row * groups + first_unit * Int32(4 // g16)) & Int32(3)
        sc_lo, sc_hi, sfb = nrv2_small_group_scales(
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
        seeds = slot_base + nrv2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
        b_lo[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds), sc_lo)
        b_hi[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), sc_hi)
        sfb_w[g] = sfb


# P1 (NRV1): one uint16 seed gives 16 weights (two B words, nrv1_fp4_words), so a
# row holds K/8 bytes and one 16-byte unit is K128 = one G128 scale group.  The
# windows are staged with stage_nrv2_seed_block_units(units = groups = k128,
# group_units = 1, row_limit = 128); a window covers 2 * chunks K64 slices.


def nrv1_max_ring(k128_tiles: int, chunks: int, slots: int) -> int:
    """Deepest A ring for P1: window w is first read at K64 slice
    2 * (w * chunks - max_shift) and is issued ring - 1 slices before that."""
    lowbit = min(k128_tiles & -k128_tiles, chunks)
    max_shift = chunks - lowbit
    return 2 * chunks * (slots - 1) - 2 * max_shift + 1


@cute.jit
def nrv1_b_fragments(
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
    """P1 form of nrv2_b_fragments (shifted rows allowed); rows >= row_limit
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
        shift = nrv2_unit_shift(b_row, k128_tiles, chunks)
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
        seeds = slot_base + nrv2_slot_offset(b_row, chunk, chunks) + half
        b_lo[g] = nrv1_fp4_word_sel(ld_shared_u16_zx(seeds), scale, odd, codebook)
        b_hi[g] = nrv1_fp4_word_sel(
            ld_shared_u16_zx(seeds + Int32(4)), scale, odd, codebook
        )
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# P1 FC2 G64 (Gemma 4 I 704): a row holds L = K/64 8-byte halves (K64 = 4 seeds =
# one G64 scale each), so rows start only 8-byte aligned.  The windows stay
# absolute and aligned (chunks x 16 bytes = 2 * chunks halves): row r starts at
# half (r * L) % (2 * chunks) of its first window.  A 16-byte chunk is copied when
# either half is inside the row (the other half may belong to a neighbor row).
# The scales of a window (up to 2 * chunks bytes) take up to three aligned words,
# so a slot keeps 16 scale bytes per row (NRV1_HALF_SCALE_ROW_BYTES).
NRV1_HALF_SCALE_ROW_BYTES = 16


def nrv1_half_slot_bytes(chunks: int) -> int:
    """One P1 FC2 G64 seed slot: 128 rows x chunks x 16 bytes, then 16 scale bytes per row."""
    return 128 * 16 * chunks + 128 * NRV1_HALF_SCALE_ROW_BYTES


def nrv1_half_max_ring(halves: int, chunks: int, slots: int) -> int:
    """Deepest A ring for P1 FC2 G64: window w is first read at K64 slice
    w * 2 * chunks - max_shift and is issued ring - 1 slices before that."""
    window = 2 * chunks
    max_shift = window - min(halves & -halves, window)
    return window * (slots - 1) - max_shift + 1


@cute.jit
def stage_nrv1_seed_block_halves(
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
            - nrv2_unit_shift(row, halves, 2 * chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(halves * Int32(2)) + Int64(
            half * Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (half >= Int32(-1)).to(Int32) * (half < halves).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(2 * chunks) - nrv2_unit_shift(tid, halves, 2 * chunks)
    first = cutlass.max(start, Int32(0))
    last = cutlass.min(start + Int32(2 * chunks), halves) - Int32(1)
    byte = (row_base + Int64(tid)) * Int64(halves) + Int64(first)
    # Bytes from the first aligned word to the last needed scale (at most 3 + 8).
    span = (byte & Int64(3)).to(Int32) + last - first + Int32(1)
    word = byte >> Int64(2)
    scale_base = (
        slot_base + Int32(128 * 16 * chunks) + tid * Int32(NRV1_HALF_SCALE_ROW_BYTES)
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
def nrv1_b_fragments_halves(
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
    """P1 B fragments for stage_nrv1_seed_block_halves.  K64 slice s of row r is
    absolute half a = s + shift(r): window a // (2 * chunks), chunk (a >> 1) % chunks,
    byte (a & 1) * 8; G64 scale group s."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    odd = Uint32(0) - (c & Int32(1)).to(Uint32)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        shift = nrv2_unit_shift(b_row, halves, 2 * chunks)
        a = k64_slice + shift
        window = a // Int32(2 * chunks)
        chunk = (a >> Int32(1)) % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first = cutlass.max(window * Int32(2 * chunks) - shift, Int32(0))
        scale_byte = ((b_row * halves + first) & Int32(3)) + (k64_slice - first)
        scale = ld_shared_u8(
            slot_base
            + Int32(128 * 16 * chunks)
            + b_row * Int32(NRV1_HALF_SCALE_ROW_BYTES)
            + scale_byte
        ).to(Uint32)
        seeds = (
            slot_base
            + nrv2_slot_offset(b_row, chunk, chunks)
            + (a & Int32(1)) * Int32(8)
            + (c >> Int32(1)) * Int32(2)
        )
        b_lo[g] = nrv1_fp4_word_sel(ld_shared_u16_zx(seeds), scale, odd, codebook)
        b_hi[g] = nrv1_fp4_word_sel(
            ld_shared_u16_zx(seeds + Int32(4)), scale, odd, codebook
        )
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


# P1 G32/G16 (P1_B32/B16): rows of `halves` 8-byte halves (K64 = 4 seeds = 4 K16
# blocks) in aligned windows of 2 * chunks halves, as stage_nrv1_seed_block_halves,
# for FC1 and FC2 (any K % 64 == 0).  A half holds 4 / g16 scale groups; a slot
# keeps, per row, the aligned scale words that cover the window's groups
# (nrv2_small_group_row_bytes with 2 * chunks K64 units).  Rows at or past
# row_limit are not copied and decode with a zero scale.


def nrv1_small_group_slot_bytes(chunks: int, group_size: int) -> int:
    """One P1 G32/G16 seed slot: 128 rows x chunks x 16 seed bytes, then the scales."""
    return 128 * 16 * chunks + 128 * nrv2_small_group_row_bytes(group_size, 2 * chunks)


@cute.jit
def stage_nrv1_seed_block_small_groups(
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
    """stage_nrv1_seed_block_halves for G = 16 * g16 (g16 1 or 2) and rows <
    row_limit, plus the aligned scale words of row tid that hold the window's
    groups.  (row_base * halves) % (2 * chunks) and (row_base * groups) % 4 must
    be 0 (row_base a multiple of 64)."""
    row_bytes = nrv2_small_group_row_bytes(16 * g16, 2 * chunks)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        # Row-relative half of the chunk's first 8 bytes (may be -1).
        half = (
            block * Int32(2 * chunks)
            + chunk * Int32(2)
            - nrv2_unit_shift(row, halves, 2 * chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(halves * Int32(2)) + Int64(
            half * Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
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
    start = block * Int32(2 * chunks) - nrv2_unit_shift(tid, halves, 2 * chunks)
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
def nrv1_b_fragments_small_groups(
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
    """P1 B fragments for stage_nrv1_seed_block_small_groups.  K64 slice s of row r
    is absolute half a = s + shift(r) (nrv1_b_fragments_halves); words c and c + 4
    (seeds c / 2 and c / 2 + 2 of the half) take the signs of their own groups,
    and SFB holds one byte per K16 block (nrv2_small_group_scales)."""
    row_bytes = nrv2_small_group_row_bytes(16 * g16, 2 * chunks)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    odd = Uint32(0) - (c & Int32(1)).to(Uint32)
    groups = halves * Int32(4 // g16)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        shift = nrv2_unit_shift(b_row, halves, 2 * chunks)
        a = k64_slice + shift
        window = a // Int32(2 * chunks)
        chunk = (a >> Int32(1)) % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first_half = cutlass.max(window * Int32(2 * chunks) - shift, Int32(0))
        offset = (b_row * groups + first_half * Int32(4 // g16)) & Int32(3)
        sc_lo, sc_hi, sfb = nrv2_small_group_scales(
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
            + nrv2_slot_offset(b_row, chunk, chunks)
            + (a & Int32(1)) * Int32(8)
            + (c >> Int32(1)) * Int32(2)
        )
        b_lo[g] = nrv1_fp4_word_sel(ld_shared_u16_zx(seeds), sc_lo, odd, codebook)
        b_hi[g] = nrv1_fp4_word_sel(
            ld_shared_u16_zx(seeds + Int32(4)), sc_hi, odd, codebook
        )
        sfb_w[g] = sfb


# P3 (NRV3): 12-bit seeds, 3 bytes (one 24-bit container) per 8 weights, so a row
# holds 3K/8 bytes: 24 per K64 slice (nrv_codec.P3.seed_bytes).  The seeds are
# staged in whole aligned memory windows of `chunks` x 16 bytes (tune C5, the
# phase-kernel form of the W4A16 tune C4): 48-byte K128 row pieces filled DRAM
# sectors only in part.  Windows are 64 bytes, or 32 bytes in the gated phase 1
# (its two halves leave no room for 64-byte slots of a deep enough ring).  Row r
# starts s = (24 L r) mod window bytes into its first window (L = K/64 slices per
# row; task row bases keep the grid: 128 * 24 L and the I-tail gate offset 24 L I
# with I % 64 == 0 are multiples of 64).  Block b of a task is window b of each of
# its rows (counted from the row's first window) and goes to slot b % slots: 128
# rows x chunks x 16 bytes (nrv2_slot_offset swizzle), then two aligned scale
# words per row that hold the scale groups of the slices the window touches.  A
# slice can span two windows; each 4-byte word a fragment load reads is in one.
NRV3_SLICE_BYTES = 24
# Largest shared layout of the P2 phases (gated phase 1: 4 A stages of M64 and two
# halves of two 64-byte-line slots), which runs two CTAs per SM.
NRV3_SHARED_LIMIT = 4 * 64 * 36 + 2 * 2 * nrv2_slot_bytes(4)


def nrv3_max_ring(k64_units: int, slots: int, chunks: int) -> int:
    """Deepest A ring for P3 windows of chunks x 16 bytes (0: no ring works).

    Row 0 (shift 0) reads each window last, so before slice k the first
    (24 k) // window windows are free for every row (nrv3_freed_windows).  When
    that count f grows (and at slice 0), the loop issues block f + slots - 1 into
    the slot of window f - 1.  The block joins the cp.async group of A slice
    k + ring - 1 and must land before the row with the largest shift first reads
    it, at slice (window * b - max_shift) // 24."""
    window = 16 * chunks
    row_bytes = NRV3_SLICE_BYTES * k64_units
    max_shift = window - min(row_bytes & -row_bytes, window)
    windows = (row_bytes + max_shift + window - 1) // window
    issued = {}
    for k in range(k64_units):
        freed = NRV3_SLICE_BYTES * k // window
        if k == 0 or freed > NRV3_SLICE_BYTES * (k - 1) // window:
            issued.setdefault(freed + slots - 1, k)
    ring = k64_units + 1
    for block in range(slots - 1, windows):
        if block not in issued:
            return 0
        first_read = max(window * block - max_shift, 0) // NRV3_SLICE_BYTES
        ring = min(ring, first_read - issued[block] + 1)
    return ring


def nrv3_pipeline(
    k64_units: int, gated: bool, stage_bytes: int, stages: int, slots: int
):
    """(window chunks, seed slots, A stages, ring bound) of a P3 phase kernel.

    Takes the P2 slot count plus one when the layout fits NRV3_SHARED_LIMIT, else
    the P2 count; the A stages drop to the ring bound."""
    chunks = 2 if gated else 4
    halves = 2 if gated else 1
    for n in (slots + 1, slots):
        ring = nrv3_max_ring(k64_units, n, chunks)
        n_stages = min(stages, ring)
        if n_stages >= 2 and (
            n_stages * stage_bytes + halves * n * nrv2_slot_bytes(chunks)
            <= NRV3_SHARED_LIMIT
        ):
            return chunks, n, n_stages, ring
    raise ValueError(f"no P3 staged layout for K = 64 * {k64_units} (gated={gated})")


@cute.jit
def nrv3_row_shift(row: Int32, units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Bytes by which P3 row `row` of a task starts after a window boundary."""
    return (row * units * Int32(NRV3_SLICE_BYTES)) & Int32(16 * chunks - 1)


@cute.jit
def nrv3_window_count(units: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Number of windows that cover a P3 row of `units` K64 slices for every shift."""
    row_bytes = units * Int32(NRV3_SLICE_BYTES)
    lowbit = cutlass.min(row_bytes & (Int32(0) - row_bytes), Int32(16 * chunks))
    return (row_bytes + Int32(32 * chunks - 1) - lowbit) // Int32(16 * chunks)


@cute.jit
def nrv3_freed_windows(k64_slice: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Windows that every row has read to the end before slice k64_slice (row 0
    has shift 0 and reads each window last)."""
    return (k64_slice * Int32(NRV3_SLICE_BYTES)) // Int32(16 * chunks)


@cute.jit
def nrv3_seed_addr(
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
        + nrv2_slot_offset(row, (byte >> Int32(4)) & Int32(chunks - 1), chunks)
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
def stage_nrv3_seed_window(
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
    row_bytes = units * Int32(NRV3_SLICE_BYTES)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        # Row-relative byte of the chunk (a multiple of 8; may be negative).
        byte = (
            block * Int32(16 * chunks)
            + chunk * Int32(16)
            - nrv3_row_shift(row, units, chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(units * Int32(6)) + Int64(
            byte >> Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (byte > Int32(-16)).to(Int32)
            * (byte < row_bytes).to(Int32)
            * (row < row_limit).to(Int32),
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(16 * chunks) - nrv3_row_shift(tid, units, chunks)
    first_byte = cutlass.max(start, Int32(0))
    last_byte = cutlass.min(start + Int32(16 * chunks), row_bytes) - Int32(1)
    first = first_byte // Int32(NRV3_SLICE_BYTES * group_units)
    needed = last_byte // Int32(NRV3_SLICE_BYTES * group_units) - first + Int32(1)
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
def nrv3_b_fragments(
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
    """P3 B fragments for stage_nrv3_seed_window; rows >= row_limit decode with a
    zero scale.  B word w of a slice is nrv3_fp4_word(container w), the 24 bits at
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
        row_shift = nrv3_row_shift(b_row, units, chunks)
        start = row_shift + k64_slice * Int32(NRV3_SLICE_BYTES)
        window = start // Int32(16 * chunks)
        first = cutlass.max(window * Int32(16 * chunks) - row_shift, Int32(0)) // Int32(
            NRV3_SLICE_BYTES * group_units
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
        b_lo[g] = nrv3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + hi_byte, chunks
                    )
                ),
                shift,
            ),
            scale,
        )
        b_hi[g] = nrv3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    nrv3_seed_addr(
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
# of slice k from the window that holds the slice's first byte (as nrv3_b_fragments)
# and decodes one sign per B word and one SFB byte per K16 block
# (nrv2_small_group_scales).  The seed ring and its bounds do not change.


def nrv3_small_group_row_bytes(group_size: int, chunks: int) -> int:
    """Scale bytes per row in a P3 slot for G16/G32: the aligned words that hold
    the groups of the slices a window of chunks x 16 bytes touches, rounded up to
    8 bytes.  Window starts are 8-byte steps of the 24-byte slice grid; a row's
    groups start at byte offset 0 (G16) or 0/2 (G32) of an aligned word."""
    if group_size not in (16, 32):
        raise ValueError("small NRV scale groups are G16 and G32")
    window = 16 * chunks
    slices = max((x + window - 1) // NRV3_SLICE_BYTES + 1 for x in (0, 8, 16))
    groups = slices * (4 // (group_size // 16))
    max_offset = 0 if group_size == 16 else 2
    words = (max_offset + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def nrv3_small_group_slot_bytes(chunks: int, group_size: int) -> int:
    """One P3 seed slot for G16/G32: 128 rows x chunks x 16 seed bytes, then the scales."""
    return 128 * 16 * chunks + 128 * nrv3_small_group_row_bytes(group_size, chunks)


def nrv3_small_group_pipeline(
    k64_units: int,
    gated: bool,
    stage_bytes: int,
    stages: int,
    slots: int,
    group_size: int,
):
    """nrv3_pipeline for G16/G32 slots (nrv3_small_group_slot_bytes): (window
    chunks, seed slots, A stages, ring bound).  Of the P2 slot count plus one and
    the P2 count, takes the layout with the most A stages (ring bound and shared
    limit), then the most slots."""
    chunks = 2 if gated else 4
    halves = 2 if gated else 1
    slot = nrv3_small_group_slot_bytes(chunks, group_size)
    best = None
    for n in (slots + 1, slots):
        ring = nrv3_max_ring(k64_units, n, chunks)
        n_stages = min(stages, ring)
        while (
            n_stages > 2
            and n_stages * stage_bytes + halves * n * slot > NRV3_SHARED_LIMIT
        ):
            n_stages -= 1
        if (
            n_stages < 2
            or n_stages * stage_bytes + halves * n * slot > NRV3_SHARED_LIMIT
        ):
            continue
        if best is None or n_stages > best[2]:
            best = (chunks, n, n_stages, ring)
    if best is None:
        raise ValueError(f"no P3 G{group_size} staged layout for K = 64 * {k64_units}")
    return best


@cute.jit
def stage_nrv3_seed_window_small_groups(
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
    """stage_nrv3_seed_window for G = 16 * g16 (g16 1 or 2): the same seed chunks,
    and the aligned scale words of row tid that hold the groups of the slices the
    window touches.  A row has 4 * units / g16 groups; (row_base * groups) % 4 must
    be 0 (row_base % 128 == 0, or the I-tail gate offset I with I % 64 == 0)."""
    row_bytes = units * Int32(NRV3_SLICE_BYTES)
    scale_row = nrv3_small_group_row_bytes(16 * g16, chunks)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        byte = (
            block * Int32(16 * chunks)
            + chunk * Int32(16)
            - nrv3_row_shift(row, units, chunks)
        )
        src_word = (row_base + Int64(row)) * Int64(units * Int32(6)) + Int64(
            byte >> Int32(2)
        )
        cp_async4_shared_global_pred(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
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
    start = block * Int32(16 * chunks) - nrv3_row_shift(tid, units, chunks)
    first_byte = cutlass.max(start, Int32(0))
    last_byte = cutlass.min(start + Int32(16 * chunks), row_bytes) - Int32(1)
    first = (first_byte // Int32(NRV3_SLICE_BYTES)) * Int32(4 // g16)
    last = (last_byte // Int32(NRV3_SLICE_BYTES)) * Int32(4 // g16) + Int32(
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
def nrv3_b_fragments_small_groups(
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
    """nrv3_b_fragments for stage_nrv3_seed_window_small_groups (G16/G32): word c
    (K16 block c / 2) and word c + 4 (block 2 + c / 2) take the signs of their own
    groups; SFB holds one byte per K16 block."""
    scale_row = nrv3_small_group_row_bytes(16 * g16, chunks)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    lo_byte = ((c * Int32(3)) >> Int32(2)) << Int32(2)
    hi_byte = (Int32(1) + (c >> Int32(1))) << Int32(2)
    shift = ((c * Int32(24)) & Int32(31)).to(Uint32)
    groups = units * Int32(4 // g16)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        row_shift = nrv3_row_shift(b_row, units, chunks)
        start = row_shift + k64_slice * Int32(NRV3_SLICE_BYTES)
        window = start // Int32(16 * chunks)
        first_slice = cutlass.max(
            window * Int32(16 * chunks) - row_shift, Int32(0)
        ) // Int32(NRV3_SLICE_BYTES)
        offset = (b_row * groups + first_slice * Int32(4 // g16)) & Int32(3)
        sc_lo, sc_hi, sfb = nrv2_small_group_scales(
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
        b_lo[g] = nrv3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, start + hi_byte, chunks
                    )
                ),
                shift,
            ),
            sc_lo,
        )
        b_hi[g] = nrv3_fp4_word(
            _funnel_shift_r(
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + lo_byte, chunks
                    )
                ),
                ld_shared_u32(
                    nrv3_seed_addr(
                        slots_base, slots, slot_bytes, b_row, group1 + hi_byte, chunks
                    )
                ),
                shift,
            ),
            sc_hi,
        )
        sfb_w[g] = sfb


class Nvfp4MaterializedPhase1Kernel:
    """Compute one M64 chunk of each published FC1 source tile per task."""

    tile_m = 64
    source_tile_m = 128
    tile_n = 128
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2
    nrv_w2s = False  # W2-s A4 prefill scales (set_nrv_w2s)

    # Per-stage shared geometry.  Each stage holds one K64 FP4 slice:
    # - A payload: M64 rows x 32 packed bytes, row-major (stage = k64 slice).
    # - A scale: M64 packed K64 scale words (4 E4M3 bytes per row), gathered
    #   from the published F8_128x4-swizzled SFA plane.
    # - Gate and up B payloads: N128 weight rows x 32 packed bytes each.
    # - Gate and up SFB: N128 packed K64 scale words each.
    a_payload_bytes = tile_m * 32
    a_scale_bytes = tile_m * 4
    b_payload_bytes = tile_n * 32
    sfb_bytes = tile_n * 4

    a_offset = 0
    sfa_offset = a_offset + a_payload_bytes
    gate_b_offset = sfa_offset + a_scale_bytes
    up_b_offset = gate_b_offset + b_payload_bytes
    gate_sfb_offset = up_b_offset + b_payload_bytes
    up_sfb_offset = gate_sfb_offset + sfb_bytes
    stage_bytes = up_sfb_offset + sfb_bytes
    pipeline_bytes = stages * stage_bytes

    # The post-MMA activation tile reuses the pipeline union after all
    # asynchronous copies have drained (identical to the w4a8 phase 1).
    epilogue_bytes = tile_m * tile_n * 2
    shared_bytes = max(pipeline_bytes, epilogue_bytes)
    shared_words = (shared_bytes + 3) // 4

    def __init__(
        self,
        *,
        fast_math: bool = False,
        source_tile_m: int = 128,
        activation: str = "silu",
        nrv2: bool = False,
        _compute_tile_m: int = 64,
        swiglu_limit: float | None = None,
    ):
        if _compute_tile_m not in (64, 128):
            raise ValueError("Private compute M must be 64 or 128")
        if _compute_tile_m == 128:
            if source_tile_m != 128 or activation != "relu2":
                raise ValueError(
                    "Private M128 requires source M128 and ordered ReLU2 execution"
                )
            self.tile_m = 128
            self.a_payload_bytes = self.tile_m * 32
            self.a_scale_bytes = self.tile_m * 4
            self.b_payload_bytes = self.tile_n * 32
            self.sfb_bytes = self.tile_n * 4
            self.a_offset = 0
            self.sfa_offset = self.a_offset + self.a_payload_bytes
            self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
            self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
            self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
            self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
            self.stage_bytes = self.up_sfb_offset + self.sfb_bytes
            self.pipeline_bytes = self.stages * self.stage_bytes
            self.epilogue_bytes = self.tile_m * self.tile_n * 2
            self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
            self.shared_words = (self.shared_bytes + 3) // 4
        if source_tile_m not in (64, 128):
            raise ValueError(
                f"materialized phase 1 source_tile_m must be 64 or 128, got {source_tile_m}"
            )
        if activation not in {"silu", GELU_TANH, "relu2"}:
            raise ValueError(
                "materialized NVFP4 phase 1 requires silu, gelu_tanh, or relu2, "
                f"got {activation!r}"
            )
        self.activation = activation
        self.is_gated = activation in {"silu", GELU_TANH}
        self.nrv2 = bool(nrv2)
        self.nrv1 = False  # P1 seeds (set_nrv1); compile-time
        self.p1_codebook = "dual32"  # P1 seed codebook (set_nrv1)
        self.nrv3 = False  # P3 seeds (set_nrv3); compile-time
        self.nrv3_chunks = 0  # P3 window bytes / 16 (set_nrv3)
        self.nrv2_small_g16 = 0  # P2 G32/G16: G / 16 (set_nrv2_small_groups)
        self.nrv3_small_g16 = 0  # P3 G32/G16: G / 16 (set_nrv3_small_groups)
        self.nrv1_small_g16 = 0  # P1 G32/G16: G / 16 (set_nrv1_small_groups)
        self.fast_math = bool(fast_math)
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        if self.nrv2:
            # A ring of K64 stages and two seed slots per weight half (128-byte
            # row lines for ReLU2, 64-byte for the gated halves); the epilogue
            # tile still aliases the region.  Two CTAs per SM must fit in 100 KB.
            halves = 2 if self.is_gated else 1
            self.nrv2_chunks, self.nrv2_slots, self.stages = _nrv2_pipeline(
                self.is_gated, self.tile_m, phase=1
            )
            self.a_offset = 0
            self.sfa_offset = self.a_payload_bytes
            self.stage_bytes = self.sfa_offset + self.a_scale_bytes
            self.nrv2_slot_bytes = nrv2_slot_bytes(self.nrv2_chunks)
            # A seed block joins the cp.async group of the A slice issued with it,
            # ring - 1 slices ahead; it must land before its first slice, so
            # ring - 1 <= chunks * (slots - 1).
            # Rows start up to chunks - 2 units after a window boundary (odd K128),
            # so window w is first read at slice w * chunks - (chunks - 2).  The
            # gated phase 1 (2 slots) requires an even K128 count (host check).
            self.set_nrv2_k_parity(odd=False)
            self.nrv2_i_tail = False
            self.nrv2_intermediate = 0
            self.up_b_offset = self.stages * self.stage_bytes
            self.gate_b_offset = (
                self.up_b_offset + self.nrv2_slots * self.nrv2_slot_bytes
            )
            self.pipeline_bytes = (
                self.up_b_offset + halves * self.nrv2_slots * self.nrv2_slot_bytes
            )
            self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
            self.shared_words = (self.shared_bytes + 3) // 4

    def set_nrv2_i_tail(self, intermediate: int):
        """Compile for a gated I with I % 128 == 64 (Gemma 4 I 704): the gate rows
        start I rows after the up rows, and rows past I in the last FC1 tile get
        zero scales (compile-time I)."""
        self._check_layout_open()
        if not (self.nrv2 and self.is_gated) or int(intermediate) % 128 != 64:
            raise ValueError("the NRV2 I tail needs gated NRV2 and I % 128 == 64")
        self.nrv2_i_tail = True
        self.nrv2_intermediate = int(intermediate)

    def set_nrv1(self, codebook: str = "dual32"):
        """Compile for P1 (NRV1) seeds: uint16 [E, N, K/16], one seed per 16 weights,
        seed codebook dual32, lcg64 or knuth64 (b12x._lib.nrv_codec.P1_CODEBOOKS).
        Call right after construction, then set_nrv2_k_parity(odd=..., k128_tiles=K/128)."""
        self._check_layout_open()
        if not self.nrv2:
            raise ValueError("P1 (NRV1) seeds require the NRV2 phase pipeline")
        self.nrv1 = True
        self.p1_codebook = codebook

    def set_nrv3(self, k64_units: int):
        """Compile for P3 (NRV3) seeds: int32 [E, N, 3K/32], 24 bytes per row and
        K64, staged in aligned memory windows (stage_nrv3_seed_window), K = 64 *
        k64_units.  Call right after construction; set_nrv2_k_parity is not needed
        (the row shifts come from K).  nrv3_pipeline picks the window size, the
        slot count, and the A stages (capped by the ring bound)."""
        self._check_layout_open()
        if not self.nrv2 or self.nrv1:
            raise ValueError(
                "P3 (NRV3) seeds require the NRV2 phase pipeline without P1"
            )
        self.nrv3 = True
        self.nrv2_k_odd = False
        self.nrv3_chunks, self.nrv2_slots, self.stages, self.nrv2_max_ring = (
            nrv3_pipeline(
                int(k64_units),
                self.is_gated,
                self.stage_bytes,
                self.stages,
                self.nrv2_slots,
            )
        )
        self.nrv2_slot_bytes = nrv2_slot_bytes(self.nrv3_chunks)
        halves = 2 if self.is_gated else 1
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.nrv2_slots * self.nrv2_slot_bytes
        self.pipeline_bytes = (
            self.up_b_offset + halves * self.nrv2_slots * self.nrv2_slot_bytes
        )
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_nrv3_small_groups(self, group_size: int, k64_units: int):
        """Compile for P3 G32/G16 scales (P3_B32/B16) and K = 64 * k64_units: the
        P3 windows also stage the scale words of the slices they touch
        (stage_nrv3_seed_window_small_groups), and the fragments decode one sign per
        word and one SFB byte per K16 block.  Call after set_nrv3 (and
        set_nrv2_i_tail); the slots and A stages are chosen again for the larger
        slot (nrv3_small_group_pipeline from the P2 base layout)."""
        self._check_layout_open()
        if not self.nrv3 or int(group_size) not in (16, 32):
            raise ValueError("P3 G32/G16 scales need set_nrv3 and G 16 or 32")
        self.nrv3_small_g16 = int(group_size) // 16
        _, slots, stages = _nrv2_pipeline(self.is_gated, self.tile_m, phase=1)
        self.nrv3_chunks, self.nrv2_slots, self.stages, self.nrv2_max_ring = (
            nrv3_small_group_pipeline(
                int(k64_units),
                self.is_gated,
                self.stage_bytes,
                stages,
                slots,
                int(group_size),
            )
        )
        self.nrv2_slot_bytes = nrv3_small_group_slot_bytes(
            self.nrv3_chunks, int(group_size)
        )
        halves = 2 if self.is_gated else 1
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.nrv2_slots * self.nrv2_slot_bytes
        self.pipeline_bytes = (
            self.up_b_offset + halves * self.nrv2_slots * self.nrv2_slot_bytes
        )
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_nrv2_small_groups(self, group_size: int):
        """Compile for P2 G32/G16 scales (P2_B32/B16): stage the window's scale
        words per row (nrv2_small_group_slot_bytes) and decode one sign per word
        and one SFB byte per K16 block (nrv2_b_fragments_small_groups).  Call after
        set_nrv2_k_parity (and set_nrv2_i_tail).  A stages drop until the layout
        fits NRV3_SHARED_LIMIT (the largest P2 phase layout)."""
        self._check_layout_open()
        if not self.nrv2 or self.nrv1 or self.nrv3 or int(group_size) not in (16, 32):
            raise ValueError("G32/G16 scales need the P2 phase pipeline and G 16 or 32")
        self.nrv2_small_g16 = int(group_size) // 16
        self.nrv2_slot_bytes = nrv2_small_group_slot_bytes(
            self.nrv2_chunks, int(group_size)
        )
        halves = 2 if self.is_gated else 1
        seed_bytes = halves * self.nrv2_slots * self.nrv2_slot_bytes
        while (
            self.stages > 2
            and self.stages * self.stage_bytes + seed_bytes > NRV3_SHARED_LIMIT
        ):
            self.stages -= 1
        if self.stages * self.stage_bytes + seed_bytes > NRV3_SHARED_LIMIT:
            raise ValueError(
                "no P2 G32/G16 phase-1 layout fits the shared memory limit"
            )
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.nrv2_slots * self.nrv2_slot_bytes
        self.pipeline_bytes = self.up_b_offset + seed_bytes
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_nrv1_small_groups(self, group_size: int, k64_units: int):
        """Compile for P1 G32/G16 scales (P1_B32/B16), K = 64 * k64_units: rows of
        K64 halves with the window's scale words per row
        (stage_nrv1_seed_block_small_groups, nrv1_b_fragments_small_groups).  Call
        after set_nrv1, set_nrv2_k_parity and set_nrv2_i_tail.  A stages drop
        until the layout fits NRV3_SHARED_LIMIT."""
        self._check_layout_open()
        if not self.nrv1 or self.nrv3 or int(group_size) not in (16, 32):
            raise ValueError(
                "P1 G32/G16 scales need the P1 phase pipeline and G 16 or 32"
            )
        self.nrv1_small_g16 = int(group_size) // 16
        if self.is_gated:
            # Two weight halves of 64-byte slots with P1 small-group scales (up to
            # 4 KB per slot) do not fit beside two A stages (GB10 gate: E512/I640 and
            # Gemma 4 at N 512); 32-byte windows in three slots do.
            self.nrv2_chunks, self.nrv2_slots = 2, 3
        self.nrv2_slot_bytes = nrv1_small_group_slot_bytes(
            self.nrv2_chunks, int(group_size)
        )
        self.nrv2_max_ring = nrv1_half_max_ring(
            int(k64_units), self.nrv2_chunks, self.nrv2_slots
        )
        self.stages = min(self.stages, self.nrv2_max_ring)
        halves = 2 if self.is_gated else 1
        seed_bytes = halves * self.nrv2_slots * self.nrv2_slot_bytes
        while (
            self.stages > 2
            and self.stages * self.stage_bytes + seed_bytes > NRV3_SHARED_LIMIT
        ):
            self.stages -= 1
        if self.stages * self.stage_bytes + seed_bytes > NRV3_SHARED_LIMIT:
            raise ValueError(
                "no P1 G32/G16 phase-1 layout fits the shared memory limit"
            )
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.nrv2_slots * self.nrv2_slot_bytes
        self.pipeline_bytes = self.up_b_offset + seed_bytes
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def _check_layout_open(self):
        # set_nrv_w2s places the W2-s table after the final layout; a later
        # layout setter would recompute shared_bytes without it.
        if getattr(self, "_w2s_layout_final", False):
            raise RuntimeError("call set_nrv_w2s after every other NRV setter")

    def set_nrv_w2s(self):
        """Compile the W2-s block scales (nrv_w2s_sfb) with G = alpha[E + e]. Call after
        every other NRV setter: the table goes after the final shared layout."""
        self._check_layout_open()  # a second call would add a second table
        if not self.nrv2:
            raise ValueError("W2-s needs the NRV phase pipeline")
        self.nrv_w2s = True
        self.w2s_table_offset = (self.shared_bytes + 15) // 16 * 16
        self.shared_bytes = self.w2s_table_offset + W2S_TABLE_BYTES
        self.shared_words = (self.shared_bytes + 3) // 4
        self._w2s_layout_final = True

    def set_nrv2_k_parity(self, *, odd: bool, k128_tiles: int | None = None):
        """Compile for an odd K128 count (rows start between 64-byte windows).  Set
        by the planner from K before compilation; the gated kernel needs even K.
        P1 also needs k128_tiles (its rows shift unless K128 % chunks == 0)."""
        self._check_layout_open()
        if self.nrv3:
            return  # P3 row shifts come from K (set_nrv3)
        if odd and self.is_gated:
            raise ValueError("Gated NRV2 phase 1 requires an even K128 count")
        self.nrv2_k_odd = bool(odd)
        if self.nrv1:
            if k128_tiles is None:
                raise ValueError("P1 (NRV1) set_nrv2_k_parity needs k128_tiles")
            self.nrv2_max_ring = nrv1_max_ring(
                int(k128_tiles), self.nrv2_chunks, self.nrv2_slots
            )
            assert self.stages <= self.nrv2_max_ring
            return
        # A shifted row reads window w from slice w * chunks - (chunks - 2) on.
        shift_slack = self.nrv2_chunks - 2 if odd else 0
        self.nrv2_max_ring = self.nrv2_chunks * (self.nrv2_slots - 1) - shift_slack + 1
        assert self.stages <= self.nrv2_max_ring

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        w13_n128_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            scale_storage,
            cute.recast_tensor(w13_b, cutlass.Uint32),
            sfb_w13,
            intermediate_u32,
            token_map,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            alpha,
            global_scale,
            input_k128_tiles,
            intermediate_tiles,
            w13_n128_tiles,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.jit
    def _stage_slice(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        w13_n128_tiles: Int32,
        a_rows: Int32,
        ring: cutlass.Constexpr[int],
        ring_rows: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.nrv2):
            # NRV2: an A ring of `ring` K64 stages of ring_rows rows (payload, then scales).
            stage_base = smem_base + (k64_slice % Int32(ring)) * Int32(ring_rows * 36)
            a_base = stage_base
            sfa_base = stage_base + Int32(ring_rows * 32)
        else:
            stage = k64_slice & Int32(1)
            stage_base = smem_base + stage * Int32(self.stage_bytes)
            a_base = stage_base + Int32(self.a_offset)
            sfa_base = stage_base + Int32(self.sfa_offset)
        gate_b_base = stage_base + Int32(self.gate_b_offset)
        up_b_base = stage_base + Int32(self.up_b_offset)
        gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
        up_sfb_base = stage_base + Int32(self.up_sfb_offset)

        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_token = input_k128_tiles * Int32(16)

        # A payload: 64 rows x two 16-byte vectors per K64 slice.  Every row
        # within the tile (including tail rows past valid_rows) is read; the
        # front-end zero-pads the tile's physical rows through the 128-row
        # atom, so out-of-range reads stay in-bounds.  No output is published
        # for tail rows.  Pool-scaled physical-row offsets stay Int64.
        for i in cutlass.range_constexpr(
            (self.tile_m * 2 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < a_rows * Int32(2):
                row = idx >> Int32(1)
                vec = idx & Int32(1)
                src_word = (
                    Int64(physical_row_base + row) * Int64(words_per_token)
                    + Int64(k64_slice * Int32(8))
                    + Int64(vec * Int32(4))
                )
                cp_async4_shared_global(
                    a_base + row * Int32(32) + (vec << Int32(4)),
                    get_ptr_as_int64(packed_a_u32, src_word),
                )

        # One packed K64 scale word per activation row, gathered from the
        # published expert-major F8_128x4-swizzled SFA plane (the front-end's
        # scale_storage writes, indexed by physical row).
        if tid < a_rows:
            phys_row = physical_row_base + tid
            sf_atom = phys_row >> Int32(7)
            sf_row = phys_row & Int32(127)
            sf_src = (
                Int64(sf_atom) * Int64(input_k128_tiles * Int32(2)) * Int64(512)
                + Int64(k64_slice * Int32(512))
                + Int64((sf_row % Int32(32)) * Int32(16))
                + Int64((sf_row >> Int32(5)) * Int32(4))
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(scale_storage, sf_src),
            )

        if cutlass.const_expr(self.nrv2):
            pass  # seeds arrive in row blocks (_stage_nrv2_block)
        else:
            # B payload: the published w13 payload is plain row-major
            # [E][w1_n][K/2 bytes]; the gated activation packs [up, gate] across
            # N, so the up half of output tile t is expert rows
            # [128t, 128t+128) and the gate half rows [128(t + intermediate_tiles),
            # +128).  Pool-scaled weight-row offsets stay Int64.
            expert_row_base = Int64(expert_idx) * Int64(w13_n128_tiles) * Int64(128)
            up_row_base = expert_row_base + Int64(output_tile) * Int64(self.tile_n)
            gate_row_base = expert_row_base + Int64(
                output_tile + intermediate_tiles
            ) * Int64(self.tile_n)
            w13_row_words = input_k128_tiles * Int32(16)
            for half in cutlass.range_constexpr(2 if self.is_gated else 1):
                if cutlass.const_expr(half == 0):
                    b_base = up_b_base
                    row_base = up_row_base
                else:
                    b_base = gate_b_base
                    row_base = gate_row_base
                for i in cutlass.range_constexpr(
                    (self.tile_n * 2 + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    idx = tid + Int32(i * self.threads_per_cta)
                    if idx < Int32(self.tile_n * 2):
                        row = idx >> Int32(1)
                        vec = idx & Int32(1)
                        # row_base is a weight-row index; scale it into words
                        # before combining with the intra-row word offsets.
                        src_word = (
                            row_base * Int64(w13_row_words)
                            + Int64(row) * Int64(w13_row_words)
                            + Int64(k64_slice * Int32(8))
                            + Int64(vec * Int32(4))
                        )
                        cp_async4_shared_global(
                            b_base + row * Int32(32) + (vec << Int32(4)),
                            get_ptr_as_int64(w13_b_u32, src_word),
                        )

            # One packed K64 scale word per weight row, gathered from the
            # published F8_128x4-swizzled sfb_w13 plane (one padded plane per
            # expert, byte offsets; the expert stride is the padded plane size).
            sfb_atom_bytes = Int64(input_k128_tiles * Int32(2)) * Int64(512)
            # Publisher planes are compact: one padded 128-row atom contributes
            # k4*512 bytes, and each expert holds w13_n128_tiles atoms.
            sfb_expert_stride = Int64(w13_n128_tiles) * sfb_atom_bytes
            for half in cutlass.range_constexpr(2 if self.is_gated else 1):
                if cutlass.const_expr(half == 0):
                    sfb_base = up_sfb_base
                    n_local = output_tile * Int32(self.tile_n) + tid
                else:
                    sfb_base = gate_sfb_base
                    n_local = (output_tile + intermediate_tiles) * Int32(
                        self.tile_n
                    ) + tid
                if tid < Int32(self.tile_n):
                    sf_src = (
                        Int64(expert_idx) * sfb_expert_stride
                        + Int64(n_local >> Int32(7)) * sfb_atom_bytes
                        + Int64(k64_slice * Int32(512))
                        + Int64(((n_local & Int32(127)) % Int32(32)) * Int32(16))
                        + Int64(((n_local & Int32(127)) >> Int32(5)) * Int32(4))
                    )
                    cp_async_u32_shared_global(
                        sfb_base + (tid << Int32(2)),
                        get_ptr_as_int64(sfb_w13, sf_src),
                    )

    @cute.jit
    def _stage_nrv2_block(
        self,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        block: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        w13_n128_tiles: Int32,
    ):
        row_base = (
            Int64(expert_idx) * Int64(w13_n128_tiles) + Int64(output_tile)
        ) * Int64(128)
        slot = (block % Int32(self.nrv2_slots)) * Int32(self.nrv2_slot_bytes)
        if cutlass.const_expr(self.nrv3_small_g16 > 0):
            # P3 G32/G16: the P3 windows plus the scale words of their slices.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.nrv2_i_tail):
                row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.nrv2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_nrv3_seed_window_small_groups(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    self.nrv3_small_g16,
                    row_limit,
                    block,
                    self.nrv3_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.nrv3):
            # P3: aligned memory windows of K/64 slices (24 bytes each), G128
            # scales.  I tail as P1: gate rows start I rows after the up rows.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.nrv2_i_tail):
                row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.nrv2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_nrv3_seed_window(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    input_k128_tiles,
                    2,
                    row_limit,
                    block,
                    self.nrv3_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.nrv1_small_g16 > 0):
            # P1 G32/G16: rows of K/64 halves plus the window's scale words; I tail
            # as below (gate rows start I rows after the up rows).
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.nrv2_i_tail):
                row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.nrv2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_nrv1_seed_block_small_groups(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    self.nrv1_small_g16,
                    row_limit,
                    block,
                    self.nrv2_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.nrv1):
            # P1: units = scale groups = K128 tiles per row (K/8 bytes per row).
            # I tail: gate rows start I rows after the up rows; rows at or past I
            # stay unread (zero scale).  Otherwise all 128 rows, gate at 128 * tiles.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.nrv2_i_tail):
                row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.nrv2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_nrv2_seed_block_units(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles,
                    input_k128_tiles,
                    1,
                    row_limit,
                    block,
                    self.nrv2_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.nrv2_small_g16 > 0):
            # P2 G32/G16: seeds as the units staging, plus the window's scale words.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.nrv2_i_tail):
                row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.nrv2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_nrv2_seed_block_small_groups(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    self.nrv2_small_g16,
                    row_limit,
                    block,
                    self.nrv2_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.nrv2_i_tail):
            # Up rows [128t, 128t + 128) and gate rows I + [128t, 128t + 128) of
            # the [up, gate] planes; rows at or past I stay unread (zero scale).
            row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
            for half_idx in cutlass.range_constexpr(2):
                stage_nrv2_seed_block_units(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx * self.nrv2_intermediate),
                    input_k128_tiles * Int32(2),
                    input_k128_tiles,
                    2,
                    row_limit,
                    block,
                    self.nrv2_chunks,
                    tid,
                )
            return
        stage_nrv2_seed_block(
            w13_b_u32,
            sfb_w13,
            smem_base + Int32(self.up_b_offset) + slot,
            row_base,
            input_k128_tiles,
            block,
            self.nrv2_chunks,
            tid,
            self.nrv2_k_odd,
        )
        if cutlass.const_expr(self.is_gated):
            # Gated w13 keeps [up, gate] across N: the gate rows of output
            # tile t start intermediate_tiles 128-row tiles after its up rows.
            stage_nrv2_seed_block(
                w13_b_u32,
                sfb_w13,
                smem_base + Int32(self.gate_b_offset) + slot,
                row_base + Int64(intermediate_tiles) * Int64(128),
                input_k128_tiles,
                block,
                self.nrv2_chunks,
                tid,
                self.nrv2_k_odd,
            )

    @cute.jit
    def _activated_value(
        self,
        gate: cutlass.Float32,
        up: cutlass.Float32,
        alpha_value: cutlass.Float32,
    ) -> cutlass.Float32:
        if cutlass.const_expr(self.activation == "relu2"):
            value = alpha_value * up
            value = cutlass.max(value, cutlass.Float32(0.0))
            return value * value
        else:
            gate = alpha_value * gate
            up = alpha_value * up
            if cutlass.const_expr(self.has_swiglu_limit):
                limit = cutlass.Float32(self.swiglu_limit)
                neg_limit = cutlass.Float32(-self.swiglu_limit)
                if gate > limit:
                    gate = limit
                if up > limit:
                    up = limit
                if up < neg_limit:
                    up = neg_limit
            sigmoid_arg = gate
            if cutlass.const_expr(self.activation == GELU_TANH):
                sigmoid_arg = cutlass.Float32(GELU_TANH_SIGMOID_SCALE) * (
                    gate + cutlass.Float32(GELU_TANH_CUBIC) * gate * gate * gate
                )
            sigmoid = cute.arch.rcp_approx(
                cutlass.Float32(1.0)
                + cute.math.exp(-sigmoid_arg, fastmath=self.fast_math)
            )
            return gate * sigmoid * up

    @cute.jit
    def _mma_block(
        self,
        blk: cutlass.Constexpr[int],
        a_base: Int32,
        sfa_base: Int32,
        lane: Int32,
        c: Int32,
        gate_acc,
        up_acc,
        gate_b_lo,
        gate_b_hi,
        up_b_lo,
        up_b_hi,
        gate_sfb_w,
        up_sfb_w,
    ):
        """MMA of one M16 block against the warp's four n8 groups (loop body of the K sweep)."""
        a_frag = cute.make_rmem_tensor((4,), Uint32)
        for r in cutlass.range_constexpr(4):
            a_row = (
                Int32(16) * Int32(blk) + (lane >> Int32(2)) + Int32(8) * (r & Int32(1))
            )
            a_frag[r] = ld_shared_u32(
                a_base + a_row * Int32(32) + Int32(4) * c + Int32(16) * (r >> Int32(1))
            )
        # The SFA word of lane 4q+c covers SF_A row q + 8*(c&1):
        # rows 0..7 ride lanes with c in {0, 2} and rows 8..15 ride
        # lanes with c in {1, 3}; the c in {2, 3} lanes re-read the
        # c in {0, 1} words (clamped to a live row) which the
        # hardware ignores for this atom.
        sf_row = (
            Int32(16) * Int32(blk) + (lane >> Int32(2)) + Int32(8) * (lane & Int32(1))
        )
        sfa_w = ld_shared_u32(sfa_base + (sf_row << Int32(2)))

        for g in cutlass.range_constexpr(4):
            if cutlass.const_expr(self.is_gated):
                gate_fragment = gate_acc[blk][g]
                g0, g1, g2, g3 = nvfp4_mma_m16n8k64_f32_e2m1(
                    gate_fragment[0],
                    gate_fragment[1],
                    gate_fragment[2],
                    gate_fragment[3],
                    a_frag[0],
                    a_frag[1],
                    a_frag[2],
                    a_frag[3],
                    gate_b_lo[g],
                    gate_b_hi[g],
                    sfa_w,
                    gate_sfb_w[g],
                )
                gate_fragment[0] = g0
                gate_fragment[1] = g1
                gate_fragment[2] = g2
                gate_fragment[3] = g3
            up_fragment = up_acc[blk][g]
            u0, u1, u2, u3 = nvfp4_mma_m16n8k64_f32_e2m1(
                up_fragment[0],
                up_fragment[1],
                up_fragment[2],
                up_fragment[3],
                a_frag[0],
                a_frag[1],
                a_frag[2],
                a_frag[3],
                up_b_lo[g],
                up_b_hi[g],
                sfa_w,
                up_sfb_w[g],
            )
            up_fragment[0] = u0
            up_fragment[1] = u1
            up_fragment[2] = u2
            up_fragment[3] = u3

    @cute.jit
    def _nrv2_k_loop(
        self,
        ring: cutlass.Constexpr[int],
        ring_rows: cutlass.Constexpr[int],
        packed_a_u32,
        scale_storage,
        w13_b_u32,
        sfb_w13,
        smem_base,
        tid,
        warp_idx,
        lane,
        c,
        source_m_tile,
        m_half,
        expert_idx,
        output_tile,
        valid_rows,
        a_rows,
        input_k128_tiles,
        intermediate_tiles,
        w13_n128_tiles,
        gate_acc,
        up_acc,
        w2s_g,
    ):
        """NRV2 K sweep: seed row blocks in rotating slots, A in a ring of `ring` K64 stages.

        ring * ring_rows * 36 bytes fit in the A region (self.stages * self.stage_bytes)."""
        if cutlass.const_expr(self.nrv_w2s):
            # The first slice syncs before its decode; the previous task's last read
            # was before its final slice sync.
            nrv_w2s_build_table(
                smem_base + Int32(self.w2s_table_offset),
                tid,
                self.threads_per_cta,
                w2s_g,
            )
        input_k64_tiles = input_k128_tiles * Int32(2)
        num_windows = nrv2_window_count(input_k128_tiles, self.nrv2_chunks)
        # K64 slices per seed window: chunks (P2), 2 * chunks (P1: a unit is K128).
        window_slices = self.nrv2_chunks * (2 if self.nrv1 else 1)
        if cutlass.const_expr(self.nrv3):
            num_windows = nrv3_window_count(input_k64_tiles, self.nrv3_chunks)
        if cutlass.const_expr(self.nrv1):
            num_windows = nrv2_unit_window_count(input_k128_tiles, self.nrv2_chunks)
        for b in cutlass.range_constexpr(self.nrv2_slots - 1):
            if Int32(b) < num_windows:
                self._stage_nrv2_block(
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    Int32(b),
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
                )
        for s in cutlass.range_constexpr(ring - 1):
            if Int32(s) < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    Int32(s),
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
                    a_rows,
                    ring,
                    ring_rows,
                )
            cute.arch.cp_async_commit_group()
        k64_slice = Int32(0)
        while k64_slice < input_k64_tiles:
            stage_base = smem_base + (k64_slice % Int32(ring)) * Int32(ring_rows * 36)
            a_base = stage_base
            sfa_base = stage_base + Int32(ring_rows * 32)
            # Block b + slots - 1 goes to the slot that block b - 1 freed.
            if cutlass.const_expr(self.nrv3):
                # P3: at slice 0 and when one more window is free for every row
                # (a window boundary in slice k - 1; nrv3_max_ring).
                freed = nrv3_freed_windows(k64_slice, self.nrv3_chunks)
                if freed * Int32(16 * self.nrv3_chunks) > (
                    k64_slice - Int32(1)
                ) * Int32(NRV3_SLICE_BYTES):
                    next_block = freed + Int32(self.nrv2_slots - 1)
                    if next_block < num_windows:
                        self._stage_nrv2_block(
                            w13_b_u32,
                            sfb_w13,
                            smem_base,
                            tid,
                            expert_idx,
                            output_tile,
                            next_block,
                            input_k128_tiles,
                            intermediate_tiles,
                            w13_n128_tiles,
                        )
            else:
                if k64_slice % Int32(window_slices) == Int32(0):
                    next_block = k64_slice // Int32(window_slices) + Int32(
                        self.nrv2_slots - 1
                    )
                    if next_block < num_windows:
                        self._stage_nrv2_block(
                            w13_b_u32,
                            sfb_w13,
                            smem_base,
                            tid,
                            expert_idx,
                            output_tile,
                            next_block,
                            input_k128_tiles,
                            intermediate_tiles,
                            w13_n128_tiles,
                        )
            next_slice = k64_slice + Int32(ring - 1)
            if next_slice < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    next_slice,
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
                    a_rows,
                    ring,
                    ring_rows,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(ring - 1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            gate_b_lo = cute.make_rmem_tensor((4,), Uint32)
            gate_b_hi = cute.make_rmem_tensor((4,), Uint32)
            up_b_lo = cute.make_rmem_tensor((4,), Uint32)
            up_b_hi = cute.make_rmem_tensor((4,), Uint32)
            gate_sfb_w = cute.make_rmem_tensor((4,), Uint32)
            up_sfb_w = cute.make_rmem_tensor((4,), Uint32)
            if cutlass.const_expr(self.nrv3_small_g16 > 0):
                p3_row_limit = Int32(128)
                if cutlass.const_expr(self.nrv2_i_tail):
                    p3_row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(
                        128
                    )
                nrv3_b_fragments_small_groups(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k64_tiles,
                    self.nrv3_small_g16,
                    p3_row_limit,
                    k64_slice,
                    self.nrv3_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                if cutlass.const_expr(self.is_gated):
                    nrv3_b_fragments_small_groups(
                        smem_base + Int32(self.gate_b_offset),
                        self.nrv2_slots,
                        self.nrv2_slot_bytes,
                        input_k64_tiles,
                        self.nrv3_small_g16,
                        p3_row_limit,
                        k64_slice,
                        self.nrv3_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                    )
            elif cutlass.const_expr(self.nrv3):
                p3_row_limit = Int32(128)
                if cutlass.const_expr(self.nrv2_i_tail):
                    p3_row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(
                        128
                    )
                nrv3_b_fragments(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k64_tiles,
                    input_k128_tiles,
                    2,
                    p3_row_limit,
                    k64_slice,
                    self.nrv3_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                if cutlass.const_expr(self.is_gated):
                    nrv3_b_fragments(
                        smem_base + Int32(self.gate_b_offset),
                        self.nrv2_slots,
                        self.nrv2_slot_bytes,
                        input_k64_tiles,
                        input_k128_tiles,
                        2,
                        p3_row_limit,
                        k64_slice,
                        self.nrv3_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                    )
            elif cutlass.const_expr(self.nrv1_small_g16 > 0):
                p1_row_limit = Int32(128)
                if cutlass.const_expr(self.nrv2_i_tail):
                    p1_row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(
                        128
                    )
                nrv1_b_fragments_small_groups(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k64_tiles,
                    self.nrv1_small_g16,
                    p1_row_limit,
                    k64_slice,
                    self.nrv2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                    self.p1_codebook,
                )
                if cutlass.const_expr(self.is_gated):
                    nrv1_b_fragments_small_groups(
                        smem_base + Int32(self.gate_b_offset),
                        self.nrv2_slots,
                        self.nrv2_slot_bytes,
                        input_k64_tiles,
                        self.nrv1_small_g16,
                        p1_row_limit,
                        k64_slice,
                        self.nrv2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                        self.p1_codebook,
                    )
            elif cutlass.const_expr(self.nrv1):
                p1_row_limit = Int32(128)
                if cutlass.const_expr(self.nrv2_i_tail):
                    p1_row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(
                        128
                    )
                nrv1_b_fragments(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k128_tiles,
                    k64_slice,
                    self.nrv2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                    p1_row_limit,
                    self.p1_codebook,
                )
                if cutlass.const_expr(self.is_gated):
                    nrv1_b_fragments(
                        smem_base + Int32(self.gate_b_offset),
                        self.nrv2_slots,
                        self.nrv2_slot_bytes,
                        input_k128_tiles,
                        k64_slice,
                        self.nrv2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                        p1_row_limit,
                        self.p1_codebook,
                    )
            elif cutlass.const_expr(self.nrv2_small_g16 > 0):
                row_limit = Int32(128)
                if cutlass.const_expr(self.nrv2_i_tail):
                    row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                nrv2_b_fragments_small_groups(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k64_tiles,
                    self.nrv2_small_g16,
                    row_limit,
                    k64_slice,
                    self.nrv2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                if cutlass.const_expr(self.is_gated):
                    nrv2_b_fragments_small_groups(
                        smem_base + Int32(self.gate_b_offset),
                        self.nrv2_slots,
                        self.nrv2_slot_bytes,
                        input_k64_tiles,
                        self.nrv2_small_g16,
                        row_limit,
                        k64_slice,
                        self.nrv2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                    )
            elif cutlass.const_expr(self.nrv2_i_tail):
                row_limit = Int32(self.nrv2_intermediate) - output_tile * Int32(128)
                nrv2_b_fragments_units(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k64_tiles,
                    input_k128_tiles,
                    2,
                    row_limit,
                    k64_slice,
                    self.nrv2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                nrv2_b_fragments_units(
                    smem_base + Int32(self.gate_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k64_tiles,
                    input_k128_tiles,
                    2,
                    row_limit,
                    k64_slice,
                    self.nrv2_chunks,
                    warp_idx,
                    lane,
                    gate_b_lo,
                    gate_b_hi,
                    gate_sfb_w,
                )
            else:
                nrv2_b_fragments(
                    smem_base + Int32(self.up_b_offset),
                    self.nrv2_slots,
                    self.nrv2_slot_bytes,
                    input_k128_tiles,
                    k64_slice,
                    self.nrv2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                    self.nrv2_k_odd,
                )
                if cutlass.const_expr(self.is_gated):
                    nrv2_b_fragments(
                        smem_base + Int32(self.gate_b_offset),
                        self.nrv2_slots,
                        self.nrv2_slot_bytes,
                        input_k128_tiles,
                        k64_slice,
                        self.nrv2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                        self.nrv2_k_odd,
                    )
            if cutlass.const_expr(self.nrv_w2s):
                w2s_uniform = (
                    self.nrv2_small_g16 == 0
                    and self.nrv1_small_g16 == 0
                    and self.nrv3_small_g16 == 0
                )
                nrv_w2s_sfb(
                    up_sfb_w, smem_base + Int32(self.w2s_table_offset), w2s_uniform
                )
                if cutlass.const_expr(self.is_gated):
                    nrv_w2s_sfb(
                        gate_sfb_w,
                        smem_base + Int32(self.w2s_table_offset),
                        w2s_uniform,
                    )
            for blk in cutlass.range_constexpr(min(self.tile_m, ring_rows) // 16):
                if Int32(blk * 16) < valid_rows:
                    self._mma_block(
                        blk,
                        a_base,
                        sfa_base,
                        lane,
                        c,
                        gate_acc,
                        up_acc,
                        gate_b_lo,
                        gate_b_hi,
                        up_b_lo,
                        up_b_hi,
                        gate_sfb_w,
                        up_sfb_w,
                    )
            cute.arch.sync_threads()
            k64_slice += Int32(1)

    @cute.jit
    def _run_task(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        w13_n128_tiles: Int32,
    ):
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)

        # NRV2 stages only the A rows its MMA blocks read (whole M16 blocks).
        a_rows = Int32(self.tile_m)
        if cutlass.const_expr(self.nrv2):
            a_rows = (valid_rows + Int32(15)) & Int32(-16)
        else:
            self._stage_slice(
                packed_a_u32,
                scale_storage,
                w13_b_u32,
                sfb_w13,
                smem_base,
                tid,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                Int32(0),
                input_k128_tiles,
                intermediate_tiles,
                w13_n128_tiles,
                a_rows,
                0,
                0,
            )
            cute.arch.cp_async_commit_group()

        # Keep each MMA's four accumulator registers as an independent
        # fragment (avoids the 4.6 lowering's pack/unpack around loop-carried
        # values; identical to the w4a8 phase 1 structure).  Each warp owns
        # M64 (four M16 blocks) x N32 (four n8 groups).
        gate_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.tile_m // 16)
        )
        up_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.tile_m // 16)
        )
        for blk in cutlass.range_constexpr(self.tile_m // 16):
            for nt in cutlass.range_constexpr(4):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)

        if cutlass.const_expr(self.nrv2):
            # Short tiles use a deeper A ring in the same bytes (8 stages of 32 rows).
            # GB10, top-9 routed layer N 8-128: 3 -> 8 stages is 11-13% faster; 12 stages gain
            # nothing more.  Two K-loop instances only: each one adds compile memory.
            # W2-s: G is row 1 of the alpha's A4 global block (only W2-s weights have it).
            w2s_g = cutlass.Float32(0.0)
            if cutlass.const_expr(self.nrv_w2s):
                w2s_g = alpha[expert_idx + Int32(alpha.shape[0])].to(cutlass.Float32)
            if a_rows <= Int32(32):
                self._nrv2_k_loop(
                    min(
                        8,
                        self.nrv2_max_ring,
                        self.stages * self.stage_bytes // (32 * 36),
                    ),
                    32,
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    c,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    a_rows,
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
                    gate_acc,
                    up_acc,
                    w2s_g,
                )
            else:
                self._nrv2_k_loop(
                    self.stages,
                    self.tile_m,
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    c,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    a_rows,
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
                    gate_acc,
                    up_acc,
                    w2s_g,
                )
        else:
            input_k64_tiles = input_k128_tiles * Int32(2)
            k64_slice = Int32(0)
            while k64_slice < input_k64_tiles:
                stage = k64_slice & Int32(1)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                gate_b_base = stage_base + Int32(self.gate_b_offset)
                up_b_base = stage_base + Int32(self.up_b_offset)
                gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
                up_sfb_base = stage_base + Int32(self.up_sfb_offset)

                next_slice = k64_slice + Int32(1)
                if next_slice < input_k64_tiles:
                    self._stage_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_b_u32,
                        sfb_w13,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        next_slice,
                        input_k128_tiles,
                        intermediate_tiles,
                        w13_n128_tiles,
                        a_rows,
                        0,
                        0,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

                # MMA fragment addressing (see nvfp4_mma_m16n8k64_f32_e2m1):
                # A reg r nib n: row = q + 8*(r%2), k = 32*(r//2) + 8*c + n, so
                # the lane reads byte 4*c (+16 for regs 2/3) of row
                # q (+8 for odd regs).
                # B reg j nib n: col = q, k = 32*j + 8*c + n, so the lane reads
                # byte 4*c (+16 for reg 1) of staged weight row q.  A staged
                # K64 row is exactly 32 linear bytes, so k maps directly to
                # byte 4*c + 16*(half) + 4*(n//2) -- no swizzle needed.
                # SFA word of lane L (q = L>>2, c = L&3) covers SF_A row
                # q + 8*(c&1): the hardware reads rows 0..7 from lanes with
                # c in {0, 2} and rows 8..15 from lanes with c in {1, 3}; the
                # c in {2, 3} words duplicate the c in {0, 1} rows and are
                # ignored by the instruction.  SFB word of lane L covers SF_B
                # col L//4.

                # B fragments: per warp-local n8 group g (cols 8*(4*warp + g)).
                # Each staged weight row r holds the K64 slice linearly; the
                # lane's c selects the 4-byte k group within the half and the
                # register selects the half.
                # B fragments: the m16n8k64 B operand of lane (q, c) for n8
                # group g is B row (8*(4*warp + g) + q), word c (+4 for the
                # k32-high register) of that row's 8-word staging — empirically
                # pinned against the MMA probe (tests/moe fragment probes);
                # the row index is q, never the warp-level column.
                gate_b_lo = cute.make_rmem_tensor((4,), Uint32)
                gate_b_hi = cute.make_rmem_tensor((4,), Uint32)
                up_b_lo = cute.make_rmem_tensor((4,), Uint32)
                up_b_hi = cute.make_rmem_tensor((4,), Uint32)
                gate_sfb_w = cute.make_rmem_tensor((4,), Uint32)
                up_sfb_w = cute.make_rmem_tensor((4,), Uint32)
                for g in cutlass.range_constexpr(4):
                    b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    if cutlass.const_expr(self.is_gated):
                        gate_b_lo[g] = ld_shared_u32(
                            gate_b_base + b_row * Int32(32) + Int32(4) * c
                        )
                        gate_b_hi[g] = ld_shared_u32(
                            gate_b_base + b_row * Int32(32) + Int32(4) * c + Int32(16)
                        )
                    up_b_lo[g] = ld_shared_u32(
                        up_b_base + b_row * Int32(32) + Int32(4) * c
                    )
                    up_b_hi[g] = ld_shared_u32(
                        up_b_base + b_row * Int32(32) + Int32(4) * c + Int32(16)
                    )
                    sfb_col = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    if cutlass.const_expr(self.is_gated):
                        gate_sfb_w[g] = ld_shared_u32(
                            gate_sfb_base + (sfb_col << Int32(2))
                        )
                    up_sfb_w[g] = ld_shared_u32(up_sfb_base + (sfb_col << Int32(2)))

                for blk in cutlass.range_constexpr(self.tile_m // 16):
                    self._mma_block(
                        blk,
                        a_base,
                        sfa_base,
                        lane,
                        c,
                        gate_acc,
                        up_acc,
                        gate_b_lo,
                        gate_b_hi,
                        up_b_lo,
                        up_b_hi,
                        gate_sfb_w,
                        up_sfb_w,
                    )

                cute.arch.sync_threads()
                k64_slice += Int32(1)

        # The pipeline region aliases the activation staging tile below.  The
        # final (possibly empty) committed group must be fully retired before
        # those shared addresses are repurposed by ordinary stores.
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        # alpha_value = alpha[e]: the monolithic NVFP4 kernel applies only
        # the weight dequant alpha at FC1 (the a1 global scale is already
        # folded into the published SFA plane).
        alpha_value = alpha[expert_idx].to(cutlass.Float32)
        quant_gs = global_scale[expert_idx].to(cutlass.Float32)
        epilogue_base = smem_base
        col_base = warp_idx * Int32(32) + (c << Int32(1))
        for nt in cutlass.range_constexpr(4):
            col = col_base + Int32(nt * 8)
            for blk in cutlass.range_constexpr(self.tile_m // 16):
                gate_fragment = gate_acc[blk][nt]
                up_fragment = up_acc[blk][nt]
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                act0 = self._activated_value(
                    gate_fragment[0], up_fragment[0], alpha_value
                )
                act1 = self._activated_value(
                    gate_fragment[1], up_fragment[1], alpha_value
                )
                act2 = self._activated_value(
                    gate_fragment[2], up_fragment[2], alpha_value
                )
                act3 = self._activated_value(
                    gate_fragment[3], up_fragment[3], alpha_value
                )
                st_shared_u32(
                    epilogue_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                    pack_f32x2_to_bfloat2(act0, act1),
                )
                st_shared_u32(
                    epilogue_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                    pack_f32x2_to_bfloat2(act2, act3),
                )

        cute.arch.sync_threads()

        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(16)
        if cutlass.const_expr(self.nrv2):
            # One thread per (row, 16-value block), so a short tile does not
            # serialize its quantization on one thread per row.
            sf_plane = Int64(rows_capacity) * Int64(words_per_row)
            item = tid
            while item < valid_rows * Int32(8):
                row = item >> Int32(3)
                block = item & Int32(7)
                phys_row = physical_row_base + row
                values = cute.make_rmem_tensor((16,), cutlass.Float32)
                block_max = cutlass.Float32(0.0)
                for elem in cutlass.range_constexpr(16):
                    value = ld_shared_bf16_to_f32(
                        epilogue_base
                        + (row * Int32(self.tile_n) + block * Int32(16) + Int32(elem))
                        * Int32(2)
                    )
                    values[elem] = value
                    abs_value = fabs_f32(value)
                    if abs_value > block_max:
                        block_max = abs_value
                payload, scale_byte = quantize_block_fp4(values, block_max, quant_gs)
                dst_word = Int64(phys_row) * Int64(words_per_row) + Int64(
                    output_tile * Int32(16) + block * Int32(2)
                )
                st_global_u64(get_ptr_as_int64(intermediate_u32, dst_word), payload)
                sf_word = (
                    sf_plane
                    + Int64(output_tile) * Int64(rows_capacity) * Int64(2)
                    + Int64(phys_row) * Int64(2)
                )
                st_global_u8(
                    get_ptr_as_int64(intermediate_u32, sf_word) + Int64(block),
                    scale_byte,
                )
                item += Int32(self.threads_per_cta)
        else:
            if tid < valid_rows:
                phys_row = physical_row_base + tid
                scale_word_lo = Uint32(0)
                scale_word_hi = Uint32(0)
                for block in cutlass.range_constexpr(8):
                    values = cute.make_rmem_tensor((16,), cutlass.Float32)
                    block_max = cutlass.Float32(0.0)
                    for elem in cutlass.range_constexpr(16):
                        value = ld_shared_bf16_to_f32(
                            epilogue_base
                            + (tid * Int32(self.tile_n) + Int32(block * 16 + elem))
                            * Int32(2)
                        )
                        values[elem] = value
                        abs_value = fabs_f32(value)
                        if abs_value > block_max:
                            block_max = abs_value
                    payload, scale_byte = quantize_block_fp4(
                        values, block_max, quant_gs
                    )
                    dst_word = Int64(phys_row) * Int64(words_per_row) + Int64(
                        output_tile * Int32(16) + Int32(block * 2)
                    )
                    st_global_u64(get_ptr_as_int64(intermediate_u32, dst_word), payload)
                    if cutlass.const_expr(block < 4):
                        scale_word_lo = scale_word_lo | (
                            (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                        )
                    else:
                        scale_word_hi = scale_word_hi | (
                            (scale_byte & Uint32(0xFF)) << Uint32((block - 4) * 8)
                        )

                sf_plane = Int64(rows_capacity) * Int64(words_per_row)
                sf_word = (
                    sf_plane
                    + Int64(output_tile) * Int64(rows_capacity) * Int64(2)
                    + Int64(phys_row) * Int64(2)
                )
                st_global_u32(
                    get_ptr_as_int64(intermediate_u32, sf_word), scale_word_lo
                )
                st_global_u32(
                    get_ptr_as_int64(intermediate_u32, sf_word + Int64(1)),
                    scale_word_hi,
                )

        # Only the first 64 threads perform the row-wise quantize/store.  The
        # other warps must not advance the persistent task loop and overwrite
        # the aliased shared activation tile while those threads still read it.
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_b_u32: cute.Tensor,
        sfb_w13: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        global_scale: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        w13_n128_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        rows_capacity = Int32(token_map.shape[0])
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        task_tail = source_m_tiles * Int32(self.source_halves) * intermediate_tiles
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = task_slot % intermediate_tiles
            source_half = task_slot // intermediate_tiles
            if cutlass.const_expr(self.source_halves == 2):
                m_half = source_half & Int32(1)
                source_m_tile = source_half >> Int32(1)
            else:
                m_half = Int32(0)
                source_m_tile = source_half
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            valid_rows = task_valid_rows[phase1_meta].to(Int32) - m_half * Int32(
                self.tile_m
            )
            if valid_rows > Int32(self.tile_m):
                valid_rows = Int32(self.tile_m)
            if valid_rows > Int32(0):
                self._run_task(
                    packed_a_u32,
                    scale_storage,
                    w13_b_u32,
                    sfb_w13,
                    intermediate_u32,
                    alpha,
                    global_scale,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    input_k128_tiles,
                    intermediate_tiles,
                    w13_n128_tiles,
                )
            task_slot += Int32(gdimz)


__all__ = ["Nvfp4MaterializedPhase1Kernel"]
