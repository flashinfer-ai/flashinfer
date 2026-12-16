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

from cutlass.cutlass_dsl import Int32, Int64, Uint32

from b12x.moe._shared.kernels.activations import (
    GELU_TANH,
    GELU_TANH_CUBIC,
    GELU_TANH_SIGMOID_SCALE,
)
from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    fabs_f32,
    get_ptr_as_int64,
    ld_shared_bf16_to_f32,
    ld_shared_u32,
    nvfp4_mma_m16n8k64_f32_e2m1,
    pack_f32x2_to_bfloat2,
    quantize_block_fp4,
    shared_ptr_to_u32,
    st_global_u64,
    st_global_u32,
    st_global_u8,
    st_shared_u32,
)


from b12x.moe._shared.kernels.prq_staging import (
    PRQ3_SHARED_LIMIT,
    PRQ3_SLICE_BYTES,
    W2S_TABLE_BYTES,
    _prq2_pipeline,
    prq1_b_fragments,
    prq1_b_fragments_small_groups,
    prq1_half_max_ring,
    prq1_max_ring,
    prq1_small_group_slot_bytes,
    prq2_b_fragments,
    prq2_b_fragments_small_groups,
    prq2_b_fragments_units,
    prq2_slot_bytes,
    prq2_small_group_slot_bytes,
    prq2_unit_window_count,
    prq2_window_count,
    prq3_b_fragments,
    prq3_b_fragments_small_groups,
    prq3_freed_windows,
    prq3_pipeline,
    prq3_small_group_pipeline,
    prq3_small_group_slot_bytes,
    prq3_window_count,
    prq_w2s_build_table,
    prq_w2s_sfb,
    stage_prq1_seed_block_small_groups,
    stage_prq2_seed_block,
    stage_prq2_seed_block_small_groups,
    stage_prq2_seed_block_units,
    stage_prq3_seed_window,
    stage_prq3_seed_window_small_groups,
)


class Nvfp4MaterializedPhase1Kernel:
    """Compute one M64 chunk of each published FC1 source tile per task."""

    tile_m = 64
    source_tile_m = 128
    tile_n = 128
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2
    prq_w2s = False  # W2-s A4 prefill scales (set_prq_w2s)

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
        prq2: bool = False,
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
        self.prq2 = bool(prq2)
        self.prq1 = False  # P1 seeds (set_prq1); compile-time
        self.p1_codebook = "dual32"  # P1 seed codebook (set_prq1)
        self.prq3 = False  # P3 seeds (set_prq3); compile-time
        self.prq3_chunks = 0  # P3 window bytes / 16 (set_prq3)
        self.prq2_small_g16 = 0  # P2 G32/G16: G / 16 (set_prq2_small_groups)
        self.prq3_small_g16 = 0  # P3 G32/G16: G / 16 (set_prq3_small_groups)
        self.prq1_small_g16 = 0  # P1 G32/G16: G / 16 (set_prq1_small_groups)
        self.fast_math = bool(fast_math)
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        if self.prq2:
            # A ring of K64 stages and two seed slots per weight half (128-byte
            # row lines for ReLU2, 64-byte for the gated halves); the epilogue
            # tile still aliases the region.  Two CTAs per SM must fit in 100 KB.
            halves = 2 if self.is_gated else 1
            self.prq2_chunks, self.prq2_slots, self.stages = _prq2_pipeline(
                self.is_gated, self.tile_m, phase=1
            )
            self.a_offset = 0
            self.sfa_offset = self.a_payload_bytes
            self.stage_bytes = self.sfa_offset + self.a_scale_bytes
            self.prq2_slot_bytes = prq2_slot_bytes(self.prq2_chunks)
            # A seed block joins the cp.async group of the A slice issued with it,
            # ring - 1 slices ahead; it must land before its first slice, so
            # ring - 1 <= chunks * (slots - 1).
            # Rows start up to chunks - 2 units after a window boundary (odd K128),
            # so window w is first read at slice w * chunks - (chunks - 2).  The
            # gated phase 1 (2 slots) requires an even K128 count (host check).
            self.set_prq2_k_parity(odd=False)
            self.prq2_i_tail = False
            self.prq2_intermediate = 0
            self.up_b_offset = self.stages * self.stage_bytes
            self.gate_b_offset = (
                self.up_b_offset + self.prq2_slots * self.prq2_slot_bytes
            )
            self.pipeline_bytes = (
                self.up_b_offset + halves * self.prq2_slots * self.prq2_slot_bytes
            )
            self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
            self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq2_i_tail(self, intermediate: int):
        """Compile for a gated I with I % 128 == 64 (Gemma 4 I 704): the gate rows
        start I rows after the up rows, and rows past I in the last FC1 tile get
        zero scales (compile-time I)."""
        self._check_layout_open()
        if not (self.prq2 and self.is_gated) or int(intermediate) % 128 != 64:
            raise ValueError("the PRQ2 I tail needs gated PRQ2 and I % 128 == 64")
        self.prq2_i_tail = True
        self.prq2_intermediate = int(intermediate)

    def set_prq1(self, codebook: str = "dual32"):
        """Compile for P1 (PRQ1) seeds: uint16 [E, N, K/16], one seed per 16 weights,
        seed codebook dual32, lcg64 or knuth64 (b12x._lib.prq_codec.P1_CODEBOOKS).
        Call right after construction, then set_prq2_k_parity(odd=..., k128_tiles=K/128)."""
        self._check_layout_open()
        if not self.prq2:
            raise ValueError("P1 (PRQ1) seeds require the PRQ2 phase pipeline")
        self.prq1 = True
        self.p1_codebook = codebook

    def set_prq3(self, k64_units: int):
        """Compile for P3 (PRQ3) seeds: int32 [E, N, 3K/32], 24 bytes per row and
        K64, staged in aligned memory windows (stage_prq3_seed_window), K = 64 *
        k64_units.  Call right after construction; set_prq2_k_parity is not needed
        (the row shifts come from K).  prq3_pipeline picks the window size, the
        slot count, and the A stages (capped by the ring bound)."""
        self._check_layout_open()
        if not self.prq2 or self.prq1:
            raise ValueError(
                "P3 (PRQ3) seeds require the PRQ2 phase pipeline without P1"
            )
        self.prq3 = True
        self.prq2_k_odd = False
        self.prq3_chunks, self.prq2_slots, self.stages, self.prq2_max_ring = (
            prq3_pipeline(
                int(k64_units),
                self.is_gated,
                self.stage_bytes,
                self.stages,
                self.prq2_slots,
            )
        )
        self.prq2_slot_bytes = prq2_slot_bytes(self.prq3_chunks)
        halves = 2 if self.is_gated else 1
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.prq2_slots * self.prq2_slot_bytes
        self.pipeline_bytes = (
            self.up_b_offset + halves * self.prq2_slots * self.prq2_slot_bytes
        )
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq3_small_groups(self, group_size: int, k64_units: int):
        """Compile for P3 G32/G16 scales (P3_B32/B16) and K = 64 * k64_units: the
        P3 windows also stage the scale words of the slices they touch
        (stage_prq3_seed_window_small_groups), and the fragments decode one sign per
        word and one SFB byte per K16 block.  Call after set_prq3 (and
        set_prq2_i_tail); the slots and A stages are chosen again for the larger
        slot (prq3_small_group_pipeline from the P2 base layout)."""
        self._check_layout_open()
        if not self.prq3 or int(group_size) not in (16, 32, 64, 256):
            raise ValueError("P3 scales need set_prq3 and G16, G32, G64 or G256")
        self.prq3_small_g16 = int(group_size) // 16
        _, slots, stages = _prq2_pipeline(self.is_gated, self.tile_m, phase=1)
        self.prq3_chunks, self.prq2_slots, self.stages, self.prq2_max_ring = (
            prq3_small_group_pipeline(
                int(k64_units),
                self.is_gated,
                self.stage_bytes,
                stages,
                slots,
                int(group_size),
            )
        )
        self.prq2_slot_bytes = prq3_small_group_slot_bytes(
            self.prq3_chunks, int(group_size)
        )
        halves = 2 if self.is_gated else 1
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.prq2_slots * self.prq2_slot_bytes
        self.pipeline_bytes = (
            self.up_b_offset + halves * self.prq2_slots * self.prq2_slot_bytes
        )
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq2_small_groups(self, group_size: int):
        """Compile for P2 G32/G16 scales (P2_B32/B16): stage the window's scale
        words per row (prq2_small_group_slot_bytes) and decode one sign per word
        and one SFB byte per K16 block (prq2_b_fragments_small_groups).  Call after
        set_prq2_k_parity (and set_prq2_i_tail).  A stages drop until the layout
        fits PRQ3_SHARED_LIMIT (the largest P2 phase layout)."""
        self._check_layout_open()
        if (
            not self.prq2
            or self.prq1
            or self.prq3
            or int(group_size) not in (16, 32, 64, 256)
        ):
            raise ValueError(
                "scales need the P2 phase pipeline and G16, G32, G64 or G256"
            )
        self.prq2_small_g16 = int(group_size) // 16
        self.prq2_slot_bytes = prq2_small_group_slot_bytes(
            self.prq2_chunks, int(group_size)
        )
        halves = 2 if self.is_gated else 1
        seed_bytes = halves * self.prq2_slots * self.prq2_slot_bytes
        while (
            self.stages > 2
            and self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT
        ):
            self.stages -= 1
        if self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT:
            raise ValueError(
                "no P2 G32/G16 phase-1 layout fits the shared memory limit"
            )
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.prq2_slots * self.prq2_slot_bytes
        self.pipeline_bytes = self.up_b_offset + seed_bytes
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq1_small_groups(self, group_size: int, k64_units: int):
        """Compile for P1 G32/G16 scales (P1_B32/B16), K = 64 * k64_units: rows of
        K64 halves with the window's scale words per row
        (stage_prq1_seed_block_small_groups, prq1_b_fragments_small_groups).  Call
        after set_prq1, set_prq2_k_parity and set_prq2_i_tail.  A stages drop
        until the layout fits PRQ3_SHARED_LIMIT."""
        self._check_layout_open()
        if not self.prq1 or self.prq3 or int(group_size) not in (16, 32, 64, 256):
            raise ValueError(
                "P1 scales need the P1 phase pipeline and G16, G32, G64 or G256"
            )
        self.prq1_small_g16 = int(group_size) // 16
        if self.is_gated:
            # Two weight halves of 64-byte slots with P1 small-group scales (up to
            # 4 KB per slot) do not fit beside two A stages (GB10 gate: E512/I640 and
            # Gemma 4 at N 512); 32-byte windows in three slots do.
            self.prq2_chunks, self.prq2_slots = 2, 3
        self.prq2_slot_bytes = prq1_small_group_slot_bytes(
            self.prq2_chunks, int(group_size)
        )
        self.prq2_max_ring = prq1_half_max_ring(
            int(k64_units), self.prq2_chunks, self.prq2_slots
        )
        self.stages = min(self.stages, self.prq2_max_ring)
        halves = 2 if self.is_gated else 1
        seed_bytes = halves * self.prq2_slots * self.prq2_slot_bytes
        while (
            self.stages > 2
            and self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT
        ):
            self.stages -= 1
        if self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT:
            raise ValueError(
                "no P1 G32/G16 phase-1 layout fits the shared memory limit"
            )
        self.up_b_offset = self.stages * self.stage_bytes
        self.gate_b_offset = self.up_b_offset + self.prq2_slots * self.prq2_slot_bytes
        self.pipeline_bytes = self.up_b_offset + seed_bytes
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.shared_words = (self.shared_bytes + 3) // 4

    def _check_layout_open(self):
        # set_prq_w2s places the W2-s table after the final layout; a later
        # layout setter would recompute shared_bytes without it.
        if getattr(self, "_w2s_layout_final", False):
            raise RuntimeError("call set_prq_w2s after every other PRQ setter")

    def set_prq_w2s(self):
        """Compile the W2-s block scales (prq_w2s_sfb) with G = alpha[E + e]. Call after
        every other PRQ setter: the table goes after the final shared layout."""
        self._check_layout_open()  # a second call would add a second table
        if not self.prq2:
            raise ValueError("W2-s needs the PRQ phase pipeline")
        self.prq_w2s = True
        self.w2s_table_offset = (self.shared_bytes + 15) // 16 * 16
        self.shared_bytes = self.w2s_table_offset + W2S_TABLE_BYTES
        self.shared_words = (self.shared_bytes + 3) // 4
        self._w2s_layout_final = True

    def set_prq2_k_parity(self, *, odd: bool, k128_tiles: int | None = None):
        """Compile for an odd K128 count (rows start between 64-byte windows).  Set
        by the planner from K before compilation; the gated kernel needs even K.
        P1 also needs k128_tiles (its rows shift unless K128 % chunks == 0)."""
        self._check_layout_open()
        if self.prq3:
            return  # P3 row shifts come from K (set_prq3)
        if odd and self.is_gated:
            raise ValueError("Gated PRQ2 phase 1 requires an even K128 count")
        self.prq2_k_odd = bool(odd)
        if self.prq1:
            if k128_tiles is None:
                raise ValueError("P1 (PRQ1) set_prq2_k_parity needs k128_tiles")
            self.prq2_max_ring = prq1_max_ring(
                int(k128_tiles), self.prq2_chunks, self.prq2_slots
            )
            assert self.stages <= self.prq2_max_ring
            return
        # A shifted row reads window w from slice w * chunks - (chunks - 2) on.
        shift_slack = self.prq2_chunks - 2 if odd else 0
        self.prq2_max_ring = self.prq2_chunks * (self.prq2_slots - 1) - shift_slack + 1
        assert self.stages <= self.prq2_max_ring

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
        if cutlass.const_expr(self.prq2):
            # PRQ2: an A ring of `ring` K64 stages of ring_rows rows (payload, then scales).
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

        if cutlass.const_expr(self.prq2):
            pass  # seeds arrive in row blocks (_stage_prq2_block)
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
    def _stage_prq2_block(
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
        slot = (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes)
        if cutlass.const_expr(self.prq3_small_g16 > 0):
            # P3 G32/G16: the P3 windows plus the scale words of their slices.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.prq2_i_tail):
                row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.prq2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_prq3_seed_window_small_groups(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    self.prq3_small_g16,
                    row_limit,
                    block,
                    self.prq3_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.prq3):
            # P3: aligned memory windows of K/64 slices (24 bytes each), G128
            # scales.  I tail as P1: gate rows start I rows after the up rows.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.prq2_i_tail):
                row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.prq2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_prq3_seed_window(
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
                    self.prq3_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.prq1_small_g16 > 0):
            # P1 G32/G16: rows of K/64 halves plus the window's scale words; I tail
            # as below (gate rows start I rows after the up rows).
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.prq2_i_tail):
                row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.prq2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_prq1_seed_block_small_groups(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    self.prq1_small_g16,
                    row_limit,
                    block,
                    self.prq2_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.prq1):
            # P1: units = scale groups = K128 tiles per row (K/8 bytes per row).
            # I tail: gate rows start I rows after the up rows; rows at or past I
            # stay unread (zero scale).  Otherwise all 128 rows, gate at 128 * tiles.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.prq2_i_tail):
                row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.prq2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_prq2_seed_block_units(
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
                    self.prq2_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.prq2_small_g16 > 0):
            # P2 G32/G16: seeds as the units staging, plus the window's scale words.
            row_limit = Int32(128)
            gate_rows = Int64(intermediate_tiles) * Int64(128)
            if cutlass.const_expr(self.prq2_i_tail):
                row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                gate_rows = Int64(self.prq2_intermediate)
            for half_idx in cutlass.range_constexpr(2 if self.is_gated else 1):
                stage_prq2_seed_block_small_groups(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx) * gate_rows,
                    input_k128_tiles * Int32(2),
                    self.prq2_small_g16,
                    row_limit,
                    block,
                    self.prq2_chunks,
                    tid,
                )
            return
        if cutlass.const_expr(self.prq2_i_tail):
            # Up rows [128t, 128t + 128) and gate rows I + [128t, 128t + 128) of
            # the [up, gate] planes; rows at or past I stay unread (zero scale).
            row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
            for half_idx in cutlass.range_constexpr(2):
                stage_prq2_seed_block_units(
                    w13_b_u32,
                    sfb_w13,
                    smem_base
                    + Int32(self.up_b_offset if half_idx == 0 else self.gate_b_offset)
                    + slot,
                    row_base + Int64(half_idx * self.prq2_intermediate),
                    input_k128_tiles * Int32(2),
                    input_k128_tiles,
                    2,
                    row_limit,
                    block,
                    self.prq2_chunks,
                    tid,
                )
            return
        stage_prq2_seed_block(
            w13_b_u32,
            sfb_w13,
            smem_base + Int32(self.up_b_offset) + slot,
            row_base,
            input_k128_tiles,
            block,
            self.prq2_chunks,
            tid,
            self.prq2_k_odd,
        )
        if cutlass.const_expr(self.is_gated):
            # Gated w13 keeps [up, gate] across N: the gate rows of output
            # tile t start intermediate_tiles 128-row tiles after its up rows.
            stage_prq2_seed_block(
                w13_b_u32,
                sfb_w13,
                smem_base + Int32(self.gate_b_offset) + slot,
                row_base + Int64(intermediate_tiles) * Int64(128),
                input_k128_tiles,
                block,
                self.prq2_chunks,
                tid,
                self.prq2_k_odd,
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
    def _prq2_k_loop(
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
        """PRQ2 K sweep: seed row blocks in rotating slots, A in a ring of `ring` K64 stages.

        ring * ring_rows * 36 bytes fit in the A region (self.stages * self.stage_bytes)."""
        if cutlass.const_expr(self.prq_w2s):
            # The first slice syncs before its decode; the previous task's last read
            # was before its final slice sync.
            prq_w2s_build_table(
                smem_base + Int32(self.w2s_table_offset),
                tid,
                self.threads_per_cta,
                w2s_g,
            )
        input_k64_tiles = input_k128_tiles * Int32(2)
        num_windows = prq2_window_count(input_k128_tiles, self.prq2_chunks)
        # K64 slices per seed window: chunks (P2), 2 * chunks (P1: a unit is K128).
        window_slices = self.prq2_chunks * (2 if self.prq1 else 1)
        if cutlass.const_expr(self.prq3):
            num_windows = prq3_window_count(input_k64_tiles, self.prq3_chunks)
        if cutlass.const_expr(self.prq1):
            num_windows = prq2_unit_window_count(input_k128_tiles, self.prq2_chunks)
        for b in cutlass.range_constexpr(self.prq2_slots - 1):
            if Int32(b) < num_windows:
                self._stage_prq2_block(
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
            if cutlass.const_expr(self.prq3):
                # P3: at slice 0 and when one more window is free for every row
                # (a window boundary in slice k - 1; prq3_max_ring).
                freed = prq3_freed_windows(k64_slice, self.prq3_chunks)
                if freed * Int32(16 * self.prq3_chunks) > (
                    k64_slice - Int32(1)
                ) * Int32(PRQ3_SLICE_BYTES):
                    next_block = freed + Int32(self.prq2_slots - 1)
                    if next_block < num_windows:
                        self._stage_prq2_block(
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
                        self.prq2_slots - 1
                    )
                    if next_block < num_windows:
                        self._stage_prq2_block(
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
            if cutlass.const_expr(self.prq3_small_g16 > 0):
                p3_row_limit = Int32(128)
                if cutlass.const_expr(self.prq2_i_tail):
                    p3_row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(
                        128
                    )
                prq3_b_fragments_small_groups(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k64_tiles,
                    self.prq3_small_g16,
                    p3_row_limit,
                    k64_slice,
                    self.prq3_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                if cutlass.const_expr(self.is_gated):
                    prq3_b_fragments_small_groups(
                        smem_base + Int32(self.gate_b_offset),
                        self.prq2_slots,
                        self.prq2_slot_bytes,
                        input_k64_tiles,
                        self.prq3_small_g16,
                        p3_row_limit,
                        k64_slice,
                        self.prq3_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                    )
            elif cutlass.const_expr(self.prq3):
                p3_row_limit = Int32(128)
                if cutlass.const_expr(self.prq2_i_tail):
                    p3_row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(
                        128
                    )
                prq3_b_fragments(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k64_tiles,
                    input_k128_tiles,
                    2,
                    p3_row_limit,
                    k64_slice,
                    self.prq3_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                if cutlass.const_expr(self.is_gated):
                    prq3_b_fragments(
                        smem_base + Int32(self.gate_b_offset),
                        self.prq2_slots,
                        self.prq2_slot_bytes,
                        input_k64_tiles,
                        input_k128_tiles,
                        2,
                        p3_row_limit,
                        k64_slice,
                        self.prq3_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                    )
            elif cutlass.const_expr(self.prq1_small_g16 > 0):
                p1_row_limit = Int32(128)
                if cutlass.const_expr(self.prq2_i_tail):
                    p1_row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(
                        128
                    )
                prq1_b_fragments_small_groups(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k64_tiles,
                    self.prq1_small_g16,
                    p1_row_limit,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                    self.p1_codebook,
                )
                if cutlass.const_expr(self.is_gated):
                    prq1_b_fragments_small_groups(
                        smem_base + Int32(self.gate_b_offset),
                        self.prq2_slots,
                        self.prq2_slot_bytes,
                        input_k64_tiles,
                        self.prq1_small_g16,
                        p1_row_limit,
                        k64_slice,
                        self.prq2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                        self.p1_codebook,
                    )
            elif cutlass.const_expr(self.prq1):
                p1_row_limit = Int32(128)
                if cutlass.const_expr(self.prq2_i_tail):
                    p1_row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(
                        128
                    )
                prq1_b_fragments(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k128_tiles,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                    p1_row_limit,
                    self.p1_codebook,
                )
                if cutlass.const_expr(self.is_gated):
                    prq1_b_fragments(
                        smem_base + Int32(self.gate_b_offset),
                        self.prq2_slots,
                        self.prq2_slot_bytes,
                        input_k128_tiles,
                        k64_slice,
                        self.prq2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                        p1_row_limit,
                        self.p1_codebook,
                    )
            elif cutlass.const_expr(self.prq2_small_g16 > 0):
                row_limit = Int32(128)
                if cutlass.const_expr(self.prq2_i_tail):
                    row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                prq2_b_fragments_small_groups(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k64_tiles,
                    self.prq2_small_g16,
                    row_limit,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                if cutlass.const_expr(self.is_gated):
                    prq2_b_fragments_small_groups(
                        smem_base + Int32(self.gate_b_offset),
                        self.prq2_slots,
                        self.prq2_slot_bytes,
                        input_k64_tiles,
                        self.prq2_small_g16,
                        row_limit,
                        k64_slice,
                        self.prq2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                    )
            elif cutlass.const_expr(self.prq2_i_tail):
                row_limit = Int32(self.prq2_intermediate) - output_tile * Int32(128)
                prq2_b_fragments_units(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k64_tiles,
                    input_k128_tiles,
                    2,
                    row_limit,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                )
                prq2_b_fragments_units(
                    smem_base + Int32(self.gate_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k64_tiles,
                    input_k128_tiles,
                    2,
                    row_limit,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    gate_b_lo,
                    gate_b_hi,
                    gate_sfb_w,
                )
            else:
                prq2_b_fragments(
                    smem_base + Int32(self.up_b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    input_k128_tiles,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    up_b_lo,
                    up_b_hi,
                    up_sfb_w,
                    self.prq2_k_odd,
                )
                if cutlass.const_expr(self.is_gated):
                    prq2_b_fragments(
                        smem_base + Int32(self.gate_b_offset),
                        self.prq2_slots,
                        self.prq2_slot_bytes,
                        input_k128_tiles,
                        k64_slice,
                        self.prq2_chunks,
                        warp_idx,
                        lane,
                        gate_b_lo,
                        gate_b_hi,
                        gate_sfb_w,
                        self.prq2_k_odd,
                    )
            if cutlass.const_expr(self.prq_w2s):
                w2s_uniform = (
                    self.prq2_small_g16 == 0
                    and self.prq1_small_g16 == 0
                    and self.prq3_small_g16 == 0
                )
                prq_w2s_sfb(
                    up_sfb_w, smem_base + Int32(self.w2s_table_offset), w2s_uniform
                )
                if cutlass.const_expr(self.is_gated):
                    prq_w2s_sfb(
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

        # PRQ2 stages only the A rows its MMA blocks read (whole M16 blocks).
        a_rows = Int32(self.tile_m)
        if cutlass.const_expr(self.prq2):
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

        if cutlass.const_expr(self.prq2):
            # Short tiles use a deeper A ring in the same bytes (8 stages of 32 rows).
            # GB10, top-9 routed layer N 8-128: 3 -> 8 stages is 11-13% faster; 12 stages gain
            # nothing more.  Two K-loop instances only: each one adds compile memory.
            # W2-s: G is row 1 of the alpha's A4 global block (only W2-s weights have it).
            w2s_g = cutlass.Float32(0.0)
            if cutlass.const_expr(self.prq_w2s):
                w2s_g = alpha[expert_idx + Int32(alpha.shape[0])].to(cutlass.Float32)
            if a_rows <= Int32(32):
                self._prq2_k_loop(
                    min(
                        8,
                        self.prq2_max_ring,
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
                self._prq2_k_loop(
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
        if cutlass.const_expr(self.prq2):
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
