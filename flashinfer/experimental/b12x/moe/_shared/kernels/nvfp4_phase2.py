"""Standalone materialized-NVFP4 FC2 kernel for dense prefill regimes.

The dynamic front-end and phase 1 publish an expert-major M64 or M128 source
domain in NVFP4 form (packed E2M1 payload + per-16 E4M3 block scales).  This
kernel consumes the caller-owned materialization workspace as M64xN128 tasks,
contracts the intermediate through the SM120 native NVFP4 block-scaled QMMA
(``kind::mxf4nvf4`` ``scale_vec::4X`` m16n8k64), and accumulates per-token
topk-weighted output into ``scatter_output`` through the atomic-add path
(the monolithic kernel's default scatter contract).

The published weight contract is the original (non-repacked) tensors:
``down_b`` is the packed E2M1 payload ``[K, I_tp, E]`` (I-major rows, so each
hidden output row's contraction bytes are contiguous) and ``sfb_down`` the
F8_128x4-swizzled E4M3 scale plane indexed by the hidden dim.  The launch is
fixed-capacity and stream ordered, so it remains safe for CUDA graph capture
and replay without host reads or allocations.

Intermediate workspace layout (produced by :class:
`Nvfp4MaterializedPhase1Kernel`):

- Payload plane: row-major ``[physical_row][intermediate_tiles * 16]`` u32.
- Scale plane: ``[intermediate_tiles][rows_capacity][2]`` u32 after
  ``rows_capacity * words_per_row`` words.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_shared_u32,
    nvfp4_mma_m16n8k64_f32_e2m1,
    pack_f32x2_to_bfloat2,
    scatter_add_bf16x2,
    shared_ptr_to_u32,
    st_global_u32,
)


from b12x.moe._shared.kernels.prq_staging import (
    _prq2_pipeline,
    prq1_b_fragments,
    prq1_b_fragments_halves,
    prq1_half_max_ring,
    prq1_half_slot_bytes,
    prq1_max_ring,
    PRQ3_SHARED_LIMIT,
    PRQ3_SLICE_BYTES,
    prq2_b_fragments_small_groups,
    prq2_small_group_slot_bytes,
    stage_prq2_seed_block_small_groups,
    prq1_b_fragments_small_groups,
    prq1_small_group_slot_bytes,
    stage_prq1_seed_block_small_groups,
    prq3_b_fragments,
    prq3_b_fragments_small_groups,
    prq3_freed_windows,
    prq3_pipeline,
    prq3_small_group_pipeline,
    prq3_small_group_slot_bytes,
    prq3_window_count,
    stage_prq1_seed_block_halves,
    stage_prq3_seed_window,
    stage_prq3_seed_window_small_groups,
    prq2_b_fragments,
    prq_w2s_build_table,
    prq_w2s_sfb,
    W2S_TABLE_BYTES,
    prq2_b_fragments_units,
    prq2_unit_window_count,
    stage_prq2_seed_block_units,
    prq2_window_count,
    prq2_slot_bytes,
    stage_prq2_seed_block,
)


class Nvfp4MaterializedPhase2Kernel:
    """Consume materialization through compact M64xN128 FC2 CTAs."""

    tile_m = 64
    source_tile_m = 128
    tile_n = 128
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2

    # Per-stage shared geometry (one K64 FP4 slice of the intermediate):
    # A payload M64 x 32B + A scale M64 x 4B + B payload N128 x 32B +
    # B scale N128 x 4B.
    a_payload_bytes = tile_m * 32
    a_scale_bytes = tile_m * 4
    b_payload_bytes = tile_n * 32
    sfb_bytes = tile_n * 4

    a_offset = 0
    sfa_offset = a_offset + a_payload_bytes
    b_offset = sfa_offset + a_scale_bytes
    sfb_offset = b_offset + b_payload_bytes
    stage_bytes = sfb_offset + sfb_bytes
    pipeline_bytes = stages * stage_bytes
    shared_bytes = pipeline_bytes
    shared_words = (shared_bytes + 3) // 4

    def __init__(
        self,
        *,
        source_tile_m: int = 128,
        deterministic_output: bool = False,
        prq2: bool = False,
        _compute_tile_m: int = 64,
    ):
        if _compute_tile_m not in (64, 128):
            raise ValueError("Private compute M must be 64 or 128")
        if _compute_tile_m == 128:
            if source_tile_m != 128 or not deterministic_output:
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
            self.b_offset = self.sfa_offset + self.a_scale_bytes
            self.sfb_offset = self.b_offset + self.b_payload_bytes
            self.stage_bytes = self.sfb_offset + self.sfb_bytes
            self.pipeline_bytes = self.stages * self.stage_bytes
            self.shared_bytes = self.pipeline_bytes
            self.shared_words = (self.shared_bytes + 3) // 4
        if source_tile_m not in (64, 128):
            raise ValueError(
                f"materialized phase 2 source_tile_m must be 64 or 128, got {source_tile_m}"
            )
        self.prq2 = bool(prq2)
        self.prq1 = False  # P1 seeds (set_prq1); compile-time
        self.p1_codebook = "dual32"  # P1 seed codebook (set_prq1)
        self.prq3 = False  # P3 seeds (set_prq3); compile-time
        self.prq3_chunks = 0  # P3 window bytes / 16 (set_prq3)
        self.prq3_units = 0  # P3 K64 slices per row (set_prq3)
        self.prq2_small_g16 = 0  # P2 G32/G16: G / 16 (set_prq2_small_groups)
        self.prq2_small_units = 0  # P2 G32/G16: K64 units per row (I / 64)
        self.prq3_small_g16 = 0  # P3 G32/G16: G / 16 (set_prq3_small_groups)
        self.prq1_small_g16 = 0  # P1 G32/G16: G / 16 (set_prq1_small_groups)
        self.prq1_small_halves = 0  # P1 G32/G16: K64 halves per row (I / 64)
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.deterministic_output = bool(deterministic_output)
        if self.prq2:
            # A ring of K64 stages and two seed slots of 128-byte row lines for
            # the task's 128 weight rows (see prq_staging).
            # Two CTAs per SM must fit in 100 KB.
            self.prq2_chunks, self.prq2_slots, self.stages = _prq2_pipeline(
                False, self.tile_m, phase=2
            )
            self.a_offset = 0
            self.sfa_offset = self.a_payload_bytes
            self.stage_bytes = self.sfa_offset + self.a_scale_bytes
            self.prq2_slot_bytes = prq2_slot_bytes(self.prq2_chunks)
            # A seed block joins the cp.async group of the A slice issued with it,
            # ring - 1 slices ahead; it must land before its first slice, so
            # ring - 1 <= chunks * (slots - 1).
            # Rows start up to chunks - 2 units after a window boundary (odd K128),
            # so window w is first read at slice w * chunks - (chunks - 2).
            self.prq2_g64_units = 0
            self.set_prq2_k_parity(odd=False)
            self.b_offset = self.stages * self.stage_bytes
            self.pipeline_bytes = self.b_offset + self.prq2_slots * self.prq2_slot_bytes
            self.shared_bytes = self.pipeline_bytes
            self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq2_fc2_g64(self, k64_units: int):
        """Compile for FC2 G64 scales (one per K64 unit) and K = 64 * k64_units
        (Gemma 4 I 704 = 11 units): rows start up to chunks - 1 units after a
        window boundary when the unit count is odd."""
        self._check_layout_open()
        if not self.prq2:
            raise ValueError("FC2 G64 requires PRQ2 weights")
        self.prq2_g64_units = int(k64_units)
        if self.prq3:
            # P3: the same windows; set_prq3 already took the I/64 unit count (rows
            # start 8-byte aligned when it is odd).
            if self.prq2_g64_units != self.prq3_units:
                raise ValueError("P3 FC2 G64 needs set_prq3 with the same K/64")
            return
        if self.prq1:
            # P1: 8-byte halves (K64 each); slots keep 16 scale bytes per row.
            self.prq2_slot_bytes = prq1_half_slot_bytes(self.prq2_chunks)
            self.pipeline_bytes = self.b_offset + self.prq2_slots * self.prq2_slot_bytes
            self.shared_bytes = self.pipeline_bytes
            self.shared_words = (self.shared_bytes + 3) // 4
            self.prq2_max_ring = prq1_half_max_ring(
                self.prq2_g64_units, self.prq2_chunks, self.prq2_slots
            )
            assert self.stages <= self.prq2_max_ring
            return
        self.prq2_max_ring = (
            self.prq2_chunks * (self.prq2_slots - 1) - (self.prq2_chunks - 1) + 1
        )
        assert self.stages <= self.prq2_max_ring

    def set_prq1(self, codebook: str = "dual32"):
        """Compile for P1 (PRQ1) seeds (see Nvfp4MaterializedPhase1Kernel.set_prq1).
        Call right after construction, then set_prq2_k_parity(odd=..., k128_tiles=I/128)."""
        self._check_layout_open()
        if not self.prq2:
            raise ValueError("P1 (PRQ1) seeds require the PRQ2 phase pipeline")
        if self.prq2_g64_units:
            raise ValueError("call set_prq1 before set_prq2_fc2_g64")
        self.prq1 = True
        self.p1_codebook = codebook

    def set_prq3(self, k64_units: int):
        """Compile for P3 (PRQ3) seeds (see Nvfp4MaterializedPhase1Kernel.set_prq3),
        K = I = 64 * k64_units.  Call right after construction, then
        set_prq2_fc2_g64 for FC2 G64; set_prq2_k_parity is not needed."""
        self._check_layout_open()
        if not self.prq2 or self.prq1:
            raise ValueError(
                "P3 (PRQ3) seeds require the PRQ2 phase pipeline without P1"
            )
        if self.prq2_g64_units:
            raise ValueError("call set_prq3 before set_prq2_fc2_g64")
        self.prq3 = True
        self.prq2_k_odd = False
        self.prq3_units = int(k64_units)
        self.prq3_chunks, self.prq2_slots, self.stages, self.prq2_max_ring = (
            prq3_pipeline(
                self.prq3_units, False, self.stage_bytes, self.stages, self.prq2_slots
            )
        )
        self.prq2_slot_bytes = prq2_slot_bytes(self.prq3_chunks)
        self.b_offset = self.stages * self.stage_bytes
        self.pipeline_bytes = self.b_offset + self.prq2_slots * self.prq2_slot_bytes
        self.shared_bytes = self.pipeline_bytes
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq3_small_groups(self, group_size: int):
        """Compile for P3 G32/G16 FC2 scales (see the phase 1 kernel); K = I = 64 *
        prq3_units from set_prq3 (odd for I % 128 == 64).  Call after set_prq3,
        without set_prq2_fc2_g64."""
        self._check_layout_open()
        if (
            not self.prq3
            or self.prq2_g64_units
            or int(group_size) not in (16, 32, 64, 256)
        ):
            raise ValueError(
                "P3 FC2 scales need set_prq3, no FC2 G64, and G16, G32, G64 or G256"
            )
        self.prq3_small_g16 = int(group_size) // 16
        _, slots, stages = _prq2_pipeline(False, self.tile_m, phase=2)
        self.prq3_chunks, self.prq2_slots, self.stages, self.prq2_max_ring = (
            prq3_small_group_pipeline(
                self.prq3_units, False, self.stage_bytes, stages, slots, int(group_size)
            )
        )
        self.prq2_slot_bytes = prq3_small_group_slot_bytes(
            self.prq3_chunks, int(group_size)
        )
        self.b_offset = self.stages * self.stage_bytes
        self.pipeline_bytes = self.b_offset + self.prq2_slots * self.prq2_slot_bytes
        self.shared_bytes = self.pipeline_bytes
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq2_small_groups(self, group_size: int, k64_units: int):
        """Compile for P2 G32/G16 FC2 scales (see the phase 1 kernel) and K = I =
        64 * k64_units (an odd count, e.g. Gemma 4 I 704 = 11, shifts rows by up to
        chunks - 1 units).  Call after set_prq2_k_parity."""
        self._check_layout_open()
        if (
            not self.prq2
            or self.prq1
            or self.prq3
            or self.prq2_g64_units
            or int(group_size) not in (16, 32, 64, 256)
        ):
            raise ValueError(
                "scales need the P2 phase pipeline and G16, G32, G64 or G256"
            )
        self.prq2_small_g16 = int(group_size) // 16
        self.prq2_small_units = int(k64_units)
        self.prq2_slot_bytes = prq2_small_group_slot_bytes(
            self.prq2_chunks, int(group_size)
        )
        if self.prq2_small_units % 2:
            self.prq2_max_ring = (
                self.prq2_chunks * (self.prq2_slots - 1) - (self.prq2_chunks - 1) + 1
            )
        seed_bytes = self.prq2_slots * self.prq2_slot_bytes
        self.stages = min(self.stages, self.prq2_max_ring)
        while (
            self.stages > 2
            and self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT
        ):
            self.stages -= 1
        if self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT:
            raise ValueError(
                "no P2 G32/G16 phase-2 layout fits the shared memory limit"
            )
        self.b_offset = self.stages * self.stage_bytes
        self.pipeline_bytes = self.b_offset + seed_bytes
        self.shared_bytes = self.pipeline_bytes
        self.shared_words = (self.shared_bytes + 3) // 4

    def set_prq1_small_groups(self, group_size: int, k64_units: int):
        """Compile for P1 G32/G16 FC2 scales (see the phase 1 kernel), K = I = 64 *
        k64_units (odd for Gemma 4 I 704).  Call after set_prq1 and
        set_prq2_k_parity, without set_prq2_fc2_g64."""
        self._check_layout_open()
        if (
            not self.prq1
            or self.prq3
            or self.prq2_g64_units
            or int(group_size) not in (16, 32, 64, 256)
        ):
            raise ValueError(
                "P1 scales need the P1 phase pipeline and G16, G32, G64 or G256"
            )
        self.prq1_small_g16 = int(group_size) // 16
        self.prq1_small_halves = int(k64_units)
        self.prq2_slot_bytes = prq1_small_group_slot_bytes(
            self.prq2_chunks, int(group_size)
        )
        self.prq2_max_ring = prq1_half_max_ring(
            self.prq1_small_halves, self.prq2_chunks, self.prq2_slots
        )
        seed_bytes = self.prq2_slots * self.prq2_slot_bytes
        self.stages = min(self.stages, self.prq2_max_ring)
        while (
            self.stages > 2
            and self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT
        ):
            self.stages -= 1
        if self.stages * self.stage_bytes + seed_bytes > PRQ3_SHARED_LIMIT:
            raise ValueError(
                "no P1 G32/G16 phase-2 layout fits the shared memory limit"
            )
        self.b_offset = self.stages * self.stage_bytes
        self.pipeline_bytes = self.b_offset + seed_bytes
        self.shared_bytes = self.pipeline_bytes
        self.shared_words = (self.shared_bytes + 3) // 4

    prq_w2s = False  # W2-s A4 prefill scales (set_prq_w2s)

    def _check_layout_open(self):
        # set_prq_w2s places the W2-s table after the final layout; a later
        # layout setter would recompute shared_bytes without it.
        if getattr(self, "_w2s_layout_final", False):
            raise RuntimeError("call set_prq_w2s after every other PRQ setter")

    def set_prq_w2s(self):
        """Compile the W2-s block scales (prq_staging.prq_w2s_sfb) with G = down_alpha[E + e].
        Call after every other PRQ setter: the table goes after the final shared layout."""
        self._check_layout_open()  # a second call would add a second table
        if not self.prq2:
            raise ValueError("W2-s needs the PRQ phase pipeline")
        self.prq_w2s = True
        self.w2s_table_offset = (self.shared_bytes + 15) // 16 * 16
        self.shared_bytes = self.w2s_table_offset + W2S_TABLE_BYTES
        self.shared_words = (self.shared_bytes + 3) // 4
        self._w2s_layout_final = True

    def set_prq2_k_parity(self, *, odd: bool, k128_tiles: int | None = None):
        """Compile for an odd K128 count (see Nvfp4MaterializedPhase1Kernel)."""
        self._check_layout_open()
        if self.prq3:
            return  # P3 row shifts come from K (set_prq3)
        self.prq2_k_odd = bool(odd)
        if self.prq1:
            if k128_tiles is None:
                raise ValueError("P1 (PRQ1) set_prq2_k_parity needs k128_tiles")
            self.prq2_max_ring = prq1_max_ring(
                int(k128_tiles), self.prq2_chunks, self.prq2_slots
            )
            halves = self.prq2_g64_units or self.prq1_small_halves
            if halves:
                self.prq2_max_ring = prq1_half_max_ring(
                    halves, self.prq2_chunks, self.prq2_slots
                )
            assert self.stages <= self.prq2_max_ring
            return
        # FC2 G64 and an odd K64 count of G32/G16 shift rows by up to chunks - 1
        # units (set_prq2_fc2_g64, set_prq2_small_groups): keep that ring.
        if self.prq2_g64_units or self.prq2_small_units % 2:
            shift_slack = self.prq2_chunks - 1
        else:
            shift_slack = self.prq2_chunks - 2 if odd else 0
        self.prq2_max_ring = self.prq2_chunks * (self.prq2_slots - 1) - shift_slack + 1
        assert self.stages <= self.prq2_max_ring

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        down_b: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.recast_tensor(intermediate_u32, cutlass.Uint32),
            cute.recast_tensor(down_b, cutlass.Uint32),
            sfb_down,
            scatter_output,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            down_alpha,
            intermediate_tiles,
            output_n128_tiles,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.jit
    def _stage_slice(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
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
        b_base = stage_base + Int32(self.b_offset)
        sfb_base = stage_base + Int32(self.sfb_offset)

        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(16)

        # A payload: 64 rows x two 16-byte vectors per K64 slice, gathered
        # from the materialized row-major payload plane.  Pool-scaled
        # physical-row offsets stay Int64 (2^31/stride rows).
        for i in cutlass.range_constexpr(
            (self.tile_m * 2 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < a_rows * Int32(2):
                row = idx >> Int32(1)
                vec = idx & Int32(1)
                src_word = (
                    Int64(physical_row_base + row) * Int64(words_per_row)
                    + Int64((k64_slice >> Int32(1)) * Int32(16))
                    + Int64((k64_slice & Int32(1)) * Int32(8))
                    + Int64(vec * Int32(4))
                )
                cp_async4_shared_global(
                    a_base + row * Int32(32) + (vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                )

        # One packed K64 scale word per row, gathered from the materialized
        # scale plane [slice][row][2].
        if tid < a_rows:
            sf_plane = Int64(rows_capacity) * Int64(words_per_row)
            sf_word = (
                sf_plane
                + Int64(k64_slice >> Int32(1)) * Int64(rows_capacity) * Int64(2)
                + Int64(physical_row_base + tid) * Int64(2)
                + Int64(k64_slice & Int32(1))
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_word),
            )

        if cutlass.const_expr(self.prq2):
            pass  # seeds arrive in row blocks (_stage_prq2_block)
        else:
            # B payload: the published down payload is [E][K][I/2 bytes] with the
            # contraction (intermediate) dim contiguous, so each hidden output
            # row's K64 slice is 32 contiguous bytes.  Pool-scaled weight-row
            # offsets stay Int64.
            expert_row_base = (
                Int64(expert_idx) * Int64(output_n128_tiles) * Int64(self.tile_n)
            )
            row_base = expert_row_base + Int64(output_tile) * Int64(self.tile_n)
            down_row_words = intermediate_tiles * Int32(16)
            for i in cutlass.range_constexpr(
                (self.tile_n * 2 + self.threads_per_cta - 1) // self.threads_per_cta
            ):
                idx = tid + Int32(i * self.threads_per_cta)
                if idx < Int32(self.tile_n * 2):
                    row = idx >> Int32(1)
                    vec = idx & Int32(1)
                    src_word = (
                        # row_base is a weight-row index; scale it into words
                        # before combining with the intra-row word offsets.
                        row_base * Int64(down_row_words)
                        + Int64(row) * Int64(down_row_words)
                        + Int64(k64_slice * Int32(8))
                        + Int64(vec * Int32(4))
                    )
                    cp_async4_shared_global(
                        b_base + row * Int32(32) + (vec << Int32(4)),
                        get_ptr_as_int64(down_b_u32, src_word),
                    )

            # One packed K64 scale word per hidden row, gathered from the
            # published F8_128x4-swizzled sfb_down plane (one padded plane per
            # expert; the expert stride is the padded plane size).
            if tid < Int32(self.tile_n):
                sfb_atom_bytes = Int64(intermediate_tiles * Int32(2)) * Int64(512)
                # Publisher planes are compact: each expert holds
                # output_n128_tiles padded 128-row atoms of sfb_atom_bytes.
                sfb_expert_stride = Int64(output_n128_tiles) * sfb_atom_bytes
                n_local = output_tile * Int32(self.tile_n) + tid
                sf_src = (
                    Int64(expert_idx) * sfb_expert_stride
                    + Int64(n_local >> Int32(7)) * sfb_atom_bytes
                    + Int64(k64_slice * Int32(512))
                    + Int64(((n_local & Int32(127)) % Int32(32)) * Int32(16))
                    + Int64(((n_local & Int32(127)) >> Int32(5)) * Int32(4))
                )
                cp_async_u32_shared_global(
                    sfb_base + (tid << Int32(2)),
                    get_ptr_as_int64(sfb_down, sf_src),
                )

    @cute.jit
    def _stage_prq2_block(
        self,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        block: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
    ):
        row_base = (
            Int64(expert_idx) * Int64(output_n128_tiles) + Int64(output_tile)
        ) * Int64(128)
        if cutlass.const_expr(self.prq3_small_g16 > 0):
            # P3 G32/G16: I/64 slices, the scale words of the window's slices.
            stage_prq3_seed_window_small_groups(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                Int32(self.prq3_units),
                self.prq3_small_g16,
                Int32(128),
                block,
                self.prq3_chunks,
                tid,
            )
        elif cutlass.const_expr(self.prq3):
            # P3: aligned memory windows; FC2 G64 (I/64 slices and scales) or G128.
            g64 = self.prq2_g64_units > 0
            stage_prq3_seed_window(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                Int32(self.prq2_g64_units) if g64 else intermediate_tiles * Int32(2),
                Int32(self.prq2_g64_units) if g64 else intermediate_tiles,
                1 if g64 else 2,
                Int32(128),
                block,
                self.prq3_chunks,
                tid,
            )
        elif cutlass.const_expr(self.prq1_small_g16 > 0):
            # P1 G32/G16: rows of I/64 halves, the window's scale words per row.
            stage_prq1_seed_block_small_groups(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                Int32(self.prq1_small_halves),
                self.prq1_small_g16,
                Int32(128),
                block,
                self.prq2_chunks,
                tid,
            )
        elif cutlass.const_expr(self.prq1 and self.prq2_g64_units > 0):
            # P1 FC2 G64: rows of I/64 8-byte halves, one G64 scale per half.
            stage_prq1_seed_block_halves(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                Int32(self.prq2_g64_units),
                block,
                self.prq2_chunks,
                tid,
            )
        elif cutlass.const_expr(self.prq2_small_g16 > 0):
            # P2 G32/G16: I/64 units per row, the window's scale words per row.
            stage_prq2_seed_block_small_groups(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                Int32(self.prq2_small_units),
                self.prq2_small_g16,
                Int32(128),
                block,
                self.prq2_chunks,
                tid,
            )
        elif cutlass.const_expr(self.prq1):
            # P1: units = scale groups = K128 tiles per row (I/8 bytes per row).
            stage_prq2_seed_block_units(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                intermediate_tiles,
                intermediate_tiles,
                1,
                Int32(128),
                block,
                self.prq2_chunks,
                tid,
            )
        elif cutlass.const_expr(self.prq2_g64_units > 0):
            stage_prq2_seed_block_units(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                Int32(self.prq2_g64_units),
                Int32(self.prq2_g64_units),
                1,
                Int32(128),
                block,
                self.prq2_chunks,
                tid,
            )
        else:
            stage_prq2_seed_block(
                down_b_u32,
                sfb_down,
                smem_base
                + Int32(self.b_offset)
                + (block % Int32(self.prq2_slots)) * Int32(self.prq2_slot_bytes),
                row_base,
                intermediate_tiles,
                block,
                self.prq2_chunks,
                tid,
                self.prq2_k_odd,
            )

    @cute.jit
    def _mma_block(
        self,
        blk: cutlass.Constexpr[int],
        a_base: Int32,
        sfa_base: Int32,
        lane: Int32,
        c: Int32,
        facc,
        b_lo,
        b_hi,
        sfb_w,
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
            fragment = facc[blk][g]
            d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                fragment[0],
                fragment[1],
                fragment[2],
                fragment[3],
                a_frag[0],
                a_frag[1],
                a_frag[2],
                a_frag[3],
                b_lo[g],
                b_hi[g],
                sfa_w,
                sfb_w[g],
            )
            fragment[0] = d0
            fragment[1] = d1
            fragment[2] = d2
            fragment[3] = d3

    @cute.jit
    def _prq2_k_loop(
        self,
        ring: cutlass.Constexpr[int],
        ring_rows: cutlass.Constexpr[int],
        intermediate_u32,
        down_b_u32,
        sfb_down,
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
        rows_capacity,
        intermediate_tiles,
        output_n128_tiles,
        facc,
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
        intermediate_k64_tiles = intermediate_tiles * Int32(2)
        num_windows = prq2_window_count(intermediate_tiles, self.prq2_chunks)
        if cutlass.const_expr(self.prq2_g64_units > 0):
            # FC2 G64: K = 64 * units (a half last K128 unit of the intermediate
            # is never read).
            intermediate_k64_tiles = Int32(self.prq2_g64_units)
            num_windows = prq2_unit_window_count(
                intermediate_k64_tiles, self.prq2_chunks
            )
        if cutlass.const_expr(self.prq2_small_g16 > 0):
            # P2 G32/G16: K = 64 * units (odd for I % 128 == 64).
            intermediate_k64_tiles = Int32(self.prq2_small_units)
            num_windows = prq2_unit_window_count(
                intermediate_k64_tiles, self.prq2_chunks
            )
        if cutlass.const_expr(self.prq3_small_g16 > 0):
            # P3 G32/G16: K = 64 * units (odd for I % 128 == 64).
            intermediate_k64_tiles = Int32(self.prq3_units)
        # K64 slices per seed window: chunks (P2), 2 * chunks (P1: a unit is K128).
        window_slices = self.prq2_chunks * (2 if self.prq1 else 1)
        if cutlass.const_expr(self.prq1_small_g16 > 0):
            # P1 G32/G16: K = 64 * halves, windows of 2 * chunks halves.
            intermediate_k64_tiles = Int32(self.prq1_small_halves)
        if cutlass.const_expr(self.prq3):
            num_windows = prq3_window_count(intermediate_k64_tiles, self.prq3_chunks)
        elif cutlass.const_expr(self.prq1_small_g16 > 0):
            num_windows = prq2_unit_window_count(
                intermediate_k64_tiles, 2 * self.prq2_chunks
            )
        elif cutlass.const_expr(self.prq1 and self.prq2_g64_units > 0):
            num_windows = prq2_unit_window_count(
                intermediate_k64_tiles, 2 * self.prq2_chunks
            )
        elif cutlass.const_expr(self.prq1):
            num_windows = prq2_unit_window_count(intermediate_tiles, self.prq2_chunks)
        for b in cutlass.range_constexpr(self.prq2_slots - 1):
            if Int32(b) < num_windows:
                self._stage_prq2_block(
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    Int32(b),
                    intermediate_tiles,
                    output_n128_tiles,
                )
        for s in cutlass.range_constexpr(ring - 1):
            if Int32(s) < intermediate_k64_tiles:
                self._stage_slice(
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    Int32(s),
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    a_rows,
                    ring,
                    ring_rows,
                )
            cute.arch.cp_async_commit_group()
        k64_slice = Int32(0)
        while k64_slice < intermediate_k64_tiles:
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
                            down_b_u32,
                            sfb_down,
                            smem_base,
                            tid,
                            expert_idx,
                            output_tile,
                            next_block,
                            intermediate_tiles,
                            output_n128_tiles,
                        )
            else:
                if k64_slice % Int32(window_slices) == Int32(0):
                    next_block = k64_slice // Int32(window_slices) + Int32(
                        self.prq2_slots - 1
                    )
                    if next_block < num_windows:
                        self._stage_prq2_block(
                            down_b_u32,
                            sfb_down,
                            smem_base,
                            tid,
                            expert_idx,
                            output_tile,
                            next_block,
                            intermediate_tiles,
                            output_n128_tiles,
                        )
            next_slice = k64_slice + Int32(ring - 1)
            if next_slice < intermediate_k64_tiles:
                self._stage_slice(
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    next_slice,
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    a_rows,
                    ring,
                    ring_rows,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(ring - 1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            b_lo = cute.make_rmem_tensor((4,), Uint32)
            b_hi = cute.make_rmem_tensor((4,), Uint32)
            sfb_w = cute.make_rmem_tensor((4,), Uint32)
            if cutlass.const_expr(self.prq3_small_g16 > 0):
                prq3_b_fragments_small_groups(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_k64_tiles,
                    self.prq3_small_g16,
                    Int32(128),
                    k64_slice,
                    self.prq3_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                )
            elif cutlass.const_expr(self.prq3):
                prq3_b_fragments(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_k64_tiles,
                    intermediate_k64_tiles
                    if self.prq2_g64_units > 0
                    else intermediate_tiles,
                    1 if self.prq2_g64_units > 0 else 2,
                    Int32(128),
                    k64_slice,
                    self.prq3_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                )
            elif cutlass.const_expr(self.prq1_small_g16 > 0):
                prq1_b_fragments_small_groups(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_k64_tiles,
                    self.prq1_small_g16,
                    Int32(128),
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                    self.p1_codebook,
                )
            elif cutlass.const_expr(self.prq1 and self.prq2_g64_units > 0):
                prq1_b_fragments_halves(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_k64_tiles,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                    self.p1_codebook,
                )
            elif cutlass.const_expr(self.prq1):
                prq1_b_fragments(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_tiles,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                    Int32(128),
                    self.p1_codebook,
                )
            elif cutlass.const_expr(self.prq2_small_g16 > 0):
                prq2_b_fragments_small_groups(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_k64_tiles,
                    self.prq2_small_g16,
                    Int32(128),
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                )
            elif cutlass.const_expr(self.prq2_g64_units > 0):
                prq2_b_fragments_units(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_k64_tiles,
                    intermediate_k64_tiles,
                    1,
                    Int32(128),
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                )
            else:
                prq2_b_fragments(
                    smem_base + Int32(self.b_offset),
                    self.prq2_slots,
                    self.prq2_slot_bytes,
                    intermediate_tiles,
                    k64_slice,
                    self.prq2_chunks,
                    warp_idx,
                    lane,
                    b_lo,
                    b_hi,
                    sfb_w,
                    self.prq2_k_odd,
                )
            if cutlass.const_expr(self.prq_w2s):
                prq_w2s_sfb(
                    sfb_w,
                    smem_base + Int32(self.w2s_table_offset),
                    self.prq2_small_g16 == 0
                    and self.prq1_small_g16 == 0
                    and self.prq3_small_g16 == 0,
                )
            for blk in cutlass.range_constexpr(min(self.tile_m, ring_rows) // 16):
                if Int32(blk * 16) < valid_rows:
                    self._mma_block(
                        blk, a_base, sfa_base, lane, c, facc, b_lo, b_hi, sfb_w
                    )
            cute.arch.sync_threads()
            k64_slice += Int32(1)

    @cute.jit
    def _run_task(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_alpha: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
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
                intermediate_u32,
                down_b_u32,
                sfb_down,
                smem_base,
                tid,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                Int32(0),
                rows_capacity,
                intermediate_tiles,
                output_n128_tiles,
                a_rows,
                0,
                0,
            )
            cute.arch.cp_async_commit_group()

        # Each warp owns M64 (four M16 blocks) x N32 (four n8 groups).
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.tile_m // 16)
        )
        for blk in cutlass.range_constexpr(self.tile_m // 16):
            for nt in cutlass.range_constexpr(4):
                facc[blk][nt].fill(0.0)

        if cutlass.const_expr(self.prq2):
            # Short tiles use a deeper A ring in the same bytes (8 stages of 32 rows).
            # GB10, top-9 routed layer N 8-128: 3 -> 8 stages is 11-13% faster; 12 stages gain
            # nothing more.  Two K-loop instances only: each one adds compile memory.
            # W2-s: G is row 1 of the alpha's A4 global block (only W2-s weights have it).
            w2s_g = cutlass.Float32(0.0)
            if cutlass.const_expr(self.prq_w2s):
                w2s_g = down_alpha[expert_idx + Int32(down_alpha.shape[0])].to(
                    cutlass.Float32
                )
            if a_rows <= Int32(32):
                self._prq2_k_loop(
                    min(
                        8,
                        self.prq2_max_ring,
                        self.stages * self.stage_bytes // (32 * 36),
                    ),
                    32,
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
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
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    facc,
                    w2s_g,
                )
            else:
                self._prq2_k_loop(
                    self.stages,
                    self.tile_m,
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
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
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                    facc,
                    w2s_g,
                )
        else:
            intermediate_k64_tiles = intermediate_tiles * Int32(2)
            k64_slice = Int32(0)
            while k64_slice < intermediate_k64_tiles:
                stage = k64_slice & Int32(1)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                b_base = stage_base + Int32(self.b_offset)
                sfb_base = stage_base + Int32(self.sfb_offset)

                next_slice = k64_slice + Int32(1)
                if next_slice < intermediate_k64_tiles:
                    self._stage_slice(
                        intermediate_u32,
                        down_b_u32,
                        sfb_down,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        next_slice,
                        rows_capacity,
                        intermediate_tiles,
                        output_n128_tiles,
                        a_rows,
                        0,
                        0,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

                # MMA fragment addressing (see nvfp4_mma_m16n8k64_f32_e2m1):
                # A reg r nib n: row = q + 8*(r%2), k = 32*(r//2) + 8*c + n.
                # B reg j nib n: row = q, k = 32*j + 8*c + n.  Staged K64 rows
                # are 32 linear bytes; the lane's c selects the 4-byte k group
                # within the half and the register selects the half.  The B row
                # for n8 group g is 8*(4*warp + g) + q — pinned by the MMA
                # fragment probes.
                b_lo = cute.make_rmem_tensor((4,), Uint32)
                b_hi = cute.make_rmem_tensor((4,), Uint32)
                sfb_w = cute.make_rmem_tensor((4,), Uint32)
                for g in cutlass.range_constexpr(4):
                    b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    b_lo[g] = ld_shared_u32(b_base + b_row * Int32(32) + Int32(4) * c)
                    b_hi[g] = ld_shared_u32(
                        b_base + b_row * Int32(32) + Int32(4) * c + Int32(16)
                    )
                    sfb_col = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + (
                        lane >> Int32(2)
                    )
                    sfb_w[g] = ld_shared_u32(sfb_base + (sfb_col << Int32(2)))

                for blk in cutlass.range_constexpr(self.tile_m // 16):
                    self._mma_block(
                        blk, a_base, sfa_base, lane, c, facc, b_lo, b_hi, sfb_w
                    )

                cute.arch.sync_threads()
                k64_slice += Int32(1)

        # Drain the final (possibly empty) committed group before the task
        # loop reuses the shared pipeline region.
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        scatter_n = Int32(scatter_output.shape[1])
        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        # down_scale = down_alpha[e]: the monolithic NVFP4 kernel applies only
        # the weight dequant alpha at FC2 (the a2 global scale is already
        # folded into the materialized SFA2 plane).
        down_scale = down_alpha[expert_idx].to(cutlass.Float32)
        col_base = (
            output_tile * Int32(self.tile_n) + warp_idx * Int32(32) + (c << Int32(1))
        )
        for nt in cutlass.range_constexpr(4):
            col = col_base + Int32(nt * 8)
            for blk in cutlass.range_constexpr(self.tile_m // 16):
                fragment = facc[blk][nt]
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                if row_lo < valid_rows:
                    phys_row = physical_row_base + row_lo
                    tok = token_map[phys_row].to(Int32)
                    scale = down_scale * token_weights[phys_row].to(cutlass.Float32)
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(
                                scale * fragment[0], scale * fragment[1]
                            ),
                        )
                    else:
                        scatter_add_bf16x2(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            scale * fragment[0],
                            scale * fragment[1],
                        )
                if row_hi < valid_rows:
                    phys_row = physical_row_base + row_hi
                    tok = token_map[phys_row].to(Int32)
                    scale = down_scale * token_weights[phys_row].to(cutlass.Float32)
                    if cutlass.const_expr(self.deterministic_output):
                        st_global_u32(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            pack_f32x2_to_bfloat2(
                                scale * fragment[2], scale * fragment[3]
                            ),
                        )
                    else:
                        scatter_add_bf16x2(
                            get_ptr_as_int64(
                                scatter_output,
                                Int64(tok) * Int64(scatter_n) + Int64(col),
                            ),
                            scale * fragment[2],
                            scale * fragment[3],
                        )

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        down_b_u32: cute.Tensor,
        sfb_down: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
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
        task_tail = source_m_tiles * Int32(self.source_halves) * output_n128_tiles
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = task_slot % output_n128_tiles
            source_half = task_slot // output_n128_tiles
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
            valid_rows = cutlass.min(valid_rows, Int32(self.tile_m))
            valid_rows = cutlass.max(valid_rows, Int32(0))
            if valid_rows > Int32(0):
                self._run_task(
                    intermediate_u32,
                    down_b_u32,
                    sfb_down,
                    scatter_output,
                    token_map,
                    token_weights,
                    down_alpha,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    output_n128_tiles,
                )
            task_slot += Int32(gdimz)


__all__ = ["Nvfp4MaterializedPhase2Kernel"]
