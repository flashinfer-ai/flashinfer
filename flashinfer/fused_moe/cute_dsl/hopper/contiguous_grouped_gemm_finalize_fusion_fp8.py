# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Kernel structure adapted from FlashInfer's SM90 MoE GEMM2
# (contiguous_grouped_gemm_finalize_fusion.py) and the NVIDIA CUTLASS CuTe-DSL
# example examples/python/CuTeDSL/hopper/dense_gemm_persistent.py (BSD-3-Clause).

"""SM90 FP8 contiguous grouped GEMM with fused MoE finalize (MoE GEMM2).

For each valid permuted row ``r`` of expert ``e`` (``moe_sort`` layout, tile 128)
with ``permuted_idx_to_expanded_idx[r] = token * topk + slot``:

    out[token, :] += token_final_scales[token, slot] * a_scale[r] * w2_scale[e, :]
                     * (A[r] @ W2[e].T)

Each row's term is scaled in FP32, rounded to BF16 and added to ``out`` with BF16
atomics, so the routes of a token are summed in BF16, in no fixed order. ``out`` is
zeroed inside the kernel and needs no initialization.

- A prep kernel resets the zeroing counters and writes each permuted row's token
  (-1 if invalid) and row scale; the persistent main kernel (1 x 2 clusters, 384
  threads) follows it.
- Producer warpgroup: warp 0 multicasts A to the CTA pair by TMA. For K > 512 it
  also loads each CTA's own B tile on the same pipeline; for K <= 512 warp 3
  keeps the whole-K B tile of the current (expert, N tile) resident in SMEM. The
  metadata warps stage row tokens, row scales and column scales, and zero each
  column group of ``out`` before the consumers reduce into it.
- Two consumer warpgroups take turns on the tensor cores: each computes a whole
  128 x 128 tile while the other runs its epilogue. FP8 WGMMA keeps its FP32
  accumulator fragment across the K loop (no periodic accumulation in separate
  FP32 registers). The epilogue scales, packs to BF16, regroups each warp's
  values in shared memory so that each lane holds eight consecutive BF16 columns
  of one output row, and adds them into ``out`` with vector BF16 atomics.
- Each cluster walks its work items one column group at a time (all its M tiles
  of a group before the next group), so the clusters work on about the same
  group and the slice of ``out`` being reduced into can stay in L2.
"""

import dataclasses
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .utils import (
    CacheHintSm90,
    gmem_i32,
    make_tma_atoms_and_tensors,
    pack_bf16x2,
)

# Shared by the kernel, its configuration and the op.
MOE_SORT_TILE = 128  # M tile
TILE_N = 128
TILE_K = 128
# CTAs per cluster along N; each A tile is multicast to the pair.
CLUSTER_N = 2
# Most column groups an output can have: the zeroing workspace holds two counters
# per group (shares claimed, shares done). On the resident-B path a group is 256
# columns, so H <= 16384 there.
MAX_COLUMN_GROUPS = 64
INT32_LIMIT = 2**31
# A resident B segment is identified by expert * SEGMENT_KEY_STRIDE + N tile.
SEGMENT_KEY_STRIDE = 4096
# Threads per CTA of the prep kernel (one permuted row each).
PREP_THREADS = 256
# Token rows per zeroing share.
ZERO_SHARE_ROWS = 32


@dsl_user_op
def _red_add_v4_bf16x2_pred_hint(
    addr, v0, v1, v2, v3, pred, policy, *, loc=None, ip=None
):
    """Predicated 16-byte BF16 add-reduction into global memory with an L2 cache
    hint (inline PTX: the CuTe DSL reduction ops take neither a predicate nor a
    cache hint)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(pred).ir_value(loc=loc, ip=ip),
            cutlass.Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "{\n .reg .pred p;\n setp.ne.b32 p, $5, 0;\n"
        " @p red.global.add.noftz.L2::cache_hint.v4.bf16x2"
        " [$0], {$1, $2, $3, $4}, $6;\n}",
        "l,r,r,r,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _stmatrix_x4(smem_addr, words):
    """stmatrix.x4 of four BF16x2 words; lane l passes the address of row l % 8 of
    matrix l // 8."""
    src = cute.make_rmem_tensor((4,), cutlass.Int32)
    for i in range(4):
        src[i] = words[i]
    dst = cute.make_tensor(
        cute.make_ptr(
            cutlass.Uint16, smem_addr, cute.AddressSpace.smem, assumed_align=16
        ),
        cute.make_layout(8),
    )
    cute.copy(
        cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), cutlass.Uint16
        ),
        cute.recast_tensor(src, cutlass.Uint16),
        dst,
    )


def _ld_shared_v4_b32(smem_addr):
    """ld.shared.v4.b32 at a 16-byte aligned shared-memory byte address."""
    ptr = cute.make_ptr(
        cutlass.Int32, smem_addr, cute.AddressSpace.smem, assumed_align=16
    )
    v = cute.TensorSSA(
        cute.arch.load(ptr, ir.VectorType.get([4], cutlass.Int32.mlir_type)),
        (4,),
        cutlass.Int32,
    )
    return [v[i] for i in range(4)]


def _ld_acquire_gpu(addr):
    """ld.acquire.gpu of one Int32 counter."""
    return cute.arch.load(gmem_i32(addr), cutlass.Int32, sem="acquire", scope="gpu")


@dataclasses.dataclass(frozen=True)
class Sm90Fp8FinalizeFusionConfig:
    """Compile-time configuration of
    Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel; one compiled kernel per
    distinct value."""

    topk: int
    # Whole-K B tile resident in SMEM (K <= 512); else A and B stream through one
    # ring.
    b_resident: bool
    # 128-wide k-tiles per resident B buffer (1 on the streaming path, unused
    # there).
    b_k_tiles: int
    # Resident-B path: 32-wide WGMMA k-blocks of the last k-tile that hold data
    # (else 0).
    last_k_blocks: int
    # N tiles per column group.
    group_n: int
    # Stages of the A ring (A + B ring when streaming).
    ab_stage: int
    # Stages of the metadata ring.
    meta_stage: int
    # Launch the main kernel with programmatic dependent launch: the prep kernel
    # has no early trigger, so the main kernel may start once all prep blocks have
    # exited; it uses the prep kernel's outputs after griddepcontrol_wait().
    enable_pdl: bool = True


def _group_width(b_resident: bool, num_tokens: int, hidden: int, l2_bytes: int) -> int:
    """N tiles per column group (G). All M tiles of a group run before the next
    group, so the output window being reduced into is T x 128 G BF16 values. The
    streaming path doubles G from CLUSTER_N while the doubled window still fits a
    third of L2 (up to 16 and up to the N-tile count); a wider group puts the
    cluster units that load the same A tile next to each other in the walk. The
    resident-B path uses one cluster unit per group (G = CLUSTER_N)."""
    if b_resident:
        return CLUSTER_N
    max_group_n = 16  # Widest column group on the streaming path.
    num_n = (hidden + TILE_N - 1) // TILE_N
    g = CLUSTER_N
    while (
        g < max_group_n
        and 2 * g <= num_n
        and num_tokens * (2 * g) * TILE_N * 2 <= l2_bytes // 3
    ):
        g *= 2
    return g


def select_config(
    num_tokens: int,
    topk: int,
    k: int,
    hidden: int,
    l2_bytes: int,
    enable_pdl: bool = True,
) -> Sm90Fp8FinalizeFusionConfig:
    """Kernel configuration for one call: topk and enable_pdl pass through,
    group_n and meta_stage also depend on T, H and the L2 size, and the rest
    follows from K."""
    k_tiles = (k + TILE_K - 1) // TILE_K
    # Resident-B path: the whole-K B tile, double-buffered, for up to 4 k-tiles
    # (K <= 512).
    b_resident = k_tiles <= 4
    b_k_tiles = k_tiles if b_resident else 1
    group_n = _group_width(b_resident, num_tokens, hidden, l2_bytes)
    # The metadata warps take tiles round robin (2 on the resident-B path, 3 when B
    # streams) and each must own whole stages, so the metadata ring depth is a multiple
    # of their count: 6 or 2 resident, 3 streaming.
    if b_resident:
        # The A ring (at most 8 stages) and the two resident B buffers share 192 KiB
        # of SMEM, 16 KiB per FP8 tile.
        tile_bytes = TILE_N * TILE_K
        ab_stage = min(8, (192 * 1024 - 2 * b_k_tiles * tile_bytes) // tile_bytes)
        # The metadata warps zero a column group's slice of out when their walk reaches
        # it, ahead of the consumers by up to about the ring depth; with a large live
        # output window (T x group columns, BF16) that early slice crowds L2, so the
        # ring is deep only while the window fits 40 % of L2.
        deep = num_tokens * group_n * TILE_N * 2 <= 0.4 * l2_bytes
        meta_stage = 6 if deep else 2
    else:
        ab_stage = 6  # Stages of the shared A + B ring.
        meta_stage = 3
    return Sm90Fp8FinalizeFusionConfig(
        topk=topk,
        b_resident=b_resident,
        b_k_tiles=b_k_tiles,
        # The streaming kernel reads K at launch: no K-dependent field, so every K
        # shares one compile.
        last_k_blocks=(k - TILE_K * (k_tiles - 1) + 31) // 32 if b_resident else 0,
        group_n=group_n,
        ab_stage=ab_stage,
        meta_stage=meta_stage,
        enable_pdl=enable_pdl,
    )


def unsupported_reason(
    config: Sm90Fp8FinalizeFusionConfig,
    num_tokens: int,
    permuted_m: int,
    hidden: int,
    k: int,
    num_experts: int,
) -> Optional[str]:
    """``None`` if the kernel supports the problem, else the reason it does not.

    ``config`` is ``select_config``'s result for the same problem; its ``topk``,
    ``b_resident`` and ``group_n`` enter the limits. ``permuted_m`` is the
    ``moe_sort`` row count P, ``hidden`` the output width H and ``k`` the
    intermediate size K.
    """
    topk = config.topk
    if k < 16 or k % 16:
        return f"K = {k} must be a positive multiple of 16 (16-byte TMA rows)"
    if hidden < 8 or hidden % 8:
        return f"H = {hidden} must be a positive multiple of 8 (16-byte output vectors)"
    if permuted_m <= 0 or permuted_m % MOE_SORT_TILE:
        return (
            f"permuted rows P = {permuted_m} must be a positive multiple of the "
            f"moe_sort tile {MOE_SORT_TILE}"
        )
    if num_experts < 1:
        return f"E = {num_experts} must be at least 1"
    if topk < 1:
        return f"topk = {topk} must be at least 1"
    n_tiles = (hidden + TILE_N - 1) // TILE_N
    n_groups = (n_tiles + config.group_n - 1) // config.group_n
    if n_groups > MAX_COLUMN_GROUPS:
        return (
            f"H = {hidden} needs {n_groups} column groups; the zeroing counters "
            f"hold {MAX_COLUMN_GROUPS}"
        )
    # 32-bit index arithmetic in the kernel: expanded indices (token * topk + slot),
    # the zeroing shares' row ranges (T rounded up to a share), the prep grid (P
    # rounded up to a block), column-scale offsets (expert * H + column), the weight
    # layout's expert stride (H * K elements), and, on the resident-B path, the
    # segment keys. Offsets into out are 64-bit.
    if (
        num_tokens * topk >= INT32_LIMIT
        or num_tokens + ZERO_SHARE_ROWS >= INT32_LIMIT
        or permuted_m + PREP_THREADS >= INT32_LIMIT
        or num_experts * hidden >= INT32_LIMIT
        or hidden * k >= INT32_LIMIT
        or (config.b_resident and num_experts * SEGMENT_KEY_STRIDE >= INT32_LIMIT)
    ):
        return (
            f"T = {num_tokens}, topk = {topk}, P = {permuted_m}, H = {hidden}, "
            f"K = {k}, E = {num_experts} overflow 32-bit indices"
        )
    # The work-item walk multiplies the M-tile count by the cluster units per row of
    # tiles and by the units per column group in 32-bit integers; leave room for
    # the cluster count that is added to the products. (Cluster index times M-tile
    # count needs no bound of its own: P < 2**31 and fewer than 128 clusters.)
    m_tiles = permuted_m // MOE_SORT_TILE
    units = max((n_tiles + CLUSTER_N - 1) // CLUSTER_N, config.group_n // CLUSTER_N)
    if m_tiles * units >= INT32_LIMIT // 2:
        return (
            f"P = {permuted_m}, H = {hidden}: {m_tiles} x {units} work items "
            "overflow the scheduler's 32-bit index"
        )
    return None


class Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel:
    """See the module docstring; one instance per ``Sm90Fp8FinalizeFusionConfig``.

    Neither entry (``wrapper`` for pointers, ``__call__`` for tensors) checks its
    arguments. The host wrapper
    ``sm90_fp8_contiguous_grouped_gemm_finalize_fusion`` validates dtypes, shapes,
    devices, contiguity and alignment, and applies ``unsupported_reason``."""

    @classmethod
    def can_implement(
        cls,
        config: Sm90Fp8FinalizeFusionConfig,
        num_tokens: int,
        permuted_m: int,
        hidden: int,
        k: int,
        num_experts: int,
    ) -> bool:
        """Whether the kernel supports the problem; ``unsupported_reason`` gives
        the reason when it does not."""
        return (
            unsupported_reason(config, num_tokens, permuted_m, hidden, k, num_experts)
            is None
        )

    def __init__(self, config: Sm90Fp8FinalizeFusionConfig):
        group_n = config.group_n
        # Output columns one warp zeroes per row (32 lanes x 8 BF16).
        self.zero_slice_cols = 256
        if (group_n * TILE_N) % self.zero_slice_cols != 0:
            raise ValueError(
                f"group_n={group_n}: fused zeroing works on whole "
                f"{self.zero_slice_cols}-column slices"
            )
        self.b_resident = config.b_resident
        self.b_k_tiles = config.b_k_tiles
        self.last_k_blocks = config.last_k_blocks
        self.topk = config.topk
        self.group_n = group_n
        self.ab_stage = config.ab_stage
        self.meta_stage = config.meta_stage
        self.cluster_n = CLUSTER_N
        self.enable_pdl = config.enable_pdl
        self.tile_m = MOE_SORT_TILE
        self.tile_n = TILE_N
        self.tile_k = TILE_K
        self.acc_dtype = cutlass.Float32
        self.threads = 384
        self.num_meta_warps = 2 if self.b_resident else 3
        # Registers per thread: warpgroup 0 (TMA producers, metadata warps) and the
        # two consumer warpgroups.
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        # Named barriers: consumer warpgroup 0 / 1 may issue its next tile's MMAs.
        self.wg0_mma_turn = pipeline.NamedBarrier(barrier_id=2, num_threads=256)
        self.wg1_mma_turn = pipeline.NamedBarrier(barrier_id=3, num_threads=256)
        self.prep_threads = PREP_THREADS
        self.zero_share_rows = ZERO_SHARE_ROWS
        # The N tile of a key stays below the stride: at most MAX_COLUMN_GROUPS
        # column groups of at most 16 N tiles each. unsupported_reason() bounds the
        # expert term.
        self.segment_key_stride = SEGMENT_KEY_STRIDE
        # BF16 elements per row of a warp's epilogue regrouping slice: 128 columns
        # plus 8 of padding (272 bytes).
        self.regroup_row_pitch = 128 + 8

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        out: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        permuted_idx_to_expanded_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        token_final_scales: cute.Tensor,
        a_scale: cute.Tensor,
        b_scale: cute.Tensor,
        zero_counters: cute.Tensor,
        row_token: cute.Tensor,
        row_scale: cute.Tensor,
        n_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """Tensor entry: builds the layouts and TMA atoms, then launches the prep
        kernel and the main kernel on ``stream``.

        :param a: Permuted rows (P, K, 1), FP8, K-major.
        :param b: Expert weights (H, K, E), FP8, K-major.
        :param out: Output (T, H), BF16, row-major; zeroed in the kernel.
        :param tile_idx_to_expert_idx: (P / 128,) Int32.
        :param tile_idx_to_mn_limit: (P / 128,) Int32.
        :param permuted_idx_to_expanded_idx: (P,) Int32; valid row ->
            token * topk + slot.
        :param num_non_exiting_tiles: (1,) Int32.
        :param token_final_scales: (T * topk,) Float32 router weights, [T, topk]
            row-major.
        :param a_scale: (P,) Float32.
        :param b_scale: (E * H,) Float32, [E, H] row-major.
        :param zero_counters: (2 * MAX_COLUMN_GROUPS,) Int32 workspace.
        :param row_token: (P,) Int32 workspace.
        :param row_scale: (P,) Float32 workspace.
        :param n_clusters: Clusters of the persistent grid.
        :param stream: CUDA stream of both launches.
        """
        permuted_m = cute.size(a, mode=[0])
        hidden = cute.size(b, mode=[0])
        num_tokens = cute.size(out, mode=[0])

        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        a_layout = utils.LayoutEnum.from_tensor(a)
        b_layout = utils.LayoutEnum.from_tensor(b)

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            a_layout.sm90_mma_major_mode(),
            b_layout.sm90_mma_major_mode(),
            self.acc_dtype,
            (1, 1, 1),
            tiler_mn=(64, self.tile_n),
        )

        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(a_layout, self.a_dtype, self.tile_k),
            self.a_dtype,
        )
        a_smem_layout_staged = cute.tile_to_shape(
            a_smem_layout_atom,
            (self.tile_m, self.tile_k, self.ab_stage),
            order=(0, 1, 2),
        )
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(b_layout, self.b_dtype, self.tile_k),
            self.b_dtype,
        )
        b_stages = 2 * self.b_k_tiles if self.b_resident else self.ab_stage
        b_smem_layout_staged = cute.tile_to_shape(
            b_smem_layout_atom, (self.tile_n, self.tile_k, b_stages), order=(0, 1, 2)
        )

        # A is multicast to the cluster pair; B is loaded per CTA.
        tma_atom_a, tma_tensor_a = make_tma_atoms_and_tensors(
            a, a_smem_layout_staged, (self.tile_m, self.tile_k), self.cluster_n
        )
        tma_atom_b, tma_tensor_b = make_tma_atoms_and_tensors(
            b, b_smem_layout_staged, (self.tile_n, self.tile_k), 1
        )

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            b_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, 2 * 2]
            meta_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.meta_stage * 2
            ]
            sTok: cute.struct.MemRange[cutlass.Int32, self.tile_m * self.meta_stage]
            sRs: cute.struct.MemRange[cutlass.Float32, self.tile_m * self.meta_stage]
            sCs: cute.struct.MemRange[cutlass.Float32, self.tile_n * self.meta_stage]
            sRegroup: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, 8 * 8 * self.regroup_row_pitch],
                128,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(a_smem_layout_staged)],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem_layout_staged)],
                1024,
            ]

        self.shared_storage = SharedStorage

        # The main kernel uses the prep kernel's outputs only after
        # griddepcontrol_wait().
        self.prep(
            zero_counters,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            token_final_scales,
            a_scale,
            row_token,
            row_scale,
            permuted_m,
        ).launch(
            grid=[(permuted_m + self.prep_threads - 1) // self.prep_threads, 1, 1],
            block=[self.prep_threads, 1, 1],
            stream=stream,
        )
        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tile_idx_to_expert_idx,
            num_non_exiting_tiles,
            row_token,
            row_scale,
            b_scale,
            out.iterator,
            zero_counters.iterator,
            tiled_mma,
            a_smem_layout_staged,
            b_smem_layout_staged,
            hidden,
            num_tokens,
        ).launch(
            grid=[self.cluster_n, n_clusters, 1],
            block=[self.threads, 1, 1],
            cluster=(self.cluster_n, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        return

    @cute.kernel
    def prep(
        self,
        zero_counters: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        permuted_idx_to_expanded_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        token_final_scales: cute.Tensor,
        a_scale: cute.Tensor,
        row_token: cute.Tensor,
        row_scale: cute.Tensor,
        permuted_m: cutlass.Int32,
    ):
        """Per call: reset the zeroing counters and write, for every permuted row,
        its token (-1 for padding rows and inactive tiles; validity comes from
        num_non_exiting_tiles and tile_idx_to_mn_limit only) and its row scale
        (router weight x a_scale)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx == 0:
            if tidx < 2 * MAX_COLUMN_GROUPS:
                zero_counters[tidx] = cutlass.Int32(0)
        r = bidx * self.prep_threads + tidx
        if r < permuted_m:
            tile = r // self.tile_m
            lim = tile_idx_to_mn_limit[tile]
            ok_i = cutlass.Int32(
                cutlass.select_(
                    tile < num_non_exiting_tiles[0], cutlass.select_(r < lim, 1, 0), 0
                )
            )
            ok = ok_i != 0
            idx = cutlass.Int32(cutlass.select_(ok, permuted_idx_to_expanded_idx[r], 0))
            row_token[r] = cutlass.Int32(cutlass.select_(ok, idx // self.topk, -1))
            row_scale[r] = cutlass.Float32(
                cutlass.select_(
                    ok, token_final_scales[idx] * a_scale[r], cutlass.Float32(0.0)
                )
            )

    def _unit_to_tile_coord(self, u, units_per_group, num_units):
        """Unit index -> (M tile, first N tile of the unit). A unit is cluster_n
        neighbouring N tiles."""
        GU = self.group_n // self.cluster_n
        g = u // units_per_group
        gw = cutlass.min(GU, num_units - g * GU)
        r = u - g * units_per_group
        m_idx = r // gw
        nu = g * GU + (r - m_idx * gw)
        return m_idx, nu * self.cluster_n

    @cute.jit
    def _work_coord(
        self,
        i,
        chunk_m,
        chunk_group,
        chunked,
        cluster_idx,
        n_clusters,
        units_per_group,
        num_units,
    ):
        """Work item i of this cluster -> (M tile, first N tile of its cluster
        unit)."""
        m_idx = chunk_m
        n_first = chunk_group * self.cluster_n
        if chunked == 0:
            m_idx, n_first = self._unit_to_tile_coord(
                cluster_idx + i * n_clusters, units_per_group, num_units
            )
        return m_idx, n_first

    @staticmethod
    def _next_chunk_cursor(chunk_m, chunk_group, chunk_lo, chunk_hi):
        """Next M tile of this cluster's range [chunk_lo, chunk_hi), wrapping to the
        next column group."""
        wrap = (chunk_m + 1) == chunk_hi
        chunk_group = cutlass.Int32(cutlass.select_(wrap, chunk_group + 1, chunk_group))
        chunk_m = cutlass.Int32(cutlass.select_(wrap, chunk_lo, chunk_m + 1))
        return chunk_m, chunk_group

    @cute.jit
    def _zero_groups_through(
        self,
        zero_group,
        last_group,
        lane,
        counters_addr,
        out_addr,
        num_tokens,
        hidden,
        n_shares,
    ):
        """Zero ``out`` for column groups zero_group..last_group; returns the next
        group to visit.

        A share (``zero_share_rows`` token rows of one group) is claimed with an
        atomic ticket on zero_counters[g], zeroed, and published with a release add
        on zero_counters[MAX_COLUMN_GROUPS + g]; consumers acquire that count
        before their first reduction into the group. A consumer waits only for
        shares that running CTAs have claimed, and a claimed share completes
        without waiting on anything, so progress does not depend on CTA
        co-residency."""
        zero_words = cute.make_rmem_tensor((4,), cutlass.Int32)
        zero_words.fill(0)
        while zero_group <= last_group:
            share_idx = cutlass.Int32(0)
            if lane == 0:
                share_idx = cute.arch.atomic_add(
                    gmem_i32(counters_addr + 4 * zero_group),
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="gpu",
                )
            share_idx = cute.arch.shuffle_sync(share_idx, 0)
            if share_idx < n_shares:
                row_begin = share_idx * self.zero_share_rows
                row_end = cutlass.min(num_tokens, row_begin + self.zero_share_rows)
                for slice_idx in cutlass.range_constexpr(
                    (self.group_n * self.tile_n) // self.zero_slice_cols
                ):
                    col = (
                        zero_group * (self.group_n * self.tile_n)
                        + self.zero_slice_cols * slice_idx
                        + 8 * lane
                    )
                    if col < hidden:
                        for row in cutlass.range(row_begin, row_end, 1, unroll=4):
                            addr = (
                                out_addr
                                + (
                                    cutlass.Int64(row) * cutlass.Int64(hidden)
                                    + cutlass.Int64(col)
                                )
                                * 2
                            )
                            cute.arch.store(
                                gmem_i32(addr, align=16), zero_words.load().ir_value()
                            )
                cute.arch.fence_acq_rel_gpu()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.red(
                        gmem_i32(counters_addr + 4 * (MAX_COLUMN_GROUPS + zero_group)),
                        cutlass.Int32(1),
                        op="add",
                        dtype="s32",
                        sem="release",
                        scope="gpu",
                    )
            else:
                zero_group += 1
        return zero_group

    @cute.jit
    def _reduce_tile_into_out(
        self,
        accumulators,
        slab_row_scale,
        col_scale,
        sTok,
        meta_idx,
        consumer_wg,
        warp_in_wg,
        lane,
        regroup_base,
        out_base,
        out_policy,
        hidden,
        n0,
    ):
        """Epilogue of one 128 x 128 tile: scale, pack to BF16, regroup each warp's
        four 8-row slabs through its SMEM slice and add them into ``out``. With all
        rows and columns valid, one warp instruction adds 4 rows x 128 bytes;
        padding rows and columns past H are predicated off. The next slab is
        packed after this slab's shared loads are issued and before its
        reductions."""
        ncol = hidden - n0
        PITCH = self.regroup_row_pitch
        NCH = self.tile_n // 64
        # Shared-memory byte addresses: this warp's slice, then this lane's stmatrix
        # row.
        xw = regroup_base + (consumer_wg * 4 + warp_in_wg) * (8 * PITCH * 2)
        p8 = lane & 7
        st_addr = xw + ((lane % 8) * PITCH + 8 * (lane // 8)) * 2
        red_base = []
        red_ok = []
        for rr in cutlass.range_constexpr(4):
            for rg in cutlass.range_constexpr(2):
                tok = sTok[
                    (
                        16 * warp_in_wg
                        + lane // 8
                        + 4 * rg
                        + 8 * (rr % 2)
                        + 64 * (rr // 2),
                        meta_idx,
                    )
                ]
                red_ok.append(cutlass.Int32(cutlass.select_(tok >= 0, 1, 0)))
                red_base.append(
                    out_base
                    + (
                        cutlass.Int64(cutlass.max(tok, 0)) * cutlass.Int64(hidden)
                        + cutlass.Int64(n0 + 8 * p8)
                    )
                    * 2
                )
        col_ok = []
        for ch in cutlass.range_constexpr(NCH):
            col_ok.append(
                cutlass.Int32(cutlass.select_((64 * ch + 8 * p8) < ncol, 1, 0))
            )

        def pack_slab(rr):
            s_row = slab_row_scale[rr]
            pk = []
            for kb in cutlass.range_constexpr(self.tile_n // 8):
                acc_h = accumulators
                v = 2 * (rr % 2) + 4 * kb + 64 * (rr // 2)
                x0 = acc_h[v] * s_row * col_scale[2 * kb]
                x1 = acc_h[v + 1] * s_row * col_scale[2 * kb + 1]
                pk.append(pack_bf16x2(x0, x1))
            return pk

        pk = pack_slab(0)
        for rr in cutlass.range_constexpr(4):
            for p in cutlass.range_constexpr(self.tile_n // 32):
                _stmatrix_x4(st_addr + 64 * p, pk[4 * p : 4 * p + 4])
            cute.arch.sync_warp()
            vals_q = []
            for rg in cutlass.range_constexpr(2):
                for ch in cutlass.range_constexpr(NCH):
                    vals_q.append(
                        _ld_shared_v4_b32(
                            xw + ((lane // 8 + 4 * rg) * PITCH + 64 * ch + 8 * p8) * 2
                        )
                    )
            if cutlass.const_expr(rr < 3):
                pk = pack_slab(rr + 1)
            for rg in cutlass.range_constexpr(2):
                for ch in cutlass.range_constexpr(NCH):
                    vals = vals_q[rg * NCH + ch]
                    _red_add_v4_bf16x2_pred_hint(
                        red_base[2 * rr + rg] + 128 * ch,
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        red_ok[2 * rr + rg] & col_ok[ch],
                        out_policy,
                    )
            cute.arch.sync_warp()

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        row_token: cute.Tensor,
        row_scale: cute.Tensor,
        b_scale: cute.Tensor,
        out_ptr: cute.Pointer,
        zero_counters_ptr: cute.Pointer,
        tiled_mma: cute.TiledMma,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        hidden: cutlass.Int32,
        num_tokens: cutlass.Int32,
    ):
        """Persistent main kernel: a TMA producer warp, a B producer warp on the
        resident-B path, metadata warps that also zero ``out``, and two consumer
        warpgroups that alternate between the tensor cores and the epilogue."""
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        _, cluster_idx, _ = cute.arch.block_idx()
        _, n_clusters, _ = cute.arch.grid_dim()
        cluster_size = self.cluster_n

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)

        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_layout_mnk = cute.make_layout((1, cluster_size, 1))
        a_mcast_mask = cute.make_layout_image_mask(
            cta_layout_mnk, cta_layout_mnk.get_flat_coord(cta_rank), mode=1
        )

        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        tma_copy_bytes = a_bytes if self.b_resident else a_bytes + b_bytes

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
            num_stages=self.ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            # Each stage is consumed by exactly one consumer warpgroup per CTA; with
            # A multicast, every consumer warp releases the stage in each CTA of the
            # cluster.
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * cluster_size
            ),
            tx_count=tma_copy_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, cluster_size, 1)),
            defer_sync=True,
        )
        b_pipeline = None
        if cutlass.const_expr(self.b_resident):
            b_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.b_pipeline_array_ptr.data_ptr(),
                num_stages=2,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                # Both consumer warpgroups wait for and release every B segment
                # once.
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=b_bytes * self.b_k_tiles,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
        meta_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.meta_pipeline_array_ptr.data_ptr(),
            num_stages=self.meta_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, cluster_size), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        meta_layout = cute.make_layout(
            (self.tile_m, self.meta_stage), stride=(1, self.tile_m)
        )
        sTok = storage.sTok.get_tensor(meta_layout)
        sRs = storage.sRs.get_tensor(meta_layout)
        sCs = storage.sCs.get_tensor(meta_layout)

        gA_mkl = cute.local_tile(mA_mkl, (self.tile_m, self.tile_k), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, (self.tile_n, self.tile_k), (None, None, None))

        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a,
            cta_rank,
            cute.make_layout(cluster_size),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        warp_group_idx = cute.arch.make_warp_uniform(tidx // 128)
        thr_mma = tiled_mma.get_slice(0)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = thr_mma.partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n, 1))
        ).shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))
        num_k_blocks = cute.size(tCrA, mode=[2])

        pipeline_init_wait(cluster_shape_mn=(1, cluster_size))

        # Work items are (column group, M tile, cluster unit), a cluster unit being
        # CLUSTER_N neighbouring N tiles. With resident B and at least as many M
        # tiles as clusters, each cluster owns a contiguous M range per group, so
        # consecutive items share the expert and B is rarely reloaded; otherwise
        # items are dealt round robin over the clusters.
        #
        # The routing maps are complete before the prep kernel starts (prep is an
        # ordinary launch behind the kernels that write them), and prep leaves
        # num_non_exiting_tiles unchanged, so it is read here, before
        # griddepcontrol_wait(). What prep writes (row_token, row_scale,
        # zero_counters) is used only after the wait.
        num_m = num_non_exiting_tiles[0]
        num_n = (hidden + self.tile_n - 1) // self.tile_n
        num_units = (num_n + cluster_size - 1) // cluster_size
        total = num_m * num_units
        units_per_group = num_m * (self.group_n // cluster_size)
        chunked = cutlass.Int32(0)
        chunk_lo = cutlass.Int32(0)
        chunk_len = cutlass.Int32(1)
        my_tiles = cutlass.Int32(0)
        if cluster_idx < total:
            my_tiles = (total - cluster_idx + n_clusters - 1) // n_clusters
        if cutlass.const_expr(self.b_resident and self.group_n == self.cluster_n):
            if num_m >= n_clusters:
                chunked = cutlass.Int32(1)
                chunk_lo = (cluster_idx * num_m) // n_clusters
                chunk_len = ((cluster_idx + 1) * num_m) // n_clusters - chunk_lo
                my_tiles = num_units * chunk_len
        chunk_hi = chunk_lo + chunk_len

        # Per-CTA constants of the work-item walk, passed to _work_coord() by the
        # four warp roles.
        walk = (chunked, cluster_idx, n_clusters, units_per_group, num_units)

        # Fused zeroing of out: see _zero_groups_through().
        n_groups = (num_n + self.group_n - 1) // self.group_n
        n_shares = (num_tokens + self.zero_share_rows - 1) // self.zero_share_rows
        counters_addr = zero_counters_ptr.toint()
        out_addr = out_ptr.toint()

        if warp_group_idx == 0:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)

        # ------------------------------------------------------------------
        # TMA producer warp.
        # ------------------------------------------------------------------
        if warp_idx == 0:
            cute.arch.griddepcontrol_wait()
            prod_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            i = cutlass.Int32(0)
            chunk_m = chunk_lo
            chunk_group = cutlass.Int32(0)
            while i < my_tiles:
                m_idx, n_first = self._work_coord(i, chunk_m, chunk_group, *walk)
                n_idx = n_first + cta_rank
                e_idx = tile_idx_to_expert_idx[m_idx]
                tAgA_mk = tAgA[(None, m_idx, None, 0)]
                tBgB_nk = tBgB[(None, n_idx, None, e_idx)]
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    mainloop_pipeline.producer_acquire(prod_state)
                    cute.copy(
                        tma_atom_a,
                        tAgA_mk[(None, k_tile)],
                        tAsA[(None, prod_state.index)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(prod_state),
                        mcast_mask=a_mcast_mask,
                        # A is loaded once per work item, i.e. once per cluster unit
                        # of a column group. The evict-first hint favours keeping
                        # out's slice of the group in L2 over keeping A.
                        cache_policy=cutlass.Int64(CacheHintSm90.EVICT_FIRST),
                    )
                    if cutlass.const_expr(not self.b_resident):
                        cute.copy(
                            tma_atom_b,
                            tBgB_nk[(None, k_tile)],
                            tBsB[(None, prod_state.index)],
                            tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                                prod_state
                            ),
                        )
                    mainloop_pipeline.producer_commit(prod_state)
                    prod_state.advance()
                chunk_m, chunk_group = self._next_chunk_cursor(
                    chunk_m, chunk_group, chunk_lo, chunk_hi
                )
                i += 1
            mainloop_pipeline.producer_tail(prod_state)

        # ------------------------------------------------------------------
        # B producer warp (resident B tiles).
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.b_resident):
            if warp_idx == 3:
                cute.arch.griddepcontrol_wait()
                b_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, 2
                )
                prev_key = cutlass.Int32(-1)
                i = cutlass.Int32(0)
                chunk_m = chunk_lo
                chunk_group = cutlass.Int32(0)
                while i < my_tiles:
                    m_idx, n_first = self._work_coord(i, chunk_m, chunk_group, *walk)
                    n_idx = n_first + cta_rank
                    e_idx = tile_idx_to_expert_idx[m_idx]
                    key = e_idx * self.segment_key_stride + n_idx
                    if key != prev_key:
                        # New (expert, N tile) segment: load its whole-K B tile into
                        # the free buffer.
                        tBgB_nk = tBgB[(None, n_idx, None, e_idx)]
                        b_pipeline.producer_acquire(b_prod_state)
                        for kt in cutlass.range_constexpr(self.b_k_tiles):
                            cute.copy(
                                tma_atom_b,
                                tBgB_nk[(None, kt)],
                                tBsB[(None, b_prod_state.index * self.b_k_tiles + kt)],
                                tma_bar_ptr=b_pipeline.producer_get_barrier(
                                    b_prod_state
                                ),
                                # B is read once per segment.
                                cache_policy=cutlass.Int64(CacheHintSm90.EVICT_FIRST),
                            )
                        b_pipeline.producer_commit(b_prod_state)
                        b_prod_state.advance()
                        prev_key = key
                    chunk_m, chunk_group = self._next_chunk_cursor(
                        chunk_m, chunk_group, chunk_lo, chunk_hi
                    )
                    i += 1

        # ------------------------------------------------------------------
        # Metadata warps (round robin).
        # ------------------------------------------------------------------
        if warp_idx > 0:
            if warp_idx <= self.num_meta_warps:
                cute.arch.griddepcontrol_wait()
                meta_warp = warp_idx - 1
                lane = tidx % 32
                meta_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.meta_stage
                )
                i = cutlass.Int32(0)
                chunk_m = chunk_lo
                chunk_group = cutlass.Int32(0)
                zero_group = cutlass.Int32(0)
                while i < my_tiles:
                    # Zero the out slices this item needs before staging its
                    # metadata.
                    m_idx, n_first = self._work_coord(i, chunk_m, chunk_group, *walk)
                    zero_group = self._zero_groups_through(
                        zero_group,
                        n_first // self.group_n,
                        lane,
                        counters_addr,
                        out_addr,
                        num_tokens,
                        hidden,
                        n_shares,
                    )
                    if (i % self.num_meta_warps) == meta_warp:
                        n0 = (n_first + cta_rank) * self.tile_n
                        e_idx = tile_idx_to_expert_idx[m_idx]
                        toks = []
                        rss = []
                        for jj in cutlass.range_constexpr(self.tile_m // 32):
                            grow = m_idx * self.tile_m + lane + 32 * jj
                            toks.append(row_token[grow])
                            rss.append(row_scale[grow])
                        bs_row = e_idx * hidden
                        cs0 = b_scale[bs_row + cutlass.min(n0 + lane, hidden - 1)]
                        cs1 = b_scale[bs_row + cutlass.min(n0 + lane + 32, hidden - 1)]
                        cs2 = b_scale[bs_row + cutlass.min(n0 + lane + 64, hidden - 1)]
                        cs3 = b_scale[bs_row + cutlass.min(n0 + lane + 96, hidden - 1)]
                        css = [cs0, cs1, cs2, cs3]
                        meta_pipeline.producer_acquire(meta_state)
                        st = meta_state.index
                        for jj in cutlass.range_constexpr(self.tile_m // 32):
                            sTok[(lane + 32 * jj, st)] = toks[jj]
                            sRs[(lane + 32 * jj, st)] = rss[jj]
                        for jj in cutlass.range_constexpr(self.tile_n // 32):
                            sCs[(lane + 32 * jj, st)] = css[jj]
                        meta_pipeline.producer_commit(meta_state)
                    meta_state.advance()
                    chunk_m, chunk_group = self._next_chunk_cursor(
                        chunk_m, chunk_group, chunk_lo, chunk_hi
                    )
                    i += 1
                # Remaining shares, also for CTAs without items and inputs without
                # active tiles.
                zero_group = self._zero_groups_through(
                    zero_group,
                    n_groups - 1,
                    lane,
                    counters_addr,
                    out_addr,
                    num_tokens,
                    hidden,
                    n_shares,
                )

        # ------------------------------------------------------------------
        # Consumer warpgroups (ping-pong).
        # ------------------------------------------------------------------
        if warp_group_idx > 0:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            cute.arch.griddepcontrol_wait()
            consumer_wg = warp_group_idx - 1
            wtid = tidx % 128
            warp_in_wg = wtid // 32
            lane = wtid % 32
            q = lane % 4
            row_base = 16 * warp_in_wg + lane // 4
            out_base = out_ptr.toint()
            # Evict-last hint on the reductions: prefer keeping out's slice of the
            # current column group in L2.
            out_policy = cutlass.Int64(CacheHintSm90.EVICT_LAST)
            # Shared-memory byte address.
            regroup_base = storage.sRegroup.data_ptr().toint()

            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            meta_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.meta_stage
            )
            b_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 2
            )
            prev_key = cutlass.Int32(-1)
            zchk = cutlass.Int32(-1)
            i = cutlass.Int32(0)
            chunk_m = chunk_lo
            chunk_group = cutlass.Int32(0)
            while i < my_tiles:
                m_idx, n_first = self._work_coord(i, chunk_m, chunk_group, *walk)
                n0 = (n_first + cta_rank) * self.tile_n
                if cutlass.const_expr(self.b_resident):
                    e_cur = tile_idx_to_expert_idx[m_idx]
                    key = e_cur * self.segment_key_stride + n_first + cta_rank
                    if key != prev_key:
                        # A new B segment: release the previous one, then wait for
                        # the new one. Both consumer warpgroups do this for every
                        # segment, also one whose items all belong to the other
                        # warpgroup, so a segment is released only after it was
                        # loaded.
                        if i > 0:
                            b_pipeline.consumer_release(b_cons_state)
                            b_cons_state.advance()
                        b_pipeline.consumer_wait(b_cons_state)
                        prev_key = key
                if (i % 2) == consumer_wg:
                    b_sub = 0
                    if cutlass.const_expr(self.b_resident):
                        b_sub = b_cons_state.index * self.b_k_tiles

                    if i > 0:
                        if consumer_wg == 0:
                            self.wg0_mma_turn.arrive_and_wait()
                        else:
                            self.wg1_mma_turn.arrive_and_wait()

                    accumulators.fill(0.0)
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                    cute.nvgpu.warpgroup.fence()
                    if cutlass.const_expr(self.b_resident):
                        # The last k-tile issues only the k-blocks that hold data
                        # (the rest of its TMA box is zero fill).
                        for kt in cutlass.range_constexpr(self.b_k_tiles):
                            mainloop_pipeline.consumer_wait(read_state)
                            k_blocks_here = num_k_blocks
                            if cutlass.const_expr(kt == self.b_k_tiles - 1):
                                k_blocks_here = self.last_k_blocks
                            for kb in cutlass.range_constexpr(k_blocks_here):
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tCrA[(None, None, kb, read_state.index)],
                                    tCrB[(None, None, kb, b_sub + kt)],
                                    accumulators,
                                )
                            cute.nvgpu.warpgroup.commit_group()
                            if cutlass.const_expr(kt > 0):
                                cute.nvgpu.warpgroup.wait_group(1)
                                mainloop_pipeline.consumer_release(release_state)
                                release_state.advance()
                            read_state.advance()
                    else:
                        mainloop_pipeline.consumer_wait(read_state)
                        for kb in cutlass.range_constexpr(num_k_blocks):
                            cute.gemm(
                                tiled_mma,
                                accumulators,
                                tCrA[(None, None, kb, read_state.index)],
                                tCrB[(None, None, kb, read_state.index)],
                                accumulators,
                            )
                        cute.nvgpu.warpgroup.commit_group()
                        read_state.advance()
                        for _kt in cutlass.range(1, k_tile_cnt, 1, unroll=1):
                            mainloop_pipeline.consumer_wait(read_state)
                            for kb in cutlass.range_constexpr(num_k_blocks):
                                cute.gemm(
                                    tiled_mma,
                                    accumulators,
                                    tCrA[(None, None, kb, read_state.index)],
                                    tCrB[(None, None, kb, read_state.index)],
                                    accumulators,
                                )
                            cute.nvgpu.warpgroup.commit_group()
                            cute.nvgpu.warpgroup.wait_group(1)
                            mainloop_pipeline.consumer_release(release_state)
                            release_state.advance()
                            read_state.advance()

                    if i + 1 < my_tiles:
                        if consumer_wg == 0:
                            self.wg1_mma_turn.arrive()
                        else:
                            self.wg0_mma_turn.arrive()

                    meta_pipeline.consumer_wait(meta_state)
                    meta_idx = meta_state.index
                    slab_row_scale = []
                    for rr in cutlass.range_constexpr(4):
                        slab_row_scale.append(
                            sRs[(row_base + 8 * (rr % 2) + 64 * (rr // 2), meta_idx)]
                        )
                    col_scale = []
                    for kb in cutlass.range_constexpr(self.tile_n // 8):
                        for ii in cutlass.range_constexpr(2):
                            col_scale.append(sCs[(8 * kb + 2 * q + ii, meta_idx)])

                    cute.nvgpu.warpgroup.wait_group(0)
                    mainloop_pipeline.consumer_release(release_state)
                    release_state.advance()

                    # First item of a column group: wait until its out slice is
                    # zeroed.
                    g_cur = n_first // self.group_n
                    if g_cur != zchk:
                        zdone = _ld_acquire_gpu(
                            counters_addr + 4 * (MAX_COLUMN_GROUPS + g_cur)
                        )
                        while zdone < n_shares:
                            zdone = _ld_acquire_gpu(
                                counters_addr + 4 * (MAX_COLUMN_GROUPS + g_cur)
                            )
                        zchk = g_cur
                    self._reduce_tile_into_out(
                        accumulators,
                        slab_row_scale,
                        col_scale,
                        sTok,
                        meta_idx,
                        consumer_wg,
                        warp_in_wg,
                        lane,
                        regroup_base,
                        out_base,
                        out_policy,
                        hidden,
                        n0,
                    )
                    meta_pipeline.consumer_release(meta_state)
                else:
                    # The other warpgroup's item: advance past its stages in the
                    # shared rings.
                    for _k in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        read_state.advance()
                        release_state.advance()
                meta_state.advance()
                chunk_m, chunk_group = self._next_chunk_cursor(
                    chunk_m, chunk_group, chunk_lo, chunk_hi
                )
                i += 1
            if cutlass.const_expr(self.b_resident):
                if my_tiles > 0:
                    b_pipeline.consumer_release(b_cons_state)

    @cute.jit
    def wrapper(
        self,
        a_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        tile_idx_to_expert_idx_ptr: cute.Pointer,
        tile_idx_to_mn_limit_ptr: cute.Pointer,
        permuted_idx_to_expanded_idx_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        token_final_scales_ptr: cute.Pointer,
        a_scale_ptr: cute.Pointer,
        b_scale_ptr: cute.Pointer,
        zero_counters_ptr: cute.Pointer,
        row_token_ptr: cute.Pointer,
        row_scale_ptr: cute.Pointer,
        permuted_m: cutlass.Int32,
        hidden: cutlass.Int32,
        k: cutlass.Int32,
        num_experts: cutlass.Int32,
        num_tokens: cutlass.Int32,
        n_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """Pointer entry: all dimensions are runtime values.

        :param a_ptr: [P, K] FP8, permuted rows.
        :param w2_ptr: [E, H, K] FP8, K-major.
        :param out_ptr: [T, H] BF16 output (zeroed in the kernel).
        :param tile_idx_to_expert_idx_ptr: [P / 128] Int32.
        :param tile_idx_to_mn_limit_ptr: [P / 128] Int32.
        :param permuted_idx_to_expanded_idx_ptr: [P] Int32.
        :param num_non_exiting_tiles_ptr: [1] Int32.
        :param token_final_scales_ptr: [T, topk] Float32 router weights.
        :param a_scale_ptr: [P] Float32.
        :param b_scale_ptr: [E, H] Float32.
        :param zero_counters_ptr: [2 * MAX_COLUMN_GROUPS] Int32 workspace.
        :param row_token_ptr: [P] Int32 workspace.
        :param row_scale_ptr: [P] Float32 workspace.
        :param permuted_m: P, the padded permuted row count.
        :param hidden: H, the output width.
        :param k: K, the intermediate size.
        :param num_experts: E, the local expert count.
        :param num_tokens: T, the token count.
        :param n_clusters: Clusters of the persistent grid.
        :param stream: CUDA stream of both launches.
        """
        a = cute.make_tensor(
            a_ptr, cute.make_ordered_layout((permuted_m, k, 1), order=(1, 0, 2))
        )
        b = cute.make_tensor(
            w2_ptr, cute.make_ordered_layout((hidden, k, num_experts), order=(1, 0, 2))
        )
        num_tiles = permuted_m // self.tile_m
        tile_idx_to_expert_idx = cute.make_tensor(
            tile_idx_to_expert_idx_ptr, cute.make_layout((num_tiles,))
        )
        tile_idx_to_mn_limit = cute.make_tensor(
            tile_idx_to_mn_limit_ptr, cute.make_layout((num_tiles,))
        )
        permuted_idx_to_expanded_idx = cute.make_tensor(
            permuted_idx_to_expanded_idx_ptr, cute.make_layout((permuted_m,))
        )
        num_non_exiting_tiles = cute.make_tensor(
            num_non_exiting_tiles_ptr, cute.make_layout((1,))
        )
        token_final_scales = cute.make_tensor(
            token_final_scales_ptr, cute.make_layout((num_tokens * self.topk,))
        )
        a_scale = cute.make_tensor(a_scale_ptr, cute.make_layout((permuted_m,)))
        b_scale = cute.make_tensor(
            b_scale_ptr, cute.make_layout((num_experts * hidden,))
        )
        out = cute.make_tensor(
            out_ptr, cute.make_ordered_layout((num_tokens, hidden), order=(1, 0))
        )
        zero_counters = cute.make_tensor(
            zero_counters_ptr, cute.make_layout((2 * MAX_COLUMN_GROUPS,))
        )
        row_token = cute.make_tensor(row_token_ptr, cute.make_layout((permuted_m,)))
        row_scale = cute.make_tensor(row_scale_ptr, cute.make_layout((permuted_m,)))
        return self(
            a,
            b,
            out,
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            token_final_scales,
            a_scale,
            b_scale,
            zero_counters,
            row_token,
            row_scale,
            n_clusters,
            stream,
        )
