# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MegaMoE fused dispatch + fc1 + fc2 + combine kernel (FP8).

Parallel to the NVFP4 swap-AB MegaMoE kernel and shared by the SM90 FP8
non-swap and swap-AB fused fc1+fc2 bases.
The token-communication machinery (dispatch prep / barrier / pull, NVLink
barrier, kernel tail) is reused verbatim from
``pre_unification/comm/token_comm.py`` via the ``TokenInPullTokenBackPush`` helper; only the
data-format-dependent workspace layout differs:

  - ``hidden_bytes = hidden``                 (fp8 = 1 byte/element vs NVFP4 /2)
  - ``fc1_output`` region dtype = ``ab_dtype``  (Float8E4M3FN or Float8E5M2)
  - ``fc1_output_sf`` region dtype = ``Float8E8M0FNU`` for per-tensor,
    ``Float32`` for blockwise FC2 activation scale
  - dispatch scale atom covers 128 K elements: either four legacy E8M0 SF
    bytes or one blockwise FP32 scale; blockwise rows are padded to a 16-byte
    stride for TMA
  - ``Fp8GateUpInterleave = 8``                (FC1 gate/up layout)

The caller only provides the final ``output_activation`` with shape
``(max_tokens_per_rank, hidden)``.  The pre-topk-reduce plane is internal.
Following the NVFP4 mega kernel, the combine surface is two orthogonal knobs:

``token_back_mode`` -- who performs the cross-rank fc2 write-back:

  * ``epi_warps``: the fc2 epilogue STGs straight to the source rank.
  * ``reuse_dispatch_warps``: the epilogue stages rows in the local
    ``fc2_output_workspace`` pool; dispatch warps bulk-push them after pull.
  * ``standalone_warps``: same staging, pushed by four dedicated warps.

``fc2_in_kernel_topk_reduce`` -- where the topk axis collapses:

  * False (**separate reduce**): writes land in the internal
    ``unreduced_expert_output[src_token, src_topk, :]`` shared-symmetric staging, then
    the shared ``TopkReduce`` kernel collapses topk into the public output.
  * True (**in-kernel reduce**): writes accumulate directly into a
    ``(max_tokens_per_rank, 1, hidden)`` view of the public output --
    ``epi_warps`` issues ``red.relaxed.sys.global.add.noftz.v2.bf16x2``, the
    dispatch modes push with ``cp.reduce.async.bulk...add.noftz.bf16``
    (``token_back_reduce_topk``); no reducer kernel runs.

``deterministic`` (default off) makes every launch reproduce its outputs bit
for bit: the dispatch assigns pool slots by ``(token, topk)`` rank
(``deterministic_slots`` of the shared token communication) instead of
arrival-order atomics, and topk collapses in the separate ``TopkReduce`` (fixed
k order).  The in-kernel reduce adds in arrival order, so it is rejected.

``static_expert_shape`` is required because dispatch storage and pool sizes are
codegen-time quantities.
"""

# NOTE: ``from __future__ import annotations`` is intentionally NOT used here
# (PEP 563 string-ifies class-body annotations, which breaks ``@cute.struct``
# element-type introspection).  See pre_unification/moe_nvfp4_swapab/megamoe_kernel.py.

import os
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import (
    Int64,
    Int32,
)

from ..common.host_utils import get_cutedsl_target_arch

try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket
from ..comm.grid_sync import software_grid_sync
from ..hopper.rank_fold import RankFoldMixin
from ..hopper.whole_token_return import WholeTokenReturnMixin
from .heuristic_config import rank_source_stripe_rows, use_direct_training_return

from .kernel_fp8_glu_fc12 import Sm90SwigluFp8Fc12Kernel
from .kernel_fp8_glu_fc12_swapab import Sm90SwapABSwigluFp8Fc12Kernel
from .kernel_mxfp4_fp8_glu_fc12_swapab import Sm90SwapABSwigluMxfp4Fp8Fc12Kernel
from ..moe_nvfp4_swapab.topk_reduce import TopkReduce
from ..comm.token_comm import CombineFormat, TokenCommArgs as ExtractedTokenCommArgs, TokenInPullTokenBackPush
from ..common.megamoe_constants import Fp8DispatchScaleAtomK, Fp8E8M0SfVecSize, Fp8Fc2ActivationScaleK
from .internode_topk_reduce import InternodeTopkReduce

# Reuse the region-layout helpers + module constants from the NVFP4 mega kernel
# so the two paths stay byte-for-byte consistent in their workspace plumbing.
from ..moe_nvfp4_swapab.megamoe_kernel import (
    _RegionSpec,
    _round_up,
    _layout_regions,
    _DispatchWarpCount,
    _TokenMetadataBytes,
    _GridSyncSlotCount,
    _NvlinkSlotCount,
)

# Upper bound on the persistent grid (CTAs) for the per-CTA routing histogram
# of the deterministic dispatch; the launch asserts sm_count <= this.
_MaxDispatchCtas = 1024


# =============================================================================
# Token communication
# =============================================================================








# =============================================================================
# Sm90MegaMoEFp8Kernel
# =============================================================================


class Sm90MegaMoEFp8Kernel(WholeTokenReturnMixin, RankFoldMixin, Sm90SwigluFp8Fc12Kernel):
    """MegaMoE-complete fused dispatch + fc1 + fc2 + combine kernel."""

    def __init__(
        self,
        # Base-class kwargs (forwarded 1:1 to ``super().__init__``).
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        load_balance_mode: str = "static",
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        force_static_sched: bool = True,
        clc_bundle_size: Optional[int] = None,
        num_sched_stages: Optional[int] = None,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        ab_dtype: Type[cutlass.Numeric] = cutlass.Float8E4M3FN,
        sf_vec_size: int = Fp8E8M0SfVecSize,
        fp8_scale_mode: str = "per_tensor",
        fp8_accum_mode: str = "1xacc",
        pingpong: bool = False,
        scenario: str = "2Dx3D",
        # MegaMoE-specific independent constants.
        *,
        world_size: int,
        local_rank: int,
        num_topk: int,
        max_tokens_per_rank: int,
        hidden: int,
        fc2_in_kernel_topk_reduce: bool = False,
        apply_topk_in_fc1: bool = True,
        dispatch_input_dtype: str = "fp8",
        rank_dedup: str = "off",
        rank_return_dtype: str = "bf16",
        balanced_rank_routes: bool = False,
        rank_combine_min_copies: int = 3,
        repair_rank_partials: bool = False,
        warp_route_masks: bool = False,
        repair_with_residual: bool = False,
        whole_token_inference: bool = False,
        whole_token_training: bool = False,
        direct_whole_rows: bool = False,
        training_direct_min_copies: Optional[int] = None,
        rank_ragged_stripe_rows: int = 0,
        token_back_mode: Literal[
            "epi_warps", "standalone_warps", "reuse_dispatch_warps"
        ] = "epi_warps",
        epi_flag_batch: Union[int, Tuple[int, int]] = 1,
        flag_batch: int = 1,
        gate_up_clamp: Optional[float] = None,
        fc1_store_offload: bool = True,
        fc1_early_done_publish: bool = False,
        active_dispatch_warps: int = 1,
        compact_pull_buffer: bool = True,
        dispatch_pull_depth: int = 1,
        dispatch_pull_aux_tma: bool = True,
        dispatch_pull_batch: bool = False,
        fold_producer_warps: bool = True,
        generate_c: bool = False,
        # Tail-split pair tasks (see fc1_fc2_fuse_sched); needs a 2-CTA token cluster.
        tail_split_pairs: bool = False,
        # Internode (NCCL GIN rail proxy pull, see TokenInPullTokenBackPush):
        # ranks per NVLink domain; None = one domain spanning the world.
        ranks_per_node: Optional[int] = None,
        enable_nccl_gin: bool = False,
        # Internode node dedup ("off" / "on" / "auto", see
        # TokenInPullTokenBackPush ``node_dedup``); None reads
        # FLASHINFER_MOE_EP_GIN_NODE_DEDUP (default "auto").
        gin_node_dedup: Optional[str] = None,
        # Bitwise-reproducible launches: launch-order-independent dispatch
        # slots + the separate TopkReduce (see the module docstring).
        deterministic: bool = False,
        # Extra keyword arguments forwarded verbatim to the fused-fc12 base
        # class (used by the backward dGLU wrapper, e.g. ``dfc2_recompute``).
        grouped_token_back: bool = False,
        combine_format: str = "bf16",
        dispatch_pull_rows: int = 1,
        dispatch_pull_rotate: bool = False,
        # Load-aware grouping; group_hint is the fallback (grouping_policy).
        adaptive_grouping: bool = False,
        warpgroup_reg_budget: Optional[Tuple[int, int, int]] = None,
        **base_kwargs,
    ) -> None:
        if dispatch_input_dtype not in ("fp8", "bf16"):
            raise ValueError("dispatch_input_dtype must be fp8 or bf16")
        self.bf16_dispatch = dispatch_input_dtype == "bf16"
        if self.bf16_dispatch:
            if fp8_scale_mode != "blockwise" or ab_dtype is not cutlass.Float8E4M3FN or rank_dedup != "off":
                raise ValueError("BF16 dispatch currently requires blockwise E4M3 and rank_dedup=off")
            if enable_nccl_gin or (ranks_per_node is not None and ranks_per_node != world_size):
                raise ValueError("BF16 dispatch requires a single NVLink domain")
            if dispatch_pull_rows != 1 or token_padding_block != sf_padding_block:
                raise ValueError("BF16 dispatch requires single-row pulls and equal token/SF padding")
        token_back_by_dispatch = token_back_mode != "epi_warps"
        # Folding TMA-A / TMA-B / scheduler into the idle dispatch slots is
        # only possible with a single active dispatch warp.  Without the
        # epi_aux warp there is no FC1 store server, so the offload is
        # replaced by in-epilogue early fc1_done publication.
        _fold = bool(fold_producer_warps) and active_dispatch_warps == 1
        if _fold:
            fc1_store_offload = False
            fc1_early_done_publish = True
        if static_expert_shape is None:
            raise NotImplementedError(
                "Sm90MegaMoEFp8Kernel requires "
                "static_expert_shape != None (dynamic-shape MegaMoE is not wired)."
            )
        if hidden != static_expert_shape[2]:
            raise ValueError(
                f"hidden ({hidden}) must equal "
                f"static_expert_shape[2] ({static_expert_shape[2]})."
            )
        if enable_nccl_gin:
            if fc2_in_kernel_topk_reduce:
                raise NotImplementedError(
                    "enable_nccl_gin needs the separate internode TopkReduce "
                    "(fc2_in_kernel_topk_reduce=False): the node partials are "
                    "added after the kernel."
                )
            if not apply_topk_in_fc1:
                raise NotImplementedError(
                    "enable_nccl_gin requires apply_topk_in_fc1=True (the rail "
                    "peer reduce sums already-weighted FC2 rows)."
                )
        if fc2_in_kernel_topk_reduce and not apply_topk_in_fc1:
            raise ValueError(
                "fc2_in_kernel_topk_reduce requires apply_topk_in_fc1=True; "
                "the in-kernel reduce can only atomic-add terms whose topk "
                "score was already absorbed before fc2."
            )
        if token_back_mode not in ("epi_warps", "standalone_warps", "reuse_dispatch_warps"):
            raise ValueError(f"Unknown token_back_mode: {token_back_mode!r}.")
        if deterministic and grouped_token_back:
            raise ValueError("deterministic=True does not support grouped_token_back.")
        if deterministic and fc2_in_kernel_topk_reduce:
            raise ValueError(
                "deterministic=True requires the separate TopkReduce: the "
                "in-kernel reduce (fc2_in_kernel_topk_reduce) adds the topk "
                "terms in arrival order."
            )

        super().__init__(
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mnk=cluster_shape_mnk,
            use_2cta_instrs=use_2cta_instrs,
            group_hint=group_hint,
            adaptive_grouping=adaptive_grouping,
            token_padding_block=token_padding_block,
            sf_padding_block=sf_padding_block,
            load_balance_mode=load_balance_mode,
            static_expert_shape=static_expert_shape,
            force_static_sched=force_static_sched,
            clc_bundle_size=clc_bundle_size,
            num_sched_stages=num_sched_stages,
            acc_dtype=acc_dtype,
            ab_dtype=ab_dtype,
            sf_vec_size=sf_vec_size,
            fp8_scale_mode=fp8_scale_mode,
            fp8_accum_mode=fp8_accum_mode,
            pingpong=pingpong,
            scenario=scenario,
            fc2_in_kernel_topk_reduce=fc2_in_kernel_topk_reduce,
            apply_topk_in_fc1=apply_topk_in_fc1,
            token_back_by_dispatch=token_back_by_dispatch,
            fc1_store_offload=fc1_store_offload,
            fc1_early_done_publish=fc1_early_done_publish,
            epi_flag_batch=epi_flag_batch,
            gate_up_clamp=gate_up_clamp,
            generate_c=generate_c,
            tail_split_pairs=tail_split_pairs,
            **base_kwargs,
        )

        if getattr(self, "is_swap_ab", False):
            token_tile = self.mma_tiler_mnk[1]
            if token_padding_block % token_tile:
                raise ValueError("Swap-AB token padding must be a multiple of token tile N.")
            if self.fp8_scale_mode == "blockwise" and sf_padding_block % token_tile:
                raise ValueError("Swap-AB blockwise SF padding must be a multiple of token tile N.")

        self.enable_token_comm = True
        self.fold_producer_warps = _fold
        self.token_back_standalone = token_back_mode == "standalone_warps"
        self.deterministic = bool(deterministic)
        self._apply_mega_warp_layout()
        # Keep the established swap-AB and non-swap N=256 budgets. Non-swap
        # N=128 has one epilogue warpgroup and can use the architectural
        # setmaxnreg maximum without approaching the CTA budget.
        self.epi_reg_cnt = 200 if self.token_back_standalone else 216
        if (
            not getattr(self, "is_swap_ab", False)
            and self.epilogue_warpgroup_count == 1
        ):
            self.epi_reg_cnt = 256
        self.token_back_reg_cnt = 32
        # The fitted plan may give up the store server; a budget keeps it.
        requested_offload = (
            getattr(self, "fc1_store_offload", False),
            getattr(self, "fc1_early_done_publish", False),
        )
        self.fit_epi_registers()
        # warpgroup_reg_budget = (math, producers, dispatch) registers per
        # thread of the unfolded swap-AB layout, in place of the fitted
        # warpgroup plan.
        self.reallocate_unfolded_registers = (
            warpgroup_reg_budget is not None
            and not self.fold_producer_warps
            and getattr(self, "is_swap_ab", False)
            and not self.pingpong
            and not self.token_back_standalone
            and self.threads_per_cta == 512
            and len(self.epilogue_warp_id) == 8
        )
        if self.reallocate_unfolded_registers:
            self.epi_reg_cnt = warpgroup_reg_budget[0]
            self.tma_a_reg_cnt = warpgroup_reg_budget[1]
            self.tma_b_reg_cnt = warpgroup_reg_budget[1]
            self.sched_reg_cnt = warpgroup_reg_budget[1]
            self.dispatch_reg_cnt = warpgroup_reg_budget[2]
            # The aux warp sits in the producer warpgroup.
            self.epi_aux_reg_cnt = warpgroup_reg_budget[1]
            self.unfolded_producer_regs = warpgroup_reg_budget[1]
            self.fc1_store_offload, self.fc1_early_done_publish = requested_offload
        else:
            self.fit_fc1_offload_registers()
        self.validate_register_policy()

        # Independent MegaMoE-specific constants.
        self.world_size = world_size
        self.local_rank = local_rank
        self.num_topk = num_topk
        self.max_tokens_per_rank = max_tokens_per_rank
        self.hidden = hidden
        self.fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self.combine_format = CombineFormat.parse(combine_format)
        self.grouped_token_back = grouped_token_back
        if self.combine_format.is_quantized:
            # The FP8 epilogues have no combine encoder; the quantized wire is
            # produced by the grouped token-back reduction (post-fc2, software
            # per-32 e8m0 + fp8 encode), so it requires grouping.
            if not grouped_token_back:
                raise ValueError(
                    "a quantized combine_format on the FP8 mega kernel "
                    "requires grouped_token_back=True (the encoder lives in "
                    "the grouped reduction)."
                )
            if self.combine_format.scale_dtype is not cutlass.Float8E8M0FNU:
                raise ValueError(
                    "the FP8 mega kernel supports the per-32 e8m0 combine "
                    f"formats only, got {self.combine_format.name!r}."
                )
        if grouped_token_back and fc2_in_kernel_topk_reduce:
            raise ValueError(
                "grouped_token_back and fc2_in_kernel_topk_reduce both "
                "collapse the combine; enable only one."
            )
        if grouped_token_back and not apply_topk_in_fc1:
            raise ValueError(
                "grouped_token_back requires apply_topk_in_fc1=True: the "
                "group pre-reduce is a plain sum, so routing weights must "
                "already be folded into the fc2 terms."
            )
        # Padded per-slot sf extent (bytes == e8m0 entries), 16B-aligned so
        # the TMA sf push and the slot stride stay bulk-copy legal.
        if self.combine_format.is_quantized:
            sf_len = hidden // self.combine_format.scale_block
            self.combine_sf_slot_bytes = ((sf_len + 15) // 16) * 16
        else:
            self.combine_sf_slot_bytes = 0
        self.enable_nccl_gin = bool(enable_nccl_gin)
        if self.enable_nccl_gin and (
            grouped_token_back or self.combine_format.is_quantized
        ):
            raise ValueError(
                "the internode (NCCL GIN) path supports the plain bf16 combine "
                "only: grouped_token_back and quantized combine formats are "
                "single-node features."
            )
        self.ranks_per_node = (
            world_size if ranks_per_node is None else int(ranks_per_node)
        )
        self.num_nodes = world_size // self.ranks_per_node
        # Remote node slots: landing / receive planes are indexed by them.
        self.num_remote_slots = self.num_nodes - 1 if self.enable_nccl_gin else 0
        if gin_node_dedup is None:
            gin_node_dedup = os.environ.get("FLASHINFER_MOE_EP_GIN_NODE_DEDUP", "auto")
        # "auto" is built in only from 256 tokens per rank: below that the
        # launch is latency bound and the hit count pass plus the compaction's
        # grid sync cost more than the saved bytes (EP16 2x8 H100, node-limited
        # routing: T64 +3%, T256 -2.5%, T1024 -9%).
        if gin_node_dedup == "auto" and self.max_tokens_per_rank < 256:
            gin_node_dedup = "off"
        self.gin_node_dedup = gin_node_dedup if self.enable_nccl_gin else "off"

        # static_expert_shape = (num_experts_per_rank, intermediate_gateup, hidden).
        self.num_experts_per_rank = static_expert_shape[0]
        self.intermediate_gateup = static_expert_shape[1]
        self.intermediate_downproj = (
            self.intermediate_gateup // self.fc1_rows_per_output
        )
        logical_fc2_activation_sf_cols = (
            self.intermediate_downproj // self.fc2_activation_scale_k
        )
        self.fc2_activation_sf_storage_cols = (
            _round_up(logical_fc2_activation_sf_cols, 4)
            if self.fp8_scale_mode in ("blockwise", "mxfp4_hybrid")
            else logical_fc2_activation_sf_cols
        )

        # FP8: 8 bits/elem = 1 byte/element (NVFP4 packs 2 per byte).
        self.hidden_bytes = self.hidden
        # Dispatch pulls scale metadata in uint32 units.  Per-tensor interprets
        # each word as four E8M0 bytes; blockwise interprets it as one FP32
        # scale.  In both modes the atom covers 128 K elements, so dispatch
        # byte plumbing stays unchanged.
        sf_atom_k_elements = Fp8DispatchScaleAtomK
        logical_sf_uint32_per_token = (
            (self.hidden + sf_atom_k_elements - 1) // sf_atom_k_elements
        )
        if self.fp8_scale_mode == "mxfp4_hybrid":
            # One logical FP32 activation scale is replicated across a
            # 16-byte row so dispatch and TMA keep aligned transactions.
            self.sf_uint32_per_token = 4
        else:
            self.sf_uint32_per_token = (
                _round_up(logical_sf_uint32_per_token, 4)
                if self.fp8_scale_mode == "blockwise"
                else logical_sf_uint32_per_token
            )
        # Cross-rank totals: per-rank count * world_size.
        self.num_total_experts = world_size * self.num_experts_per_rank

        is_swap_ab = getattr(self, "is_swap_ab", False)
        self.cluster_tile_tokens = (
            self.mma_tiler_mnk[1] * cluster_shape_mnk[1]
            if is_swap_ab
            else self.mma_tiler_mnk[0] * cluster_shape_mnk[0]
        )

        # Cache region sizing inputs used by workspace layout and __call__.
        (
            self.pool_token_capacity,
            self.pool_sf_capacity,
            self.pool_task_tile_capacity,
        ) = self._pool_shapes()

        # Cohabiting warps before the dispatch group: one or two
        # epilogue/WGMMA warpgroups plus TMA-A/TMA-B/scheduler and the empty
        # old-MMA warp.
        # Non-dispatch, non-token-back warps.  When the producer roles are
        # folded into the dispatch warpgroup they are already counted by
        # TokenComm's num_dispatch_warps, so only the epilogue remains.
        num_other_warps = len(self.epilogue_warp_id) + (
            0 if self.fold_producer_warps else 4
        )

        # For token_back_by_dispatch, the dispatch warp pushes fc2 results
        # from the local pool workspace back to each source rank's internal
        # combine target.
        # Count every FC2 CTA publish in one token cluster tile. Hidden tiles
        # are rounded to complete hidden clusters, and every CTA along the
        # token-cluster axis independently publishes its output rows.
        if token_back_by_dispatch:
            if is_swap_ab:
                hidden_tile = self.mma_tiler_mnk[0]
                hidden_cluster = cluster_shape_mnk[0]
                token_cluster = cluster_shape_mnk[1]
            else:
                hidden_tile = self.mma_tiler_mnk[1]
                hidden_cluster = cluster_shape_mnk[1]
                token_cluster = cluster_shape_mnk[0]
            fc2_publishes = (
                (
                    self.hidden + hidden_tile * hidden_cluster - 1
                )
                // (hidden_tile * hidden_cluster)
                * hidden_cluster
                * token_cluster
            )
        else:
            fc2_publishes = 0
        # Tail-split pair tasks: a split tail block publishes fc2_done
        # token_cluster * ceil(W2/2) times; the walker needs the CTA tile size.
        fc2_publishes_split_tail = 0
        cta_tile_tokens = None
        if token_back_by_dispatch and tail_split_pairs:
            if token_cluster != 2 or hidden_cluster != 1:
                raise ValueError(
                    "tail_split_pairs requires a token-side cluster of 2 and a "
                    f"weight-side cluster of 1; got cluster_shape_mnk="
                    f"{tuple(cluster_shape_mnk)} (swap_ab={is_swap_ab})."
                )
            hidden_tiles = (self.hidden + hidden_tile - 1) // hidden_tile
            fc2_publishes_split_tail = token_cluster * ((hidden_tiles + 1) // 2)
            cta_tile_tokens = self.cluster_tile_tokens // token_cluster

        # Internode early return: the node-local blocks' FC2 runs last and the
        # dispatch warps reduce and return the node partials meanwhile
        # (non-swap epi_warps layouts).  Gate on >= 8 MiB of BF16 return payload
        # (T>=1024 for wide hidden=7168, T>=2048 for narrow hidden=2560; below
        # that the short RDMA return does not repay deferred-FC2 L2 loss).
        early_return = (
            self.enable_nccl_gin
            and not token_back_by_dispatch
            and not is_swap_ab
            and self.max_tokens_per_rank >= 1024
            and self.max_tokens_per_rank * self.hidden * 2 >= 8 * 1024 * 1024
            and TokenInPullTokenBackPush.early_return_eligible(
                hidden=self.hidden, active_dispatch_warps=active_dispatch_warps
            )
        )
        # Two-phase early return splits remote blocks into even/odd halves.
        # Wide models (hidden > 4096) pay a heavy extra weight read from that
        # split, so T=2048..4096 keep one return phase with half the experts in
        # seg0, switching to two phases from T>=8192.  Narrow models keep two
        # phases from T>=2048 with a smaller seg0 prefix.
        ret_phases = (
            2
            if early_return
            and (
                self.max_tokens_per_rank >= 8192
                if self.hidden > 4096
                else self.max_tokens_per_rank >= 2048
            )
            else 1
        )
        self.token_comm = TokenInPullTokenBackPush(
            world_size=self.world_size,
            combine_format=self.combine_format,
            grouped_token_back=grouped_token_back,
            num_topk=self.num_topk,
            num_experts_per_rank=self.num_experts_per_rank,
            num_total_experts=self.num_total_experts,
            hidden=self.hidden,
            fc1_token_dtype=cutlass.BFloat16 if self.bf16_dispatch else self.ab_dtype,
            token_back_by_dispatch=token_back_by_dispatch,
            fc2_publishes_per_token_cluster_tile=fc2_publishes,
            fc2_publishes_per_split_tail_tile=fc2_publishes_split_tail,
            cta_tile_tokens=cta_tile_tokens,
            token_back_reduce_topk=(
                token_back_by_dispatch and fc2_in_kernel_topk_reduce
            ),
            token_back_standalone=self.token_back_standalone,
            sf_uint32_per_token=0 if self.bf16_dispatch else self.sf_uint32_per_token,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            cluster_tile_tokens=self.cluster_tile_tokens,
            cluster_shape_mn=self.cluster_shape_mn,
            dispatch_warp_start=self.dispatch_warp_id[0],
            num_other_warps=num_other_warps,
            is_swap_ab=is_swap_ab,
            sf_atom_swizzled=(
                self.fp8_scale_mode not in (
                    "blockwise", "mxfp4_hybrid"
                )
            ),
            flag_batch=flag_batch,
            max_tokens_per_rank=self.max_tokens_per_rank,
            active_dispatch_warps=active_dispatch_warps,
            # Only the active dispatch warps get a pull-buffer slot; the idle
            # slots would otherwise cost 3 * hidden_bytes of AB-stage SMEM.
            compact_pull_buffer=compact_pull_buffer,
            pull_batch=1 if self.enable_nccl_gin else dispatch_pull_rows,
            pull_rotate=False if self.enable_nccl_gin else dispatch_pull_rotate,
            dispatch_pull_depth=dispatch_pull_depth,
            dispatch_pull_aux_tma=dispatch_pull_aux_tma,
            dispatch_pull_batch=dispatch_pull_batch,
            deterministic_slots=self.deterministic,
            # Hopper rail-proxy internode (not the Blackwell relay path).
            rail_ranks_per_node=self.ranks_per_node,
            rail_proxy_gin=self.enable_nccl_gin,
            global_rank=self.local_rank,
            num_tail_reduce_warps=(
                len(self.epilogue_warp_id) if self.enable_nccl_gin else 0
            ),
            early_return=early_return,
            num_seg1_signal_warps=len(self.epilogue_warp_id) if early_return else 0,
            ret_phases=ret_phases,
            node_dedup=self.gin_node_dedup,
        )
        if self.enable_nccl_gin:
            # Node-local sources fill the first rows of every expert; their
            # full token blocks are scheduled before any block that needs
            # remote rows (those land after the RDMA payload).
            self.sched_local_source_begin = self.token_comm.node_rank_base
            self.sched_local_source_count = self.token_comm.rail_ranks_per_node
            self.sched_defer_local_fc2 = self.token_comm.early_return
            self.sched_ret_phases = self.token_comm.ret_phases
            self.sched_num_sources = self.world_size
            if self.token_comm.ret_phases == 2:
                # Only the leading experts run their local FC1 ahead of the
                # remote blocks (enough to cover the remote rows' arrival);
                # narrow models (hidden <= 4096) have tiny payloads and benefit
                # from seg0=0 so remote blocks/returns start immediately and
                # every local expert keeps its FC1->FC2 in L2 in last_segment.
                self.sched_seg0_fc1_experts = (
                    max(1, round(self.num_experts_per_rank * 2 / 3))
                    if self.hidden > 4096
                    else 0
                )
            elif self.token_comm.early_return and self.max_tokens_per_rank >= 2048:
                # Wide T=2048..4096 single-phase early return: half the
                # experts cover RDMA payload arrival while the rest stays in
                # the deferred segment to overlap with the return put.
                self.sched_seg0_fc1_experts = max(
                    1, self.num_experts_per_rank // 2
                )

        if rank_dedup not in ("off", "dispatch", "bf16", "both", "local_partials"):
            raise ValueError(f"unknown rank dedup mode: {rank_dedup}")
        if direct_whole_rows and not (whole_token_training and deterministic and rank_dedup == "both"):
            raise ValueError("Direct training rows require deterministic whole-token combine")
        if whole_token_training:
            if (rank_dedup not in ("both", "local_partials") or rank_return_dtype != "bf16"
                    or self.fp8_scale_mode != "blockwise"):
                raise ValueError("Whole-token training requires blockwise FP8 and full BF16 rank combine")
            if direct_whole_rows:
                rank_combine_min_copies = num_topk
                if generate_c:
                    if not (balanced_rank_routes and apply_topk_in_fc1 and not is_swap_ab):
                        raise ValueError("Direct forward rows require balanced non-SwapAB training with FC1 weights")
                    training_direct_min_copies = num_topk
            else:
                rank_dedup = "local_partials"
        if generate_c and rank_dedup == "both":
            direct_return = balanced_rank_routes and deterministic and apply_topk_in_fc1 and (
                training_direct_min_copies is not None or use_direct_training_return(
                    max_tokens_per_rank, num_topk, world_size, self.num_experts_per_rank, hidden,
                )
            )
            if direct_return and training_direct_min_copies is not None:
                rank_combine_min_copies = training_direct_min_copies
            if not direct_return:
                rank_dedup = "local_partials"
        self.guard_blockwise_scale_reads = whole_token_training and generate_c and not is_swap_ab
        self.direct_rank_rows = rank_dedup in ("both", "bf16")
        self.rank_dedup = rank_dedup != "off"
        self.dedup_combine = rank_dedup in ("both", "bf16", "local_partials")
        if rank_return_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported rank return dtype: {rank_return_dtype}")
        self.dedup_partial_dtype = (
            cutlass.Float32 if rank_return_dtype == "fp32" and rank_dedup != "bf16" else cutlass.BFloat16
        )
        self.whole_token_return = whole_token_training or (
            training_direct_min_copies == num_topk == 6 and self.direct_rank_rows
            and self.dedup_combine and self.dedup_partial_dtype is cutlass.BFloat16
            and apply_topk_in_fc1 and deterministic and generate_c and balanced_rank_routes
        )
        if whole_token_inference:
            if not (rank_dedup == "both" and rank_return_dtype == "bf16"
                    and not generate_c and apply_topk_in_fc1 and balanced_rank_routes
                    and rank_combine_min_copies == num_topk):
                raise ValueError("Whole-token inference requires BF16 return of complete routed groups")
            self.whole_token_return = True
        self.receiver_repairs = repair_rank_partials and not self.whole_token_return
        self.warp_route_masks = self.receiver_repairs and warp_route_masks
        self.repair_with_residual = self.receiver_repairs and repair_with_residual
        if self.receiver_repairs and not (
            self.dedup_combine and self.dedup_partial_dtype is cutlass.BFloat16
            and self.fp8_scale_mode == "blockwise" and apply_topk_in_fc1
        ):
            raise ValueError("Rank partial repair requires blockwise FP8, BF16 combine and preweighted expert rows")
        if self.rank_dedup:
            if rank_ragged_stripe_rows not in (0, 1, 2, 4):
                raise ValueError("rank_ragged_stripe_rows must be 0, 1, 2 or 4")
            self.token_comm.ragged_stripe_rows = (
                rank_ragged_stripe_rows if self.dedup_combine and not self.deterministic else 0
            )
            self.token_comm.peer_stripe_rows = (
                rank_source_stripe_rows(
                    self.max_tokens_per_rank, self.num_topk, self.world_size,
                    self.num_total_experts, self.hidden, self.intermediate_downproj,
                )
                if self.dedup_combine and not self.deterministic else 0
            )
            # One FP32 partial fits in the same wire bytes as two BF16 expert rows.
            if rank_combine_min_copies not in (3, 4, 5) and not self.whole_token_return:
                raise ValueError("rank_combine_min_copies must be 3, 4 or 5")
            self.token_comm.combine_min_copies = 1 if rank_dedup == "local_partials" else rank_combine_min_copies
            self.token_comm.publish_repair_bound = self.receiver_repairs and self.dedup_combine
            self.token_comm.publish_repair_residual = self.repair_with_residual
            self.token_comm.dedup_combine = self.dedup_combine
            self.token_comm.dedup_partial_dtype = self.dedup_partial_dtype
            if ((token_back_mode != "reuse_dispatch_warps" and (self.dedup_combine or token_back_mode != "epi_warps"))
                    or fc2_in_kernel_topk_reduce or hidden % 128
                    or not 1 <= num_topk <= 32 or world_size > 32):
                raise ValueError("rank dedup requires reused dispatch warps, "
                                 "hidden aligned to 128, and topk/world size <= 32")
            self.token_comm.dedup_score_in_fc1 = apply_topk_in_fc1 or (rank_dedup == "local_partials" and not generate_c)

        # Region layout (same call drives both get_workspace_sizes() and the
        # __call__ partition).
        self._local_region_specs = self._build_local_region_specs()
        if self.bf16_dispatch:
            self._local_region_specs.append(
                _RegionSpec("dispatch_bf16", cutlass.Uint8, (self.pool_token_capacity, self.hidden * 2), 128)
            )
        self._shared_region_specs = self._build_shared_region_specs()
        self._local_offsets, self._local_total = _layout_regions(
            self._local_region_specs
        )
        self._shared_offsets, self._shared_total = _layout_regions(
            self._shared_region_specs
        )
        self._local_region_by_name: Dict[str, _RegionSpec] = {
            r.name: r for r in self._local_region_specs
        }
        self._shared_region_by_name: Dict[str, _RegionSpec] = {
            r.name: r for r in self._shared_region_specs
        }
        if self.bf16_dispatch:
            from ..hopper.bf16_dispatch import Bf16DispatchRowQuant

            self.token_comm.dispatch_row_transform = Bf16DispatchRowQuant(
                self.hidden, self.sf_uint32_per_token,
                self._local_offsets["l1_token_buffer"] - self._local_offsets["dispatch_bf16"],
            )
        local_leading = self._local_offsets["l1_token_buffer"]
        shared_leading = self._shared_offsets["src_token_topk_idx"]
        self.local_zero_i32_count = local_leading // 4
        self.shared_zero_i32_count = shared_leading // 4

        # Single-node FP8 inference pull protocol (verified bit-exact across
        # Swap-AB & Native Pull): single-barrier tail, skip empty experts,
        # live count push, and single-group schedule shortcut.
        if (
            self.fp8_scale_mode in ("blockwise", "per_tensor")
            and self.world_size > 1
            and not self.enable_nccl_gin
            and not self.rank_dedup
            and not self.generate_c
            and not self.deterministic
            and not self.grouped_token_back
            and not self.fc2_in_kernel_topk_reduce
            and not self.bf16_dispatch
        ):
            tc = self.token_comm
            tc.single_barrier_tail = True
            tc.pull_skip_empty_experts = True
            tc.push_live_counts = True
            self._sched_group_shortcut = True
            self._skip_empty_epilogue = True

    def sched_ext_fc1_peek_threshold(self) -> int:
        # Peek threshold must match the spin threshold (physical token-N tile)
        # so an early peek hit does not skip the spin and expose stale pool rows.
        return self.cluster_tile_tokens

    # =========================================================================
    # SMEM budget hook (base override)
    # =========================================================================

    def _dispatch_smem_bytes(self) -> int:
        """SMEM for dispatch pull mbarriers, expert scratch, and token buffer.

        Must match ``TokenInPullTokenBackPush.extra_smem_storage_class``:
        ``pull_mbar[Int64, token_comm.num_pull_barriers] + smem_expert_count[Int32, token_comm.smem_expert_count_slots]
        + pull_buffer[Uint8, token_comm.pull_buffer_bytes()]`` (one slot per
        *active* dispatch warp with ``compact_pull_buffer``).
        Standalone token-back adds ``tb_pull_mbar[Int64, 4]`` and
        ``tb_pull_buffer[Uint8, 4 * tb_chunk_bytes]``.
        """
        pull_mbar_bytes = self.token_comm.num_pull_barriers * 8
        expert_count_bytes = self.token_comm.smem_expert_count_slots * 4
        pull_buffer_bytes = self.token_comm.pull_buffer_bytes()
        total = (
            _round_up(pull_mbar_bytes, 16)
            + _round_up(expert_count_bytes, 16)
            + _round_up(pull_buffer_bytes, 128)
        )
        if self.token_comm.early_return:
            # ret_mbar[Int64, stages] (ret_buffer aliases pull_buffer;
            # pull_buffer_bytes() already covers max(pull, ret_buffer)).
            total += (
                _round_up(self.token_comm.gin_reduce_stages * 8, 16)
                + 128
            )
        if self.token_back_standalone:
            total += (
                _round_up(_DispatchWarpCount * 8, 16)
                + _round_up(
                    _DispatchWarpCount * self.token_comm.tb_chunk_bytes, 128
                )
            )
        return total

    def _smem_misc_budget_bytes(self) -> int:
        """Base misc reservation plus dispatch-warp SMEM."""
        return super()._smem_misc_budget_bytes() + self._dispatch_smem_bytes()

    # =========================================================================
    # Pool sizing (first-principles; identical to the NVFP4 path)
    # =========================================================================

    def _pool_shapes(self) -> Tuple[int, int, int]:
        world_size = self.world_size
        max_tokens_per_rank = self.max_tokens_per_rank
        num_topk = self.num_topk
        num_experts_per_rank = self.num_experts_per_rank
        token_padding_block = self.token_padding_block
        sf_padding_block = self.sf_padding_block
        counter_tile_tokens = (
            self.cluster_tile_tokens
        )

        max_recv = world_size * max_tokens_per_rank
        max_per_token = min(num_topk, num_experts_per_rank)
        raw = (
            max_recv * max_per_token
            + num_experts_per_rank * (token_padding_block - 1)
        )
        pool_token_capacity = _round_up(raw, token_padding_block)
        pool_sf_capacity = (
            (pool_token_capacity // token_padding_block) * sf_padding_block
        )
        # Data and SF expert segments may have different padding. Bound the
        # SF plane independently when one data block spans several SF blocks.
        sf_raw = (
            self.max_tokens_per_rank * self.num_topk * self.world_size
            + num_experts_per_rank * (sf_padding_block - 1)
        )
        pool_sf_capacity = max(pool_sf_capacity, _round_up(sf_raw, sf_padding_block))
        pool_task_tile_capacity = (
            (pool_token_capacity + counter_tile_tokens - 1)
            // counter_tile_tokens
            + num_experts_per_rank
        )
        return (
            pool_token_capacity,
            pool_sf_capacity,
            pool_task_tile_capacity,
        )

    # =========================================================================
    # Region tables
    # =========================================================================




    def _build_local_region_specs(self) -> List[_RegionSpec]:
        pool_token_capacity = self.pool_token_capacity
        pool_sf_capacity = self.pool_sf_capacity
        pool_task_tile_capacity = self.pool_task_tile_capacity
        num_experts_per_rank = self.num_experts_per_rank
        num_total_experts = self.num_total_experts
        hidden_bytes = self.hidden_bytes
        sf_uint32_per_token = self.sf_uint32_per_token
        intermediate_downproj = self.intermediate_downproj
        sf_padding_block = self.sf_padding_block

        sf_total_rows_upper = (
            pool_token_capacity + num_experts_per_rank * sf_padding_block
        )
        per_tensor_sf_cols = intermediate_downproj // Fp8E8M0SfVecSize
        sf_block_cols = (
            ((per_tensor_sf_cols + 3) // 4) * 4
        )
        cluster_token_ctas = (
            self.cluster_shape_mn[1]
            if getattr(self, "is_swap_ab", False)
            else self.cluster_shape_mn[0]
        )
        fc1_done_slots = pool_task_tile_capacity * cluster_token_ctas

        # Accumulating counters are front-placed so kernel_tail can reset them
        # as one contiguous Int32 prefix before the next launch.
        counter_specs: List[_RegionSpec] = [
            _RegionSpec(
                "l1_arrival_count",
                cutlass.Int32,
                (pool_task_tile_capacity,),
                16,
            ),
            _RegionSpec(
                "expert_send_count",
                cutlass.Int64,
                # One reservation set per source this rank prepares: its own
                # tokens, plus (internode) every remote origin it proxies,
                # once per return phase (even / odd tokens).
                (
                    num_total_experts
                    * (1 + self.num_remote_slots * self.token_comm.ret_phases),
                ),
                16,
            ),
            _RegionSpec(
                "grid_sync_counter",
                cutlass.Int32,
                (_GridSyncSlotCount,),
                16,
            ),
            _RegionSpec(
                "fc1_done_counter",
                cutlass.Int64 if getattr(self, "fc1_ready_mask", False) else cutlass.Int32,
                (fc1_done_slots,),
                16,
            ),
        ]

        if self.token_back_by_dispatch:
            counter_specs.append(
                _RegionSpec(
                    "fc2_done_counter",
                    cutlass.Int32,
                    (num_experts_per_rank,),
                    16,
                )
            )

        if self.load_balance_mode == "atomic_counter":
            counter_specs.append(
                _RegionSpec(
                    "load_balance_counter",
                    cutlass.Int32,
                    (1,),
                    16,
                )
            )

        if self.enable_nccl_gin:
            # [0] = this rank's valid-token count, [1 + s] = the count of the
            # remote origin proxied under slot s (atomicMax of token + 1).
            counter_specs.append(
                _RegionSpec(
                    "gin_token_count",
                    cutlass.Int32,
                    (1 + self.num_remote_slots,),
                    16,
                )
            )
            if self.token_comm.gin_node_dedup:
                # Node dedup: per (remote slot, CTA) own tokens hitting the
                # slot's node (atomics; reset with the prefix).
                counter_specs.append(
                    _RegionSpec(
                        "gin_dd_count",
                        cutlass.Int32,
                        (self.num_remote_slots * self.token_comm.gin_dd_max_ctas,),
                        16,
                    )
                )
            if self.token_comm.early_return:
                # Epilogue warps done with the earlier segments (one 16-bit
                # count per return phase), and per (slot, token chunk) the
                # reducers done with the chunk.
                counter_specs.append(
                    _RegionSpec("gin_seg1_done", cutlass.Int32, (1,), 16)
                )
                counter_specs.append(
                    _RegionSpec(
                        "gin_ret_chunk_done",
                        cutlass.Int32,
                        (self.num_remote_slots * self.token_comm.gin_ret_chunks,),
                        16,
                    )
                )

        if self.grouped_token_back:
            # Per-(src_rank, src_token) group size / arrival counters plus the
            # dispatch-complete gate; all in the zeroed prefix.  group_rows
            # (the member lists) and token_rank_mask are count/mask-guided,
            # so they live in the (unzeroed) data area below.
            counter_specs.append(
                _RegionSpec(
                    "group_count",
                    cutlass.Int32,
                    (self.world_size * self.max_tokens_per_rank,),
                    16,
                )
            )
            counter_specs.append(
                _RegionSpec(
                    "group_done",
                    cutlass.Int32,
                    (self.world_size * self.max_tokens_per_rank,),
                    16,
                )
            )
            counter_specs.append(
                _RegionSpec(
                    "dispatch_done_counter",
                    cutlass.Int32,
                    (1,),
                    16,
                )
            )

        specs = counter_specs
        # Data buffers start at l1_token_buffer. The persistent NVLink phase
        # counter is intentionally after the reset prefix.
        specs += [
            _RegionSpec(
                "l1_token_buffer",
                cutlass.Uint8,
                (pool_token_capacity, hidden_bytes),
                128,
            ),
            _RegionSpec(
                "nvlink_barrier_counter",
                cutlass.Int32,
                (1,),
                16,
            ),
            # Persistent internode counters, outside the reset prefix like the
            # NVLink phase: [0] launches (the payload flags compare against
            # it), [1] early-return phases run (gin_seg1_flag rounds).  The
            # shim carries both, with the NVLink phase, across a recompile
            # (the flags live in the session's GIN arena).
            _RegionSpec(
                "gin_epoch",
                cutlass.Int32,
                (2,),
                16,
            ),
        ]
        if self.enable_nccl_gin and self.token_comm.gin_node_dedup:
            # Node dedup, read by the internode TopkReduce after the kernel
            # (outside the reset prefix): per slot the compacted row count or
            # -1, and per (slot, own token) its compacted row (hitting tokens
            # of compacted slots only).
            specs += [
                _RegionSpec("gin_dd_mode", cutlass.Int32, (self.num_remote_slots,), 16),
                _RegionSpec(
                    "gin_dd_row", cutlass.Int32,
                    (self.num_remote_slots, self.max_tokens_per_rank), 16,
                ),
            ]
        specs += [
            _RegionSpec(
                "l1_sf_buffer",
                cutlass.Int32,
                (pool_sf_capacity * sf_uint32_per_token,),
                16,
            ),
            _RegionSpec(
                "l1_topk_weights_buffer",
                cutlass.Float32,
                (pool_token_capacity,),
                16,
            ),
            _RegionSpec(
                "token_src_metadata",
                cutlass.Uint8,
                (pool_token_capacity, _TokenMetadataBytes),
                16,
            ),
            _RegionSpec(
                "fc1_output",
                self.ab_dtype,
                (pool_token_capacity, intermediate_downproj),
                128,
            ),
            _RegionSpec(
                "fc1_output_sf",
                cutlass.Float32
                if self.fp8_scale_mode in (
                    "blockwise", "mxfp4_hybrid"
                )
                else cutlass.Float8E8M0FNU,
                (
                    (pool_token_capacity, self.fc2_activation_sf_storage_cols)
                    if self.fp8_scale_mode in (
                        "blockwise", "mxfp4_hybrid"
                    )
                    else (sf_total_rows_upper, sf_block_cols)
                ),
                128,
            ),
        ]

        if self.token_back_by_dispatch:
            specs.append(
                _RegionSpec(
                    "fc2_output_workspace",
                    cutlass.BFloat16,
                    (pool_token_capacity, 1, self.hidden),
                    128,
                )
            )

        if self.dedup_combine:
            # Per-dispatch-CTA compact stream; no cross-CTA queue atomics.
            specs.append(_RegionSpec("merge_list", cutlass.Int32,
                                     (self.world_size*self.max_tokens_per_rank*self.num_topk + _MaxDispatchCtas * self.token_comm.active_dispatch_warps,), 16))
        if self.rank_dedup:
            specs.append(_RegionSpec("rank_routes", cutlass.Int32,
                                     (2 * self.world_size * self.max_tokens_per_rank * self.num_topk, 3), 16))
        if self.direct_rank_rows:
            specs.append(_RegionSpec("rank_row_addresses", cutlass.Int64, (pool_token_capacity,), 16))
        specs.append(self._expert_token_sizes_snapshot_spec())
        if self.deterministic:
            specs.append(self._cta_expert_hist_spec())
        if self.grouped_token_back:
            specs.append(
                _RegionSpec(
                    "group_rows",
                    cutlass.Int32,
                    (self.world_size * self.max_tokens_per_rank * self.num_topk,),
                    16,
                )
            )
            specs.append(
                _RegionSpec(
                    "token_rank_mask",
                    cutlass.Int32,
                    (self.max_tokens_per_rank,),
                    16,
                )
            )

        specs.append(self._expert_token_sizes_snapshot_spec())
        if self.deterministic:
            specs.append(self._cta_expert_hist_spec())
        return specs

    def _expert_token_sizes_snapshot_spec(self) -> _RegionSpec:
        """Per-expert routed token counts preserved past the kernel tail.

        ``expert_recv_count_sum`` (shared workspace) is re-zeroed by the tail
        for the next launch; CTA 0 copies its low 32 bits here first so the
        host can derive the per-expert pool layout (weight-gradient prefix
        sums) after the launch.  Lives in the data area, outside the
        zero-prefix that the tail resets.
        """
        return _RegionSpec(
            "expert_token_sizes_snapshot",
            cutlass.Int32,
            (self.num_experts_per_rank,),
            16,
        )

    # =========================================================================
    # Public: host-side region lookup
    # =========================================================================

    def region_view(self, name: str, *, shared: bool = False):
        """Return ``(byte_offset, nbytes, cute_dtype, shape)`` of a workspace
        region so a host can view the raw byte buffer after the launch
        (e.g. ``fc1_output``, ``fc1_output_sf``, ``token_src_metadata``,
        ``expert_token_sizes_snapshot``; ``shared=True`` selects the symmetric
        workspace)."""
        offsets = self._shared_offsets if shared else self._local_offsets
        by_name = self._shared_region_by_name if shared else self._local_region_by_name
        if name not in by_name:
            raise KeyError(f"unknown {'shared' if shared else 'local'} region {name!r}")
        spec = by_name[name]
        return offsets[name], spec.nbytes, spec.cute_dtype, tuple(spec.shape)

    def _cta_expert_hist_spec(self) -> _RegionSpec:
        """Per-CTA routing histogram consumed by the deterministic dispatch
        (``TokenInPullTokenBackPush._dispatch_prep_deterministic``): row
        ``cta`` holds this CTA's route count per global expert; every launch
        rewrites rows ``[0, sm_count)`` so no reset is needed."""
        return _RegionSpec(
            "cta_expert_hist",
            cutlass.Int32,
            (_MaxDispatchCtas, self.num_total_experts),
            16,
        )

    def _build_shared_region_specs(self) -> List[_RegionSpec]:
        world_size = self.world_size
        num_topk = self.num_topk
        max_tokens_per_rank = self.max_tokens_per_rank
        num_experts_per_rank = self.num_experts_per_rank

        max_slot = max_tokens_per_rank * num_topk

        counter_specs = [
            _RegionSpec(
                "expert_recv_count",
                cutlass.Int64,
                (world_size, num_experts_per_rank),
                16,
            ),
            _RegionSpec(
                "expert_recv_count_sum",
                cutlass.Int64,
                (num_experts_per_rank,),
                16,
            ),
        ]
        specs = counter_specs
        specs += [
            _RegionSpec(
                "src_token_topk_idx",
                cutlass.Int32,
                (num_experts_per_rank, world_size, max_slot),
                16,
            ),
            _RegionSpec(
                "nvlink_barrier_signal",
                cutlass.Int32,
                (_NvlinkSlotCount,),
                16,
            ),
        ]

        if self.enable_nccl_gin:
            slots = self.num_remote_slots
            hidden = self.hidden
            specs += [
                # Monotonic per-launch flags: payload of slot s landed here
                # (read by this node's owners).  Never reset.
                _RegionSpec("gin_payload_flag", cutlass.Int32, (slots,), 16),
                # Early return: +1 per node rank and phase whose segments are
                # stored (monotonic, never reset).  Allocated with or without
                # the early return so the arena layout of a session does not
                # depend on the compiled layout.
                _RegionSpec("gin_seg1_flag", cutlass.Int32, (1,), 16),
            ]
            specs += [
                # Stage 1 landing planes (RDMA destination, then LSA source).
                _RegionSpec(
                    "gin_recv_topk_idx", cutlass.Int64,
                    (slots, max_tokens_per_rank, num_topk), 128,
                ),
                _RegionSpec(
                    "gin_recv_topk_weights", cutlass.Float32,
                    (slots, max_tokens_per_rank, num_topk), 128,
                ),
                _RegionSpec(
                    "gin_recv_token", cutlass.Uint8,
                    (slots, max_tokens_per_rank, self.hidden_bytes), 128,
                ),
                _RegionSpec(
                    "gin_recv_sf", cutlass.Int32,
                    (slots, max_tokens_per_rank, self.sf_uint32_per_token), 128,
                ),
                # Node partials: return put source here, destination at origin.
                _RegionSpec(
                    "gin_reduce_buf", cutlass.BFloat16,
                    (slots, max_tokens_per_rank, hidden), 128,
                ),
                _RegionSpec(
                    "gin_remote_partial", cutlass.BFloat16,
                    (slots, max_tokens_per_rank, hidden), 128,
                ),
            ]
            if self.token_comm.gin_node_dedup:
                # Node dedup send planes (Stage 1 put sources): per remote
                # slot the compacted routing (padded with -1), weights, scale
                # words and token rows of the tokens hitting its node.
                specs += [
                    _RegionSpec(
                        "gin_send_topk_idx", cutlass.Int64,
                        (slots, max_tokens_per_rank, num_topk), 128,
                    ),
                    _RegionSpec(
                        "gin_send_topk_weights", cutlass.Float32,
                        (slots, max_tokens_per_rank, num_topk), 128,
                    ),
                    _RegionSpec(
                        "gin_send_token", cutlass.Uint8,
                        (slots, max_tokens_per_rank, self.hidden_bytes), 128,
                    ),
                    _RegionSpec(
                        "gin_send_sf", cutlass.Int32,
                        (slots, max_tokens_per_rank, self.sf_uint32_per_token), 128,
                    ),
                ]

        # The per-topk FC2 plane is an implementation workspace, not public IO.
        # It is the cross-rank STG/TMA target and therefore belongs in the shared
        # symmetric workspace. In-kernel reduce accumulates directly into
        # output_activation (REDG from epi_warps, or bulk reduce push from the
        # dispatch token-back modes) and needs no staging.  Grouped token-back
        # pre-reduces per (src_rank, src_token) on the expert rank, so its
        # inbox is keyed by contributing RANK instead of topk slot. Here
        # unreduced means the final source-rank reduction is still pending.
        if not self.fc2_in_kernel_topk_reduce:
            combine_slots = (
                world_size if self.grouped_token_back else num_topk
            )
            # Rows [0, T): this rank's own (token, topk) cells.  Internode:
            # rows T + s*T + t are the landing rows of the remote origin
            # proxied under slot s (node owners write them like local cells).
            specs.append(
                _RegionSpec(
                    "unreduced_expert_output",
                    self.combine_format.act_dtype,
                    (
                        max_tokens_per_rank * (1 + self.num_remote_slots),
                        combine_slots,
                        self.hidden,
                    ),
                    128,
                )
            )
            if self.combine_format.is_quantized:
                specs.append(
                    _RegionSpec(
                        "combine_sf",
                        self.combine_format.scale_dtype,
                        (
                            max_tokens_per_rank,
                            combine_slots,
                            self.combine_sf_slot_bytes,
                        ),
                        16,
                    )
                )
        if self.dedup_combine and not self.whole_token_return:
            specs.append(_RegionSpec("rank_output", self.dedup_partial_dtype,
                                     (max_tokens_per_rank, world_size, self.hidden), 128))
        return specs

    # =========================================================================
    # Public: workspace size query
    # =========================================================================

    def get_workspace_sizes(self) -> Tuple[int, int]:
        """Return ``(local_ws_bytes, shared_ws_bytes)``."""
        return self._local_total, self._shared_total

    # =========================================================================
    # Workspace partition helpers (mirror the NVFP4 mega kernel)
    # =========================================================================

    @staticmethod
    def _make_typed_view(
        byte_workspace: cute.Pointer,
        byte_offset: int,
        cute_dtype: Any,
        shape: Tuple[int, ...],
        stride: Optional[Tuple[int, ...]],
        assumed_align: int,
    ) -> cute.Tensor:
        """Build a typed view at a 64-bit byte offset from an opaque base."""
        byte_ptr = byte_workspace + Int64(byte_offset)
        typed_iter = cute.make_ptr(
            cute_dtype,
            byte_ptr.toint(),
            AddressSpace.gmem,
            assumed_align=assumed_align,
        )
        return cute.make_tensor(typed_iter, cute.make_layout(shape, stride=stride))

    def _view_local(
        self,
        local_workspace: cute.Pointer,
        name: str,
        *,
        cute_dtype: Optional[Any] = None,
        shape: Optional[Tuple[int, ...]] = None,
        stride: Optional[Tuple[int, ...]] = None,
    ) -> cute.Tensor:
        return self._partition_region(
            local_workspace,
            self._local_offsets,
            self._local_region_by_name[name],
            cute_dtype=cute_dtype,
            shape=shape,
            stride=stride,
        )

    def _view_shared(
        self,
        shared_workspace: cute.Pointer,
        name: str,
        *,
        cute_dtype: Optional[Any] = None,
        shape: Optional[Tuple[int, ...]] = None,
        stride: Optional[Tuple[int, ...]] = None,
    ) -> cute.Tensor:
        return self._partition_region(
            shared_workspace,
            self._shared_offsets,
            self._shared_region_by_name[name],
            cute_dtype=cute_dtype,
            shape=shape,
            stride=stride,
        )


    def _partition_region(
        self,
        byte_workspace: cute.Pointer,
        offsets: Dict[str, int],
        spec: _RegionSpec,
        *,
        cute_dtype: Optional[Any],
        shape: Optional[Tuple[int, ...]],
        stride: Optional[Tuple[int, ...]],
    ) -> cute.Tensor:
        dt = cute_dtype if cute_dtype is not None else spec.cute_dtype
        sh = shape if shape is not None else spec.shape
        st = stride
        if st is None:
            if cute_dtype is None and shape is None:
                st = spec.stride_row_major
            else:
                out: List[int] = [1]
                for d in reversed(list(sh)[1:]):
                    out.append(out[-1] * d)
                out.reverse()
                st = tuple(out)
        return self._make_typed_view(
            byte_workspace, offsets[spec.name], dt, sh, st, spec.align,
        )

    @cute.jit
    def _cta_expert_hist_view(self, local_workspace: cute.Pointer, sm_count):
        """Typed view of ``cta_expert_hist`` (None unless deterministic)."""
        if cutlass.const_expr(not self.deterministic):
            return None
        if cutlass.const_expr(sm_count > _MaxDispatchCtas):
            raise ValueError(
                f"deterministic dispatch supports at most {_MaxDispatchCtas} CTAs, "
                f"got sm_count={sm_count}."
            )
        return self._view_local(local_workspace, "cta_expert_hist")

    # =========================================================================
    # Fused entrypoint
    # =========================================================================

    @cute.jit
    def __call__(
        self,
        # Scale ABI notation: T=tokens, E=local experts, H=hidden, and I=the
        # down-projection width. FC1 produces the gate/up width 2I.
        # User-domain inputs (peer-mapped on the symmetric heap).
        activation: cute.Tensor,           # (T, hidden), dispatch_input_dtype
        # per_tensor: (T, round_up(ceil(H/32), 4)) E8M0 metadata; dispatched,
        # but not used by GEMM dequantization.
        # blockwise: storage (T, round_up(H/128, 4)); the first H/128 FP32
        # activation scales are used by FC1.
        activation_sf: cute.Tensor,
        topk_idx: cute.Tensor,             # (T, num_topk) Int64
        topk_weights: cute.Tensor,         # (T, num_topk) Float32
        # Per-rank model weights (local-only; not in workspace).
        fc1_weight: cute.Tensor,            # (E, H, 2I) FP8; both modes
        # per_tensor: (E, flat_sf) padded/swizzled E8M0 placeholder, unused.
        # blockwise: (E, 2I/128, H/128) FP32 weight scales, used by FC1.
        fc1_weight_sf: cute.Tensor,
        # per_tensor: (1,) FP32, used by FC1; blockwise: (1,) ones, unused.
        fc1_activation_dequant_scale: cute.Tensor,
        # per_tensor: (E,) FP32, used by FC1; blockwise: (E,) ones, unused.
        fc1_weight_dequant_scale: cute.Tensor,
        fc2_weight: cute.Tensor,            # (E, I, H) FP8; both modes
        # per_tensor: (E, flat_sf) padded/swizzled E8M0 placeholder, unused.
        # blockwise: (E, H/128, I/128) FP32 weight scales, used by FC2.
        fc2_weight_sf: cute.Tensor,
        # per_tensor: (1,) FP32, used to quantize FC2 input and dequantize FC2;
        # blockwise: (1,) ones, unused; FC2 uses internal per-token block scales.
        fc2_activation_dequant_scale: cute.Tensor,
        # per_tensor: (E,) FP32, used by FC2; blockwise: (E,) ones, unused.
        fc2_weight_dequant_scale: cute.Tensor,
        # generate_c: raw pre-SwiGLU fc1 gate+up, (pool_rows, intermediate_gateup)
        # BF16 in the kernel's gate/up-interleaved column order, expert-major
        # pool rows padded to token_padding_block.  None unless generate_c=True.
        fc1_c: Optional[cute.Tensor],
        # Final combined output consumed by the caller.
        output_activation: cute.Tensor,    # (T, hidden) BF16
        # Opaque workspaces.
        local_workspace: cute.Pointer,     # uint8 gmem base of local_ws_bytes
        shared_workspace: cute.Pointer,    # uint8 gmem base of shared_ws_bytes
        # Runtime host payload; packed into ``SymBuffer{world_size}``.
        peer_rank_ptr_mapper_host,
        # Codegen / runtime.
        max_active_clusters: cutlass.Constexpr,
        stream,
        # Internode only: nccl4py ``DevComm`` / ``Window`` of the registered
        # arena (every peer-visible buffer above lives inside that window).
        gin_dev_comm=None,
        gin_window=None,
        # Int64 allocator address of the window start (window offsets of the
        # arena regions are ``address - gin_window_base``).
        gin_window_base=None,
        repair_fc2_ptrs: Optional[cute.Tensor] = None,
    ) -> None:
        """Launch the FP8 MegaMoE-complete fused kernel.

        Pointer-mapping contract mirrors the NVFP4 path:
          * ``activation`` / ``activation_sf`` / ``topk_weights`` MUST point
            into memory reachable via
            ``peer_rank_ptr_mapper.ptr_map_to_rank(...)`` (NVSHMEM symmetric
            heap).  Single-rank degenerate runs are allowed.
          * ``topk_idx`` is read on the local rank only.
          * ``fc1_weight`` / ``fc1_weight_sf`` / ``fc2_weight`` /
            ``fc2_weight_sf`` are local-only.

          * Under in-kernel reduce (``fc2_in_kernel_topk_reduce``),
            ``output_activation`` is the cross-rank accumulate target (REDG or
            bulk reduce push) and must also be peer reachable. Under separate
            reduce, peer writes target the internal ``unreduced_expert_output``
            shared-workspace region and ``output_activation`` may be
            rank-local memory.
        """
        if cutlass.const_expr(self.bf16_dispatch and activation.element_type is not cutlass.BFloat16):
            raise ValueError("BF16 dispatch requires BF16 activation input")
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        sm_count = max_active_clusters * cluster_size
        if cutlass.const_expr(self.token_comm.early_return and sm_count < 2):
            raise ValueError(
                "the internode early return reduces on CTAs 1.. while CTA 0 "
                f"posts the return puts; it needs >= 2 CTAs, got sm_count={sm_count}."
            )
        if cutlass.const_expr(
            self.token_comm.early_return
            and sm_count * self.token_comm.num_seg1_signal_warps >= 1 << 16
        ):
            raise ValueError(
                "gin_seg1_done counts the epilogue warps of each return phase in "
                f"16 bits; sm_count={sm_count} x "
                f"{self.token_comm.num_seg1_signal_warps} warps does not fit."
            )
        if cutlass.const_expr(self.dedup_combine and sm_count > _MaxDispatchCtas):
            raise ValueError("persistent grid exceeds the dispatch queue capacity")
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_obj()

        pool_token_capacity = self.pool_token_capacity
        pool_sf_capacity = self.pool_sf_capacity
        hidden = self.hidden
        scale_metadata_bytes_per_token = self.sf_uint32_per_token * 4

        # L1 token buffer: Uint8 view (dispatch_pull byte arith) + fp8 view
        # (fc1 GEMM mainloop).  Same byte offset.
        l1_token_buffer_u8 = self._view_local(local_workspace, "l1_token_buffer")
        l1_token_buffer_fp8 = self._make_typed_view(
            local_workspace,
            self._local_offsets["l1_token_buffer"],
            self.ab_dtype,
            (pool_token_capacity, hidden),
            (hidden, 1),
            self._local_region_by_name["l1_token_buffer"].align,
        )

        # L1 SF buffer: Int32 view is dispatch_pull's wire format.  Per-tensor
        # keeps the atom-swizzled E8M0 view; blockwise stores one FP32 scale per
        # uint32 word in row-major order.
        l1_sf_buffer_i32 = self._view_local(local_workspace, "l1_sf_buffer")
        if cutlass.const_expr(
            self.fp8_scale_mode in ("blockwise", "mxfp4_hybrid")
        ):
            l1_sf_buffer_for_fc1 = self._make_typed_view(
                local_workspace,
                self._local_offsets["l1_sf_buffer"],
                cutlass.Float32,
                (pool_sf_capacity, self.sf_uint32_per_token),
                (self.sf_uint32_per_token, 1),
                self._local_region_by_name["l1_sf_buffer"].align,
            )
        else:
            l1_sf_buffer_for_fc1 = self._make_typed_view(
                local_workspace,
                self._local_offsets["l1_sf_buffer"],
                cutlass.Float8E8M0FNU,
                (pool_sf_capacity, scale_metadata_bytes_per_token),
                (scale_metadata_bytes_per_token, 1),
                self._local_region_by_name["l1_sf_buffer"].align,
            )

        l1_topk_weights_buffer = self._view_local(
            local_workspace, "l1_topk_weights_buffer",
        )
        l1_arrival_count = self._view_local(local_workspace, "l1_arrival_count")
        # token_src_metadata storage = (pool_token_capacity, TokenSrcMetadata.nbytes) Uint8;
        # dispatch_pull writes one packed Int64 per pool token row (see TokenSrcMetadata).
        token_src_metadata = self._view_local(
            local_workspace, "token_src_metadata",
        )
        expert_send_count = self._view_local(local_workspace, "expert_send_count")
        grid_sync_counter = self._view_local(local_workspace, "grid_sync_counter")
        cta_expert_hist = self._cta_expert_hist_view(local_workspace, sm_count)
        nvlink_barrier_counter = self._view_local(
            local_workspace, "nvlink_barrier_counter",
        )
        fc1_output = self._view_local(local_workspace, "fc1_output")
        fc1_output_sf = self._view_local(local_workspace, "fc1_output_sf")
        fc1_done_counter = self._view_local(local_workspace, "fc1_done_counter")

        load_balance_counter: Optional[cute.Tensor] = None
        if cutlass.const_expr(self.load_balance_mode == "atomic_counter"):
            load_balance_counter = self._view_local(
                local_workspace, "load_balance_counter",
            )

        # MoE-domain cross-rank combine target. Separate reduce stages one
        # result per (token, topk) in workspace; in-kernel reduce aliases the
        # public 2D output because writers collapse topk on the fly (epi_warps
        # REDG, or the dispatch modes' cp.reduce bulk push).
        if cutlass.const_expr(self.fc2_in_kernel_topk_reduce):
            combine_target = cute.make_tensor(
                output_activation.iterator,
                cute.make_layout(
                    (self.max_tokens_per_rank, 1, hidden),
                    stride=(hidden, hidden, 1),
                ),
            )
        else:
            combine_target = self._view_shared(
                shared_workspace, "unreduced_expert_output",
            )

        if cutlass.const_expr(self.token_back_by_dispatch):
            fc2_output_workspace_native = self._view_local(
                local_workspace, "fc2_output_workspace",
            )
            fc2_output_workspace_u8 = self._make_typed_view(
                local_workspace,
                self._local_offsets["fc2_output_workspace"],
                cutlass.Uint8,
                (pool_token_capacity * hidden * 2,),
                None,
                self._local_region_by_name["fc2_output_workspace"].align,
            )
            fc2_done_counter = self._view_local(local_workspace, "fc2_done_counter")
            combine_output_comm = cute.recast_tensor(
                combine_target, cutlass.Uint8,
            )
            fc2_output_target = fc2_output_workspace_native
        else:
            fc2_output_workspace_native = None
            fc2_output_workspace_u8 = None
            fc2_done_counter = None
            combine_output_comm = combine_target
            fc2_output_target = combine_target

        # Shared regions.
        src_token_topk_idx = self._view_shared(
            shared_workspace, "src_token_topk_idx",
        )
        expert_recv_count = self._view_shared(shared_workspace, "expert_recv_count")
        expert_recv_count_sum = self._view_shared(
            shared_workspace, "expert_recv_count_sum",
        )
        nvlink_barrier_signal = self._view_shared(
            shared_workspace, "nvlink_barrier_signal",
        )

        # i32 stride=(2,) view onto the i64 ``expert_recv_count_sum`` buffer --
        # low32 bits hold per-expert total token count after _dispatch_barrier;
        # zero-copy alias for sizes-mode scheduling.
        expert_token_sizes = self._view_shared(
            shared_workspace,
            "expert_recv_count_sum",
            cute_dtype=cutlass.Int32,
            shape=(self.num_experts_per_rank,),
            stride=(2,),
        )
        local_zero_prefix = self._make_typed_view(
            local_workspace,
            0,
            cutlass.Int32,
            (self.local_zero_i32_count,),
            (1,),
            16,
        )
        shared_zero_prefix = self._make_typed_view(
            shared_workspace,
            0,
            cutlass.Int32,
            (self.shared_zero_i32_count,),
            (1,),
            16,
        )

        if cutlass.const_expr(self.grouped_token_back):
            group_count = self._view_local(local_workspace, "group_count")
            group_rows = self._view_local(local_workspace, "group_rows")
            group_done = self._view_local(local_workspace, "group_done")
            token_rank_mask = self._view_local(
                local_workspace, "token_rank_mask",
            )
            dispatch_done_counter = self._view_local(
                local_workspace, "dispatch_done_counter",
            )
        else:
            group_count = None
            group_rows = None
            group_done = None
            token_rank_mask = None
            dispatch_done_counter = None

        if cutlass.const_expr(
            self.combine_format.is_quantized
            and not self.fc2_in_kernel_topk_reduce
        ):
            combine_sf_view = self._view_shared(shared_workspace, "combine_sf")
        else:
            combine_sf_view = None

        gin_views = {}
        if cutlass.const_expr(self.enable_nccl_gin):
            gin_views = dict(
                gin_dev_comm=gin_dev_comm,
                gin_window=gin_window,
                gin_window_base=gin_window_base,
                gin_recv_topk_idx=self._view_shared(
                    shared_workspace, "gin_recv_topk_idx",
                ),
                gin_recv_topk_weights=self._view_shared(
                    shared_workspace, "gin_recv_topk_weights",
                ),
                gin_recv_token=self._view_shared(shared_workspace, "gin_recv_token"),
                gin_recv_sf=self._view_shared(shared_workspace, "gin_recv_sf"),
                gin_reduce_buf=self._view_shared(shared_workspace, "gin_reduce_buf"),
                gin_remote_partial=self._view_shared(
                    shared_workspace, "gin_remote_partial",
                ),
                gin_payload_flag=self._view_shared(
                    shared_workspace, "gin_payload_flag",
                ),
                gin_token_count=self._view_local(local_workspace, "gin_token_count"),
                gin_epoch=self._view_local(local_workspace, "gin_epoch"),
            )
            if cutlass.const_expr(self.token_comm.gin_node_dedup):
                if cutlass.const_expr(sm_count > self.token_comm.gin_dd_max_ctas):
                    raise ValueError(
                        f"node dedup counts at most {self.token_comm.gin_dd_max_ctas} "
                        f"CTAs, got sm_count={sm_count}."
                    )
                gin_views.update(
                    gin_send_topk_idx=self._view_shared(
                        shared_workspace, "gin_send_topk_idx",
                    ),
                    gin_send_topk_weights=self._view_shared(
                        shared_workspace, "gin_send_topk_weights",
                    ),
                    gin_send_token=self._view_shared(shared_workspace, "gin_send_token"),
                    gin_send_sf=self._view_shared(shared_workspace, "gin_send_sf"),
                    gin_dd_count=self._view_local(local_workspace, "gin_dd_count"),
                    gin_dd_row=self._view_local(local_workspace, "gin_dd_row"),
                    gin_dd_mode=self._view_local(local_workspace, "gin_dd_mode"),
                )
            if cutlass.const_expr(self.token_comm.early_return):
                gin_views.update(
                    gin_seg1_done=self._view_local(local_workspace, "gin_seg1_done"),
                    gin_seg1_flag=self._view_shared(shared_workspace, "gin_seg1_flag"),
                    gin_ret_chunk_done=self._view_local(
                        local_workspace, "gin_ret_chunk_done",
                    ),
                )

        merge_list = None
        rank_row_addresses = None
        rank_routes = None
        rank_output = None
        if cutlass.const_expr(self.rank_dedup):
            rank_routes = self._view_local(local_workspace, "rank_routes")
        if cutlass.const_expr(self.dedup_combine):
            merge_list = self._view_local(local_workspace, "merge_list")
            if cutlass.const_expr(self.whole_token_return):
                rank_output = combine_target
            else:
                rank_output = self._view_shared(shared_workspace, "rank_output")
        if cutlass.const_expr(self.direct_rank_rows):
            rank_row_addresses = self._view_local(local_workspace, "rank_row_addresses")
        token_comm_args = ExtractedTokenCommArgs(
            merge_list=merge_list, rank_routes=rank_routes, rank_output=rank_output, rank_row_addresses=rank_row_addresses,
            input_token_buffer=activation,
            input_sf_buffer=activation_sf,
            topk_idx=topk_idx,
            input_topk_weights_buffer=topk_weights,
            expert_send_count=expert_send_count,
            expert_recv_count=expert_recv_count,
            expert_recv_count_sum=expert_recv_count_sum,
            src_token_topk_idx=src_token_topk_idx,
            fc1_input_token_buffer=(
                self._view_local(local_workspace, "dispatch_bf16") if self.bf16_dispatch else l1_token_buffer_u8
            ),
            fc1_input_sf_buffer=l1_sf_buffer_i32,
            fc1_input_topk_weights_buffer=l1_topk_weights_buffer,
            fc1_ready_counter=l1_arrival_count,
            token_src_metadata=token_src_metadata,
            group_count=group_count,
            group_rows=group_rows,
            group_done=group_done,
            token_rank_mask=token_rank_mask,
            dispatch_done_counter=dispatch_done_counter,
            combine_sf=combine_sf_view,
            combine_output=combine_output_comm,
            fc2_output_workspace=fc2_output_workspace_u8,
            fc2_done_counter=fc2_done_counter,
            nvlink_barrier_signal=nvlink_barrier_signal,
            nvlink_barrier_counter=nvlink_barrier_counter,
            grid_sync_counter=grid_sync_counter,
            local_zero_prefix=local_zero_prefix,
            shared_zero_prefix=shared_zero_prefix,
            peer_rank_ptr_mapper=peer_rank_ptr_mapper,
            world_size=self.world_size,
            local_rank=peer_rank_ptr_mapper_host.rank_idx,
            num_total_experts=self.num_total_experts,
            num_experts_per_rank=self.num_experts_per_rank,
            num_topk=self.num_topk,
            hidden_bytes=self.token_comm.hidden_bytes,
            sf_uint32_per_token=0 if self.bf16_dispatch else self.sf_uint32_per_token,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            sm_count=sm_count,
            cta_expert_hist=cta_expert_hist,
            **gin_views,
        )

        _fc12_kwargs = dict(
            activation=l1_token_buffer_fp8,
            fc1_weight=fc1_weight,
            activation_sf=l1_sf_buffer_for_fc1,
            fc1_weight_sf=fc1_weight_sf,
            fc1_activation_dequant_scale=fc1_activation_dequant_scale,
            fc1_weight_dequant_scale=fc1_weight_dequant_scale,
            fc1_output=fc1_output,
            fc1_output_sf=fc1_output_sf,
            fc2_weight=fc2_weight,
            fc2_weight_sf=fc2_weight_sf,
            fc2_activation_dequant_scale=fc2_activation_dequant_scale,
            fc2_weight_dequant_scale=fc2_weight_dequant_scale,
            fc2_output=fc2_output_target,
            topk_scores=l1_topk_weights_buffer,
            fc1_done_counter=fc1_done_counter,
            offs=None,
            max_active_clusters=max_active_clusters,
            stream=stream,
            load_balance_counter=load_balance_counter,
            expert_token_sizes=expert_token_sizes,
            expert_source_counts=(
                expert_recv_count if self.sched_local_source_count > 0 else None
            ),
            token_comm_args=token_comm_args,
            fc1_c=fc1_c,
        )
        if cutlass.const_expr(getattr(self, "is_swap_ab", False)):
            Sm90SwapABSwigluFp8Fc12Kernel.__call__(self, **_fc12_kwargs)
        else:
            Sm90SwigluFp8Fc12Kernel.__call__(self, **_fc12_kwargs)

        if cutlass.const_expr(not getattr(self, "defer_reductions", False)):
            # Match the NVFP4/MXFP8 compute graphs: deepgemm folds routing weights
            # into the SwiGLU output before FC1-output quantization, while the
            # transformers graph leaves each term unweighted and applies scores in
            # this standalone reducer.
            if cutlass.const_expr(self.enable_nccl_gin):
                # Node-ordered reduce (I11): local cells of this node's experts in
                # top-k order, then one returned partial per remote node.
                InternodeTopkReduce(
                    self.hidden,
                    self.num_topk,
                    num_experts_per_rank=self.num_experts_per_rank,
                    ranks_per_node=self.ranks_per_node,
                    num_nodes=self.num_nodes,
                    my_node=self.local_rank // self.ranks_per_node,
                    max_tokens_per_rank=self.max_tokens_per_rank,
                    ret_phases=self.token_comm.ret_phases,
                    node_dedup=self.token_comm.gin_node_dedup,
                )(
                    combine_target,
                    topk_idx,
                    self._view_shared(shared_workspace, "gin_remote_partial"),
                    output_activation,
                    stream,
                    dd_mode=gin_views.get("gin_dd_mode"),
                    dd_row=gin_views.get("gin_dd_row"),
                )
            elif cutlass.const_expr(self.whole_token_return):
                self._fold_whole_token(combine_target, topk_idx, output_activation).launch(
                    grid=(self.max_tokens_per_rank, (self.hidden + 1023) // 1024, 1),
                    block=(128, 1, 1), stream=stream)
            elif cutlass.const_expr(self.dedup_combine):
                if cutlass.const_expr(self.receiver_repairs):
                    if cutlass.const_expr(repair_fc2_ptrs is None):
                        raise ValueError("Rank partial repair needs a device FC2 base for each expert rank")
                    self._rank_fold_repaired(rank_output, combine_target, topk_idx, repair_fc2_ptrs, output_activation).launch(
                        grid=(self.max_tokens_per_rank, (self.hidden + 1023) // 1024, 1),
                        block=(128, 1, 1), stream=stream)
                else:
                    self._rank_fold(rank_output, combine_target, topk_idx, topk_weights, output_activation).launch(
                        grid=(self.max_tokens_per_rank, (self.hidden + 1023) // 1024, 1),
                        block=(128, 1, 1), stream=stream)
            # A split kernel leaves the reducer to mxfp4_reduce_tail.py.
            elif cutlass.const_expr(
                not self.fc2_in_kernel_topk_reduce
                and not getattr(self, "_split_reduce_tail", False)
            ):
                score = (
                    topk_weights if cutlass.const_expr(not self.apply_topk_in_fc1)
                    else None
                )
                if cutlass.const_expr(self.grouped_token_back):
                    # Rank-indexed reduce: one pre-reduced (weights already folded
                    # into FC1) row per contributing rank; the per-token rank
                    # bitmask keeps stale slots out of the sum, and the quantized
                    # wire is dequantized to fp32 before accumulating.
                    TopkReduce(
                        self.hidden,
                        self.world_size,
                        self.combine_format,
                        sm_arch=get_cutedsl_target_arch(),
                        sum_order=(
                            "sequential" if self.combine_format.is_quantized
                            else "four_chain"
                        ),
                    )(
                        combine_target,
                        combine_sf_view,
                        output_activation,
                        None,
                        stream,
                        slot_mask=token_rank_mask,
                    )
                else:
                    TopkReduce(
                        self.hidden,
                        self.num_topk,
                        self.combine_format,
                        sm_arch=get_cutedsl_target_arch(),
                        sum_order=(
                            "four_chain" if self.apply_topk_in_fc1 and self.num_topk <= 32
                            else "sequential"
                        ),
                    )(
                        combine_target,
                        None,
                        output_activation,
                        score,
                        stream,
                        topk_idx=topk_idx,
                    )

    # =========================================================================
    # TokenComm delegation surface consumed by the fc1/fc2 base kernel
    # =========================================================================

    def token_comm_extra_smem_storage_class(self) -> type:
        return self.token_comm.extra_smem_storage_class()

    def token_comm_hook_prepare_device_resources(self, token_comm_args):
        self.token_comm.prepare_device_resources(token_comm_args)

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        return self.token_comm.fc1_ready_counter_ptr(token_comm_args)

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args):
        self.token_comm.sched_warp_pre_init_wait(token_comm_args)

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(
        self, token_comm_args, work_tile_info,
    ):
        self.token_comm.fc1_tma_b_predispatch_spin(
            token_comm_args, work_tile_info,
        )

    @cute.jit
    def token_comm_hook_dispatch_warp_body(
        self,
        token_comm_args,
        token_comm_storage,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        self.token_comm.dispatch_warp_body(
            token_comm_args,
            token_comm_storage,
            warp_idx=warp_idx,
            lane_idx=lane_idx,
            tidx=tidx,
        )

    @cute.jit
    def token_comm_hook_token_back_warp_body(
        self,
        token_comm_args,
        token_comm_storage,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        self.token_comm.token_back_warp_body(
            token_comm_args,
            token_comm_storage,
            warp_idx=warp_idx,
            lane_idx=lane_idx,
            tidx=tidx,
        )

    @cute.jit
    def token_comm_hook_tail_reset_shared_counters(
        self,
        token_comm_args,
        *,
        cta_linear_id,
        local_warp_idx,
        lane_idx,
    ):
        self.token_comm.tail_reset_shared_counters(
            token_comm_args,
            cta_linear_id=cta_linear_id,
            local_warp_idx=local_warp_idx,
            lane_idx=lane_idx,
        )

    @cute.jit
    def token_comm_hook_epilogue_tail(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        # Internode: the epilogue warps run their share of the kernel tail
        # (the node reduce) from their own branch, under their register
        # budget; token_comm_hook_kernel_tail then skips them.  They are
        # exactly the tail reduce warps (num_tail_reduce_warps is
        # len(epilogue_warp_id) with GIN, see __init__).
        if cutlass.const_expr(self.token_comm.tail_reduce_in_epilogue):
            self._kernel_tail_snapshot(
                token_comm_args, warp_idx=warp_idx, lane_idx=lane_idx, tidx=tidx,
            )
            self.token_comm.kernel_tail_reduce_warps(
                token_comm_args, warp_idx=warp_idx, lane_idx=lane_idx,
            )

    @cute.jit
    def token_comm_hook_kernel_tail(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        if cutlass.const_expr(self.token_comm.tail_reduce_in_epilogue):
            if warp_idx >= Int32(len(self.epilogue_warp_id)):
                self._kernel_tail_snapshot(
                    token_comm_args, warp_idx=warp_idx, lane_idx=lane_idx, tidx=tidx,
                )
                self.token_comm.kernel_tail(
                    token_comm_args,
                    warp_idx=warp_idx,
                    lane_idx=lane_idx,
                    tidx=tidx,
                )
        else:
            self._kernel_tail_snapshot(
                token_comm_args, warp_idx=warp_idx, lane_idx=lane_idx, tidx=tidx,
            )
            self.token_comm.kernel_tail(
                token_comm_args,
                warp_idx=warp_idx,
                lane_idx=lane_idx,
                tidx=tidx,
            )

    @cute.jit
    def _kernel_tail_snapshot(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        # Snapshot the dispatch-produced per-expert token counts before the
        # generic tail zeroes expert_recv_count_sum between its NVLink
        # barriers.  CTA 0 copies the low 32 bits into the persistent local
        # region; the tail's first grid sync orders this copy before any
        # CTA's shared-prefix reset.  The copy is spread over every thread of
        # the CTA, including warps with no dispatch role that reach this point
        # early: join the whole CTA first (the tail's own barrier, all
        # threads) so the dispatch warps have passed dispatch_barrier, after
        # which expert_recv_count_sum is final.
        pipeline.NamedBarrier(
            barrier_id=self.token_comm.kernel_tail_named_barrier_id,
            num_threads=self.token_comm.kernel_tail_threads,
        ).arrive_and_wait()
        cta_linear_id = self.token_comm._cta_linear_id()
        if cutlass.const_expr(self.dedup_combine):
            # Every CTA is resident. Reuse all existing warps once producers
            # and epilogue have retired; only local completion is required.
            software_grid_sync(token_comm_args.grid_sync_counter, cta_linear_id,
                               token_comm_args.sm_count, tidx)
            if cutlass.const_expr(self.whole_token_return):
                self._push_whole_tokens(token_comm_args, cta_linear_id, warp_idx, lane_idx)
            else:
                self.token_comm.rank_dedup_push(token_comm_args, cta_linear_id, warp_idx, lane_idx)
        if cta_linear_id == Int32(0):
            snapshot_ptr = cute.make_ptr(
                cutlass.Int32,
                token_comm_args.local_zero_prefix.iterator.toint()
                + Int64(self._local_offsets["expert_token_sizes_snapshot"]),
                AddressSpace.gmem,
                assumed_align=16,
            )
            snapshot = cute.make_tensor(
                snapshot_ptr, cute.make_layout((self.num_experts_per_rank,)),
            )
            block_dim_x, _, _ = cute.arch.block_dim()
            expert_idx = Int32(tidx)
            while expert_idx < Int32(self.num_experts_per_rank):
                packed_count = Int64(token_comm_args.expert_recv_count_sum[expert_idx])
                snapshot[expert_idx] = Int32(packed_count & Int64(0xFFFFFFFF))
                expert_idx = expert_idx + block_dim_x


class Sm90MegaMoESwapABFp8Kernel(
    Sm90MegaMoEFp8Kernel,
    Sm90SwapABSwigluFp8Fc12Kernel,
):
    """MegaMoE wiring that reuses token communication with the swap-AB base."""

    pass


class Sm90MegaMoESwapABMxfp4Fp8Kernel(
    Sm90MegaMoEFp8Kernel,
    Sm90SwapABSwigluMxfp4Fp8Fc12Kernel,
):
    """MegaMoE with the packed MXFP4 RS FC12 specialization."""

    # (load balance, cluster) pairs the dispatch-overlap forms take.
    _OVERLAP_SCHEDULES = (("static", (2, 1)), ("atomic_counter", (1, 1)))
    # Largest counter prefix (local + shared, Int32) one CTA clears alone.
    _MAX_SOLO_RESET_I32 = 8192
    # Dispatch-only rank dedup takes the striped rows, the split scatter and
    # the parallel scale store; the INT4 subclass keeps the serial form.
    _SPLIT_RANK_DEDUP = True

    def __init__(
        self, *args, mxfp4_fc2_tail_n8=False,
        mxfp4_fc1_ready_mode="tile", mxfp4_fc2_act_scale_k=64,
        mxfp4_fc2_row_store=False,
        solo_dispatch_preamble=False, early_cta_exit=False,
        k128_mainloop_prefetch=True, skip_empty_epilogue=False,
        dispatch_choose_unroll=-1, dispatch_count_loop=False,
        tail_width_select=False, split_reduce_tail=False,
        dispatch_count_exchange=False,
        **kwargs,
    ):
        from .mxfp4_policy import validate_mxfp4_optional_optimizations

        validate_mxfp4_optional_optimizations(
            fc2_tail_n8=mxfp4_fc2_tail_n8,
            fc1_ready_mode=mxfp4_fc1_ready_mode,
        )
        if mxfp4_fc2_act_scale_k not in (64, 128):
            raise ValueError(
                "mxfp4_fc2_act_scale_k must be 64 or 128, got "
                f"{mxfp4_fc2_act_scale_k!r}."
            )
        # Keep the qualified MXFP4 dispatch storage and output ABI when the
        # shared FP8 constructor gains new optional layouts. The compact pull
        # buffer (one dispatch slot per active warp) is opt-in.
        kwargs.setdefault("compact_pull_buffer", False)
        if kwargs.setdefault("generate_c", False) is not False:
            raise ValueError("MXFP4 currently requires generate_c=False")
        self._mxfp4_fc2_tail_n8 = mxfp4_fc2_tail_n8
        self._mxfp4_fc1_ready_mode = mxfp4_fc1_ready_mode
        # FC1-output channels per FC2-activation scale: 64 (kernel default)
        # or 128 (one promotion per K128 in FC2; needs M256 cooperative
        # tiles).  The flashinfer MXFP4 / NVFP4 configs default to 128.
        self._mxfp4_fc2_act_scale_k = mxfp4_fc2_act_scale_k
        # Requested FC2 row store; built only on the layouts that
        # fc2_row_store_blocker admits, elsewhere the kernel is unchanged.
        if type(mxfp4_fc2_row_store) is not bool:
            raise ValueError("mxfp4_fc2_row_store must be a bool")
        self._mxfp4_fc2_row_store = mxfp4_fc2_row_store
        # The workspace layout is built by the Mega constructor. No device
        # storage is allocated here; final effective-policy validation below
        # still precedes allocation, including for raw-kernel callers.
        self.fc1_ready_mask = mxfp4_fc1_ready_mode == "k256"
        super().__init__(*args, **kwargs)
        self.mxfp4_optimizations = self._resolve_mxfp4_optimizations()
        # With a register budget the prefetch is verified up to 1024 tokens
        # per rank.
        self._k128_mainloop_prefetch = bool(k128_mainloop_prefetch) and not (
            self.reallocate_unfolded_registers and self.max_tokens_per_rank > 1024
        )
        self._skip_empty_epilogue = bool(skip_empty_epilogue)
        self._tail_width_select = bool(tail_width_select)
        # The reduce tail is split out only where it is the plain standalone
        # reducer over a BF16 combine plane.
        self._split_reduce_tail = (
            bool(split_reduce_tail)
            and not self.fc2_in_kernel_topk_reduce
            and not self.grouped_token_back
            and not self.enable_nccl_gin
            and not self.whole_token_return
            and not self.dedup_combine
            and not getattr(self, "defer_reductions", False)
        )
        # One protocol for the hybrid FP4 kernels: single-barrier tail,
        # lane-parallel schedule reads, live count push.
        tc = self.token_comm
        tc.rank_dedup = bool(self.rank_dedup)
        # Dispatch-only rank dedup: interleave an expert's rows across the
        # source ranks (stripe width 1; the base class keeps width 0 without
        # combine dedup), split the route-table scatter over the dispatch
        # warps and store the scale words lane-parallel. Same output bytes.
        if (
            self._SPLIT_RANK_DEDUP
            and self.rank_dedup
            and not self.dedup_combine
            and not self.deterministic
        ):
            tc.ragged_stripe_rows = 1
            tc.parallel_route_scatter = True
            # The parallel store takes four linear scale words per token.
            tc.parallel_scale_store = (
                tc.sf_uint32_per_token == 4 and not tc.sf_atom_swizzled
            )
        tc.single_barrier_tail = True
        tc.pull_skip_empty_experts = True
        tc.push_live_counts = True
        self._sched_group_shortcut = True
        tc.dispatch_choose_unroll = int(dispatch_choose_unroll)
        tc.dispatch_count_loop = bool(dispatch_count_loop)
        overlap = self._overlap_layout_ok()
        # The solo preparation keeps one expert id per pass in registers of
        # the dispatch warps: not with a reduced dispatch budget.
        tc.solo_dispatch_preamble = (
            bool(solo_dispatch_preamble)
            and overlap
            and not self.reallocate_unfolded_registers
        )
        # The early exit needs a counter prefix one CTA can clear.
        tc.early_cta_exit = (
            bool(early_cta_exit)
            and overlap
            and self.local_zero_i32_count + self.shared_zero_i32_count
            <= self._MAX_SOLO_RESET_I32
        )
        tc.dispatch_count_exchange = (
            bool(dispatch_count_exchange)
            and overlap
            and int(self.mma_tiler_mnk[1]) in (8, 16, 32)
        )

    def _overlap_layout_ok(self) -> bool:
        """Layouts the solo preamble, early exit and count exchange take."""
        tc = self.token_comm
        return (
            not self.fold_producer_warps
            and not self.pingpong
            and not self.tail_split_pairs
            and not self.fc2_in_kernel_topk_reduce
            and tc._pull_batch == 1
            and tc.dispatch_pull_depth == 1
            and not tc._pull_rotate
            and not tc.compact_pull_buffer
            and self.num_sched_stages == 1
            and self.fc1_store_offload
            and not self.fc1_early_done_publish
            and (self.load_balance_mode, tuple(self.cluster_shape_mn))
            in self._OVERLAP_SCHEDULES
        )

    def _tail_widths(self) -> tuple:
        """Narrower WGMMA token widths of this kernel; () = none."""
        tc = self.token_comm
        if (
            not self._tail_width_select
            or type(self).__name__ != "Sm90MegaMoESwapABMxfp4Fp8Kernel"
            or self.fp8_scale_mode != "mxfp4_hybrid"
            or tuple(int(v) for v in self.mma_tiler_mnk[1:]) != (32, 128)
            or self._mxfp4_fc1_ready_mode != "tile"
            or self.pingpong
            or self.tail_split_pairs
            or self.fold_producer_warps
            or self.fc2_in_kernel_topk_reduce
            or self.rank_dedup
            or tc.grouped_token_back
            or tc.token_back_standalone
            or tc.enable_token_back
        ):
            return ()
        return (8, 16)

    @cute.jit
    def _set_unfolded_warpgroup_registers(self, warp_idx):
        # With a register budget, test the dispatch warps first and the
        # producers second: the two setmaxnreg of the shared plan, in the
        # other order. Compiled in this order, the FC1 / FC2 K loops of the
        # 8-rank default kernels with a budget are up to 31 instructions
        # shorter per K step (disassembly; the difference holds no
        # floating-point, memory or WGMMA instruction). A budget excludes
        # standalone token-back warps. The rank-dedup dispatch keeps the
        # shared order: its K loops are not shorter in this one.
        if cutlass.const_expr(
            self.reallocate_unfolded_registers and not self.rank_dedup
        ):
            if warp_idx >= cutlass.Int32(self.dispatch_warp_id[0]):
                cute.arch.setmaxregister_decrease(self.dispatch_reg_cnt)
            elif warp_idx >= cutlass.Int32(len(self.epilogue_warp_id)):
                if cutlass.const_expr(
                    self.unfolded_producer_regs > self.unfolded_entry_regs
                ):
                    cute.arch.setmaxregister_increase(self.unfolded_producer_regs)
                else:
                    cute.arch.setmaxregister_decrease(self.unfolded_producer_regs)
        else:
            Sm90SwigluFp8Fc12Kernel._set_unfolded_warpgroup_registers(self, warp_idx)
