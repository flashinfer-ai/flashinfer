# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused fc1+fc2 GLU FP8 MegaMoE kernel for SM90."""

from typing import Literal, Optional, Tuple, Type, Union

import os
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute

try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import Float32
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.hopper_helpers as sm90_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils

from .epilogue_fp8 import Fp8GluEpilogue, NonSwapTileMChoices, NonSwapTileNChoices, WarpThreadCount
from ..moe_nvfp4_swapab.fc1_fc2_fuse_sched import BlockPhase, MoEFusedFc12SchedulerParams
from ..moe_bf16_glu.custom_ext_base import GluMxFp8Fc12SchedExtension
from ..common.megamoe_constants import (
    Fp8BlockScaleK,
    Fp8DispatchScaleAtomK,
    Fp8E4M3RcpLimit,
    Fp8E5M2RcpLimit,
    Fp8ActSfPlanes,
    Fp8E8M0SfVecSize,
    Fp8Fc2ActivationScaleK,
    Fp8Fc2ActSfKTilesPerGroup,
    Fp8Fc2ActSfPlanesPerKTile,
    fp8_fc2_activation_scale_k,
    Fp8GateUpInterleave,
    Fp8WeightScaleBlockK,
    Fp8WeightScaleBlockN,
    SupportedMmaTileM,
    SupportedMmaTileN,
)
from ..moe_nvfp4_swapab.moe_utils import spin_wait, _nanosleep

# Per-K-tile IKET events (operand waits, WGMMA issue/wait, TMA issue) fire
# every K tile and swamp the trace; task-level ranges are always emitted.
_IKET_PER_K_BLOCK = os.environ.get("MEGA_IKET_PER_K_BLOCK", "0") == "1"

# =============================================================================
# Sm90SwigluFp8Fc12Kernel
# =============================================================================


class Sm90SwigluFp8Fc12Kernel:

    _setmaxnreg_min = 24
    # Source ranks whose pool rows open each expert (segment-major schedule,
    # set by the internode MegaMoE subclass); 0 = expert-major walk.
    sched_local_source_begin = 0
    sched_local_source_count = 0
    # Segment-major: run the node-local blocks' FC2 last (internode early
    # return, set by the MegaMoE subclass), and with it the local FC1 of the
    # experts from sched_seg0_fc1_experts on (None: all local FC1 first).
    # sched_ret_phases = 2 runs the remote origins' even tokens' blocks
    # before their odd ones (sched_num_sources = world size).
    sched_defer_local_fc2 = False
    sched_seg0_fc1_experts = None
    sched_ret_phases = 1
    sched_num_sources = 0
    _setmaxnreg_max = 256
    _setmaxnreg_granularity = 8
    _sm90_cta_register_budget = 65536
    reallocate_folded_registers = False

    # SMEM budget for all "non-problem-tensor" buffers (mbarriers, sched
    # work-tile buffer, and dispatch scratch).  Reserved at host side in
    # ``_compute_stages``.  Bump if ``SharedStorage`` over-allocates SMEM.
    _SmemMiscBudget = 1024

    # Supported (ab_dtype, sf_vec_size) pairings.  The sf_vec_size parameter is
    # the legacy per-tensor E8M0 SF byte granularity: one E8M0 byte covers 32
    # FP8 elements, and four such bytes are carried as one 128-element dispatch
    # scale atom. Gate/up interleave is tracked separately by
    # Fp8GateUpInterleave.
    VALID_AB_DTYPE_SF_SIZE: dict = {
        Fp8E8M0SfVecSize: (cutlass.Float8E4M3FN, cutlass.Float8E5M2,),
    }

    # Interleave granularity for gate and up in SwiGLU / GeGlu
    GateUpInterleave: int = Fp8GateUpInterleave

    def _set_iket_range_names(self) -> None:
        """Build compile-time IKET names for this kernel specialization."""
        variant = "swapab" if getattr(self, "is_swap_ab", False) else "nswap"
        mma_mode = "bw"
        if self.fp8_scale_mode == "per_tensor":
            mma_mode = f"pt_{self.fp8_accum_mode[:2]}"
        elif self.fp8_scale_mode == "mxfp4_hybrid":
            # IKET event names have a hard 32-character limit.  Keep the
            # specialization visible while leaving room for the swap-AB,
            # FC1/FC2, and mainloop prefixes below.
            mma_mode = "mx4hyb"

        self._iket_fc1_mma_mainloop_range = (
            f"{variant}_fc1_mma_mainloop_{mma_mode}"
        )
        self._iket_fc2_mma_mainloop_range = (
            f"{variant}_fc2_mma_mainloop_{mma_mode}"
        )
        activation_load = "act_tma_pt"
        weight_load = "wgt_tma_pt"
        if self.fp8_scale_mode == "blockwise":
            activation_load = "act_sf_tma_bw"
            weight_load = "wgt_sf_cpasync_bw"
        elif self.fp8_scale_mode == "mxfp4_hybrid":
            activation_load = "act_sf_tma_mxfp4"
            weight_load = "wgt_aux_cpa_humming"
        self._iket_fc1_activation_load_range = (
            f"{variant}_fc1_{activation_load}"
        )
        self._iket_fc2_activation_load_range = (
            f"{variant}_fc2_{activation_load}"
        )
        self._iket_fc1_weight_load_range = f"{variant}_fc1_{weight_load}"
        self._iket_fc2_weight_load_range = f"{variant}_fc2_{weight_load}"

    # The default keeps the existing offline-interleaved ABI and code path.
    fc1_gateup_group = 0
    no_weight_interleave = False

    def set_no_weight_interleave(self, enabled: bool = False) -> None:
        from ..hopper.gateup_layout import configure_no_weight_interleave
        configure_no_weight_interleave(self, enabled)


    def set_fc1_weight_layout(self, layout: str) -> None:
        """Select W1 storage before compilation (forward inference only)."""
        from ..hopper.gateup_layout import configure_fc1_weight_layout
        configure_fc1_weight_layout(self, layout)

    def __init__(
        self,
        # Geometry (no defaults; perf-sensitive + coupled by the validator):
        # Every Hopper CTA executes an independent WGMMA tile.  The cluster is
        # used for TMA multicast and scheduler grouping, not 2CTA WGMMA.
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        # Fused fc1+fc2 sched-side knobs
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        load_balance_mode: Literal["static", "atomic_counter"] = "static",
        # Optional sched knobs (None = sane internal default).
        # ``static_expert_shape`` binds (experts, intermediate_gateup, hidden)
        # at codegen time; None keeps those dims runtime-dynamic.
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        force_static_sched: bool = True,
        clc_bundle_size: Optional[int] = None,
        num_sched_stages: Optional[int] = None,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        sf_vec_size: int = Fp8E8M0SfVecSize,
        ab_dtype: Type[cutlass.Numeric] = cutlass.Float4E2M1FN,
        fp8_scale_mode: Literal["per_tensor", "blockwise"] = "per_tensor",
        fp8_accum_mode: Literal["1xacc", "2xacc"] = "1xacc",
        pingpong: bool = False,
        scenario: Literal["2Dx3D"] = "2Dx3D",
        fc2_in_kernel_topk_reduce: bool = False,
        apply_topk_in_fc1: bool = False,
        token_back_by_dispatch: bool = False,
        fc1_store_offload: bool = False,
        fc1_early_done_publish: bool = False,
        epi_flag_batch: Optional[Tuple[int, int]] = (1, 1),
        gate_up_clamp: Optional[float] = None,
        generate_c: bool = False,
        # Tail-split pair tasks (see MoEFusedFc12SchedulerParams); needs GEMM
        # cluster_shape_mn == (2, 1).
        tail_split_pairs: bool = False,
        # FC1-output channels per FC2-activation (h) scale: None = the scale
        # mode's default (128 blockwise, 64 MXFP4 / NVFP4 hybrid).
        fc2_activation_scale_k: Optional[int] = None,
        # Backward specialization: two M64 groups share one M128N128 CTA.
        m_wg_split: bool = False,
        # Load-aware grouping (MoEFusedFc12SchedulerParams); group_hint is
        # then the fallback for skewed or heavy ranks.
        adaptive_grouping: bool = False,
    ) -> None:
        if fc2_activation_scale_k is None:
            fc2_activation_scale_k = fp8_fc2_activation_scale_k(fp8_scale_mode)
        if fc2_activation_scale_k not in (64, 128):
            raise ValueError("fc2_activation_scale_k must be 64 or 128")
        self.fc2_activation_scale_k = fc2_activation_scale_k
        self.fc2_act_sf_planes_per_k_tile = 128 // fc2_activation_scale_k
        self.fc2_act_sf_k_tiles_per_group = (
            4 // self.fc2_act_sf_planes_per_k_tile
        )
        self.m_wg_split = bool(m_wg_split)
        # v1 only supports the static scheduler specialization. Dynamic CLC
        # scheduling remains future work.
        if not force_static_sched:
            raise NotImplementedError(
                "v1 only implements force_static_sched=True. "
                "Dynamic CLC (force_static_sched=False) is future work."
            )

        # Validate (ab_dtype, sf_vec_size) pairing.
        if sf_vec_size in self.VALID_AB_DTYPE_SF_SIZE:
            valid_ab = self.VALID_AB_DTYPE_SF_SIZE[sf_vec_size]
            if ab_dtype not in valid_ab:
                raise ValueError(
                    f"ab_dtype={ab_dtype.__name__} is not valid for "
                    f"sf_vec_size={sf_vec_size}. "
                    f"Expected one of: {[t.__name__ for t in valid_ab]}."
                )
        else:
            raise NotImplementedError(
                f"sf_vec_size must be {Fp8E8M0SfVecSize} "
                "(FP8 legacy E8M0 SF ABI)"
            )


        if scenario != "2Dx3D":
            raise NotImplementedError(
                f"v1 fused fc12 only supports scenario='2Dx3D' (forward); "
                f"got {scenario!r}."
            )
        if load_balance_mode not in ("static", "atomic_counter"):
            raise ValueError(
                f"load_balance_mode must be 'static' or 'atomic_counter'; "
                f"got {load_balance_mode!r}."
            )

        # Each cluster member uses an independent 1CTA WGMMA path.
        m, n, _k = mma_tiler_mnk
        if use_2cta_instrs:
            raise ValueError(
                "Sm90SwigluFp8Fc12Kernel in moe_hopper_fp8 is "
                "limited to independent 1CTA WGMMA; "
                "use_2cta_instrs must be False."
            )
        if (m not in NonSwapTileMChoices or n not in NonSwapTileNChoices) and not self.m_wg_split:
            raise ValueError(
                "Sm90SwigluFp8Fc12Kernel in moe_hopper_fp8 only "
                f"supports mma_tiler M in {NonSwapTileMChoices} and N in "
                f"{NonSwapTileNChoices} with "
                "use_2cta_instrs=False; "
                f"got mma_tiler_mnk={mma_tiler_mnk}, use_2cta_instrs={use_2cta_instrs}."
            )

        if self.m_wg_split and (
            mma_tiler_mnk != (128, 128, 128) or pingpong
            or fp8_scale_mode != "blockwise" or tail_split_pairs
        ):
            raise ValueError("M-split requires cooperative M128N128K128 blockwise without tail split")

        # Store ab_dtype so workspace-size helpers can use it without tensors.
        self.ab_dtype = ab_dtype
        if fp8_scale_mode not in ("per_tensor", "blockwise"):
            raise ValueError(
                f"fp8_scale_mode must be 'per_tensor' or 'blockwise', "
                f"got {fp8_scale_mode!r}."
            )
        self.fp8_scale_mode = fp8_scale_mode
        if fp8_scale_mode == "blockwise" and mma_tiler_mnk[2] != Fp8BlockScaleK:
            # x and h are both 1x128 blocks, promoted once per K tile.
            raise ValueError(
                f"blockwise FP8 requires mma_tiler K={Fp8BlockScaleK}; "
                f"got mma_tiler_mnk={mma_tiler_mnk}."
            )
        if fp8_accum_mode not in ("1xacc", "2xacc"):
            raise ValueError(
                "fp8_accum_mode must be '1xacc' or '2xacc', "
                f"got {fp8_accum_mode!r}."
            )
        self.fp8_accum_mode = fp8_accum_mode
        self.pingpong = pingpong
        self._set_iket_range_names()
        if ab_dtype == cutlass.Float8E4M3FN:
            self.fp8_output_rcp_limit = Fp8E4M3RcpLimit
        elif ab_dtype == cutlass.Float8E5M2:
            self.fp8_output_rcp_limit = Fp8E5M2RcpLimit
        else:
            raise ValueError(
                f"Unsupported Hopper FP8 ab_dtype for output quant: {ab_dtype}."
            )

        self.fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self.apply_topk_in_fc1 = apply_topk_in_fc1
        self.token_back_by_dispatch = token_back_by_dispatch
        self.fc1_store_pipeline_stages = 1
        self.fc2_store_pipeline_stages = 2
        # Empty-warp FC1 store offload (see epilogue_fp8): the epilogue
        # only R2S-stages FC1 output; the empty warp issues the TMA store,
        # waits completion, and release-publishes fc1_done -- hoisting the
        # publication ahead of the epilogue's consume_next / boundary path.
        # Ping-pong keeps the in-epilogue store (its retire section already
        # publishes before consume_next, and measured coop+offload loses
        # to ping-pong by 8-30%); capability gate, not an error, so a
        # heuristic sweep can mix both.
        self.fc1_store_offload = fc1_store_offload and not self.pingpong
        # Early fc1_done publication: publish right after the tile's
        # synchronous store lands, ahead of consume_next and the
        # task-boundary barrier.  Same completion contract as baseline,
        # just earlier in program order.  Superseded by the offload where
        # that is active; also the automatic fallback when the offload's
        # register fit fails (fit_fc1_offload_registers).
        self.fc1_early_done_publish = fc1_early_done_publish
        # generate_c (training forward): the FC1 epilogue also writes the raw
        # pre-SwiGLU gate+up accumulator to the caller's ``fc1_c`` tensor
        # (BF16, kernel column order) -- same contract as the Blackwell MXFP8
        # kernel.  Off by default; the store path is compiled out when False.
        self.generate_c = generate_c
        self.tail_split_pairs = bool(tail_split_pairs)
        self.c_dtype = cutlass.BFloat16
        self.epi_flag_batch = epi_flag_batch
        self.gate_up_clamp = (
            abs(gate_up_clamp) if gate_up_clamp is not None else None
        )

        self.acc_dtype = acc_dtype
        self.mma_tiler_mnk = mma_tiler_mnk
        if cluster_shape_mnk[2] != 1:
            raise ValueError(
                "Hopper FP8 only supports cluster K=1, got "
                f"cluster_shape_mnk={cluster_shape_mnk}."
            )
        self.cluster_shape_mn = (cluster_shape_mnk[0], cluster_shape_mnk[1])
        self.use_2cta_instrs = False
        self.force_static_sched = force_static_sched
        # static_expert_shape / clc_bundle_size / num_sched_stages: accepted
        # for API parity with the runner; scheduler reads expert_cnt from
        # ``offs.shape[0]`` at runtime when ``static_expert_shape`` is None.
        self.static_expert_shape = static_expert_shape
        self.clc_bundle_size = clc_bundle_size
        self.num_sched_stages = num_sched_stages

        # Fused fc12 sched-side knobs
        self.group_hint = group_hint
        self.adaptive_grouping = bool(adaptive_grouping)
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.load_balance_mode = load_balance_mode

        self.sf_vec_size = sf_vec_size
        self.scenario = scenario
        self.arch = "sm_90"

        self._validate_mma_tiler_and_cluster_shape()
        self.mma_tiler = mma_tiler_mnk
        self.token_tile_size = m
        # Keep the scheduler/TMA CTA tile at the requested N, but assign one
        # physical warpgroup to each raw N=128 WGMMA slice.
        self.wgmma_tile_n = 128
        self.wgmma_n_splits = self.mma_tiler[1] // self.wgmma_tile_n
        if self.pingpong and self.wgmma_n_splits != 1:
            raise ValueError(
                "Hopper FP8 non-swap ping-pong requires one N=128 WGMMA "
                f"fragment per task, got mma_tiler_mnk={self.mma_tiler}."
            )
        self.wgmma_tiler = (
            64 if self.m_wg_split else self.mma_tiler[0],
            self.wgmma_tile_n,
            self.mma_tiler[2],
        )
        self.wgmma_tile_m = 64
        self.wgmma_m_fragments = 1 if self.m_wg_split else self.mma_tiler[0] // self.wgmma_tile_m

        self.atom_layout_mnk = (1, 1, 1)

        # Warp specialization: N=128/N=256 use one/two physical SM90
        # WGMMA+epilogue warpgroups. Keep one legacy MMA-only empty warp after
        # TMA-A/TMA-B/scheduler; do not reserve a physical empty warpgroup.
        self.occupancy = 1
        self.epilogue_warps_per_warpgroup = 4
        self.epilogue_warpgroup_count = (
            2 if self.pingpong or self.m_wg_split else self.wgmma_n_splits
        )
        # Early pub covers every layout: pp tiles belong to one WG (its
        # warp0 publishes), 1-WG non-pp has a single publisher, and 2-WG
        # non-pp publishes once per WG-half with the fc2 spin threshold
        # scaled x2 (sum reaches 2x the task count exactly when every
        # half's store landed -- same contract as the offload's 2-WG
        # mailbox).  The offload supersedes it wherever active.
        if self.fc1_store_offload:
            self.fc1_early_done_publish = False
        self.epilogue_warp_id = tuple(
            range(
                self.epilogue_warps_per_warpgroup
                * self.epilogue_warpgroup_count
            )
        )
        # Number of WGMMA fragments/scales inside one scheduler task. This is
        # distinct from the two physical consumer groups used by ping-pong.
        self.wgmma_warpgroup_count = self.wgmma_n_splits
        self.tma_a_warp_id = len(self.epilogue_warp_id)
        self.tma_b_warp_id = self.tma_a_warp_id + 1
        self.sched_warp_id = self.tma_b_warp_id + 1
        # Auxiliary (epi_aux) warp: the single warp that pads the producer
        # role set to a whole warpgroup (setmaxnreg is warpgroup-granular).
        # Idle by default; when fc1_store_offload is active it runs the FC1
        # epilogue-store S2G server (issues the TMA store, waits completion,
        # publishes fc1_done) -- see epilogue_fp8{,_swapab}.py.
        self.epi_aux_warp_id = self.sched_warp_id + 1
        self.threads_per_cta = 32 * len(
            (
                *self.epilogue_warp_id,
                self.tma_a_warp_id,
                self.tma_b_warp_id,
                self.sched_warp_id,
                self.epi_aux_warp_id,
            )
        )

        # NamedBarrier IDs. FC1 store uses one/two WG-local barriers starting
        # at id 2; this kernel forwards the task-boundary and FC1-store base
        # IDs to the epilogue ctor. IDs 8/9/10 are reserved by Mega hooks.
        # Ping-pong groups need distinct 128-thread task-boundary barriers.
        # IDs 6/7 are free; token communication reserves 8/9/10.
        self.epilog_sync_bar_id = 6 if self.pingpong else 1
        self.fc1_store_sync_bar_id = 2

        # MegaMoE toggle.  False for the lean base; subclasses (e.g.
        # ``Sm90MegaMoEFp8Kernel``) set this to True in their own
        # ``__init__`` after ``super().__init__`` returns.
        # ``_setup_attributes()`` reads it inside ``__call__`` to expand the
        # warp topology to the MegaMoE layout.
        self.enable_token_comm: bool = False
        # MegaMoE-only: when True (requires active_dispatch_warps == 1) the
        # TMA-A / TMA-B / scheduler roles are folded into the three idle
        # dispatch-warpgroup slots and the separate producer warpgroup
        # (incl. the epi_aux warp) is dropped -- see _apply_mega_warp_layout.
        self.fold_producer_warps: bool = False
        self.dispatch_warp_id: Optional[Tuple[int, int, int, int]] = None
        self.token_back_warp_id: Optional[Tuple[int, int, int, int]] = None
        self.token_back_standalone: bool = False

        # MegaMoE-only register policy.  These defaults are safe for the
        # standalone-token-back CTA; Mega subclasses can raise epi_reg_cnt when
        # token-back reuses dispatch warps and the CTA has fewer resident warps.
        self.epi_reg_cnt = 200
        self.tma_a_reg_cnt = 32
        self.tma_b_reg_cnt = 32
        self.sched_reg_cnt = 40
        # Register file for the auxiliary (epi_aux) warp -- the warpgroup
        # padding slot after TMA-A/TMA-B/scheduler.  Idle (24) unless it
        # runs the epilogue-store S2G offload server, which needs a fat
        # file for the TMA-partition machinery (sized by
        # fit_fc1_offload_registers).
        self.epi_aux_reg_cnt = 224 if self.fc1_store_offload else 24
        self.dispatch_reg_cnt = 48
        self.token_back_reg_cnt = 32
        self.task_reg_cnt = 32

        self.smem_capacity = utils.get_smem_capacity_in_bytes(self.arch)

    def _validate_mma_tiler_and_cluster_shape(self) -> None:
        """Validate user-provided geometry against v1 fused-fc12 constraints.

        ``mma_tiler_n`` is restricted to {128, 256}.  Short-N is handled by
        scheduler subtile-level early-exit.
        """
        m, n, k = self.mma_tiler_mnk
        cm, cn = self.cluster_shape_mn

        if m not in SupportedMmaTileM:
            raise ValueError(
                f"mma_tiler M ({m}) must be one of {SupportedMmaTileM}"
            )

        if m not in (64, 128):
            raise ValueError(
                f"1CTA Hopper FP8 mma_tiler M must be 64 or 128, got {m}."
            )

        if n not in SupportedMmaTileN:
            raise ValueError(
                f"mma_tiler N ({n}) must be one of {SupportedMmaTileN} in fused fc12 "
                f"(N=64 SFB hack is dropped; swap-AB sched handles short-N "
                f"via subtile early-exit)."
            )

        dispatch_scale_atom_k = Fp8DispatchScaleAtomK
        if k % dispatch_scale_atom_k != 0:
            raise ValueError(
                f"mma_tiler K ({k}) must be a multiple of "
                f"FP8 dispatch scale atom K = {dispatch_scale_atom_k}"
            )

        supported_cluster_shapes = ((1, 1), (2, 1), (1, 2), (2, 2))
        if (cm, cn) not in supported_cluster_shapes:
            raise ValueError(
                "Hopper FP8 cluster_shape_mn must be one of "
                f"{supported_cluster_shapes}, got {(cm, cn)}."
            )

        # Tail-split pair tasks need 2 CTAs along M (tokens) and 1 along N.
        if self.tail_split_pairs and (cm, cn) != (2, 1):
            raise ValueError(
                "tail_split_pairs requires cluster_shape_mn == (2, 1) for "
                f"the non-swap Hopper FP8 kernel, got {(cm, cn)}."
            )

        # Each cluster CTA issues an independent WGMMA tile. Cluster peers
        # only cooperate through scheduler grouping and TMA multicast.

    def _create_tiled_mma(self) -> cute.TiledMma:
        """Return the FP8 tiled MMA used by both fc1 and fc2.

        Both phases share the same MMA configuration because ``mma_tiler_mnk``
        is shared.  Phase selection is
        purely a matter of which TMA load fills SMEM -- the tiled MMA atoms
        themselves are phase-invariant.
        """
        return sm90_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.atom_layout_mnk,
            tiler_mn=(64, self.wgmma_tile_n),
        )

    def _setup_attributes(self) -> None:
        """Set up MMA / cluster / tile shapes, SMEM layouts, stage counts.

        The fc12 path shares ``mma_tiler_mnk`` and SMEM layouts across phases.
        """
        if self.enable_token_comm:
            self._apply_mega_warp_layout()
        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        tiled_mma = self._create_tiled_mma()
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        assert self.mma_tiler[2] % mma_inst_shape_k == 0, (
            f"mma_tiler K ({self.mma_tiler[2]}) must be a multiple of "
            f"MMA instruction K ({mma_inst_shape_k})"
        )
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.cluster_layout_vmnk = cute.make_layout((1, *self.cluster_layout_mnk.shape))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.use_fc2_tma_store = (
            not self.m_wg_split and not getattr(self, "direct_rank_rows", False)
            and (not self.enable_token_comm or self.token_back_by_dispatch)
        )
        effective_fc2_store_stages = (
            self.fc2_store_pipeline_stages if self.use_fc2_tma_store else 1
        )
        _epi_common = dict(
            mma_tiler_mnk=self.mma_tiler,
            cluster_shape_mn=self.cluster_shape_mn,
            use_2cta_instrs=self.use_2cta_instrs,
            sf_vec_size=self.sf_vec_size,
            fc1_output_dtype=self.fc1_output_dtype,
            fc1_output_layout=self.fc1_output_layout,
            acc_dtype=self.acc_dtype,
            epilog_sync_bar_id=self.epilog_sync_bar_id,
            fc1_store_sync_bar_id=self.fc1_store_sync_bar_id,
            epilogue_warp_ids=self.epilogue_warp_id,
            static_expert_shape=self.static_expert_shape,
            fc2_in_kernel_topk_reduce=self.fc2_in_kernel_topk_reduce,
            apply_topk_in_fc1=self.apply_topk_in_fc1,
            token_back_by_dispatch=self.token_back_by_dispatch,
            use_fc2_tma_store=self.use_fc2_tma_store,
            fc1_store_pipeline_stages=self.fc1_store_pipeline_stages,
            fc2_store_pipeline_stages=effective_fc2_store_stages,
            epi_flag_batch=self.epi_flag_batch,
            glu_clamp=self.gate_up_clamp,
            fp8_scale_mode=self.fp8_scale_mode,
            fp8_output_rcp_limit=self.fp8_output_rcp_limit,
            pingpong=self.pingpong,
            generate_c=self.generate_c,
            inline_legacy_h=getattr(self, "inline_legacy_h", False),
            inline_h_live_rows=getattr(self, "inline_h_live_rows", 0),
            inline_h_beta=getattr(self, "inline_h_beta", 1.0),
            c_dtype=self.c_dtype,
        )
        _epi_common["fc1_store_offload"] = self.fc1_store_offload
        _epi_common["fc1_early_done_publish"] = self.fc1_early_done_publish
        if self.sched_defer_local_fc2:
            _epi_common["seg1_done_signals"] = self.sched_ret_phases
        if getattr(self, "direct_rank_rows", False):
            _epi_common["token_back_by_dispatch"] = False  # no per-expert completion polling in the tail
        self.epilogue = self._make_epilogue(_epi_common)
        if self.num_sched_stages is None:
            self.num_sched_stages = 2
        self.num_c_stage = (
            self.epilogue_warpgroup_count * self.epilogue.store_buffer_stages
        )
        c_bytes_total = (
            self.epilogue.bytes_per_stage * self.num_c_stage
            + self.epilogue.fc1_amax_smem_bytes
        )
        (
            self.num_acc_stage,
            self.num_ab_stage,
            self.num_sched_stages,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            c_bytes_total,
            self.smem_capacity,
            self.occupancy,
            self.num_sched_stages,
        )
        self._dual_swapab_widths = ()
        if self._dual_swapab_eligible():
            _, ab_with_w48, _ = self._compute_stages(
                tiled_mma,
                self.mma_tiler,
                self.a_dtype,
                self.b_dtype,
                c_bytes_total + 1024,
                self.smem_capacity,
                self.occupancy,
                self.num_sched_stages,
            )
            _, ab_with_w32, _ = self._compute_stages(
                tiled_mma,
                self.mma_tiler,
                self.a_dtype,
                self.b_dtype,
                c_bytes_total + 512,
                self.smem_capacity,
                self.occupancy,
                self.num_sched_stages,
            )
            if ab_with_w48 == self.num_ab_stage:
                widths = (16, 32, 48)
            elif ab_with_w32 == self.num_ab_stage:
                widths = (16, 32)
            else:
                widths = (16,)
            self._dual_swapab_widths = widths
            self.epilogue.set_dual_swapab_widths(widths)
        self.a_smem_layout_staged = sm90_utils.make_smem_layout_a(
            self.a_layout,
            self.mma_tiler if self.m_wg_split else self.wgmma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm90_utils.make_smem_layout_b(
            self.b_layout,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.activation_sf_smem_layout_staged = cute.make_layout(
            (self.token_tile_size, 4, self.num_ab_stage),
            stride=(4, 1, self.token_tile_size * 4),
        )
        self.c_smem_layout_staged = self.epilogue.staged_smem_layout(
            self.num_c_stage,
        )
        self.fc2_c_smem_layout_staged = self.epilogue.fc2_staged_smem_layout(
            self.num_c_stage,
        )
        fc1_stage_bytes = self.epilogue.bytes_per_stage
        fc2_stage_bytes = self.epilogue.fc2_bytes_per_stage
        if fc2_stage_bytes > fc1_stage_bytes or (
            fc2_stage_bytes != fc1_stage_bytes and self.pingpong
        ):
            raise ValueError(
                "FC2 epilogue scratch stages must not exceed the FC1 stages they "
                "overlay (and must match them under ping-pong); got "
                f"fc1={fc1_stage_bytes} B, fc2={fc2_stage_bytes} B, "
                f"pingpong={self.pingpong}."
            )
        self.num_acc_stage = 1
        atom_thr_size = 1
        self.atom_thr_size = atom_thr_size  # store as Python int for use in @cute.kernel
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, 0))
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (
            a_copy_size
            + b_copy_size
            + self._activation_sf_bytes_per_stage()
        ) * atom_thr_size

    def _make_epilogue(self, epi_common: dict):
        """Construct the epilogue object; the backward (dGLU) kernel overrides
        this to plug in its own epilogue class with the same geometry."""
        return Fp8GluEpilogue(
            fc2_activation_scale_k=self.fc2_activation_scale_k, **epi_common
        )

    def _fc2_activation_scale_k(self) -> int:
        """FC1-output channels per FC2-activation (h) scale (blockwise / hybrid)."""
        return self.fc2_activation_scale_k

    @property
    def fc1_rows_per_output(self) -> int:
        """FC1 weight rows per FC1 output channel (gate and up)."""
        return 2

    def _fc2_act_sf_k_tiles_per_group(self) -> int:
        """K tiles whose h scales one four-plane activation-scale TMA box carries.

        A K tile of ``mma_tiler[2]`` channels consumes ``K / h block`` planes:
        FP8 (K128) 4 / 2 groups at h 128 / 64, MXFP4 / NVFP4 hybrid K128 4 / 2,
        K256 2 / 1."""
        planes_per_k_tile = self.mma_tiler[2] // self._fc2_activation_scale_k()
        return 4 // planes_per_k_tile

    def _activation_sf_bytes_per_stage(self) -> int:
        if self.fp8_scale_mode not in ("blockwise", "mxfp4_hybrid"):
            return 0
        return self.token_tile_size * 4 * cutlass.Float32.width // 8

    def _weight_sf_bytes_per_stage(self) -> int:
        if self.fp8_scale_mode != "blockwise":
            return 0
        return self.wgmma_warpgroup_count * cutlass.Float32.width // 8

    def _smem_misc_budget_bytes(self) -> int:
        """Per-CTA SMEM reserved outside the AB-stage pipeline.

        Lean fc12 path: only the fixed ``_SmemMiscBudget``.  Subclasses (the
        MegaMoE wrapper) extend this to also reserve SMEM for the dispatch
        warps' pull_buffer / pull_mbar / smem_expert_count regions;
        ``_compute_stages`` reads this hook so the AB-stage count comes out
        small enough to leave room for those extra regions.
        """
        return self._SmemMiscBudget

    def _compute_stages(
        self,
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_bytes_total: int,
        smem_capacity: int,
        occupancy: int,
        num_sched_stages: int,
    ) -> Tuple[int, int, int]:
        """Compute stage counts for ACC, AB+SF, and scheduler."""
        num_acc_stage = 1

        a_smem_layout_stage_one = sm90_utils.make_smem_layout_a(
            self.a_layout, mma_tiler_mnk, a_dtype, 1,
        )
        b_smem_layout_staged_one = sm90_utils.make_smem_layout_b(
            self.b_layout, mma_tiler_mnk, b_dtype, 1,
        )

        ab_bytes_per_stage = (
            cute.size_in_bytes(a_dtype, a_smem_layout_stage_one)
            + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
            + self._activation_sf_bytes_per_stage()
            + self._weight_sf_bytes_per_stage()
        )

        fixed_overhead = (
            self._smem_misc_budget_bytes() + c_bytes_total
        )

        num_ab_stage = (
            smem_capacity // occupancy - fixed_overhead
        ) // ab_bytes_per_stage
        return num_acc_stage, num_ab_stage, num_sched_stages

    def _apply_mega_warp_layout(self) -> None:
        """Derive the role-aware MegaMoE warp topology.

        The helper is called from the Mega constructor and again during
        attribute setup. Fused execution either keeps a separate producer
        warpgroup or folds its three active roles into idle dispatch slots.
        """
        n_epi = len(self.epilogue_warp_id)

        # Rebuild producer IDs on every call so the helper remains idempotent
        # after a folded call installed the aux-warp sentinel.
        self.tma_a_warp_id = n_epi
        self.tma_b_warp_id = self.tma_a_warp_id + 1
        self.sched_warp_id = self.tma_b_warp_id + 1
        self.epi_aux_warp_id = self.sched_warp_id + 1

        if self.fold_producer_warps:
            dispatch_warp_start = n_epi
            self.tma_a_warp_id = dispatch_warp_start + 1
            self.tma_b_warp_id = dispatch_warp_start + 2
            self.sched_warp_id = dispatch_warp_start + 3
            self.epi_aux_warp_id = -1
            producer_ids = ()
        else:
            dispatch_warp_start = self.epi_aux_warp_id + 1
            producer_ids = (
                self.tma_a_warp_id,
                self.tma_b_warp_id,
                self.sched_warp_id,
                self.epi_aux_warp_id,
            )

        # Keep four logical slots even when only a subset performs dispatch:
        # the physical role and its named-barrier accounting are warpgroup aligned.
        self.dispatch_warp_id = tuple(
            range(dispatch_warp_start, dispatch_warp_start + 4)
        )
        token_back_warp_start = dispatch_warp_start + 4
        self.token_back_warp_id = (
            tuple(range(token_back_warp_start, token_back_warp_start + 4))
            if self.token_back_standalone
            else None
        )
        token_back_warp_ids = self.token_back_warp_id or ()
        self.threads_per_cta = 32 * len(
            (
                *self.epilogue_warp_id,
                *producer_ids,
                *self.dispatch_warp_id,
                *token_back_warp_ids,
            )
        )
        if self.threads_per_cta % 128 != 0:
            raise ValueError(
                "MegaMoE warp roles must form complete SM90 warpgroups; "
                f"got {self.threads_per_cta} threads."
            )
        if self.dispatch_warp_id[0] % 4 != 0:
            raise ValueError(
                "dispatch warps must start on a 4-warp boundary; "
                f"got warp {self.dispatch_warp_id[0]}."
            )

    def estimated_register_budget(self) -> int:
        """Return the CTA register target implied by the current warp roles."""
        dispatch_warps = len(self.dispatch_warp_id) if self.dispatch_warp_id else 0
        token_back_warps = (
            len(self.token_back_warp_id)
            if self.token_back_standalone and self.token_back_warp_id
            else 0
        )
        if self.fold_producer_warps:
            # Merged warpgroup: disp0 + tma_a + tma_b + sched share the four
            # dispatch slots; no separate producer group, no epi_aux warp.
            producer_regs = (
                self.dispatch_reg_cnt
                + self.tma_a_reg_cnt
                + self.tma_b_reg_cnt
                + self.sched_reg_cnt
            )
        else:
            producer_regs = (
                self.tma_a_reg_cnt
                + self.tma_b_reg_cnt
                + self.sched_reg_cnt
                + self.epi_aux_reg_cnt
                + dispatch_warps * self.dispatch_reg_cnt
            )
        regs_per_warp = (
            len(self.epilogue_warp_id) * self.epi_reg_cnt
            + producer_regs
            + token_back_warps * self.token_back_reg_cnt
        )
        return 32 * regs_per_warp

    def fit_epi_registers(self) -> None:
        """Budget whole warpgroups against the launch's register pool."""
        if not self.fold_producer_warps:
            self.reallocate_folded_registers = False
            self._fit_unfolded_warpgroup_registers()
            return

        inference_1x_pingpong = (
            self.fp8_scale_mode == "per_tensor"
            and self.fp8_accum_mode == "1xacc"
            and self.pingpong
            and not self.generate_c
        )
        large_accum_tile = self.mma_tiler[0] * self.mma_tiler[1] > 128 * 64
        # Small 1xacc ping-pong inference tiles favor static allocation.
        # Larger accumulator fragments and training stores need the extra
        # math registers to avoid spills. A ping-pong WG owns the whole tile.
        self.reallocate_folded_registers = not (
            inference_1x_pingpong and not large_accum_tile
        )
        # Folded dispatch/TMA/scheduler share one physical warpgroup and
        # must execute the same setmaxnreg instruction and immediate.
        # N104 blockwise inference needs more accumulator registers. Moving
        # the folded producer group to 24 leaves 240 for each math thread
        # within the same CTA register pool.
        narrow_blockwise_inference = (
            self.fp8_scale_mode == "blockwise" and not self.generate_c
            and self.mma_tiler[0] == 256 and self.mma_tiler[1] == 104
        )
        self.dispatch_reg_cnt = 24 if narrow_blockwise_inference else 48
        if (
            inference_1x_pingpong and large_accum_tile
            and self.token_back_standalone
        ):
            # The large-tile token-back loop needs more than 32 registers.
            # Transfer eight from each producer thread, preserving the pool.
            self.dispatch_reg_cnt = 40
            self.token_back_reg_cnt = 40
        self.tma_a_reg_cnt = self.dispatch_reg_cnt
        self.tma_b_reg_cnt = self.dispatch_reg_cnt
        self.sched_reg_cnt = self.dispatch_reg_cnt
        n_epi = len(self.epilogue_warp_id)
        other_regs = (
            self.estimated_register_budget() // 32 - n_epi * self.epi_reg_cnt
        )
        entry_regs = min(256, self._sm90_cta_register_budget // self.threads_per_cta)
        entry_regs = (entry_regs // 8) * 8
        pool = entry_regs * self.threads_per_cta
        per_epi_warp = (pool // 32 - other_regs) // n_epi
        self.epi_reg_cnt = min(256, (per_epi_warp // 8) * 8)

    def _fit_unfolded_warpgroup_registers(self) -> None:
        from .warpgroup_register_policy import fit_uniform_warpgroup_registers
        assert self.dispatch_warp_id[0] == len(self.epilogue_warp_id) + 4
        offload = bool(getattr(self, 'fc1_store_offload', False))
        desired_epi = self.epi_reg_cnt
        offload_regs = self.epi_aux_reg_cnt
        if offload and getattr(self, "is_swap_ab", False) and self.mma_tiler[1] <= 64:
            # A swap-AB token tile of N <= 64 holds at most 64 accumulator
            # registers per math thread: 176 math registers leave the whole
            # producer group 104 for a lean store server, which keeps the
            # offload (FP4 MegaMoE on H200: 0.5-2% over inline stores).
            offload_regs = 104
            desired_epi = min(desired_epi, 176)
        plan = fit_uniform_warpgroup_registers(
            len(self.epilogue_warp_id), self.threads_per_cta, desired_epi,
            self.dispatch_reg_cnt, len(self.token_back_warp_id or ()),
            self.token_back_reg_cnt,
            max(48, self.tma_a_reg_cnt, self.tma_b_reg_cnt, self.sched_reg_cnt),
            offload, offload_regs,
            self._sm90_cta_register_budget,
        )
        self.epi_reg_cnt = plan['epilogue']
        self.tma_a_reg_cnt = self.tma_b_reg_cnt = self.sched_reg_cnt = self.epi_aux_reg_cnt = plan['producer']
        self.unfolded_producer_regs = plan['producer']
        self.unfolded_entry_regs = plan['entry']
        self.fc1_store_offload = plan['offload']
        if plan['enable_early']:
            self.fc1_early_done_publish = True
        self._unfolded_register_policy_applied = True

    @cute.jit
    def _set_unfolded_warpgroup_registers(self, warp_idx):
        # Every range begins and ends at a physical four-warp boundary.  The
        # math warpgroups raise their budget inside the epilogue branch: ptxas
        # sizes code after this shared block for its smallest setmaxnreg, so
        # an increase here would leave the epilogue body at the producer
        # budget (local-memory spills, ~6x slower FP4 MegaMoE).
        if warp_idx >= cutlass.Int32(len(self.epilogue_warp_id)):
            if warp_idx < cutlass.Int32(self.dispatch_warp_id[0]):
                if cutlass.const_expr(self.unfolded_producer_regs > self.unfolded_entry_regs):
                    cute.arch.setmaxregister_increase(self.unfolded_producer_regs)
                else:
                    cute.arch.setmaxregister_decrease(self.unfolded_producer_regs)
            else:
                if cutlass.const_expr(self.token_back_standalone):
                    if warp_idx < cutlass.Int32(self.token_back_warp_id[0]):
                        cute.arch.setmaxregister_decrease(self.dispatch_reg_cnt)
                    else:
                        cute.arch.setmaxregister_decrease(self.token_back_reg_cnt)
                else:
                    cute.arch.setmaxregister_decrease(self.dispatch_reg_cnt)

    @cute.jit
    def _set_folded_producer_registers(self, warp_idx: cutlass.Int32) -> None:
        if warp_idx >= cutlass.Int32(len(self.epilogue_warp_id)):
            if cutlass.const_expr(self.token_back_standalone):
                if warp_idx < cutlass.Int32(self.token_back_warp_id[0]):
                    cute.arch.setmaxregister_decrease(self.dispatch_reg_cnt)
                else:
                    cute.arch.setmaxregister_decrease(self.token_back_reg_cnt)
            else:
                cute.arch.setmaxregister_decrease(self.dispatch_reg_cnt)

    def fit_fc1_offload_registers(self) -> None:
        """Size the store server's register file to the CTA's remaining budget.

        Keeps up to 224 regs; under a 2-WG epilogue first reclaims the
        216->200 epi headroom (the TMA-store partition path those regs
        served is compiled out when the store is offloaded).  Disables the
        offload when even a lean server (88 regs) does not fit.  Must run
        after every warp-role register field is final and before
        ``validate_register_policy``.
        """
        if getattr(self, '_unfolded_register_policy_applied', False):
            return
        if not getattr(self, "fc1_store_offload", False):
            # Swap-AB kernels share the Mega init path but have no FC1
            # store offload (and no offload fields) -- nothing to fit.
            return
        reclaimed_epi_headroom = (
            self.epilogue_warpgroup_count == 2 and self.epi_reg_cnt == 216
        )
        if reclaimed_epi_headroom:
            self.epi_reg_cnt = 200
        base_regs = (
            self.estimated_register_budget() // 32 - self.epi_aux_reg_cnt
        )
        slack = self._sm90_cta_register_budget // 32 - base_regs
        fit = min(224, (slack // 8) * 8)
        if fit >= 88:
            self.epi_aux_reg_cnt = fit
        else:
            # No room for the store server: fall back to early fc1_done
            # publication, which recovers most of the mid-token win
            # without a dedicated warp (see TUNING.md).
            self.fc1_store_offload = False
            self.fc1_early_done_publish = True
            self.epi_aux_reg_cnt = 24
            if reclaimed_epi_headroom:
                # The in-epilogue TMA-store partition path is back in the
                # binary; give it the registers it was tuned with.
                self.epi_reg_cnt = 216

    def validate_register_policy(self) -> None:
        """Validate setmaxnreg immediates and CTA-level register budget."""
        for name, value in (
            ("epi_reg_cnt", self.epi_reg_cnt),
            ("tma_a_reg_cnt", self.tma_a_reg_cnt),
            ("tma_b_reg_cnt", self.tma_b_reg_cnt),
            ("sched_reg_cnt", self.sched_reg_cnt),
            ("epi_aux_reg_cnt", self.epi_aux_reg_cnt),
            ("dispatch_reg_cnt", self.dispatch_reg_cnt),
            ("token_back_reg_cnt", self.token_back_reg_cnt),
            ("task_reg_cnt", self.task_reg_cnt),
        ):
            if not (self._setmaxnreg_min <= value <= self._setmaxnreg_max):
                raise ValueError(
                    f"{name}={value} is outside setmaxnreg immediate range "
                    f"[{self._setmaxnreg_min}, {self._setmaxnreg_max}]"
                )
            if value % self._setmaxnreg_granularity != 0:
                raise ValueError(
                    f"{name}={value} must be a multiple of "
                    f"{self._setmaxnreg_granularity}"
                )

        budget = self.estimated_register_budget()
        if budget > self._sm90_cta_register_budget:
            raise ValueError(
                f"CTA register target budget {budget} exceeds "
                f"{self._sm90_cta_register_budget}"
            )

    def get_workspace_size_in_bytes(
        self,
        fc1_activation_tensor,
        fc1_weight_tensor,
    ) -> int:
        """Compute opaque workspace size for one fused fc1+fc2 launch."""
        sf_padding_block = self.sf_padding_block
        sf_vec_size = self.sf_vec_size

        # The physical token axis is M for non-swap and N for swap-AB.
        counter_token_tile = self.token_tile_size

        data_total_rows, _hidden = fc1_activation_tensor.shape
        experts, _hidden_w, intermediate_gateup = fc1_weight_tensor.shape
        intermediate_downproj = intermediate_gateup // 2

        # Conservative upper bound for sf_total_rows.
        sf_total_rows_upper = data_total_rows + experts * sf_padding_block

        # fc1_output byte size depends on the ab_dtype element width:
        #   FP8 (Float8E4M3FN/Float8E5M2, 8-bit): 1 element per byte → inter bytes/row
        fc1_output_bytes = (
            data_total_rows * intermediate_downproj * self.ab_dtype.width // 8
        )

        if self.fp8_scale_mode in ("blockwise", "mxfp4_hybrid"):
            if intermediate_downproj % self.fc2_activation_scale_k != 0:
                raise ValueError(
                    "blockwise/hybrid FP8 requires intermediate_downproj divisible by "
                    f"{self.fc2_activation_scale_k}, got {intermediate_downproj}."
                )
            # The FC1 epilogue forms one h scale block from the channels of
            # one task tile (tile N / 2 for the non-swap kernel).
            if (
                not getattr(self, "is_swap_ab", False)
                and (self.mma_tiler[1] // 2) % self.fc2_activation_scale_k != 0
            ):
                raise ValueError(
                    "blockwise FP8 needs tile N // 2 output channels divisible "
                    f"by the h scale block {self.fc2_activation_scale_k}; got "
                    f"mma_tiler_mnk={self.mma_tiler} (use N=256)."
                )
            fc1_output_sf_bytes = (
                data_total_rows
                * ((intermediate_downproj // self.fc2_activation_scale_k + 3) // 4 * 4)
                * 4
            )
        else:
            # Per-tensor fc1_output_sf uses the legacy E8M0 SF byte layout.
            fc1_out_sf_vec_size = Fp8E8M0SfVecSize
            sf_block_cols = (
                (intermediate_downproj // fc1_out_sf_vec_size) + 3
            ) // 4 * 4
            fc1_output_sf_bytes = sf_total_rows_upper * sf_block_cols

        # fc1_done_counter: one Int32 per global token block, plus expert slack.
        counter_slots_upper = (
            (data_total_rows + counter_token_tile - 1) // counter_token_tile
            + experts
        )
        fc1_done_counter_bytes = counter_slots_upper * 4

        # load_balance_counter: Int32 scalar.
        if self.load_balance_mode == "atomic_counter":
            load_balance_counter_bytes = 4
        else:
            load_balance_counter_bytes = 0

        total = (
            fc1_output_bytes
            + fc1_output_sf_bytes
            + fc1_done_counter_bytes
            + load_balance_counter_bytes
        )

        # 128B align (TMA tensor base address alignment requirement).
        alignment = 128
        total = ((total + alignment - 1) // alignment) * alignment
        return total

    def wgmma_warpgroup_init(
        self,
        tiled_mma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        n_half,
    ):
        """Initialize WGMMA operand fragments and AB consumer state."""
        warpgroup_thread_layout = cute.make_layout(
            2 if self.m_wg_split else self.wgmma_n_splits,
            stride=32 * self.epilogue_warps_per_warpgroup,
        )
        thr_mma = tiled_mma.get_slice(warpgroup_thread_layout(n_half))
        if cutlass.const_expr(self.m_wg_split):
            sA_half = cute.local_tile(
                sA, cute.slice_(self.wgmma_tiler, (None, 0, None)), (n_half, 0, None),
            )
            tCsA = thr_mma.partition_A(sA_half)
            sB_half = cute.local_tile(
                sB, cute.slice_(self.wgmma_tiler, (0, None, None)), (0, 0, None),
            )
        else:
            tCsA = thr_mma.partition_A(sA)
            sB_half = cute.local_tile(
                sB,
                cute.slice_(self.wgmma_tiler, (0, None, None)),
                (n_half, 0, None),
            )
        tCsB = thr_mma.partition_B(sB_half)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        cC = cute.make_identity_tensor((self.wgmma_tiler[0], self.wgmma_tiler[1]))
        tCgC = thr_mma.partition_C(cC)

        ab_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_ab_stage
        )

        return (
            tCrA,
            tCrB,
            tCgC.shape[:3],
            ab_consumer_state,
        )

    @cute.jit
    def _promote_accum_temp_per_tensor(
        self,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
    ) -> None:
        accum_size = cute.size(accumulators)
        for i in cutlass.range_constexpr(accum_size):
            accumulators[i] = accumulators[i] + accum_temp[i]

    @cute.jit
    def _mma_per_tensor_1xacc(
        self,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        ab_pipeline,
        ab_consumer_state,
        k_tile_cnt,
        iket_active,
    ):
        """Accumulate every K tile directly into one long-lived fragment."""
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            iket_active = False
        if local_warp_idx < self.epilogue_warps_per_warpgroup:
            k_pipe_mmas = 1
            assert 0 < k_pipe_mmas < self.num_ab_stage
            prologue_mma_cnt = cutlass.min(k_pipe_mmas, k_tile_cnt)
            ab_consumer_release_state = ab_consumer_state.clone()
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
            cute.nvgpu.warpgroup.fence()
            num_k_blocks = cute.size(tCrA, mode=[2])

            # Keep the first tile separate so only its first WGMMA overwrites
            # the uninitialized accumulator fragment.
            if iket_active:
                iket.range_push("ab_consumer_wait")
            ab_pipeline.consumer_wait(ab_consumer_state)
            if iket_active:
                iket.range_pop()
                iket.range_push("wgmma_issue")
            for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                tile_crd = (None, None, k_block_idx, ab_consumer_state.index)
                cute.gemm(
                    tiled_mma,
                    accumulators,
                    tCrA[tile_crd],
                    tCrB[tile_crd],
                    accumulators,
                )
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            if iket_active:
                iket.range_pop()
            cute.nvgpu.warpgroup.commit_group()
            ab_consumer_state.advance()

            for k_tile in cutlass.range(
                1, prologue_mma_cnt, 1, unroll=1
            ):
                if iket_active:
                    iket.range_push("ab_consumer_wait")
                ab_pipeline.consumer_wait(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                    iket.range_push("wgmma_issue")
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    tile_crd = (
                        None, None, k_block_idx, ab_consumer_state.index
                    )
                    cute.gemm(
                        tiled_mma,
                        accumulators,
                        tCrA[tile_crd],
                        tCrB[tile_crd],
                        accumulators,
                    )
                if iket_active:
                    iket.range_pop()
                cute.nvgpu.warpgroup.commit_group()
                ab_consumer_state.advance()

            for k_tile in cutlass.range(
                prologue_mma_cnt, k_tile_cnt, 1, unroll=1
            ):
                if iket_active:
                    iket.range_push("ab_consumer_wait")
                ab_pipeline.consumer_wait(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                    iket.range_push("wgmma_issue")
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    tile_crd = (None, None, k_block_idx, ab_consumer_state.index)
                    cute.gemm(
                        tiled_mma,
                        accumulators,
                        tCrA[tile_crd],
                        tCrB[tile_crd],
                        accumulators,
                    )
                if iket_active:
                    iket.range_pop()
                cute.nvgpu.warpgroup.commit_group()
                # IKET: wait for the previous stage's WGMMAs (tensor-pipe time).
                if iket_active:
                    iket.range_push("wgmma_wait_release")
                cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                ab_pipeline.consumer_release(ab_consumer_release_state)
                if iket_active:
                    iket.range_pop()
                ab_consumer_release_state.advance()
                ab_consumer_state.advance()

            cute.nvgpu.warpgroup.wait_group(0)
            for k_tile in cutlass.range(
                0, prologue_mma_cnt, 1, unroll=1
            ):
                ab_pipeline.consumer_release(ab_consumer_release_state)
                ab_consumer_release_state.advance()

        return ab_consumer_state

    @cute.jit
    def _mma_per_tensor_2xacc(
        self,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        ab_pipeline,
        ab_consumer_state,
        k_tile_cnt,
        iket_active,
    ):
        """Promote one K tile at a time into a long-lived accumulator."""
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            iket_active = False
        if local_warp_idx < self.epilogue_warps_per_warpgroup:
            accumulators.fill(0.0)
            num_k_blocks = cute.size(tCrA, mode=[2])

            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                if iket_active:
                    iket.range_push("ab_consumer_wait")
                ab_pipeline.consumer_wait(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                cute.nvgpu.warpgroup.fence()
                if iket_active:
                    iket.range_push("wgmma_issue")
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    tile_crd = (None, None, k_block_idx, ab_consumer_state.index)
                    cute.gemm(
                        tiled_mma,
                        accum_temp,
                        tCrA[tile_crd],
                        tCrB[tile_crd],
                        accum_temp,
                    )
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                if iket_active:
                    iket.range_pop()
                cute.nvgpu.warpgroup.commit_group()
                if iket_active:
                    iket.range_push("wgmma_wait_release")
                cute.nvgpu.warpgroup.wait_group(0)
                ab_pipeline.consumer_release(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                self._promote_accum_temp_per_tensor(accumulators, accum_temp)
                ab_consumer_state.advance()

        return ab_consumer_state

    @cute.jit
    def _promote_accum_temp_blockwise_rows(
        self,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        activation_scales: cute.Tensor,
        weight_scale: Float32,
    ) -> None:
        accum_regs_per_m64 = self.wgmma_tile_n // 2  # n // 8 * 4 = n // 2
        groups_per_m64 = self.wgmma_tile_n // 8
        for m_sub in cutlass.range_constexpr(self.wgmma_m_fragments):
            row0_scale = activation_scales[m_sub * 2] * weight_scale
            row1_scale = activation_scales[m_sub * 2 + 1] * weight_scale
            for group_idx in cutlass.range_constexpr(groups_per_m64):
                base = m_sub * accum_regs_per_m64 + group_idx * 4
                accumulators[base + 0] = (
                    accumulators[base + 0]
                    + accum_temp[base + 0] * row0_scale
                )
                accumulators[base + 1] = (
                    accumulators[base + 1]
                    + accum_temp[base + 1] * row0_scale
                )
                accumulators[base + 2] = (
                    accumulators[base + 2]
                    + accum_temp[base + 2] * row1_scale
                )
                accumulators[base + 3] = (
                    accumulators[base + 3]
                    + accum_temp[base + 3] * row1_scale
                )

    def _activation_scale_rmem_layout(self) -> cute.Layout:
        return cute.make_layout(self.wgmma_m_fragments * 2)

    @cute.jit
    def _load_activation_scales_blockwise_fragment(
        self,
        smem_activation_sf: cute.Tensor,
        activation_scales: cute.Tensor,
        stage_idx,
        scale_plane,
        local_warp_idx: int,
        tidx,
    ) -> None:
        lane_group = (tidx % 32) // 4
        for m_sub in cutlass.range_constexpr(self.wgmma_m_fragments):
            token_row0 = (
                cutlass.Int32(m_sub * 64 + local_warp_idx * 16)
                + lane_group
            )
            if cutlass.const_expr(self.m_wg_split):
                token_row0 += (tidx // cutlass.Int32(128)) * cutlass.Int32(64)
            token_row1 = token_row0 + cutlass.Int32(8)
            activation_scales[m_sub * 2] = Float32(
                smem_activation_sf[token_row0, scale_plane, stage_idx]
            )
            activation_scales[m_sub * 2 + 1] = Float32(
                smem_activation_sf[token_row1, scale_plane, stage_idx]
            )

    @cute.jit
    def _promote_accum_temp_blockwise_fc1(
        self,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        activation_scales: cute.Tensor,
        weight_scale: Float32,
    ) -> None:
        self._promote_accum_temp_blockwise_rows(
            accumulators=accumulators,
            accum_temp=accum_temp,
            activation_scales=activation_scales,
            weight_scale=weight_scale,
        )

    @cute.jit
    def _promote_accum_temp_blockwise_fc2(
        self,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        activation_scales: cute.Tensor,
        weight_scale: Float32,
    ) -> None:
        self._promote_accum_temp_blockwise_rows(
            accumulators=accumulators,
            accum_temp=accum_temp,
            activation_scales=activation_scales,
            weight_scale=weight_scale,
        )

    @cute.jit
    def _issue_blockwise_fc2_partial(
        self,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accum_partial: cute.Tensor,
        stage_idx,
        k_begin: cutlass.Constexpr,
        k_end: cutlass.Constexpr,
        iket_active,
    ) -> None:
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
        cute.nvgpu.warpgroup.fence()
        if iket_active:
            iket.range_push("wgmma_issue")
        for k_block_idx in cutlass.range_constexpr(k_begin, k_end):
            tile_crd = (None, None, k_block_idx, stage_idx)
            cute.gemm(
                tiled_mma, accum_partial, tCrA[tile_crd], tCrB[tile_crd],
                accum_partial,
            )
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
        if iket_active:
            iket.range_pop()
        cute.nvgpu.warpgroup.commit_group()

    @cute.jit
    def _mma_blockwise_task_tile(
        self,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        smem_activation_sf: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        k_tile_cnt,
        is_phase_linear1,
        tidx,
        iket_active,
        *,
        dy_cq_ctx=None,
    ):
        """Run one blockwise WGMMA task tile and promote each scaled partial."""
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            iket_active = False
        accumulators.fill(0.0)
        activation_scale_layout = self._activation_scale_rmem_layout()
        activation_scales = cute.make_rmem_tensor(
            activation_scale_layout.shape, Float32
        )
        guard_scale_reads = getattr(self, "guard_blockwise_scale_reads", False)
        has_overlap_register_budget = (
            self.threads_per_cta <= 256
            or (self.fold_producer_warps and self.epi_reg_cnt >= 224)
        )
        overlap_fc2 = has_overlap_register_budget and cute.size(accumulators) <= 64
        num_k_blocks = cute.size(tCrA, mode=[2])
        # One activation scale per K tile (Fp8Fc2ActivationScaleK == K tile):
        # FC2 promotes once per tile exactly like FC1.  The half-K branch
        # below is the 1x64 form (two scale planes, two promotions per tile).
        if cutlass.const_expr(self.fc2_act_sf_planes_per_k_tile == 1):
            full_k_path = k_tile_cnt > cutlass.Int32(-1)  # every phase
        else:
            full_k_path = is_phase_linear1
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if iket_active:
                iket.range_push("ab_consumer_wait")
            ab_pipeline.consumer_wait(ab_consumer_state)
            if iket_active:
                iket.range_pop()
            if full_k_path:
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                cute.nvgpu.warpgroup.fence()
                if iket_active:
                    iket.range_push("wgmma_issue")
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    tile_crd = (
                        None, None, k_block_idx, ab_consumer_state.index
                    )
                    cute.gemm(
                        tiled_mma,
                        accum_temp,
                        tCrA[tile_crd],
                        tCrB[tile_crd],
                        accum_temp,
                    )
                    tiled_mma.set(
                        cute.nvgpu.warpgroup.Field.ACCUMULATE, True
                    )
                if iket_active:
                    iket.range_pop()
                cute.nvgpu.warpgroup.commit_group()
                if iket_active:
                    iket.range_push("weight_sf_consumer_wait")
                weight_sf_pipeline.consumer_wait(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                self._load_activation_scales_blockwise_fragment(
                    smem_activation_sf=smem_activation_sf,
                    activation_scales=activation_scales,
                    stage_idx=ab_consumer_state.index,
                    scale_plane=k_tile % cutlass.Int32(4),
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                )
                weight_scale = Float32(
                    smem_weight_sf[n_half, ab_consumer_state.index]
                )
                if cutlass.const_expr(getattr(self, "is_swap_ab", False) or guard_scale_reads):
                    # Finish shared scale reads before an async producer reuses the stage.
                    cute.arch.fence_proxy("async.shared", space="cta")
                if cutlass.const_expr(guard_scale_reads):
                    # Every reader must reach the fence before the signalling lane releases.
                    cute.arch.sync_warp()
                if cutlass.const_expr(dy_cq_ctx is not None):
                    if dy_cq_ctx[8] == k_tile % dy_cq_ctx[9]:
                        cute.nvgpu.warpgroup.wait_group(0)
                        self._promote_accum_temp_blockwise_fc1(
                            accumulators=accumulators,
                            accum_temp=accum_temp,
                            activation_scales=activation_scales,
                            weight_scale=weight_scale,
                        )
                        from ..moe_hopper_fp8_bwd.fused_dy_col_quant import (
                            quantize_shared_tile,
                        )

                        if iket_active:
                            iket.range_push("dy_column_quant_from_A")
                        quantize_shared_tile(
                            dy_cq_ctx[0],
                            smem_activation_sf,
                            dy_cq_ctx[1],
                            dy_cq_ctx[2],
                            tidx,
                            dy_cq_ctx[7],
                            dy_cq_ctx[5],
                            dy_cq_ctx[6],
                            k_tile * cutlass.Int32(128),
                            dy_cq_ctx[4],
                            dy_cq_ctx[3],
                            ab_consumer_state.index,
                            k_tile % cutlass.Int32(4),
                        )
                        if iket_active:
                            iket.range_pop()
                        weight_sf_pipeline.consumer_release(ab_consumer_state)
                        ab_pipeline.consumer_release(ab_consumer_state)
                    else:
                        weight_sf_pipeline.consumer_release(ab_consumer_state)
                        if iket_active:
                            iket.range_push("wgmma_wait_release")
                        cute.nvgpu.warpgroup.wait_group(0)
                        ab_pipeline.consumer_release(ab_consumer_state)
                        if iket_active:
                            iket.range_pop()
                        self._promote_accum_temp_blockwise_fc1(
                            accumulators=accumulators,
                            accum_temp=accum_temp,
                            activation_scales=activation_scales,
                            weight_scale=weight_scale,
                        )
                else:
                    weight_sf_pipeline.consumer_release(ab_consumer_state)
                    if iket_active:
                        iket.range_push("wgmma_wait_release")
                    cute.nvgpu.warpgroup.wait_group(0)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    if iket_active:
                        iket.range_pop()
                    self._promote_accum_temp_blockwise_fc1(
                        accumulators=accumulators,
                        accum_temp=accum_temp,
                        activation_scales=activation_scales,
                        weight_scale=weight_scale,
                    )
            else:
                half_k_blocks = num_k_blocks // 2
                if cutlass.const_expr(overlap_fc2):
                    accum_second = cute.make_rmem_tensor(
                        accum_temp.shape, self.acc_dtype
                    )
                else:
                    accum_second = accum_temp
                scale_plane_base = (k_tile % cutlass.Int32(2)) * cutlass.Int32(
                    2
                )
                self._issue_blockwise_fc2_partial(
                    tiled_mma, tCrA, tCrB, accum_temp,
                    ab_consumer_state.index, 0, half_k_blocks, iket_active,
                )
                if cutlass.const_expr(overlap_fc2):
                    self._issue_blockwise_fc2_partial(
                        tiled_mma, tCrA, tCrB, accum_second,
                        ab_consumer_state.index, half_k_blocks, num_k_blocks,
                        iket_active,
                    )
                if iket_active:
                    iket.range_push("weight_sf_consumer_wait")
                weight_sf_pipeline.consumer_wait(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                self._load_activation_scales_blockwise_fragment(
                    smem_activation_sf=smem_activation_sf,
                    activation_scales=activation_scales,
                    stage_idx=ab_consumer_state.index,
                    scale_plane=scale_plane_base,
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                )
                weight_scale = Float32(
                    smem_weight_sf[n_half, ab_consumer_state.index]
                )
                if cutlass.const_expr(getattr(self, "is_swap_ab", False) or guard_scale_reads):
                    # Finish shared scale reads before an async producer reuses the stage.
                    cute.arch.fence_proxy("async.shared", space="cta")
                if cutlass.const_expr(guard_scale_reads):
                    # Every reader must reach the fence before the signalling lane releases.
                    cute.arch.sync_warp()
                weight_sf_pipeline.consumer_release(ab_consumer_state)
                cute.nvgpu.warpgroup.wait_group(1 if overlap_fc2 else 0)
                self._promote_accum_temp_blockwise_fc2(
                    accumulators=accumulators,
                    accum_temp=accum_temp,
                    activation_scales=activation_scales,
                    weight_scale=weight_scale,
                )
                if cutlass.const_expr(not overlap_fc2):
                    self._issue_blockwise_fc2_partial(
                        tiled_mma, tCrA, tCrB, accum_second,
                        ab_consumer_state.index, half_k_blocks, num_k_blocks,
                        iket_active,
                    )
                self._load_activation_scales_blockwise_fragment(
                    smem_activation_sf=smem_activation_sf,
                    activation_scales=activation_scales,
                    stage_idx=ab_consumer_state.index,
                    scale_plane=scale_plane_base + cutlass.Int32(1),
                    local_warp_idx=local_warp_idx,
                    tidx=tidx,
                )
                if iket_active:
                    iket.range_push("wgmma_wait_release")
                cute.nvgpu.warpgroup.wait_group(0)
                if cutlass.const_expr(guard_scale_reads):
                    # The second FC2 scale plane was loaded after the first fence.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                ab_pipeline.consumer_release(ab_consumer_state)
                if iket_active:
                    iket.range_pop()
                self._promote_accum_temp_blockwise_fc2(
                    accumulators=accumulators,
                    accum_temp=accum_second,
                    activation_scales=activation_scales,
                    weight_scale=weight_scale,
                )
            ab_consumer_state.advance()
        return ab_consumer_state


    def _dual_swapab_eligible(self) -> bool:
        """Whether Native (64, 256, 128) blockwise FP8 can run narrow Swap-AB tiles."""
        return (
            not getattr(self, "is_swap_ab", False)
            and self.fp8_scale_mode == "blockwise"
            and self.fc2_act_sf_planes_per_k_tile == 1
            and tuple(int(v) for v in self.mma_tiler) == (64, 256, 128)
            and int(self.wgmma_tile_n) == 128
            and int(self.wgmma_n_splits) == 2
            and not self.pingpong
            and not self.m_wg_split
            and not self.generate_c
            and not getattr(self, "inline_legacy_h", False)
            and not self.use_fc2_tma_store
            and not self.fc2_in_kernel_topk_reduce
            and not self.fc1_store_offload
            and getattr(self.epilogue, "_h_scale_block_spans_wgs", False)
            and self.static_expert_shape is not None
            and int(self.static_expert_shape[2]) % 128 == 0
        )

    def _fp8_native_dual_tail_widths(self) -> tuple:
        """Ascending Swap-AB narrow token widths enabled inside Native (64, 256, 128)."""
        return getattr(self, "_dual_swapab_widths", ())

    @cute.jit
    def run_dual_swapab_wgmma_task_tile(
        self,
        width: cutlass.Constexpr,
        work_tile_info,
        local_warp_idx: int,
        sA: cute.Tensor,
        sB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        smem_activation_sf: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        tidx,
    ):
        """Execute a partial Native (64, 256, 128) task tile using Swap-AB
        ``m64n{width}k32`` WGMMA directly over existing K-major SW128 SMEM."""
        is_phase_linear1 = work_tile_info.phase == cutlass.Int32(
            BlockPhase.Linear1
        )
        k_tile_cnt = k_tile_cnt_fc1
        if not is_phase_linear1:
            k_tile_cnt = k_tile_cnt_fc2

        # Empty tail CTA (valid_tokens == 0 under tail_split_pairs): drain the
        # multicast TMA pipelines without issuing any WGMMA instructions.
        if work_tile_info.valid_tokens_in_cta_tile == cutlass.Int32(0):
            for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                ab_pipeline.consumer_wait(ab_consumer_state)
                weight_sf_pipeline.consumer_wait(ab_consumer_state)
                weight_sf_pipeline.consumer_release(ab_consumer_state)
                ab_pipeline.consumer_release(ab_consumer_state)
                ab_consumer_state.advance()
        else:
            # Build Swap-AB descriptors over existing K-major SW128 sB_half (128x128)
            # and sA (64x128) inside the narrow branch so they stay dead on M=64 tiles.
            sB_half = cute.local_tile(
                sB,
                cute.slice_(self.wgmma_tiler, (0, None, None)),
                (n_half, 0, None),
            )
            swap_mma_64 = sm90_utils.make_trivial_tiled_mma(
                self.b_dtype,
                self.a_dtype,
                self.b_major_mode,
                self.a_major_mode,
                self.acc_dtype,
                (1, 1, 1),
                tiler_mn=(64, 64),
            )
            thr_swap = swap_mma_64.get_slice(0)
            tCrA_swap = swap_mma_64.make_fragment_A(thr_swap.partition_A(sB_half))
            tCrB_swap = swap_mma_64.make_fragment_B(thr_swap.partition_B(sA))

            narrow_mma = sm90_utils.make_trivial_tiled_mma(
                self.b_dtype,
                self.a_dtype,
                self.b_major_mode,
                self.a_major_mode,
                self.acc_dtype,
                (1, 1, 1),
                tiler_mn=(64, width),
            )
            narrow_shape = narrow_mma.partition_shape_C((128, width))
            narrow_acc = cute.make_tensor(
                accumulators.iterator, cute.make_layout(narrow_shape)
            )
            narrow_temp = cute.make_tensor(
                accum_temp.iterator, cute.make_layout(narrow_shape)
            )
            narrow_acc.fill(0.0)

            token_group_count = width // 8
            accum_regs_per_m64 = width // 2
            activation_scales = cute.make_rmem_tensor((token_group_count * 2,), Float32)
            lane_mod = (tidx % 32) % 4
            num_k_blocks = cute.size(tCrA_swap, mode=[2])

            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                ab_pipeline.consumer_wait(ab_consumer_state)
                narrow_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                cute.nvgpu.warpgroup.fence()
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    tile_crd = (
                        None, None, k_block_idx, ab_consumer_state.index
                    )
                    cute.gemm(
                        narrow_mma,
                        narrow_temp,
                        tCrA_swap[tile_crd],
                        tCrB_swap[tile_crd],
                        narrow_temp,
                    )
                    narrow_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.commit_group()

                weight_sf_pipeline.consumer_wait(ab_consumer_state)
                scale_plane = k_tile % cutlass.Int32(4)
                stage_idx = ab_consumer_state.index
                for token_group in cutlass.range_constexpr(token_group_count):
                    token0 = (
                        cutlass.Int32(token_group * 8)
                        + lane_mod * cutlass.Int32(2)
                    )
                    activation_scales[token_group * 2] = Float32(
                        smem_activation_sf[token0, scale_plane, stage_idx]
                    )
                    activation_scales[token_group * 2 + 1] = Float32(
                        smem_activation_sf[
                            token0 + cutlass.Int32(1), scale_plane, stage_idx
                        ]
                    )
                weight_scale = Float32(smem_weight_sf[n_half, stage_idx])
                cute.arch.fence_proxy("async.shared", space="cta")
                weight_sf_pipeline.consumer_release(ab_consumer_state)

                cute.nvgpu.warpgroup.wait_group(0)
                ab_pipeline.consumer_release(ab_consumer_state)

                for token_group in cutlass.range_constexpr(token_group_count):
                    token0_scale = activation_scales[token_group * 2] * weight_scale
                    token1_scale = (
                        activation_scales[token_group * 2 + 1] * weight_scale
                    )
                    for m_sub in cutlass.range_constexpr(2):
                        base = m_sub * accum_regs_per_m64 + token_group * 4
                        narrow_acc[base + 0] = (
                            narrow_acc[base + 0]
                            + narrow_temp[base + 0] * token0_scale
                        )
                        narrow_acc[base + 1] = (
                            narrow_acc[base + 1]
                            + narrow_temp[base + 1] * token1_scale
                        )
                        narrow_acc[base + 2] = (
                            narrow_acc[base + 2]
                            + narrow_temp[base + 2] * token0_scale
                        )
                        narrow_acc[base + 3] = (
                            narrow_acc[base + 3]
                            + narrow_temp[base + 3] * token1_scale
                        )
                ab_consumer_state.advance()
        return ab_consumer_state

    @cute.jit
    def run_wgmma_task_tile(
        self,
        work_tile_info,
        local_warp_idx: int,
        tiled_mma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        accumulators: cute.Tensor,
        accum_temp: cute.Tensor,
        n_half: cutlass.Constexpr,
        ab_pipeline,
        weight_sf_pipeline,
        ab_consumer_state,
        smem_activation_sf: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        k_tile_cnt_fc1,
        k_tile_cnt_fc2,
        _iket_active,
        tidx,
        *,
        dy_cq_ctx=None,
    ):
        """Issue WGMMA for one scheduler task tile.

        This helper intentionally has no scheduler consumer and no
        ``while work_tile_info`` loop.  The caller owns the task-tile loop and
        receives the advanced pipeline states back from this JIT boundary.
        """
        if local_warp_idx < self.epilogue_warps_per_warpgroup:
            is_phase_linear1 = (
                work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            )
            k_tile_cnt = cutlass.Int32(0)
            if is_phase_linear1:
                k_tile_cnt = k_tile_cnt_fc1
                if _iket_active:
                    iket.range_push(self._iket_fc1_mma_mainloop_range)
            else:
                k_tile_cnt = k_tile_cnt_fc2
                if _iket_active:
                    iket.range_push(self._iket_fc2_mma_mainloop_range)
            ab_consumer_state.reset_count()
            if cutlass.const_expr(self.fp8_scale_mode == "per_tensor"):
                if cutlass.const_expr(self.fp8_accum_mode == "1xacc"):
                    ab_consumer_state = self._mma_per_tensor_1xacc(
                        local_warp_idx=local_warp_idx,
                        tiled_mma=tiled_mma,
                        tCrA=tCrA,
                        tCrB=tCrB,
                        accumulators=accumulators,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt=k_tile_cnt,
                        iket_active=_iket_active,
                    )
                else:
                    ab_consumer_state = self._mma_per_tensor_2xacc(
                        local_warp_idx=local_warp_idx,
                        tiled_mma=tiled_mma,
                        tCrA=tCrA,
                        tCrB=tCrB,
                        accumulators=accumulators,
                        accum_temp=accum_temp,
                        ab_pipeline=ab_pipeline,
                        ab_consumer_state=ab_consumer_state,
                        k_tile_cnt=k_tile_cnt,
                        iket_active=_iket_active,
                    )
            else:
                ab_consumer_state = self._mma_blockwise_task_tile(
                    local_warp_idx=local_warp_idx,
                    tiled_mma=tiled_mma,
                    tCrA=tCrA,
                    tCrB=tCrB,
                    accumulators=accumulators,
                    accum_temp=accum_temp,
                    n_half=n_half,
                    ab_pipeline=ab_pipeline,
                    weight_sf_pipeline=weight_sf_pipeline,
                    ab_consumer_state=ab_consumer_state,
                    smem_activation_sf=smem_activation_sf,
                    smem_weight_sf=smem_weight_sf,
                    k_tile_cnt=k_tile_cnt,
                    is_phase_linear1=is_phase_linear1,
                    tidx=tidx,
                    iket_active=_iket_active,
                    dy_cq_ctx=dy_cq_ctx,
                )
            if _iket_active:
                iket.range_pop()
        return ab_consumer_state

    # ── MegaMoE communication hook stubs ─────────────────────────────────────
    #
    # No-op base implementations for the lean fc1+fc2 path.  Mirroring the
    # identically-named stubs in the NVFP4 base (``kernel_fc12.py``).
    # ``Sm90MegaMoEFp8Kernel`` (megamoe_kernel_fp8.py) overrides all of
    # them to delegate to ``pre_unification/comm/token_comm.py``.

    def token_comm_extra_smem_storage_class(self) -> type:
        """Return a ``@cute.struct`` for dispatch-warp SMEM, or None."""
        return None

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        """Return dispatch->fc1 release counter pointer, or None (lean: disabled)."""
        return None

    def sched_ext_fc1_peek_threshold(self) -> int:
        """Return the fc1 ready-counter peek threshold for GluMxFp8Fc12SchedExtension.

        Must match the spin threshold in ``token_comm_hook_fc1_tma_b_predispatch_spin``
        so that an early peek hit does not skip the spin and expose stale pool rows.
        Default 0 → use ``valid_tokens_in_cta_tile`` (no cluster, base class behaviour).
        MegaMoE overrides to return ``cluster_tile_tokens`` to match the cluster spin.
        """
        return 0

    def sched_ext_fc1_counter_cumul_scale(self) -> int:
        """Return the scale factor for the fc1 ready-counter slot formula.

        Slot = scale * (cumul + fc1_counter_index) + tile_m_idx % scale.
        Default 1 = cluster-level granularity (slot = cumul + cluster_token_block_idx).
        A MegaMoE subclass can override to cluster_m for per-CTA granularity.
        """
        return 1

    def token_comm_hook_prepare_device_resources(self, token_comm_args):
        """Kernel entry: materialize comm handles (NCCL GIN).  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args):
        """Sched warp: wait for dispatch barrier before reading sizes.  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(self, token_comm_args, work_tile_info):
        """TMA warp: spin until dispatch-pulled tokens are resident.  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_dispatch_warp_body(
        self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx,
    ):
        """Body for the dynamically placed dispatch warps. No-op base."""
        pass

    @cute.jit
    def token_comm_hook_token_back_warp_body(
        self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx,
    ):
        """Body for standalone token-back warps 12-15 (MegaMoE-only).  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_epilogue_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        """Epilogue warps' kernel-tail work, from their own branch.  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_kernel_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        """All-warp kernel tail (NVLink release, etc.).  No-op base."""
        pass

    @cute.jit
    def _copy_weight_scale_cpasync(
        self,
        weight_sf_gemm: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        work_tile_info,
        output_scale_block_base,
        scale_handle,
        tidx,
    ) -> None:
        """Copy one K128 weight scale per WGMMA warpgroup into this stage."""
        lane_idx = tidx % cutlass.Int32(32)
        if lane_idx < cutlass.Int32(self.wgmma_warpgroup_count):
            # A partial last N tile (hidden an odd multiple of 128 under
            # N256) has no scale block for its second warpgroup; its outputs
            # are masked by valid_hidden, so clamp the read instead of
            # letting cp.async run past the scale tensor.
            last_scale_block = (
                cute.size(weight_sf_gemm, mode=[0]) - cutlass.Int32(1)
            )
            output_scale_block = cutlass.min(
                output_scale_block_base + lane_idx, last_scale_block
            )
            gmem_scale = cute.make_tensor(
                weight_sf_gemm.iterator
                + cute.crd2idx(
                    (
                        output_scale_block,
                        scale_handle.count,
                        work_tile_info.expert_idx,
                    ),
                    weight_sf_gemm.layout,
                ),
                cute.make_layout(1),
            )
            smem_scale = cute.make_tensor(
                smem_weight_sf.iterator
                + cute.crd2idx(
                    (lane_idx, scale_handle.index),
                    smem_weight_sf.layout,
                ),
                cute.make_layout(1),
            )
            weight_scale_copy_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
                cutlass.Float32,
                num_bits_per_copy=cutlass.Float32.width,
            )
            cute.copy(weight_scale_copy_atom, gmem_scale, smem_scale)

        # Every producer lane arrives. PipelineCpAsync ties each lane's prior
        # cp.async operations to the stage full mbarrier.
        scale_handle.commit()

    @cute.jit
    def _tma_load_a_with_weight_sf_task_tile(
        self,
        tma_atom,
        real_a: cute.Tensor,
        desc_ptr_a,
        sA: cute.Tensor,
        weight_sf_gemm: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        ab_producer,
        weight_sf_producer,
        work_tile_info,
        tile_m_idx,
        output_scale_block_base,
        k_tile_cnt,
        tidx,
        tma_cta_coord,
        tma_cta_layout,
        mcast_mask,
        _iket_active,
        reuse_single_scale_tile: cutlass.Constexpr = False,
    ):
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            _iket_active = False
        gA_mkl = cute.local_tile(
            real_a,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tAgA_slice = tAgA[(None, tile_m_idx, None, 0)]
        ab_producer.reset()
        weight_sf_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        peek_scale_empty_status = weight_sf_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if _iket_active:
                iket.range_push("ab_producer_acquire")
            ab_handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            if _iket_active:
                iket.range_pop()
                iket.range_push("weight_sf_producer_acquire")
            scale_handle = weight_sf_producer.acquire_and_advance(
                peek_scale_empty_status
            )
            if _iket_active:
                iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            peek_scale_empty_status = cutlass.Boolean(1)
            if ab_handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()
                peek_scale_empty_status = weight_sf_producer.try_acquire()
            if _iket_active:
                iket.range_push("tma_operand_copy")
            cute.copy(
                tma_atom,
                tAgA_slice[(None, ab_handle.count)],
                tAsA[(None, ab_handle.index)],
                tma_bar_ptr=ab_handle.barrier,
                tma_desc_ptr=desc_ptr_a,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
                iket.range_push("weight_sf_cpasync_copy")
            self._copy_weight_scale_cpasync(
                weight_sf_gemm=weight_sf_gemm,
                smem_weight_sf=smem_weight_sf,
                work_tile_info=work_tile_info,
                output_scale_block_base=output_scale_block_base,
                scale_handle=scale_handle,
                tidx=tidx,
            )
            if _iket_active:
                iket.range_pop()
        return ab_producer, weight_sf_producer

    @cute.jit
    def _tma_load_b_with_weight_sf_task_tile(
        self,
        tma_atom,
        real_b: cute.Tensor,
        desc_ptr_b,
        sB: cute.Tensor,
        weight_sf_gemm: cute.Tensor,
        smem_weight_sf: cute.Tensor,
        ab_producer,
        weight_sf_producer,
        work_tile_info,
        tile_n_idx,
        output_scale_block_base,
        k_tile_cnt,
        tidx,
        tma_cta_coord,
        tma_cta_layout,
        mcast_mask,
        _iket_active,
    ):
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            _iket_active = False
        gB_nkl = cute.local_tile(
            real_b,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )
        tBgB_tile = tBgB[(None, tile_n_idx, None, 0)]
        ab_producer.reset()
        weight_sf_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        peek_scale_empty_status = weight_sf_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if _iket_active:
                iket.range_push("ab_producer_acquire")
            ab_handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            if _iket_active:
                iket.range_pop()
                iket.range_push("weight_sf_producer_acquire")
            scale_handle = weight_sf_producer.acquire_and_advance(
                peek_scale_empty_status
            )
            if _iket_active:
                iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            peek_scale_empty_status = cutlass.Boolean(1)
            if ab_handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()
                peek_scale_empty_status = weight_sf_producer.try_acquire()
            if _iket_active:
                iket.range_push("tma_operand_copy")
            cute.copy(
                tma_atom,
                tBgB_tile[(None, ab_handle.count)],
                tBsB[(None, ab_handle.index)],
                tma_bar_ptr=ab_handle.barrier,
                tma_desc_ptr=desc_ptr_b,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
                iket.range_push("weight_sf_cpasync_copy")
            self._copy_weight_scale_cpasync(
                weight_sf_gemm=weight_sf_gemm,
                smem_weight_sf=smem_weight_sf,
                work_tile_info=work_tile_info,
                output_scale_block_base=output_scale_block_base,
                scale_handle=scale_handle,
                tidx=tidx,
            )
            if _iket_active:
                iket.range_pop()
        return ab_producer, weight_sf_producer

    @cute.jit
    def _tma_load_a_task_tile(
        self,
        tma_atom,
        real_a: cute.Tensor,
        desc_ptr_a,
        sA: cute.Tensor,
        ab_producer,
        tile_m_idx,
        k_tile_cnt,
        tma_cta_coord,
        tma_cta_layout,
        mcast_mask,
        _iket_active,
    ):
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            _iket_active = False
        gA_mkl = cute.local_tile(
            real_a,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tAgA_slice = tAgA[(None, tile_m_idx, None, 0)]
        ab_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if _iket_active:
                iket.range_push("ab_producer_acquire")
            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            if _iket_active:
                iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()
            if _iket_active:
                iket.range_push("tma_operand_copy")
            cute.copy(
                tma_atom,
                tAgA_slice[(None, handle.count)],
                tAsA[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                tma_desc_ptr=desc_ptr_a,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
        return ab_producer

    @cute.jit
    def _tma_load_a_with_activation_sf_task_tile(
        self,
        tma_atom,
        real_a: cute.Tensor,
        desc_ptr_a,
        sA: cute.Tensor,
        tma_atom_activation_sf,
        tma_tensor_activation_sf: cute.Tensor,
        sActivationSf: cute.Tensor,
        ab_producer,
        tile_m_idx,
        token_tile_idx,
        k_tile_cnt,
        k_tiles_per_scale_group: cutlass.Constexpr,
        tma_cta_coord,
        tma_cta_layout,
        mcast_mask,
        _iket_active,
        reuse_single_scale_tile: cutlass.Constexpr = False,
    ):
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            _iket_active = False
        gA_mkl = cute.local_tile(
            real_a,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tAgA_slice = tAgA[(None, tile_m_idx, None, 0)]

        sf_tiler = (self.token_tile_size, 4)
        gActivationSf = cute.local_tile(
            tma_tensor_activation_sf,
            sf_tiler,
            (None, None, None),
        )
        tAsActivationSf, tAgActivationSf = cpasync.tma_partition(
            tma_atom_activation_sf,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sActivationSf, 0, 2),
            cute.group_modes(gActivationSf, 0, 2),
        )
        tAgActivationSf_slice = tAgActivationSf[
            (None, token_tile_idx, None, 0)
        ]

        ab_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if _iket_active:
                iket.range_push("ab_producer_acquire")
            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            if _iket_active:
                iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()
            if _iket_active:
                iket.range_push("tma_operand_copy")
            cute.copy(
                tma_atom,
                tAgA_slice[(None, handle.count)],
                tAsA[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                tma_desc_ptr=desc_ptr_a,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
            if cutlass.const_expr(reuse_single_scale_tile):
                scale_group_tile = cutlass.Int32(0)
            else:
                scale_group_tile = handle.count // cutlass.Int32(
                    k_tiles_per_scale_group
                )
            if _iket_active:
                iket.range_push("tma_activation_sf_copy")
            cute.copy(
                tma_atom_activation_sf,
                tAgActivationSf_slice[(None, scale_group_tile)],
                tAsActivationSf[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
        return ab_producer

    @cute.jit
    def _tma_load_b_task_tile(
        self,
        tma_atom,
        real_b: cute.Tensor,
        desc_ptr_b,
        sB: cute.Tensor,
        ab_producer,
        tile_n_idx,
        k_tile_cnt,
        tma_cta_coord,
        tma_cta_layout,
        mcast_mask,
        _iket_active,
    ):
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            _iket_active = False
        gB_nkl = cute.local_tile(
            real_b,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )
        tBgB_tile = tBgB[(None, tile_n_idx, None, 0)]
        ab_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if _iket_active:
                iket.range_push("ab_producer_acquire")
            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            if _iket_active:
                iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()
            if _iket_active:
                iket.range_push("tma_operand_copy")
            cute.copy(
                tma_atom,
                tBgB_tile[(None, handle.count)],
                tBsB[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                tma_desc_ptr=desc_ptr_b,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
        return ab_producer

    @cute.jit
    def _tma_load_b_with_activation_sf_task_tile(
        self,
        tma_atom,
        real_b: cute.Tensor,
        desc_ptr_b,
        sB: cute.Tensor,
        tma_atom_activation_sf,
        tma_tensor_activation_sf: cute.Tensor,
        sActivationSf: cute.Tensor,
        ab_producer,
        tile_n_idx,
        token_tile_idx,
        k_tile_cnt,
        k_tiles_per_scale_group: cutlass.Constexpr,
        tma_cta_coord,
        tma_cta_layout,
        mcast_mask,
        _iket_active,
        sf_tma_cta_coord,
        sf_tma_cta_layout,
        sf_mcast_mask,
        reuse_single_scale_tile: cutlass.Constexpr = False,
        fc1_ready_counter_ptr=None,
    ):
        if cutlass.const_expr(not _IKET_PER_K_BLOCK):
            _iket_active = False
        # The activation-scale box may use a different (non-)multicast split than
        # B: a (n / cluster_m) x 16 B sub-box is misaligned for TMA when n=8, so
        # the caller passes the sf box's own CTA coord / layout / mask (equal to
        # B's when the sf box rides B's multicast).  No Python-level fallback here:
        # a `None` check inside the jit body is traced as a dynamic branch.
        gB_nkl = cute.local_tile(
            real_b,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom,
            tma_cta_coord,
            tma_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )
        tBgB_tile = tBgB[(None, tile_n_idx, None, 0)]

        sf_tiler = (self.token_tile_size, 4)
        gActivationSf = cute.local_tile(
            tma_tensor_activation_sf,
            sf_tiler,
            (None, None, None),
        )
        tBsActivationSf, tBgActivationSf = cpasync.tma_partition(
            tma_atom_activation_sf,
            sf_tma_cta_coord,
            sf_tma_cta_layout,
            cute.group_modes(sActivationSf, 0, 2),
            cute.group_modes(gActivationSf, 0, 2),
        )
        tBgActivationSf_slice = tBgActivationSf[
            (None, token_tile_idx, None, 0)
        ]

        # Cache only within this FC2 task, never across tasks or launches.
        if cutlass.const_expr(fc1_ready_counter_ptr is not None):
            ready_mask = cutlass.Int64(0)
        ab_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if _iket_active:
                iket.range_push("ab_producer_acquire")
            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            if _iket_active:
                iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()
            if cutlass.const_expr(fc1_ready_counter_ptr is not None):
                if _iket_active:
                    iket.range_push("swapab_fc2_k256_ready_wait")
                # Four post-SwiGLU K64 publications cover one K256 load.
                # count is absolute K, unlike the wrapping AB stage index.
                if (cutlass.Int32(ready_mask) & cutlass.Int32(15)) != cutlass.Int32(15):
                    ready_shift = handle.count * cutlass.Int32(4)
                    ready_mask = cute.arch.load(
                        fc1_ready_counter_ptr, cutlass.Int64,
                        sem="acquire", scope="gpu",
                    ) >> ready_shift
                    while (cutlass.Int32(ready_mask) & cutlass.Int32(15)) != cutlass.Int32(15):
                        _nanosleep(20)
                        ready_mask = cute.arch.load(
                            fc1_ready_counter_ptr, cutlass.Int64,
                            sem="acquire", scope="gpu",
                        ) >> ready_shift
                    # A cache hit is covered by the acquire/proxy ordering
                    # of that snapshot. Reissue fences only on reload.
                    cute.arch.fence_proxy("async")
                    cute.arch.fence_proxy("async.global")
                if _iket_active:
                    iket.range_pop()
                ready_mask = ready_mask >> cutlass.Int32(4)
            if _iket_active:
                iket.range_push("tma_operand_copy")
            cute.copy(
                tma_atom,
                tBgB_tile[(None, handle.count)],
                tBsB[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                tma_desc_ptr=desc_ptr_b,
                mcast_mask=mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
            if cutlass.const_expr(reuse_single_scale_tile):
                scale_group_tile = cutlass.Int32(0)
            else:
                scale_group_tile = handle.count // cutlass.Int32(
                    k_tiles_per_scale_group
                )
            if _iket_active:
                iket.range_push("tma_activation_sf_copy")
            cute.copy(
                tma_atom_activation_sf,
                tBgActivationSf_slice[(None, scale_group_tile)],
                tBsActivationSf[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                mcast_mask=sf_mcast_mask,
            )
            if _iket_active:
                iket.range_pop()
        return ab_producer

    @cute.jit
    def __call__(
        self,
        # ── fc1 (Linear1) problem tensors ────────────────────────────────
        activation: cute.Tensor,           # (token_sum_padded, hidden)
        fc1_weight: cute.Tensor,           # (experts, hidden, intermediate_gateup)
        activation_sf: cute.Tensor,         # per-tensor legacy SF or blockwise fp32 activation scale
        fc1_weight_sf: cute.Tensor,         # per-tensor legacy SF or blockwise fp32 fc1 weight scale
        fc1_activation_dequant_scale: cute.Tensor,  # (1,) Float32
        fc1_weight_dequant_scale: cute.Tensor,      # (experts,) Float32
        # ── fc1 workspace consumed as fc2 GEMM-B ─────────────────────────
        fc1_output: cute.Tensor,         # (token_sum_padded, intermediate_downproj)
        fc1_output_sf: cute.Tensor,      # per-tensor legacy SF or blockwise fp32 fc2 activation scale
        # ── fc2 (Linear2) problem tensors ────────────────────────────────
        fc2_weight: cute.Tensor,          # (experts, intermediate_downproj, hidden)
        fc2_weight_sf: cute.Tensor,        # per-tensor legacy SF or blockwise fp32 fc2 weight scale
        fc2_activation_dequant_scale: cute.Tensor,  # (1,) Float32
        fc2_weight_dequant_scale: cute.Tensor,      # (experts,) Float32
        fc2_output: cute.Tensor,         # (token_sum_padded, hidden) BFloat16, hidden stride-1
        # ── topk weights (Path A) ────────────────────────────────────────
        topk_scores: cute.Tensor,     # (token_sum_padded,) Float32
        # ── Cross-phase workspace ────────────────────────────────────────
        fc1_done_counter: cute.Tensor,  # (max_token_block_per_rank,) Int32
        # ── Sched / runtime ──────────────────────────────────────────────
        offs: Optional[cute.Tensor] = None,  # (experts,) Int32 cumulative end offsets
        max_active_clusters: cutlass.Constexpr = None,
        stream: cuda.CUstream = None,
        # ── Optional epi-side scaling ────────────────────────────────────
        norm_const_tensor: Optional[cute.Tensor] = None,
        global_activation_sf: Optional[cute.Tensor] = None,
        global_fc1_weight_sf: Optional[cute.Tensor] = None,
        # ── Optional dynamic load-balance counter ────────────────────────
        load_balance_counter: Optional[cute.Tensor] = None,
        # ── Sizes-mode per-expert token count (MegaMoE path) ─────────────
        # Exactly one of ``offs`` / ``expert_token_sizes`` must be non-None.
        # MegaMoE subclass passes a zero-copy ``i32 stride=(2,)`` view onto
        # ``expert_recv_count_sum`` filled by the dispatch warps.
        expert_token_sizes: Optional[cute.Tensor] = None,
        # Internode segment-major schedule: ``(world_size, experts)`` int64
        # per-source receive counts; None keeps the single expert-major walk.
        expert_source_counts: Optional[cute.Tensor] = None,
        # ── MegaMoE token-comm bundle (None on the lean path) ────────────
        # All MegaMoE-specific device branches are gated by
        # ``cutlass.const_expr(token_comm_args is not None)`` so they vanish
        # at codegen time on the lean path.
        token_comm_args=None,
        fc1_c: Optional[cute.Tensor] = None,  # generate_c: (tokens_sum_padded, intermediate_gateup) BF16
    ) -> None:
        """Launch the fused fc1+fc2 GLU FP8 kernel."""

        # Bind data-tensor shapes to codegen-time expert dims when requested.
        # Strides, token rows, and SF tensors stay runtime-dynamic because they
        # encode host padding/swizzle choices.
        if cutlass.const_expr(self.static_expert_shape is not None):
            (
                experts_static,
                intermediate_gateup_static,
                hidden_static,
            ) = self.static_expert_shape
            intermediate_downproj_static = intermediate_gateup_static // 2

            fc1_weight = cute.make_tensor(
                fc1_weight.iterator,
                cute.make_layout(
                    (experts_static, hidden_static, intermediate_gateup_static),
                    stride=fc1_weight.stride,
                ),
            )
            fc2_weight = cute.make_tensor(
                fc2_weight.iterator,
                cute.make_layout(
                    (experts_static, intermediate_downproj_static, hidden_static),
                    stride=fc2_weight.stride,
                ),
            )
            activation = cute.make_tensor(
                activation.iterator,
                cute.make_layout(
                    (activation.shape[0], hidden_static),
                    stride=activation.stride,
                ),
            )
            fc1_output = cute.make_tensor(
                fc1_output.iterator,
                cute.make_layout(
                    (fc1_output.shape[0], intermediate_downproj_static),
                    stride=fc1_output.stride,
                ),
            )
            # fc2_output is 2D (tokens, hidden) on the lean path and 3D
            # (max_tokens, topk, hidden) on the MegaMoE path.  Bind only the
            # hidden dim to a codegen-time const; keep the other dims dynamic.
            if cutlass.const_expr(len(fc2_output.shape) == 3):
                fc2_output = cute.make_tensor(
                    fc2_output.iterator,
                    cute.make_layout(
                        (fc2_output.shape[0], fc2_output.shape[1], hidden_static),
                        stride=fc2_output.stride,
                    ),
                )
            else:
                fc2_output = cute.make_tensor(
                    fc2_output.iterator,
                    cute.make_layout(
                        (fc2_output.shape[0], hidden_static),
                        stride=fc2_output.stride,
                    ),
                )

        # ── GEMM-domain transform for fc1 phase (non-swap-AB) ──
        c1 = cutlass.Int32(1)
        c0 = cutlass.Int32(0)

        # A_gemm (fc1 activations): (tokens_sum, hidden) -> (M=tokens, K=hidden, L=1).
        tokens_sum, hidden = activation.shape
        activation_gemm = cute.make_tensor(
            activation.iterator,
            cute.make_layout(
                (tokens_sum, hidden, 1),
                stride=(activation.stride[0], activation.stride[1], 0),
            ),
        )

        # B_gemm (fc1 weights): (experts, hidden, intermediate_gateup) with hidden stride-1 (K-major)
        # -> (N=intermediate_gateup, K=hidden, L=experts).
        experts, hidden_b, intermediate_gateup = fc1_weight.shape
        online_group = self.fc1_gateup_group
        if cutlass.const_expr(online_group != 0):
            # TMA gathers canonical gate/up rows directly into the selected
            # shared layout; no intermediate weight buffer is materialized.
            fc1_weight_gemm = cute.make_tensor(
                fc1_weight.iterator,
                cute.make_layout(
                    (
                        (online_group, 2, intermediate_gateup // (2 * online_group)),
                        hidden_b,
                        experts,
                    ),
                    stride=(
                        (
                            fc1_weight.stride[2],
                            (intermediate_gateup // 2) * fc1_weight.stride[2],
                            online_group * fc1_weight.stride[2],
                        ),
                        fc1_weight.stride[1],
                        fc1_weight.stride[0],
                    ),
                ),
            )
        else:
            fc1_weight_gemm = cute.make_tensor(
                fc1_weight.iterator,
                cute.make_layout(
                    (intermediate_gateup, hidden_b, experts),
                    stride=(fc1_weight.stride[2], fc1_weight.stride[1], fc1_weight.stride[0]),
                ),
            )

        # C_gemm is a user-view output tensor; epilogue owns its store path.
        intermediate_downproj = fc1_output.shape[1]
        fc1_output_gemm = cute.make_tensor(
            fc1_output.iterator,
            cute.make_layout(
                (tokens_sum, intermediate_downproj, 1),
                stride=(fc1_output.stride[0], fc1_output.stride[1], 0),
            ),
        )
        # generate_c: raw fc1 gate+up output as a (tokens_sum, intermediate_gateup,
        # fake-L=1) GEMM-domain view so ``ext.get_gmem_tensor("c", ...)`` applies
        # the per-expert token offset.  Without generate_c the fc1_output view
        # stands in as a never-read placeholder (as the Blackwell MXFP8 kernel does).
        if cutlass.const_expr(self.generate_c):
            fc1_c_gemm = cute.make_tensor(
                fc1_c.iterator,
                cute.make_layout(
                    (fc1_c.shape[0], fc1_c.shape[1], 1),
                    stride=(fc1_c.stride[0], fc1_c.stride[1], 0),
                ),
            )
        else:
            fc1_c_gemm = fc1_output_gemm

        # ── GEMM-domain transform for fc2 phase ──
        #
        # fc2 roles: M=hidden, N=tokens_sum, K=intermediate_downproj.

        # A_gemm (fc2 weights): (experts, intermediate_downproj, hidden)
        # -> (M=hidden, K=intermediate_downproj, L=experts).
        experts2, intermediate_downproj_b2, hidden_b2 = fc2_weight.shape
        fc2_weight_gemm = cute.make_tensor(
            fc2_weight.iterator,
            cute.make_layout(
                (hidden_b2, intermediate_downproj_b2, experts2),
                stride=(fc2_weight.stride[2], fc2_weight.stride[1], fc2_weight.stride[0]),
            ),
        )

        # fc2 phase B operand = fc1 output reused (no new view needed:
        # ``fc1_output_gemm`` was built from ``fc1_output.iterator`` with the same
        # (tokens_sum, intermediate_downproj, fake-L=1) layout that fc2's
        # GEMM-B view wants; reuse it directly when wiring fc2 TMA-B atom).

        # C_gemm (fc2 output, BFloat16). Contiguous output uses this view to
        # build an epilogue TMA-store tensor; token-communication scatter and
        # reduction paths retain their direct STG/atomic stores.
        # ``ext.get_gmem_tensor("d", ...)`` applies the per-expert offset.
        # MegaMoE passes a 3D (max_tokens, topk, hidden) combine output; the lean
        # path passes 2D (tokens, hidden).  In both cases build a 3D GEMM-domain
        # view (rows, hidden, fake-L=1) folding the topk axis into the row
        # stride.  In MegaMoE mode the epilogue bypasses this view for STG (it
        # uses Fc2OutputDest from token_comm_args), but get_gmem_tensor("d", ...)
        # is still called, so the layout must be valid.
        if cutlass.const_expr(len(fc2_output.shape) == 3):
            fc2_hidden_out = fc2_output.shape[2]
            fc2_output_gemm = cute.make_tensor(
                fc2_output.iterator,
                cute.make_layout(
                    (fc2_output.shape[0], fc2_hidden_out, 1),
                    stride=(fc2_output.stride[0], fc2_output.stride[2], 0),
                ),
            )
        else:
            fc2_hidden_out = fc2_output.shape[1]
            fc2_output_gemm = cute.make_tensor(
                fc2_output.iterator,
                cute.make_layout(
                    (tokens_sum, fc2_hidden_out, 1),
                    stride=(fc2_output.stride[0], fc2_output.stride[1], 0),
                ),
            )

        expert_cnt = experts
        # ``intermediate_gateup`` (= fc1_weight.shape[2]) is what we pass to the
        # scheduler via ``expert_shape``; see ``MoESchedulerParamsBase``
        # docstring for the precise contract.
        hidden_dim = hidden

        # ── Infer dtypes and major modes ──
        # Phases share dtypes by construction. Scale tensors stay outside the
        # raw WGMMA and are interpreted by the selected scale-mode path.
        # ``self.fc1_output_dtype`` drives the sC SMEM element type and flows
        # into the epilogue ctor as ``fc1_output_dtype``.
        self.a_dtype: Type[cutlass.Numeric] = activation_gemm.element_type
        self.b_dtype: Type[cutlass.Numeric] = fc1_weight_gemm.element_type
        self.fc1_output_dtype: Type[cutlass.Numeric] = fc1_output_gemm.element_type
        self.sf_dtype: Type[cutlass.Numeric] = activation_sf.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(activation_gemm)
        self.b_layout = utils.LayoutEnum.from_tensor(fc1_weight_gemm)
        self.a_major_mode = self.a_layout.sm90_mma_major_mode()
        self.b_major_mode = self.b_layout.sm90_mma_major_mode()
        self.fc1_output_layout = utils.LayoutEnum.from_tensor(fc1_output_gemm)

        self._setup_attributes()
        tiled_mma = self._create_tiled_mma()

        # ── fc1 TMA atoms ──

        # TMA load A1 (= fc1 activations, non-swap-AB: A=activations).
        a_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp()
            if self.is_a_mcast
            else cpasync.CopyBulkTensorTileG2SOp()
        )
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, 0))
        tma_atom_fc1_activation, tma_tensor_fc1_activation = cpasync.make_tiled_tma_atom(
            a_op,
            activation_gemm,
            a_smem_layout,
            cute.slice_(self.wgmma_tiler, (None, 0, None)),
            num_multicast=self.num_mcast_ctas_a,
        )

        # TMA load B1 (= fc1 weights, non-swap-AB: B=weights)
        b_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp()
            if self.is_b_mcast
            else cpasync.CopyBulkTensorTileG2SOp()
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, 0))
        tma_atom_fc1_weight, tma_tensor_fc1_weight = cpasync.make_tiled_tma_atom(
            b_op,
            fc1_weight_gemm,
            b_smem_layout,
            cute.slice_(self.mma_tiler, (0, None, None)),
            num_multicast=self.num_mcast_ctas_b,
        )
        # Non-multicast weight atoms for tail-split pair tasks (each CTA fetches
        # its own B tile); None when the feature is off so the IR is unchanged.
        tma_atom_fc1_weight_single = None
        tma_tensor_fc1_weight_single = None
        if cutlass.const_expr(self.tail_split_pairs):
            tma_atom_fc1_weight_single, tma_tensor_fc1_weight_single = (
                cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    fc1_weight_gemm,
                    b_smem_layout,
                    cute.slice_(self.mma_tiler, (0, None, None)),
                    num_multicast=1,
                )
            )

        # TMA store for the FC1 FP8 output.
        # The shared epilogue helper issues each per-WG 64x64 store; commit /
        # drain remains in the epilogue's ``run`` loop body.
        fc1_output_tma_op = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_fc1_output, tma_tensor_fc1_output = cpasync.make_tiled_tma_atom(
            fc1_output_tma_op,
            fc1_output_gemm,
            self.epilogue.smem_layout_one_stage,
            self.epilogue.epi_tile,
        )
        tma_atom_fc2_output, tma_tensor_fc2_output = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            fc2_output_gemm,
            self.epilogue.fc2_smem_layout_one_stage,
            self.epilogue.fc2_epi_tile,
        )

        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
            # DeepGEMM-style FP8 blockwise scale views.  The host passes these
            # tensors as dense FP32 arrays and the kernel interprets them by
            # phase:
            #   activation_sf     : (tokens, hidden // 128)
            #   fc1_weight_sf     : (experts, intermediate_gateup // 128, hidden // 128)
            #   fc1_output_sf     : (tokens, intermediate_downproj // Fp8Fc2ActivationScaleK)
            #   fc2_weight_sf     : (experts, hidden // 128, intermediate_downproj // 128)
            activation_sf_gemm = cute.make_tensor(
                activation_sf.iterator,
                cute.make_layout(
                    (activation_sf.shape[0], hidden // Fp8BlockScaleK, 1),
                    stride=(activation_sf.stride[0], activation_sf.stride[1], 0),
                ),
            )
            fc1_weight_sf_gemm = cute.make_tensor(
                fc1_weight_sf.iterator,
                cute.make_layout(
                    (
                        intermediate_gateup // Fp8WeightScaleBlockN,
                        hidden_b // Fp8WeightScaleBlockK,
                        experts,
                    ),
                    stride=(
                        fc1_weight_sf.stride[1],
                        fc1_weight_sf.stride[2],
                        fc1_weight_sf.stride[0],
                    ),
                ),
            )
            fc1_output_sf_gemm = cute.make_tensor(
                fc1_output_sf.iterator,
                cute.make_layout(
                    (
                        fc1_output_sf.shape[0],
                        intermediate_downproj // self.fc2_activation_scale_k,
                        1,
                    ),
                    stride=(fc1_output_sf.stride[0], fc1_output_sf.stride[1], 0),
                ),
            )
            fc2_weight_sf_gemm = cute.make_tensor(
                fc2_weight_sf.iterator,
                cute.make_layout(
                    (
                        hidden_b2 // Fp8WeightScaleBlockN,
                        intermediate_downproj_b2 // Fp8WeightScaleBlockK,
                        experts2,
                    ),
                    stride=(
                        fc2_weight_sf.stride[1],
                        fc2_weight_sf.stride[2],
                        fc2_weight_sf.stride[0],
                    ),
                ),
            )
        else:
            # fc1 SFC GMEM tensor (= fc1_output_sf user view).  No TMA atom; it is
            # per-thread STG.
            tokens_sum_padded = fc1_output_sf.shape[0]
            fc1_output_sf_gemm = cute.make_tensor(
                fc1_output_sf.iterator,
                blockscaled_utils.tile_atom_to_shape_SF(
                    (tokens_sum_padded, intermediate_downproj, 1),
                    self.sf_vec_size,
                ),
            )
            activation_sf_gemm = activation_sf
            fc1_weight_sf_gemm = fc1_weight_sf
            fc2_weight_sf_gemm = fc2_weight_sf

        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
            activation_sf_smem_layout = cute.slice_(
                self.activation_sf_smem_layout_staged,
                (None, None, 0),
            )
            activation_sf_tiler = (self.token_tile_size, 4)
            activation_sf_op = (
                cpasync.CopyBulkTensorTileG2SMulticastOp()
                if self.is_a_mcast
                else cpasync.CopyBulkTensorTileG2SOp()
            )
            (
                tma_atom_fc1_activation_sf,
                tma_tensor_fc1_activation_sf,
            ) = cpasync.make_tiled_tma_atom(
                activation_sf_op,
                activation_sf_gemm,
                activation_sf_smem_layout,
                activation_sf_tiler,
                num_multicast=self.num_mcast_ctas_a,
            )
            (
                tma_atom_fc2_activation_sf,
                tma_tensor_fc2_activation_sf,
            ) = cpasync.make_tiled_tma_atom(
                activation_sf_op,
                fc1_output_sf_gemm,
                activation_sf_smem_layout,
                activation_sf_tiler,
                num_multicast=self.num_mcast_ctas_a,
            )
        else:
            # Compile-time placeholders; the per-tensor kernel removes all SF
            # TMA and SMEM consumers.
            tma_atom_fc1_activation_sf = tma_atom_fc1_activation
            tma_tensor_fc1_activation_sf = tma_tensor_fc1_activation
            tma_atom_fc2_activation_sf = tma_atom_fc1_activation
            tma_tensor_fc2_activation_sf = tma_tensor_fc1_activation

        # ── fc2 TMA atoms: fc1_output → A-side (M=tokens), fc2_weight → B-side (N=hidden) ──
        # Non-swap-AB fc2: activation (fc1_output) is GEMM-A (M=tokens),
        # weight (fc2_weight) is GEMM-B (N=hidden). Same SMEM layouts as fc1.

        tma_atom_fc2_activation, tma_tensor_fc2_activation = (
            cpasync.make_tiled_tma_atom(
                a_op,
                fc1_output_gemm,
                a_smem_layout,
                cute.slice_(self.wgmma_tiler, (None, 0, None)),
                num_multicast=self.num_mcast_ctas_a,
            )
        )
        tma_atom_fc2_weight, tma_tensor_fc2_weight = (
            cpasync.make_tiled_tma_atom(
                b_op,
                fc2_weight_gemm,
                b_smem_layout,
                cute.slice_(self.mma_tiler, (0, None, None)),
                num_multicast=self.num_mcast_ctas_b,
            )
        )
        tma_atom_fc2_weight_single = None
        tma_tensor_fc2_weight_single = None
        if cutlass.const_expr(self.tail_split_pairs):
            tma_atom_fc2_weight_single, tma_tensor_fc2_weight_single = (
                cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileG2SOp(),
                    fc2_weight_gemm,
                    b_smem_layout,
                    cute.slice_(self.mma_tiler, (0, None, None)),
                    num_multicast=1,
                )
            )

        # ── Scheduler params + grid + launch ──
        #
        # ``expert_cnt`` / ``intermediate_gateup`` / ``hidden_dim`` are
        # extracted from the (possibly rewritten) tensor shapes above:
        #   - static path (``static_expert_shape`` bound): they are
        #     codegen-time Python int constants; the new base
        #     ``MoESchedulerParamsBase.__init__`` preserves the Python
        #     int type and ``__extract_mlir_values__`` skips them, so
        #     they remain inlined literals across the scheduler's scf
        #     region boundaries (no demotion to iter_arg / kernel-arg).
        #   - dynamic path: they are runtime Int32 from tensor metadata.
        #
        # ``expert_shape[1]`` carries ``intermediate_gateup`` semantics
        # (= fc1_weight.shape[2]) per the ``MoESchedulerParamsBase.__init__``
        # contract.  The fused fc12 scheduler reads it as fc1 GEMM-M
        # (under swap-AB) and derives ``num_fc1_intermediate_blocks``
        # from it.
        # atomic_counter mode requires a host-allocated GMEM Int32 scalar
        # whose pointer lives in scheduler params; static mode passes
        # None (params validate this).  Caller's contract from __call__:
        # ``load_balance_counter`` is required iff ``load_balance_mode ==
        # 'atomic_counter'``; otherwise may be None.
        if cutlass.const_expr(self.load_balance_mode == "atomic_counter"):
            if cutlass.const_expr(load_balance_counter is None):
                raise ValueError(
                    "load_balance_counter must be provided when "
                    "load_balance_mode == 'atomic_counter'"
                )
            load_balance_counter_ptr = load_balance_counter.iterator
        else:
            load_balance_counter_ptr = None

        if cutlass.const_expr((offs is None) == (expert_token_sizes is None)):
            raise ValueError(
                "Exactly one of `offs` / `expert_token_sizes` must be "
                "provided; got "
                f"offs={'set' if offs is not None else 'None'}, "
                f"expert_token_sizes="
                f"{'set' if expert_token_sizes is not None else 'None'}."
            )

        sched_params = MoEFusedFc12SchedulerParams(
            scenario=self.scenario,
            expert_shape=(
                expert_cnt,
                0 if getattr(self, "phase_mode", "both") == "fc2" else intermediate_gateup,
                0 if getattr(self, "phase_mode", "both") == "fc1" else hidden_dim,
            ),
            cta_tile_shape_mnk=self.cta_tile_shape_mnk,
            cluster_shape_mn=self.cluster_shape_mn,
            group_hint=self.group_hint,
            adaptive_grouping=self.adaptive_grouping,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            load_balance_mode=self.load_balance_mode,
            load_balance_counter_ptr=load_balance_counter_ptr,
            override_num_stages=self.num_sched_stages,
            is_swap_ab=False,
            expert_token_prefix_sum=offs,
            expert_token_sizes=expert_token_sizes,
            tail_split_pairs=self.tail_split_pairs,
            expert_source_counts=expert_source_counts,
            local_source_begin=self.sched_local_source_begin,
            local_source_count=self.sched_local_source_count,
            defer_local_fc2=self.sched_defer_local_fc2,
            seg0_fc1_experts=self.sched_seg0_fc1_experts,
            ret_phases=self.sched_ret_phases,
            num_sources=self.sched_num_sources,
        )
        grid = sched_params.get_grid_shape(max_active_clusters)
        epilogue_fc2_output = (
            tma_tensor_fc2_output
            if self.use_fc2_tma_store
            else fc2_output_gemm
        )
        self.kernel(
            tiled_mma,
            # fc1 TMA atoms / tensors (non-swap-AB: A=activations, B=weights)
            tma_atom_fc1_activation,
            tma_tensor_fc1_activation,
            tma_atom_fc1_weight,
            tma_tensor_fc1_weight,
            tma_atom_fc1_output,
            tma_tensor_fc1_output,
            # fc2 TMA atoms / tensors (fc1_output→A, fc2_weight→B)
            tma_atom_fc2_activation,
            tma_tensor_fc2_activation,
            tma_atom_fc2_weight,
            tma_tensor_fc2_weight,
            tma_atom_fc2_output,
            tma_atom_fc1_activation_sf,
            tma_tensor_fc1_activation_sf,
            tma_atom_fc2_activation_sf,
            tma_tensor_fc2_activation_sf,
            # GEMM-domain tensors (fc1)
            activation_gemm,
            fc1_weight_gemm,
            activation_sf_gemm,
            fc1_weight_sf_gemm,
            fc1_activation_dequant_scale,
            fc1_weight_dequant_scale,
            fc1_output_gemm,
            fc1_output_sf_gemm,
            fc1_c_gemm,
            # GEMM-domain tensors (fc2)
            fc2_weight_gemm,
            fc2_weight_sf_gemm,
            fc2_activation_dequant_scale,
            fc2_weight_dequant_scale,
            epilogue_fc2_output,
            # topk + cross-phase sync workspace
            topk_scores,
            fc1_done_counter,
            # Scheduling
            offs,
            sched_params,
            self.cluster_layout_mnk,
            self.cluster_layout_vmnk,
            # SMEM layouts
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.activation_sf_smem_layout_staged,
            self.c_smem_layout_staged,
            self.fc2_c_smem_layout_staged,
            token_comm_args,
            # Non-multicast weight atoms (None unless tail_split_pairs).
            tma_atom_fc1_weight_single,
            tma_tensor_fc1_weight_single,
            tma_atom_fc2_weight_single,
            tma_tensor_fc2_weight_single,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            min_blocks_per_mp=1 if (self.reallocate_folded_registers or (self.enable_token_comm and not self.fold_producer_warps)) else 0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        # fc1 TMA atoms / tensors
        tma_atom_fc1_activation: cute.CopyAtom,
        tma_tensor_fc1_activation: cute.Tensor,
        tma_atom_weight: cute.CopyAtom,
        tma_tensor_weight: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        tma_tensor_fc1_output: cute.Tensor,
        # fc2 TMA atoms / tensors (fc1_output→A, fc2_weight→B)
        tma_atom_fc2_activation: cute.CopyAtom,
        tma_tensor_fc2_activation: cute.Tensor,
        tma_atom_fc2_weight: cute.CopyAtom,
        tma_tensor_fc2_weight: cute.Tensor,
        tma_atom_fc2_output: cute.CopyAtom,
        tma_atom_fc1_activation_sf: cute.CopyAtom,
        tma_tensor_fc1_activation_sf: cute.Tensor,
        tma_atom_fc2_activation_sf: cute.CopyAtom,
        tma_tensor_fc2_activation_sf: cute.Tensor,
        # GEMM-domain tensors (fc1)
        activation_gemm: cute.Tensor,
        fc1_weight_gemm: cute.Tensor,
        activation_sf_gemm: cute.Tensor,
        fc1_weight_sf_gemm: cute.Tensor,
        fc1_activation_dequant_scale: cute.Tensor,
        fc1_weight_dequant_scale: cute.Tensor,
        fc1_output_gemm: cute.Tensor,
        fc1_output_sf_gemm: cute.Tensor,
        fc1_c_gemm: cute.Tensor,
        # GEMM-domain tensors (fc2)
        fc2_weight_gemm: cute.Tensor,
        fc2_weight_sf_gemm: cute.Tensor,
        fc2_activation_dequant_scale: cute.Tensor,
        fc2_weight_dequant_scale: cute.Tensor,
        fc2_output_gemm: cute.Tensor,
        # topk + cross-phase sync workspace
        topk_scores: cute.Tensor,
        fc1_done_counter: cute.Tensor,
        # Scheduling
        offs: Optional[cute.Tensor],
        sched_params: MoEFusedFc12SchedulerParams,
        cluster_layout_mnk: cute.Layout,
        cluster_layout_vmnk: cute.Layout,
        # SMEM layouts
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        activation_sf_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        fc2_c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        token_comm_args=None,
        # Non-multicast weight atoms (None unless tail_split_pairs).
        tma_atom_weight_single: Optional[cute.CopyAtom] = None,
        tma_tensor_weight_single: Optional[cute.Tensor] = None,
        tma_atom_fc2_weight_single: Optional[cute.CopyAtom] = None,
        tma_tensor_fc2_weight_single: Optional[cute.Tensor] = None,
        shared_smem_base=None,
        control_smem_base=None,
    ):
        self.device_main(
            tiled_mma,
            tma_atom_fc1_activation,
            tma_tensor_fc1_activation,
            tma_atom_weight,
            tma_tensor_weight,
            tma_atom_fc1_output,
            tma_tensor_fc1_output,
            tma_atom_fc2_activation,
            tma_tensor_fc2_activation,
            tma_atom_fc2_weight,
            tma_tensor_fc2_weight,
            tma_atom_fc2_output,
            tma_atom_fc1_activation_sf,
            tma_tensor_fc1_activation_sf,
            tma_atom_fc2_activation_sf,
            tma_tensor_fc2_activation_sf,
            activation_gemm,
            fc1_weight_gemm,
            activation_sf_gemm,
            fc1_weight_sf_gemm,
            fc1_activation_dequant_scale,
            fc1_weight_dequant_scale,
            fc1_output_gemm,
            fc1_output_sf_gemm,
            fc1_c_gemm,
            fc2_weight_gemm,
            fc2_weight_sf_gemm,
            fc2_activation_dequant_scale,
            fc2_weight_dequant_scale,
            fc2_output_gemm,
            topk_scores,
            fc1_done_counter,
            offs,
            sched_params,
            cluster_layout_mnk,
            cluster_layout_vmnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            activation_sf_smem_layout_staged,
            c_smem_layout_staged,
            fc2_c_smem_layout_staged,
            token_comm_args,
            tma_atom_weight_single,
            tma_tensor_weight_single,
            tma_atom_fc2_weight_single,
            tma_tensor_fc2_weight_single,
            shared_smem_base,
            control_smem_base,
        )

    @cute.jit
    def device_main(
        self,
        tiled_mma: cute.TiledMma,
        # fc1 TMA atoms / tensors
        tma_atom_fc1_activation: cute.CopyAtom,
        tma_tensor_fc1_activation: cute.Tensor,
        tma_atom_weight: cute.CopyAtom,
        tma_tensor_weight: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        tma_tensor_fc1_output: cute.Tensor,
        # fc2 TMA atoms / tensors (fc1_output→A, fc2_weight→B)
        tma_atom_fc2_activation: cute.CopyAtom,
        tma_tensor_fc2_activation: cute.Tensor,
        tma_atom_fc2_weight: cute.CopyAtom,
        tma_tensor_fc2_weight: cute.Tensor,
        tma_atom_fc2_output: cute.CopyAtom,
        tma_atom_fc1_activation_sf: cute.CopyAtom,
        tma_tensor_fc1_activation_sf: cute.Tensor,
        tma_atom_fc2_activation_sf: cute.CopyAtom,
        tma_tensor_fc2_activation_sf: cute.Tensor,
        # GEMM-domain tensors (fc1)
        activation_gemm: cute.Tensor,
        fc1_weight_gemm: cute.Tensor,
        activation_sf_gemm: cute.Tensor,
        fc1_weight_sf_gemm: cute.Tensor,
        fc1_activation_dequant_scale: cute.Tensor,
        fc1_weight_dequant_scale: cute.Tensor,
        fc1_output_gemm: cute.Tensor,
        fc1_output_sf_gemm: cute.Tensor,
        fc1_c_gemm: cute.Tensor,
        # GEMM-domain tensors (fc2)
        fc2_weight_gemm: cute.Tensor,
        fc2_weight_sf_gemm: cute.Tensor,
        fc2_activation_dequant_scale: cute.Tensor,
        fc2_weight_dequant_scale: cute.Tensor,
        fc2_output_gemm: cute.Tensor,
        # topk + cross-phase sync workspace
        topk_scores: cute.Tensor,
        fc1_done_counter: cute.Tensor,
        # Scheduling
        offs: Optional[cute.Tensor],
        sched_params: MoEFusedFc12SchedulerParams,
        cluster_layout_mnk: cute.Layout,
        cluster_layout_vmnk: cute.Layout,
        # SMEM layouts
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        activation_sf_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        fc2_c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        token_comm_args=None,
        # Non-multicast weight atoms (None unless tail_split_pairs).
        tma_atom_weight_single: Optional[cute.CopyAtom] = None,
        tma_tensor_weight_single: Optional[cute.Tensor] = None,
        tma_atom_fc2_weight_single: Optional[cute.CopyAtom] = None,
        tma_tensor_fc2_weight_single: Optional[cute.Tensor] = None,
        shared_smem_base=None,
        control_smem_base=None,
    ):
        """Device kernel for fused fc1+fc2 non-swap-AB FP8 grouped GEMM.

        The standalone specialization uses one/two epilogue warpgroups plus
        TMA-A, TMA-B, scheduler, and one legacy empty warp.

        Epilogue is fully owned by ``self.epilogue.run(...)`` -- the four epi
        warps make a single call that drives the entire 2-phase task-tile
        loop (acc consumer state, subtile dispatch, TMA commit/drain, and
        the piggyback ``red.release.gpu.add.s32`` to ``fc1_done_counter``).
        """
        # Internode: materialize the NCCL GIN handles while the by-value
        # DevComm argument dominates the whole kernel (no-op otherwise).
        if cutlass.const_expr(token_comm_args is not None):
            self.token_comm_hook_prepare_device_resources(token_comm_args)
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))

        # Each CTA owns an independent token tile.  Round the channel count to
        # whole cluster-N groups because edge CTAs still publish completion.
        ext_fc2_spin_threshold = (
            (
                cute.size(fc1_weight_gemm, mode=[0])
                + self.cta_tile_shape_mnk[1] * self.cluster_shape_mn[1]
                - 1
            )
            // (self.cta_tile_shape_mnk[1] * self.cluster_shape_mn[1])
        ) * self.cluster_shape_mn[1]
        if cutlass.const_expr(
            (self.fc1_store_offload or self.fc1_early_done_publish)
            and self.epilogue_warpgroup_count == 2
            # pp also has 2 epi WGs but each task belongs to ONE WG
            # (1 publication per task) -- never scale under pp.
            and not self.pingpong
        ):
            # Offload with 2 epi WGs: each fc1 task hands the server one
            # message per WG-half, each publishing +1 (no cross-WG
            # rendezvous on the store path).  2x the task count is reached
            # exactly when every half's store has landed.
            ext_fc2_spin_threshold = ext_fc2_spin_threshold * 2

        ext = GluMxFp8Fc12SchedExtension(
            sf_vec_size=self.sf_vec_size,
            fc1_done_counter_ptr=fc1_done_counter.iterator,
            fc2_spin_threshold=ext_fc2_spin_threshold,
            fc1_ready_counter_ptr=self.token_comm_hook_fc1_ready_counter_ptr(
                token_comm_args
            ),
            cluster_m=self.cluster_shape_mn[0],
            fc1_done_per_cta_token=True,
        )

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        tidx, _, _ = cute.arch.thread_idx()
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        cluster_coord_mnk = cluster_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(
            cluster_layout_mnk, cluster_coord_mnk, mode=1
        )
        b_mcast_mask = cute.make_layout_image_mask(
            cluster_layout_mnk, cluster_coord_mnk, mode=0
        )
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_mnk, (0, None, 0)).shape
        )
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_mnk, (None, 0, 0)).shape
        )
        a_cta_coord = cluster_coord_mnk[1]
        b_cta_coord = cluster_coord_mnk[0]
        if cutlass.const_expr(self.tail_split_pairs):
            # Single-CTA TMA-B partition for tail-split pair tasks.
            b_single_cta_layout = cute.make_layout(1)
            b_single_cta_coord = 0
            b_single_mcast_mask = 0
        epilogue_group_idx = warp_idx // cutlass.Int32(
            self.epilogue_warps_per_warpgroup
        )
        local_warp_idx = warp_idx - epilogue_group_idx * cutlass.Int32(
            self.epilogue_warps_per_warpgroup
        )

        # SharedStorage.
        SchedCls = sched_params.get_scheduler_type()
        SchedStorage = SchedCls.make_storage_struct(
            sched_params, ext, num_drain_warps=0
        )

        if cutlass.const_expr(self.pingpong):
            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_ab_stage * 2
                ]
                weight_sf_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_ab_stage * 2
                ]
                math_wg_order_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                epi_wg_order_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                fc1_offload_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_c_stage
                ]
                fc1_offload_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_c_stage
                ]
                fc1_offload_mbox: cute.struct.MemRange[
                    cutlass.Int64, self.num_c_stage * 5
                ]
                sched_storage: SchedStorage
        else:
            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_ab_stage * 2
                ]
                weight_sf_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_ab_stage * 2
                ]
                fc1_offload_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_c_stage
                ]
                fc1_offload_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_c_stage
                ]
                fc1_offload_mbox: cute.struct.MemRange[
                    cutlass.Int64, self.num_c_stage * 5
                ]
                sched_storage: SchedStorage

        if cutlass.const_expr(shared_smem_base is None):
            smem = utils.SmemAllocator()
        else:
            from ..hopper.kernel_composition import OverlaySmemAllocator
            smem = OverlaySmemAllocator(shared_smem_base,capacity=self.overlay_capacity,control_base=control_smem_base)
        storage = smem.allocate(SharedStorage)

        # MegaMoE-only dispatch-warp SMEM (pull_buffer, mbarriers, etc.).
        # Kept out of ``SharedStorage`` so the lean path never allocates it.
        TokenCommStorageCls = self.token_comm_extra_smem_storage_class()
        if cutlass.const_expr(TokenCommStorageCls is not None):
            token_comm_storage = smem.allocate(TokenCommStorageCls)
        else:
            token_comm_storage = None

        # ── Pipelines: two TMA producer warps share the AB pipeline. ──

        ab_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 2
        )
        # PipelineTmaAsync empty barriers are released by one signalling lane
        # per WGMMA consumer warp (per multicast target), matching the Hopper
        # dense GEMM examples.  Do not use the full 128-thread warpgroup here.
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_consumer_warps = (
            self.epilogue_warps_per_warpgroup
            if self.pingpong
            else len(self.epilogue_warp_id)
        )
        num_wgmma_consumer_threads = mcast_size * ab_consumer_warps
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_wgmma_consumer_threads
        )
        ab_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes // 2,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        ab_producer = ab_pipeline.make_producer()
        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
            weight_sf_pipeline = pipeline.PipelineCpAsync.create(
                barrier_storage=storage.weight_sf_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32
                ),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * ab_consumer_warps
                ),
                defer_sync=True,
            )
            weight_sf_producer = weight_sf_pipeline.make_producer()
        else:
            weight_sf_pipeline = ab_pipeline
            weight_sf_producer = ab_producer

        # Sched
        num_sched_consumer_threads = 32 * len(
            (
                self.tma_a_warp_id,
                self.tma_b_warp_id,
                *self.epilogue_warp_id,
            )
        )
        scheduler = SchedCls.create(
            sched_params,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            sched_storage=storage.sched_storage,
            num_consumer_threads=num_sched_consumer_threads,
            ext=ext,
        )
        sched_consumer = scheduler.make_consumer()

        if cutlass.const_expr(self.pingpong):
            math_wg_order_barrier = pipeline.PipelineOrder.create(
                barrier_storage=storage.math_wg_order_mbar_ptr.data_ptr(),
                depth=1,
                length=2,
                group_id=epilogue_group_idx,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.epilogue_warps_per_warpgroup * WarpThreadCount,
                ),
                defer_sync=True,
            )
            epi_wg_order_barrier = pipeline.PipelineOrder.create(
                barrier_storage=storage.epi_wg_order_mbar_ptr.data_ptr(),
                depth=1,
                length=2,
                group_id=epilogue_group_idx,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.epilogue_warps_per_warpgroup * WarpThreadCount,
                ),
                defer_sync=True,
            )
        else:
            # Compile-time placeholder; legacy epilogues never dereference it.
            math_wg_order_barrier = ab_pipeline
            epi_wg_order_barrier = ab_pipeline

        # Issue the first scheduler claim before cluster init wait so the
        # atomic/offsets latency overlaps with pipeline setup.
        # Under MegaMoE + static load-balance, ``internal_init`` walks
        # per-expert sizes from ``expert_recv_count_sum`` -- those are not
        # valid until the dispatch barrier completes, so we defer init to the
        # sched warp (after ``token_comm_hook_sched_warp_pre_init_wait``).
        early_internal_init = (
            (self.load_balance_mode == "atomic_counter")
            or (not self.enable_token_comm)
        )

        if cutlass.const_expr(early_internal_init):
            scheduler.internal_init(
                warp_idx=warp_idx,
                sched_warp_id=self.sched_warp_id,
            )

        if cutlass.const_expr(self.fc1_store_offload):
            # One thread initializes the offload mbarrier pairs.  No empty
            # pre-arm: producers wait an empty mbar only when the slot has
            # an outstanding handoff, so the first server free (phase 0)
            # pairs with the producer's first conditional wait (bit 0).
            # pipeline_init_wait below publishes the inits.
            if tidx == cutlass.Int32(0):
                for _s in cutlass.range_constexpr(self.num_c_stage):
                    cute.arch.mbarrier_init(
                        storage.fc1_offload_full_mbar_ptr.data_ptr() + _s,
                        self.epilogue_warps_per_warpgroup * 32,
                    )
                    cute.arch.mbarrier_init(
                        storage.fc1_offload_empty_mbar_ptr.data_ptr() + _s,
                        1,
                    )
                cute.arch.mbarrier_init_fence()

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        # ── SMEM tensors A / B (shared by fc1 / fc2) ──
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
            weight_sf_smem_layout_staged = cute.make_layout(
                (self.wgmma_warpgroup_count, self.num_ab_stage),
                stride=(1, self.wgmma_warpgroup_count),
            )
            sActivationSf = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=activation_sf_smem_layout_staged,
                byte_alignment=128,
            )
            sWeightSf = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=weight_sf_smem_layout_staged,
                byte_alignment=16,
            )
        else:
            sActivationSf = sA
            sWeightSf = sA

        # Cluster wait after pipeline init and before producer/consumer use.
        if cutlass.const_expr(getattr(self,'external_compute',False)):
            pipeline.NamedBarrier(barrier_id=13,num_threads=self.threads_per_cta-32).arrive_and_wait()
        else:
            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if cutlass.const_expr(self.enable_token_comm and self.fold_producer_warps):
            if cutlass.const_expr(self.reallocate_folded_registers):
                self._set_folded_producer_registers(warp_idx)
        elif cutlass.const_expr(self.enable_token_comm):
            self._set_unfolded_warpgroup_registers(warp_idx)

        mma_tiler_k = self.mma_tiler[2]
        # ``fc1_weight_gemm.shape[1]`` / ``fc2_weight_gemm.shape[1]``
        # both resolve to ``hidden`` / ``intermediate_downproj``.  Under
        # ``static_expert_shape`` they are codegen-time Python ints
        # (rewritten on ``fc1_weight`` / ``fc2_weight`` at ``__call__``
        # entry); otherwise they are runtime Int32 from tensor metadata.
        # The arithmetic below folds to an immediate in the static path.
        k_tile_cnt_fc1 = (fc1_weight_gemm.shape[1] + mma_tiler_k - 1) // mma_tiler_k
        k_tile_cnt_fc2 = (fc2_weight_gemm.shape[1] + mma_tiler_k - 1) // mma_tiler_k
        # fc2 spin threshold: each fc1 N-tile (intermediate direction) is incremented
        # once per channel CTA.  Round to whole cluster-N groups so the value
        # matches the number of scheduler-published FC1 task tiles.
        fc2_spin_threshold = (
            (
                cute.size(fc1_weight_gemm, mode=[0])
                + self.cta_tile_shape_mnk[1] * self.cluster_shape_mn[1]
                - 1
            )
            // (self.cta_tile_shape_mnk[1] * self.cluster_shape_mn[1])
        ) * self.cluster_shape_mn[1]
        if cutlass.const_expr(
            (self.fc1_store_offload or self.fc1_early_done_publish)
            and self.epilogue_warpgroup_count == 2
            # pp also has 2 epi WGs but each task belongs to ONE WG
            # (1 publication per task) -- never scale under pp.
            and not self.pingpong
        ):
            fc2_spin_threshold = fc2_spin_threshold * 2

        # ════════════════════════════════════════════════════════════════════
        # Scheduler warp — dynamically follows the epilogue warpgroups.
        # ════════════════════════════════════════════════════════════════════
        if warp_idx == self.sched_warp_id:
            self.token_comm_hook_sched_warp_pre_init_wait(token_comm_args)
            if cutlass.const_expr(not early_internal_init):
                scheduler.internal_init(
                    warp_idx=warp_idx,
                    sched_warp_id=self.sched_warp_id,
                )
            scheduler.gen_next_work()
            while scheduler.current_work.is_valid_tile:
                ext.prefetch_for_expert(scheduler.current_work.expert_idx)
                scheduler.publish_work()
                scheduler.gen_next_work()
            # Sentinel publish (current_work is already invalid here).
            scheduler.publish_work()
            scheduler.produce_tail()

        # ════════════════════════════════════════════════════════════════════
        # TMA load warps (warps 8 / 9)
        # ════════════════════════════════════════════════════════════════════
        #
        # TMA-A and TMA-B feed the shared operand pipeline. In blockwise mode,
        # TMA-A also loads activation scales while weight-side TMA-B stages one
        # K128 weight scale per WGMMA group through the cp.async pipeline.

        # ── TMA-A warp (warp 8) ─────────────────────────────────────────────
        if warp_idx == self.tma_a_warp_id:
            _iket_tma_a_active = tidx == cutlass.Int32(
                self.tma_a_warp_id * WarpThreadCount
            )

            if _iket_tma_a_active:
                iket.range_push("nswap_tma_a_sched_consume")
            work_tile_info = sched_consumer.consume_work()
            if _iket_tma_a_active:
                iket.range_pop()

            while work_tile_info.is_valid_tile:
                is_phase_linear1 = (
                    work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
                )
                if is_phase_linear1:
                    # ── fc1 phase A-side (non-swap-AB: A=activations, per-CTA partitioned) ──
                    # Activations are split per CTA (tokens 0-127 for CTA 0, 128-255 for CTA 1).
                    # Use b_cta_layout + m-coord so each CTA loads its own token range.
                    # mcast_mode=1 → same M-coord = only self → no actual multicast. ✓
                    # Covers optional Mega dispatch readiness, descriptor
                    # lookup, and activation TMA issue. Blockwise mode also
                    # issues activation-scale TMA loads. The range ends after
                    # issue, not after consumers retire the async transfers.
                    if _iket_tma_a_active:
                        iket.range_push(self._iket_fc1_activation_load_range)
                    # MegaMoE: spin until the dispatch warps have pulled this
                    # task tile's token activations into the L1 token buffer.
                    # No-op on the lean path (activations resident at launch).
                    self.token_comm_hook_fc1_tma_b_predispatch_spin(
                        token_comm_args, work_tile_info,
                    )

                    k_tile_cnt = k_tile_cnt_fc1
                    real_a, desc_ptr_a = ext.get_gmem_tensor(
                        "fc1_activation", tma_tensor_fc1_activation, work_tile_info,
                    )
                    if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                        if cutlass.const_expr(self.enable_token_comm):
                            sf_token_base = (
                                work_tile_info.cumulative_sf_physical_row
                                + work_tile_info.tile_m_idx
                                * cutlass.Int32(self.token_tile_size)
                            )
                        else:
                            sf_token_base = (
                                work_tile_info.cumulative_data_physical_row
                                + work_tile_info.tile_m_idx
                                * cutlass.Int32(self.token_tile_size)
                            )
                        ab_producer = (
                            self._tma_load_a_with_activation_sf_task_tile(
                                tma_atom_fc1_activation,
                                real_a,
                                desc_ptr_a,
                                sA,
                                tma_atom_fc1_activation_sf,
                                tma_tensor_fc1_activation_sf,
                                sActivationSf,
                                ab_producer,
                                work_tile_info.tile_m_idx,
                                sf_token_base
                                // cutlass.Int32(self.token_tile_size),
                                k_tile_cnt,
                                k_tiles_per_scale_group=4,
                                tma_cta_coord=a_cta_coord,
                                tma_cta_layout=a_cta_layout,
                                mcast_mask=a_mcast_mask,
                                _iket_active=_iket_tma_a_active,
                            )
                        )
                    else:
                        ab_producer = self._tma_load_a_task_tile(
                            tma_atom_fc1_activation,
                            real_a,
                            desc_ptr_a,
                            sA,
                            ab_producer,
                            work_tile_info.tile_m_idx,
                            k_tile_cnt,
                            a_cta_coord,
                            a_cta_layout,
                            a_mcast_mask,
                            _iket_tma_a_active,
                        )
                else:
                    # ── fc2 phase A-side: load fc1_output (M=tokens) + wait for fc1 done ──
                    #
                    # Non-swap-AB fc2: A=fc1_output (M=tokens). tile_m_idx is the
                    # CTA-level token block. Counter wait moved here from TMA-B.
                    # Covers the FC1-done wait/fences, descriptor lookup, and
                    # FC2-activation TMA issue. Blockwise mode also issues
                    # activation-scale TMA loads.
                    if _iket_tma_a_active:
                        iket.range_push(self._iket_fc2_activation_load_range)
                    counter_slot = (
                        cutlass.Int32(self.cluster_shape_mn[0])
                        * work_tile_info.cumulative_token_block_count
                        + work_tile_info.tile_m_idx
                    )
                    counter_ptr = fc1_done_counter.iterator + counter_slot
                    # Always spin (no peek shortcut) to guarantee counter=4 in this warp,
                    # then use acquire semantics + cross-proxy fence to ensure fc1_output
                    # writes (from generic proxy) are visible to the TMA async proxy load.
                    # Nested inside the FC2 activation-load range: only the
                    # FC1 completion-counter spin. The enclosing range stays
                    # open through acquire/fence and FC2 TMA issue.
                    if _iket_tma_a_active:
                        iket.range_push("nswap_fc2_fc1_done_spin")
                    spin_wait(
                        counter_ptr,
                        lambda v: v >= fc2_spin_threshold,
                        fail_sleep_cycles=20,
                    )
                    if _iket_tma_a_active:
                        iket.range_pop()
                    cute.arch.load(counter_ptr, counter_ptr.dtype, sem="acquire", scope="gpu")
                    cute.arch.fence_proxy("async")
                    cute.arch.fence_proxy("async.global")

                    k_tile_cnt = k_tile_cnt_fc2
                    real_a, desc_ptr_a = ext.get_gmem_tensor(
                        "fc2_activation", tma_tensor_fc2_activation, work_tile_info,
                    )
                    if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                        sf_token_base = (
                            work_tile_info.cumulative_data_physical_row
                            + work_tile_info.tile_m_idx
                            * cutlass.Int32(self.token_tile_size)
                        )
                        ab_producer = (
                            self._tma_load_a_with_activation_sf_task_tile(
                                tma_atom_fc2_activation,
                                real_a,
                                desc_ptr_a,
                                sA,
                                tma_atom_fc2_activation_sf,
                                tma_tensor_fc2_activation_sf,
                                sActivationSf,
                                ab_producer,
                                work_tile_info.tile_m_idx,
                                sf_token_base
                                // cutlass.Int32(self.token_tile_size),
                                k_tile_cnt,
                                k_tiles_per_scale_group=self.fc2_act_sf_k_tiles_per_group,
                                tma_cta_coord=a_cta_coord,
                                tma_cta_layout=a_cta_layout,
                                mcast_mask=a_mcast_mask,
                                _iket_active=_iket_tma_a_active,
                            )
                        )
                    else:
                        ab_producer = self._tma_load_a_task_tile(
                            tma_atom_fc2_activation,
                            real_a,
                            desc_ptr_a,
                            sA,
                            ab_producer,
                            work_tile_info.tile_m_idx,
                            k_tile_cnt,
                            a_cta_coord,
                            a_cta_layout,
                            a_mcast_mask,
                            _iket_tma_a_active,
                        )

                if _iket_tma_a_active:
                    iket.range_pop()
                    iket.range_push("nswap_tma_a_sched_consume")
                work_tile_info = sched_consumer.consume_work()
                if _iket_tma_a_active:
                    iket.range_pop()

            ab_producer.tail()

        # ── TMA-B warp (warp 9) ─────────────────────────────────────────────
        if warp_idx == self.tma_b_warp_id:
            _iket_tma_b_active = tidx == cutlass.Int32(
                self.tma_b_warp_id * WarpThreadCount
            )

            if _iket_tma_b_active:
                iket.range_push("nswap_tma_b_sched_consume")
            work_tile_info = sched_consumer.consume_work()
            if _iket_tma_b_active:
                iket.range_pop()

            while work_tile_info.is_valid_tile:
                is_phase_linear1 = (
                    work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
                )

                if is_phase_linear1:
                    # ── fc1 phase B-side (fc1_weight, N-side GEMM-B) ──
                    # Weight is expert-indexed (key "a") and N-side: use tile_n_idx
                    # (not tile_m_idx) to select the N-tile. tile_m_idx counts token
                    # blocks and grows with more tokens, causing OOB on the weight's
                    # N-dimension when tile_m_idx >= 2.
                    # Covers descriptor lookup and weight TMA issue. Blockwise
                    # mode additionally stages weight scales with cp.async.
                    if _iket_tma_b_active:
                        iket.range_push(self._iket_fc1_weight_load_range)

                    k_tile_cnt = k_tile_cnt_fc1
                    if cutlass.const_expr(self.tail_split_pairs):
                        if work_tile_info.is_tail_split:
                            # Tail-split pair: own weight tile, no multicast.
                            real_b, desc_ptr_b = ext.get_gmem_tensor(
                                "fc1_weight", tma_tensor_weight_single,
                                work_tile_info,
                            )
                            if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                                output_scale_block_base = (
                                    work_tile_info.tile_n_idx
                                    * cutlass.Int32(self.wgmma_warpgroup_count)
                                )
                                ab_producer, weight_sf_producer = (
                                    self._tma_load_b_with_weight_sf_task_tile(
                                        tma_atom=tma_atom_weight_single,
                                        real_b=real_b,
                                        desc_ptr_b=desc_ptr_b,
                                        sB=sB,
                                        weight_sf_gemm=fc1_weight_sf_gemm,
                                        smem_weight_sf=sWeightSf,
                                        ab_producer=ab_producer,
                                        weight_sf_producer=weight_sf_producer,
                                        work_tile_info=work_tile_info,
                                        tile_n_idx=work_tile_info.tile_n_idx,
                                        output_scale_block_base=output_scale_block_base,
                                        k_tile_cnt=k_tile_cnt,
                                        tidx=tidx,
                                        tma_cta_coord=b_single_cta_coord,
                                        tma_cta_layout=b_single_cta_layout,
                                        mcast_mask=b_single_mcast_mask,
                                        _iket_active=_iket_tma_b_active,
                                    )
                                )
                            else:
                                ab_producer = self._tma_load_b_task_tile(
                                    tma_atom_weight_single,
                                    real_b,
                                    desc_ptr_b,
                                    sB,
                                    ab_producer,
                                    work_tile_info.tile_n_idx,
                                    k_tile_cnt,
                                    b_single_cta_coord,
                                    b_single_cta_layout,
                                    b_single_mcast_mask,
                                    _iket_tma_b_active,
                                )
                        else:
                            real_b, desc_ptr_b = ext.get_gmem_tensor(
                                "fc1_weight", tma_tensor_weight, work_tile_info,
                            )
                            if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                                output_scale_block_base = (
                                    work_tile_info.tile_n_idx
                                    * cutlass.Int32(self.wgmma_warpgroup_count)
                                )
                                ab_producer, weight_sf_producer = (
                                    self._tma_load_b_with_weight_sf_task_tile(
                                        tma_atom=tma_atom_weight,
                                        real_b=real_b,
                                        desc_ptr_b=desc_ptr_b,
                                        sB=sB,
                                        weight_sf_gemm=fc1_weight_sf_gemm,
                                        smem_weight_sf=sWeightSf,
                                        ab_producer=ab_producer,
                                        weight_sf_producer=weight_sf_producer,
                                        work_tile_info=work_tile_info,
                                        tile_n_idx=work_tile_info.tile_n_idx,
                                        output_scale_block_base=output_scale_block_base,
                                        k_tile_cnt=k_tile_cnt,
                                        tidx=tidx,
                                        tma_cta_coord=b_cta_coord,
                                        tma_cta_layout=b_cta_layout,
                                        mcast_mask=b_mcast_mask,
                                        _iket_active=_iket_tma_b_active,
                                    )
                                )
                            else:
                                ab_producer = self._tma_load_b_task_tile(
                                    tma_atom_weight,
                                    real_b,
                                    desc_ptr_b,
                                    sB,
                                    ab_producer,
                                    work_tile_info.tile_n_idx,
                                    k_tile_cnt,
                                    b_cta_coord,
                                    b_cta_layout,
                                    b_mcast_mask,
                                    _iket_tma_b_active,
                                )
                    else:
                        real_b, desc_ptr_b = ext.get_gmem_tensor(
                            "fc1_weight", tma_tensor_weight, work_tile_info,
                        )
                        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                            output_scale_block_base = (
                                work_tile_info.tile_n_idx
                                * cutlass.Int32(self.wgmma_warpgroup_count)
                            )
                            ab_producer, weight_sf_producer = (
                                self._tma_load_b_with_weight_sf_task_tile(
                                    tma_atom=tma_atom_weight,
                                    real_b=real_b,
                                    desc_ptr_b=desc_ptr_b,
                                    sB=sB,
                                    weight_sf_gemm=fc1_weight_sf_gemm,
                                    smem_weight_sf=sWeightSf,
                                    ab_producer=ab_producer,
                                    weight_sf_producer=weight_sf_producer,
                                    work_tile_info=work_tile_info,
                                    tile_n_idx=work_tile_info.tile_n_idx,
                                    output_scale_block_base=output_scale_block_base,
                                    k_tile_cnt=k_tile_cnt,
                                    tidx=tidx,
                                    tma_cta_coord=b_cta_coord,
                                    tma_cta_layout=b_cta_layout,
                                    mcast_mask=b_mcast_mask,
                                    _iket_active=_iket_tma_b_active,
                                )
                            )
                        else:
                            ab_producer = self._tma_load_b_task_tile(
                                tma_atom_weight,
                                real_b,
                                desc_ptr_b,
                                sB,
                                ab_producer,
                                work_tile_info.tile_n_idx,
                                k_tile_cnt,
                                b_cta_coord,
                                b_cta_layout,
                                b_mcast_mask,
                                _iket_tma_b_active,
                            )
                else:
                    # ── fc2 phase B-side: load fc2_weight (N=hidden), no counter wait ──
                    # fc2_weight is independent of fc1; counter wait is in TMA-A.
                    # Covers descriptor lookup and weight TMA issue. Blockwise
                    # mode additionally stages weight scales with cp.async.
                    if _iket_tma_b_active:
                        iket.range_push(self._iket_fc2_weight_load_range)
                    k_tile_cnt = k_tile_cnt_fc2
                    # fc2 B-side = fc2_weight (N=hidden). tile_n_idx is the
                    # CTA-level hidden block index; invariant across token blocks.
                    fc2_b_hidden_tile = work_tile_info.tile_n_idx
                    if cutlass.const_expr(self.tail_split_pairs):
                        if work_tile_info.is_tail_split:
                            # Tail-split pair: own weight tile, no multicast.
                            real_b, desc_ptr_b = ext.get_gmem_tensor(
                                "fc2_weight", tma_tensor_fc2_weight_single,
                                work_tile_info,
                            )
                            if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                                output_scale_block_base = (
                                    fc2_b_hidden_tile
                                    * cutlass.Int32(self.wgmma_warpgroup_count)
                                )
                                ab_producer, weight_sf_producer = (
                                    self._tma_load_b_with_weight_sf_task_tile(
                                        tma_atom=tma_atom_fc2_weight_single,
                                        real_b=real_b,
                                        desc_ptr_b=desc_ptr_b,
                                        sB=sB,
                                        weight_sf_gemm=fc2_weight_sf_gemm,
                                        smem_weight_sf=sWeightSf,
                                        ab_producer=ab_producer,
                                        weight_sf_producer=weight_sf_producer,
                                        work_tile_info=work_tile_info,
                                        tile_n_idx=fc2_b_hidden_tile,
                                        output_scale_block_base=output_scale_block_base,
                                        k_tile_cnt=k_tile_cnt,
                                        tidx=tidx,
                                        tma_cta_coord=b_single_cta_coord,
                                        tma_cta_layout=b_single_cta_layout,
                                        mcast_mask=b_single_mcast_mask,
                                        _iket_active=_iket_tma_b_active,
                                    )
                                )
                            else:
                                ab_producer = self._tma_load_b_task_tile(
                                    tma_atom_fc2_weight_single,
                                    real_b,
                                    desc_ptr_b,
                                    sB,
                                    ab_producer,
                                    fc2_b_hidden_tile,
                                    k_tile_cnt,
                                    b_single_cta_coord,
                                    b_single_cta_layout,
                                    b_single_mcast_mask,
                                    _iket_tma_b_active,
                                )
                        else:
                            real_b, desc_ptr_b = ext.get_gmem_tensor(
                                "fc2_weight", tma_tensor_fc2_weight, work_tile_info,
                            )
                            if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                                output_scale_block_base = (
                                    fc2_b_hidden_tile
                                    * cutlass.Int32(self.wgmma_warpgroup_count)
                                )
                                ab_producer, weight_sf_producer = (
                                    self._tma_load_b_with_weight_sf_task_tile(
                                        tma_atom=tma_atom_fc2_weight,
                                        real_b=real_b,
                                        desc_ptr_b=desc_ptr_b,
                                        sB=sB,
                                        weight_sf_gemm=fc2_weight_sf_gemm,
                                        smem_weight_sf=sWeightSf,
                                        ab_producer=ab_producer,
                                        weight_sf_producer=weight_sf_producer,
                                        work_tile_info=work_tile_info,
                                        tile_n_idx=fc2_b_hidden_tile,
                                        output_scale_block_base=output_scale_block_base,
                                        k_tile_cnt=k_tile_cnt,
                                        tidx=tidx,
                                        tma_cta_coord=b_cta_coord,
                                        tma_cta_layout=b_cta_layout,
                                        mcast_mask=b_mcast_mask,
                                        _iket_active=_iket_tma_b_active,
                                    )
                                )
                            else:
                                ab_producer = self._tma_load_b_task_tile(
                                    tma_atom_fc2_weight,
                                    real_b,
                                    desc_ptr_b,
                                    sB,
                                    ab_producer,
                                    fc2_b_hidden_tile,
                                    k_tile_cnt,
                                    b_cta_coord,
                                    b_cta_layout,
                                    b_mcast_mask,
                                    _iket_tma_b_active,
                                )
                    else:
                        real_b, desc_ptr_b = ext.get_gmem_tensor(
                            "fc2_weight", tma_tensor_fc2_weight, work_tile_info,
                        )
                        if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                            output_scale_block_base = (
                                fc2_b_hidden_tile
                                * cutlass.Int32(self.wgmma_warpgroup_count)
                            )
                            ab_producer, weight_sf_producer = (
                                self._tma_load_b_with_weight_sf_task_tile(
                                    tma_atom=tma_atom_fc2_weight,
                                    real_b=real_b,
                                    desc_ptr_b=desc_ptr_b,
                                    sB=sB,
                                    weight_sf_gemm=fc2_weight_sf_gemm,
                                    smem_weight_sf=sWeightSf,
                                    ab_producer=ab_producer,
                                    weight_sf_producer=weight_sf_producer,
                                    work_tile_info=work_tile_info,
                                    tile_n_idx=fc2_b_hidden_tile,
                                    output_scale_block_base=output_scale_block_base,
                                    k_tile_cnt=k_tile_cnt,
                                    tidx=tidx,
                                    tma_cta_coord=b_cta_coord,
                                    tma_cta_layout=b_cta_layout,
                                    mcast_mask=b_mcast_mask,
                                    _iket_active=_iket_tma_b_active,
                                )
                            )
                        else:
                            ab_producer = self._tma_load_b_task_tile(
                                tma_atom_fc2_weight,
                                real_b,
                                desc_ptr_b,
                                sB,
                                ab_producer,
                                fc2_b_hidden_tile,
                                k_tile_cnt,
                                b_cta_coord,
                                b_cta_layout,
                                b_mcast_mask,
                                _iket_tma_b_active,
                            )
                if _iket_tma_b_active:
                    iket.range_pop()
                    iket.range_push("nswap_tma_b_sched_consume")
                work_tile_info = sched_consumer.consume_work()
                if _iket_tma_b_active:
                    iket.range_pop()

            if cutlass.const_expr(self.fp8_scale_mode == "blockwise"):
                weight_sf_producer.tail()
            ab_producer.tail()

        # The old independent MMA-only role marker remains as the empty warp
        # immediately after the scheduler.

        # ── WG-private epilogue SMEM staging ──
        sC = smem.allocate_tensor(
            element_type=self.fc1_output_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )
        # Per-row amax exchange between the two epilogue WGs of a blockwise
        # FC1 scale block (one element when the block is WG-local).
        sFc1Amax = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=self.epilogue.fc1_amax_smem_layout,
            byte_alignment=16,
        )
        # FC2 reuses the same WG-private bytes: FP8 64x64 and BF16 64x32
        # are both 4 KiB per stage, so this adds no dynamic SMEM.
        sD = cute.make_tensor(
            cute.recast_ptr(
                sC.iterator,
                fc2_c_smem_layout_staged.inner,
                dtype=cutlass.BFloat16,
            ),
            fc2_c_smem_layout_staged.outer,
        )

        # ════════════════════════════════════════════════════════════════════
        # Epilogue warps (one/two WGMMA warpgroups for N=128/N=256).
        # ════════════════════════════════════════════════════════════════════
        #
        # Epilogue owns the full task-tile loop. Each warp-group handles one
        # N=128 slice and all warp-groups consume the same full-N AB stage.
        if warp_idx < cutlass.Int32(len(self.epilogue_warp_id)):
            if cutlass.const_expr(self.pingpong):
                n_half = 0
            else:
                n_half = epilogue_group_idx

            if cutlass.const_expr(
                self.enable_token_comm
                and (self.reallocate_folded_registers or not self.fold_producer_warps)
            ):
                cute.arch.setmaxregister_increase(self.epi_reg_cnt)

            (
                tCrA,
                tCrB,
                acc_shape,
                ab_consumer_state,
            ) = self.wgmma_warpgroup_init(
                tiled_mma=tiled_mma,
                sA=sA,
                sB=sB,
                n_half=n_half,
            )
            accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            if cutlass.const_expr(
                self.fp8_scale_mode == "blockwise"
                or self.fp8_accum_mode == "2xacc"
            ):
                accum_temp = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            else:
                accum_temp = accumulators
            # Emit one representative, warp-uniform WGMMA task range per
            # physical warpgroup. Every lane in local warp 0 participates.
            _iket_active = local_warp_idx == cutlass.Int32(0)

            # Build common kwargs shared by both epilogue flavours.
            _run_kwargs = dict(
                sched_consumer=sched_consumer,
                sched_ext=ext,
                smem_fc1_output_buffer=sC,
                smem_fc1_amax=sFc1Amax,
                tma_atom_fc1_output=tma_atom_fc1_output,
                smem_fc2_output_buffer=sD,
                tma_atom_fc2_output=tma_atom_fc2_output,
                gmem_fc1_output=tma_tensor_fc1_output,
                gmem_fc1_output_sf=fc1_output_sf_gemm,
                gmem_fc1_c=fc1_c_gemm,
                smem_activation_sf=sActivationSf,
                smem_weight_sf=sWeightSf,
                gmem_topk_scores=topk_scores,
                gmem_fc2_output=fc2_output_gemm,
                valid_hidden=cutlass.Int32(fc2_weight_gemm.shape[0]),
                gmem_fc1_done_counter=fc1_done_counter,
                local_warp_idx=local_warp_idx,
                tidx=tidx,
                fc1_activation_dequant_scale=fc1_activation_dequant_scale,
                fc1_weight_dequant_scale=fc1_weight_dequant_scale,
                fc2_activation_dequant_scale=fc2_activation_dequant_scale,
                fc2_weight_dequant_scale=fc2_weight_dequant_scale,
                norm_const=cutlass.Float32(1.0),
                tiled_mma=tiled_mma,
                tCrA=tCrA,
                tCrB=tCrB,
                accumulators=accumulators,
                accum_temp=accum_temp,
                run_wgmma_task_tile=self.run_wgmma_task_tile,
                ab_pipeline=ab_pipeline,
                weight_sf_pipeline=weight_sf_pipeline,
                ab_consumer_state=ab_consumer_state,
                k_tile_cnt_fc1=k_tile_cnt_fc1,
                k_tile_cnt_fc2=k_tile_cnt_fc2,
                _iket_active=_iket_active,
                n_half=n_half,
                warpgroup_idx=epilogue_group_idx,
                math_wg_order_barrier=math_wg_order_barrier,
                epi_wg_order_barrier=epi_wg_order_barrier,
            )
            if cutlass.const_expr(len(self._fp8_native_dual_tail_widths()) > 0):
                _run_kwargs.update(
                    sA=sA,
                    sB=sB,
                    run_dual_swapab_wgmma_task_tile=self.run_dual_swapab_wgmma_task_tile,
                )
            if cutlass.const_expr(self.fc1_store_offload):
                _run_kwargs.update(
                    fc1_offload_full_mbar_ptr=(
                        storage.fc1_offload_full_mbar_ptr.data_ptr()
                    ),
                    fc1_offload_empty_mbar_ptr=(
                        storage.fc1_offload_empty_mbar_ptr.data_ptr()
                    ),
                    fc1_offload_mbox=cute.make_tensor(
                        storage.fc1_offload_mbox.data_ptr(),
                        cute.make_layout(self.num_c_stage * 5),
                    ),
                )

            # MegaMoE: pass token_comm_args only when it is a real bundle (not
            # None).  Passing Python None explicitly to @cute.jit methods
            # triggers a CuteDSL codegen issue; const_expr dispatch avoids any
            # None-as-JIT-argument path.
            if cutlass.const_expr(token_comm_args is not None and not getattr(self, "local_epilogue", False)):
                self.epilogue.run(
                    **_run_kwargs, token_comm_args=token_comm_args
                )
            else:
                self.epilogue.run(**_run_kwargs)

            if cutlass.const_expr(self.enable_token_comm):
                cute.arch.fence_acq_rel_sys()
                self.token_comm_hook_epilogue_tail(
                    token_comm_args,
                    warp_idx=warp_idx,
                    lane_idx=cute.arch.lane_idx(),
                    tidx=tidx,
                )

        # ════════════════════════════════════════════════════════════════════
        # Empty-warp FC1 store server (offload experiment).
        # ════════════════════════════════════════════════════════════════════
        if cutlass.const_expr(self.fc1_store_offload):
            if warp_idx == self.epi_aux_warp_id:
                self.epilogue.fc1_store_offload_server(
                    sC=sC,
                    tma_atom_fc1_output=tma_atom_fc1_output,
                    gmem_fc1_output=tma_tensor_fc1_output,
                    fc1_offload_full_mbar_ptr=(
                        storage.fc1_offload_full_mbar_ptr.data_ptr()
                    ),
                    fc1_offload_empty_mbar_ptr=(
                        storage.fc1_offload_empty_mbar_ptr.data_ptr()
                    ),
                    fc1_offload_mbox=cute.make_tensor(
                        storage.fc1_offload_mbox.data_ptr(),
                        cute.make_layout(self.num_c_stage * 5),
                    ),
                    num_slots=self.num_c_stage,
                    num_wgs=self.epilogue_warpgroup_count,
                )

        # ════════════════════════════════════════════════════════════════════
        # Dispatch warps hook (dynamically follows the empty warp; Mega-only).
        # ════════════════════════════════════════════════════════════════════
        #
        # ``enable_token_comm=False`` means these warps do not exist, so the
        # guard is const_expr-eliminated in the standalone path.
        if cutlass.const_expr(self.enable_token_comm):
            if warp_idx >= self.dispatch_warp_id[0]:
                # Dispatch warps beyond token_comm.active_dispatch_warps fall
                # through both branches: they stay fully idle (reserved for
                # future work) and rejoin the CTA at the kernel-tail
                # rendezvous below.
                lane_idx_for_dispatch = cute.arch.lane_idx()
                active_dispatch_end: cutlass.Constexpr[int] = (
                    self.dispatch_warp_id[0]
                    + self.token_comm.active_dispatch_warps
                )
                if cutlass.const_expr(self.token_back_standalone):
                    if warp_idx < active_dispatch_end:
                        self.token_comm_hook_dispatch_warp_body(
                            token_comm_args,
                            token_comm_storage,
                            warp_idx=warp_idx,
                            lane_idx=lane_idx_for_dispatch,
                            tidx=tidx,
                        )
                    else:
                        if warp_idx >= self.token_back_warp_id[0]:
                            self.token_comm_hook_token_back_warp_body(
                                token_comm_args,
                                token_comm_storage,
                                warp_idx=warp_idx,
                                lane_idx=lane_idx_for_dispatch,
                                tidx=tidx,
                            )
                else:
                    if warp_idx < active_dispatch_end:
                        self.token_comm_hook_dispatch_warp_body(
                            token_comm_args,
                            token_comm_storage,
                            warp_idx=warp_idx,
                            lane_idx=lane_idx_for_dispatch,
                            tidx=tidx,
                        )

            # ════════════════════════════════════════════════════════════════════
            # Kernel tail hook (MegaMoE-only; lean base = no-op)
            # ════════════════════════════════════════════════════════════════════
            lane_idx = cute.arch.lane_idx()
            self.token_comm_hook_kernel_tail(
                token_comm_args,
                warp_idx=warp_idx,
                lane_idx=lane_idx,
                tidx=tidx,
            )
