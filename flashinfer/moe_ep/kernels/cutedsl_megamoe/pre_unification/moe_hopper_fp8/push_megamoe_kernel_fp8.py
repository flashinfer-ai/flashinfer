# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM90 Hopper FP8 blockwise Swap-AB MegaMoE kernel with Plan-A Push Dispatch.

Launches two kernels (plus optional standalone ``TopkReduce``) on the same
CUDA stream:

  1. ``HopperFp8PushTokenComm``: independent push comm kernel (exchange +
     helper + SF LL pushers + data bulk pushers + FP32 SF refine). Emits
     ``griddepcontrol.launch_dependents`` at entry so kernel 2 starts
     immediately under PDL.
  2. ``Sm90MegaMoESwapABFp8PushKernel`` (``use_pdl=True``): lean 12-warp
     Swap-AB blockwise FP8 FC1+FC2 kernel (no in-kernel dispatch warps),
     using ``load_balance_mode="atomic_counter"`` for dynamic work claiming
     (immune to PDL SM-residency deadlocks), direct epilogue combine back to
     source ranks, and a single-CTA ``HopperPushTail`` (no ``software_grid_sync``).
  3. ``TopkReduce`` (when ``fc2_in_kernel_topk_reduce=False``): runs right
     after kernel 2's cross-rank tail barrier guarantees all peer FC2 stores
     have landed.
"""

from typing import Any, List, Optional, Tuple, Type

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.base_dsl.dsl import extract_mlir_attributes
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64, extract_mlir_values, new_from_mlir_values

try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket
from ..comm.token_comm import CombineFormat
from ..common.host_utils import get_cutedsl_target_arch
from ..common.megamoe_constants import (
    Fp8E8M0SfVecSize,
    Fp8Fc2ActivationScaleK,
)
from .kernel_fp8_glu_fc12_swapab import (
    Sm90SwapABSwigluFp8Fc12Kernel,
)
from .push_tail import HopperPushTail
from .push_token_comm import HopperFp8PushTokenComm
from .sm90_tma_gather import (
    sm90_prefetch_l2_bulk,
    sm90_tma_load_1row,
)


@cute.struct
class _DualGatherMailboxStorage:
    """48-byte SMEM mailbox for dual-warp (TMA-B + epi_aux) FC1 1-row TMA gather.

    Layout of 12 Int32 words:
      [0]  cmd (0 = FC1 task, 1 = exit)
      [1]  pool_row_base
      [2]  valid_tokens
      [3]  slot_row_base
      [4..6]  stage slot 0: (stage_idx, mbar_addr_i32, col)
      [7..9]  stage slot 1: (stage_idx, mbar_addr_i32, col)
      [10..11] padding
    """

    mbox: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 12], 16]
from ..moe_nvfp4_swapab.megamoe_kernel import _RegionSpec, _round_up
from ..moe_nvfp4_swapab.moe_utils import spin_wait
from ..moe_nvfp4_swapab.topk_reduce import TopkReduce


_PUSH_ARGS_FIELDS = (
    "sizes_ready",
    "metadata_ready",
    "token_data_ready",
    "refine_ctas_done",
    "fc1_sf_ready",
    "expert_sizes",
    "compact_act_done",
    "gather_index",
    "dense_activation",
    "token_src_metadata",
    "combine_output",
    "peer_rank_ptr_mapper",
    "tail_done_counter",
    "tail_epoch",
    "call_sync",
    "tail_signal",
    "local_zero_prefix",
    "shared_zero_prefix",
    "total_ctas",
)


class PushTokenCommArgs:
    """Device-passable argument bundle shared between the push comm and FC12 main kernel."""

    def __init__(self, **kwargs: Any) -> None:
        for name in _PUSH_ARGS_FIELDS:
            setattr(self, name, kwargs[name])

    def __extract_mlir_values__(self) -> list:
        values: list = []
        for name in _PUSH_ARGS_FIELDS:
            values.extend(extract_mlir_values(getattr(self, name)))
        return values

    def __extract_mlir_attributes__(self) -> list:
        # Mirror __extract_mlir_values__ 1:1 so peer_rank_ptr_mapper retains its
        # llvm.byval / cute_nvgpu.grid_constant ABI attributes across launches.
        attrs: list = []
        for name in _PUSH_ARGS_FIELDS:
            attrs.extend(extract_mlir_attributes(getattr(self, name)))
        return attrs

    def __new_from_mlir_values__(self, values: list) -> "PushTokenCommArgs":
        rebuilt = {}
        cursor = 0
        for name in _PUSH_ARGS_FIELDS:
            orig = getattr(self, name)
            n = len(extract_mlir_values(orig))
            rebuilt[name] = new_from_mlir_values(orig, values[cursor : cursor + n])
            cursor += n
        return PushTokenCommArgs(**rebuilt)


class Sm90MegaMoESwapABFp8PushKernel(Sm90SwapABSwigluFp8Fc12Kernel):
    """Hopper SM90 FP8 blockwise Swap-AB MegaMoE with standalone push comm + PDL."""

    def __init__(
        self,
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        static_expert_shape: Tuple[int, int, int],
        *,
        world_size: int,
        local_rank: int,
        num_topk: int,
        max_tokens_per_rank: int,
        hidden: int,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        ab_dtype: Type[cutlass.Numeric] = cutlass.Float8E4M3FN,
        fp8_scale_mode: str = "blockwise",
        fp8_accum_mode: str = "1xacc",
        fc2_in_kernel_topk_reduce: bool = False,
        apply_topk_in_fc1: bool = True,
        epi_flag_batch: Tuple[int, int] = (2, 4),
        gate_up_clamp: Optional[float] = None,
        sf_pusher_cta_count: int = 1,
        data_pusher_cta_count: int = 4,
        compact_activation: bool = True,
        use_pdl: bool = True,
        pdl_first: bool = False,
        adaptive_grouping: bool = False,
        load_balance_mode: str = "static",
        use_dual_warp_gather_b: bool = False,
        l2_prefetch_bytes_per_cta: int = 0,
        split_reduce_tail: bool = False,
        **base_kwargs,
    ) -> None:
        from ..hopper.workload import validate_hopper_dispatch_mode
        validate_hopper_dispatch_mode(
            "push", generate_c=base_kwargs.pop("generate_c", False),
            deterministic=base_kwargs.pop("deterministic", False),
        )
        if hidden != static_expert_shape[2]:
            raise ValueError(
                f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]})"
            )
        if fc2_in_kernel_topk_reduce and not apply_topk_in_fc1:
            raise ValueError(
                "fc2_in_kernel_topk_reduce requires apply_topk_in_fc1=True"
            )
        if fp8_scale_mode not in ("blockwise", "per_tensor", "mxfp4_hybrid"):
            raise ValueError(f"Unsupported fp8_scale_mode: {fp8_scale_mode!r}")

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
            force_static_sched=True,
            acc_dtype=acc_dtype,
            ab_dtype=ab_dtype,
            sf_vec_size=Fp8E8M0SfVecSize,
            fp8_scale_mode=fp8_scale_mode,
            fp8_accum_mode=fp8_accum_mode,
            pingpong=False,
            scenario="2Dx3D",
            fc2_in_kernel_topk_reduce=fc2_in_kernel_topk_reduce,
            apply_topk_in_fc1=apply_topk_in_fc1,
            token_back_by_dispatch=False,
            fc1_store_offload=False,
            fc1_early_done_publish=True,
            epi_flag_batch=epi_flag_batch,
            gate_up_clamp=gate_up_clamp,
            generate_c=False,
            **base_kwargs,
        )

        token_tile = self.mma_tiler_mnk[1]
        if token_padding_block % token_tile != 0:
            raise ValueError("Swap-AB token_padding_block must be a multiple of token tile N.")
        if self.fp8_scale_mode in ("blockwise", "mxfp4_hybrid") and sf_padding_block % token_tile != 0:
            raise ValueError("Swap-AB sf_padding_block must be a multiple of token tile N.")

        # Enable token-comm hooks & epilogue peer combine, keeping the lean
        # CTA with no in-kernel dispatch warps. For 2 math WGs (384 threads),
        # reallocate 2x224 epi + 1x48 producer to match Pull's fit_epi_registers()
        # and enable the overlapped WGMMA + FP32 promotion mainloop; 1 math WG
        # (256 threads) already receives the architectural 256-reg maximum.
        self.enable_token_comm = True
        self.has_in_kernel_dispatch_warps = False
        self.fold_producer_warps = True
        self.has_activation_sf = self.fp8_scale_mode in ("blockwise", "mxfp4_hybrid")
        if len(self.epilogue_warp_id) > 4:
            self.reallocate_folded_registers = True
            self.epi_reg_cnt = 224
            self.dispatch_reg_cnt = 48
        else:
            self.reallocate_folded_registers = False
            self.epi_reg_cnt = 256
            self.dispatch_reg_cnt = 48
        self.use_pdl = bool(use_pdl)
        self.compact_activation = bool(compact_activation)
        self.use_fc1_b_row_gather = not self.compact_activation
        rows_per_cta_b = self.token_tile_size // self.cluster_shape_mn[0]
        self.use_dual_warp_gather_b = (
            bool(use_dual_warp_gather_b)
            and self.use_fc1_b_row_gather
            and self.mma_tiler[2] == 128
            and rows_per_cta_b >= 4
            and (rows_per_cta_b % 2 == 0)
        )
        self.l2_prefetch_bytes_per_cta = int(l2_prefetch_bytes_per_cta)
        self.receiver_repairs = False
        self.rank_dedup = False
        self.dedup_combine = False
        self._split_reduce_tail = (
            bool(split_reduce_tail) and not bool(fc2_in_kernel_topk_reduce)
        )

        self.world_size = int(world_size)
        self.local_rank = int(local_rank)
        self.num_topk = int(num_topk)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.hidden = int(hidden)
        self.hidden_bytes = self.hidden
        self.fc2_in_kernel_topk_reduce = bool(fc2_in_kernel_topk_reduce)
        self.combine_format = CombineFormat.parse("bf16")

        self.num_experts_per_rank = int(static_expert_shape[0])
        self.intermediate_gateup = int(static_expert_shape[1])
        self.intermediate_downproj = self.intermediate_gateup // 2
        self.num_total_experts = self.world_size * self.num_experts_per_rank

        fc2_act_scale_k = getattr(self, "fc2_activation_scale_k", Fp8Fc2ActivationScaleK)
        logical_fc2_sf_cols = self.intermediate_downproj // fc2_act_scale_k
        self.fc2_activation_sf_storage_cols = _round_up(logical_fc2_sf_cols, 4)

        # Compute pool sizes identically to HopperFp8PushTokenComm so extra
        # main-kernel workspace regions align cleanly.
        max_recv = self.world_size * self.max_tokens_per_rank
        max_per_token = min(self.num_topk, self.num_experts_per_rank)
        raw_data = (
            max_recv * max_per_token
            + self.num_experts_per_rank * (self.token_padding_block - 1)
        )
        pool_token_capacity = _round_up(raw_data, self.token_padding_block)
        fc1_done_slots = (
            (pool_token_capacity + self.token_tile_size - 1) // self.token_tile_size
            + self.num_experts_per_rank
        )

        extra_local_tail_reset = [
            _RegionSpec("fc1_done_counter", cutlass.Int32, (fc1_done_slots,), 16),
        ]
        if self.load_balance_mode == "atomic_counter":
            extra_local_tail_reset.append(
                _RegionSpec("load_balance_counter", cutlass.Int32, (1,), 16)
            )
        extra_local_data = [
            _RegionSpec(
                "fc1_output",
                self.ab_dtype,
                (pool_token_capacity, self.intermediate_downproj),
                128,
            ),
            _RegionSpec(
                "fc1_output_sf",
                cutlass.Float32,
                (pool_token_capacity, self.fc2_activation_sf_storage_cols),
                128,
            ),
        ]
        extra_shared_data: List[_RegionSpec] = []
        if not self.fc2_in_kernel_topk_reduce:
            extra_shared_data.append(
                _RegionSpec(
                    "unreduced_expert_output",
                    self.combine_format.act_dtype,
                    (self.max_tokens_per_rank, self.num_topk, self.hidden),
                    128,
                )
            )

        self.push_comm = HopperFp8PushTokenComm(
            world_size=self.world_size,
            num_experts_per_rank=self.num_experts_per_rank,
            num_topk=self.num_topk,
            max_tokens_per_rank=self.max_tokens_per_rank,
            hidden=self.hidden,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            apply_topk_in_fc1=self.apply_topk_in_fc1,
            sf_pusher_cta_count=sf_pusher_cta_count if self.has_activation_sf else 0,
            data_pusher_cta_count=data_pusher_cta_count,
            compact_activation=self.compact_activation,
            pdl_first=pdl_first,
            elem_bytes=1,
            has_activation_sf=self.has_activation_sf,
            sf_cols_override=4 if self.fp8_scale_mode == "mxfp4_hybrid" else None,
            extra_local_tail_reset_specs=extra_local_tail_reset,
            extra_local_data_specs=extra_local_data,
            extra_shared_data_specs=extra_shared_data,
        )
        self._tail = HopperPushTail(world_size=self.world_size)
        self._local_region_specs = self.push_comm._local_region_specs
        self._shared_region_specs = self.push_comm._shared_region_specs
        self._local_offsets = self.push_comm._local_offsets
        self._shared_offsets = self.push_comm._shared_offsets
        self._local_region_by_name = self.push_comm._local_region_by_name
        self._shared_region_by_name = self.push_comm._shared_region_by_name
        self.pool_token_capacity = self.push_comm.pool_token_capacity
        self.pool_sf_capacity = self.push_comm.pool_sf_capacity
        self.sf_uint32_per_token = self.push_comm.sf_uint32_per_token

    def _smem_misc_budget_bytes(self) -> int:
        return super()._smem_misc_budget_bytes() + (
            64 if self.use_dual_warp_gather_b else 0
        )

    def get_workspace_sizes(self) -> Tuple[int, int]:
        return self.push_comm.get_workspace_sizes()

    def region_view(self, name: str, *, shared: bool = False):
        return self.push_comm.region_view(name, shared=shared)

    def _view_shared(self, base, name: str):
        return self.push_comm._view_shared(base, name)

    # ------------------------------------------------------------------
    # __call__: Launch comm kernel -> PDL main kernel -> optional TopkReduce
    # ------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        fc1_weight: cute.Tensor,
        fc1_weight_sf: cute.Tensor,
        fc1_activation_dequant_scale: cute.Tensor,
        fc1_weight_dequant_scale: cute.Tensor,
        fc2_weight: cute.Tensor,
        fc2_weight_sf: cute.Tensor,
        fc2_activation_dequant_scale: cute.Tensor,
        fc2_weight_dequant_scale: cute.Tensor,
        fc1_c: Optional[cute.Tensor],
        output_activation: cute.Tensor,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        max_active_clusters: cutlass.Constexpr,
        stream,
    ) -> None:
        # 1) Launch standalone push communication kernel.
        self.push_comm(
            activation,
            activation_sf,
            topk_idx,
            topk_weights,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host,
            stream,
        )

        # 2) Build workspace views for the PDL-dependent FC1+FC2 main kernel.
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_obj()
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        total_ctas = Int32(max_active_clusters * cluster_size)

        expert_token_sizes = self.push_comm._view_local(local_workspace, "expert_sizes")
        l1_sf_buffer = self.push_comm._view_local(local_workspace, "l1_sf_buffer")
        l1_topk_weights_buffer = self.push_comm._view_local(
            local_workspace, "l1_topk_weights_buffer"
        )
        fc1_output = self.push_comm._view_local(local_workspace, "fc1_output")
        fc1_output_sf = self.push_comm._view_local(local_workspace, "fc1_output_sf")
        fc1_done_counter = self.push_comm._view_local(local_workspace, "fc1_done_counter")
        load_balance_counter = None
        if cutlass.const_expr(self.load_balance_mode == "atomic_counter"):
            load_balance_counter = self.push_comm._view_local(
                local_workspace, "load_balance_counter"
            )

        # Stage 2 uses compacted l1_token_buffer; Stage 3 uses dense_activation + gather_index.
        if cutlass.const_expr(self.compact_activation):
            fc1_act_input = self.push_comm._make_typed_view(
                local_workspace,
                self.push_comm._local_offsets["l1_token_buffer"],
                self.ab_dtype,
                (self.pool_token_capacity, self.hidden),
                (self.hidden, 1),
                128,
            )
        else:
            fc1_act_input = self.push_comm._make_typed_view(
                shared_workspace,
                self.push_comm._shared_offsets["dense_activation"],
                self.ab_dtype,
                (2 * self.world_size * self.max_tokens_per_rank, self.hidden),
                (self.hidden, 1),
                128,
            )

        # Metadata view formatted as (pool_token_capacity, 8) Uint8 for epilogue_fp8_swapab.
        token_src_metadata_u8 = self.push_comm._make_typed_view(
            local_workspace,
            self.push_comm._local_offsets["token_src_metadata"],
            cutlass.Uint8,
            (self.pool_token_capacity, 8),
            (8, 1),
            16,
        )

        if cutlass.const_expr(self.fc2_in_kernel_topk_reduce):
            combine_target = cute.make_tensor(
                output_activation.iterator,
                cute.make_layout(
                    (self.max_tokens_per_rank, 1, self.hidden),
                    stride=(self.hidden, self.hidden, 1),
                ),
            )
        else:
            combine_target = self.push_comm._view_shared(
                shared_workspace, "unreduced_expert_output"
            )

        local_zero_prefix = self.push_comm._make_typed_view(
            local_workspace,
            0,
            cutlass.Int32,
            (self.push_comm.local_zero_i32_count,),
            (1,),
            16,
        )
        shared_zero_prefix = self.push_comm._make_typed_view(
            shared_workspace,
            0,
            cutlass.Int32,
            (self.push_comm.shared_zero_i32_count,),
            (1,),
            16,
        )

        push_args = PushTokenCommArgs(
            sizes_ready=self.push_comm._view_local(local_workspace, "sizes_ready"),
            metadata_ready=self.push_comm._view_local(
                local_workspace, "metadata_ready"
            ),
            token_data_ready=self.push_comm._view_shared(
                shared_workspace, "token_data_ready"
            ),
            refine_ctas_done=self.push_comm._view_local(
                local_workspace, "refine_ctas_done"
            ),
            fc1_sf_ready=self.push_comm._view_local(local_workspace, "fc1_sf_ready"),
            expert_sizes=expert_token_sizes,
            compact_act_done=self.push_comm._view_local(
                local_workspace, "compact_act_done"
            ),
            gather_index=self.push_comm._view_local(local_workspace, "gather_index"),
            dense_activation=self.push_comm._view_shared(
                shared_workspace, "dense_activation"
            ),
            token_src_metadata=token_src_metadata_u8,
            combine_output=combine_target,
            peer_rank_ptr_mapper=peer_rank_ptr_mapper,
            tail_done_counter=self.push_comm._view_local(
                local_workspace, "tail_done_counter"
            ),
            tail_epoch=self.push_comm._view_local(local_workspace, "tail_epoch"),
            call_sync=self.push_comm._view_local(local_workspace, "call_sync"),
            tail_signal=self.push_comm._view_shared(shared_workspace, "tail_signal"),
            local_zero_prefix=local_zero_prefix,
            shared_zero_prefix=shared_zero_prefix,
            total_ctas=total_ctas,
        )

        Sm90SwapABSwigluFp8Fc12Kernel.__call__(
            self,
            activation=fc1_act_input,
            fc1_weight=fc1_weight,
            activation_sf=l1_sf_buffer,
            fc1_weight_sf=fc1_weight_sf,
            fc1_activation_dequant_scale=fc1_activation_dequant_scale,
            fc1_weight_dequant_scale=fc1_weight_dequant_scale,
            fc1_output=fc1_output,
            fc1_output_sf=fc1_output_sf,
            fc2_weight=fc2_weight,
            fc2_weight_sf=fc2_weight_sf,
            fc2_activation_dequant_scale=fc2_activation_dequant_scale,
            fc2_weight_dequant_scale=fc2_weight_dequant_scale,
            fc2_output=combine_target,
            topk_scores=l1_topk_weights_buffer,
            fc1_done_counter=fc1_done_counter,
            offs=None,
            max_active_clusters=max_active_clusters,
            stream=stream,
            load_balance_counter=load_balance_counter,
            expert_token_sizes=expert_token_sizes,
            token_comm_args=push_args,
            fc1_c=fc1_c,
        )

        # 3) Standalone TopkReduce when not reducing in-kernel or split.
        if cutlass.const_expr(
            not self.fc2_in_kernel_topk_reduce
            and not getattr(self, "_split_reduce_tail", False)
        ):
            score = (
                topk_weights if cutlass.const_expr(not self.apply_topk_in_fc1) else None
            )
            TopkReduce(
                self.hidden,
                self.num_topk,
                self.combine_format,
                sm_arch=get_cutedsl_target_arch(),
                sum_order=(
                    "four_chain"
                    if self.apply_topk_in_fc1 and self.num_topk <= 32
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

    # ------------------------------------------------------------------
    # Stage 3: row-wise 2D TMA gather for FC1 activation B + compacted SF TMA
    # ------------------------------------------------------------------

    @cute.jit
    def _tma_load_b_gather_with_activation_sf_task_tile(
        self,
        tma_atom_fc1_activation,
        sB: cute.Tensor,
        tma_atom_activation_sf,
        tma_tensor_activation_sf: cute.Tensor,
        sActivationSf: cute.Tensor,
        ab_producer,
        work_tile_info,
        token_tile_idx,
        k_tile_cnt,
        k_tiles_per_scale_group: cutlass.Constexpr,
        b_cta_coord,
        b_mcast_mask,
        sf_tma_cta_coord,
        sf_tma_cta_layout,
        sf_mcast_mask,
        token_comm_args,
        token_comm_storage=None,
        dual_parity: Int32 = Int32(0),
    ):
        if cutlass.const_expr(self.has_activation_sf):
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
            tBgActivationSf_slice = tBgActivationSf[(None, token_tile_idx, None, 0)]

        rows_for_cta = self.token_tile_size // self.num_mcast_ctas_b
        own_rows = (rows_for_cta // 2) if self.use_dual_warp_gather_b else rows_for_cta
        cta_row_offset = b_cta_coord * Int32(rows_for_cta)
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        pool_row_base = (
            work_tile_info.cumulative_data_physical_row
            + work_tile_info.tile_n_idx * Int32(self.token_tile_size)
        )
        epoch = cute.arch.load(
            token_comm_args.tail_epoch.iterator, Int32, sem="relaxed", scope="gpu"
        )
        slot_row_base = (epoch & Int32(1)) * Int32(
            self.world_size * self.max_tokens_per_rank
        )

        if cutlass.const_expr(self.use_dual_warp_gather_b):
            mbox = cute.make_tensor(
                token_comm_storage.mbox.data_ptr(), cute.make_layout((12,))
            )
            if cute.arch.lane_idx() == Int32(0):
                mbox[0] = Int32(0)
                mbox[1] = pool_row_base
                mbox[2] = valid_tokens
                mbox[3] = slot_row_base
            pipeline.NamedBarrier(barrier_id=9, num_threads=64).arrive_and_wait()

        # Distinct negative OOB row IDs per (CTA, row) so padding rows do not
        # contend on a single TMA OOB address (matching Blackwell/Rubin genphase).
        cta_x, _, cta_z = cute.arch.block_idx()
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        linear_cta_idx = cta_z * Int32(cluster_size) + cta_x
        pad_id_base = Int32(1) + linear_cta_idx * Int32(64)

        # Load this warp's dense row IDs once per task (reused across all K-tiles).
        row_ids = cute.make_rmem_tensor((own_rows,), Int32)
        for r in cutlass.range_constexpr(own_rows):
            local_r = cta_row_offset + Int32(r)
            if local_r < valid_tokens:
                row_ids[r] = (
                    slot_row_base
                    + token_comm_args.gather_index[pool_row_base + local_r]
                )
            else:
                row_ids[r] = Int32(0) - (pad_id_base + local_r)

        sB_base_i32 = Int32(sB.iterator.toint())
        atom_bytes = 128
        k_atoms = self.mma_tiler[2] // atom_bytes
        k_block_bytes = self.token_tile_size * atom_bytes
        stage_bytes = k_atoms * k_block_bytes
        row_bytes = self.mma_tiler[2]
        parity = dual_parity

        ab_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            iket.range_push("ptmab.acq_stage")
            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            iket.range_pop()
            peek_ab_empty_status = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()

            iket.range_push("ptmab.issue_1row")
            col = handle.count * Int32(row_bytes)
            if cutlass.const_expr(self.use_dual_warp_gather_b):
                mbox = cute.make_tensor(
                    token_comm_storage.mbox.data_ptr(), cute.make_layout((12,))
                )
                slot_off = Int32(4) + parity * Int32(3)
                if cute.arch.lane_idx() == Int32(0):
                    mbox[slot_off] = handle.index
                    mbox[slot_off + Int32(1)] = Int32(handle.barrier.toint())
                    mbox[slot_off + Int32(2)] = col
                pipeline.NamedBarrier(barrier_id=10, num_threads=64).arrive_and_wait()
                parity = parity ^ Int32(1)

            stage_dst_base = (
                sB_base_i32
                + handle.index * Int32(stage_bytes)
                + cta_row_offset * Int32(atom_bytes)
            )
            with cute.arch.elect_one():
                for ka in cutlass.range_constexpr(k_atoms):
                    ka_dst_base = stage_dst_base + Int32(ka * k_block_bytes)
                    ka_col = col + Int32(ka * atom_bytes)
                    for r in cutlass.range_constexpr(own_rows):
                        if cutlass.const_expr(self.is_b_mcast):
                            sm90_tma_load_1row(
                                tma_atom_fc1_activation,
                                ka_dst_base + Int32(r * atom_bytes),
                                handle.barrier,
                                ka_col,
                                row_ids[r],
                                mcast_mask=b_mcast_mask,
                                cache_hint=0x14F0000000000000,
                            )
                        else:
                            sm90_tma_load_1row(
                                tma_atom_fc1_activation,
                                ka_dst_base + Int32(r * atom_bytes),
                                handle.barrier,
                                ka_col,
                                row_ids[r],
                                mcast_mask=None,
                                cache_hint=0x14F0000000000000,
                            )

            if cutlass.const_expr(self.has_activation_sf):
                scale_group_tile = (
                    Int32(0)
                    if cutlass.const_expr(self.fp8_scale_mode == "mxfp4_hybrid")
                    else handle.count // Int32(k_tiles_per_scale_group)
                )
                cute.copy(
                    tma_atom_activation_sf,
                    tBgActivationSf_slice[(None, scale_group_tile)],
                    tBsActivationSf[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                    mcast_mask=sf_mcast_mask,
                )
            iket.range_pop()
        return ab_producer, parity

    @cute.jit
    def _tma_b_dual_gather_shutdown(self, token_comm_storage) -> None:
        mbox = cute.make_tensor(
            token_comm_storage.mbox.data_ptr(), cute.make_layout((12,))
        )
        if cute.arch.lane_idx() == Int32(0):
            mbox[0] = Int32(1)
        pipeline.NamedBarrier(barrier_id=9, num_threads=64).arrive_and_wait()

    @cute.jit
    def _epi_aux_dual_gather_and_prefetch_body(
        self,
        *,
        tma_atom_fc1_activation,
        sB: cute.Tensor,
        fc1_weight_gemm: cute.Tensor,
        k_tile_cnt_fc1,
        b_cta_coord,
        b_mcast_mask,
        token_comm_args,
        token_comm_storage,
    ) -> None:
        """Concurrent second Gather-B warp + PDL-entry L2 weight prefetch."""
        lane = cute.arch.lane_idx()
        cta_x, _, cta_z = cute.arch.block_idx()
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        linear_cta_idx = cta_z * Int32(cluster_size) + cta_x

        # Optional PDL-entry fire-and-forget L2 weight warmup (runs while comm
        # is still transferring activations over NVLink).
        if cutlass.const_expr(self.l2_prefetch_bytes_per_cta > 0):
            iket.range_push("paux.l2_prefetch")
            total_w_bytes = (
                self.num_experts_per_rank
                * self.intermediate_gateup
                * self.hidden
            )
            span_bytes = self.l2_prefetch_bytes_per_cta
            chunk_bytes = 16384
            chunk_cnt = (span_bytes + chunk_bytes - 1) // chunk_bytes
            base_off = (Int64(linear_cta_idx) * Int64(span_bytes)) % Int64(
                total_w_bytes
            )
            w_base = fc1_weight_gemm.iterator.toint()
            rounds = (chunk_cnt + 31) // 32
            for pr in cutlass.range_constexpr(rounds):
                c = Int32(pr * 32) + lane
                if c < Int32(chunk_cnt):
                    off = base_off + Int64(c) * Int64(chunk_bytes)
                    if off + Int64(chunk_bytes) <= Int64(total_w_bytes):
                        sm90_prefetch_l2_bulk(w_base + off, Int32(chunk_bytes))
            iket.range_pop()

        mbox = cute.make_tensor(
            token_comm_storage.mbox.data_ptr(), cute.make_layout((12,))
        )
        rows_for_cta = self.token_tile_size // self.num_mcast_ctas_b
        half_rows = rows_for_cta // 2
        cta_row_offset = b_cta_coord * Int32(rows_for_cta) + Int32(half_rows)
        pad_id_base = Int32(1) + linear_cta_idx * Int32(64)
        sB_base_i32 = Int32(sB.iterator.toint())
        stage_bytes = self.token_tile_size * self.mma_tiler[2]
        row_bytes = self.mma_tiler[2]
        parity = Int32(0)

        keep_going = cutlass.Boolean(True)
        while keep_going:
            pipeline.NamedBarrier(barrier_id=9, num_threads=64).arrive_and_wait()
            cmd = mbox[0]
            if cmd != Int32(0):
                keep_going = cutlass.Boolean(False)
            else:
                pool_row_base = mbox[1]
                valid_tokens = mbox[2]
                slot_row_base = mbox[3]

                row_ids = cute.make_rmem_tensor((half_rows,), Int32)
                for r in cutlass.range_constexpr(half_rows):
                    local_r = cta_row_offset + Int32(r)
                    if local_r < valid_tokens:
                        row_ids[r] = (
                            slot_row_base
                            + token_comm_args.gather_index[pool_row_base + local_r]
                        )
                    else:
                        row_ids[r] = Int32(0) - (pad_id_base + local_r)

                for k_tile in cutlass.range(0, k_tile_cnt_fc1, 1, unroll=1):
                    pipeline.NamedBarrier(
                        barrier_id=10, num_threads=64
                    ).arrive_and_wait()
                    slot_off = Int32(4) + parity * Int32(3)
                    stage_idx = mbox[slot_off]
                    mbar_addr_i32 = mbox[slot_off + Int32(1)]
                    col = mbox[slot_off + Int32(2)]
                    parity = parity ^ Int32(1)

                    mbar_ptr = cute.make_ptr(
                        Int64, mbar_addr_i32, AddressSpace.smem, assumed_align=8
                    )
                    stage_dst_base = (
                        sB_base_i32
                        + stage_idx * Int32(stage_bytes)
                        + cta_row_offset * Int32(row_bytes)
                    )
                    with cute.arch.elect_one():
                        for r in cutlass.range_constexpr(half_rows):
                            if cutlass.const_expr(self.is_b_mcast):
                                sm90_tma_load_1row(
                                    tma_atom_fc1_activation,
                                    stage_dst_base + Int32(r * row_bytes),
                                    mbar_ptr,
                                    col,
                                    row_ids[r],
                                    mcast_mask=b_mcast_mask,
                                    cache_hint=0x14F0000000000000,
                                )
                            else:
                                sm90_tma_load_1row(
                                    tma_atom_fc1_activation,
                                    stage_dst_base + Int32(r * row_bytes),
                                    mbar_ptr,
                                    col,
                                    row_ids[r],
                                    mcast_mask=None,
                                    cache_hint=0x14F0000000000000,
                                )

    # ------------------------------------------------------------------
    # Token-comm hooks consumed by Sm90SwapABSwigluFp8Fc12Kernel
    # ------------------------------------------------------------------

    def token_comm_extra_smem_storage_class(self):
        return _DualGatherMailboxStorage if self.use_dual_warp_gather_b else None

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        return None

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args) -> None:
        iket.range_push("push_sched.wait_sizes")
        if cute.arch.lane_idx() == Int32(0):
            spin_wait(
                token_comm_args.sizes_ready.iterator,
                lambda v: v == Int32(1),
                scope="gpu",
                fail_sleep_cycles=16,
            )
            cute.arch.load(
                token_comm_args.sizes_ready.iterator,
                Int32,
                sem="acquire",
                scope="gpu",
            )
        cute.arch.sync_warp()
        iket.range_pop()

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin_cached(
        self,
        token_comm_args,
        work_tile_info,
        data_ready_seen: cutlass.Boolean,
        all_sf_ready_seen: cutlass.Boolean,
        last_ready_expert: Int32,
    ):
        """One-shot rank data wait + cached SF/metadata wait to eliminate per-tile fences."""
        lane = cute.arch.lane_idx()
        new_data_seen = data_ready_seen
        new_all_sf_seen = all_sf_ready_seen
        new_last_expert = last_ready_expert
        refine_cta_target = Int32(self.push_comm.refine_cta_count)

        if cutlass.const_expr(self.compact_activation):
            if not data_ready_seen:
                iket.range_push("push_tmab.wait_compact")
                if lane == Int32(0):
                    spin_wait(
                        token_comm_args.compact_act_done.iterator,
                        lambda v: v == refine_cta_target,
                        scope="gpu",
                        fail_sleep_cycles=16,
                    )
                    cute.arch.load(
                        token_comm_args.compact_act_done.iterator,
                        Int32,
                        sem="acquire",
                        scope="gpu",
                    )
                    cute.arch.fence_proxy("async.global")
                cute.arch.sync_warp()
                iket.range_pop()
                new_data_seen = cutlass.Boolean(True)
                new_all_sf_seen = cutlass.Boolean(True)
        else:
            if not data_ready_seen:
                iket.range_push("push_tmab.wait_data")
                if lane == Int32(0):
                    spin_wait(
                        token_comm_args.token_data_ready.iterator,
                        lambda v: v == Int32(self.world_size),
                        scope="sys",
                        fail_sleep_cycles=16,
                    )
                    cute.arch.load(
                        token_comm_args.token_data_ready.iterator,
                        Int32,
                        sem="acquire",
                        scope="sys",
                    )
                    if cutlass.const_expr(not self.has_activation_sf):
                        spin_wait(
                            token_comm_args.metadata_ready.iterator,
                            lambda v: v == Int32(self.world_size),
                            scope="gpu",
                            fail_sleep_cycles=16,
                        )
                        cute.arch.load(
                            token_comm_args.metadata_ready.iterator,
                            Int32,
                            sem="acquire",
                            scope="gpu",
                        )
                    cute.arch.fence_proxy("async.global")
                cute.arch.sync_warp()
                iket.range_pop()
                new_data_seen = cutlass.Boolean(True)
                if cutlass.const_expr(not self.has_activation_sf):
                    new_all_sf_seen = cutlass.Boolean(True)

            if not all_sf_ready_seen:
                done_all_i32 = Int32(0)
                if lane == Int32(0):
                    done_ctas = cute.arch.load(
                        token_comm_args.refine_ctas_done.iterator,
                        Int32,
                        sem="acquire",
                        scope="gpu",
                    )
                    if done_ctas == refine_cta_target:
                        cute.arch.fence_proxy("async.global")
                        done_all_i32 = Int32(1)
                done_all_i32 = cute.arch.shuffle_sync(done_all_i32, offset=0)
                if done_all_i32 != Int32(0):
                    new_all_sf_seen = cutlass.Boolean(True)
                else:
                    e = work_tile_info.expert_idx
                    if e != last_ready_expert:
                        iket.range_push("push_tmab.wait_sf")
                        if lane == Int32(0):
                            block_rows = self.push_comm.REFINE_BLOCK_ROWS
                            exp_blocks = (
                                token_comm_args.expert_sizes[e]
                                + Int32(block_rows - 1)
                            ) // Int32(block_rows)
                            sf_ready_ptr = token_comm_args.fc1_sf_ready.iterator + e
                            spin_wait(
                                sf_ready_ptr,
                                lambda v: v == exp_blocks,
                                scope="gpu",
                                fail_sleep_cycles=16,
                            )
                            cute.arch.load(
                                sf_ready_ptr, Int32, sem="acquire", scope="gpu"
                            )
                            cute.arch.fence_proxy("async.global")
                        cute.arch.sync_warp()
                        iket.range_pop()
                        new_last_expert = e

        return new_data_seen, new_all_sf_seen, new_last_expert

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(
        self, token_comm_args, work_tile_info
    ) -> None:
        if cute.arch.lane_idx() == Int32(0):
            if cutlass.const_expr(self.compact_activation):
                target = Int32(1 + self.push_comm.pusher_cta_count)
                spin_wait(
                    token_comm_args.compact_act_done.iterator,
                    lambda v: v == target,
                    scope="gpu",
                    fail_sleep_cycles=16,
                )
                cute.arch.load(
                    token_comm_args.compact_act_done.iterator,
                    Int32,
                    sem="acquire",
                    scope="gpu",
                )
            else:
                spin_wait(
                    token_comm_args.token_data_ready.iterator,
                    lambda v: v == Int32(self.world_size),
                    scope="sys",
                    fail_sleep_cycles=16,
                )
                cute.arch.load(
                    token_comm_args.token_data_ready.iterator,
                    Int32,
                    sem="acquire",
                    scope="sys",
                )
                e = work_tile_info.expert_idx
                # Compute expected refine blocks directly from ``expert_sizes[e]``,
                # which was already released by ``sizes_ready == 1`` (before
                # ``refine_block_prefix`` is even written). Since scheduled experts
                # always have >= 1 token, ``exp_blocks >= 1`` is guaranteed so
                # ``fc1_sf_ready[e]`` (zeroed by tail) can never spuriously pass.
                block_rows = self.push_comm.REFINE_BLOCK_ROWS
                exp_blocks = (
                    token_comm_args.expert_sizes[e] + Int32(block_rows - 1)
                ) // Int32(block_rows)
                sf_ready_ptr = token_comm_args.fc1_sf_ready.iterator + e
                spin_wait(
                    sf_ready_ptr,
                    lambda v: v == exp_blocks,
                    scope="gpu",
                    fail_sleep_cycles=16,
                )
                cute.arch.load(sf_ready_ptr, Int32, sem="acquire", scope="gpu")
            # Make ordinary global stores from comm kernel visible to TMA proxy.
            cute.arch.fence_proxy("async.global")
        cute.arch.sync_warp()

    @cute.jit
    def token_comm_hook_kernel_tail(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ) -> None:
        # Ensure all epilogue FC2 stores and producer warps of this CTA finished.
        cute.arch.sync_threads()

        # Only warp 0 participates in tail arrival & single-CTA reset/barrier.
        if warp_idx == Int32(0):
            iket.range_push("push_tail.arrive")
            is_last_i32 = Int32(0)
            if lane_idx == Int32(0):
                if self._tail.arrive(
                    token_comm_args.tail_done_counter, token_comm_args.total_ctas
                ):
                    is_last_i32 = Int32(1)
            is_last_i32 = cute.arch.shuffle_sync(is_last_i32, offset=0)
            iket.range_pop()
            if is_last_i32 != Int32(0):
                iket.range_push("push_tail.wait_comm")
                epoch = Int32(0)
                if lane_idx == Int32(0):
                    epoch = self._tail.read_epoch(token_comm_args.tail_epoch)
                    # Wait for all local comm CTAs to exit before resetting the
                    # tail-reset prefix (critical on zero-token ranks where main
                    # CTAs finish before outbound pushers exit).
                    spin_wait(
                        token_comm_args.call_sync.iterator,
                        lambda v: v == epoch + Int32(1),
                        scope="gpu",
                        fail_sleep_cycles=16,
                    )
                    cute.arch.load(
                        token_comm_args.call_sync.iterator,
                        Int32,
                        sem="acquire",
                        scope="gpu",
                    )
                cute.arch.sync_warp()
                iket.range_pop()
                iket.range_push("push_tail.reset")
                self._tail.reset_prefix_zero(
                    token_comm_args.local_zero_prefix,
                    token_comm_args.shared_zero_prefix,
                    lane_idx,
                    Int32(32),
                )
                cute.arch.sync_warp()
                iket.range_pop()
                iket.range_push("push_tail.barrier")
                if lane_idx == Int32(0):
                    self._tail.cross_rank_barrier(
                        token_comm_args.tail_epoch,
                        token_comm_args.tail_signal,
                        token_comm_args.peer_rank_ptr_mapper,
                        epoch,
                    )
                cute.arch.sync_warp()
                iket.range_pop()


from .kernel_mxfp4_fp8_glu_fc12_swapab import (  # noqa: E402
    Sm90SwapABSwigluMxfp4Fp8Fc12Kernel,
)


class Sm90MegaMoESwapABMxfp4Fp8PushKernel(
    Sm90MegaMoESwapABFp8PushKernel,
    Sm90SwapABSwigluMxfp4Fp8Fc12Kernel,
):
    """Hopper SM90 packed MXFP4-weight x FP8-activation Swap-AB Push MegaMoE."""

    def __init__(
        self,
        *args,
        mxfp4_fc2_tail_n8: bool = False,
        mxfp4_fc1_ready_mode: str = "tile",
        mxfp4_fc2_act_scale_k: int = 64,
        mxfp4_fc2_row_store: bool = False,
        **kwargs,
    ) -> None:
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
        if kwargs.setdefault("generate_c", False) is not False:
            raise ValueError("MXFP4 currently requires generate_c=False")
        self._mxfp4_fc2_tail_n8 = mxfp4_fc2_tail_n8
        self._mxfp4_fc1_ready_mode = mxfp4_fc1_ready_mode
        self._mxfp4_fc2_act_scale_k = mxfp4_fc2_act_scale_k
        if type(mxfp4_fc2_row_store) is not bool:
            raise ValueError("mxfp4_fc2_row_store must be a bool")
        self._mxfp4_fc2_row_store = mxfp4_fc2_row_store
        self.fc1_ready_mask = mxfp4_fc1_ready_mode == "k256"
        kwargs.setdefault("fp8_scale_mode", "mxfp4_hybrid")
        kwargs.setdefault("fp8_accum_mode", "1xacc")
        kwargs.setdefault("fc2_activation_scale_k", mxfp4_fc2_act_scale_k)
        super().__init__(*args, **kwargs)
        self.mxfp4_optimizations = self._resolve_mxfp4_optimizations()
