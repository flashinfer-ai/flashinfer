# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Plan-A Push-Dispatch Hopper SM90 BF16 Swap-AB MegaMoE Kernel.

Reuses ``HopperFp8PushTokenComm(elem_bytes=2, has_activation_sf=False)``,
``HopperPushTail``, ``PushTokenCommArgs``, and ``sm90_tma_load_1row`` (1-row
``(1, K=64)`` BF16 = 128B SW128 TMA gather with ``L2::evict_last``).
"""

from typing import Any, List, Optional, Tuple, Type

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32

try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket
from ..comm.token_comm import CombineFormat
from ..common.host_utils import get_cutedsl_target_arch
from .kernel_bf16_glu_fc12_swapab import (
    Sm90SwapABSwigluBf16Fc12Kernel,
)
from ..moe_hopper_fp8.push_megamoe_kernel_fp8 import PushTokenCommArgs
from ..moe_hopper_fp8.push_tail import HopperPushTail
from ..moe_hopper_fp8.push_token_comm import HopperFp8PushTokenComm
from ..moe_hopper_fp8.sm90_tma_gather import sm90_tma_load_1row
from ..moe_nvfp4_swapab.megamoe_kernel import _RegionSpec, _round_up
from ..moe_nvfp4_swapab.moe_utils import spin_wait
from ..moe_nvfp4_swapab.topk_reduce import TopkReduce


class Sm90MegaMoESwapABBf16PushKernel(Sm90SwapABSwigluBf16Fc12Kernel):
    """Hopper SM90 BF16 Swap-AB MegaMoE kernel backed by Plan-A push dispatch."""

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
        ab_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        fc2_in_kernel_topk_reduce: bool = False,
        apply_topk_in_fc1: bool = True,
        epi_flag_batch: Tuple[int, int] = (2, 4),
        gate_up_clamp: Optional[float] = None,
        data_pusher_cta_count: int = 4,
        compact_activation: bool = False,
        use_pdl: bool = True,
        pdl_first: bool = False,
        adaptive_grouping: bool = False,
        load_balance_mode: str = "static",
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

        super().__init__(
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mnk=cluster_shape_mnk,
            use_2cta_instrs=use_2cta_instrs,
            group_hint=group_hint,
            token_padding_block=token_padding_block,
            sf_padding_block=sf_padding_block,
            load_balance_mode=load_balance_mode,
            static_expert_shape=static_expert_shape,
            force_static_sched=True,
            acc_dtype=acc_dtype,
            ab_dtype=ab_dtype,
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

        # Lean CTA without in-kernel dispatch warps.
        # M=128 -> 1 math WG (256 threads) already receives 256 regs/thread.
        # M=256 -> 2 math WGs (384 threads) reallocate 2x224 epi + 1x48 producer.
        self.enable_token_comm = True
        self.has_in_kernel_dispatch_warps = False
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
        self.receiver_repairs = False
        self.rank_dedup = False
        self.dedup_combine = False

        self.world_size = int(world_size)
        self.local_rank = int(local_rank)
        self.num_topk = int(num_topk)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.hidden = int(hidden)
        self.elem_bytes = 2
        self.hidden_bytes = self.hidden * self.elem_bytes
        self.fc2_in_kernel_topk_reduce = bool(fc2_in_kernel_topk_reduce)
        self.combine_format = CombineFormat.parse("bf16")

        self.num_experts_per_rank = int(static_expert_shape[0])
        self.intermediate_gateup = int(static_expert_shape[1])
        self.intermediate_downproj = self.intermediate_gateup // 2
        self.num_total_experts = self.world_size * self.num_experts_per_rank

        # Pool sizes match HopperFp8PushTokenComm.
        max_recv = self.world_size * self.max_tokens_per_rank
        max_per_token = min(self.num_topk, self.num_experts_per_rank)
        raw_data = (
            max_recv * max_per_token
            + self.num_experts_per_rank * (self.token_padding_block - 1)
        )
        pool_token_capacity = _round_up(raw_data, self.token_padding_block)
        max_token_blocks = pool_token_capacity // token_tile + self.num_experts_per_rank

        extra_local_tail_reset = [
            _RegionSpec("fc1_done_counter", cutlass.Int32, (max_token_blocks,), 16),
            _RegionSpec("load_balance_counter", cutlass.Int32, (1,), 16),
        ]
        extra_local_data = [
            _RegionSpec(
                "fc1_output",
                self.ab_dtype,
                (pool_token_capacity, self.intermediate_downproj),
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

        comm_sf_pad = _round_up(max(32, int(sf_padding_block)), 32)
        self.push_comm = HopperFp8PushTokenComm(
            world_size=self.world_size,
            num_experts_per_rank=self.num_experts_per_rank,
            num_topk=self.num_topk,
            max_tokens_per_rank=self.max_tokens_per_rank,
            hidden=self.hidden,
            token_padding_block=self.token_padding_block,
            sf_padding_block=comm_sf_pad,
            apply_topk_in_fc1=self.apply_topk_in_fc1,
            sf_pusher_cta_count=0,
            data_pusher_cta_count=data_pusher_cta_count,
            compact_activation=self.compact_activation,
            pdl_first=pdl_first,
            elem_bytes=self.elem_bytes,
            has_activation_sf=False,
            extra_local_tail_reset_specs=extra_local_tail_reset,
            extra_local_data_specs=extra_local_data,
            extra_shared_data_specs=extra_shared_data,
        )
        self._tail = HopperPushTail(world_size=self.world_size)
        self._local_offsets = self.push_comm._local_offsets
        self._shared_offsets = self.push_comm._shared_offsets
        self._local_region_by_name = self.push_comm._local_region_by_name
        self._shared_region_by_name = self.push_comm._shared_region_by_name
        self.pool_token_capacity = self.push_comm.pool_token_capacity
        self.pool_sf_capacity = self.push_comm.pool_sf_capacity

    def get_workspace_sizes(self) -> Tuple[int, int]:
        return self.push_comm.get_workspace_sizes()

    def region_view(self, name: str, *, shared: bool = False):
        if not shared and name == "expert_token_sizes_snapshot":
            name = "expert_sizes"
        return self.push_comm.region_view(name, shared=shared)

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,           # (T, hidden) BF16
        topk_idx: cute.Tensor,             # (T, num_topk) Int64
        topk_weights: cute.Tensor,         # (T, num_topk) Float32
        fc1_weight: cute.Tensor,           # (E, H, 2I) BF16
        fc2_weight: cute.Tensor,           # (E, I, H) BF16
        fc1_c: Optional[cute.Tensor],
        output_activation: cute.Tensor,    # (T, hidden) BF16
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        max_active_clusters: cutlass.Constexpr,
        stream,
    ) -> None:
        # Dummy SF placeholder (never touched because has_activation_sf=False).
        l1_sf_placeholder = self.push_comm._view_local(local_workspace, "l1_sf_buffer")

        # 1) Launch standalone Push Comm kernel (fires launch_dependents at entry).
        self.push_comm(
            activation=activation,
            activation_sf=l1_sf_placeholder,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            local_workspace=local_workspace,
            shared_workspace=shared_workspace,
            peer_rank_ptr_mapper_host=peer_rank_ptr_mapper_host,
            stream=stream,
        )

        # 2) Launch PDL-dependent Swap-AB BF16 FC1+FC2 main kernel.
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_obj()
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        total_ctas = Int32(max_active_clusters * cluster_size)

        if cutlass.const_expr(self.compact_activation):
            fc1_act_input = self.push_comm._make_typed_view(
                local_workspace,
                self._local_offsets["l1_token_buffer"],
                self.ab_dtype,
                (self.pool_token_capacity, self.hidden),
                (self.hidden, 1),
                128,
            )
        else:
            fc1_act_input = self.push_comm._make_typed_view(
                shared_workspace,
                self._shared_offsets["dense_activation"],
                self.ab_dtype,
                (2 * self.world_size * self.max_tokens_per_rank, self.hidden),
                (self.hidden, 1),
                128,
            )

        l1_topk_weights_buffer = self.push_comm._view_local(
            local_workspace, "l1_topk_weights_buffer"
        )
        fc1_output = self.push_comm._view_local(local_workspace, "fc1_output")
        fc1_done_counter = self.push_comm._view_local(
            local_workspace, "fc1_done_counter"
        )
        load_balance_counter = self.push_comm._view_local(
            local_workspace, "load_balance_counter"
        )
        expert_token_sizes = self.push_comm._view_local(
            local_workspace, "expert_sizes"
        )
        token_src_metadata_u8 = self.push_comm._make_typed_view(
            local_workspace,
            self._local_offsets["token_src_metadata"],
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

        Sm90SwapABSwigluBf16Fc12Kernel.__call__(
            self,
            activation=fc1_act_input,
            fc1_weight=fc1_weight,
            fc1_output=fc1_output,
            fc2_weight=fc2_weight,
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

        # 3) Standalone TopkReduce when not reducing in-kernel.
        if cutlass.const_expr(not self.fc2_in_kernel_topk_reduce):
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
            )

    # ------------------------------------------------------------------
    # Row-wise 1-row SW128 TMA gather for BF16 FC1 B operand
    # ------------------------------------------------------------------

    @cute.jit
    def _tma_load_b_gather_task_tile(
        self,
        tma_atom_fc1_activation,
        sB: cute.Tensor,
        ab_producer,
        work_tile_info,
        k_tile_cnt,
        b_cta_coord,
        b_mcast_mask,
        token_comm_args,
    ):
        rows_for_cta = self.token_tile_size // self.num_mcast_ctas_b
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

        # Distinct negative OOB row IDs per (CTA, row) to avoid TMA contention.
        cta_x, _, cta_z = cute.arch.block_idx()
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        linear_cta_idx = cta_z * Int32(cluster_size) + cta_x
        pad_id_base = Int32(1) + linear_cta_idx * Int32(64)

        row_ids = cute.make_rmem_tensor((rows_for_cta,), Int32)
        for r in cutlass.range_constexpr(rows_for_cta):
            local_r = cta_row_offset + Int32(r)
            if local_r < valid_tokens:
                row_ids[r] = (
                    slot_row_base
                    + token_comm_args.gather_index[pool_row_base + local_r]
                )
            else:
                row_ids[r] = Int32(0) - (pad_id_base + local_r)

        sB_base_i32 = Int32(sB.iterator.toint())
        k_elems = self.mma_tiler[2]                 # 64 BF16 elements
        row_bytes = k_elems * self.elem_bytes       # 128 bytes = 1 SW128 atom
        stage_bytes = self.token_tile_size * row_bytes

        ab_producer.reset()
        peek_ab_empty_status = ab_producer.try_acquire()
        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
            peek_ab_empty_status = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_producer.try_acquire()

            col_elem = handle.count * Int32(k_elems)
            stage_dst_base = (
                sB_base_i32
                + handle.index * Int32(stage_bytes)
                + cta_row_offset * Int32(row_bytes)
            )
            with cute.arch.elect_one():
                for r in cutlass.range_constexpr(rows_for_cta):
                    if cutlass.const_expr(self.is_b_mcast):
                        sm90_tma_load_1row(
                            tma_atom_fc1_activation,
                            stage_dst_base + Int32(r * row_bytes),
                            handle.barrier,
                            col_elem,
                            row_ids[r],
                            mcast_mask=b_mcast_mask,
                            cache_hint=0x14F0000000000000,
                        )
                    else:
                        sm90_tma_load_1row(
                            tma_atom_fc1_activation,
                            stage_dst_base + Int32(r * row_bytes),
                            handle.barrier,
                            col_elem,
                            row_ids[r],
                            mcast_mask=None,
                            cache_hint=0x14F0000000000000,
                        )
        return ab_producer

    # ------------------------------------------------------------------
    # Token-comm hooks
    # ------------------------------------------------------------------

    @cute.jit
    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        return None

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args) -> None:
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

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin_cached(
        self,
        token_comm_args,
        work_tile_info,
        data_ready_seen: cutlass.Boolean,
    ):
        if not data_ready_seen:
            if cute.arch.lane_idx() == Int32(0):
                if cutlass.const_expr(self.compact_activation):
                    target = Int32(self.push_comm.refine_cta_count)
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
        return cutlass.Boolean(True)

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(
        self, token_comm_args, work_tile_info
    ) -> None:
        self.token_comm_hook_fc1_tma_b_predispatch_spin_cached(
            token_comm_args, work_tile_info, cutlass.Boolean(False)
        )

    @cute.jit
    def token_comm_hook_kernel_tail(
        self,
        token_comm_args,
        *,
        warp_idx: Int32,
        lane_idx: Int32,
        tidx: Int32,
    ) -> None:
        cute.arch.sync_threads()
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


__all__ = ["Sm90MegaMoESwapABBf16PushKernel"]
