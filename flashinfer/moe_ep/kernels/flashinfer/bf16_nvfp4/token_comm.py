# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: BSD-3-Clause
"""W4A16 tail phases for overlapping deterministic reduction with cleanup."""

import os
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
    GpuReleaseFlagBatchTracker,
    TokenInPullTokenBackPush,
    TokenSrcMetadata,
)

_TMA_CACHE_HINT_EVICT_NORMAL = 0x1000000000000000
_TMA_CACHE_HINT_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def _tma_load_1d_raw(
    dst_smem, src_gmem_addr: Int64, mbar_smem, num_bytes, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            dst_smem.toint(loc=loc, ip=ip).ir_value(),
            src_gmem_addr.ir_value(),
            num_bytes.ir_value(),
            mbar_smem.toint(loc=loc, ip=ip).ir_value(),
            Int64(_TMA_CACHE_HINT_EVICT_FIRST).ir_value(),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tma_store_1d(dst_gmem, src_smem, num_bytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            dst_gmem.toint(loc=loc, ip=ip).ir_value(),
            src_smem.toint(loc=loc, ip=ip).ir_value(),
            num_bytes.ir_value(),
            Int64(_TMA_CACHE_HINT_EVICT_NORMAL).ir_value(),
        ],
        "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint "
        "[$0], [$1], $2, $3;",
        "l,r,r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fns_b32(mask: Int32, base: Int32, n: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [mask.ir_value(), base.ir_value(), n.ir_value()],
            "fns.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_add_release_gpu_u64_raw(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [addr.ir_value(), val.ir_value()],
        "red.release.gpu.global.add.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _nanosleep(
    sleep_time: int,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    if cutlass.const_expr(hasattr(cute.arch, "nanosleep")):
        cute.arch.nanosleep(sleep_time=sleep_time, loc=loc, ip=ip)
    else:
        llvm.inline_asm(
            res=None,
            operands_=[Int32(sleep_time).ir_value(loc=loc, ip=ip)],
            asm_string="nanosleep.u32 $0;",
            constraints="r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )


class W4A16TokenComm(TokenInPullTokenBackPush):
    """Reuse transport primitives and own the split tail used by W4A16.

    The drain completes all FC2 returns before retired warp groups reduce.
    Cleanup touches counter prefixes only, so it can overlap that reduction.
    """

    def __init__(self, *args, pull_topk_weights: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.pull_topk_weights = bool(pull_topk_weights)

    @cute.jit
    def dispatch_pull(
        self,
        token_comm_storage,
        input_token_buffer,
        input_sf_buffer,
        input_topk_weights_buffer,
        src_token_topk_idx,
        expert_recv_count,
        expert_recv_count_sum,
        intra_token_count,
        expert_pool_base,
        expert_sf_pool_base,
        fc1_input_token_buffer,
        fc1_input_sf_buffer,
        fc1_input_topk_weights_buffer,
        fc1_ready_counter,
        token_src_metadata,
        peer_rank_ptr_mapper,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        num_sms,
        carrier_row_table=None,
        group_count=None,
        group_rows=None,
        dispatch_done_counter=None,
        input_fc1_activation_per_token_scale_buffer=None,
        dispatched_fc1_activation_per_token_scale_buffer=None,
    ):
        """Streamlined BF16 dispatch pull when routing weights stay at combine."""
        if cutlass.const_expr(
            self.pull_topk_weights
            or self.sf_uint32_per_token != 0
            or self.num_remote_nodes > 0
            or self.enable_nccl_gin
            or self.grouped_token_back
            or input_fc1_activation_per_token_scale_buffer is not None
        ):
            return super().dispatch_pull(
                token_comm_storage=token_comm_storage,
                input_token_buffer=input_token_buffer,
                input_sf_buffer=input_sf_buffer,
                input_topk_weights_buffer=input_topk_weights_buffer,
                src_token_topk_idx=src_token_topk_idx,
                expert_recv_count=expert_recv_count,
                expert_recv_count_sum=expert_recv_count_sum,
                intra_token_count=intra_token_count,
                expert_pool_base=expert_pool_base,
                expert_sf_pool_base=expert_sf_pool_base,
                fc1_input_token_buffer=fc1_input_token_buffer,
                fc1_input_sf_buffer=fc1_input_sf_buffer,
                fc1_input_topk_weights_buffer=fc1_input_topk_weights_buffer,
                fc1_ready_counter=fc1_ready_counter,
                token_src_metadata=token_src_metadata,
                peer_rank_ptr_mapper=peer_rank_ptr_mapper,
                sm_idx=sm_idx,
                warp_idx=warp_idx,
                lane_idx=lane_idx,
                num_sms=num_sms,
                carrier_row_table=carrier_row_table,
                group_count=group_count,
                group_rows=group_rows,
                dispatch_done_counter=dispatch_done_counter,
                input_fc1_activation_per_token_scale_buffer=input_fc1_activation_per_token_scale_buffer,
                dispatched_fc1_activation_per_token_scale_buffer=dispatched_fc1_activation_per_token_scale_buffer,
            )

        pull_mbar_ptr = token_comm_storage.pull_mbar.data_ptr()
        pull_buffer_ptr = token_comm_storage.pull_buffer.data_ptr()
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(pull_mbar_ptr + warp_idx, 1)
        cute.arch.sync_warp()

        phase_bit = Int32(0)
        current_expert_idx = Int32(-1)
        expert_start_idx = Int32(0)
        expert_end_idx = Int32(0)
        expert_pool_block_offset = Int32(0)
        expert_task_tile_offset = Int32(0)
        flag_tracker = GpuReleaseFlagBatchTracker(
            flag_addr=Int64(0),
            cumulated_flags=Int32(0),
            phase=Int32(0),
            tid=lane_idx,
        )
        stored_rank_count_lane = Int32(0)

        num_experts_per_lane: cutlass.Constexpr[int] = (
            self.num_experts_per_rank + 31
        ) // 32
        stored_num_tokens_per_expert = []
        for _ in cutlass.range_constexpr(0, num_experts_per_lane, 1):
            stored_num_tokens_per_expert.append(Int32(0))
        for i in cutlass.range_constexpr(0, num_experts_per_lane, 1):
            e_idx_for_lane = Int32(i * self.warp_threads) + lane_idx
            if e_idx_for_lane < Int32(self.num_experts_per_rank):
                sum_packed_init = expert_recv_count_sum[e_idx_for_lane]
                stored_num_tokens_per_expert[i] = Int32(
                    Int64(sum_packed_init) & Int64(0xFFFFFFFF)
                )
        cute.arch.sync_warp()

        num_global_warps: cutlass.Constexpr[int] = num_sms * self.active_dispatch_warps
        token_idx = sm_idx * Int32(self.active_dispatch_warps) + warp_idx
        pull_rot = token_idx
        pull_base = Int32(0)
        inp_tok_local_base = input_token_buffer.iterator.toint()
        pull_buffer_warp_ptr = pull_buffer_ptr + (warp_idx * Int32(self.hidden_bytes))

        while current_expert_idx < Int32(self.num_experts_per_rank):
            old_expert_idx = current_expert_idx
            while (token_idx >= expert_end_idx) and (
                current_expert_idx < Int32(self.num_experts_per_rank)
            ):
                prev_valid_count = expert_end_idx - expert_start_idx
                prev_block_count = (
                    prev_valid_count + Int32(self.token_padding_block) - Int32(1)
                ) // Int32(self.token_padding_block)
                expert_pool_block_offset = expert_pool_block_offset + prev_block_count
                prev_task_tile_count = (
                    prev_valid_count + Int32(self.cluster_tile_tokens) - Int32(1)
                ) // Int32(self.cluster_tile_tokens)
                expert_task_tile_offset = expert_task_tile_offset + prev_task_tile_count
                current_expert_idx = current_expert_idx + Int32(1)
                if current_expert_idx < Int32(self.num_experts_per_rank):
                    expert_start_idx = expert_end_idx
                    scheduled_value = Int32(0)
                    for i in cutlass.range_constexpr(0, num_experts_per_lane, 1):
                        if (
                            current_expert_idx
                            == Int32(i * self.warp_threads) + lane_idx
                        ):
                            scheduled_value = stored_num_tokens_per_expert[i]
                    total_for_expert = cute.arch.shuffle_sync(
                        scheduled_value,
                        current_expert_idx % Int32(self.warp_threads),
                    )
                    expert_end_idx = expert_end_idx + total_for_expert

            if current_expert_idx < Int32(self.num_experts_per_rank):
                if old_expert_idx != current_expert_idx:
                    if lane_idx < Int32(self.world_size):
                        stored_rank_count_lane = Int32(
                            expert_recv_count[lane_idx, current_expert_idx]
                        )
                    else:
                        stored_rank_count_lane = Int32(0)

                token_idx_in_expert = token_idx - expert_start_idx
                slot_idx = token_idx_in_expert
                offset = Int32(0)
                remaining_lane = stored_rank_count_lane
                current_rank_in_expert_idx = Int32(0)
                token_idx_in_rank = Int32(0)
                decided = Int32(0)
                for _round in cutlass.range_constexpr(0, self.world_size + 1, 1):
                    if decided == Int32(0):
                        active = remaining_lane > Int32(0)
                        mask = cute.arch.vote_ballot_sync(active)
                        num_active_ranks = Int32(cute.arch.popc(Int32(mask)))
                        v_for_min = Int32(0x7FFFFFFF)
                        if active:
                            v_for_min = remaining_lane
                        length = Int32(cute.arch.warp_redux_sync(v_for_min, "min"))
                        if num_active_ranks > Int32(0):
                            num_round_tokens = length * num_active_ranks
                            if slot_idx < num_round_tokens:
                                slot_idx_in_round = slot_idx % num_active_ranks
                                current_rank_in_expert_idx = _fns_b32(
                                    Int32(mask),
                                    Int32(0),
                                    slot_idx_in_round + Int32(1),
                                )
                                token_idx_in_rank = offset + (
                                    slot_idx // num_active_ranks
                                )
                                decided = Int32(1)
                            else:
                                slot_idx = slot_idx - num_round_tokens
                                offset = offset + length
                                if remaining_lane > length:
                                    remaining_lane = remaining_lane - length
                                else:
                                    remaining_lane = Int32(0)
                        else:
                            decided = Int32(1)

                src_token_topk = Uint32(
                    src_token_topk_idx[
                        current_expert_idx,
                        current_rank_in_expert_idx,
                        token_idx_in_rank,
                    ]
                )
                is_dup_route = Int32(0)
                publish_carrier = Int32(0)
                carrier_entry = Int64(0)
                tbl_addr_i64 = Int64(0)
                if cutlass.const_expr(self.dedup_dispatch):
                    is_dup_route = Int32((src_token_topk >> Uint32(31)) & Uint32(1))
                    publish_carrier = Int32((src_token_topk >> Uint32(30)) & Uint32(1))
                    src_token_topk = src_token_topk & Uint32(0x3FFFFFFF)
                src_token = Int32(src_token_topk // Uint32(self.num_topk))
                src_topk = Int32(src_token_topk % Uint32(self.num_topk))

                if cutlass.const_expr(self.dedup_dispatch):
                    tbl_ptr = carrier_row_table.iterator + (
                        current_rank_in_expert_idx * Int32(self.max_tokens_per_rank)
                        + src_token
                    )
                    tbl_addr_i64 = tbl_ptr.toint()
                    carrier_entry = Int64(-1)
                    if is_dup_route == Int32(1):
                        carrier_entry = Int64(0)
                    while carrier_entry >= Int64(0):
                        carrier_entry = Int64(
                            cute.arch.load(tbl_ptr, Int64, sem="acquire", scope="gpu")
                        )
                        if carrier_entry >= Int64(0):
                            _nanosleep(200)

                cur_peer_offset = peer_rank_ptr_mapper.map(
                    Int64(0), current_rank_in_expert_idx, Int64(0)
                )
                pool_token_idx = (
                    expert_pool_block_offset * Int32(self.token_padding_block)
                    + token_idx_in_expert
                )

                data_src_addr = (
                    inp_tok_local_base
                    + cur_peer_offset
                    + Int64(src_token * Int32(self.hidden_bytes))
                )
                if cutlass.const_expr(self.dedup_dispatch):
                    carrier_pool_row = Int32(carrier_entry & Int64(0x7FFFFFFF))
                    dedup_src_addr = fc1_input_token_buffer.iterator.toint() + Int64(
                        carrier_pool_row
                    ) * Int64(self.hidden_bytes)
                    data_src_addr = data_src_addr + (
                        dedup_src_addr - data_src_addr
                    ) * Int64(is_dup_route)

                # BF16 transport has no scale factors and combine-weighted mode
                # never reads per-pool routing weights, so skip scalar weight
                # pulls and issue load -> wait -> store -> drain in one elected
                # sequence before warp-level arrival publication.
                with cute.arch.elect_one():
                    _tma_load_1d_raw(
                        pull_buffer_warp_ptr,
                        data_src_addr,
                        pull_mbar_ptr + warp_idx,
                        Int32(self.hidden_bytes),
                    )
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        pull_mbar_ptr + warp_idx, Int32(self.hidden_bytes)
                    )
                    cute.arch.mbarrier_wait(pull_mbar_ptr + warp_idx, phase_bit)
                    _tma_store_1d(
                        fc1_input_token_buffer.iterator
                        + (Int64(pool_token_idx) * Int64(self.hidden_bytes)),
                        pull_buffer_warp_ptr,
                        Int32(self.hidden_bytes),
                    )
                    TokenSrcMetadata(
                        src_rank=current_rank_in_expert_idx,
                        src_token=src_token,
                        src_topk=src_topk,
                    ).store(
                        token_src_metadata.iterator
                        + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                    )
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0)

                cute.arch.sync_warp()
                if cutlass.const_expr(self.dedup_dispatch):
                    packed_entry = (Int64(1) << Int64(63)) | Int64(pool_token_idx)
                    if (publish_carrier == Int32(1)) and (lane_idx == Int32(0)):
                        _red_add_release_gpu_u64_raw(tbl_addr_i64, packed_entry)

                task_tile_idx = expert_task_tile_offset + (
                    token_idx_in_expert // Int32(self.cluster_tile_tokens)
                )
                task_tile_addr = (fc1_ready_counter.iterator + task_tile_idx).toint()
                flag_tracker = flag_tracker.accumulate(
                    Int32(0),
                    self._flag_batch,
                    task_tile_addr,
                )
                cute.arch.sync_warp()

                phase_bit = phase_bit ^ Int32(1)
                if cutlass.const_expr(self._pull_rotate):
                    pull_base = pull_base + Int32(num_global_warps)
                    pull_rot = pull_rot + Int32(1)
                    if pull_rot == Int32(num_global_warps):
                        pull_rot = Int32(0)
                    token_idx = pull_base + pull_rot
                else:
                    token_idx = token_idx + Int32(num_global_warps)

        flag_tracker.fire()
        cute.arch.sync_warp()
        return phase_bit, stored_num_tokens_per_expert

    @cute.jit
    def stage_inputs(
        self,
        hidden: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
    ):
        """Stage live inputs from dispatch warps before routing preparation."""
        cta_linear_id = self._cta_linear_id()
        local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)
        dispatch_thread = local_warp_idx * self.warp_threads + lane_idx
        capacity = token_comm_args.input_token_buffer.shape[0]
        vector_source: cutlass.Constexpr[bool] = (
            cute.is_static(hidden.stride)
            and hidden.stride == (self.hidden_bytes // 2, 1)
            and hidden.iterator.alignment >= 16
        )
        chunk_stride = token_comm_args.sm_count * self.num_dispatch_threads
        if cutlass.const_expr(vector_source and self.hidden_bytes % 32 == 0):
            both_32b_aligned = (
                (
                    hidden.iterator.toint()
                    | token_comm_args.input_token_buffer.iterator.toint()
                )
                & cutlass.Int64(31)
            ) == cutlass.Int64(0)
            if both_32b_aligned:
                chunks_per_token_32: cutlass.Constexpr[int] = self.hidden_bytes // 32
                live_chunks_32 = hidden.shape[0] * chunks_per_token_32
                chunk = cta_linear_id * self.num_dispatch_threads + dispatch_thread
                if chunk < live_chunks_32:
                    src_ptr = cute.make_ptr(
                        cutlass.BFloat16,
                        hidden.iterator.toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=32,
                    )
                    dst_ptr = cute.make_ptr(
                        cutlass.BFloat16,
                        token_comm_args.input_token_buffer.iterator.toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=32,
                    )
                    source_32 = cute.make_tensor(
                        src_ptr,
                        cute.make_layout((16, live_chunks_32), stride=(1, 16)),
                    )
                    target_32 = cute.make_tensor(
                        dst_ptr,
                        cute.make_layout(
                            (16, capacity * chunks_per_token_32), stride=(1, 16)
                        ),
                    )
                    atom_32 = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        cutlass.BFloat16,
                        num_bits_per_copy=256,
                    )
                    while chunk < live_chunks_32:
                        values = cute.make_rmem_tensor((16,), cutlass.BFloat16)
                        cute.copy(atom_32, source_32[None, chunk], values)
                        cute.copy(atom_32, values, target_32[None, chunk])
                        chunk += chunk_stride
                    cute.arch.fence_proxy("async.global")
            else:
                chunks_per_token: cutlass.Constexpr[int] = self.hidden_bytes // 16
                live_chunks = hidden.shape[0] * chunks_per_token
                chunk = cta_linear_id * self.num_dispatch_threads + dispatch_thread
                if chunk < live_chunks:
                    source = cute.make_tensor(
                        hidden.iterator,
                        cute.make_layout((8, live_chunks), stride=(1, 8)),
                    )
                    target = cute.make_tensor(
                        token_comm_args.input_token_buffer.iterator,
                        cute.make_layout(
                            (8, capacity * chunks_per_token), stride=(1, 8)
                        ),
                    )
                    atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        cutlass.BFloat16,
                        num_bits_per_copy=128,
                    )
                    while chunk < live_chunks:
                        values = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        cute.copy(atom, source[None, chunk], values)
                        cute.copy(atom, values, target[None, chunk])
                        chunk += chunk_stride
                    cute.arch.fence_proxy("async.global")
        else:
            chunks_per_token: cutlass.Constexpr[int] = self.hidden_bytes // 16
            live_chunks = hidden.shape[0] * chunks_per_token
            chunk = cta_linear_id * self.num_dispatch_threads + dispatch_thread
            if chunk < live_chunks:
                if cutlass.const_expr(vector_source):
                    # Keep flat 16-byte copies for proven contiguous sources.
                    source = cute.make_tensor(
                        hidden.iterator,
                        cute.make_layout((8, live_chunks), stride=(1, 8)),
                    )
                target = cute.make_tensor(
                    token_comm_args.input_token_buffer.iterator,
                    cute.make_layout((8, capacity * chunks_per_token), stride=(1, 8)),
                )
                atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    cutlass.BFloat16,
                    num_bits_per_copy=128,
                )
                while chunk < live_chunks:
                    values = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                    if cutlass.const_expr(vector_source):
                        cute.copy(atom, source[None, chunk], values)
                    else:
                        row = chunk // chunks_per_token
                        source_chunks = cute.zipped_divide(hidden[row, None], (8,))
                        cute.autovec_copy(
                            source_chunks[(None,), (chunk % chunks_per_token,)], values
                        )
                    cute.copy(atom, values, target[None, chunk])
                    chunk += chunk_stride
                # Each writer publishes to the async proxy before the existing
                # dispatch grid/NVLink publication permits remote TMA pulls.
                cute.arch.fence_proxy("async.global")

        # When fewer than 4 dispatch warps run dispatch_warp_body, ensure all
        # 4 warps finish staging hidden rows before active warps publish via
        # dispatch_barrier, and match dispatch_prep's active_dispatch_warps
        # ownership for topk_idx/topk_weights.
        if cutlass.const_expr(self.active_dispatch_warps < self.num_dispatch_warps):
            cute.arch.barrier(
                barrier_id=3,
                number_of_threads=self.num_dispatch_threads,
            )
            if local_warp_idx < Int32(self.active_dispatch_warps):
                tokens_per_warp: cutlass.Constexpr[int] = 32 // self.num_topk
                active_lanes: cutlass.Constexpr[int] = tokens_per_warp * self.num_topk
                base_token_for_warp = (
                    cta_linear_id * self.active_dispatch_warps + local_warp_idx
                ) * tokens_per_warp
                grid_token_stride = (
                    token_comm_args.sm_count
                    * self.active_dispatch_warps
                    * tokens_per_warp
                )
                t = base_token_for_warp
                while t < capacity:
                    token_global = t + lane_idx // self.num_topk
                    if lane_idx < active_lanes and token_global < capacity:
                        topk_slot = lane_idx % self.num_topk
                        if token_global < hidden.shape[0]:
                            token_comm_args.topk_idx[token_global, topk_slot] = (
                                cutlass.Int64(ids[token_global, topk_slot])
                            )
                            token_comm_args.input_topk_weights_buffer[
                                token_global, topk_slot
                            ] = weights[token_global, topk_slot]
                        else:
                            token_comm_args.topk_idx[token_global, topk_slot] = (
                                cutlass.Int64(-1)
                            )
                    t += grid_token_stride
        else:
            # Match dispatch_prep's ownership exactly: each lane later reads its
            # own staged IDs, so preparation needs no additional grid rendezvous.
            tokens_per_warp: cutlass.Constexpr[int] = 32 // self.num_topk
            active_lanes: cutlass.Constexpr[int] = tokens_per_warp * self.num_topk
            base_token_for_warp = (
                cta_linear_id * self.num_dispatch_warps + local_warp_idx
            ) * tokens_per_warp
            grid_token_stride = (
                token_comm_args.sm_count * self.num_dispatch_warps * tokens_per_warp
            )
            t = base_token_for_warp
            while t < capacity:
                token_global = t + lane_idx // self.num_topk
                if lane_idx < active_lanes and token_global < capacity:
                    topk_slot = lane_idx % self.num_topk
                    if token_global < hidden.shape[0]:
                        token_comm_args.topk_idx[token_global, topk_slot] = (
                            cutlass.Int64(ids[token_global, topk_slot])
                        )
                        token_comm_args.input_topk_weights_buffer[
                            token_global, topk_slot
                        ] = weights[token_global, topk_slot]
                    else:
                        token_comm_args.topk_idx[token_global, topk_slot] = (
                            cutlass.Int64(-1)
                        )
                t += grid_token_stride

    @cute.jit
    def kernel_tail_drain(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
    ):
        """Drain cross-rank returns after the caller's CTA rendezvous."""
        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            cta_linear_id = self._cta_linear_id()
            local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)
            # Normal launches retain input publication and FC2 drain. Kernel
            # replay needs four calls so the cross-device signal self-cancels:
            # input publication, this padding call, drain and cleanup publication.
            # MEGA_USE_NCU selects the replay protocol at compile time.
            if cutlass.const_expr(os.environ.get("MEGA_USE_NCU", "0") == "1"):
                self.nvlink_barrier(
                    token_comm_args.nvlink_barrier_signal,
                    token_comm_args.nvlink_barrier_counter,
                    token_comm_args.grid_sync_counter,
                    token_comm_args.peer_rank_ptr_mapper,
                    cta_linear_id,
                    local_warp_idx,
                    lane_idx,
                    num_sms=token_comm_args.sm_count,
                    local_rank=token_comm_args.local_rank,
                    sync_num_threads=self.num_dispatch_threads,
                    prologue_grid_sync=True,
                    epilogue_grid_sync=True,
                )
            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                cta_linear_id,
                local_warp_idx,
                lane_idx,
                num_sms=token_comm_args.sm_count,
                local_rank=token_comm_args.local_rank,
                sync_num_threads=self.num_dispatch_threads,
                prologue_grid_sync=True,
                epilogue_grid_sync=True,
            )

    @cute.jit
    def kernel_tail_cleanup(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
    ):
        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            cta_linear_id = self._cta_linear_id()
            local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)
            if cutlass.const_expr(os.environ.get("MEGA_USE_NCU", "0") == "1"):
                # Replay can restore the bank selector without restoring peer
                # counters, so preserve the active-bank tail reset in this mode.
                self.tail_reset_counters(
                    token_comm_args,
                    token_comm_args.shared_zero_prefix,
                    cta_linear_id=cta_linear_id,
                    local_warp_idx=local_warp_idx,
                    lane_idx=lane_idx,
                )
                # Publish every rank's clear before replay can reuse the
                # restored active bank and write another rank's counters.
                self.nvlink_barrier(
                    token_comm_args.nvlink_barrier_signal,
                    token_comm_args.nvlink_barrier_counter,
                    token_comm_args.grid_sync_counter,
                    token_comm_args.peer_rank_ptr_mapper,
                    cta_linear_id,
                    local_warp_idx,
                    lane_idx,
                    num_sms=token_comm_args.sm_count,
                    local_rank=token_comm_args.local_rank,
                    sync_num_threads=self.num_dispatch_threads,
                    prologue_grid_sync=True,
                    epilogue_grid_sync=True,
                )
            # Input publication and drain use four grid phases, leaving the
            # grid counter zero before this rank-local reset.
            self.tail_reset_counters(
                token_comm_args,
                token_comm_args.local_zero_prefix,
                cta_linear_id=cta_linear_id,
                local_warp_idx=local_warp_idx,
                lane_idx=lane_idx,
            )
