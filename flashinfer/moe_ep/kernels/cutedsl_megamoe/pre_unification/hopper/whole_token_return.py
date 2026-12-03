# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Hopper whole-token combine for prescored BF16 expert outputs."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64


@cute.jit
def aligned_row(tensor: cute.Tensor, alignment: cutlass.Constexpr):
    p = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(p.dtype, p.toint(), p.memspace, assumed_align=alignment),
        tensor.layout,
    )


@cute.jit
def read_row(src: cute.Tensor, dst: cute.Tensor, bits: cutlass.Constexpr):
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dst.element_type, num_bits_per_copy=bits)
    cute.copy(atom, aligned_row(src, bits // 8), dst)


@cute.jit
def write_row(src: cute.Tensor, dst: cute.Tensor, bits: cutlass.Constexpr):
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), src.element_type, num_bits_per_copy=bits)
    cute.copy(atom, src, aligned_row(dst, bits // 8))


class WholeTokenReturnMixin:
    @cute.kernel
    def _fold_whole_token(self, singles: cute.Tensor, ids: cute.Tensor, out: cute.Tensor):
        """Read slot zero for a whole token, or fold expert slots in TopkReduce order."""
        token, tile, _ = cute.arch.block_idx()
        col = tile * 1024 + cute.arch.thread_idx()[0] * 8
        if col < self.hidden:
            sums = cute.make_rmem_tensor((8,), cutlass.Float32)
            if cutlass.const_expr(self.hidden % 256 == 0):
                lane = cute.arch.lane_idx()
                expert = cutlass.Int32(-1)
                if lane < self.num_topk:
                    expert = cutlass.Int32(ids[token, lane])
                local_owner = cutlass.max(expert, cutlass.Int32(0)) // self.num_experts_per_rank
                owner = cute.arch.shuffle_sync(local_owner, 0)
                valid_mask = cutlass.Int32(cute.arch.vote_ballot_sync(expert >= 0))
                same = cutlass.Int32(cute.arch.vote_ballot_sync((expert >= 0) & (local_owner == owner)))
                unanimous = same == cutlass.Int32((1 << self.num_topk) - 1)
            else:
                valid_mask = cutlass.Int32(0)
                first = cutlass.Int32(ids[token, 0])
                owner = cutlass.max(first, cutlass.Int32(0)) // self.num_experts_per_rank
                unanimous = first >= 0
                for k in cutlass.range_constexpr(self.num_topk):
                    expert = cutlass.Int32(ids[token, k])
                    if expert >= 0:
                        valid_mask |= cutlass.Int32(1 << k)
                    unanimous = unanimous & (expert >= 0) & (expert // self.num_experts_per_rank == owner)
            if unanimous:
                idx = Int64(token) * self.num_topk * self.hidden + col
                value = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                read_row(cute.make_tensor(singles.iterator + idx, cute.make_layout(8)), value, 128)
                for j in cutlass.range_constexpr(8):
                    sums[j] = cutlass.Float32(value[j])
            else:
                buckets = cute.make_rmem_tensor((8, 4), cutlass.Float32)
                buckets.fill(cutlass.Float32(0))
                for k in cutlass.range_constexpr(self.num_topk):
                    if valid_mask & cutlass.Int32(1 << k):
                        idx = (Int64(token) * self.num_topk + k) * self.hidden + col
                        value = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        read_row(cute.make_tensor(singles.iterator + idx, cute.make_layout(8)), value, 128)
                        for j in cutlass.range_constexpr(8):
                            buckets[j, k % 4] = cutlass.Float32(value[j]) + buckets[j, k % 4]
                for j in cutlass.range_constexpr(8):
                    x = buckets[j, 1] + buckets[j, 0]
                    x = buckets[j, 2] + x
                    sums[j] = buckets[j, 3] + x
            values = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            values.store(sums.load().to(cutlass.BFloat16))
            dst = cute.make_tensor(out.iterator + Int64(token) * self.hidden + col, cute.make_layout(8))
            write_row(values, dst, 128)

    @cute.jit
    def _push_whole_tokens(self, a, cta, warp, lane):
        """Fold complete groups into slot zero and forward other queued rows in their original slots."""
        comm = self.token_comm
        workers = a.sm_count * comm.active_dispatch_warps
        tokens = a.input_token_buffer.shape[0]
        fc2 = cute.recast_tensor(a.fc2_output_workspace, cutlass.BFloat16)
        cols: cutlass.Constexpr = 256 if self.hidden % 256 == 0 else 128
        vector: cutlass.Constexpr = cols // 32
        for dispatch_warp in cutlass.range_constexpr(comm.active_dispatch_warps):
            worker = cta * comm.active_dispatch_warps + dispatch_warp
            count = a.merge_list[worker]
            pos = warp
            while pos < count:
                group = a.merge_list[workers + worker + pos * workers]
                source_rank, token = group // tokens, group % tokens
                row = Int32(-1)
                if lane < self.num_topk:
                    row = a.rank_routes[group * self.num_topk + lane, 0]
                target = a.peer_rank_ptr_mapper.ptr_map_to_rank(a.rank_output.iterator, source_rank)
                target = target + Int64(token) * self.num_topk * self.hidden
                # Direct epilogues queue only complete groups. Other kernels stage every row.
                mask = Int32((1 << self.num_topk) - 1)
                if cutlass.const_expr(not getattr(self, "direct_rank_rows", False)):
                    mask = Int32(cute.arch.vote_ballot_sync(row >= 0))
                if mask == Int32((1 << self.num_topk) - 1):
                    for chunk in cutlass.range(self.hidden // cols, unroll=1):
                        col = chunk * cols + lane * vector
                        partial = cute.make_rmem_tensor((vector, 4), cutlass.Float32)
                        partial.fill(cutlass.Float32(0))
                        for k in cutlass.range_constexpr(self.num_topk):
                            offset = Int64(cute.arch.shuffle_sync(row, k)) * self.hidden + col
                            vals = cute.make_rmem_tensor((vector,), cutlass.BFloat16)
                            read_row(
                                cute.make_tensor(fc2.iterator + offset, cute.make_layout(vector)),
                                vals,
                                vector * 16,
                            )
                            for j in cutlass.range_constexpr(vector):
                                partial[j, k % 4] = cutlass.Float32(vals[j]) + partial[j, k % 4]
                        result = cute.make_rmem_tensor((vector,), cutlass.BFloat16)
                        for j in cutlass.range_constexpr(vector):
                            total = partial[j, 1] + partial[j, 0]
                            total = partial[j, 2] + total
                            result[j] = cutlass.BFloat16(partial[j, 3] + total)
                        write_row(result, cute.make_tensor(target + col, cute.make_layout(vector)), vector * 16)
                else:
                    for k in cutlass.range_constexpr(self.num_topk):
                        if mask & Int32(1 << k):
                            src_row = Int64(cute.arch.shuffle_sync(row, k)) * self.hidden
                            for chunk in cutlass.range(self.hidden // cols, unroll=1):
                                col = chunk * cols + lane * vector
                                values = cute.make_rmem_tensor((vector,), cutlass.BFloat16)
                                read_row(
                                    cute.make_tensor(fc2.iterator + src_row + col, cute.make_layout(vector)),
                                    values,
                                    vector * 16,
                                )
                                dst = target + Int64(k) * self.hidden + col
                                write_row(values, cute.make_tensor(dst, cute.make_layout(vector)), vector * 16)
                pos += comm.kernel_tail_threads // 32
