"""Internode (NCCL GIN) top-k combine reduce for the SM90 FP8 MegaMoE kernel.

Runs after the fused kernel on the same stream.  For every token of this rank:

* the cells ``combine[t][k]`` of the top-k slots whose expert lives on this
  rank's node (written by this node's expert owners) are accumulated in
  ascending ``k``;
* then, in ascending node order, the one BF16 partial each remote node returned
  through its rail peer (``remote_partial[slot][row(t)]``, already the FP32 sum
  of that node's slots rounded to BF16 once) is added for every remote node
  the token hits; with two return phases the even tokens' partials fill the
  first ``ceil(T/2)`` rows and the odd ones the rest
  (``row(t) = (t % 2) * ceil(T/2) + t // 2``), otherwise ``row(t) = t``;
  with node dedup a compacted node returns one row per hitting token, in
  token order: ``t`` is replaced by its compacted index ``dd_row[slot][t]``
  when ``dd_mode[slot] >= 0``;
* the FP32 accumulator is rounded to BF16 once.

This is the fixed reduction tree of the internode design (invariant I11): with
the same per-(token, k) FC2 rows it reproduces bit for bit.  Routing weights are
already folded in by FC1 (``apply_topk_in_fc1=True``), so no score is applied.
Cells of slots routed to remote experts are never written and never read.
"""

from typing import ClassVar

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64

from ..comm.ptx_helpers import (
    bf16x2_to_f32x2,
    f32x2_to_bf16x2,
    ldg_b128_pred,
    stg_b128_v4_raw,
)


class InternodeTopkReduce:
    """Node-ordered combine reduce for a fixed problem geometry."""

    _threads: ClassVar[int] = 128
    _hidden_per_thread: ClassVar[int] = 8  # one 16-byte BF16 load per term

    def __init__(
        self,
        hidden: int,
        num_topk: int,
        *,
        num_experts_per_rank: int,
        ranks_per_node: int,
        num_nodes: int,
        my_node: int,
        max_tokens_per_rank: int,
        ret_phases: int = 1,
        node_dedup: bool = False,
    ) -> None:
        self.hidden = int(hidden)
        self.num_topk = int(num_topk)
        if self.hidden % self._hidden_per_thread != 0:
            raise ValueError(f"hidden ({self.hidden}) must be a multiple of 8.")
        self.node_expert_count = int(num_experts_per_rank) * int(ranks_per_node)
        self.num_nodes = int(num_nodes)
        self.my_node = int(my_node)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.hidden_tiles = self.hidden // self._hidden_per_thread
        if ret_phases not in (1, 2):
            raise ValueError(f"ret_phases must be 1 or 2, got {ret_phases}.")
        self.ret_phases = int(ret_phases)
        self.phase_rows = (self.max_tokens_per_rank + self.ret_phases - 1) // self.ret_phases
        self.node_dedup = bool(node_dedup)

    @cute.jit
    def __call__(
        self,
        combine: cute.Tensor,         # ((1+S)*T, topk, hidden) bf16; rows [0, T) used
        topk_idx: cute.Tensor,        # (T, topk) Int64
        remote_partial: cute.Tensor,  # (S, T, hidden) bf16
        reduced_output: cute.Tensor,  # (T, hidden) bf16
        stream: cuda.CUstream,
        dd_mode: cute.Tensor = None,  # (S,) Int32, node dedup only
        dd_row: cute.Tensor = None,   # (S, T) Int32, node dedup only
    ):
        threads = self._threads
        total_workers = self.max_tokens_per_rank * self.hidden_tiles
        grid = [(total_workers + threads - 1) // threads, 1, 1]
        block = [threads, 1, 1]
        reduced_output = cute.make_tensor(
            reduced_output.iterator,
            cute.make_layout(
                (self.max_tokens_per_rank, self.hidden),
                stride=reduced_output.stride,
            ),
        )
        if cutlass.const_expr(not self.node_dedup):
            # Unread placeholders (the dedup branch is compiled out).
            dd_mode = topk_idx
            dd_row = topk_idx
        self._kernel(
            combine, topk_idx, remote_partial, reduced_output, dd_mode, dd_row,
        ).launch(
            grid=grid, block=block, stream=stream,
        )

    @cute.jit
    def _aligned(self, tensor: cute.Tensor) -> cute.Tensor:
        p = tensor.iterator
        return cute.make_tensor(
            cute.make_ptr(p.dtype, p.toint(), p.memspace, assumed_align=16),
            tensor.layout,
        )

    @cute.kernel
    def _kernel(
        self,
        combine: cute.Tensor,
        topk_idx: cute.Tensor,
        remote_partial: cute.Tensor,
        reduced_output: cute.Tensor,
        dd_mode: cute.Tensor,
        dd_row: cute.Tensor,
    ):
        threads = self._threads
        hpt: cutlass.Constexpr[int] = self._hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        num_nodes: cutlass.Constexpr[int] = self.num_nodes
        my_node: cutlass.Constexpr[int] = self.my_node
        node_expert_count: cutlass.Constexpr[int] = self.node_expert_count

        worker_idx = cute.arch.block_idx()[0] * Int32(threads) + cute.arch.thread_idx()[0]
        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles

        if token_idx < Int32(self.max_tokens_per_rank):
            if cutlass.const_expr(num_topk <= 16 and num_nodes <= 16):
                # Fast parallel-prefetch path: issue all hitting 16-byte local
                # and remote partial loads upfront in one burst, then accumulate
                # in exact I11 order (ascending k for local, then ascending node
                # for remote) for bit-exact parity.
                local_mask = Int32(0)
                remote_mask = Int32(0)
                for k in cutlass.range_constexpr(num_topk):
                    e = Int32(topk_idx[token_idx, k])
                    if e >= Int32(0):
                        node = e // Int32(node_expert_count)
                        if node == Int32(my_node):
                            local_mask = local_mask | (Int32(1) << Int32(k))
                        else:
                            slot_r = node
                            if node > Int32(my_node):
                                slot_r = node - Int32(1)
                            remote_mask = remote_mask | (Int32(1) << slot_r)

                row_bytes: cutlass.Constexpr[int] = self.hidden * 2
                col_bytes = Int64(hidden_tile_idx) * Int64(hpt * 2)
                comb_tok_base = (
                    combine.iterator.toint()
                    + Int64(token_idx) * Int64(num_topk * row_bytes)
                    + col_bytes
                )
                local_words = []
                for k in cutlass.range_constexpr(num_topk):
                    pred = (local_mask >> Int32(k)) & Int32(1)
                    addr = comb_tok_base + Int64(k * row_bytes)
                    local_words.append(ldg_b128_pred(addr, pred))

                rem_base = remote_partial.iterator.toint() + col_bytes
                t_max: cutlass.Constexpr[int] = self.max_tokens_per_rank
                remote_words = []
                for node in cutlass.range_constexpr(num_nodes):
                    if cutlass.const_expr(node != my_node):
                        slot: cutlass.Constexpr[int] = node if node < my_node else node - 1
                        pred = (remote_mask >> Int32(slot)) & Int32(1)
                        ret_idx = token_idx
                        if cutlass.const_expr(self.node_dedup):
                            if pred != Int32(0):
                                if dd_mode[slot] >= Int32(0):
                                    ret_idx = dd_row[slot, token_idx]
                        ret_row = ret_idx
                        if cutlass.const_expr(self.ret_phases == 2):
                            ret_row = (ret_idx % Int32(2)) * Int32(
                                self.phase_rows
                            ) + ret_idx // Int32(2)
                        addr = (
                            rem_base
                            + (Int64(slot * t_max) + Int64(ret_row)) * Int64(row_bytes)
                        )
                        remote_words.append((slot, ldg_b128_pred(addr, pred)))

                acc = [Float32(0.0) for _ in range(8)]
                for k in cutlass.range_constexpr(num_topk):
                    if ((local_mask >> Int32(k)) & Int32(1)) != Int32(0):
                        w = local_words[k]
                        for q in cutlass.range_constexpr(4):
                            lo, hi = bf16x2_to_f32x2(w[q])
                            acc[2 * q] = acc[2 * q] + lo
                            acc[2 * q + 1] = acc[2 * q + 1] + hi

                for slot, w in remote_words:
                    if ((remote_mask >> Int32(slot)) & Int32(1)) != Int32(0):
                        for q in cutlass.range_constexpr(4):
                            lo, hi = bf16x2_to_f32x2(w[q])
                            acc[2 * q] = acc[2 * q] + lo
                            acc[2 * q + 1] = acc[2 * q + 1] + hi

                out_addr = (
                    reduced_output.iterator.toint()
                    + Int64(token_idx) * Int64(reduced_output.stride[0]) * Int64(2)
                    + col_bytes
                )
                stg_b128_v4_raw(
                    out_addr,
                    f32x2_to_bf16x2(acc[0], acc[1]),
                    f32x2_to_bf16x2(acc[2], acc[3]),
                    f32x2_to_bf16x2(acc[4], acc[5]),
                    f32x2_to_bf16x2(acc[6], acc[7]),
                )
            else:
                load_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128,
                )
                # Node of every top-k slot (-1 for padding slots).
                slot_node = cute.make_rmem_tensor((num_topk,), cutlass.Int32)
                for k in cutlass.range_constexpr(num_topk):
                    e = Int32(topk_idx[token_idx, k])
                    node = Int32(-1)
                    if e >= Int32(0):
                        node = e // Int32(node_expert_count)
                    slot_node[k] = node

                acc = cute.make_rmem_tensor((hpt,), cutlass.Float32)
                for i in cutlass.range_constexpr(hpt):
                    acc[i] = Float32(0.0)

                # Local cells, ascending k.
                for k in cutlass.range_constexpr(num_topk):
                    if slot_node[k] == Int32(my_node):
                        src = cute.zipped_divide(
                            combine[token_idx, k, None], (hpt,),
                        )[(None,), (hidden_tile_idx,)]
                        term = cute.make_rmem_tensor((hpt,), cutlass.BFloat16)
                        cute.copy(load_atom, self._aligned(src), term)
                        for i in cutlass.range_constexpr(hpt):
                            acc[i] = acc[i] + Float32(term[i])

                # One partial per remote node, ascending node order.
                for node in cutlass.range_constexpr(num_nodes):
                    if cutlass.const_expr(node != my_node):
                        slot: cutlass.Constexpr[int] = node if node < my_node else node - 1
                        hits = Int32(0)
                        for k in cutlass.range_constexpr(num_topk):
                            if slot_node[k] == Int32(node):
                                hits = hits + Int32(1)
                        if hits > Int32(0):
                            ret_idx = token_idx
                            if cutlass.const_expr(self.node_dedup):
                                if dd_mode[slot] >= Int32(0):
                                    ret_idx = dd_row[slot, token_idx]
                            ret_row = ret_idx
                            if cutlass.const_expr(self.ret_phases == 2):
                                ret_row = (ret_idx % Int32(2)) * Int32(
                                    self.phase_rows
                                ) + ret_idx // Int32(2)
                            src = cute.zipped_divide(
                                remote_partial[slot, ret_row, None], (hpt,),
                            )[(None,), (hidden_tile_idx,)]
                            term = cute.make_rmem_tensor((hpt,), cutlass.BFloat16)
                            cute.copy(load_atom, self._aligned(src), term)
                            for i in cutlass.range_constexpr(hpt):
                                acc[i] = acc[i] + Float32(term[i])

                dst = cute.zipped_divide(
                    reduced_output[token_idx, None], (hpt,),
                )[(None,), (hidden_tile_idx,)]
                out = cute.make_rmem_tensor((hpt,), cutlass.BFloat16)
                out.store(acc.load().to(cutlass.BFloat16))
                cute.copy(
                    cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128,
                    ),
                    out,
                    self._aligned(dst),
                )
