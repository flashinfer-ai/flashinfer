# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM103 cluster-split KDA verify (ReplaySSM) and Q=1 decode CuTe-DSL kernel.

Splits the 128 value rows of each KDA head across a C-CTA thread-block cluster
(``C in {2, 4, 8}``) on SM103, keeping the recurrent state in registers across
all tokens in the verify window while a fifth warp computes per-channel decays
(either via fused ``f_b_proj`` MMA or from pre-projected raw gate logits) and
multicasts them over DSMEM.

In ReplaySSM verify mode (``replayssm=True``, ``2 <= T <= 16``), persistent
convolution and recurrent checkpoint states are read-only; the kernel writes
the per-token rolling convolution window and the four ReplaySSM history rings
(``rawv``, ``rawk``, ``log_g``, ``beta``), indexed either by committed
``state_slots`` or by request-scoped ``ring_indices``.
"""

from __future__ import annotations

import math
from functools import cache, partial
from typing import Any, Optional, Tuple

import torch

from ..cute_dsl.availability import is_cute_dsl_available, require_cute_dsl_arch

_HEAD_DIM = 128
_CONV_WIDTH = 4
_SUPPORTED_CLUSTERS = (2, 4, 8)
_SUPPORTED_LANES_PER_ROW = (8, 16, 32)
_DEFAULT_SCALE = _HEAD_DIM**-0.5

if is_cute_dsl_available():
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32
    from cutlass.cute.arch import store_async_dsmem

    from .kda_cluster_primitives import (
        alloc,
        at,
        copy_g2s,
        dot,
        float_bits,
        fma,
        launch,
        load_activation_bf16x4,
        load_activation_bf16x8,
        load_bf16x4,
        load_f32x4,
        load_staged,
        load_weight_bf16x8,
        mma_into,
        push_float,
        sigmoid,
        sigmoids,
        smem_words,
        store_evict_f32x4,
        store_f32x4,
        unpack_bf16,
        wait,
        warp_sum,
        zeros,
    )
else:
    cutlass = None  # type: ignore[assignment]
    BFloat16 = Float32 = Int32 = Int64 = Uint32 = Any  # type: ignore[assignment,misc]
    store_async_dsmem = None  # type: ignore[assignment]

    class _UnavailableCute:
        @staticmethod
        def _missing(fn):
            def _raise(*args, **kwargs):
                raise RuntimeError(
                    "KdaClusterSplit requires nvidia-cutlass-dsl (cutlass.cute)"
                )

            return _raise

        jit = _missing
        kernel = _missing

    cute = _UnavailableCute  # type: ignore[assignment]


def _advance(base, n):
    """Return ``base + n``, or ``base`` itself for a static zero ``n``."""
    return base + n if n else base


class KdaClusterSplit:
    """SM103 cluster-split KDA recurrence with optional fused ``f_b_proj`` and gated RMSNorm.

    Grid: ``(C, H, B_req)``, Block: 160 threads (4 recurrence warps + 1 gate warp),
    Cluster: ``(C, 1, 1)`` with ``C in {2, 4, 8}``.

    Args layout inside ``kernel(self, args)``:
        0: x            ``[M, 3*D]`` BF16 (mixed QKV)
        1: weights      ``[3, 4, D]`` FP32 (transposed conv weights)
        2: bias         ``[3*D]`` FP32 (unused dummy when ``has_bias=False``)
        3: conv_state   ``[S, 3*D, 3]`` BF16 (channel-first view)
        4: gate_input   ``[M, 128]`` BF16 ``f_a`` when ``fuse_fb_proj=True``,
                        else ``[M, D]`` BF16 pre-projected ``raw_gate``
        5: beta         ``[M, H]`` BF16 (stride-tolerant)
        6: a_log        ``[H]`` FP32
        7: dt_bias      ``[D]`` FP32
        8: slots        ``[B_req]`` Int32 (committed checkpoint slot, <0 is padding)
        9: state        ``[S, H, 128, 128]`` FP32 (recurrent state)
       10: output       ``[M, D]`` BF16
       11: onorm_g      ``[M, D]`` BF16 (output-norm gate)
       12: norm_weight  ``[128]`` FP32
       13: lower_bound  Float32 scalar (negative, e.g. ``-5.0``)
       14: scale        Float32 scalar (e.g. ``128**-0.5``)
       15: eps          Float32 scalar (RMSNorm epsilon)
       16: f_b_weight   ``[D, 128]`` BF16 (unused dummy when ``fuse_fb_proj=False``)
      When ``replayssm=True``:
       17: scratch_rows ``[B_req]`` Int32 (intermediate state rows for ``conv_window``)
       18: conv_window  ``[spec_rows, Qcap, 3*D, 3]`` BF16 (channel-first view)
       19: ring_rawv    ``[S_ring, H, L, 128]`` BF16
       20: ring_rawk    ``[S_ring, H, L, 128]`` BF16
       21: ring_g       ``[S_ring, H, L, 128]`` FP32
       22: ring_beta    ``[S_ring, H, L]`` FP32
       23: ring_indices ``[B_req]`` Int32 (ReplaySSM ring row when ``separate_ring_index=True``)
    """

    def __init__(
        self,
        heads: int,
        batch: int,
        gate_mode: int = 0,
        has_bias: bool = False,
        schedule: Tuple[int, ...] = (0, 0, 0),
        tokens: int = 1,
        replayssm: bool = False,
        fast_math: bool = False,
        separate_ring_index: bool = False,
        zero_slot_valid: bool = True,
        fuse_fb_proj: bool = True,
    ):
        if heads < 1:
            raise ValueError(f"heads must be >= 1, got {heads}")
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        limit = 16 if replayssm else 8
        if not 1 <= tokens <= limit:
            raise ValueError(
                f"KdaClusterSplit supports 1-{limit} tokens per request; got {tokens}"
            )
        if gate_mode not in (0, 1, 2):
            raise ValueError(f"gate_mode must be in (0, 1, 2); got {gate_mode}")

        self.replayssm = bool(replayssm)
        self.heads = int(heads)
        self.gate_mode = int(gate_mode)
        self.has_bias = bool(has_bias)
        self.fast_math = bool(fast_math)
        self.separate_ring_index = bool(separate_ring_index)
        self.zero_slot_valid = bool(zero_slot_valid)
        self.fuse_fb_proj = bool(fuse_fb_proj)

        early, lanes, self.occupancy, cluster, evict = (*schedule, 0, 0)[:5]
        self.early = bool(early)
        self.staged = early >= 2
        self.gate_staged = early == 3
        self.tokens = int(tokens)

        self.trigger_at_entry = batch == 1
        self.cluster = cluster or (8 if batch == 1 else 4)
        if self.cluster not in _SUPPORTED_CLUSTERS:
            raise ValueError(
                f"KdaClusterSplit requires cluster in {_SUPPORTED_CLUSTERS}; "
                f"got {self.cluster}"
            )
        if self.replayssm:
            if self.tokens <= 1:
                raise ValueError("replayssm=True requires tokens > 1")
            if self.gate_mode == 2:
                raise ValueError("replayssm=True does not support gate_mode=2")
            if self.early and (self.staged or self.tokens != self.cluster):
                raise ValueError(
                    "replayssm=True with early scheduling requires early=1 "
                    "(unstaged) and tokens == cluster"
                )
        if not self.fuse_fb_proj:
            if self.gate_mode != 0:
                raise ValueError("fuse_fb_proj=False requires gate_mode=0")
            if self.gate_staged:
                raise ValueError("gate_staged (early=3) requires fuse_fb_proj=True")
        if self.gate_mode == 2 and (self.early or cluster):
            raise ValueError("gate_mode=2 does not support early or explicit cluster")
        if self.tokens > 1 and (self.staged or self.gate_mode == 2):
            raise ValueError("tokens > 1 does not support staged state or gate_mode=2")

        self.lanes_per_row = lanes or (8 if batch <= 4 else 16)
        if self.lanes_per_row not in _SUPPORTED_LANES_PER_ROW:
            raise ValueError(
                f"lanes_per_row must be in {_SUPPORTED_LANES_PER_ROW}; "
                f"got {self.lanes_per_row}"
            )
        self.rows = _HEAD_DIM // self.cluster
        self.groups = _HEAD_DIM // self.lanes_per_row
        self.passes = (self.rows + self.groups - 1) // self.groups
        self.wave = min(4, self.passes) if self.staged else self.passes
        self.chunks = 32 // self.lanes_per_row
        if self.gate_staged and self.rows < 64:
            raise ValueError("gate_staged (early=3) requires cluster == 2 (rows >= 64)")
        self.evict = bool(evict)
        if self.evict and not self.staged:
            raise ValueError("evict requires staged state loading (early >= 2)")

        # Token-owned prologue when T == cluster in ReplaySSM verify: each CTA p
        # convolves, activates, and normalizes token p's q/k and multicasts via DSMEM.
        self.owned_tokens = self.replayssm and self.tokens == self.cluster

    @cute.jit
    def __call__(self, *args):
        grid = (self.cluster, self.heads, args[0].shape[0] // self.tokens)
        bound = dict(min_blocks_per_mp=self.occupancy) if self.occupancy else {}
        launch(self.kernel, args, grid, 160, self.cluster, **bound)

    @cute.kernel
    def kernel(self, args):
        x, weights, bias, conv_state, _gate_in, beta, a_log, dt_bias, slots = args[:9]
        state, output, gate, norm_weight, _lower_bound, scale, eps, _f_b_weight = args[
            9:17
        ]
        T: cutlass.Constexpr = self.tokens
        defer_norm_gate: cutlass.Constexpr = self.replayssm and T > 8
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_wait()
        thread, _, _ = cute.arch.thread_idx()
        partition, head, token = cute.arch.block_idx()

        if cutlass.const_expr(self.replayssm):
            request, token = token, token * T
            slot = slots[request]
            conv_slot, offset = slot, 0
            scratch_row = args[17][request]
            ring_slot = args[23][request] if self.separate_ring_index else slot
        elif cutlass.const_expr(T == 1):
            slot = slots[token]
            conv_slot, offset, writes = slot, 0, [slot]
        else:
            request, token = token, token * T
            offset = args[17][request] - 1
            slot, conv_slot = slots[request, offset], slots[request, 0]
            writes = [slots[request, t] for t in range(T)]

        padded = slot < 0 if (self.replayssm or self.zero_slot_valid) else slot <= 0
        if cutlass.const_expr(self.replayssm):
            padded = padded | (scratch_row < 0)
            if cutlass.const_expr(self.separate_ring_index):
                padded = padded | (ring_slot < 0)

        if padded:
            cute.arch.griddepcontrol_wait()
            if (partition == 0) & (thread < 128):
                for t in cutlass.range_constexpr(T):
                    output[_advance(token, t), head * 128 + thread] = BFloat16(0)
            cute.arch.griddepcontrol_launch_dependents()
        else:
            lane, warp = thread % 32, thread // 32
            group = thread // self.lanes_per_row
            group_lane = thread % self.lanes_per_row
            dim: cutlass.Constexpr = self.heads * 128
            value_base, qk_channel = partition * self.rows, head * 128 + thread
            value_channel = head * 128 + value_base + thread

            smem = cutlass.utils.SmemAllocator()
            shared_q, shared_k, shared_decay, shared_v, shared_o, reductions = (
                alloc(smem, Float32, size * T)
                for size in (128, 128, 128, self.rows, 128, 8)
            )
            barrier, gate_barrier = (smem.allocate(cutlass.Uint64, 8) for _ in range(2))
            qk_barrier = None
            if cutlass.const_expr(self.owned_tokens):
                qk_barrier = smem.allocate(cutlass.Uint64, 8)
            owned: cutlass.Constexpr = -(-T // self.cluster)
            if cutlass.const_expr(owned > 1):
                barrier = smem.allocate(8 * owned, 8)
                barrier = cute.recast_ptr(barrier, dtype=cutlass.Uint64)
            if cutlass.const_expr(self.staged):
                staged = alloc(smem, Float32, (self.rows, 128), align=128)
                state_barrier = smem.allocate(cutlass.Uint64, 8)
            gate_rows = None
            if cutlass.const_expr(self.gate_staged):
                gate_rows = alloc(smem, Uint32, (self.rows // 2, 32, 4), align=128)
            if cutlass.const_expr(self.trigger_at_entry):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(not self.early):
                self.setup(barrier, gate_barrier, partition, thread, qk_barrier)
                cute.arch.cluster_wait()
            if thread >= 128:
                if cutlass.const_expr(self.early):
                    cute.arch.cluster_arrive_relaxed()
                coords = (head, token, value_base, lane)
                self.gate_warp(args, shared_decay, gate_barrier, coords, gate_rows)

            if thread < 128:
                if cutlass.const_expr(self.early):
                    self.setup(barrier, gate_barrier, partition, thread, qk_barrier)
                page = lambda s: state[Int64(s), None, None, None]
                state_page = page(slot)
                conv_page = conv_state[Int64(conv_slot), None, None]
                state_row = lambda r, c, s=state_page: at(s, head, value_base + r, c)
                history = zeros((self.passes, self.chunks, 4), Float32)
                if cutlass.const_expr(self.staged):
                    if thread == 0:
                        cute.arch.mbarrier_init(state_barrier, 1)
                        cute.arch.mbarrier_init_fence()
                        size = self.rows * 512
                        cute.arch.mbarrier_arrive_and_expect_tx(state_barrier, size)
                        src, policy = state_row(0, 0), dict(evict_first=self.evict)
                        copy_g2s(staged.iterator, src, size, state_barrier, **policy)
                for p in cutlass.range_constexpr(0 if self.staged else self.passes):
                    row = p * self.groups + group
                    if row < self.rows:
                        for j in cutlass.range_constexpr(self.chunks):
                            column = 4 * (group_lane + self.lanes_per_row * j)
                            values = load_f32x4(state_row(row, column))
                            for e in cutlass.range_constexpr(4):
                                history[p, j, e] = values[e]
                taps = zeros((3, 3), BFloat16)
                coeff = zeros((3, 4), weights.element_type if self.early else Float32)
                accum = zeros(3 * T, Float32)
                for s in cutlass.range_constexpr(3):
                    channel = value_channel if s == 2 else qk_channel
                    if (s != 2) | (thread < self.rows):
                        for t in cutlass.range_constexpr(3):
                            taps[s, t] = conv_page[s * dim + channel, offset + t]
                        for t in cutlass.range_constexpr(4):
                            coeff[s, t] = weights[s, t, channel]
                        if cutlass.const_expr(self.has_bias):
                            accum[s] = bias[s * dim + channel]
                            for t in cutlass.range_constexpr(1, T):
                                accum[3 * t + s] = accum[s]
                nw = norm_weight[thread]

                def factors(t):
                    r = lambda i: reductions[8 * t + i]
                    qn = (r(0) + r(2)) + (r(1) + r(3))
                    kn = (r(4) + r(6)) + (r(5) + r(7))
                    fq = cute.math.rsqrt(qn + 1.0e-6, fastmath=True) * scale
                    return fq, cute.math.rsqrt(kn + 1.0e-6, fastmath=True)

                if cutlass.const_expr(self.owned_tokens):
                    betas, gates, inputs = self.owned_prologue(
                        args,
                        (token, ring_slot, scratch_row, partition, head, thread, lane),
                        (taps, coeff, dim, qk_channel, value_channel, value_base),
                        (shared_q, shared_k, shared_v, reductions, qk_barrier),
                    )
                else:
                    cute.arch.griddepcontrol_wait()
                    inputs = cute.make_rmem_tensor(3 * T, BFloat16)
                    betas, gates = [], []
                    for t in cutlass.range_constexpr(T):
                        row = _advance(token, t)
                        inputs[3 * t], inputs[3 * t + 1] = (
                            x[row, qk_channel],
                            x[row, dim + qk_channel],
                        )
                        inputs[3 * t + 2] = BFloat16(0)
                        if cutlass.const_expr(t == T - 1):
                            if thread < self.rows:
                                for u in cutlass.range_constexpr(T):
                                    channel = 2 * dim + value_channel
                                    inputs[3 * u + 2] = x[_advance(token, u), channel]
                        if cutlass.const_expr(self.early):
                            betas.append(beta[row, head])
                            if cutlass.const_expr(not defer_norm_gate):
                                gates.append(gate[row, qk_channel])
                        else:
                            betas.append(Float32(beta[row, head]))
                            if cutlass.const_expr(not defer_norm_gate):
                                gates.append(Float32(gate[row, qk_channel]))
                    cute.arch.griddepcontrol_launch_dependents()

                    vs, squares, qks = [], [], []
                    for t in cutlass.range_constexpr(T):
                        for s in cutlass.range_constexpr(3):
                            if cutlass.const_expr(self.replayssm):
                                values = [
                                    Float32(taps[s, t + i])
                                    if t + i < 3
                                    else Float32(inputs[3 * (t + i - 3) + s])
                                    for i in range(4)
                                ]
                                conv_acc = fma(
                                    values[0],
                                    Float32(coeff[s, 0]),
                                    values[1] * Float32(coeff[s, 1]),
                                )
                                for i in cutlass.range_constexpr(2, 4):
                                    conv_acc = fma(
                                        values[i], Float32(coeff[s, i]), conv_acc
                                    )
                                if cutlass.const_expr(self.has_bias):
                                    conv_acc = conv_acc + accum[3 * t + s]
                                accum[3 * t + s] = conv_acc
                            else:
                                for i in cutlass.range_constexpr(4):
                                    w = t + i
                                    term = (
                                        taps[s, w] if w < 3 else inputs[3 * (w - 3) + s]
                                    )
                                    term = Float32(term)
                                    cf = coeff[s, i]
                                    if cutlass.const_expr(self.early):
                                        cf = Float32(cf)
                                    acc = accum[3 * t + s]
                                    accum[3 * t + s] = fma(
                                        term, cf, acc, ftz=self.fast_math
                                    )
                    act = lambda i, value: self.activation(value)
                    if cutlass.const_expr(T > 1 and not self.fast_math):
                        raw = [accum[i] for i in range(3 * T)] + betas + gates
                        act = partial(
                            lambda batch_v, i, value: batch_v[i], sigmoids(raw)
                        )
                    for t in cutlass.range_constexpr(T):
                        q = accum[3 * t] * act(3 * t, accum[3 * t])
                        k = accum[3 * t + 1] * act(3 * t + 1, accum[3 * t + 1])
                        v = accum[3 * t + 2] * act(3 * t + 2, accum[3 * t + 2])
                        betas[t] = act(3 * T + t, Float32(betas[t]))
                        if cutlass.const_expr(not defer_norm_gate):
                            gates[t] = act(4 * T + t, Float32(gates[t]))
                        if cutlass.const_expr(self.replayssm):
                            if partition == 0:
                                args[20][Int64(ring_slot), head, t, thread] = BFloat16(
                                    k
                                )
                                if thread == 0:
                                    args[22][Int64(ring_slot), head, t] = betas[t]
                            if thread < self.rows:
                                args[19][
                                    Int64(ring_slot), head, t, value_base + thread
                                ] = BFloat16(v)
                            for section in cutlass.range_constexpr(3):
                                channel = value_channel if section == 2 else qk_channel
                                writer = (
                                    thread < self.rows
                                    if section == 2
                                    else partition == 0
                                )
                                if writer:
                                    for i in cutlass.range_constexpr(3):
                                        index = t + i + 1
                                        value = (
                                            taps[section, index]
                                            if index < 3
                                            else inputs[3 * (index - 3) + section]
                                        )
                                        args[18][
                                            Int64(scratch_row),
                                            t,
                                            section * dim + channel,
                                            i,
                                        ] = value
                        shared_q[_advance(thread, 128 * t)] = q
                        shared_k[_advance(thread, 128 * t)] = k
                        vs.append(v)
                        qks += [q, k]
                        if cutlass.const_expr(t == T - 1):
                            if thread < self.rows:
                                for u in cutlass.range_constexpr(T):
                                    shared_v[_advance(thread, self.rows * u)] = vs[u]
                        squares += [warp_sum(q * q), warp_sum(k * k)]
                        if cutlass.const_expr(t == T - 1):
                            if lane == 0:
                                for u in cutlass.range_constexpr(T):
                                    reductions[_advance(warp, 8 * u)] = squares[2 * u]
                                    reductions[_advance(warp + 4, 8 * u)] = squares[
                                        2 * u + 1
                                    ]
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)

                    if cutlass.const_expr(T > 1):
                        for t in cutlass.range_constexpr(T):
                            fq, fk = factors(t)
                            shared_q[128 * t + thread] = qks[2 * t] * fq
                            shared_k[128 * t + thread] = qks[2 * t + 1] * fk
                        cute.arch.barrier(barrier_id=1, number_of_threads=128)

                def operands(t):
                    fq, fk = factors(t) if T == 1 else (None, None)
                    if cutlass.const_expr(t == 0 and self.owned_tokens):
                        wait(qk_barrier)
                    qr = cute.make_rmem_tensor((self.chunks, 4), Float32)
                    kr = cute.make_rmem_tensor((self.chunks, 4), Float32)
                    for j in cutlass.range_constexpr(self.chunks):
                        column = 4 * (group_lane + self.lanes_per_row * j)
                        q4 = load_f32x4(
                            _advance(shared_q.iterator, 128 * t) + column, shared=True
                        )
                        k4 = load_f32x4(
                            _advance(shared_k.iterator, 128 * t) + column, shared=True
                        )
                        for e in cutlass.range_constexpr(4):
                            qr[j, e] = q4[e] * fq if T == 1 else q4[e]
                            kr[j, e] = k4[e] * fk if T == 1 else k4[e]
                    if cutlass.const_expr(t == 0):
                        wait(gate_barrier)
                    decays = []
                    for j in cutlass.range_constexpr(self.chunks):
                        column = 4 * (group_lane + self.lanes_per_row * j)
                        decay_ptr = _advance(shared_decay.iterator, 128 * t) + column
                        decays.append(load_f32x4(decay_ptr, shared=True))
                    values = shared_v
                    if cutlass.const_expr(T > 1):
                        pointer = shared_v.iterator + self.rows * t
                        values = cute.make_tensor(pointer, cute.make_layout(self.rows))
                    return kr, qr, decays, values, betas[t]

                ready = operands(0)
                for t in cutlass.range_constexpr(T):
                    current, ready = ready, operands(t + 1) if t + 1 < T else None
                    dots = cute.make_rmem_tensor(self.passes, Float32)
                    if cutlass.const_expr(self.staged):
                        wait(state_barrier)
                    source = staged if self.staged else None
                    owner, bar = t % self.cluster, _advance(barrier, t // self.cluster)
                    for start in cutlass.range_constexpr(0, self.passes, self.wave):
                        stop = min(start + self.wave, self.passes)
                        lanes = (group, group_lane)
                        self.update(
                            history, dots, current, lanes, (start, stop), source
                        )
                        # In early mode, wait for peer barrier initialization before the
                        # first DSMEM send; owned_prologue already waited before q/k sends.
                        first_send: cutlass.Constexpr = (
                            start == 0 and t == 0 and not self.owned_tokens
                        )
                        if cutlass.const_expr(self.early and first_send):
                            cute.arch.cluster_wait()
                        for p in cutlass.range_constexpr(start, stop):
                            row = p * self.groups + group
                            send = (row < self.rows) & (group_lane == 0)
                            if cutlass.const_expr(T > 1):
                                position = self.output_position(value_base + row)
                                dst = _advance(shared_o.iterator, 128 * t) + position
                                push_float(dst, dots[p], bar, owner, when=send)
                            elif send:
                                position = self.output_position(value_base + row)
                                dst = shared_o.iterator + position
                                store_async_dsmem(dst, float_bits(dots[p]), bar, owner)
                        if cutlass.const_expr(not self.replayssm):
                            rows = partial(state_row, s=page(writes[t]))
                            if cutlass.const_expr(T == 1):
                                when = None
                            elif cutlass.const_expr(self.zero_slot_valid):
                                when = writes[t] >= 0
                            else:
                                when = writes[t] > 0
                            self.store_rows(history, rows, (start, stop), lanes, when)

                if (thread < self.rows) & (not self.replayssm):
                    channel = 2 * dim + value_channel
                    window = (
                        taps[2, 1],
                        taps[2, 2],
                        *(inputs[3 * t + 2] for t in range(T)),
                    )
                    for i, value in enumerate(window):
                        conv_page[channel, i] = value

                if cutlass.const_expr(defer_norm_gate):
                    for u in cutlass.range_constexpr(owned):
                        owned_token = partition + u * self.cluster
                        if owned_token < T:
                            wait(barrier + u)
                            gate_raw = Float32(gate[token + owned_token, qk_channel])
                            gate_value = self.activation(gate_raw)
                            result = self.output_norm(
                                shared_o, owned_token, thread, lane, nw, gate_value, eps
                            )
                            output[token + owned_token, qk_channel] = BFloat16(result)
                else:
                    for t in cutlass.range_constexpr(T):
                        if partition == t % self.cluster:
                            wait(_advance(barrier, t // self.cluster))
                            result = self.output_norm(
                                shared_o, t, thread, lane, nw, gates[t], eps
                            )
                            output[_advance(token, t), qk_channel] = BFloat16(result)
                            if cutlass.const_expr(t == 0 and not self.replayssm):
                                for section in cutlass.range_constexpr(2):
                                    channel = section * dim + qk_channel
                                    window = (taps[section, 1], taps[section, 2])
                                    window += tuple(
                                        inputs[3 * u + section] for u in range(T)
                                    )
                                    for i, value in enumerate(window):
                                        conv_page[channel, i] = value

    @cute.jit
    def activation(self, value):
        if cutlass.const_expr(self.fast_math):
            return cute.arch.rcp_approx(
                Float32(1) + cute.math.exp(-value, fastmath=True)
            )
        return sigmoid(value, self.fast_math)

    @cute.jit
    def owned_prologue(self, args, ids, conv, shared):
        """Token-owned prologue (ReplaySSM, ``T == cluster``)."""
        T: cutlass.Constexpr = self.tokens
        x, bias, beta, gate, scale = args[0], args[2], args[5], args[11], args[14]
        token, ring_slot, scratch_row, own, head, thread, lane = ids
        taps, coeff, dim, qk_channel, value_channel, value_base = conv
        shared_q, shared_k, shared_v, reductions, qk_barrier = shared
        warp = thread // 32
        cute.arch.griddepcontrol_wait()
        window = cute.make_rmem_tensor((2, 4), BFloat16)
        for i in cutlass.range_constexpr(4):
            position = own + (i - 3)
            for s in cutlass.range_constexpr(2):
                value = taps[s, 2]
                if position == -3:
                    value = taps[s, 0]
                if position == -2:
                    value = taps[s, 1]
                if position >= 0:
                    value = x[token + position, s * dim + qk_channel]
                window[s, i] = value
        inputs = cute.make_rmem_tensor(3 * T, BFloat16)
        inputs.fill(0)
        if thread < self.rows:
            for u in cutlass.range_constexpr(T):
                inputs[3 * u + 2] = x[_advance(token, u), 2 * dim + value_channel]
        raw = [Float32(beta[_advance(token, t), head]) for t in range(T)]
        raw += [Float32(gate[token + own, qk_channel])]
        raw += [Float32(beta[token + own, head])]
        cute.arch.griddepcontrol_launch_dependents()

        def convolve(values, s):
            acc_v = fma(
                values[0], Float32(coeff[s, 0]), values[1] * Float32(coeff[s, 1])
            )
            for i in cutlass.range_constexpr(2, 4):
                acc_v = fma(values[i], Float32(coeff[s, i]), acc_v)
            if cutlass.const_expr(self.has_bias):
                channel = value_channel if s == 2 else qk_channel
                if (s != 2) | (thread < self.rows):
                    acc_v = acc_v + bias[s * dim + channel]
            return acc_v

        acc = [convolve([Float32(window[s, i]) for i in range(4)], s) for s in range(2)]
        for t in cutlass.range_constexpr(T):
            values = [
                taps[2, t + i] if t + i < 3 else inputs[3 * (t + i - 3) + 2]
                for i in range(4)
            ]
            values = [Float32(value) for value in values]
            acc.append(convolve(values, 2))
        raw = acc + raw
        if cutlass.const_expr(self.fast_math):
            act = [self.activation(v) for v in raw]
        else:
            act = sigmoids(raw)
        q, k = acc[0] * act[0], acc[1] * act[1]
        betas = [act[2 + T + t] for t in range(T)]
        args[20][Int64(ring_slot), head, own, thread] = BFloat16(k)
        if thread == 0:
            args[22][Int64(ring_slot), head, own] = act[3 + 2 * T]
        for section in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(3):
                channel = section * dim + qk_channel
                args[18][Int64(scratch_row), own, channel, i] = window[section, i + 1]
        if thread < self.rows:
            for t in cutlass.range_constexpr(T):
                v = acc[2 + t] * act[2 + t]
                args[19][Int64(ring_slot), head, t, value_base + thread] = BFloat16(v)
                shared_v[_advance(thread, self.rows * t)] = v
                for i in cutlass.range_constexpr(3):
                    index = t + i + 1
                    value = taps[2, index] if index < 3 else inputs[3 * (index - 3) + 2]
                    channel = 2 * dim + value_channel
                    args[18][Int64(scratch_row), t, channel, i] = value
        squares = (warp_sum(q * q), warp_sum(k * k))
        if lane == 0:
            reductions[warp], reductions[warp + 4] = squares
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        r = lambda i: reductions[i]
        qn = (r(0) + r(2)) + (r(1) + r(3))
        kn = (r(4) + r(6)) + (r(5) + r(7))
        fq = cute.math.rsqrt(qn + 1.0e-6, fastmath=True) * scale
        fk = cute.math.rsqrt(kn + 1.0e-6, fastmath=True)
        normalized = ((shared_q, q * fq), (shared_k, k * fk))
        if cutlass.const_expr(self.early):
            cute.arch.cluster_wait()
        for rank in cutlass.range_constexpr(self.cluster):
            for target, value in normalized:
                pointer = target.iterator + 128 * own + thread
                store_async_dsmem(pointer, float_bits(value), qk_barrier, rank)
        return betas, [act[2 + 2 * T]] * T, inputs

    @cute.jit
    def output_norm(self, shared_o, token, thread, lane, weight, gate, eps):
        row = shared_o.iterator + 128 * token
        raw_o = shared_o[128 * token + self.output_position(thread)]
        sums = cute.make_rmem_tensor(4, Float32)
        for g in cutlass.range_constexpr(4):
            base = lane % 8 * 16 + g * 4
            o4 = load_f32x4(row + base, shared=True)
            s0, s1, s2, s3 = (o * o for o in o4)
            sums[g] = warp_sum((s0 + s2) + (s1 + s3), 8)
        sumsq = (sums[0] + sums[2]) + (sums[1] + sums[3])
        rstd = cute.math.rsqrt(sumsq * (1.0 / 128) + eps, fastmath=True)
        return raw_o * rstd * weight * gate

    @cute.jit
    def store_rows(self, history, state_row, span, lanes, when=None):
        (start, stop), (group, group_lane) = span, lanes
        for p in cutlass.range_constexpr(start, stop):
            row = p * self.groups + group
            if cutlass.const_expr(when is not None):
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (group_lane + self.lanes_per_row * j)
                    values = [history[p, j, e] for e in range(4)]
                    pointer = state_row(row % self.rows, column)
                    store_f32x4(pointer, values, when=when & (row < self.rows))
            elif row < self.rows:
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (group_lane + self.lanes_per_row * j)
                    pointer = state_row(row, column)
                    row_values = [history[p, j, e] for e in range(4)]
                    if cutlass.const_expr(self.evict):
                        store_evict_f32x4(pointer, row_values)
                    else:
                        store_f32x4(pointer, row_values)

    @cute.jit
    def update(self, history, dots, operands, lanes, span, staged):
        kr, qr, decays, shared_v, beta = operands
        (group, lane), (start, stop) = lanes, span
        if cutlass.const_expr(staged is not None):
            for p in cutlass.range_constexpr(start, stop):
                row = (p * self.groups + group) % self.rows
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (lane + self.lanes_per_row * j)
                    values = load_staged(staged.iterator + (row * 128 + column))
                    for e in cutlass.range_constexpr(4):
                        history[p, j, e] = values[e]
        for p in cutlass.range_constexpr(start, stop):
            for j in cutlass.range_constexpr(self.chunks):
                for e in cutlass.range_constexpr(4):
                    history[p, j, e] *= decays[j][e]
            dots[p] = self.row_dot(history, kr, p)
        for shift in reversed(range(self.lanes_per_row.bit_length() - 1)):
            for p in cutlass.range_constexpr(start, stop):
                dots[p] += cute.arch.shuffle_sync_bfly(dots[p], 1 << shift)
        for p in cutlass.range_constexpr(start, stop):
            safe_row = (p * self.groups + group) % self.rows
            v_new = (shared_v[safe_row] - dots[p]) * beta
            for j in cutlass.range_constexpr(self.chunks):
                for e in cutlass.range_constexpr(4):
                    history[p, j, e] = fma(
                        kr[j, e], v_new, history[p, j, e], ftz=self.fast_math
                    )
            dots[p] = self.row_dot(history, qr, p)
        for shift in reversed(range(self.lanes_per_row.bit_length() - 1)):
            for p in cutlass.range_constexpr(start, stop):
                dots[p] += cute.arch.shuffle_sync_bfly(dots[p], 1 << shift)

    @cute.jit
    def gate_warp(self, args, shared_decay, barrier, coords, staged_rows):
        """Warp 4: compute per-channel decays (fused ``f_b_proj`` or direct raw gate),
        write ReplaySSM ``g`` ring, and DSMEM-multicast decays to all cluster peers."""
        gate_input, a_log, dt_bias, lower_bound, weight = (
            args[i] for i in (4, 6, 7, 13, 16)
        )
        head, token, value_base, lane = coords
        rows, mode = self.rows, self.gate_mode
        per: cutlass.Constexpr = max(1, rows // 32)
        a = a_log[head]

        if cutlass.const_expr(not self.fuse_fb_proj):
            request = token // self.tokens
            if cutlass.const_expr(self.replayssm):
                ring_slot = Int64(
                    args[23][request] if self.separate_ring_index else args[8][request]
                )
            dt_direct = [Float32(0) for _ in range(per)]
            for r in cutlass.range_constexpr(per):
                feat = lane + 32 * r
                if feat < rows:
                    dt_direct[r] = dt_bias[head * 128 + value_base + feat]
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early):
                cute.arch.cluster_wait()
            a_exp = cute.math.exp(a, fastmath=True)
            for t in cutlass.range_constexpr(self.tokens):
                row_idx = _advance(token, t)
                for r in cutlass.range_constexpr(per):
                    feat = lane + 32 * r
                    if feat < rows:
                        ch = value_base + feat
                        raw_g = Float32(gate_input[row_idx, head * 128 + ch])
                        gate_v = self.activation(a_exp * (raw_g + dt_direct[r]))
                        log_decay = lower_bound * gate_v
                        decay_bits = float_bits(cute.math.exp(log_decay, fastmath=True))
                        if cutlass.const_expr(self.replayssm):
                            args[21][ring_slot, head, t, ch] = log_decay
                        pointer = shared_decay.iterator + (t * 128 + ch)
                        for rank in cutlass.range_constexpr(self.cluster):
                            store_async_dsmem(pointer, decay_bits, barrier, rank)
            return

        f_a = gate_input
        if cutlass.const_expr(mode == 2):
            feature = lane % rows
            row = head * 128 + value_base + feature
            wr = [load_weight_bf16x8(at(weight, row, 8 * i)) for i in range(16)]
            dt = dt_bias[row]
            cute.arch.griddepcontrol_wait()
            partial_arr = cute.make_rmem_tensor(16, Float32)
            for i in cutlass.range_constexpr(16):
                a0 = load_activation_bf16x4(at(f_a, token, 8 * i))
                a1 = load_activation_bf16x4(at(f_a, token, 8 * i + 4))
                av = (*a0, *a1)
                acc = Float32(0)
                for e in cutlass.range_constexpr(4):
                    x0, x1 = unpack_bf16(av[e])
                    w0, w1 = unpack_bf16(wr[i][e])
                    acc = fma(x0, w0, acc)
                    acc = fma(x1, w1, acc)
                partial_arr[i] = acc
            for shift in cutlass.range_constexpr(3, -1, -1):
                for i in cutlass.range_constexpr(1 << shift):
                    partial_arr[i] += partial_arr[i | (1 << shift)]
            raw_g = [Float32(BFloat16(partial_arr[0]))]
            dt = [dt]
        else:
            tiles: cutlass.Constexpr = rows // 16
            chains: cutlass.Constexpr = 4 if mode == 1 else 1
            group, quarter = lane >> 2, lane & 3
            feature = 16 * (quarter >> 1) + group + 8 * (quarter & 1)
            dt = [Float32(0) for _ in range(per)]
            if cutlass.const_expr(self.tokens > 1):
                token += group % self.tokens
                features = [
                    16 * (i // 2) + group + 8 * (i % 2) for i in range(rows // 8)
                ]
                dt = [dt_bias[head * 128 + value_base + f] for f in features]
            for r in cutlass.range_constexpr(per if self.tokens == 1 else 0):
                if feature + 32 * r < rows:
                    dt[r] = dt_bias[head * 128 + value_base + 32 * r + feature]
            wide: cutlass.Constexpr = per >= 2
            wr = cute.make_rmem_tensor((tiles, 8, 4), Uint32)
            if cutlass.const_expr(staged_rows is not None):
                for tile in cutlass.range_constexpr(tiles):
                    row = head * 128 + value_base + 16 * tile + group
                    for chunk in cutlass.range_constexpr(4):
                        col = 32 * chunk + 8 * quarter
                        for half in cutlass.range_constexpr(2):
                            slot_s = staged_rows[
                                (tile * 4 + chunk) * 2 + half, lane, None
                            ]
                            source = at(weight, row + 8 * half, col)
                            copy_g2s(slot_s.iterator, source)
                cute.arch.cp_async_commit_group()
            else:
                for tile in cutlass.range_constexpr(tiles):
                    row = head * 128 + value_base + 16 * tile + group
                    for chunk in cutlass.range_constexpr(4 if wide else 8):
                        if cutlass.const_expr(wide):
                            col = 32 * chunk + 8 * quarter
                            low = load_weight_bf16x8(at(weight, row, col))
                            high = load_weight_bf16x8(at(weight, row + 8, col))
                            self.split_pairs(wr, tile, chunk, low, high)
                        else:
                            col = 16 * chunk + 4 * quarter
                            low = load_bf16x4(at(weight, row, col))
                            high = load_bf16x4(at(weight, row + 8, col))
                            wr[tile, chunk, 0], wr[tile, chunk, 2] = low
                            wr[tile, chunk, 1], wr[tile, chunk, 3] = high
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(wide):
                pairs = [
                    load_activation_bf16x8(at(f_a, token, 32 * c + 8 * quarter))
                    for c in range(4)
                ]
                ar = [pairs[c // 2][2 * (c % 2) : 2 * (c % 2) + 2] for c in range(8)]
            else:
                ar = [
                    load_activation_bf16x4(at(f_a, token, 16 * c + 4 * quarter))
                    for c in range(8)
                ]
            if cutlass.const_expr(staged_rows is not None):
                cute.arch.cp_async_wait_group(0)
                for tile in cutlass.range_constexpr(tiles):
                    for chunk in cutlass.range_constexpr(4):
                        copy = (tile * 4 + chunk) * 2
                        low = smem_words(staged_rows[copy, lane, None].iterator)
                        high = smem_words(staged_rows[copy + 1, lane, None].iterator)
                        self.split_pairs(wr, tile, chunk, low, high)
            acc = zeros((chains, tiles, 4), Float32)
            for chunk in cutlass.range_constexpr(8):
                chain: cutlass.Constexpr = chunk // 2 if mode == 1 else 0
                for tile in cutlass.range_constexpr(tiles):
                    wa = tuple(wr[tile, chunk, e] for e in range(4))
                    mma_into(acc[chain, tile, None], wa, ar[chunk], bf16=True)
            if cutlass.const_expr(self.tokens > 1):
                gates = (a, lower_bound, dt, features)
                targets = (shared_decay, barrier, value_base)
                request = token // self.tokens
                if cutlass.const_expr(self.early):
                    cute.arch.cluster_wait()
                self.multicast(acc, gates, targets, lane, args, head, request, 0)
                if cutlass.const_expr(self.tokens > 8):
                    second = request * self.tokens + 8 + group % (self.tokens - 8)
                    if cutlass.const_expr(wide):
                        pairs = [
                            load_activation_bf16x8(
                                at(f_a, second, 32 * c + 8 * quarter)
                            )
                            for c in range(4)
                        ]
                        ar = [
                            pairs[c // 2][2 * (c % 2) : 2 * (c % 2) + 2]
                            for c in range(8)
                        ]
                    else:
                        ar = [
                            load_activation_bf16x4(
                                at(f_a, second, 16 * c + 4 * quarter)
                            )
                            for c in range(8)
                        ]
                    tail = zeros((chains, tiles, 4), Float32)
                    for chunk in cutlass.range_constexpr(8):
                        chain: cutlass.Constexpr = chunk // 2 if mode == 1 else 0
                        for tile in cutlass.range_constexpr(tiles):
                            wa = tuple(wr[tile, chunk, e] for e in range(4))
                            mma_into(tail[chain, tile, None], wa, ar[chunk], bf16=True)
                    self.multicast(tail, gates, targets, lane, args, head, request, 8)
                return
            raw_g = []
            for r in cutlass.range_constexpr(per):
                partial_arr = cute.make_rmem_tensor(chains, Float32)
                for chain in cutlass.range_constexpr(chains):
                    selected = acc[chain, 2 * r, 0]
                    if quarter & 1:
                        selected = acc[chain, 2 * r, 2]
                    if cutlass.const_expr(tiles > 2 * r + 1):
                        if quarter >> 1:
                            selected = acc[chain, 2 * r + 1, 0]
                            if quarter & 1:
                                selected = acc[chain, 2 * r + 1, 2]
                    partial_arr[chain] = selected
                value = partial_arr[0]
                if cutlass.const_expr(mode == 1):
                    value = Float32(0) + (
                        ((value + partial_arr[1]) + partial_arr[2]) + partial_arr[3]
                    )
                raw_g.append(Float32(BFloat16(value)))

        decay = []
        for r in cutlass.range_constexpr(per):
            gate_v = cute.math.exp(a, fastmath=True) * (raw_g[r] + dt[r])
            gate_v = self.activation(gate_v)
            decay.append(cute.math.exp(lower_bound * gate_v, fastmath=True))
        packets: cutlass.Constexpr = rows // 4
        packet, destination = lane % packets, lane // packets
        values = cute.make_rmem_tensor(4, Float32)
        for e in cutlass.range_constexpr(4):
            source = 4 * packet + e
            if cutlass.const_expr(per == 2):
                feature = source & 31
                source = (feature & 7) << 2 | (feature >> 4) << 1 | feature >> 3 & 1
                low = cute.arch.shuffle_sync(decay[0], source)
                high = cute.arch.shuffle_sync(decay[1], source)
                values[e] = low
                if packet >= 8:
                    values[e] = high
            elif cutlass.const_expr(per > 2):
                feature = source & 31
                source = (feature & 7) << 2 | (feature >> 4) << 1 | feature >> 3 & 1
                shuffled = [cute.arch.shuffle_sync(d, source) for d in decay]
                values[e] = shuffled[0]
                for r in cutlass.range_constexpr(1, per):
                    if packet >> 3 == r:
                        values[e] = shuffled[r]
            else:
                if cutlass.const_expr(mode != 2):
                    source = (source & 7) << 2 | (source >> 4) << 1 | source >> 3 & 1
                values[e] = cute.arch.shuffle_sync(decay[0], source)
        offset = shared_decay.iterator + value_base + 4 * packet
        pointer = cute.make_ptr(
            Float32, offset.llvm_ptr, cute.AddressSpace.smem, assumed_align=16
        )
        words = tuple(float_bits(values[e]) for e in range(4))
        if cutlass.const_expr(self.early):
            cute.arch.cluster_wait()
        store_async_dsmem(pointer, words, barrier, destination)

    @cute.jit
    def multicast(self, acc, gates, targets, lane, args, head, request, token_base):
        (a, lower_bound, dt, features), (shared_decay, barrier, value_base) = (
            gates,
            targets,
        )
        quarter = lane & 3
        if cutlass.const_expr(self.replayssm):
            ring_slot = Int64(
                args[23][request] if self.separate_ring_index else args[8][request]
            )
        for i in cutlass.range_constexpr(len(features)):
            tile, e = i // 2, (i % 2) * 2
            for column in cutlass.range_constexpr(2):
                value = acc[0, tile, e + column]
                if cutlass.const_expr(self.gate_mode == 1):
                    parts = [acc[c, tile, e + column] for c in range(4)]
                    value = Float32(0) + (((value + parts[1]) + parts[2]) + parts[3])
                raw_g = Float32(BFloat16(value))
                gate_v = cute.math.exp(a, fastmath=True) * (raw_g + dt[i])
                gate_v = self.activation(gate_v)
                log_decay = lower_bound * gate_v
                decay = float_bits(cute.math.exp(log_decay, fastmath=True))
                token = token_base + 2 * quarter + column
                offset = token * 128 + value_base + features[i]
                pointer = shared_decay.iterator + offset
                if token < self.tokens:
                    if cutlass.const_expr(self.replayssm):
                        args[21][ring_slot, head, token, value_base + features[i]] = (
                            log_decay
                        )
                    for rank in cutlass.range_constexpr(self.cluster):
                        store_async_dsmem(pointer, decay, barrier, rank)

    @staticmethod
    def split_pairs(wr, tile, chunk, low, high):
        for h in range(2):
            c = 2 * chunk + h
            wr[tile, c, 0], wr[tile, c, 2] = low[2 * h : 2 * h + 2]
            wr[tile, c, 1], wr[tile, c, 3] = high[2 * h : 2 * h + 2]

    @cute.jit
    def setup(self, barrier, gate_barrier, partition, thread, qk_barrier=None):
        tokens, cluster = self.tokens, self.cluster
        owned = [(barrier, partition == 0, 512)]
        if cutlass.const_expr(tokens > 1):
            owned = [
                (barrier + k, partition + k * cluster < tokens, 512)
                for k in range(-(-tokens // cluster))
            ]
        armed = (*owned, (gate_barrier, True, 512 * tokens))
        if cutlass.const_expr(qk_barrier is not None):
            armed += ((qk_barrier, True, 1024 * tokens),)
        for bar, cta, size in armed:
            if cta & (thread == 0):
                cute.arch.mbarrier_init(bar, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bar, size)
                cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

    @cute.jit
    def row_dot(self, history, vector, p):
        partial_arr = cute.make_rmem_tensor(self.chunks, Float32)
        for j in cutlass.range_constexpr(self.chunks):
            row = (history[p, j, e] for e in range(4))
            partial_arr[j] = dot(
                row, (vector[j, e] for e in range(4)), ftz=self.fast_math
            )
        for shift in cutlass.range_constexpr(self.chunks.bit_length() - 2, -1, -1):
            for j in cutlass.range_constexpr(1 << shift):
                partial_arr[j] += partial_arr[j + (1 << shift)]
        return partial_arr[0]

    @cute.jit
    def output_position(self, row: Int32):
        return ((row & 7) << 4) | ((row >> 5) << 2) | ((row & 31) >> 3)


def _cute_deps():
    """Lazily resolve CuTe DSL runtime helpers so CPU callers remain importable."""
    if not is_cute_dsl_available():
        raise ImportError("KdaClusterSplit requires nvidia-cutlass-dsl (cutlass.cute)")
    import cutlass as _cutlass
    import cutlass.cute as _cute
    from cutlass.cute.runtime import make_fake_stream

    from .kda_cluster_primitives import (
        current_stream,
        make_fake_cute_tensor,
        tensor_layout,
        to_cute,
    )

    return (
        _cutlass,
        _cute,
        make_fake_stream,
        make_fake_cute_tensor,
        tensor_layout,
        current_stream,
        to_cute,
    )


def _require_sm103(device: torch.device) -> None:
    if device.type != "cuda":
        raise NotImplementedError(
            f"SM103 cluster-split KDA requires a CUDA SM103 device, got {device}"
        )
    cap = torch.cuda.get_device_capability(device)
    if cap != (10, 3):
        raise NotImplementedError(
            f"SM103 cluster-split KDA requires compute capability (10, 3), got {cap}"
        )
    require_cute_dsl_arch(device)


def decode_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert depthwise conv weight into contiguous FP32 ``[3, 4, D]``.

    Accepts ``[3 * D, 1, 4]`` (PyTorch ``Conv1d.weight``), ``[3 * D, 4]``, or
    already-transposed ``[3, 4, D]``.
    """
    w = weight.detach()
    if w.ndim == 3 and w.shape[0] == 3 and w.shape[1] == _CONV_WIDTH:
        dim = w.shape[2]
        if dim == 0 or dim % _HEAD_DIM != 0:
            raise ValueError(
                f"conv_weight [3, 4, D] requires D a positive multiple of 128, "
                f"got {tuple(w.shape)}"
            )
        return w.contiguous().float()
    if w.ndim == 3:
        if w.shape[1] != 1:
            raise ValueError(
                f"Expected conv_weight of shape [3*D, 1, 4], [3*D, 4], or [3, 4, D], "
                f"got {tuple(w.shape)}"
            )
        w = w.squeeze(1)
    if w.ndim != 2 or w.shape[1] != _CONV_WIDTH or w.shape[0] % (3 * _HEAD_DIM) != 0:
        raise ValueError(
            f"Expected conv_weight of shape [3*D, 1, 4], [3*D, 4], or [3, 4, D], "
            f"got {tuple(weight.shape)}"
        )
    return w.view(3, -1, _CONV_WIDTH).transpose(1, 2).contiguous().float()


def early_verify_schedule(
    requests: int,
    queries: int,
    schedule: Tuple[int, ...],
) -> Tuple[int, ...]:
    """Enable ``early=1`` when the token-owned prologue applies (``queries == cluster``)."""
    cluster = (
        schedule[3]
        if len(schedule) > 3 and schedule[3]
        else (8 if requests == 1 else 4)
    )
    if queries == cluster and schedule[0] == 0:
        return (1, *schedule[1:])
    return schedule


def select_verify_schedule(
    heads: int,
    requests: int,
    queries: int,
    device: Optional[torch.device] = None,
    *,
    allow_large_grid_c2: bool = False,
    prefer_early: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """Select an SM103 cluster-split verify schedule ``(early, lanes, occ, C)``.

    Returns ``None`` when 1-CTA-per-head execution is preferred (large ``H * B``
    grids or unsupported ``queries``/``requests``).
    """
    del device
    if heads < 1 or queries < 2 or queries > 16 or requests < 1:
        return None
    occ_multi = 1 if queries > 8 else 2
    calibrated: dict[int, Tuple[Tuple[int, int, int], ...]] = {
        8: ((1, 0, 8), (2, occ_multi, 8), (4, occ_multi, 4), (8, occ_multi, 2)),
        12: ((1, occ_multi, 8), (5, occ_multi, 4), (8, 2 if queries > 8 else 3, 4)),
        16: ((1, 0, 4), (4, occ_multi, 4), (8, occ_multi, 2)),
        32: ((1, 0, 4), (4, occ_multi, 2)),
        64: ((1, occ_multi, 4), (2, occ_multi, 2)),
    }

    occ_cluster: Optional[Tuple[int, int]] = None
    if heads in calibrated:
        for max_req, occ, cluster in calibrated[heads]:
            if requests <= max_req:
                occ_cluster = (occ, cluster)
                break
    else:
        grid1 = heads * requests
        if grid1 <= 16:
            occ_cluster = (0 if grid1 * 4 <= 128 else occ_multi, 4)
        elif grid1 <= 64:
            occ_cluster = (occ_multi, 4)
        elif grid1 <= 128:
            occ_cluster = (occ_multi, 2)

    if occ_cluster is None:
        if not allow_large_grid_c2:
            return None
        occ_cluster = (occ_multi, 2)

    sched: Tuple[int, int, int, int] = (0, 8, occ_cluster[0], occ_cluster[1])
    if prefer_early and queries == sched[3]:
        return (1, sched[1], sched[2], sched[3])
    return sched


def select_decode_schedule(
    heads: int,
    batch: int,
    device: Optional[torch.device] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Select an SM103 cluster schedule for ``Q=1`` plain decode (``C in {2, 4, 8}``)."""
    del device
    if heads < 1 or batch < 1:
        return None
    grid1 = heads * batch
    if grid1 <= 16:
        return (0, 8, 2, 8)
    if grid1 <= 32:
        return (0, 8, 2, 4)
    if grid1 <= 128:
        return (0, 8, 2, 2)
    return None


def _is_row_aligned_bf16(tensor: torch.Tensor) -> bool:
    return (
        tensor.stride(-1) == 1
        and tensor.stride(0) % 8 == 0
        and tensor.data_ptr() % 16 == 0
    )


def _ensure_row_aligned_bf16(tensor: torch.Tensor) -> torch.Tensor:
    """Guarantee 16-byte base and row alignment for BF16 vector loads."""
    if _is_row_aligned_bf16(tensor):
        return tensor
    return tensor.contiguous()


def _normalize_2d_bf16(
    tensor: torch.Tensor,
    *,
    name: str,
    rows: int,
    heads: int,
    cols: int,
) -> torch.Tensor:
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16, got {tensor.dtype}")
    if (tensor.ndim == 4 and tensor.shape == (1, rows, heads, _HEAD_DIM)) or (
        tensor.ndim == 3 and tensor.shape == (rows, heads, _HEAD_DIM)
    ):
        tensor = tensor.reshape(rows, cols)
    elif tensor.ndim != 2 or tensor.shape != (rows, cols):
        raise ValueError(
            f"{name} must have shape ({rows}, {cols}), ({rows}, {heads}, {_HEAD_DIM}), "
            f"or (1, {rows}, {heads}, {_HEAD_DIM}); got {tuple(tensor.shape)}"
        )
    return tensor


def _normalize_beta(beta: torch.Tensor, *, rows: int, heads: int) -> torch.Tensor:
    if beta.dtype != torch.bfloat16:
        raise TypeError(f"beta must be bfloat16, got {beta.dtype}")
    if beta.ndim == 3:
        if beta.shape != (1, rows, heads):
            raise ValueError(
                f"3-D beta must have shape (1, {rows}, {heads}), got {tuple(beta.shape)}"
            )
        beta = beta.squeeze(0)
    elif beta.ndim != 2 or beta.shape != (rows, heads):
        raise ValueError(
            f"beta must have shape ({rows}, {heads}) or (1, {rows}, {heads}), "
            f"got {tuple(beta.shape)}"
        )
    if beta.stride(-1) != 1:
        beta = beta.contiguous()
    return beta


def _validate_index_vector(
    tensor: torch.Tensor, *, name: str, min_len: int, device: torch.device
) -> torch.Tensor:
    if tensor.dtype != torch.int32 or tensor.ndim != 1 or tensor.numel() < min_len:
        raise ValueError(
            f"{name} must be a 1-D int32 tensor with at least {min_len} entries, "
            f"got {tensor.dtype}{tuple(tensor.shape)}"
        )
    if tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")
    sliced = tensor[:min_len]
    return sliced if sliced.is_contiguous() else sliced.contiguous()


@cache
def _compile_executable(
    specs,
    heads: int,
    batch: int,
    tokens: int,
    replayssm: bool,
    gate_mode: int,
    has_bias: bool,
    device_index: int,
    schedule: Tuple[int, ...],
    fast_math: bool,
    separate_ring_index: bool,
    zero_slot_valid: bool,
    fuse_fb_proj: bool,
):
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        mode = "verify" if replayssm else "decode"
        raise RuntimeError(
            f"Warm up KdaClusterSplit {mode} kernels before CUDA graph capture"
        )
    _cutlass, _cute, make_fake_stream, make_fake, _, _, _ = _cute_deps()
    args = tuple(make_fake(*spec) for spec in specs)
    kernel = KdaClusterSplit(
        heads=heads,
        batch=batch,
        gate_mode=gate_mode,
        has_bias=has_bias,
        schedule=schedule,
        tokens=tokens,
        replayssm=replayssm,
        fast_math=fast_math,
        separate_ring_index=separate_ring_index,
        zero_slot_valid=zero_slot_valid,
        fuse_fb_proj=fuse_fb_proj,
    )
    scalars = tuple(_cutlass.Float32(v) for v in (-5.0, _DEFAULT_SCALE, 1e-5))
    with torch.cuda.device(device_index):
        return _cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )


class _PreparedKdaClusterBase:
    """Shared weight preparation, operand normalization, and launch helpers."""

    def __init__(
        self,
        *,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        f_b_weight: Optional[torch.Tensor] = None,
        conv_bias: Optional[torch.Tensor] = None,
        lower_bound: float = -5.0,
        scale: Optional[float] = None,
        eps: float = 1e-5,
        conv_dim_first: bool = False,
        gate_mode: int = 0,
        fast_math: bool = False,
        zero_slot_valid: bool = True,
    ):
        if a_log.ndim != 1 or a_log.numel() < 1:
            raise ValueError(f"Expected 1-D non-empty a_log, got {tuple(a_log.shape)}")
        self.heads = int(a_log.numel())
        self.dim = self.heads * _HEAD_DIM
        self.device = dt_bias.device
        self.conv_dim_first = bool(conv_dim_first)
        self.gate_mode = int(gate_mode)
        self.fast_math = bool(fast_math)
        self.zero_slot_valid = bool(zero_slot_valid)
        self.fuse_fb_proj = f_b_weight is not None
        self.has_bias = conv_bias is not None

        if not math.isfinite(lower_bound) or lower_bound >= 0.0:
            raise ValueError(
                f"lower_bound must be a finite negative float, got {lower_bound}"
            )
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"eps must be finite and non-negative, got {eps}")
        scale_val = _DEFAULT_SCALE if scale is None else float(scale)
        if not math.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(f"scale must be a finite positive float, got {scale_val}")
        if not self.fuse_fb_proj and self.gate_mode != 0:
            raise ValueError("gate_mode must be 0 when f_b_weight is None")

        conv_w = decode_conv_weight(conv_weight)
        if conv_w.shape != (3, _CONV_WIDTH, self.dim):
            raise ValueError(
                f"conv_weight channel dim {conv_w.shape[2]} does not match "
                f"H*128={self.dim}"
            )
        dt_1d = dt_bias.detach().float().reshape(-1).contiguous()
        if dt_1d.numel() != self.dim:
            raise ValueError(
                f"Expected dt_bias with {self.dim} elements, got {dt_1d.numel()}"
            )
        a_log_1d = a_log.detach().float().reshape(-1).contiguous()
        norm_w = norm_weight.detach().float().contiguous()
        if norm_w.shape != (_HEAD_DIM,):
            raise ValueError(
                f"Expected norm_weight of shape (128,), got {tuple(norm_w.shape)}"
            )

        if conv_bias is not None:
            bias_t = conv_bias.detach().float().reshape(-1).contiguous()
            if bias_t.numel() != 3 * self.dim:
                raise ValueError(
                    f"Expected conv_bias with {3 * self.dim} elements, "
                    f"got {bias_t.numel()}"
                )
        else:
            bias_t = dt_1d

        fb: Optional[torch.Tensor] = None
        if f_b_weight is not None:
            fb = f_b_weight.detach().contiguous()
            if fb.shape != (self.dim, _HEAD_DIM) or fb.dtype != torch.bfloat16:
                raise ValueError(
                    f"Expected f_b_weight BF16[{(self.dim, _HEAD_DIM)}], "
                    f"got {fb.dtype}{tuple(fb.shape)}"
                )

        self.weights = (conv_w, bias_t, fb, a_log_1d, dt_1d, norm_w)
        self._scalar_values = (float(lower_bound), scale_val, float(eps))

    def _normalize_gate_beta_onorm(
        self,
        gate_input: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        rows: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.fuse_fb_proj:
            if gate_input.ndim != 2 or gate_input.shape != (rows, _HEAD_DIM):
                raise ValueError(
                    f"gate_input (f_a) must have shape ({rows}, 128) when "
                    f"f_b_weight is set, got {tuple(gate_input.shape)}"
                )
            if gate_input.dtype != torch.bfloat16:
                raise TypeError(
                    f"gate_input (f_a) must be bfloat16, got {gate_input.dtype}"
                )
            gate_2d = gate_input
        else:
            gate_2d = _normalize_2d_bf16(
                gate_input,
                name="gate_input (raw_gate)",
                rows=rows,
                heads=self.heads,
                cols=self.dim,
            )
        beta_2d = _normalize_beta(beta, rows=rows, heads=self.heads)
        onorm_2d = _normalize_2d_bf16(
            onorm_g, name="onorm_g", rows=rows, heads=self.heads, cols=self.dim
        )
        return gate_2d, beta_2d, onorm_2d

    def _prepare_output(
        self, out: Optional[torch.Tensor], rows: int, dev: torch.device
    ) -> torch.Tensor:
        if out is None:
            return torch.empty((rows, self.dim), dtype=torch.bfloat16, device=dev)
        if out.dtype != torch.bfloat16 or out.shape != (rows, self.dim):
            raise ValueError(
                f"out must be BF16 ({rows}, {self.dim}), "
                f"got {out.dtype}{tuple(out.shape)}"
            )
        if out.device != dev:
            raise ValueError(f"out must be on device {dev}, got {out.device}")
        if not _is_row_aligned_bf16(out):
            raise ValueError(
                "Preallocated out tensor must be 16-byte aligned with unit last "
                "stride and row stride divisible by 8"
            )
        return out

    def _launch(
        self,
        ops: Tuple[torch.Tensor, ...],
        *,
        dev: torch.device,
        batch: int,
        tokens: int,
        replayssm: bool,
        schedule: Tuple[int, ...],
        separate_ring_index: bool,
    ) -> None:
        _cutlass, _, _, _, layout_fn, stream_fn, to_cute_fn = _cute_deps()
        specs = tuple(layout_fn(t) for t in ops)
        exe = _compile_executable(
            specs,
            self.heads,
            batch,
            tokens,
            replayssm,
            self.gate_mode,
            self.has_bias,
            dev.index if dev.index is not None else 0,
            tuple(schedule),
            self.fast_math,
            separate_ring_index,
            self.zero_slot_valid,
            self.fuse_fb_proj,
        )
        scalars = tuple(_cutlass.Float32(v) for v in self._scalar_values)
        views = tuple(to_cute_fn(t, 16) for t in ops)
        exe(*views[:13], *scalars, *views[13:], stream_fn(dev))


class PreparedKdaClusterVerify(_PreparedKdaClusterBase):
    """Prepared SM103 cluster-split KDA ReplaySSM verify executor.

    Supports both fused ``f_b_proj`` (pass ``f_b_weight`` at init and ``f_a``
    ``[M, 128]`` to :meth:`run`) and pre-projected raw gate logits (pass
    ``f_b_weight=None`` at init and ``raw_gate`` ``[M, D]`` to :meth:`run`).

    Persistent ``conv_state`` and ``ssm_state`` are read-only. The kernel
    writes ``conv_window`` (indexed by ``scratch_rows``) and the four ReplaySSM
    rings ``(rawv, rawk, g, beta)`` (indexed by ``ring_indices`` when provided,
    otherwise by ``state_slots``).
    """

    def _operands(
        self,
        mixed_qkv: torch.Tensor,
        gate_input: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        out: torch.Tensor,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        scratch_rows: torch.Tensor,
        conv_window: torch.Tensor,
        rings: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ring_indices: Optional[torch.Tensor] = None,
    ):
        conv = conv_state if self.conv_dim_first else conv_state.transpose(-1, -2)
        window = conv_window if self.conv_dim_first else conv_window.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        gate_aligned = _ensure_row_aligned_bf16(gate_input)
        return (
            _ensure_row_aligned_bf16(mixed_qkv),
            w,
            bias,
            conv,
            gate_aligned,
            beta,
            a_log,
            dt,
            state_slots,
            ssm_state,
            out,
            _ensure_row_aligned_bf16(onorm_g),
            norm,
            fb if fb is not None else gate_aligned,
            scratch_rows,
            window,
            *rings,
            ring_indices if ring_indices is not None else state_slots,
        )

    def run(
        self,
        mixed_qkv: torch.Tensor,
        gate_input: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        scratch_rows: torch.Tensor,
        conv_window: torch.Tensor,
        rings: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        query_width: int,
        ring_indices: Optional[torch.Tensor] = None,
        schedule: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        if not 2 <= query_width <= 16:
            raise ValueError(
                f"ReplaySSM verify requires 2 <= query_width <= 16, got {query_width}"
            )
        if mixed_qkv.ndim != 2 or mixed_qkv.dtype != torch.bfloat16:
            raise ValueError(
                f"mixed_qkv must be 2-D bfloat16 [M, 3*D], "
                f"got {mixed_qkv.dtype}{tuple(mixed_qkv.shape)}"
            )
        total_tokens, qkv_cols = mixed_qkv.shape
        if qkv_cols != 3 * self.dim:
            raise ValueError(
                f"mixed_qkv width {qkv_cols} does not match 3 * H * 128 = {3 * self.dim}"
            )
        if total_tokens == 0 or total_tokens % query_width != 0:
            raise ValueError(
                f"Dense verify requires total_tokens ({total_tokens}) > 0 and "
                f"divisible by query_width ({query_width})"
            )
        requests = total_tokens // query_width
        gate_2d, beta_2d, onorm_2d = self._normalize_gate_beta_onorm(
            gate_input, beta, onorm_g, total_tokens
        )

        expected_conv_tail = (
            (3 * self.dim, 3) if self.conv_dim_first else (3, 3 * self.dim)
        )
        if (
            conv_state.ndim != 3
            or conv_state.dtype != torch.bfloat16
            or tuple(conv_state.shape[1:]) != expected_conv_tail
        ):
            raise ValueError(
                f"conv_state must be BF16 [S, {expected_conv_tail[0]}, "
                f"{expected_conv_tail[1]}], got {conv_state.dtype}{tuple(conv_state.shape)}"
            )
        if (
            ssm_state.ndim != 4
            or ssm_state.dtype != torch.float32
            or tuple(ssm_state.shape[1:]) != (self.heads, _HEAD_DIM, _HEAD_DIM)
        ):
            raise ValueError(
                f"ssm_state must be FP32 [S, {self.heads}, 128, 128], "
                f"got {ssm_state.dtype}{tuple(ssm_state.shape)}"
            )
        if (
            conv_window.ndim != 4
            or conv_window.dtype != torch.bfloat16
            or conv_window.shape[1] < query_width
            or tuple(conv_window.shape[2:]) != expected_conv_tail
        ):
            raise ValueError(
                f"conv_window must be BF16 [spec_rows, Qcap>={query_width}, "
                f"{expected_conv_tail[0]}, {expected_conv_tail[1]}], "
                f"got {conv_window.dtype}{tuple(conv_window.shape)}"
            )
        if len(rings) != 4:
            raise ValueError(
                f"rings must be a 4-tuple (rawv, rawk, g, beta), got {len(rings)}"
            )
        ring_rawv, ring_rawk, ring_g, ring_beta = rings
        for name, ring, expected_dtype in (
            ("ring_rawv", ring_rawv, torch.bfloat16),
            ("ring_rawk", ring_rawk, torch.bfloat16),
            ("ring_g", ring_g, torch.float32),
        ):
            if (
                ring.ndim != 4
                or ring.dtype != expected_dtype
                or ring.shape[1] != self.heads
                or ring.shape[2] < query_width
                or ring.shape[3] != _HEAD_DIM
            ):
                raise ValueError(
                    f"{name} must be {expected_dtype} [S_ring, {self.heads}, "
                    f"L>={query_width}, 128], got {ring.dtype}{tuple(ring.shape)}"
                )
        if (
            ring_beta.ndim != 3
            or ring_beta.dtype != torch.float32
            or ring_beta.shape[1] != self.heads
            or ring_beta.shape[2] < query_width
        ):
            raise ValueError(
                f"ring_beta must be FP32 [S_ring, {self.heads}, L>={query_width}], "
                f"got {ring_beta.dtype}{tuple(ring_beta.shape)}"
            )

        dev = mixed_qkv.device
        for name, tensor in (
            ("gate_input", gate_2d),
            ("beta", beta_2d),
            ("onorm_g", onorm_2d),
            ("conv_state", conv_state),
            ("ssm_state", ssm_state),
            ("conv_window", conv_window),
            ("ring_rawv", ring_rawv),
            ("ring_rawk", ring_rawk),
            ("ring_g", ring_g),
            ("ring_beta", ring_beta),
        ):
            if tensor.device != dev:
                raise ValueError(f"{name} must be on device {dev}, got {tensor.device}")
        if self.device != dev:
            raise ValueError(
                f"Prepared weights are on device {self.device}, got inputs on {dev}"
            )
        slots_v = _validate_index_vector(
            state_slots, name="state_slots", min_len=requests, device=dev
        )
        scratch_v = _validate_index_vector(
            scratch_rows, name="scratch_rows", min_len=requests, device=dev
        )
        ring_v = (
            _validate_index_vector(
                ring_indices, name="ring_indices", min_len=requests, device=dev
            )
            if ring_indices is not None
            else None
        )

        if schedule is None:
            schedule = select_verify_schedule(self.heads, requests, query_width, dev)
            if schedule is None:
                raise ValueError(
                    f"No cluster schedule (C in {{2, 4, 8}}) for H={self.heads}, "
                    f"B={requests}, Q={query_width}"
                )

        out = self._prepare_output(out, total_tokens, dev)
        _require_sm103(dev)
        ops = self._operands(
            mixed_qkv,
            gate_2d,
            beta_2d,
            onorm_2d,
            out,
            conv_state=conv_state,
            ssm_state=ssm_state,
            state_slots=slots_v,
            scratch_rows=scratch_v,
            conv_window=conv_window,
            rings=rings,
            ring_indices=ring_v,
        )
        self._launch(
            ops,
            dev=dev,
            batch=requests,
            tokens=query_width,
            replayssm=True,
            schedule=schedule,
            separate_ring_index=ring_indices is not None,
        )
        return out


class PreparedKdaClusterDecode(_PreparedKdaClusterBase):
    """Prepared SM103 cluster-split KDA ``Q=1`` decode executor (in-place state/conv)."""

    def run(
        self,
        mixed_qkv: torch.Tensor,
        gate_input: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        schedule: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        if mixed_qkv.ndim != 2 or mixed_qkv.dtype != torch.bfloat16:
            raise ValueError(
                f"mixed_qkv must be 2-D bfloat16 [B, 3*D], "
                f"got {mixed_qkv.dtype}{tuple(mixed_qkv.shape)}"
            )
        batch, qkv_cols = mixed_qkv.shape
        if batch < 1 or qkv_cols != 3 * self.dim:
            raise ValueError(
                f"mixed_qkv must have shape [B>=1, {3 * self.dim}], "
                f"got {tuple(mixed_qkv.shape)}"
            )
        dev = mixed_qkv.device
        gate_2d, beta_2d, onorm_2d = self._normalize_gate_beta_onorm(
            gate_input, beta, onorm_g, batch
        )
        slots_v = _validate_index_vector(
            state_slots, name="state_slots", min_len=batch, device=dev
        )
        if schedule is None:
            schedule = select_decode_schedule(self.heads, batch, dev)
            if schedule is None:
                raise ValueError(
                    f"No cluster decode schedule (C in {{2, 4, 8}}) for "
                    f"H={self.heads}, B={batch}"
                )
        out = self._prepare_output(out, batch, dev)
        _require_sm103(dev)
        conv = conv_state if self.conv_dim_first else conv_state.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        gate_aligned = _ensure_row_aligned_bf16(gate_2d)
        ops = (
            _ensure_row_aligned_bf16(mixed_qkv),
            w,
            bias,
            conv,
            gate_aligned,
            beta_2d,
            a_log,
            dt,
            slots_v,
            ssm_state,
            out,
            _ensure_row_aligned_bf16(onorm_2d),
            norm,
            fb if fb is not None else gate_aligned,
        )
        self._launch(
            ops,
            dev=dev,
            batch=batch,
            tokens=1,
            replayssm=False,
            schedule=schedule,
            separate_ring_index=False,
        )
        return out


@torch.no_grad()
def fused_kda_cluster_verify_sm103(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    state_slots: torch.Tensor,
    scratch_rows: torch.Tensor,
    conv_window: torch.Tensor,
    rings: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    onorm_g: torch.Tensor,
    norm_weight: torch.Tensor,
    query_width: int,
    *,
    f_a: Optional[torch.Tensor] = None,
    f_b_weight: Optional[torch.Tensor] = None,
    raw_gate: Optional[torch.Tensor] = None,
    conv_bias: Optional[torch.Tensor] = None,
    ring_indices: Optional[torch.Tensor] = None,
    lower_bound: float = -5.0,
    scale: Optional[float] = None,
    eps: float = 1e-5,
    conv_dim_first: bool = False,
    gate_mode: int = 0,
    fast_math: bool = False,
    zero_slot_valid: bool = True,
    schedule: Optional[Tuple[int, ...]] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM103 cluster-split KDA ReplaySSM verify in a single kernel launch.

    Provide either ``(f_a, f_b_weight)`` to fuse ``f_b_proj`` inside warp 4, or
    ``raw_gate`` (leaving ``f_a`` and ``f_b_weight`` as ``None``) to consume
    pre-projected per-channel gate logits.

    When ``ring_indices`` is provided, the four ReplaySSM rings
    ``(ring_rawv, ring_rawk, ring_g, ring_beta)`` are indexed by
    ``ring_indices[req]`` (with negative entries treated as padding); when
    omitted, rings are indexed by ``state_slots[req]``.

    Note: for latency-sensitive serving loops and CUDA graph capture, prefer
    constructing :class:`PreparedKdaClusterVerify` once per layer so
    ``conv_weight`` is pre-decoded outside the hot path.
    """
    if raw_gate is not None:
        if f_a is not None or f_b_weight is not None:
            raise ValueError("Pass either (f_a, f_b_weight) or raw_gate, not both")
        gate_input = raw_gate
    elif f_a is not None and f_b_weight is not None:
        gate_input = f_a
    elif f_a is not None or f_b_weight is not None:
        raise ValueError("f_a and f_b_weight must be provided together")
    else:
        raise ValueError(
            "Must provide either (f_a, f_b_weight) for fused f_b_proj or raw_gate"
        )

    executor = PreparedKdaClusterVerify(
        conv_weight=conv_weight,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        f_b_weight=f_b_weight,
        conv_bias=conv_bias,
        lower_bound=lower_bound,
        scale=scale,
        eps=eps,
        conv_dim_first=conv_dim_first,
        gate_mode=gate_mode,
        fast_math=fast_math,
        zero_slot_valid=zero_slot_valid,
    )
    return executor.run(
        mixed_qkv,
        gate_input,
        beta,
        onorm_g,
        output,
        conv_state=conv_state,
        ssm_state=ssm_state,
        state_slots=state_slots,
        scratch_rows=scratch_rows,
        conv_window=conv_window,
        rings=rings,
        query_width=query_width,
        ring_indices=ring_indices,
        schedule=schedule,
    )


__all__ = [
    "KdaClusterSplit",
    "PreparedKdaClusterDecode",
    "PreparedKdaClusterVerify",
    "decode_conv_weight",
    "early_verify_schedule",
    "fused_kda_cluster_verify_sm103",
    "select_decode_schedule",
    "select_verify_schedule",
]
