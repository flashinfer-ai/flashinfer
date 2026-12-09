# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure CuTe DSL setup and single-buffer in-place K3_seed selector for RatchetTopK."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync

from .. import memory as indexer_memory
from ..api import DTYPES
from ..pdl import pdl_prologue
from .candidate_streaming import select_stream
from .selection import (
    bits32,
    candidate_index,
    candidate_score,
    float32,
    score_key,
)


class RatchetSetupKernel:
    """One-shot Ratchet setup: halve weights (when relu_fast), optional UTCCP sfk
    pre-transpose (MXFP4), set thresholds=-inf, and zero initial counts & queues.
    """

    def __init__(
        self,
        num_heads: int,
        prepare_weights: bool,
        prepare_sf: bool,
        pdl: bool = True,
    ):
        self.num_heads = num_heads
        self.prepare_weights = bool(prepare_weights)
        self.prepare_sf = bool(prepare_sf)
        self.pdl = bool(pdl)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        weights,
        prepared_w,
        sfk_raw,
        prepared_sfk,
        thresholds,
        counts_0,
        recovery_queue,
        dummy_queue,
        stream: cuda.CUstream,
    ):
        m = thresholds.shape[0]
        mh = m * self.num_heads
        n = sfk_raw.shape[0] if cutlass.const_expr(self.prepare_sf) else cutlass.Int32(0)
        total = max(mh, n)
        grid_x = (total + self.threads - 1) // self.threads
        self.kernel(
            weights,
            prepared_w,
            sfk_raw,
            prepared_sfk,
            thresholds,
            counts_0,
            recovery_queue,
            dummy_queue,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        weights,
        prepared_w,
        sfk_raw,
        prepared_sfk,
        thresholds,
        counts_0,
        recovery_queue,
        dummy_queue,
    ):
        pdl_prologue(self.pdl)
        bid = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        idx = bid * self.threads + tid
        m = thresholds.shape[0]
        mh = m * self.num_heads
        if cutlass.const_expr(self.prepare_weights):
            if idx < mh:
                prepared_w[idx] = cutlass.Float32(weights[idx]) * cutlass.Float32(0.5)
        if cutlass.const_expr(self.prepare_sf):
            n = sfk_raw.shape[0]
            if idx < n:
                src = (idx // 128) * 128 + (idx % 4) * 32 + (idx % 128) // 4
                prepared_sfk[idx] = sfk_raw[src]
        if idx < m:
            thresholds[idx] = cutlass.Float32(float("-inf"))
            counts_0[idx] = cutlass.Int32(0)
        if bid == 0 and tid == 0:
            recovery_queue[0] = cutlass.Int32(0)
            dummy_queue[0] = cutlass.Int32(0)


@functools.lru_cache(maxsize=64)
def compile_ratchet_setup(
    num_heads: int,
    prepare_weights: bool,
    prepare_sf: bool,
    w_dtype,
    pdl: bool = True,
):
    def _vec(dtype):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int(),), stride_order=(0,), assumed_align=16
        )

    return cute.compile(
        RatchetSetupKernel(num_heads, prepare_weights, prepare_sf, pdl=pdl),
        _vec(DTYPES[w_dtype]),
        _vec(cutlass.Float32),
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        _vec(cutlass.Float32),
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute.jit
def _numeric_bucket(score, lo_s, inv_span, bins: cutlass.Constexpr):
    normalized = (score - lo_s) * inv_span
    normalized = min(
        cutlass.Float32(bins - 1), max(cutlass.Float32(0.0), normalized)
    )
    bucket = cutlass.Int32(bins - 1) - cutlass.Int32(normalized)
    if score != score:
        bucket = cutlass.Int32(bins - 1)
    return bucket


class RatchetSeedSelector:
    """Unified single-buffer in-place K3_seed selector for 8-bank and 4-bank Ratchet waves.

    Reads candidate entries from `candidates[row]` across `num_banks`, selects exact
    Top-K 64-bit `(score, key_id)` entries into SMEM `staged[0..K-1]`, hits a CTA-wide
    barrier, tightens `thresholds[row] = min(top_k)` and `samples[row, -32..-30]`,
    sets `next_counts[row] = K`, and scatters the K winners in-place into slots
    `[0 .. K/num_banks - 1]` of every bank in `next_candidates[row]`.

    When `has_prior_bounds=True` (waves w >= 1):
    - Exits immediately in O(1) when `n == required` (zero new survivors in this wave).
    - Skips the full-candidate min/max pass by reusing `thresholds[row]` as exact lower
      bound and `samples[row, -32]` as histogram upper bound.
    """

    def __init__(
        self,
        k: int,
        num_banks: int,
        qblock: int,
        *,
        pdl: bool = True,
        deterministic: bool = False,
        has_prior_bounds: bool = False,
        enable_jump: bool = False,
    ):
        assert num_banks in (4, 8)
        assert k in (512, 1024, 2048)
        self.k = k
        self.num_banks = num_banks
        self.qblock = qblock
        self.pdl = bool(pdl)
        self.deterministic = bool(deterministic)
        self.has_prior_bounds = bool(has_prior_bounds)
        self.enable_jump = bool(enable_jump)
        self.threads = 512
        self.bins = 1024
        self.barrier_id = 13
        self.bank_threads = self.threads // num_banks  # 64 (8 banks) or 128 (4 banks)
        # 16 items/thread (8,192 entries = 64 KiB SMEM) for K >= 1024 fits W0=32 tiles
        # 100% in SMEM (~86.5 KiB/CTA -> 2 CTAs/SM = 173 KiB << 228 KiB on B200).
        # 8 items/thread (4,096 entries = 32 KiB SMEM) for K=512 keeps 4 CTAs/SM occupancy.
        self.cache_items = 16 if k >= 1024 else 8
        self.bank_cache = self.bank_threads * self.cache_items
        self.min_blocks = 2 if k >= 1024 else 4

    @cute.jit
    def __call__(
        self,
        candidates,
        counts,
        starts,
        ends,
        next_candidates,
        thresholds,
        samples,
        dummy_queue,
        next_counts,
        jump_rank: cutlass.Int32,
        jump_cert_cfg: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            candidates,
            counts,
            starts,
            ends,
            next_candidates,
            thresholds,
            samples,
            dummy_queue,
            next_counts,
            jump_rank,
            jump_cert_cfg,
        ).launch(
            grid=(candidates.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        candidates,
        counts,
        starts,
        ends,
        next_candidates,
        thresholds,
        samples,
        dummy_queue,
        next_counts,
        jump_rank: cutlass.Int32,
        jump_cert_cfg: cutlass.Int32,
    ):
        pdl_prologue(self.pdl)
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = tid // 32
        bank = tid // self.bank_threads
        local = tid % self.bank_threads

        # Static SMEM allocations must live at kernel top level for CuTeDSL lowering.
        mem = indexer_memory.SmemAllocator()
        cached = mem.allocate_tensor(
            cutlass.Int64,
            cute.make_layout(self.num_banks * self.bank_cache),
            byte_alignment=128,
        )
        staged = mem.allocate_tensor(
            cutlass.Int64,
            cute.make_layout(self.k),
            byte_alignment=128,
        )
        hist = mem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout(1408),
            byte_alignment=128,
        )
        ck = cute.make_tensor(hist.iterator + 1024, cute.make_layout(128))
        ci = mem.allocate_tensor(
            cutlass.Int64,
            cute.make_layout(128),
            byte_alignment=128,
        )
        state = cute.make_tensor(hist.iterator + 1280, cute.make_layout(8))

        # Check sibling rows in the Q-block for any capacity overflow (< 0).
        b0 = (row // self.qblock) * self.qblock
        block_failed = cutlass.Int32(0)
        for r_off in cutlass.range_constexpr(self.qblock):
            if counts[b0 + r_off] < 0:
                block_failed = cutlass.Int32(1)

        vis_len = ends[row] - starts[row]
        required = min(cutlass.Int32(self.k), vis_len)
        n = counts[row]
        unchanged = (
            (n == required)
            if cutlass.const_expr(self.has_prior_bounds)
            else cutlass.Boolean(False)
        )

        # Mutually-exclusive control flow (CuTeDSL disallows early returns in runtime branches).
        if block_failed != 0:
            if tid == 0:
                next_counts[row] = cutlass.Int32(-16777216)
                thresholds[row] = cutlass.Float32(float("inf"))
        elif vis_len <= cutlass.Int32(self.k):
            if tid == 0:
                thresholds[row] = cutlass.Float32(float("-inf"))
                next_counts[row] = required
        elif n < required:
            if tid == 0:
                next_counts[row] = cutlass.Int32(-16777216)
                thresholds[row] = cutlass.Float32(float("inf"))
        elif unchanged:
            # Zero new survivors in wave w >= 1: prior K seeds & thresholds are already exact.
            if tid == 0:
                next_counts[row] = required
        else:
            bank_count = cutlass.Int32(candidates[row, bank])
            span = (candidates.shape[1] - 8) // self.num_banks

            # Cache up to bank_cache entries/bank into SMEM with 128-bit cp.async.
            # Each bank has an even span, so the final pair stays within its bank.
            copy_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(), cutlass.Int64, num_bits_per_copy=128
            )
            for group in cutlass.range_constexpr(self.cache_items // 2):
                offset = group * (self.bank_threads * 2) + local * 2
                if offset < bank_count:
                    src = cute.make_tensor(
                        (
                            candidates.iterator
                            + cutlass.Int64(row) * candidates.stride[0]
                            + 8
                            + bank * span
                            + offset
                        ).align(16),
                        cute.make_layout(2),
                    )
                    dst = cute.make_tensor(
                        (cached.iterator + bank * self.bank_cache + offset).align(16),
                        cute.make_layout(2),
                    )
                    cute.copy(copy_atom, src, dst)
            cute.arch.cp_async_commit_group()

            # Obtain histogram bounds [lo_val, hi_val].
            # For waves w >= 1, reuse thresholds[row] & prior win_hi in O(1) while cp.async is in flight!
            lo_val = cutlass.Float32(float("inf"))
            hi_val = cutlass.Float32(float("-inf"))
            if cutlass.const_expr(self.has_prior_bounds):
                lo_val = thresholds[row]
                hi_val = samples[row, samples.shape[1] - 32]
                hist[tid] = cutlass.Int32(0)
                hist[tid + self.threads] = cutlass.Int32(0)
                if tid < 10:
                    hist[1280 + tid] = (
                        cutlass.Int32(self.bins)
                        if ((tid == 4) | (tid == 8))
                        else cutlass.Int32(0)
                    )
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
            else:
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                my_lo = cutlass.Float32(float("inf"))
                my_hi = cutlass.Float32(float("-inf"))
                for j in cutlass.range_constexpr(self.cache_items):
                    offset = j * self.bank_threads + local
                    if offset < bank_count:
                        sc = candidate_score(
                            cached[bank * self.bank_cache + offset],
                            cutlass.Float32,
                            False,
                        )
                        if sc == sc:
                            my_lo = min(my_lo, sc)
                            my_hi = max(my_hi, sc)
                for offset in cutlass.range(
                    self.bank_cache + local, bank_count, self.bank_threads
                ):
                    sc = candidate_score(
                        candidates[row, 8 + bank * span + offset],
                        cutlass.Float32,
                        False,
                    )
                    if sc == sc:
                        my_lo = min(my_lo, sc)
                        my_hi = max(my_hi, sc)
                for step in cutlass.range_constexpr(5):
                    my_lo = min(my_lo, cute.arch.shuffle_sync_bfly(my_lo, 1 << step))
                    my_hi = max(my_hi, cute.arch.shuffle_sync_bfly(my_hi, 1 << step))
                if lane == 0:
                    hist[warp] = cutlass.Int32(bits32(my_lo))
                    hist[32 + warp] = cutlass.Int32(bits32(my_hi))
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                if lane < self.threads // 32:
                    lo_val = float32(cutlass.Uint32(hist[lane]))
                    hi_val = float32(cutlass.Uint32(hist[32 + lane]))
                for step in cutlass.range_constexpr(5):
                    lo_val = min(lo_val, cute.arch.shuffle_sync_bfly(lo_val, 1 << step))
                    hi_val = max(hi_val, cute.arch.shuffle_sync_bfly(hi_val, 1 << step))
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                hist[tid] = cutlass.Int32(0)
                hist[tid + self.threads] = cutlass.Int32(0)
                if tid < 10:
                    hist[1280 + tid] = (
                        cutlass.Int32(self.bins)
                        if ((tid == 4) | (tid == 8))
                        else cutlass.Int32(0)
                    )
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

            span_f = hi_val - lo_val
            use_linear = (
                (span_f > cutlass.Float32(0.0))
                & (span_f < cutlass.Float32(float("inf")))
                & (lo_val > cutlass.Float32(float("-inf")))
                & (hi_val < cutlass.Float32(float("inf")))
            )

            if use_linear:
                if cutlass.const_expr(self.enable_jump):
                    if tid == 0:
                        state[4] = cutlass.Int32(self.bins)
                        state[5] = cutlass.Int32(bits32(lo_val))
                        state[6] = cutlass.Int32(bits32(span_f))
                        state[7] = cutlass.Int32(0)
                inv_span = cutlass.Float32(0.0)
                if (span_f >= cutlass.Float32(1.2037062152420224e-35)) & (
                    span_f <= cutlass.Float32(8.307674973655724e34)
                ):
                    inv_span = cutlass.Float32(self.bins - 1) * cute.arch.rcp_approx(
                        span_f
                    )
                else:
                    inv_span = cutlass.Float32(self.bins - 1) / span_f

                # Pack two 16-bit bucket IDs per Uint32 register for K >= 1024 (8 regs);
                # keep unpacked Int32[8] for K=512 to avoid shift/mask overhead.
                pack_b = self.cache_items > 8
                b_cache = cute.make_rmem_tensor(
                    (self.cache_items // 2 if pack_b else self.cache_items,),
                    cutlass.Uint32 if pack_b else cutlass.Int32,
                )

                # 1-pass linear histogram (direct pipelined SMEM atomics, zero warp-sync stalls).
                for j in cutlass.range_constexpr(self.cache_items):
                    offset = j * self.bank_threads + local
                    b = cutlass.Int32(self.bins)
                    if offset < bank_count:
                        sc = candidate_score(
                            cached[bank * self.bank_cache + offset],
                            cutlass.Float32,
                            False,
                        )
                        b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                        cute.arch.atomic_add(
                            (hist.iterator + b).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    if cutlass.const_expr(pack_b):
                        if cutlass.const_expr(j % 2 == 0):
                            b_cache[j // 2] = cutlass.Uint32(b)
                        else:
                            b_cache[j // 2] = b_cache[j // 2] | (
                                cutlass.Uint32(b) << 16
                            )
                    else:
                        b_cache[j] = b

                if cutlass.const_expr(self.k >= 1024):
                    # 4x-unrolled GMEM tail for 4x memory-level parallelism under 64-reg budget.
                    entry_buf = cute.make_rmem_tensor((4,), cutlass.Int64)
                    for base in cutlass.range(
                        self.bank_cache, bank_count, self.bank_threads * 4
                    ):
                        for j in cutlass.range_constexpr(4):
                            offset = base + j * self.bank_threads + local
                            entry_buf[j] = cutlass.Int64(0)
                            if offset < bank_count:
                                entry_buf[j] = candidates[
                                    row, 8 + bank * span + offset
                                ]
                        for j in cutlass.range_constexpr(4):
                            offset = base + j * self.bank_threads + local
                            if offset < bank_count:
                                sc = candidate_score(
                                    entry_buf[j], cutlass.Float32, False
                                )
                                b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                                cute.arch.atomic_add(
                                    (hist.iterator + b).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                else:
                    for offset in cutlass.range(
                        self.bank_cache + local, bank_count, self.bank_threads
                    ):
                        sc = candidate_score(
                            candidates[row, 8 + bank * span + offset],
                            cutlass.Float32,
                            False,
                        )
                        b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                        cute.arch.atomic_add(
                            (hist.iterator + b).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                # Parallel 1,024-bin prefix scan (2 consecutive bins per thread)
                c0 = hist[2 * tid]
                c1 = hist[2 * tid + 1]
                pair_sum = c0 + c1
                inc = pair_sum
                for step in cutlass.range_constexpr(5):
                    delta = 1 << step
                    other = cute.arch.shuffle_sync_up(
                        inc, delta, mask=-1, mask_and_clamp=0
                    )
                    if lane >= delta:
                        inc += other
                if lane == 31:
                    hist[1312 + warp] = inc
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                prior = cutlass.Int32(0)
                if lane < warp:
                    prior = hist[1312 + lane]
                prior = cute.arch.warp_redux_sync(prior, "add")

                base_pair = prior + (inc - pair_sum)
                excl0 = base_pair
                excl1 = base_pair + c0
                incl0 = excl1
                incl1 = excl1 + c1
                hist[2 * tid] = excl0
                hist[2 * tid + 1] = excl1
                if (excl0 < required) & (incl0 >= required):
                    state[0] = cutlass.Int32(2 * tid)
                    state[1] = excl0
                    state[2] = c0
                elif (excl1 < required) & (incl1 >= required):
                    state[0] = cutlass.Int32(2 * tid + 1)
                    state[1] = excl1
                    state[2] = c1
                if cutlass.const_expr(self.enable_jump):
                    jump_r1 = jump_rank & cutlass.Int32(0xFFFF)
                    jump_r2 = cutlass.Int32(
                        (cutlass.Uint32(jump_rank) >> cutlass.Uint32(16))
                        & cutlass.Uint32(0xFFFF)
                    )
                    if (excl0 < jump_r1) & (incl0 >= jump_r1) & (
                        c0 <= cutlass.Int32(self.k // 4)
                    ):
                        state[4] = cutlass.Int32(2 * tid)
                    elif (excl1 < jump_r1) & (incl1 >= jump_r1) & (
                        c1 <= cutlass.Int32(self.k // 4)
                    ):
                        state[4] = cutlass.Int32(2 * tid + 1)
                    if (jump_r2 > cutlass.Int32(0)) & (excl0 < jump_r2) & (
                        incl0 >= jump_r2
                    ) & (c0 <= cutlass.Int32(self.k // 4)):
                        hist[1288] = cutlass.Int32(2 * tid)
                    elif (jump_r2 > cutlass.Int32(0)) & (excl1 < jump_r2) & (
                        incl1 >= jump_r2
                    ) & (c1 <= cutlass.Int32(self.k // 4)):
                        hist[1288] = cutlass.Int32(2 * tid + 1)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                crossing = state[0]
                above = state[1]
                m_cross = state[2]
                need = required - above
                whole = m_cross == need

                if (m_cross <= cutlass.Int32(128)) | whole:
                    if cutlass.const_expr(self.enable_jump):
                        if tid == 0:
                            if state[4] + cutlass.Int32(1) < crossing:
                                state[7] = cutlass.Int32(1)
                            if hist[1288] + cutlass.Int32(1) < crossing:
                                hist[1289] = cutlass.Int32(1)
                    for j in cutlass.range_constexpr(self.cache_items):
                        offset = j * self.bank_threads + local
                        if offset < bank_count:
                            b = (
                                cutlass.Int32(
                                    (b_cache[j // 2] >> ((j % 2) * 16))
                                    & cutlass.Uint32(0xFFFF)
                                )
                                if cutlass.const_expr(pack_b)
                                else b_cache[j]
                            )
                            if (b < crossing) | (whole & (b == crossing)):
                                entry = cached[bank * self.bank_cache + offset]
                                pos = cute.arch.atomic_add(
                                    (hist.iterator + b).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                staged[pos] = entry
                            elif b == crossing:
                                entry = cached[bank * self.bank_cache + offset]
                                sc = candidate_score(entry, cutlass.Float32, False)
                                pos = cute.arch.atomic_add(
                                    (state.iterator + 3).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                ck[pos] = cutlass.Int32(score_key(sc))
                                ci[pos] = entry

                    if cutlass.const_expr(self.k >= 1024):
                        entry_buf = cute.make_rmem_tensor((4,), cutlass.Int64)
                        for base in cutlass.range(
                            self.bank_cache, bank_count, self.bank_threads * 4
                        ):
                            for j in cutlass.range_constexpr(4):
                                offset = base + j * self.bank_threads + local
                                entry_buf[j] = cutlass.Int64(0)
                                if offset < bank_count:
                                    entry_buf[j] = candidates[
                                        row, 8 + bank * span + offset
                                    ]
                            for j in cutlass.range_constexpr(4):
                                offset = base + j * self.bank_threads + local
                                if offset < bank_count:
                                    entry = entry_buf[j]
                                    sc = candidate_score(entry, cutlass.Float32, False)
                                    b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                                    if (b < crossing) | (whole & (b == crossing)):
                                        pos = cute.arch.atomic_add(
                                            (hist.iterator + b).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        staged[pos] = entry
                                    elif b == crossing:
                                        pos = cute.arch.atomic_add(
                                            (state.iterator + 3).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        ck[pos] = cutlass.Int32(score_key(sc))
                                        ci[pos] = entry
                    else:
                        for offset in cutlass.range(
                            self.bank_cache + local, bank_count, self.bank_threads
                        ):
                            entry = candidates[row, 8 + bank * span + offset]
                            sc = candidate_score(entry, cutlass.Float32, False)
                            b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                            if (b < crossing) | (whole & (b == crossing)):
                                pos = cute.arch.atomic_add(
                                    (hist.iterator + b).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                staged[pos] = entry
                            elif b == crossing:
                                pos = cute.arch.atomic_add(
                                    (state.iterator + 3).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                                ck[pos] = cutlass.Int32(score_key(sc))
                                ci[pos] = entry
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )

                    if not whole:
                        # Warp-parallel exact ranking of <= 128 crossing items; ties broken by key_id
                        for item in cutlass.range(warp, m_cross, self.threads // 32):
                            key = cutlass.Uint32(ck[item])
                            my_id = candidate_index(ci[item], False)
                            rank = cutlass.Int32(0)
                            for base in cutlass.range(0, m_cross, 32):
                                j = base + lane
                                other_key = cutlass.Uint32(0xFFFFFFFF)
                                other_id = cutlass.Int32(0x7FFFFFFF)
                                if j < m_cross:
                                    other_key = cutlass.Uint32(ck[j])
                                    other_id = candidate_index(ci[j], False)
                                less = (j < m_cross) & (
                                    (other_key < key)
                                    | ((other_key == key) & (other_id < my_id))
                                )
                                rank += cutlass.Int32(
                                    cute.arch.popc(cute.arch.vote_ballot_sync(less))
                                )
                            if lane == 0 and rank < need:
                                staged[above + rank] = ci[item]
                else:
                    select_stream(
                        row,
                        tid,
                        candidates,
                        n,
                        required,
                        hist,
                        staged,
                        self.k,
                        cutlass.Float32,
                        self.threads,
                        self.barrier_id,
                        banks=self.num_banks,
                        emit_entries=True,
                        deterministic=self.deterministic,
                    )
            else:
                select_stream(
                    row,
                    tid,
                    candidates,
                    n,
                    required,
                    hist,
                    staged,
                    self.k,
                    cutlass.Float32,
                    self.threads,
                    self.barrier_id,
                    banks=self.num_banks,
                    emit_entries=True,
                    deterministic=self.deterministic,
                )

            # CTA barrier ensures ALL reads from `candidates[row]` finish before ANY in-place write!
            cute.arch.barrier(barrier_id=self.barrier_id, number_of_threads=self.threads)

            if cutlass.const_expr(self.deterministic):
                # Canonical in-SMEM Bitonic Sort by key_id ascending for Level-1 bitwise determinism
                for s_exp in cutlass.range_constexpr(
                    9 if self.k == 512 else (10 if self.k == 1024 else 11)
                ):
                    size = 1 << (s_exp + 1)
                    for sub_exp in cutlass.range_constexpr(s_exp + 1):
                        sh = s_exp - sub_exp
                        stride = 1 << sh
                        for p in cutlass.range_constexpr(
                            (self.k // 2 + self.threads - 1) // self.threads
                        ):
                            pair = p * self.threads + tid
                            if pair < self.k // 2:
                                lo_i = ((pair >> sh) << (sh + 1)) | (
                                    pair & (stride - 1)
                                )
                                hi_i = lo_i + stride
                                ea = staged[lo_i]
                                eb = staged[hi_i]
                                ka = candidate_index(ea, False)
                                kb = candidate_index(eb, False)
                                if (lo_i & size) == 0:
                                    if ka > kb:
                                        staged[lo_i] = eb
                                        staged[hi_i] = ea
                                else:
                                    if ka < kb:
                                        staged[lo_i] = eb
                                        staged[hi_i] = ea
                        cute.arch.barrier(
                            barrier_id=self.barrier_id, number_of_threads=self.threads
                        )

            # Compute tightened threshold (min score) + max score and scatter K winners in-place across banks
            jump1_ok = cutlass.Int32(0)
            jump2_ok = cutlass.Int32(0)
            cand_tau1 = cutlass.Float32(float("inf"))
            cand_tau2 = cutlass.Float32(float("inf"))
            my_strict1 = cutlass.Int32(0)
            my_strict2 = cutlass.Int32(0)
            if cutlass.const_expr(self.enable_jump):
                jump1_ok = state[7]
                jump2_ok = hist[1289]
                j_lo = float32(cutlass.Uint32(state[5]))
                j_step = float32(cutlass.Uint32(state[6])) / cutlass.Float32(
                    self.bins - 1
                )
                if jump1_ok != 0:
                    b_jump1 = state[4]
                    cand_tau1 = j_lo + (
                        cutlass.Float32(
                            max(
                                cutlass.Int32(0),
                                cutlass.Int32(self.bins - 2) - b_jump1,
                            )
                        )
                        * j_step
                    )
                if jump2_ok != 0:
                    b_jump2 = hist[1288]
                    cand_tau2 = j_lo + (
                        cutlass.Float32(
                            max(
                                cutlass.Int32(0),
                                cutlass.Int32(self.bins - 2) - b_jump2,
                            )
                        )
                        * j_step
                    )
                # Zero 1,024-bucket SMEM tile hash for per-row Empirical Bernstein cluster certificate.
                hist[tid] = cutlass.Int32(0)
                hist[tid + self.threads] = cutlass.Int32(0)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
            win_lo = cutlass.Float32(float("inf"))
            win_hi = cutlass.Float32(float("-inf"))
            next_span = (next_candidates.shape[1] - 8) // self.num_banks
            bank_slots = self.k // self.num_banks
            for si in cutlass.range_constexpr(self.k // self.threads):
                pos = si * self.threads + tid
                win_entry = staged[pos]
                win_score = candidate_score(win_entry, cutlass.Float32, False)
                if win_score == win_score:
                    win_lo = min(win_lo, win_score)
                    win_hi = max(win_hi, win_score)
                else:
                    win_lo = cutlass.Float32(float("-inf"))
                if cutlass.const_expr(self.enable_jump):
                    if (jump1_ok != 0) & (win_score > cand_tau1):
                        my_strict1 += cutlass.Int32(1)
                        tile_b = (
                            candidate_index(win_entry, False) >> cutlass.Int32(8)
                        ) & cutlass.Int32(1023)
                        cute.arch.atomic_add(
                            (hist.iterator + tile_b).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    if (jump2_ok != 0) & (win_score > cand_tau2):
                        my_strict2 += cutlass.Int32(1)
                next_candidates[
                    row, 8 + (pos // bank_slots) * next_span + (pos % bank_slots)
                ] = win_entry

            for step in cutlass.range_constexpr(5):
                win_lo = min(win_lo, cute.arch.shuffle_sync_bfly(win_lo, 1 << step))
                win_hi = max(win_hi, cute.arch.shuffle_sync_bfly(win_hi, 1 << step))
            if cutlass.const_expr(self.enable_jump):
                my_strict1 = cute.arch.warp_redux_sync(my_strict1, "add")
                my_strict2 = cute.arch.warp_redux_sync(my_strict2, "add")
            if lane == 0:
                hist[1200 + warp] = cutlass.Int32(bits32(win_lo))
                hist[1232 + warp] = cutlass.Int32(bits32(win_hi))
                if cutlass.const_expr(self.enable_jump):
                    hist[1264 + warp] = my_strict1
                    hist[1360 + warp] = my_strict2
            cute.arch.barrier(barrier_id=self.barrier_id, number_of_threads=self.threads)

            emp_s2 = cutlass.Int32(0)
            emp_max = cutlass.Int32(0)
            if cutlass.const_expr(self.enable_jump):
                c0 = hist[tid]
                c1 = hist[tid + self.threads]
                my_s2 = c0 * c0 + c1 * c1
                my_m = max(c0, c1)
                my_s2 = cute.arch.warp_redux_sync(my_s2, "add")
                my_m = cute.arch.warp_redux_sync(my_m, "max")
                if lane == 0:
                    hist[1296 + warp] = my_s2
                    hist[1328 + warp] = my_m
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                if lane < self.threads // 32:
                    emp_s2 = hist[1296 + lane]
                    emp_max = hist[1328 + lane]
                emp_s2 = cute.arch.warp_redux_sync(emp_s2, "add")
                emp_max = cute.arch.warp_redux_sync(emp_max, "max")

            win_lo = cutlass.Float32(float("inf"))
            win_hi = cutlass.Float32(float("-inf"))
            strict_prev1 = cutlass.Int32(0)
            strict_prev2 = cutlass.Int32(0)
            if lane < self.threads // 32:
                win_lo = float32(cutlass.Uint32(hist[1200 + lane]))
                win_hi = float32(cutlass.Uint32(hist[1232 + lane]))
                if cutlass.const_expr(self.enable_jump):
                    strict_prev1 = hist[1264 + lane]
                    strict_prev2 = hist[1360 + lane]
            for step in cutlass.range_constexpr(5):
                win_lo = min(win_lo, cute.arch.shuffle_sync_bfly(win_lo, 1 << step))
                win_hi = max(win_hi, cute.arch.shuffle_sync_bfly(win_hi, 1 << step))
            if cutlass.const_expr(self.enable_jump):
                strict_prev1 = cute.arch.warp_redux_sync(strict_prev1, "add")
                strict_prev2 = cute.arch.warp_redux_sync(strict_prev2, "add")
            if tid == 0:
                out_tau = win_lo
                out_cnt = cutlass.Int32(self.k)
                if cutlass.const_expr(self.enable_jump):
                    jump_mu = jump_cert_cfg & cutlass.Int32(0xFFFF)
                    jump_z2_1mf = cutlass.Int32(
                        (cutlass.Uint32(jump_cert_cfg) >> cutlass.Uint32(16))
                        & cutlass.Uint32(0xFFFF)
                    )
                    # Scaled Empirical Bernstein: B_eff = emp_s2 / strict_prev1,
                    # Var(|TopK ∩ P|) = (1 - f) * mu * B_eff = (1 - f) * (mu / strict_prev1) * emp_s2.
                    rhs = (
                        cutlass.Int64(jump_z2_1mf)
                        * cutlass.Int64(jump_mu)
                        * cutlass.Int64(emp_s2)
                    )
                    m1 = strict_prev1 - jump_mu - emp_max
                    t1_cert = (jump_z2_1mf == cutlass.Int32(0)) | (
                        (m1 > cutlass.Int32(0))
                        & (
                            cutlass.Int64(m1)
                            * cutlass.Int64(m1)
                            * cutlass.Int64(strict_prev1)
                            * cutlass.Int64(1024)
                            >= rhs
                        )
                    )
                    t1_ok = (
                        (jump1_ok != 0)
                        & t1_cert
                        & (cand_tau1 > win_lo)
                        & (strict_prev1 > cutlass.Int32(0))
                        & (strict_prev1 < cutlass.Int32(self.k))
                        & (vis_len >= cutlass.Int32(self.k * 8))
                    )
                    m2 = strict_prev2 - jump_mu - cutlass.Int32(2) * emp_max
                    t2_cert = (
                        (jump1_ok != 0)
                        & (strict_prev1 > cutlass.Int32(0))
                        & (m2 > cutlass.Int32(0))
                        & (
                            cutlass.Int64(m2)
                            * cutlass.Int64(m2)
                            * cutlass.Int64(strict_prev1)
                            * cutlass.Int64(1024)
                            >= rhs
                        )
                    )
                    t2_ok = (
                        (jump2_ok != 0)
                        & t2_cert
                        & (cand_tau2 > win_lo)
                        & (strict_prev2 > cutlass.Int32(0))
                        & (strict_prev2 < cutlass.Int32(self.k))
                        & (vis_len >= cutlass.Int32(self.k * 8))
                    )
                    if t1_ok:
                        out_tau = cand_tau1
                        out_cnt = strict_prev1
                    elif t2_ok:
                        out_tau = cand_tau2
                        out_cnt = strict_prev2
                thresholds[row] = out_tau
                samples[row, samples.shape[1] - 32] = win_hi
                samples[row, samples.shape[1] - 31] = out_tau
                samples[row, samples.shape[1] - 30] = win_hi
                next_counts[row] = out_cnt


@functools.lru_cache(maxsize=64)
def compile_ratchet_seed_selector(
    k: int,
    num_banks: int,
    qblock: int,
    *,
    pdl: bool = True,
    deterministic: bool = False,
    has_prior_bounds: bool = False,
    enable_jump: bool = False,
):
    def _cand():
        return cute.runtime.make_fake_tensor(
            cutlass.Int64,
            (cute.sym_int(), cute.sym_int()),
            stride=(cute.sym_int64(), 1),
            assumed_align=16,
        )

    def _vec(dtype):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int(),), stride_order=(0,), assumed_align=16
        )

    f_samp = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (cute.sym_int(), cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=16,
    )
    return cute.compile(
        RatchetSeedSelector(
            k,
            num_banks,
            qblock,
            pdl=pdl,
            deterministic=deterministic,
            has_prior_bounds=has_prior_bounds,
            enable_jump=enable_jump,
        ),
        _cand(),
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        _cand(),
        _vec(cutlass.Float32),
        f_samp,
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
