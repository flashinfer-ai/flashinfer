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
    encode,
    float32,
    key_score,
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
        prev_wave_jumped: bool = False,
        seed_fast: bool = True,
        cache12: bool = False,
        cache8: bool = False,
        min_blocks_override: int = 0,
        tail_unroll4: bool = True,
        jump_cert_mode: str = "centered",
        k3_zoom: bool = False,
    ):
        assert num_banks in (4, 8)
        assert k in (512, 1024, 2048)
        assert jump_cert_mode in ("centered", "uncentered")
        self.k = k
        self.num_banks = num_banks
        self.qblock = qblock
        self.pdl = bool(pdl)
        self.deterministic = bool(deterministic)
        self.has_prior_bounds = bool(has_prior_bounds)
        self.enable_jump = bool(enable_jump)
        self.prev_wave_jumped = bool(prev_wave_jumped)
        self.seed_fast = bool(seed_fast)
        self.cache8 = bool(cache8)
        self.cache12 = bool(cache12) and (k >= 1024) and (not self.cache8)
        self.tail_unroll4 = bool(tail_unroll4)
        self.jump_cert_mode = str(jump_cert_mode)
        self.k3_zoom = bool(k3_zoom)
        self.threads = 512
        self.bins = 1024
        self.barrier_id = 13
        self.bank_threads = self.threads // num_banks  # 64 (8 banks) or 128 (4 banks)
        # 16 items/thread (8,192 entries = 64 KiB SMEM) for K >= 1024 fits W0=32 tiles
        # 100% in SMEM (~86.5 KiB/CTA -> 2 CTAs/SM = 173 KiB << 228 KiB on B200).
        # Optional cache12 (12 items/thread = 6,144 entries = 48 KiB SMEM -> 70.5 KiB/CTA)
        # unlocks 3 CTAs/SM (211.5 KiB <= 228 KiB) when W0/W1 jumps keep candidates <= 6K.
        # 8 items/thread (4,096 entries = 32 KiB SMEM) keeps 4 CTAs/SM occupancy.
        if self.cache8 or k < 1024:
            self.cache_items = 8
        else:
            self.cache_items = 12 if self.cache12 else 16
        self.bank_cache = self.bank_threads * self.cache_items
        if min_blocks_override > 0:
            self.min_blocks = int(min_blocks_override)
        elif self.cache8 or k < 1024:
            self.min_blocks = 4
        else:
            self.min_blocks = 3 if self.cache12 else 2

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
        scanned_tiles: cutlass.Int32,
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
            scanned_tiles,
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
        scanned_tiles: cutlass.Int32,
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
        tile_cnt = cute.recast_tensor(cached, cutlass.Int32)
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
            if cutlass.const_expr(self.has_prior_bounds and not self.prev_wave_jumped)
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
        elif n < required and thresholds[row] == cutlass.Float32(float("-inf")):
            # No score has been discarded: keep the partial seed until later
            # waves contain K visible keys. Bank cursors remain variable here.
            partial_span = (candidates.shape[1] - 8) // self.num_banks
            partial_next_span = (next_candidates.shape[1] - 8) // self.num_banks
            partial_bank_count = cutlass.Int32(candidates[row, bank])
            for partial_offset in cutlass.range(local, partial_bank_count, self.bank_threads):
                next_candidates[row, 8 + bank * partial_next_span + partial_offset] = candidates[
                    row, 8 + bank * partial_span + partial_offset
                ]
            if local == 0:
                next_candidates[row, bank] = cutlass.Int64(partial_bank_count)
            if tid == 0:
                next_counts[row] = n
                samples[row, samples.shape[1] - 32] = cutlass.Float32(float("inf"))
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
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL)
                if cutlass.const_expr(self.seed_fast)
                else cpasync.CopyG2SOp(),
                cutlass.Int64,
                num_bits_per_copy=128,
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
                pack_b = (self.cache_items > 8) or (self.k >= 1024 and self.cache8)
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

                if cutlass.const_expr(
                    self.k >= 1024
                    and (not self.cache8)
                    and (self.tail_unroll4 or not self.cache12)
                ):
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

                    if cutlass.const_expr(
                        self.k >= 1024
                        and (not self.cache8)
                        and (self.tail_unroll4 or not self.cache12)
                    ):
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
                elif cutlass.const_expr(self.k3_zoom):
                    # In-SMEM crossing-bin zoom-in + exact mass-tie fast path.
                    # Eliminates 4-pass global select_stream on attention sinks (outlier hi_val)
                    # and repeated-chunk / quantized mass ties (multiturn, 5%/20% ties).
                    zoom_done = cutlass.Boolean(False)
                    my_clo = cutlass.Float32(float("inf"))
                    my_chi = cutlass.Float32(float("-inf"))
                    has_cnum = cutlass.Boolean(False)
                    has_cnan = cutlass.Boolean(False)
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
                            if b == crossing:
                                sc = candidate_score(
                                    cached[bank * self.bank_cache + offset],
                                    cutlass.Float32,
                                    False,
                                )
                                if sc == sc:
                                    my_clo = min(my_clo, sc)
                                    my_chi = max(my_chi, sc)
                                    has_cnum = cutlass.Boolean(True)
                                else:
                                    has_cnan = cutlass.Boolean(True)
                    for offset in cutlass.range(
                        self.bank_cache + local, bank_count, self.bank_threads
                    ):
                        sc = candidate_score(
                            candidates[row, 8 + bank * span + offset],
                            cutlass.Float32,
                            False,
                        )
                        if _numeric_bucket(sc, lo_val, inv_span, self.bins) == crossing:
                            if sc == sc:
                                my_clo = min(my_clo, sc)
                                my_chi = max(my_chi, sc)
                                has_cnum = cutlass.Boolean(True)
                            else:
                                has_cnan = cutlass.Boolean(True)
                    ck_hi = cutlass.Uint32(0xFFFFFFFF)
                    ck_lo = cutlass.Uint32(0)
                    if has_cnum:
                        ck_hi = score_key(my_chi)
                        ck_lo = score_key(my_clo)
                    ck_hi = cute.arch.warp_redux_sync(ck_hi, "umin")
                    ck_lo = cute.arch.warp_redux_sync(ck_lo, "umax")
                    wnan = cute.arch.vote_any_sync(has_cnan)
                    if lane == 0:
                        hist[1232 + warp] = cutlass.Int32(ck_lo)
                        hist[1264 + warp] = cutlass.Int32(ck_hi)
                        hist[1344 + warp] = cutlass.Int32(1) if wnan else cutlass.Int32(0)
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )
                    r_lo = cutlass.Uint32(0)
                    r_hi = cutlass.Uint32(0xFFFFFFFF)
                    any_nan_i = cutlass.Int32(0)
                    if lane < self.threads // 32:
                        r_lo = cutlass.Uint32(hist[1232 + lane])
                        r_hi = cutlass.Uint32(hist[1264 + lane])
                        any_nan_i = hist[1344 + lane]
                    r_lo = cute.arch.warp_redux_sync(r_lo, "umax")
                    r_hi = cute.arch.warp_redux_sync(r_hi, "umin")
                    any_nan_i = cute.arch.warp_redux_sync(any_nan_i, "add")
                    z_lo = cutlass.Float32(float("inf"))
                    z_hi = cutlass.Float32(float("-inf"))
                    if r_hi != cutlass.Uint32(0xFFFFFFFF):
                        z_lo = key_score(r_lo)
                        z_hi = key_score(r_hi)
                    if (
                        cutlass.const_expr(not self.deterministic)
                        and (any_nan_i == cutlass.Int32(0))
                        & (r_hi != cutlass.Uint32(0xFFFFFFFF))
                        & (z_lo == z_hi)
                    ):
                        # Mass-tie fast path: all crossing items have identical FP32 score.
                        zoom_done = cutlass.Boolean(True)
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
                                if b < crossing:
                                    pos = cute.arch.atomic_add(
                                        (hist.iterator + b).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    staged[pos] = cached[bank * self.bank_cache + offset]
                                elif b == crossing:
                                    pos = cute.arch.atomic_add(
                                        (state.iterator + 3).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    if pos < need:
                                        staged[above + pos] = cached[
                                            bank * self.bank_cache + offset
                                        ]
                        for offset in cutlass.range(
                            self.bank_cache + local, bank_count, self.bank_threads
                        ):
                            entry = candidates[row, 8 + bank * span + offset]
                            sc = candidate_score(entry, cutlass.Float32, False)
                            b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                            if b < crossing:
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
                                if pos < need:
                                    staged[above + pos] = entry
                    else:
                        z_span = z_hi - z_lo
                        use_zoom2 = (
                            (any_nan_i == cutlass.Int32(0))
                            & (z_span > cutlass.Float32(0.0))
                            & (z_span < cutlass.Float32(float("inf")))
                            & (z_lo > cutlass.Float32(float("-inf")))
                            & (z_hi < cutlass.Float32(float("inf")))
                        )
                        if use_zoom2:
                            # Scatter strictly-above winners into staged[0..above-1] before reusing hist[0..1023].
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
                                    if b < crossing:
                                        pos = cute.arch.atomic_add(
                                            (hist.iterator + b).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        staged[pos] = cached[
                                            bank * self.bank_cache + offset
                                        ]
                            for offset in cutlass.range(
                                self.bank_cache + local, bank_count, self.bank_threads
                            ):
                                entry = candidates[row, 8 + bank * span + offset]
                                sc = candidate_score(entry, cutlass.Float32, False)
                                b = _numeric_bucket(sc, lo_val, inv_span, self.bins)
                                if b < crossing:
                                    pos = cute.arch.atomic_add(
                                        (hist.iterator + b).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    staged[pos] = entry
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            hist[2 * tid] = cutlass.Int32(0)
                            hist[2 * tid + 1] = cutlass.Int32(0)
                            if tid == 0:
                                state[3] = cutlass.Int32(0)
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            inv_span2 = cutlass.Float32(0.0)
                            if (z_span >= cutlass.Float32(1.2037062152420224e-35)) & (
                                z_span <= cutlass.Float32(8.307674973655724e34)
                            ):
                                inv_span2 = cutlass.Float32(
                                    self.bins - 1
                                ) * cute.arch.rcp_approx(z_span)
                            else:
                                inv_span2 = cutlass.Float32(self.bins - 1) / z_span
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
                                    if b == crossing:
                                        sc = candidate_score(
                                            cached[bank * self.bank_cache + offset],
                                            cutlass.Float32,
                                            False,
                                        )
                                        b2 = _numeric_bucket(
                                            sc, z_lo, inv_span2, self.bins
                                        )
                                        cute.arch.atomic_add(
                                            (hist.iterator + b2).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                            for offset in cutlass.range(
                                self.bank_cache + local, bank_count, self.bank_threads
                            ):
                                sc = candidate_score(
                                    candidates[row, 8 + bank * span + offset],
                                    cutlass.Float32,
                                    False,
                                )
                                if (
                                    _numeric_bucket(sc, lo_val, inv_span, self.bins)
                                    == crossing
                                ):
                                    b2 = _numeric_bucket(sc, z_lo, inv_span2, self.bins)
                                    cute.arch.atomic_add(
                                        (hist.iterator + b2).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            # 1-barrier 1024-bin prefix scan for target `need`
                            z_c0 = hist[2 * tid]
                            z_c1 = hist[2 * tid + 1]
                            z_ps = z_c0 + z_c1
                            z_inc = z_ps
                            for step in cutlass.range_constexpr(5):
                                delta = 1 << step
                                other = cute.arch.shuffle_sync_up(
                                    z_inc, delta, mask=-1, mask_and_clamp=0
                                )
                                if lane >= delta:
                                    z_inc += other
                            if lane == 31:
                                hist[1312 + warp] = z_inc
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            z_prior = cutlass.Int32(0)
                            if lane < warp:
                                z_prior = hist[1312 + lane]
                            z_prior = cute.arch.warp_redux_sync(z_prior, "add")
                            z_base = z_prior + (z_inc - z_ps)
                            z_excl0 = z_base
                            z_excl1 = z_base + z_c0
                            z_incl0 = z_excl1
                            z_incl1 = z_excl1 + z_c1
                            hist[2 * tid] = z_excl0
                            hist[2 * tid + 1] = z_excl1
                            if (z_excl0 < need) & (z_incl0 >= need):
                                state[0] = cutlass.Int32(2 * tid)
                                state[1] = z_excl0
                                state[2] = z_c0
                            elif (z_excl1 < need) & (z_incl1 >= need):
                                state[0] = cutlass.Int32(2 * tid + 1)
                                state[1] = z_excl1
                                state[2] = z_c1
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            crossing2 = state[0]
                            above2 = state[1]
                            m_cross2 = state[2]
                            need2 = need - above2
                            whole2 = m_cross2 == need2
                            if (m_cross2 <= cutlass.Int32(128)) | whole2:
                                zoom_done = cutlass.Boolean(True)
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
                                        if b == crossing:
                                            entry = cached[
                                                bank * self.bank_cache + offset
                                            ]
                                            sc = candidate_score(
                                                entry, cutlass.Float32, False
                                            )
                                            b2 = _numeric_bucket(
                                                sc, z_lo, inv_span2, self.bins
                                            )
                                            if (b2 < crossing2) | (
                                                whole2 & (b2 == crossing2)
                                            ):
                                                pos = cute.arch.atomic_add(
                                                    (hist.iterator + b2).llvm_ptr,
                                                    cutlass.Int32(1),
                                                    sem="relaxed",
                                                    scope="cta",
                                                )
                                                staged[above + pos] = entry
                                            elif b2 == crossing2:
                                                pos = cute.arch.atomic_add(
                                                    (state.iterator + 3).llvm_ptr,
                                                    cutlass.Int32(1),
                                                    sem="relaxed",
                                                    scope="cta",
                                                )
                                                ck[pos] = cutlass.Int32(score_key(sc))
                                                ci[pos] = entry
                                for offset in cutlass.range(
                                    self.bank_cache + local,
                                    bank_count,
                                    self.bank_threads,
                                ):
                                    entry = candidates[row, 8 + bank * span + offset]
                                    sc = candidate_score(entry, cutlass.Float32, False)
                                    if (
                                        _numeric_bucket(sc, lo_val, inv_span, self.bins)
                                        == crossing
                                    ):
                                        b2 = _numeric_bucket(
                                            sc, z_lo, inv_span2, self.bins
                                        )
                                        if (b2 < crossing2) | (
                                            whole2 & (b2 == crossing2)
                                        ):
                                            pos = cute.arch.atomic_add(
                                                (hist.iterator + b2).llvm_ptr,
                                                cutlass.Int32(1),
                                                sem="relaxed",
                                                scope="cta",
                                            )
                                            staged[above + pos] = entry
                                        elif b2 == crossing2:
                                            pos = cute.arch.atomic_add(
                                                (state.iterator + 3).llvm_ptr,
                                                cutlass.Int32(1),
                                                sem="relaxed",
                                                scope="cta",
                                            )
                                            ck[pos] = cutlass.Int32(score_key(sc))
                                            ci[pos] = entry
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                if not whole2:
                                    for item in cutlass.range(
                                        warp, m_cross2, self.threads // 32
                                    ):
                                        key = cutlass.Uint32(ck[item])
                                        my_id = candidate_index(ci[item], False)
                                        rank = cutlass.Int32(0)
                                        for base in cutlass.range(0, m_cross2, 32):
                                            j_i = base + lane
                                            other_key = cutlass.Uint32(0xFFFFFFFF)
                                            other_id = cutlass.Int32(0x7FFFFFFF)
                                            if j_i < m_cross2:
                                                other_key = cutlass.Uint32(ck[j_i])
                                                other_id = candidate_index(
                                                    ci[j_i], False
                                                )
                                            less = (j_i < m_cross2) & (
                                                (other_key < key)
                                                | (
                                                    (other_key == key)
                                                    & (other_id < my_id)
                                                )
                                            )
                                            rank += cutlass.Int32(
                                                cute.arch.popc(
                                                    cute.arch.vote_ballot_sync(less)
                                                )
                                            )
                                        if lane == 0 and rank < need2:
                                            staged[above + above2 + rank] = ci[item]
                            elif cutlass.const_expr(not self.deterministic):
                                # Check combined attention-sink + mass-ties inside crossing2.
                                my_c2lo = cutlass.Float32(float("inf"))
                                my_c2hi = cutlass.Float32(float("-inf"))
                                has_c2 = cutlass.Boolean(False)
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
                                        if b == crossing:
                                            sc = candidate_score(
                                                cached[bank * self.bank_cache + offset],
                                                cutlass.Float32,
                                                False,
                                            )
                                            if (
                                                _numeric_bucket(
                                                    sc, z_lo, inv_span2, self.bins
                                                )
                                                == crossing2
                                            ):
                                                my_c2lo = min(my_c2lo, sc)
                                                my_c2hi = max(my_c2hi, sc)
                                                has_c2 = cutlass.Boolean(True)
                                for offset in cutlass.range(
                                    self.bank_cache + local,
                                    bank_count,
                                    self.bank_threads,
                                ):
                                    sc = candidate_score(
                                        candidates[row, 8 + bank * span + offset],
                                        cutlass.Float32,
                                        False,
                                    )
                                    if (
                                        _numeric_bucket(sc, lo_val, inv_span, self.bins)
                                        == crossing
                                    ) & (
                                        _numeric_bucket(sc, z_lo, inv_span2, self.bins)
                                        == crossing2
                                    ):
                                        my_c2lo = min(my_c2lo, sc)
                                        my_c2hi = max(my_c2hi, sc)
                                        has_c2 = cutlass.Boolean(True)
                                c2k_hi = cutlass.Uint32(0xFFFFFFFF)
                                c2k_lo = cutlass.Uint32(0)
                                if has_c2:
                                    c2k_hi = score_key(my_c2hi)
                                    c2k_lo = score_key(my_c2lo)
                                c2k_hi = cute.arch.warp_redux_sync(c2k_hi, "umin")
                                c2k_lo = cute.arch.warp_redux_sync(c2k_lo, "umax")
                                if lane == 0:
                                    hist[1232 + warp] = cutlass.Int32(c2k_lo)
                                    hist[1264 + warp] = cutlass.Int32(c2k_hi)
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                r2_lo = cutlass.Uint32(0)
                                r2_hi = cutlass.Uint32(0xFFFFFFFF)
                                if lane < self.threads // 32:
                                    r2_lo = cutlass.Uint32(hist[1232 + lane])
                                    r2_hi = cutlass.Uint32(hist[1264 + lane])
                                r2_lo = cute.arch.warp_redux_sync(r2_lo, "umax")
                                r2_hi = cute.arch.warp_redux_sync(r2_hi, "umin")
                                if (r2_hi != cutlass.Uint32(0xFFFFFFFF)) & (
                                    key_score(r2_lo) == key_score(r2_hi)
                                ):
                                    zoom_done = cutlass.Boolean(True)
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
                                            if b == crossing:
                                                entry = cached[
                                                    bank * self.bank_cache + offset
                                                ]
                                                sc = candidate_score(
                                                    entry, cutlass.Float32, False
                                                )
                                                b2 = _numeric_bucket(
                                                    sc, z_lo, inv_span2, self.bins
                                                )
                                                if b2 < crossing2:
                                                    pos = cute.arch.atomic_add(
                                                        (hist.iterator + b2).llvm_ptr,
                                                        cutlass.Int32(1),
                                                        sem="relaxed",
                                                        scope="cta",
                                                    )
                                                    staged[above + pos] = entry
                                                elif b2 == crossing2:
                                                    pos = cute.arch.atomic_add(
                                                        (state.iterator + 3).llvm_ptr,
                                                        cutlass.Int32(1),
                                                        sem="relaxed",
                                                        scope="cta",
                                                    )
                                                    if pos < need2:
                                                        staged[
                                                            above + above2 + pos
                                                        ] = entry
                                    for offset in cutlass.range(
                                        self.bank_cache + local,
                                        bank_count,
                                        self.bank_threads,
                                    ):
                                        entry = candidates[
                                            row, 8 + bank * span + offset
                                        ]
                                        sc = candidate_score(
                                            entry, cutlass.Float32, False
                                        )
                                        if (
                                            _numeric_bucket(
                                                sc, lo_val, inv_span, self.bins
                                            )
                                            == crossing
                                        ):
                                            b2 = _numeric_bucket(
                                                sc, z_lo, inv_span2, self.bins
                                            )
                                            if b2 < crossing2:
                                                pos = cute.arch.atomic_add(
                                                    (hist.iterator + b2).llvm_ptr,
                                                    cutlass.Int32(1),
                                                    sem="relaxed",
                                                    scope="cta",
                                                )
                                                staged[above + pos] = entry
                                            elif b2 == crossing2:
                                                pos = cute.arch.atomic_add(
                                                    (state.iterator + 3).llvm_ptr,
                                                    cutlass.Int32(1),
                                                    sem="relaxed",
                                                    scope="cta",
                                                )
                                                if pos < need2:
                                                    staged[above + above2 + pos] = entry
                    if not zoom_done:
                        cute.arch.barrier(
                            barrier_id=self.barrier_id, number_of_threads=self.threads
                        )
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
                if cutlass.const_expr(self.jump_cert_mode == "centered"):
                    # Zero 4,096-entry collision-free tile counter aliased onto dead `cached` SMEM
                    # (0 extra SMEM bytes; 2,048 Int64 = 16 KiB <= 32..64 KiB `cached`).
                    for zj in cutlass.range_constexpr(4):
                        cached[zj * self.threads + tid] = cutlass.Int64(0)
                else:
                    # Zero 1,024-bucket SMEM tile hash for per-row Empirical Bernstein cluster certificate.
                    hist[tid] = cutlass.Int32(0)
                    hist[tid + self.threads] = cutlass.Int32(0)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
            next_span = (next_candidates.shape[1] - 8) // self.num_banks
            bank_slots = self.k // self.num_banks
            win_lo = cutlass.Float32(float("inf"))
            win_hi = cutlass.Float32(float("-inf"))
            if cutlass.const_expr(self.seed_fast):
                has_nan = cutlass.Boolean(False)
                has_num = cutlass.Boolean(False)
                if cutlass.const_expr(self.k >= 1024):
                    write_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(),
                        cutlass.Int64,
                        num_bits_per_copy=128,
                    )
                    for si in cutlass.range_constexpr((self.k // self.threads) // 2):
                        pos = (si * self.threads + tid) * 2
                        e0 = staged[pos]
                        e1 = staged[pos + 1]
                        s0 = candidate_score(e0, cutlass.Float32, False)
                        s1 = candidate_score(e1, cutlass.Float32, False)
                        if s0 == s0:
                            win_lo = min(win_lo, s0)
                            win_hi = max(win_hi, s0)
                            has_num = cutlass.Boolean(True)
                        else:
                            has_nan = cutlass.Boolean(True)
                        if s1 == s1:
                            win_lo = min(win_lo, s1)
                            win_hi = max(win_hi, s1)
                            has_num = cutlass.Boolean(True)
                        else:
                            has_nan = cutlass.Boolean(True)
                        if cutlass.const_expr(self.enable_jump):
                            if (jump1_ok != 0) & (s0 > cand_tau1):
                                my_strict1 += cutlass.Int32(1)
                                if cutlass.const_expr(
                                    self.jump_cert_mode == "centered"
                                ):
                                    tile_b0 = (
                                        candidate_index(e0, False) >> cutlass.Int32(8)
                                    ) & cutlass.Int32(4095)
                                    cute.arch.atomic_add(
                                        (tile_cnt.iterator + tile_b0).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                else:
                                    tile_b0 = (
                                        candidate_index(e0, False) >> cutlass.Int32(8)
                                    ) & cutlass.Int32(1023)
                                    cute.arch.atomic_add(
                                        (hist.iterator + tile_b0).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                            if (jump2_ok != 0) & (s0 > cand_tau2):
                                my_strict2 += cutlass.Int32(1)
                            if (jump1_ok != 0) & (s1 > cand_tau1):
                                my_strict1 += cutlass.Int32(1)
                                if cutlass.const_expr(
                                    self.jump_cert_mode == "centered"
                                ):
                                    tile_b1 = (
                                        candidate_index(e1, False) >> cutlass.Int32(8)
                                    ) & cutlass.Int32(4095)
                                    cute.arch.atomic_add(
                                        (tile_cnt.iterator + tile_b1).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                else:
                                    tile_b1 = (
                                        candidate_index(e1, False) >> cutlass.Int32(8)
                                    ) & cutlass.Int32(1023)
                                    cute.arch.atomic_add(
                                        (hist.iterator + tile_b1).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                            if (jump2_ok != 0) & (s1 > cand_tau2):
                                my_strict2 += cutlass.Int32(1)
                        bank_id = pos // bank_slots
                        slot = pos % bank_slots
                        src = cute.make_tensor(
                            (staged.iterator + pos).align(16), cute.make_layout(2)
                        )
                        dst = cute.make_tensor(
                            (
                                next_candidates.iterator
                                + cutlass.Int64(row) * next_candidates.stride[0]
                                + 8
                                + bank_id * next_span
                                + slot
                            ).align(16),
                            cute.make_layout(2),
                        )
                        cute.copy(write_atom, src, dst)
                else:
                    for si in cutlass.range_constexpr(self.k // self.threads):
                        pos = si * self.threads + tid
                        win_entry = staged[pos]
                        win_score = candidate_score(win_entry, cutlass.Float32, False)
                        if win_score == win_score:
                            win_lo = min(win_lo, win_score)
                            win_hi = max(win_hi, win_score)
                            has_num = cutlass.Boolean(True)
                        else:
                            has_nan = cutlass.Boolean(True)
                        if cutlass.const_expr(self.enable_jump):
                            if (jump1_ok != 0) & (win_score > cand_tau1):
                                my_strict1 += cutlass.Int32(1)
                                if cutlass.const_expr(
                                    self.jump_cert_mode == "centered"
                                ):
                                    tile_b = (
                                        candidate_index(win_entry, False)
                                        >> cutlass.Int32(8)
                                    ) & cutlass.Int32(4095)
                                    cute.arch.atomic_add(
                                        (tile_cnt.iterator + tile_b).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                else:
                                    tile_b = (
                                        candidate_index(win_entry, False)
                                        >> cutlass.Int32(8)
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
                            row,
                            8 + (pos // bank_slots) * next_span + (pos % bank_slots),
                        ] = win_entry

                k_lo = cutlass.Uint32(0)
                k_hi = cutlass.Uint32(0xFFFFFFFF)
                if has_num:
                    k_lo = score_key(win_lo)
                    k_hi = score_key(win_hi)
                if has_nan:
                    k_lo = cutlass.Uint32(0xFF800000)
                k_lo = cute.arch.warp_redux_sync(k_lo, "umax")
                k_hi = cute.arch.warp_redux_sync(k_hi, "umin")
                if cutlass.const_expr(self.enable_jump):
                    my_strict1 = cute.arch.warp_redux_sync(my_strict1, "add")
                    my_strict2 = cute.arch.warp_redux_sync(my_strict2, "add")
                if lane == 0:
                    hist[1200 + warp] = cutlass.Int32(k_lo)
                    hist[1232 + warp] = cutlass.Int32(k_hi)
                    if cutlass.const_expr(self.enable_jump):
                        hist[1264 + warp] = my_strict1
                        hist[1360 + warp] = my_strict2
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                emp_s2 = cutlass.Int32(0)
                emp_max = cutlass.Int32(0)
                if cutlass.const_expr(self.enable_jump):
                    if cutlass.const_expr(self.jump_cert_mode == "centered"):
                        my_s2 = cutlass.Int32(0)
                        my_m = cutlass.Int32(0)
                        for rj in cutlass.range_constexpr(8):
                            c_rj = tile_cnt[rj * self.threads + tid]
                            my_s2 += c_rj * c_rj
                            my_m = max(my_m, c_rj)
                    else:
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

                c_lo = cutlass.Uint32(0)
                c_hi = cutlass.Uint32(0xFFFFFFFF)
                strict_prev1 = cutlass.Int32(0)
                strict_prev2 = cutlass.Int32(0)
                if lane < self.threads // 32:
                    c_lo = cutlass.Uint32(hist[1200 + lane])
                    c_hi = cutlass.Uint32(hist[1232 + lane])
                    if cutlass.const_expr(self.enable_jump):
                        strict_prev1 = hist[1264 + lane]
                        strict_prev2 = hist[1360 + lane]
                c_lo = cute.arch.warp_redux_sync(c_lo, "umax")
                c_hi = cute.arch.warp_redux_sync(c_hi, "umin")
                win_lo = cutlass.Float32(float("inf"))
                win_hi = cutlass.Float32(float("-inf"))
                if c_lo != cutlass.Uint32(0):
                    win_lo = key_score(c_lo)
                if c_hi != cutlass.Uint32(0xFFFFFFFF):
                    win_hi = key_score(c_hi)
                if cutlass.const_expr(self.enable_jump):
                    strict_prev1 = cute.arch.warp_redux_sync(strict_prev1, "add")
                    strict_prev2 = cute.arch.warp_redux_sync(strict_prev2, "add")
            else:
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
                            if cutlass.const_expr(self.jump_cert_mode == "centered"):
                                tile_b = (
                                    candidate_index(win_entry, False)
                                    >> cutlass.Int32(8)
                                ) & cutlass.Int32(4095)
                                cute.arch.atomic_add(
                                    (tile_cnt.iterator + tile_b).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                            else:
                                tile_b = (
                                    candidate_index(win_entry, False)
                                    >> cutlass.Int32(8)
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
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                emp_s2 = cutlass.Int32(0)
                emp_max = cutlass.Int32(0)
                if cutlass.const_expr(self.enable_jump):
                    if cutlass.const_expr(self.jump_cert_mode == "centered"):
                        my_s2 = cutlass.Int32(0)
                        my_m = cutlass.Int32(0)
                        for rj in cutlass.range_constexpr(8):
                            c_rj = tile_cnt[rj * self.threads + tid]
                            my_s2 += c_rj * c_rj
                            my_m = max(my_m, c_rj)
                    else:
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
                    # Empirical Bernstein finite-population cluster certificate:
                    # "centered" uses collision-free 4,096-entry exact tile counts with centered
                    # sample variance S_c = emp_s2 - strict_prev1^2 / scanned_tiles and Bennett
                    # linear term (z^2(1-f)/3) * emp_max (matching RatchetDenseW0Selector).
                    t1_cert = cutlass.Boolean(False)
                    t2_cert = cutlass.Boolean(False)
                    if cutlass.const_expr(self.jump_cert_mode == "centered"):
                        if scanned_tiles >= cutlass.Int32(2):
                            z2_1mf_f = cutlass.Float32(jump_z2_1mf) * cutlass.Float32(
                                1.0 / 1024.0
                            )
                            nt_f = cutlass.Float32(scanned_tiles)
                            ss_c = max(
                                cutlass.Float32(0.0),
                                cutlass.Float32(emp_s2)
                                - cutlass.Float32(strict_prev1 * strict_prev1) / nt_f,
                            )
                            var_req = (
                                z2_1mf_f
                                * (
                                    nt_f
                                    / cutlass.Float32(scanned_tiles - cutlass.Int32(1))
                                )
                                * ss_c
                            )
                            bennett = (
                                z2_1mf_f * cutlass.Float32(1.0 / 3.0)
                            ) * cutlass.Float32(emp_max)
                            m1_f = cutlass.Float32(strict_prev1 - jump_mu) - bennett
                            t1_cert = (jump_z2_1mf == cutlass.Int32(0)) | (
                                (m1_f > cutlass.Float32(0.0))
                                & (m1_f * m1_f >= var_req)
                            )
                            m2_f = cutlass.Float32(strict_prev2 - jump_mu) - bennett
                            t2_cert = (
                                (jump1_ok != 0)
                                & (strict_prev1 > cutlass.Int32(0))
                                & (
                                    (jump_z2_1mf == cutlass.Int32(0))
                                    | (
                                        (m2_f > cutlass.Float32(0.0))
                                        & (m2_f * m2_f >= var_req)
                                    )
                                )
                            )
                    else:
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
                    t1_ok = (
                        (jump1_ok != 0)
                        & t1_cert
                        & (cand_tau1 > win_lo)
                        & (strict_prev1 > cutlass.Int32(0))
                        & (strict_prev1 < cutlass.Int32(self.k))
                        & (vis_len >= cutlass.Int32(self.k * 8))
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
            if tid < self.num_banks:
                next_candidates[row, tid] = cutlass.Int64(self.k // self.num_banks)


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
    prev_wave_jumped: bool = False,
    seed_fast: bool = True,
    cache12: bool = False,
    cache8: bool = False,
    min_blocks_override: int = 0,
    tail_unroll4: bool = True,
    jump_cert_mode: str = "centered",
    k3_zoom: bool = False,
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
            prev_wave_jumped=prev_wave_jumped,
            seed_fast=seed_fast,
            cache12=cache12,
            cache8=cache8,
            min_blocks_override=min_blocks_override,
            tail_unroll4=tail_unroll4,
            jump_cert_mode=jump_cert_mode,
            k3_zoom=k3_zoom,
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
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


class RatchetDenseW0Selector:
    """Zero-spill hot-path Dense FP32 W0 K3_seed selector (half HBM & half SMEM).

    Reads raw 4-byte FP32 scores written by W0_K2 (`w0_dense`, aliased onto `self.buf`)
    into 16 KiB (K=512, 4,096 keys) or 32 KiB (K>=1024, 8,192 keys) SMEM via 128-bit
    `cp.async`, caches per-thread visibility in a single `vis_mask` register, and runs
    the fast 1,024-bin linear histogram + crossing-bin exact selector.

    Cold rows (`not use_linear` or `m_cross > 128`, e.g. heavy tie plateaus) leave
    `w0_dense[row]` untouched and enqueue `row` into `fb_queue` for the separate
    unrestricted-register `RatchetDenseW0Fallback` kernel — keeping hot-path register
    pressure well below the 32-reg (K=512, 4 CTAs/SM) and 64-reg (K=2048) ceilings.
    """

    def __init__(
        self,
        k: int,
        num_banks: int,
        qblock: int,
        *,
        pdl: bool = True,
        deterministic: bool = False,
        fast_w0k3: bool = True,
        min_blocks_override: int = 0,
        enable_jump: bool = False,
        jump_cert_mode: str = "centered",
        max_keys: int = 0,
        k3_zoom: bool = False,
    ):
        assert num_banks in (4, 8)
        assert k in (512, 1024, 2048)
        assert jump_cert_mode in ("centered", "uncentered")
        assert not (enable_jump and not fast_w0k3)
        self.k = k
        self.num_banks = num_banks
        self.qblock = qblock
        self.pdl = bool(pdl)
        self.deterministic = bool(deterministic)
        self.fast_w0k3 = bool(fast_w0k3)
        self.enable_jump = bool(enable_jump)
        self.jump_cert_mode = str(jump_cert_mode)
        self.k3_zoom = bool(k3_zoom)
        self.threads = 512
        self.bins = 1024
        self.barrier_id = 13
        self.max_keys = int(max_keys) if max_keys > 0 else (4096 if k == 512 else 8192)
        assert self.max_keys in (4096, 8192, 12288)
        self.items_per_thread = self.max_keys // self.threads  # Fits the 32-bit visibility mask.
        if min_blocks_override > 0:
            self.min_blocks = int(min_blocks_override)
        elif self.fast_w0k3:
            # 12288 keys (24 items/thread) or k3_zoom uses 2 CTAs/SM (64-reg budget) for zero spills;
            # 8192 keys fits 3 CTAs/SM (40-reg budget); 4096 keys fits 4 CTAs/SM.
            if self.max_keys > 8192 or self.k3_zoom:
                self.min_blocks = 2
            elif k >= 1024 or self.max_keys > 4096:
                self.min_blocks = 3
            else:
                self.min_blocks = 4
        else:
            self.min_blocks = 2 if (k >= 1024 or self.max_keys > 4096) else 4

    @cute.jit
    def __call__(
        self,
        w0_dense: cute.Tensor,
        w0_tiles: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        next_candidates: cute.Tensor,
        thresholds: cute.Tensor,
        samples: cute.Tensor,
        fb_queue: cute.Tensor,
        next_counts: cute.Tensor,
        jump_rank: cutlass.Int32,
        jump_cert_cfg: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w0_dense,
            w0_tiles,
            starts,
            ends,
            next_candidates,
            thresholds,
            samples,
            fb_queue,
            next_counts,
            jump_rank,
            jump_cert_cfg,
        ).launch(
            grid=(starts.shape[0], 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        w0_dense: cute.Tensor,
        w0_tiles: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        next_candidates: cute.Tensor,
        thresholds: cute.Tensor,
        samples: cute.Tensor,
        fb_queue: cute.Tensor,
        next_counts: cute.Tensor,
        jump_rank: cutlass.Int32,
        jump_cert_cfg: cutlass.Int32,
    ):
        pdl_prologue(self.pdl)
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = tid // 32

        mem = indexer_memory.SmemAllocator()
        cached_f32 = mem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(self.max_keys),
            byte_alignment=128,
        )
        tile_cnt = cute.recast_tensor(cached_f32, cutlass.Int32)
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
        sTiles = mem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout(64),
            byte_alignment=16,
        )
        state = cute.make_tensor(hist.iterator + 1280, cute.make_layout(8))

        row_start = starts[row]
        row_end = ends[row]
        vis_len = row_end - row_start
        required = min(cutlass.Int32(self.k), vis_len)

        if vis_len <= cutlass.Int32(self.k):
            if tid < self.num_banks:
                next_candidates[row, tid] = cutlass.Int64(0)
            if tid == 0:
                thresholds[row] = cutlass.Float32(float("-inf"))
                next_counts[row] = required
        else:
            num_tiles = w0_tiles.shape[1]
            w0_keys = num_tiles * cutlass.Int32(256)
            if cutlass.const_expr(not self.fast_w0k3):
                if tid < num_tiles:
                    sTiles[tid] = w0_tiles[0, tid]

            # 128-bit cp.async (4 floats = 16 B) caches 100% of W0 scores into SMEM.
            copy_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL)
                if cutlass.const_expr(self.fast_w0k3)
                else cpasync.CopyG2SOp(),
                cutlass.Float32,
                num_bits_per_copy=128,
            )
            for group in cutlass.range_constexpr(self.items_per_thread // 4):
                offset = group * (self.threads * 4) + tid * 4
                if offset < w0_keys:
                    src = cute.make_tensor(
                        (
                            w0_dense.iterator
                            + cutlass.Int64(row) * w0_dense.stride[0]
                            + offset
                        ).align(16),
                        cute.make_layout(4),
                    )
                    dst = cute.make_tensor(
                        (cached_f32.iterator + offset).align(16),
                        cute.make_layout(4),
                    )
                    cute.copy(copy_atom, src, dst)
            cute.arch.cp_async_commit_group()
            hist[tid] = cutlass.Int32(0)
            hist[tid + self.threads] = cutlass.Int32(0)
            if cutlass.const_expr(self.fast_w0k3):
                if tid < 6:
                    state[tid] = (
                        cutlass.Int32(self.bins)
                        if ((tid == 4) | (tid == 5))
                        else cutlass.Int32(0)
                    )
                if warp == 0:
                    t_min = cutlass.Int32(0x7FFFFFFF)
                    t_max = cutlass.Int32(-1)
                    if cutlass.const_expr(self.max_keys > 8192):
                        for tile_group in cutlass.range_constexpr(2):
                            tile_slot = tile_group * 32 + lane
                            if tile_slot < num_tiles:
                                tv = w0_tiles[0, tile_slot]
                                sTiles[tile_slot] = tv
                                t_min = min(t_min, tv)
                                t_max = max(t_max, tv)
                    else:
                        if lane < num_tiles:
                            tv = w0_tiles[0, lane]
                            sTiles[lane] = tv
                            t_min = tv
                            t_max = tv
                    t_min = cute.arch.warp_redux_sync(t_min, "min")
                    t_max = cute.arch.warp_redux_sync(t_max, "max")
                    if lane == 0:
                        state[6] = t_min
                        state[7] = t_max
            else:
                if tid < 8:
                    state[tid] = (
                        cutlass.Int32(self.bins)
                        if ((tid == 4) | (tid == 5))
                        else cutlass.Int32(0)
                    )
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )

            # Pass 1: build 1-register vis_mask + count visible keys + min/max finite score
            vis_mask = cutlass.Uint32(0)
            my_vis = cutlass.Int32(0)
            my_lo = cutlass.Float32(float("inf"))
            my_hi = cutlass.Float32(float("-inf"))
            lane_off = tid & cutlass.Int32(255)
            half_tile = tid >> cutlass.Int32(8)
            if cutlass.const_expr(self.fast_w0k3):
                all_vis = (
                    (row_start <= state[6] * cutlass.Int32(256))
                    & (row_end >= (state[7] + cutlass.Int32(1)) * cutlass.Int32(256))
                    & (w0_keys == cutlass.Int32(self.max_keys))
                )
                has_num = cutlass.Boolean(False)
                if all_vis:
                    vis_mask = cutlass.Uint32((1 << self.items_per_thread) - 1)
                    for j in cutlass.range_constexpr(self.items_per_thread):
                        sc = cached_f32[j * self.threads + tid]
                        if sc == sc:
                            my_lo = min(my_lo, sc)
                            my_hi = max(my_hi, sc)
                            has_num = cutlass.Boolean(True)
                else:
                    for j in cutlass.range_constexpr(self.items_per_thread):
                        idx = j * self.threads + tid
                        if idx < w0_keys:
                            phys = (
                                sTiles[j * 2 + half_tile] * cutlass.Int32(256)
                                + lane_off
                            )
                            if (phys >= row_start) & (phys < row_end):
                                vis_mask = vis_mask | (
                                    cutlass.Uint32(1) << cutlass.Uint32(j)
                                )
                                my_vis += cutlass.Int32(1)
                                sc = cached_f32[idx]
                                if sc == sc:
                                    my_lo = min(my_lo, sc)
                                    my_hi = max(my_hi, sc)
                                    has_num = cutlass.Boolean(True)
                k_hi = cutlass.Uint32(0xFFFFFFFF)
                k_lo = cutlass.Uint32(0)
                if has_num:
                    k_hi = score_key(my_hi)
                    k_lo = score_key(my_lo)
                k_hi = cute.arch.warp_redux_sync(k_hi, "umin")
                k_lo = cute.arch.warp_redux_sync(k_lo, "umax")
                if not all_vis:
                    my_vis = cute.arch.warp_redux_sync(my_vis, "add")
                if lane == 0:
                    if not all_vis:
                        hist[1200 + warp] = my_vis
                    hist[1232 + warp] = cutlass.Int32(k_lo)
                    hist[1264 + warp] = cutlass.Int32(k_hi)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                n_vis = w0_keys
                if not all_vis:
                    nv = cutlass.Int32(0)
                    if lane < self.threads // 32:
                        nv = hist[1200 + lane]
                    n_vis = cute.arch.warp_redux_sync(nv, "add")
                c_lo = cutlass.Uint32(0)
                c_hi = cutlass.Uint32(0xFFFFFFFF)
                if lane < self.threads // 32:
                    c_lo = cutlass.Uint32(hist[1232 + lane])
                    c_hi = cutlass.Uint32(hist[1264 + lane])
                c_lo = cute.arch.warp_redux_sync(c_lo, "umax")
                c_hi = cute.arch.warp_redux_sync(c_hi, "umin")
                lo_val = cutlass.Float32(float("inf"))
                hi_val = cutlass.Float32(float("-inf"))
                if c_hi != cutlass.Uint32(0xFFFFFFFF):
                    lo_val = key_score(c_lo)
                    hi_val = key_score(c_hi)
            else:
                for j in cutlass.range_constexpr(self.items_per_thread):
                    idx = j * self.threads + tid
                    if idx < w0_keys:
                        phys = sTiles[j * 2 + half_tile] * cutlass.Int32(256) + lane_off
                        if (phys >= row_start) & (phys < row_end):
                            vis_mask = vis_mask | (
                                cutlass.Uint32(1) << cutlass.Uint32(j)
                            )
                            my_vis += cutlass.Int32(1)
                            sc = cached_f32[idx]
                            if sc == sc:
                                my_lo = min(my_lo, sc)
                                my_hi = max(my_hi, sc)

                my_vis = cute.arch.warp_redux_sync(my_vis, "add")
                for step in cutlass.range_constexpr(5):
                    my_lo = min(my_lo, cute.arch.shuffle_sync_bfly(my_lo, 1 << step))
                    my_hi = max(my_hi, cute.arch.shuffle_sync_bfly(my_hi, 1 << step))
                if lane == 0:
                    hist[1200 + warp] = my_vis
                    hist[1232 + warp] = cutlass.Int32(bits32(my_lo))
                    hist[1264 + warp] = cutlass.Int32(bits32(my_hi))
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                n_vis = cutlass.Int32(0)
                lo_val = cutlass.Float32(float("inf"))
                hi_val = cutlass.Float32(float("-inf"))
                if lane < self.threads // 32:
                    n_vis = hist[1200 + lane]
                    lo_val = float32(cutlass.Uint32(hist[1232 + lane]))
                    hi_val = float32(cutlass.Uint32(hist[1264 + lane]))
                n_vis = cute.arch.warp_redux_sync(n_vis, "add")
                for step in cutlass.range_constexpr(5):
                    lo_val = min(lo_val, cute.arch.shuffle_sync_bfly(lo_val, 1 << step))
                    hi_val = max(hi_val, cute.arch.shuffle_sync_bfly(hi_val, 1 << step))

            if n_vis < required:
                # Retain every visible W0 score in tile order. The threshold
                # stays -inf until enough visible keys arrive in later waves.
                partial_next_span = (next_candidates.shape[1] - 8) // self.num_banks
                for partial_j in cutlass.range_constexpr(self.items_per_thread):
                    partial_idx = partial_j * self.threads + tid
                    if (partial_idx < w0_keys) & (
                        (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(partial_j))) != 0
                    ):
                        partial_tile_idx = partial_idx // cutlass.Int32(256)
                        partial_tile_start = sTiles[partial_tile_idx] * cutlass.Int32(256)
                        partial_phys = partial_tile_start + (partial_idx % cutlass.Int32(256))
                        partial_rank = partial_phys - max(row_start, partial_tile_start)
                        for partial_prior in cutlass.range(partial_tile_idx):
                            partial_prior_start = sTiles[partial_prior] * cutlass.Int32(256)
                            partial_rank += max(
                                cutlass.Int32(0),
                                min(row_end, partial_prior_start + cutlass.Int32(256))
                                - max(row_start, partial_prior_start),
                            )
                        partial_dst_bank = partial_rank % self.num_banks
                        partial_dst_slot = partial_rank // self.num_banks
                        next_candidates[row, 8 + partial_dst_bank * partial_next_span + partial_dst_slot] = (
                            cutlass.Int64(encode(cached_f32[partial_idx], partial_phys, cutlass.Float32, False))
                        )
                if tid < self.num_banks:
                    next_candidates[row, tid] = cutlass.Int64(
                        (n_vis + self.num_banks - 1 - tid) // self.num_banks
                    )
                if tid == 0:
                    next_counts[row] = n_vis
                    thresholds[row] = cutlass.Float32(float("-inf"))
                    samples[row, samples.shape[1] - 32] = hi_val
                    samples[row, samples.shape[1] - 31] = cutlass.Float32(float("-inf"))
                    samples[row, samples.shape[1] - 30] = hi_val
            else:
                span_f = hi_val - lo_val
                use_linear = (
                    (span_f > cutlass.Float32(0.0))
                    & (span_f < cutlass.Float32(float("inf")))
                    & (lo_val > cutlass.Float32(float("-inf")))
                    & (hi_val < cutlass.Float32(float("inf")))
                )
                done_fast = cutlass.Boolean(False)

                if use_linear:
                    if cutlass.const_expr(self.enable_jump):
                        if tid == 0:
                            state[6] = cutlass.Int32(bits32(lo_val))
                            state[7] = cutlass.Int32(bits32(span_f))
                    inv_span = cutlass.Float32(0.0)
                    if (span_f >= cutlass.Float32(1.2037062152420224e-35)) & (
                        span_f <= cutlass.Float32(8.307674973655724e34)
                    ):
                        inv_span = cutlass.Float32(
                            self.bins - 1
                        ) * cute.arch.rcp_approx(span_f)
                    else:
                        inv_span = cutlass.Float32(self.bins - 1) / span_f

                    b_cache = cute.make_rmem_tensor(
                        (self.items_per_thread // 2,), cutlass.Uint32
                    )
                    for pair_j in cutlass.range_constexpr(self.items_per_thread // 2):
                        j0 = pair_j * 2
                        j1 = j0 + 1
                        b0_v = cutlass.Uint32(0xFFFF)
                        b1_v = cutlass.Uint32(0xFFFF)
                        if ((vis_mask >> cutlass.Uint32(j0)) & cutlass.Uint32(1)) != 0:
                            b0_i = _numeric_bucket(
                                cached_f32[j0 * self.threads + tid],
                                lo_val,
                                inv_span,
                                self.bins,
                            )
                            b0_v = cutlass.Uint32(b0_i)
                            cute.arch.atomic_add(
                                (hist.iterator + b0_i).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                        if ((vis_mask >> cutlass.Uint32(j1)) & cutlass.Uint32(1)) != 0:
                            b1_i = _numeric_bucket(
                                cached_f32[j1 * self.threads + tid],
                                lo_val,
                                inv_span,
                                self.bins,
                            )
                            b1_v = cutlass.Uint32(b1_i)
                            cute.arch.atomic_add(
                                (hist.iterator + b1_i).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                        b_cache[pair_j] = b0_v | (b1_v << cutlass.Uint32(16))

                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )

                    # 1-barrier parallel 1,024-bin prefix scan (identical to RatchetSeedSelector)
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
                        if (
                            (jump_r1 > cutlass.Int32(0))
                            & (excl0 < jump_r1)
                            & (incl0 >= jump_r1)
                            & (c0 <= cutlass.Int32(self.k // 4))
                        ):
                            state[4] = cutlass.Int32(2 * tid)
                        elif (
                            (jump_r1 > cutlass.Int32(0))
                            & (excl1 < jump_r1)
                            & (incl1 >= jump_r1)
                            & (c1 <= cutlass.Int32(self.k // 4))
                        ):
                            state[4] = cutlass.Int32(2 * tid + 1)
                        if (
                            (jump_r2 > cutlass.Int32(0))
                            & (excl0 < jump_r2)
                            & (incl0 >= jump_r2)
                            & (c0 <= cutlass.Int32(self.k // 4))
                        ):
                            state[5] = cutlass.Int32(2 * tid)
                        elif (
                            (jump_r2 > cutlass.Int32(0))
                            & (excl1 < jump_r2)
                            & (incl1 >= jump_r2)
                            & (c1 <= cutlass.Int32(self.k // 4))
                        ):
                            state[5] = cutlass.Int32(2 * tid + 1)
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )

                    crossing = state[0]
                    above = state[1]
                    m_cross = state[2]
                    need = required - above
                    whole = m_cross == need

                    if (m_cross <= cutlass.Int32(128)) | whole:
                        done_fast = cutlass.Boolean(True)
                        for j in cutlass.range_constexpr(self.items_per_thread):
                            b = cutlass.Int32(
                                (b_cache[j // 2] >> ((j % 2) * 16))
                                & cutlass.Uint32(0xFFFF)
                            )
                            if b <= crossing:
                                sc = cached_f32[j * self.threads + tid]
                                phys = (
                                    sTiles[j * 2 + half_tile] * cutlass.Int32(256)
                                    + lane_off
                                )
                                entry = cutlass.Int64(
                                    encode(sc, phys, cutlass.Float32, False)
                                )
                                if (b < crossing) | whole:
                                    pos = cute.arch.atomic_add(
                                        (hist.iterator + b).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    staged[pos] = entry
                                else:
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
                            for item in cutlass.range(
                                warp, m_cross, self.threads // 32
                            ):
                                key = cutlass.Uint32(ck[item])
                                my_id = candidate_index(ci[item], False)
                                rank = cutlass.Int32(0)
                                for base in cutlass.range(0, m_cross, 32):
                                    j_i = base + lane
                                    other_key = cutlass.Uint32(0xFFFFFFFF)
                                    other_id = cutlass.Int32(0x7FFFFFFF)
                                    if j_i < m_cross:
                                        other_key = cutlass.Uint32(ck[j_i])
                                        other_id = candidate_index(ci[j_i], False)
                                    less = (j_i < m_cross) & (
                                        (other_key < key)
                                        | ((other_key == key) & (other_id < my_id))
                                    )
                                    rank += cutlass.Int32(
                                        cute.arch.popc(
                                            cute.arch.vote_ballot_sync(less)
                                        )
                                    )
                                if lane == 0 and rank < need:
                                    staged[above + rank] = ci[item]
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                    elif cutlass.const_expr(self.k3_zoom):
                        # In-SMEM W0 crossing-bin zoom-in + exact mass-tie fast path.
                        # Disables coarse Pass-1 jump on this outlier row for strict soundness.
                        if cutlass.const_expr(self.enable_jump):
                            if tid == 0:
                                state[4] = cutlass.Int32(self.bins)
                                state[5] = cutlass.Int32(self.bins)
                        my_clo = cutlass.Float32(float("inf"))
                        my_chi = cutlass.Float32(float("-inf"))
                        has_cnum = cutlass.Boolean(False)
                        has_cnan = cutlass.Boolean(False)
                        for j in cutlass.range_constexpr(self.items_per_thread):
                            b = cutlass.Int32(
                                (b_cache[j // 2] >> ((j % 2) * 16))
                                & cutlass.Uint32(0xFFFF)
                            )
                            if b == crossing:
                                sc = cached_f32[j * self.threads + tid]
                                if sc == sc:
                                    my_clo = min(my_clo, sc)
                                    my_chi = max(my_chi, sc)
                                    has_cnum = cutlass.Boolean(True)
                                else:
                                    has_cnan = cutlass.Boolean(True)
                        ck_hi = cutlass.Uint32(0xFFFFFFFF)
                        ck_lo = cutlass.Uint32(0)
                        if has_cnum:
                            ck_hi = score_key(my_chi)
                            ck_lo = score_key(my_clo)
                        ck_hi = cute.arch.warp_redux_sync(ck_hi, "umin")
                        ck_lo = cute.arch.warp_redux_sync(ck_lo, "umax")
                        wnan = cute.arch.vote_any_sync(has_cnan)
                        if lane == 0:
                            hist[1232 + warp] = cutlass.Int32(ck_lo)
                            hist[1264 + warp] = cutlass.Int32(ck_hi)
                            hist[1344 + warp] = (
                                cutlass.Int32(1) if wnan else cutlass.Int32(0)
                            )
                        cute.arch.barrier(
                            barrier_id=self.barrier_id,
                            number_of_threads=self.threads,
                        )
                        r_lo = cutlass.Uint32(0)
                        r_hi = cutlass.Uint32(0xFFFFFFFF)
                        any_nan_i = cutlass.Int32(0)
                        if lane < self.threads // 32:
                            r_lo = cutlass.Uint32(hist[1232 + lane])
                            r_hi = cutlass.Uint32(hist[1264 + lane])
                            any_nan_i = hist[1344 + lane]
                        r_lo = cute.arch.warp_redux_sync(r_lo, "umax")
                        r_hi = cute.arch.warp_redux_sync(r_hi, "umin")
                        any_nan_i = cute.arch.warp_redux_sync(any_nan_i, "add")
                        z_lo = cutlass.Float32(float("inf"))
                        z_hi = cutlass.Float32(float("-inf"))
                        if r_hi != cutlass.Uint32(0xFFFFFFFF):
                            z_lo = key_score(r_lo)
                            z_hi = key_score(r_hi)
                        if (
                            cutlass.const_expr(not self.deterministic)
                            and (any_nan_i == cutlass.Int32(0))
                            & (r_hi != cutlass.Uint32(0xFFFFFFFF))
                            & (z_lo == z_hi)
                        ):
                            done_fast = cutlass.Boolean(True)
                            for j in cutlass.range_constexpr(self.items_per_thread):
                                b = cutlass.Int32(
                                    (b_cache[j // 2] >> ((j % 2) * 16))
                                    & cutlass.Uint32(0xFFFF)
                                )
                                if b <= crossing:
                                    sc = cached_f32[j * self.threads + tid]
                                    phys = (
                                        sTiles[j * 2 + half_tile] * cutlass.Int32(256)
                                        + lane_off
                                    )
                                    entry = cutlass.Int64(
                                        encode(sc, phys, cutlass.Float32, False)
                                    )
                                    if b < crossing:
                                        pos = cute.arch.atomic_add(
                                            (hist.iterator + b).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        staged[pos] = entry
                                    else:
                                        pos = cute.arch.atomic_add(
                                            (state.iterator + 3).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        if pos < need:
                                            staged[above + pos] = entry
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                        else:
                            z_span = z_hi - z_lo
                            use_zoom2 = (
                                (any_nan_i == cutlass.Int32(0))
                                & (z_span > cutlass.Float32(0.0))
                                & (z_span < cutlass.Float32(float("inf")))
                                & (z_lo > cutlass.Float32(float("-inf")))
                                & (z_hi < cutlass.Float32(float("inf")))
                            )
                            if use_zoom2:
                                for j in cutlass.range_constexpr(self.items_per_thread):
                                    b = cutlass.Int32(
                                        (b_cache[j // 2] >> ((j % 2) * 16))
                                        & cutlass.Uint32(0xFFFF)
                                    )
                                    if b < crossing:
                                        sc = cached_f32[j * self.threads + tid]
                                        phys = (
                                            sTiles[j * 2 + half_tile]
                                            * cutlass.Int32(256)
                                            + lane_off
                                        )
                                        entry = cutlass.Int64(
                                            encode(sc, phys, cutlass.Float32, False)
                                        )
                                        pos = cute.arch.atomic_add(
                                            (hist.iterator + b).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        staged[pos] = entry
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                hist[2 * tid] = cutlass.Int32(0)
                                hist[2 * tid + 1] = cutlass.Int32(0)
                                if tid == 0:
                                    state[3] = cutlass.Int32(0)
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                inv_span2 = cutlass.Float32(0.0)
                                if (
                                    z_span >= cutlass.Float32(1.2037062152420224e-35)
                                ) & (z_span <= cutlass.Float32(8.307674973655724e34)):
                                    inv_span2 = cutlass.Float32(
                                        self.bins - 1
                                    ) * cute.arch.rcp_approx(z_span)
                                else:
                                    inv_span2 = cutlass.Float32(self.bins - 1) / z_span
                                for j in cutlass.range_constexpr(self.items_per_thread):
                                    b = cutlass.Int32(
                                        (b_cache[j // 2] >> ((j % 2) * 16))
                                        & cutlass.Uint32(0xFFFF)
                                    )
                                    if b == crossing:
                                        sc = cached_f32[j * self.threads + tid]
                                        b2 = _numeric_bucket(
                                            sc, z_lo, inv_span2, self.bins
                                        )
                                        cute.arch.atomic_add(
                                            (hist.iterator + b2).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                z_c0 = hist[2 * tid]
                                z_c1 = hist[2 * tid + 1]
                                z_ps = z_c0 + z_c1
                                z_inc = z_ps
                                for step in cutlass.range_constexpr(5):
                                    delta = 1 << step
                                    other = cute.arch.shuffle_sync_up(
                                        z_inc, delta, mask=-1, mask_and_clamp=0
                                    )
                                    if lane >= delta:
                                        z_inc += other
                                if lane == 31:
                                    hist[1312 + warp] = z_inc
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                z_prior = cutlass.Int32(0)
                                if lane < warp:
                                    z_prior = hist[1312 + lane]
                                z_prior = cute.arch.warp_redux_sync(z_prior, "add")
                                z_base = z_prior + (z_inc - z_ps)
                                z_excl0 = z_base
                                z_excl1 = z_base + z_c0
                                z_incl0 = z_excl1
                                z_incl1 = z_excl1 + z_c1
                                hist[2 * tid] = z_excl0
                                hist[2 * tid + 1] = z_excl1
                                if (z_excl0 < need) & (z_incl0 >= need):
                                    state[0] = cutlass.Int32(2 * tid)
                                    state[1] = z_excl0
                                    state[2] = z_c0
                                elif (z_excl1 < need) & (z_incl1 >= need):
                                    state[0] = cutlass.Int32(2 * tid + 1)
                                    state[1] = z_excl1
                                    state[2] = z_c1
                                cute.arch.barrier(
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )
                                crossing2 = state[0]
                                above2 = state[1]
                                m_cross2 = state[2]
                                need2 = need - above2
                                whole2 = m_cross2 == need2
                                if (m_cross2 <= cutlass.Int32(128)) | whole2:
                                    done_fast = cutlass.Boolean(True)
                                    for j in cutlass.range_constexpr(
                                        self.items_per_thread
                                    ):
                                        b = cutlass.Int32(
                                            (b_cache[j // 2] >> ((j % 2) * 16))
                                            & cutlass.Uint32(0xFFFF)
                                        )
                                        if b == crossing:
                                            sc = cached_f32[j * self.threads + tid]
                                            b2 = _numeric_bucket(
                                                sc, z_lo, inv_span2, self.bins
                                            )
                                            if b2 <= crossing2:
                                                phys = (
                                                    sTiles[j * 2 + half_tile]
                                                    * cutlass.Int32(256)
                                                    + lane_off
                                                )
                                                entry = cutlass.Int64(
                                                    encode(
                                                        sc, phys, cutlass.Float32, False
                                                    )
                                                )
                                                if (b2 < crossing2) | whole2:
                                                    pos = cute.arch.atomic_add(
                                                        (hist.iterator + b2).llvm_ptr,
                                                        cutlass.Int32(1),
                                                        sem="relaxed",
                                                        scope="cta",
                                                    )
                                                    staged[above + pos] = entry
                                                else:
                                                    pos = cute.arch.atomic_add(
                                                        (state.iterator + 3).llvm_ptr,
                                                        cutlass.Int32(1),
                                                        sem="relaxed",
                                                        scope="cta",
                                                    )
                                                    ck[pos] = cutlass.Int32(
                                                        score_key(sc)
                                                    )
                                                    ci[pos] = entry
                                    cute.arch.barrier(
                                        barrier_id=self.barrier_id,
                                        number_of_threads=self.threads,
                                    )
                                    if not whole2:
                                        for item in cutlass.range(
                                            warp, m_cross2, self.threads // 32
                                        ):
                                            key = cutlass.Uint32(ck[item])
                                            my_id = candidate_index(ci[item], False)
                                            rank = cutlass.Int32(0)
                                            for base in cutlass.range(0, m_cross2, 32):
                                                j_i = base + lane
                                                other_key = cutlass.Uint32(0xFFFFFFFF)
                                                other_id = cutlass.Int32(0x7FFFFFFF)
                                                if j_i < m_cross2:
                                                    other_key = cutlass.Uint32(ck[j_i])
                                                    other_id = candidate_index(
                                                        ci[j_i], False
                                                    )
                                                less = (j_i < m_cross2) & (
                                                    (other_key < key)
                                                    | (
                                                        (other_key == key)
                                                        & (other_id < my_id)
                                                    )
                                                )
                                                rank += cutlass.Int32(
                                                    cute.arch.popc(
                                                        cute.arch.vote_ballot_sync(less)
                                                    )
                                                )
                                            if lane == 0 and rank < need2:
                                                staged[above + above2 + rank] = ci[item]
                                        cute.arch.barrier(
                                            barrier_id=self.barrier_id,
                                            number_of_threads=self.threads,
                                        )
                                elif cutlass.const_expr(not self.deterministic):
                                    my_c2lo = cutlass.Float32(float("inf"))
                                    my_c2hi = cutlass.Float32(float("-inf"))
                                    has_c2 = cutlass.Boolean(False)
                                    for j in cutlass.range_constexpr(
                                        self.items_per_thread
                                    ):
                                        b = cutlass.Int32(
                                            (b_cache[j // 2] >> ((j % 2) * 16))
                                            & cutlass.Uint32(0xFFFF)
                                        )
                                        if b == crossing:
                                            sc = cached_f32[j * self.threads + tid]
                                            if (
                                                _numeric_bucket(
                                                    sc, z_lo, inv_span2, self.bins
                                                )
                                                == crossing2
                                            ):
                                                my_c2lo = min(my_c2lo, sc)
                                                my_c2hi = max(my_c2hi, sc)
                                                has_c2 = cutlass.Boolean(True)
                                    c2k_hi = cutlass.Uint32(0xFFFFFFFF)
                                    c2k_lo = cutlass.Uint32(0)
                                    if has_c2:
                                        c2k_hi = score_key(my_c2hi)
                                        c2k_lo = score_key(my_c2lo)
                                    c2k_hi = cute.arch.warp_redux_sync(c2k_hi, "umin")
                                    c2k_lo = cute.arch.warp_redux_sync(c2k_lo, "umax")
                                    if lane == 0:
                                        hist[1232 + warp] = cutlass.Int32(c2k_lo)
                                        hist[1264 + warp] = cutlass.Int32(c2k_hi)
                                    cute.arch.barrier(
                                        barrier_id=self.barrier_id,
                                        number_of_threads=self.threads,
                                    )
                                    r2_lo = cutlass.Uint32(0)
                                    r2_hi = cutlass.Uint32(0xFFFFFFFF)
                                    if lane < self.threads // 32:
                                        r2_lo = cutlass.Uint32(hist[1232 + lane])
                                        r2_hi = cutlass.Uint32(hist[1264 + lane])
                                    r2_lo = cute.arch.warp_redux_sync(r2_lo, "umax")
                                    r2_hi = cute.arch.warp_redux_sync(r2_hi, "umin")
                                    if (r2_hi != cutlass.Uint32(0xFFFFFFFF)) & (
                                        key_score(r2_lo) == key_score(r2_hi)
                                    ):
                                        done_fast = cutlass.Boolean(True)
                                        for j in cutlass.range_constexpr(
                                            self.items_per_thread
                                        ):
                                            b = cutlass.Int32(
                                                (b_cache[j // 2] >> ((j % 2) * 16))
                                                & cutlass.Uint32(0xFFFF)
                                            )
                                            if b == crossing:
                                                sc = cached_f32[j * self.threads + tid]
                                                b2 = _numeric_bucket(
                                                    sc, z_lo, inv_span2, self.bins
                                                )
                                                if b2 <= crossing2:
                                                    phys = (
                                                        sTiles[j * 2 + half_tile]
                                                        * cutlass.Int32(256)
                                                        + lane_off
                                                    )
                                                    entry = cutlass.Int64(
                                                        encode(
                                                            sc,
                                                            phys,
                                                            cutlass.Float32,
                                                            False,
                                                        )
                                                    )
                                                    if b2 < crossing2:
                                                        pos = cute.arch.atomic_add(
                                                            (
                                                                hist.iterator + b2
                                                            ).llvm_ptr,
                                                            cutlass.Int32(1),
                                                            sem="relaxed",
                                                            scope="cta",
                                                        )
                                                        staged[above + pos] = entry
                                                    else:
                                                        pos = cute.arch.atomic_add(
                                                            (
                                                                state.iterator + 3
                                                            ).llvm_ptr,
                                                            cutlass.Int32(1),
                                                            sem="relaxed",
                                                            scope="cta",
                                                        )
                                                        if pos < need2:
                                                            staged[
                                                                above + above2 + pos
                                                            ] = entry
                                        cute.arch.barrier(
                                            barrier_id=self.barrier_id,
                                            number_of_threads=self.threads,
                                        )

                if done_fast:
                    if cutlass.const_expr(self.deterministic):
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
                                    barrier_id=self.barrier_id,
                                    number_of_threads=self.threads,
                                )

                    next_span = (next_candidates.shape[1] - 8) // self.num_banks
                    bank_slots = self.k // self.num_banks
                    if cutlass.const_expr(self.fast_w0k3):
                        jump1_ok = cutlass.Int32(0)
                        jump2_ok = cutlass.Int32(0)
                        cand_tau1 = cutlass.Float32(float("inf"))
                        cand_tau2 = cutlass.Float32(float("inf"))
                        my_strict2 = cutlass.Int32(0)
                        if cutlass.const_expr(self.enable_jump):
                            # Zero only the <= 32 touched physical tile slots in aliased dead cached_f32 SMEM
                            if tid < num_tiles:
                                tile_cnt[
                                    sTiles[tid] & cutlass.Int32(4095)
                                ] = cutlass.Int32(0)
                            crossing_j = state[0]
                            b_j1 = state[4]
                            b_j2 = state[5]
                            j_lo = float32(cutlass.Uint32(state[6]))
                            j_step = float32(
                                cutlass.Uint32(state[7])
                            ) / cutlass.Float32(self.bins - 1)
                            if b_j1 + cutlass.Int32(1) < crossing_j:
                                jump1_ok = cutlass.Int32(1)
                                cand_tau1 = j_lo + (
                                    cutlass.Float32(
                                        max(
                                            cutlass.Int32(0),
                                            cutlass.Int32(self.bins - 2) - b_j1,
                                        )
                                    )
                                    * j_step
                                )
                            if b_j2 + cutlass.Int32(1) < crossing_j:
                                jump2_ok = cutlass.Int32(1)
                                cand_tau2 = j_lo + (
                                    cutlass.Float32(
                                        max(
                                            cutlass.Int32(0),
                                            cutlass.Int32(self.bins - 2) - b_j2,
                                        )
                                    )
                                    * j_step
                                )
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                        win_lo_f = cutlass.Float32(float("inf"))
                        has_nan = cutlass.Boolean(False)
                        if cutlass.const_expr(self.k >= 1024):
                            write_atom = cute.make_copy_atom(
                                cute.nvgpu.CopyUniversalOp(),
                                cutlass.Int64,
                                num_bits_per_copy=128,
                            )
                            for si in cutlass.range_constexpr(
                                (self.k // self.threads) // 2
                            ):
                                pos = (si * self.threads + tid) * 2
                                e0 = staged[pos]
                                e1 = staged[pos + 1]
                                s0 = candidate_score(e0, cutlass.Float32, False)
                                s1 = candidate_score(e1, cutlass.Float32, False)
                                if s0 == s0:
                                    win_lo_f = min(win_lo_f, s0)
                                else:
                                    has_nan = cutlass.Boolean(True)
                                if s1 == s1:
                                    win_lo_f = min(win_lo_f, s1)
                                else:
                                    has_nan = cutlass.Boolean(True)
                                if cutlass.const_expr(self.enable_jump):
                                    if (jump1_ok != 0) & (s0 > cand_tau1):
                                        tb0 = (
                                            candidate_index(e0, False)
                                            >> cutlass.Int32(8)
                                        ) & cutlass.Int32(4095)
                                        cute.arch.atomic_add(
                                            (tile_cnt.iterator + tb0).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                    if (jump2_ok != 0) & (s0 > cand_tau2):
                                        my_strict2 += cutlass.Int32(1)
                                    if (jump1_ok != 0) & (s1 > cand_tau1):
                                        tb1 = (
                                            candidate_index(e1, False)
                                            >> cutlass.Int32(8)
                                        ) & cutlass.Int32(4095)
                                        cute.arch.atomic_add(
                                            (tile_cnt.iterator + tb1).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                    if (jump2_ok != 0) & (s1 > cand_tau2):
                                        my_strict2 += cutlass.Int32(1)
                                bank_id = pos // bank_slots
                                slot = pos % bank_slots
                                src = cute.make_tensor(
                                    (staged.iterator + pos).align(16),
                                    cute.make_layout(2),
                                )
                                dst = cute.make_tensor(
                                    (
                                        next_candidates.iterator
                                        + cutlass.Int64(row) * next_candidates.stride[0]
                                        + 8
                                        + bank_id * next_span
                                        + slot
                                    ).align(16),
                                    cute.make_layout(2),
                                )
                                cute.copy(write_atom, src, dst)
                        else:
                            for si in cutlass.range_constexpr(self.k // self.threads):
                                pos = si * self.threads + tid
                                win_entry = staged[pos]
                                win_score = candidate_score(
                                    win_entry, cutlass.Float32, False
                                )
                                if win_score == win_score:
                                    win_lo_f = min(win_lo_f, win_score)
                                else:
                                    has_nan = cutlass.Boolean(True)
                                if cutlass.const_expr(self.enable_jump):
                                    if (jump1_ok != 0) & (win_score > cand_tau1):
                                        tb = (
                                            candidate_index(win_entry, False)
                                            >> cutlass.Int32(8)
                                        ) & cutlass.Int32(4095)
                                        cute.arch.atomic_add(
                                            (tile_cnt.iterator + tb).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                    if (jump2_ok != 0) & (win_score > cand_tau2):
                                        my_strict2 += cutlass.Int32(1)
                                next_candidates[
                                    row,
                                    8
                                    + (pos // bank_slots) * next_span
                                    + (pos % bank_slots),
                                ] = win_entry
                        if tid < self.num_banks:
                            next_candidates[row, tid] = cutlass.Int64(bank_slots)

                        k_wlo = cutlass.Uint32(0xFF800000)
                        if not has_nan:
                            k_wlo = score_key(win_lo_f)
                        k_wlo = cute.arch.warp_redux_sync(k_wlo, "umax")
                        if cutlass.const_expr(self.enable_jump):
                            my_strict2 = cute.arch.warp_redux_sync(my_strict2, "add")
                        if lane == 0:
                            hist[warp] = cutlass.Int32(k_wlo)
                            if cutlass.const_expr(self.enable_jump):
                                hist[1184 + warp] = my_strict2
                        cute.arch.barrier(
                            barrier_id=self.barrier_id, number_of_threads=self.threads
                        )
                        c_wlo = cutlass.Uint32(0)
                        if lane < self.threads // 32:
                            c_wlo = cutlass.Uint32(hist[lane])
                        c_wlo = cute.arch.warp_redux_sync(c_wlo, "umax")
                        win_lo = key_score(c_wlo)
                        out_tau = win_lo
                        out_cnt = cutlass.Int32(self.k)
                        if cutlass.const_expr(self.enable_jump):
                            if cutlass.const_expr(self.max_keys > 8192):
                                tile_stat_sum = cutlass.Int32(0)
                                tile_stat_max = cutlass.Int32(0)
                                tile_stat_s2 = cutlass.Int32(0)
                                for tile_group in cutlass.range_constexpr(2):
                                    tile_slot = tile_group * 32 + lane
                                    if tile_slot < num_tiles:
                                        c_t = tile_cnt[sTiles[tile_slot] & cutlass.Int32(4095)]
                                        tile_stat_sum += c_t
                                        tile_stat_max = max(tile_stat_max, c_t)
                                        tile_stat_s2 += c_t * c_t
                                strict1 = cute.arch.warp_redux_sync(tile_stat_sum, "add")
                                c_max = cute.arch.warp_redux_sync(tile_stat_max, "max")
                                emp_s2 = cute.arch.warp_redux_sync(tile_stat_s2, "add")
                            else:
                                c_t = cutlass.Int32(0)
                                if lane < num_tiles:
                                    c_t = tile_cnt[sTiles[lane] & cutlass.Int32(4095)]
                                strict1 = cute.arch.warp_redux_sync(c_t, "add")
                                c_max = cute.arch.warp_redux_sync(c_t, "max")
                                emp_s2 = cute.arch.warp_redux_sync(c_t * c_t, "add")
                            s2_part = cutlass.Int32(0)
                            if lane < self.threads // 32:
                                s2_part = hist[1184 + lane]
                            strict2 = cute.arch.warp_redux_sync(s2_part, "add")
                            if tid == 0:
                                jump_mu = jump_cert_cfg & cutlass.Int32(0xFFFF)
                                jump_z2_1mf = cutlass.Int32(
                                    (
                                        cutlass.Uint32(jump_cert_cfg)
                                        >> cutlass.Uint32(16)
                                    )
                                    & cutlass.Uint32(0xFFFF)
                                )
                                t1_cert = cutlass.Boolean(False)
                                t2_cert = cutlass.Boolean(False)
                                if cutlass.const_expr(
                                    self.jump_cert_mode == "centered"
                                ):
                                    if num_tiles >= cutlass.Int32(2):
                                        z2_1mf_f = cutlass.Float32(
                                            jump_z2_1mf
                                        ) * cutlass.Float32(1.0 / 1024.0)
                                        nt_f = cutlass.Float32(num_tiles)
                                        ss_c = max(
                                            cutlass.Float32(0.0),
                                            cutlass.Float32(emp_s2)
                                            - cutlass.Float32(strict1 * strict1) / nt_f,
                                        )
                                        var_req = (
                                            z2_1mf_f
                                            * (nt_f / cutlass.Float32(num_tiles - 1))
                                            * ss_c
                                        )
                                        bennett = (
                                            z2_1mf_f * cutlass.Float32(1.0 / 3.0)
                                        ) * cutlass.Float32(c_max)
                                        m1_f = (
                                            cutlass.Float32(strict1 - jump_mu)
                                            - bennett
                                        )
                                        t1_cert = (jump_z2_1mf == cutlass.Int32(0)) | (
                                            (m1_f > cutlass.Float32(0.0))
                                            & (m1_f * m1_f >= var_req)
                                        )
                                        m2_f = (
                                            cutlass.Float32(strict2 - jump_mu)
                                            - bennett
                                        )
                                        t2_cert = (
                                            (jump1_ok != 0)
                                            & (strict1 > cutlass.Int32(0))
                                            & (
                                                (jump_z2_1mf == cutlass.Int32(0))
                                                | (
                                                    (m2_f > cutlass.Float32(0.0))
                                                    & (m2_f * m2_f >= var_req)
                                                )
                                            )
                                        )
                                else:
                                    rhs = (
                                        cutlass.Int64(jump_z2_1mf)
                                        * cutlass.Int64(jump_mu)
                                        * cutlass.Int64(emp_s2)
                                    )
                                    m1 = strict1 - jump_mu - c_max
                                    t1_cert = (jump_z2_1mf == cutlass.Int32(0)) | (
                                        (m1 > cutlass.Int32(0))
                                        & (
                                            cutlass.Int64(m1)
                                            * cutlass.Int64(m1)
                                            * cutlass.Int64(strict1)
                                            * cutlass.Int64(1024)
                                            >= rhs
                                        )
                                    )
                                    m2 = strict2 - jump_mu - cutlass.Int32(2) * c_max
                                    t2_cert = (
                                        (jump1_ok != 0)
                                        & (strict1 > cutlass.Int32(0))
                                        & (m2 > cutlass.Int32(0))
                                        & (
                                            cutlass.Int64(m2)
                                            * cutlass.Int64(m2)
                                            * cutlass.Int64(strict1)
                                            * cutlass.Int64(1024)
                                            >= rhs
                                        )
                                    )
                                t1_ok = (
                                    (jump1_ok != 0)
                                    & t1_cert
                                    & (cand_tau1 > win_lo)
                                    & (strict1 > cutlass.Int32(0))
                                    & (strict1 < cutlass.Int32(self.k))
                                    & (vis_len >= cutlass.Int32(self.k * 8))
                                    & (num_tiles >= cutlass.Int32(2))
                                )
                                t2_ok = (
                                    (jump2_ok != 0)
                                    & t2_cert
                                    & (cand_tau2 > win_lo)
                                    & (strict2 > cutlass.Int32(0))
                                    & (strict2 < cutlass.Int32(self.k))
                                    & (vis_len >= cutlass.Int32(self.k * 8))
                                    & (num_tiles >= cutlass.Int32(2))
                                )
                                if t1_ok:
                                    out_tau = cand_tau1
                                    out_cnt = strict1
                                elif t2_ok:
                                    out_tau = cand_tau2
                                    out_cnt = strict2
                        if tid == 0:
                            thresholds[row] = out_tau
                            samples[row, samples.shape[1] - 32] = hi_val
                            samples[row, samples.shape[1] - 31] = out_tau
                            samples[row, samples.shape[1] - 30] = hi_val
                            next_counts[row] = out_cnt
                    else:
                        win_lo = cutlass.Float32(float("inf"))
                        win_hi = cutlass.Float32(float("-inf"))
                        for si in cutlass.range_constexpr(self.k // self.threads):
                            pos = si * self.threads + tid
                            win_entry = staged[pos]
                            win_score = candidate_score(
                                win_entry, cutlass.Float32, False
                            )
                            if win_score == win_score:
                                win_lo = min(win_lo, win_score)
                                win_hi = max(win_hi, win_score)
                            else:
                                win_lo = cutlass.Float32(float("-inf"))
                            next_candidates[
                                row,
                                8
                                + (pos // bank_slots) * next_span
                                + (pos % bank_slots),
                            ] = win_entry
                        if tid < self.num_banks:
                            next_candidates[row, tid] = cutlass.Int64(bank_slots)

                        for step in cutlass.range_constexpr(5):
                            win_lo = min(
                                win_lo, cute.arch.shuffle_sync_bfly(win_lo, 1 << step)
                            )
                            win_hi = max(
                                win_hi, cute.arch.shuffle_sync_bfly(win_hi, 1 << step)
                            )
                        if lane == 0:
                            hist[warp] = cutlass.Int32(bits32(win_lo))
                            hist[32 + warp] = cutlass.Int32(bits32(win_hi))
                        cute.arch.barrier(
                            barrier_id=self.barrier_id, number_of_threads=self.threads
                        )

                        win_lo = cutlass.Float32(float("inf"))
                        win_hi = cutlass.Float32(float("-inf"))
                        if lane < self.threads // 32:
                            win_lo = float32(cutlass.Uint32(hist[lane]))
                            win_hi = float32(cutlass.Uint32(hist[32 + lane]))
                        for step in cutlass.range_constexpr(5):
                            win_lo = min(
                                win_lo, cute.arch.shuffle_sync_bfly(win_lo, 1 << step)
                            )
                            win_hi = max(
                                win_hi, cute.arch.shuffle_sync_bfly(win_hi, 1 << step)
                            )
                        if tid == 0:
                            thresholds[row] = win_lo
                            samples[row, samples.shape[1] - 32] = win_hi
                            samples[row, samples.shape[1] - 31] = win_lo
                            samples[row, samples.shape[1] - 30] = win_hi
                            next_counts[row] = cutlass.Int32(self.k)
                else:
                    # Leave w0_dense[row] intact and enqueue for unrestricted-register fallback!
                    if tid == 0:
                        slot = cute.arch.atomic_add(
                            (fb_queue.iterator + 0).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                        fb_queue[1 + slot] = row


class RatchetDenseW0Fallback:
    """Unrestricted-register cold fallback for Dense FP32 W0 rows with heavy ties.

    Exits immediately in ~4-5 us when `fb_queue[0] == 0` (normal `tie=0%` and real
    captures). For queued rows (`m_cross > 128` or constant plateau), reads the intact
    `w0_dense[row]` into SMEM and runs exact 4-pass 8-bit in-SMEM radix selection with
    optional deterministic key-ID tie-breaking and Bitonic sort.
    """

    def __init__(
        self,
        k: int,
        num_banks: int,
        qblock: int,
        *,
        pdl: bool = True,
        deterministic: bool = False,
        max_keys: int = 0,
    ):
        assert num_banks in (4, 8)
        assert k in (512, 1024, 2048)
        self.k = k
        self.num_banks = num_banks
        self.qblock = qblock
        self.pdl = bool(pdl)
        self.deterministic = bool(deterministic)
        self.threads = 512
        self.barrier_id = 13
        self.max_keys = int(max_keys) if max_keys > 0 else (4096 if k == 512 else 8192)
        assert self.max_keys in (4096, 8192, 12288)
        self.items_per_thread = self.max_keys // self.threads

    @cute.jit
    def __call__(
        self,
        w0_dense: cute.Tensor,
        w0_tiles: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        next_candidates: cute.Tensor,
        thresholds: cute.Tensor,
        samples: cute.Tensor,
        fb_queue: cute.Tensor,
        next_counts: cute.Tensor,
        stream: cuda.CUstream,
    ):
        grid_x = min(starts.shape[0], cutlass.Int32(296))
        self.kernel(
            w0_dense,
            w0_tiles,
            starts,
            ends,
            next_candidates,
            thresholds,
            samples,
            fb_queue,
            next_counts,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        w0_dense: cute.Tensor,
        w0_tiles: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        next_candidates: cute.Tensor,
        thresholds: cute.Tensor,
        samples: cute.Tensor,
        fb_queue: cute.Tensor,
        next_counts: cute.Tensor,
    ):
        pdl_prologue(self.pdl)
        q_len = fb_queue[0]
        bid = cute.arch.block_idx()[0]
        grid_x = cute.arch.grid_dim()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = tid // 32

        mem = indexer_memory.SmemAllocator()
        cached_f32 = mem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(self.max_keys),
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
        sTiles = mem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout(64),
            byte_alignment=16,
        )
        state = cute.make_tensor(hist.iterator + 1280, cute.make_layout(8))

        if q_len > cutlass.Int32(0):
            num_tiles = w0_tiles.shape[1]
            w0_keys = num_tiles * cutlass.Int32(256)
            if tid < num_tiles:
                sTiles[tid] = w0_tiles[0, tid]
            cute.arch.barrier(
                barrier_id=self.barrier_id, number_of_threads=self.threads
            )

            copy_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=128
            )
            lane_off = tid & cutlass.Int32(255)
            half_tile = tid >> cutlass.Int32(8)
            next_span = (next_candidates.shape[1] - 8) // self.num_banks
            bank_slots = self.k // self.num_banks

            for q_idx in cutlass.range(bid, q_len, grid_x):
                row = fb_queue[1 + q_idx]
                row_start = starts[row]
                row_end = ends[row]
                required = min(cutlass.Int32(self.k), row_end - row_start)

                for group in cutlass.range_constexpr(self.items_per_thread // 4):
                    offset = group * (self.threads * 4) + tid * 4
                    if offset < w0_keys:
                        src = cute.make_tensor(
                            (
                                w0_dense.iterator
                                + cutlass.Int64(row) * w0_dense.stride[0]
                                + offset
                            ).align(16),
                            cute.make_layout(4),
                        )
                        dst = cute.make_tensor(
                            (cached_f32.iterator + offset).align(16),
                            cute.make_layout(4),
                        )
                        cute.copy(copy_atom, src, dst)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                vis_mask = cutlass.Uint32(0)
                for j in cutlass.range_constexpr(self.items_per_thread):
                    idx = j * self.threads + tid
                    if idx < w0_keys:
                        phys = sTiles[j * 2 + half_tile] * cutlass.Int32(256) + lane_off
                        if (phys >= row_start) & (phys < row_end):
                            vis_mask = vis_mask | (
                                cutlass.Uint32(1) << cutlass.Uint32(j)
                            )

                # Exact 4-pass 8-bit in-SMEM radix select on descending score_key(sc)
                prefix_mask = cutlass.Uint32(0)
                prefix_val = cutlass.Uint32(0)
                remaining = required
                for p in cutlass.range_constexpr(4):
                    shift = cutlass.Uint32(24 - p * 8)
                    if tid < 256:
                        hist[tid] = cutlass.Int32(0)
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )
                    for j in cutlass.range_constexpr(self.items_per_thread):
                        if ((vis_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)) != 0:
                            k32 = score_key(cached_f32[j * self.threads + tid])
                            if (k32 & prefix_mask) == prefix_val:
                                digit = cutlass.Int32(
                                    (k32 >> shift) & cutlass.Uint32(0xFF)
                                )
                                cute.arch.atomic_add(
                                    (hist.iterator + digit).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )
                    c_val = hist[tid] if tid < 256 else cutlass.Int32(0)
                    inc = c_val
                    for step in cutlass.range_constexpr(5):
                        delta = 1 << step
                        oth = cute.arch.shuffle_sync_up(
                            inc, delta, mask=-1, mask_and_clamp=0
                        )
                        if lane >= delta:
                            inc += oth
                    if (tid < 256) & (lane == 31):
                        hist[1312 + warp] = inc
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )
                    prior = cutlass.Int32(0)
                    if (tid < 256) & (lane < warp):
                        prior = hist[1312 + lane]
                    prior = cute.arch.warp_redux_sync(prior, "add")
                    if tid < 256:
                        ex = prior + (inc - c_val)
                        incl = ex + c_val
                        if (ex < remaining) & (incl >= remaining):
                            state[0] = tid
                            state[1] = ex
                    cute.arch.barrier(
                        barrier_id=self.barrier_id, number_of_threads=self.threads
                    )
                    remaining = remaining - state[1]
                    prefix_val = prefix_val | (cutlass.Uint32(state[0]) << shift)
                    prefix_mask = prefix_mask | (cutlass.Uint32(0xFF) << shift)

                # Emit strictly-better keys (`score_key < prefix_val`).
                # Use state[3] (disjoint from radix state[0..1]) with barriers to prevent WAR races.
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                if tid == 0:
                    state[3] = cutlass.Int32(0)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                for j in cutlass.range_constexpr(self.items_per_thread):
                    if ((vis_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)) != 0:
                        sc = cached_f32[j * self.threads + tid]
                        if score_key(sc) < prefix_val:
                            phys = (
                                sTiles[j * 2 + half_tile] * cutlass.Int32(256)
                                + lane_off
                            )
                            pos = cute.arch.atomic_add(
                                (state.iterator + 3).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            staged[pos] = cutlass.Int64(
                                encode(sc, phys, cutlass.Float32, False)
                            )
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                tie_need = required - state[3]
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )
                if tie_need > cutlass.Int32(0):
                    if cutlass.const_expr(self.deterministic):
                        # 4-pass 8-bit radix on unique phys_key ascending
                        id_mask = cutlass.Uint32(0)
                        id_val = cutlass.Uint32(0)
                        id_rem = tie_need
                        for p in cutlass.range_constexpr(4):
                            shift = cutlass.Uint32(24 - p * 8)
                            if tid < 256:
                                hist[tid] = cutlass.Int32(0)
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            for j in cutlass.range_constexpr(self.items_per_thread):
                                if (
                                    (vis_mask >> cutlass.Uint32(j))
                                    & cutlass.Uint32(1)
                                ) != 0:
                                    if (
                                        score_key(cached_f32[j * self.threads + tid])
                                        == prefix_val
                                    ):
                                        phys = (
                                            sTiles[j * 2 + half_tile]
                                            * cutlass.Int32(256)
                                            + lane_off
                                        )
                                        pu = cutlass.Uint32(phys)
                                        if (pu & id_mask) == id_val:
                                            dig = cutlass.Int32(
                                                (pu >> shift) & cutlass.Uint32(0xFF)
                                            )
                                            cute.arch.atomic_add(
                                                (hist.iterator + dig).llvm_ptr,
                                                cutlass.Int32(1),
                                                sem="relaxed",
                                                scope="cta",
                                            )
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            c_val = hist[tid] if tid < 256 else cutlass.Int32(0)
                            inc = c_val
                            for step in cutlass.range_constexpr(5):
                                delta = 1 << step
                                oth = cute.arch.shuffle_sync_up(
                                    inc, delta, mask=-1, mask_and_clamp=0
                                )
                                if lane >= delta:
                                    inc += oth
                            if (tid < 256) & (lane == 31):
                                hist[1312 + warp] = inc
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            prior = cutlass.Int32(0)
                            if (tid < 256) & (lane < warp):
                                prior = hist[1312 + lane]
                            prior = cute.arch.warp_redux_sync(prior, "add")
                            if tid < 256:
                                ex = prior + (inc - c_val)
                                incl = ex + c_val
                                if (ex < id_rem) & (incl >= id_rem):
                                    state[1] = tid
                                    state[2] = ex
                            cute.arch.barrier(
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )
                            id_rem = id_rem - state[2]
                            id_val = id_val | (cutlass.Uint32(state[1]) << shift)
                            id_mask = id_mask | (cutlass.Uint32(0xFF) << shift)
                        for j in cutlass.range_constexpr(self.items_per_thread):
                            if (
                                (vis_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)
                            ) != 0:
                                sc = cached_f32[j * self.threads + tid]
                                if score_key(sc) == prefix_val:
                                    phys = (
                                        sTiles[j * 2 + half_tile] * cutlass.Int32(256)
                                        + lane_off
                                    )
                                    if cutlass.Uint32(phys) <= id_val:
                                        pos = cute.arch.atomic_add(
                                            (state.iterator + 3).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                        if pos < required:
                                            staged[pos] = cutlass.Int64(
                                                encode(sc, phys, cutlass.Float32, False)
                                            )
                    else:
                        for j in cutlass.range_constexpr(self.items_per_thread):
                            if (
                                (vis_mask >> cutlass.Uint32(j)) & cutlass.Uint32(1)
                            ) != 0:
                                sc = cached_f32[j * self.threads + tid]
                                if score_key(sc) == prefix_val:
                                    pos = cute.arch.atomic_add(
                                        (state.iterator + 3).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    if pos < required:
                                        phys = (
                                            sTiles[j * 2 + half_tile]
                                            * cutlass.Int32(256)
                                            + lane_off
                                        )
                                        staged[pos] = cutlass.Int64(
                                            encode(sc, phys, cutlass.Float32, False)
                                        )

                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                if cutlass.const_expr(self.deterministic):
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
                                barrier_id=self.barrier_id,
                                number_of_threads=self.threads,
                            )

                win_lo = cutlass.Float32(float("inf"))
                win_hi = cutlass.Float32(float("-inf"))
                for si in cutlass.range_constexpr(self.k // self.threads):
                    pos = si * self.threads + tid
                    win_entry = staged[pos]
                    win_score = candidate_score(win_entry, cutlass.Float32, False)
                    if win_score == win_score:
                        win_lo = min(win_lo, win_score)
                        win_hi = max(win_hi, win_score)
                    else:
                        win_lo = cutlass.Float32(float("-inf"))
                    next_candidates[
                        row, 8 + (pos // bank_slots) * next_span + (pos % bank_slots)
                    ] = win_entry
                if tid < self.num_banks:
                    next_candidates[row, tid] = cutlass.Int64(bank_slots)

                for step in cutlass.range_constexpr(5):
                    win_lo = min(
                        win_lo, cute.arch.shuffle_sync_bfly(win_lo, 1 << step)
                    )
                    win_hi = max(
                        win_hi, cute.arch.shuffle_sync_bfly(win_hi, 1 << step)
                    )
                if lane == 0:
                    hist[warp] = cutlass.Int32(bits32(win_lo))
                    hist[32 + warp] = cutlass.Int32(bits32(win_hi))
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )

                win_lo = cutlass.Float32(float("inf"))
                win_hi = cutlass.Float32(float("-inf"))
                if lane < self.threads // 32:
                    win_lo = float32(cutlass.Uint32(hist[lane]))
                    win_hi = float32(cutlass.Uint32(hist[32 + lane]))
                for step in cutlass.range_constexpr(5):
                    win_lo = min(
                        win_lo, cute.arch.shuffle_sync_bfly(win_lo, 1 << step)
                    )
                    win_hi = max(
                        win_hi, cute.arch.shuffle_sync_bfly(win_hi, 1 << step)
                    )
                if tid == 0:
                    thresholds[row] = win_lo
                    samples[row, samples.shape[1] - 32] = win_hi
                    samples[row, samples.shape[1] - 31] = win_lo
                    samples[row, samples.shape[1] - 30] = win_hi
                    next_counts[row] = cutlass.Int32(self.k)
                cute.arch.barrier(
                    barrier_id=self.barrier_id, number_of_threads=self.threads
                )


def _dense_w0_fake_args():
    f_dense = cute.runtime.make_fake_tensor(
        cutlass.Float32,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(), 1),
        assumed_align=16,
    )
    f_tiles = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1, cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=16,
    )
    f_cand = cute.runtime.make_fake_tensor(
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
    return (
        f_dense,
        f_tiles,
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
        f_cand,
        _vec(cutlass.Float32),
        f_samp,
        _vec(cutlass.Int32),
        _vec(cutlass.Int32),
    )


@functools.lru_cache(maxsize=64)
def compile_ratchet_dense_w0_selector(
    k: int,
    num_banks: int,
    qblock: int,
    *,
    pdl: bool = True,
    deterministic: bool = False,
    fast_w0k3: bool = True,
    min_blocks_override: int = 0,
    enable_jump: bool = False,
    jump_cert_mode: str = "centered",
    max_keys: int = 0,
    k3_zoom: bool = False,
):
    return cute.compile(
        RatchetDenseW0Selector(
            k,
            num_banks,
            qblock,
            pdl=pdl,
            deterministic=deterministic,
            fast_w0k3=fast_w0k3,
            min_blocks_override=min_blocks_override,
            enable_jump=enable_jump,
            jump_cert_mode=jump_cert_mode,
            max_keys=max_keys,
            k3_zoom=k3_zoom,
        ),
        *_dense_w0_fake_args(),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=64)
def compile_ratchet_dense_w0_fallback(
    k: int,
    num_banks: int,
    qblock: int,
    *,
    pdl: bool = True,
    deterministic: bool = False,
    max_keys: int = 0,
):
    return cute.compile(
        RatchetDenseW0Fallback(
            k,
            num_banks,
            qblock,
            pdl=pdl,
            deterministic=deterministic,
            max_keys=max_keys,
        ),
        *_dense_w0_fake_args(),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
