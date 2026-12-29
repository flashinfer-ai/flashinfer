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

import cutlass
import cutlass.cute as cute
from .deterministic import select_dense, select_entries
from .selection import encode
from .selection import emit as dense_emit
from .recovery_selection import finish_recovery as sampled_fallback
from .recovery_streaming import select_stream


@cute.jit
def emit(
    score,
    row,
    col,
    sample_col,
    valid,
    nq,
    dense,
    thresholds,
    counts,
    candidates,
    mode: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    packed: cutlass.Constexpr,
    cap: cutlass.Constexpr,
    partition,
    info,
    k: cutlass.Constexpr,
    recovery_threshold,
):
    dense_emit(
        score,
        row,
        col,
        sample_col,
        valid,
        nq,
        dense,
        thresholds,
        counts,
        candidates,
        mode,
        dtype,
        packed,
        cap,
    )
    if row < nq:
        if counts[row] < k:
            value = cutlass.Float32(dtype(score))
            lower = recovery_threshold
            hit = valid & (value >= lower)
            mask = cute.arch.vote_ballot_sync(hit)
            lane = cute.arch.lane_idx()
            amount = cutlass.Int32(cute.arch.popc(mask))
            base = cutlass.Int32(0)
            if amount > 0:
                if lane == 0:
                    base = cutlass.Int32(
                        cute.arch.atomic_add(
                            (
                                candidates.iterator
                                + cutlass.Int64(row) * candidates.stride[0]
                                + partition
                            ).llvm_ptr,
                            cutlass.Int64(amount),
                            sem="relaxed",
                            scope="gpu",
                        )
                    )
                base = cute.arch.shuffle_sync(base, 0)
                pos = base + cutlass.Int32(
                    cute.arch.popc(mask & ((cutlass.Uint32(1) << lane) - 1))
                )
                span = (candidates.shape[1] - 8) // 8
                if hit & (pos < span):
                    candidates[row, 8 + partition * span + pos] = cutlass.Int64(
                        encode(value, col, dtype, False)
                    )


@cute.jit
def finish_recovery(
    row,
    tid,
    candidates,
    counts,
    starts,
    ends,
    dense,
    hist,
    scalars,
    out,
    thresholds,
    k: cutlass.Constexpr,
    cap: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    packed: cutlass.Constexpr,
    sample_storage,
    threads: cutlass.Constexpr = 256,
    deterministic: cutlass.Constexpr = False,
    sort: cutlass.Constexpr = True,
    vals=None,
    values: cutlass.Constexpr = False,
):
    required = min(k, ends[row] - starts[row])
    # Score output (``values``) is emitted by the unordered selectors only.
    assert not (deterministic and values)
    if cutlass.const_expr(deterministic):
        lane = tid % 32
        count = cutlass.Int32(0)
        if lane < 8:
            count = cutlass.Int32(candidates[row, lane])
        total = cute.arch.warp_redux_sync(count, "add")
        maximum = cute.arch.warp_redux_sync(count, "max")
        span = (candidates.shape[1] - 8) // 8
        if (total >= required) & (maximum <= span):
            bank = tid // 32
            base = 8 + bank * span
            end = base + cutlass.Int32(candidates[row, bank])
            words = cute.ceil_div(dense.shape[1], 8192)
            # Block-local selector threads may reuse the row after recovery GEMM finishes.
            bits = cute.make_tensor(
                cute.recast_ptr(
                    dense.iterator + cutlass.Int64(row) * dense.stride[0],
                    dtype=cutlass.Uint32,
                ),
                cute.make_layout(256 * words),
            )
            select_entries(
                candidates,
                row,
                tid,
                base,
                end,
                lane,
                32,
                bank,
                required,
                hist,
                bits,
                out,
                dtype,
                False,
                words,
                True,
                sort,
            )
        else:
            select_dense(row, tid, dense, starts[row], ends[row], required, hist, out)
        for i in cutlass.range(required + tid, k, threads):
            out[row, i] = -1
    else:
        lane = cute.arch.lane_idx()
        total = cutlass.Int32(0)
        if lane < 8:
            total = cutlass.Int32(candidates[row, lane])
        maximum = total
        for step in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 1 << step)
            maximum = max(maximum, cute.arch.shuffle_sync_bfly(maximum, 1 << step))
        span = (candidates.shape[1] - 8) // 8
        if (total >= required) & (maximum <= span):
            select_stream(
                row, tid, candidates, total, required, hist, out, k, dtype, vals, values
            )
        else:
            sampled_fallback(
                row,
                tid,
                candidates,
                counts,
                starts,
                ends,
                dense,
                hist,
                scalars,
                out,
                thresholds,
                k,
                cap,
                dtype,
                packed,
                sample_storage,
                threads,
                vals,
                values,
            )


@cute.jit
def prepare_threshold(row, info, counts, k: cutlass.Constexpr):
    original = cutlass.Float32(info[row, info.shape[1] - 32 + 1])
    high = cutlass.Float32(info[row, info.shape[1] - 32])
    gap = max(cutlass.Float32(0), high - original)
    tau = original - cutlass.Float32(0.25) * gap
    count = counts[row]
    if count < 0:
        actual = count & cutlass.Int32(0xFFFFFF)
        tau = original
        if actual > 8 * k:
            tau = original + cutlass.Float32(0.25) * gap
    if not ((tau < float("inf")) & (tau > float("-inf"))):
        tau = cutlass.Float32(float("-inf"))
    return tau
