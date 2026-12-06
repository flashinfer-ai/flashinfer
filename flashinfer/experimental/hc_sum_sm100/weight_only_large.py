# SPDX-License-Identifier: Apache-2.0
"""Pre-MMA FP8 projections with the existing HC post/Mix/Apply boundaries."""

import triton
import triton.language as tl

from .large import _hc_down_batched_sum_post_kernel, _hc_mix_from_sum_kernel
from .weight_only_premma import launch_gemm


@triton.jit
def _up_narrow_gemm(
    activation,
    weight,
    scale,
    output,
    rows,
    N: tl.constexpr,
    K: tl.constexpr,
    KPAD: tl.constexpr,
    BM: tl.constexpr,
):
    token = tl.program_id(0) * BM + tl.arange(0, BM)
    channel = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 64)
    acc = tl.full((64, BM), 0, tl.float32)
    for block in range(tl.cdiv(K, 64)):
        kk = block * 64 + k
        a = tl.load(
            activation + token[None, :].to(tl.int64) * KPAD + kk[:, None],
            (token[None, :] < rows) & (kk[:, None] < K),
            other=0,
        )
        q = tl.load(
            weight + channel[:, None].to(tl.int64) * KPAD + kk[None, :],
            (channel[:, None] < N) & (kk[None, :] < K),
            other=0,
        )
        decoded = q.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        acc = tl.dot(decoded, a, acc)
    row_scale = tl.load(scale + channel, channel < N, other=0)
    tl.store(
        output + token[None, :].to(tl.int64) * N + channel[:, None],
        acc * row_scale[:, None],
        (token[None, :] < rows) & (channel[:, None] < N),
    )


def run_large(residual, sums, plan, ws):
    rows, h, lowrank = residual.shape[0], plan.hidden_size, plan.lowrank
    npad = plan.packed_down.shape[1]
    down_tile, k_splits = plan._down_tactic(rows)
    launch_gemm(
        residual,
        plan.packed_down,
        plan.down_scale,
        ws.partial,
        batches=4,
        logical_k=h,
        tile=down_tile,
        k_splits=k_splits,
    )
    n = rows * (lowrank + 4)
    _hc_down_batched_sum_post_kernel[(triton.cdiv(n, 256),)](
        ws.partial,
        sums,
        ws.down,
        ws.alpha,
        n,
        H=h,
        LOWRANK=lowrank,
        C=4,
        NP=npad,
        BATCH_STRIDE=ws.partial.stride(0),
        WIDE_INDEX=triton.cdiv(n, 256) * 256 > 2**31,
        EPS=plan.rms_eps,
        BLOCK=256,
        K_SPLITS=k_splits,
        num_warps=4,
    )
    # Narrow output tiles expose more independent CTAs for short projections.
    up_tile = plan._up_tactic(rows)
    if up_tile[0] == 64:
        bm = up_tile[1]
        _up_narrow_gemm[(triton.cdiv(rows, bm), triton.cdiv(4 * h, 64))](
            ws.down,
            plan.up,
            plan.up_scale,
            ws.logits,
            rows,
            N=4 * h,
            K=lowrank,
            KPAD=plan.kpad,
            BM=bm,
            num_warps=4,
            num_stages=3,
        )
    else:
        launch_gemm(
            ws.down,
            plan.up,
            plan.up_scale,
            ws.logits,
            batches=1,
            logical_k=lowrank,
            tile=up_tile,
        )
    _hc_mix_from_sum_kernel[(triton.cdiv(rows * h, 256),)](
        ws.logits,
        residual,
        sums,
        plan.norm,
        ws.mixed,
        ws.sum_sq,
        rows,
        H=h,
        EPS=plan.rms_eps,
        BLOCK=256,
        num_warps=4,
        enable_fp_fusion=False,
    )
