# SPDX-License-Identifier: Apache-2.0
"""Pre-MMA FP8 projections with the existing HC post/Mix/Apply boundaries."""

import triton

from .large import _hc_down_batched_sum_post_kernel, _hc_mix_from_sum_kernel
from .weight_only_premma import launch_gemm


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
        ROUND_BEFORE_ACTIVATION=False,
        num_warps=4,
    )
    launch_gemm(
        ws.down,
        plan.up,
        plan.up_scale,
        ws.logits,
        batches=1,
        logical_k=lowrank,
        tile=plan._up_tactic(rows),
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
