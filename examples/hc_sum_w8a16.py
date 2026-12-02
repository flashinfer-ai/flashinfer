# SPDX-License-Identifier: Apache-2.0
"""Explicit HC FP8 weight-only preparation and carried-state execution."""

import torch

from flashinfer.hyperconnection import HCSumRuntime, prepare_hc_sum_w8a16_weights


def main():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        raise RuntimeError("This example requires an SM100/SM103 GPU")
    torch.manual_seed(42)
    h, lowrank, rows = 512, 64, 3
    weights = [
        (torch.randn(shape) * 0.01).bfloat16()
        for shape in [(lowrank, 4 * h), (4 * h, lowrank), (4, 4 * h), (4, h)]
    ]
    plan = prepare_hc_sum_w8a16_weights(*weights, device="cuda")
    runtime = HCSumRuntime(plan)
    residual = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
    # In a model this comes from the attention/FFN applied to mixed.
    core_output = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
    mixed, context = runtime.mix(residual)
    state = context.apply(core_output)
    next_mixed, _ = runtime.mix(state.residual, state)
    torch.cuda.synchronize()
    assert torch.isfinite(mixed).all() and torch.isfinite(next_mixed).all()
    print("HC W8A16:", tuple(mixed.shape), mixed.dtype, "weights:", plan.up.dtype)


if __name__ == "__main__":
    main()
