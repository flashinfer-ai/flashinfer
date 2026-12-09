"""Offline knob tuner for the mixed MXFP8-weight/BF16-activation mega kernel.

Invoked through the :mod:`flashinfer.moe_ep.tune` CLI shim (``--dtype
bf16_mxfp8_e4m3`` / ``bf16_mxfp8_e5m2``).  Kernel-specific pieces (dummy
input creation, candidate enumeration, knob resolution, the autotune entry
point) live here, next to the backend that consumes the recorded winners; the
sweep loop and shared helpers come from ``backends/mega/kernel/tuning.py``.

``--allow-nondeterministic`` widens the 18-candidate list to 36 by adding the
``in_kernel_fc2_reduce`` half, at twice the compile cost.
"""

from __future__ import annotations

from typing import Any

from ...tuning import finish_sweep, run_tuning as _run_tuning, schedule_candidates


def tune_one(args, rank: int, world_size: int, max_tokens: int) -> dict:
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        autotune_bf16_mxfp8_mega_moe,
        bf16_mxfp8_candidates,
        create_dummy_bf16_mxfp8_inputs,
        fit_bf16_mxfp8_stages,
        resolve_knobs,
    )

    live_tokens = args.live_tokens if args.live_tokens is not None else max_tokens
    if live_tokens > max_tokens:
        raise SystemExit("--live-tokens must be <= --max-tokens")
    symm_buffer: Any = None
    try:
        y, l1, l2, symm_buffer = create_dummy_bf16_mxfp8_inputs(
            rank,
            world_size,
            args.num_experts,
            max_tokens,
            live_tokens,
            args.topk,
            args.hidden,
            args.intermediate,
            kind=args.dtype,
            gate_up_clamp=args.gate_up_clamp,
            enable_in_kernel_fc2_reduce=args.allow_nondeterministic,
            seed=args.seed,
        )
        candidates = [
            fit_bf16_mxfp8_stages(
                k, hidden=args.hidden, num_total_experts=args.num_experts
            )
            for k in bf16_mxfp8_candidates(
                enable_in_kernel_fc2_reduce=args.allow_nondeterministic
            )
        ]

        if args.sweep == "schedule":
            import json

            if args.base_knobs:
                base = json.loads(args.base_knobs)
                base = {
                    k: tuple(v) if isinstance(v, list) else v for k, v in base.items()
                }
            else:
                base, src = resolve_knobs(
                    dtype=args.dtype,
                    world_size=world_size,
                    hidden=args.hidden,
                    intermediate=args.intermediate,
                    num_experts=args.num_experts,
                    topk=args.topk,
                    max_tokens=max_tokens,
                    live_tokens=live_tokens,
                    combine_dtype=args.combine_dtype,
                    enable_in_kernel_fc2_reduce=args.allow_nondeterministic,
                )
                if rank == 0:
                    print(f"[moe_ep-tune] schedule sweep base ({src}): {base}")
            candidates = schedule_candidates(base)

        return finish_sweep(
            args,
            rank,
            max_tokens,
            live_tokens,
            symm_buffer,
            y,
            l1,
            l2,
            candidates,
            autotune_bf16_mxfp8_mega_moe,
        )
    finally:
        if symm_buffer is not None:
            symm_buffer.destroy()


def run_tuning(args) -> int:
    return _run_tuning(args, tune_one)
