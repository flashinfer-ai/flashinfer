"""Shared offline-tuning helpers for the mega-kernel backend tuners.

Kernel-specific tuners live next to their backend
(``sm100/<name>/tuner.py``); :mod:`flashinfer.moe_ep.tune` is the CLI shim
that parses arguments and dispatches to them.  This module holds the pieces
every cutedsl tuner shares: the dist lifecycle + sweep loop
(:func:`run_tuning`), the timed-sweep tail (:func:`finish_sweep`), the
schedule-sweep candidate grid (:func:`schedule_candidates`), and the skewed
routing restage (:func:`restage_skewed_routing`).
"""

from __future__ import annotations

from typing import Any, Callable, List


def f32_bits(value: float) -> str:
    """Encode a runtime scalar as IEEE binary32 in a forward tuning key."""
    import math
    import struct

    value = float(value)
    try:
        return struct.pack(">f", value).hex()
    except OverflowError:
        return struct.pack(">f", math.copysign(math.inf, value)).hex()


def restage_skewed_routing(
    symm_buffer,
    num_tokens: int,
    topk: int,
    num_experts: int,
    target_ratio: float,
    seed: int,
) -> None:
    """Overwrite the staged routing with a skewed expert distribution.

    Expert popularity follows a power law tuned (bisection on the exponent)
    so the realized per-launch max/mean load ratio approximates
    ``target_ratio`` — matching cold-run production stats instead of the
    near-uniform default that hides skew-sensitive knob behavior.
    """
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)

    def realized(alpha: float) -> tuple:
        w = torch.arange(1, num_experts + 1, device="cuda", dtype=torch.float32)
        w = w.pow(-alpha)
        w = w[torch.randperm(num_experts, generator=g, device="cuda")]
        ids = torch.multinomial(
            w.expand(num_tokens, -1), topk, replacement=False, generator=g
        )
        counts = torch.bincount(ids.flatten(), minlength=num_experts).float()
        return float(counts.max() / counts.mean().clamp(min=1e-9)), ids

    lo, hi = 0.0, 3.0
    ids = None
    for _ in range(12):
        mid = (lo + hi) / 2
        ratio, ids = realized(mid)
        if ratio < target_ratio:
            lo = mid
        else:
            hi = mid
    assert ids is not None
    symm_buffer.topk_idx[:num_tokens].copy_(ids.to(torch.int64))
    symm_buffer.topk_idx[num_tokens:].fill_(-1)
    symm_buffer.topk_weights[:num_tokens].fill_(1.0 / topk)


def schedule_candidates(base: dict) -> List[dict]:
    """Expand a base knob dict into the --sweep schedule grid
    (load_balance_mode x group_hint — the skew-sensitive axes)."""
    return [
        {**base, "load_balance_mode": lb, "group_hint": gh}
        for lb in ("atomic_counter", "static")
        for gh in (None, 128, 256, 512)
    ]


def finish_sweep(
    args,
    rank: int,
    max_tokens: int,
    live_tokens: int,
    symm_buffer,
    y,
    l1,
    l2,
    candidates: List[dict],
    tune_fn: Callable,
    *,
    tune_kwargs: dict[str, Any] | None = None,
) -> dict:
    """Common tail of a tuning sweep: optional skew restage, candidate
    truncation, the timed autotune call, and winner reporting."""
    import json

    if args.skew is not None:
        restage_skewed_routing(
            symm_buffer,
            live_tokens,
            args.topk,
            args.num_experts,
            args.skew,
            args.seed + rank,
        )

    if args.max_candidates is not None:
        candidates = candidates[: args.max_candidates]
    if rank == 0:
        print(
            f"[moe_ep-tune] {args.dtype} max_tokens={max_tokens} "
            f"live_tokens={live_tokens}: {len(candidates)} candidates",
            flush=True,
        )

    tune_kwargs = {} if tune_kwargs is None else dict(tune_kwargs)
    winner = tune_fn(
        y,
        l1,
        l2,
        symm_buffer,
        num_tokens=live_tokens,
        candidates=candidates,
        warmup_iters=args.warmup_iters,
        timed_iters=args.timed_iters,
        **tune_kwargs,
    )
    if rank == 0:
        print(
            f"[moe_ep-tune] selected winner for max_tokens={max_tokens}: "
            f"{json.dumps(winner, default=list)}",
            flush=True,
        )
    return winner


def run_tuning(
    args, tune_one: Callable[[Any, int, int, int], dict], *, pkg: Any = None
) -> int:
    """Dist lifecycle + per-bucket sweep loop shared by the cutedsl tuners.

    ``pkg`` is the kernel_src package providing ``init_dist`` /
    ``finalize_dist`` / ``knob_cache_path`` (default: the SM100
    ``cutedsl_megamoe`` tree; the SM90 tuner passes its own tree — the two
    trees' modules cannot be active in one process).
    """
    import torch

    if pkg is None:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import (
            pre_unification as _default_pkg,
        )

        pkg = _default_pkg

    rank, world_size = pkg.init_dist()
    try:
        from contextlib import nullcontext
        from flashinfer import autotune_v2

        managed = getattr(pkg, "__name__", "").endswith(
            ".sm100.cutedsl_megamoe.pre_unification"
        )
        with (
            autotune_v2(persistent_cache=args.max_candidates is None)
            if managed
            else nullcontext()
        ):
            for max_tokens in args.max_tokens:
                tune_one(args, rank, world_size, max_tokens)
        torch.cuda.synchronize()
    finally:
        pkg.finalize_dist()
    if rank == 0:
        if managed and args.max_candidates is not None:
            print(
                "[moe_ep-tune] done; candidate-limited sweep results were not saved",
                flush=True,
            )
        elif managed:
            from flashinfer.autotuner import AutoTuner

            print(
                f"[moe_ep-tune] done; MegaMoE cache: {pkg.knob_cache_path() or 'DISABLED'}; "
                f"FlashInfer cache: {AutoTuner.get()._active_managed_store.env_dir}",
                flush=True,
            )
        else:
            path = pkg.knob_cache_path()
            print(f"[moe_ep-tune] done; cache: {path or 'DISABLED'}", flush=True)
    return 0
