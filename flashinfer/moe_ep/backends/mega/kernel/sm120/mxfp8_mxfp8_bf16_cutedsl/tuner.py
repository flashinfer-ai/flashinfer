# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline knob tuner for the SM120 CuTeDSL MXFP8 x MXFP8 Split-MegaMoE backend.

Invoked through the :mod:`flashinfer.moe_ep.tune` CLI::

    torchrun --nproc_per_node=8 -m flashinfer.moe_ep.tune \\
        --dtype sm120_mxfp8_mxfp8_cutedsl \\
        --hidden 4096 --intermediate 512 --num-experts 512 --topk 10 \\
        --max-tokens 16 64 128 512 2048 8192

For every requested ``--max-tokens`` bucket, the tuner evaluates compact, legal
candidates from ``moe_sm120_mxfp8_split.tuning_space.flashinfer_candidates``
across each route distribution in ``--routes`` (default ``balanced,power_law``),
takes the max-over-ranks median layer-forward latency per route, scores candidates
by geometric mean across routes, and writes the winning knobs to
``FLASHINFER_MOE_EP_KNOB_CACHE`` (see :mod:`.knob_cache`).

Use ``MEGA_NO_DIST=1`` for single-rank tuning. Optionally pass
``--export-tuned-table PATH`` to also write a ``tuned_table.json``-compatible
entry file.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Iterator, Optional

import torch

_L2_FLUSH_BYTES = 128 * 1024 * 1024


def _no_dist() -> bool:
    return os.environ.get("MEGA_NO_DIST", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _init_dist() -> tuple[int, int]:
    if _no_dist():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        return 0, 1
    import torch.distributed as dist

    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.cuda.current_device())
    return dist.get_rank(), dist.get_world_size()


def _barrier() -> None:
    if _no_dist():
        return
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _all_reduce_max(value: float) -> float:
    if _no_dist():
        return value
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        t = torch.tensor([value], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t.item())
    return value


def _all_reduce_all_ok(ok: bool) -> bool:
    if _no_dist():
        return ok
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        t = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item()) == 1
    return ok


@contextlib.contextmanager
def _knob_cache_disabled() -> Iterator[None]:
    """Disable knob-cache reads while evaluating tuning candidates."""
    old = os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE")
    os.environ["FLASHINFER_MOE_EP_KNOB_CACHE"] = "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("FLASHINFER_MOE_EP_KNOB_CACHE", None)
        else:
            os.environ["FLASHINFER_MOE_EP_KNOB_CACHE"] = old


def make_synthetic_weights(
    rank: int,
    world_size: int,
    *,
    hidden: int,
    intermediate: int,
    num_experts: int,
    seed: int = 0,
) -> Any:
    """Create pre-quantized MXFP8 (E4M3) synthetic weights matching the deployment geometry."""
    from flashinfer.moe_ep import MoEWeightPack

    local_experts = num_experts // world_size
    gen = torch.Generator(device="cuda").manual_seed(20260815 + seed + rank)
    # Generate finite E4M3 weights via normal draws (avoids 0x7F/0xFF NaN bit patterns).
    w13 = (
        torch.randn(
            (local_experts, 2 * intermediate, hidden),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    w2 = (
        torch.randn(
            (local_experts, hidden, intermediate),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    w13_scale = torch.full(
        (local_experts, 2 * intermediate, hidden // 32),
        127,
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e8m0fnu)
    w2_scale = torch.full(
        (local_experts, hidden, intermediate // 32),
        127,
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e8m0fnu)
    return MoEWeightPack(w13, w2, w13_scale, w2_scale)


def make_routing_ids(
    tokens: int,
    num_experts: int,
    topk: int,
    *,
    route: str,
    rank: int,
    seed: int,
    device: str | torch.device = "cuda",
    skew: Optional[float] = None,
) -> torch.Tensor:
    """Generate deterministic ``(tokens, topk)`` int32 routing IDs for ``route``."""
    if route == "balanced":
        rows = torch.arange(tokens, device=device, dtype=torch.int64)
        slots = torch.arange(topk, device=device, dtype=torch.int64)
        offset = (rank * 17 + seed * 31) % num_experts
        ids = (rows[:, None] * topk + slots[None, :] + offset) % num_experts
        return ids.to(torch.int32)
    if route == "power_law":
        alpha = 1.5 if skew is None else max(0.25, min(3.0, math.log2(max(skew, 1.5))))
        ranks_e = torch.arange(1, num_experts + 1, device=device, dtype=torch.float32)
        probs = ranks_e.pow(-alpha)
        probs = probs / probs.sum()
        gen = torch.Generator(device=device).manual_seed(104729 + seed * 997 + rank)
        expanded = probs.unsqueeze(0).expand(tokens, num_experts)
        ids = torch.multinomial(
            expanded, num_samples=topk, replacement=False, generator=gen
        )
        return ids.to(torch.int32)
    raise ValueError(
        f"unsupported SM120 route distribution {route!r}; expected balanced or power_law"
    )


def make_synthetic_inputs(
    tokens: int,
    *,
    hidden: int,
    num_experts: int,
    topk: int,
    route: str,
    rank: int,
    seed: int = 0,
    skew: Optional[float] = None,
) -> Any:
    """Create synthetic BF16 activations and top-k routing tensors for one route."""
    from flashinfer.moe_ep import MoEEpTensors

    gen = torch.Generator(device="cuda").manual_seed(7919 + seed * 131 + rank)
    hidden_states = (
        torch.randn(
            (tokens, hidden), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        * 0.125
    )
    topk_ids = make_routing_ids(
        tokens,
        num_experts,
        topk,
        route=route,
        rank=rank,
        seed=seed,
        device="cuda",
        skew=skew,
    )
    topk_weights = torch.full(
        (tokens, topk), 1.0 / topk, dtype=torch.float32, device="cuda"
    )
    return MoEEpTensors(
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )


def _allowed_override_fields_and_m128() -> tuple[set[str], bool]:
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import bootstrap_paths

    bootstrap_paths()
    from moe_sm120_mxfp8_split import heuristic

    fields = {f.name for f in dataclasses.fields(heuristic.MegaMoEHeuristicOverrides)}
    # Both vendored SM120 split kernels (W4A8 & W8A8, ABI 59+) support M=128
    # prefill tiles in K1/K2 (kernel_fc12/kernel_fc2_combine allow M in (64, 128)).
    valid_tiles = getattr(heuristic, "VALID_K1_TILES", None)
    support_m128 = any(t[0] == 128 for t in valid_tiles) if valid_tiles else True
    return fields, support_m128


def candidate_configs(
    *,
    tokens: int,
    world_size: int,
    n_cross: int,
    experts_per_rank: int,
    num_sms: int,
    sm_min_partition: int = 8,
    sm_partition_alignment: int = 8,
    max_candidates: Optional[int] = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Return legal ``(name, shim_knobs)`` candidates from shared ``tuning_space``."""
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import bootstrap_paths

    bootstrap_paths()
    from moe_sm120_mxfp8_split.tuning_space import flashinfer_candidates

    allowed_fields, support_m128 = _allowed_override_fields_and_m128()
    candidates = flashinfer_candidates(
        tokens=tokens,
        ep=world_size,
        n_cross=n_cross,
        experts_per_rank=experts_per_rank,
        num_sms=num_sms,
        sm_min_partition=sm_min_partition,
        sm_partition_alignment=sm_partition_alignment,
        support_m128=support_m128,
        allowed_fields=allowed_fields,
    )
    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    return candidates


def _time_layer(
    layer: Any,
    inputs: Any,
    *,
    warmup: int,
    iters: int,
    l2_flush: Optional[torch.Tensor],
) -> tuple[bool, float]:
    """Return ``(finite_ok, median_us)`` for one route on this rank."""
    # Use return_workspace_view=True so every iteration reuses the prepared
    # workspace output buffer and cached Green Context graph instead of
    # allocating a fresh output tensor (which would re-key the graph cache).
    out = layer(inputs, return_workspace_view=True)
    torch.cuda.synchronize()
    if not bool(torch.isfinite(out).all().item()):
        return False, float("inf")
    for _ in range(max(0, warmup - 1)):
        layer(inputs, return_workspace_view=True)
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(iters):
        if l2_flush is not None:
            l2_flush.zero_()
            torch.cuda.synchronize()
        _barrier()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        layer(inputs, return_workspace_view=True)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1e3)
    return True, statistics.median(samples)


def _export_table_entry(
    export_path: str,
    *,
    hidden: int,
    intermediate: int,
    topk: int,
    num_experts: int,
    world_size: int,
    topology: str,
    device_tuple: list[int],
    tokens: int,
    shim_knobs: dict[str, Any],
    p50_us: float,
    routes_us: dict[str, float],
    is_split: bool,
) -> None:
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import bootstrap_paths

    bootstrap_paths()
    from moe_sm120_mxfp8_split.tuning_space import shim_knobs_to_table_knobs

    path = Path(export_path)
    data = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "schema": 1,
            "model": f"custom_{hidden}_{2 * intermediate}_{topk}_{num_experts}",
            "signature": [hidden, 2 * intermediate, topk, num_experts],
            "ep": world_size,
            "topology": topology,
            "device": device_tuple,
            "entries": [],
        }
    )
    table_knobs = shim_knobs_to_table_knobs(shim_knobs, include_backend=is_split)
    entries = [e for e in data.get("entries", []) if e.get("tokens") != tokens]
    entries.append(
        {
            "tokens": int(tokens),
            "knobs": table_knobs,
            "p50_us": round(p50_us, 2),
            "routes": {r: round(v, 2) for r, v in routes_us.items()},
        }
    )
    entries.sort(key=lambda e: e["tokens"])
    data["entries"] = entries
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def tune_one(args: Any, rank: int, world_size: int, max_tokens: int) -> dict[str, Any]:
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
        bootstrap_paths,
        discover_ep_topology,
        local_ep_topology,
    )
    from .knob_cache import record_knobs, topology_key

    bootstrap_paths()
    from moe_sm120_mxfp8_split.runtime.green_context import query_sm_resource_info

    live = args.live_tokens if args.live_tokens is not None else max_tokens
    if live > max_tokens:
        raise SystemExit("--live-tokens must be <= --max-tokens")

    routes_raw = getattr(args, "routes", "balanced,power_law") or "balanced,power_law"
    routes = [r.strip() for r in routes_raw.split(",") if r.strip()]
    cold_l2 = bool(getattr(args, "cold_l2", True))
    l2_flush = (
        torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
        if cold_l2
        else None
    )

    topology = (
        discover_ep_topology(rank, world_size, None)
        if world_size > 1 and not _no_dist()
        else local_ep_topology(world_size)
    )
    num_sms, sm_min, sm_align = query_sm_resource_info()
    topo_key = topology_key(
        world_size=world_size,
        same_numa_peers=topology.same_numa_peer_count,
        cross_numa_peers=topology.cross_numa_peer_count,
        num_sms=num_sms,
        sm_min_partition=sm_min,
        sm_partition_alignment=sm_align,
    )
    candidates = candidate_configs(
        tokens=live,
        world_size=world_size,
        n_cross=topology.cross_numa_peer_count,
        experts_per_rank=args.num_experts // world_size,
        num_sms=num_sms,
        sm_min_partition=sm_min,
        sm_partition_alignment=sm_align,
        max_candidates=args.max_candidates,
    )

    weights = make_synthetic_weights(
        rank,
        world_size,
        hidden=args.hidden,
        intermediate=args.intermediate,
        num_experts=args.num_experts,
        seed=args.seed,
    )
    route_inputs = {
        route: make_synthetic_inputs(
            live,
            hidden=args.hidden,
            num_experts=args.num_experts,
            topk=args.topk,
            route=route,
            rank=rank,
            seed=args.seed,
            skew=args.skew,
        )
        for route in routes
    }

    scored: dict[str, tuple[float, dict[str, float], dict[str, Any]]] = {}
    for name, shim_knobs in candidates:
        layer = None
        ok_local = True
        route_scores: dict[str, float] = {}
        try:
            with _knob_cache_disabled():
                layer = MoEEpLayer(
                    bootstrap=BootstrapConfig(world_size=world_size, rank=rank),
                    fleet_params=FleetParams(
                        num_experts=args.num_experts,
                        max_tokens_per_rank=max_tokens,
                        token_hidden_size=args.hidden,
                    ),
                    weights=weights,
                    backend=MegaConfig(
                        megakernel=Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                            intermediate_size=args.intermediate,
                            top_k=args.topk,
                            gate_up_clamp=args.gate_up_clamp,
                            knobs=shim_knobs or None,
                        )
                    ),
                )
                for route in routes:
                    finite_ok, local_us = _time_layer(
                        layer,
                        route_inputs[route],
                        warmup=args.warmup_iters,
                        iters=args.timed_iters,
                        l2_flush=l2_flush,
                    )
                    if not finite_ok:
                        ok_local = False
                        break
                    route_scores[route] = local_us
        except (ValueError, RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            ok_local = False
            if rank == 0:
                print(
                    f"[moe_ep-tune] sm120 w8a8 max_tokens={max_tokens} live={live} "
                    f"{name}: SKIP ({exc})",
                    flush=True,
                )
        finally:
            if layer is not None:
                with contextlib.suppress(Exception):
                    layer.destroy()
            torch.cuda.empty_cache()
            _barrier()

        all_ok = _all_reduce_all_ok(ok_local)
        if not all_ok:
            continue

        reduced_routes = {
            route: _all_reduce_max(route_scores[route]) for route in routes
        }
        geomean = math.exp(
            sum(math.log(v) for v in reduced_routes.values()) / len(reduced_routes)
        )
        scored[name] = (geomean, reduced_routes, shim_knobs)
        if rank == 0:
            detail = ", ".join(f"{r}={v:.1f}us" for r, v in reduced_routes.items())
            print(
                f"[moe_ep-tune] sm120 w8a8 max_tokens={max_tokens} live={live} "
                f"{name}: geomean={geomean:.1f} us ({detail})",
                flush=True,
            )

    if not scored:
        raise RuntimeError(
            f"All SM120 W8A8 tuning candidates failed for max_tokens={max_tokens}, live={live}"
        )

    best_name = min(scored, key=lambda n: scored[n][0])
    best_us, best_routes, best_knobs = scored[best_name]
    if rank == 0:
        path = record_knobs(
            best_knobs,
            max_tokens=max_tokens,
            live_tokens=live,
            p50_us=round(best_us, 2),
            candidates_us={n: round(v[0], 2) for n, v in scored.items()},
            routes_us={r: round(v, 2) for r, v in best_routes.items()},
            device=None,
            variant="default",
            world_size=world_size,
            hidden=args.hidden,
            intermediate=args.intermediate,
            num_experts=args.num_experts,
            topk=args.topk,
            topology=topo_key,
        )
        print(
            f"[moe_ep-tune] recorded {best_name} ({best_us:.1f} us) for "
            f"max_tokens={max_tokens} live={live} -> {path or 'DISABLED'}",
            flush=True,
        )
        export_path = getattr(args, "export_tuned_table", None)
        if export_path:
            _export_table_entry(
                export_path,
                hidden=args.hidden,
                intermediate=args.intermediate,
                topk=args.topk,
                num_experts=args.num_experts,
                world_size=world_size,
                topology=topo_key,
                device_tuple=[num_sms, sm_min, sm_align],
                tokens=live,
                shim_knobs=best_knobs,
                p50_us=best_us,
                routes_us=best_routes,
                is_split=topology.cross_numa_peer_count > 0,
            )
    return best_knobs


def run_tuning(args: Any) -> int:
    rank, world_size = _init_dist()
    try:
        for max_tokens in args.max_tokens:
            tune_one(args, rank, world_size, max_tokens)
        torch.cuda.synchronize()
    finally:
        _barrier()
        if not _no_dist():
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
    return 0


__all__ = [
    "candidate_configs",
    "make_routing_ids",
    "make_synthetic_inputs",
    "make_synthetic_weights",
    "run_tuning",
    "tune_one",
]
