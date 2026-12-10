"""SM90 (Hopper) pull-style BF16 mega-MoE token-sweep benchmark.

BF16 twin of ``bench_moe_ep_sm90_mega.py``.  Reproduces the kernel drop's
Hopper BF16 P03 multirank token sweep
(``moe_hopper_bf16/run_token_sweep_benchmark.py``) through the FlashInfer
``MoEEpLayer`` mega path (kernel ``sm90_bf16_bf16_bf16_pull_cutedsl``), so
results are directly comparable with the drop's sweep CSVs.  By default each
point uses the drop's token-bucket heuristic launch config, the drop's
block-permutation balanced routing and perf data recipe, and a short
pre-series cooldown -- see TUNING.md for the methodology.  Fixed-layout runs
(``--both-orders`` / ``--swap-ab`` / ``--no-swap-ab``) map to the drop's
``<date>_multirank_{nonswapab|swapab}_{legacy|pingpong}_CGA{m}x{n}_TileM{M}_TileN{N}.csv``
sweep files (the ``ref_csv`` column carries that stem without the date).

There is no quantization anywhere on this path: bf16 dispatch payload, BF16
WGMMA FC1/FC2 with fp32 accumulation, bf16 combine wire.  The FP8 bench's
scale-mode / kind / accum / dedup / combine-format axes do not exist here.

Geometry defaults (the drop's DSV4 P03 case; all are CLI flags):
tokens/rank sweep 8..32768 (powers of two), topk=6, 384 total experts
(EP4 -> 96 local), hidden=7168, intermediate=3072 (FI post-SwiGLU convention;
the drop's gate+up width 6144 is 2x), gate_up_clamp off,
load_balance_mode=static (the provider default),
token-back from the heuristic table (epi_warps on every bucket),
warmup=3, iters=20, tile K=64.

Default tiles per layout (== the shim's per-layout manual defaults):
  * non_swap_ab: M64 N128
  * swap_ab:     M256 N32

Perf data (``--perf-data``):
  * ``uniform`` (default) -- the drop's ``create_bf16_tensor(perf_run=True,
    perf_positive_only=True)`` recipe: dense uniform [0, 0.25) bf16
    activations and weights.
  * ``randn`` -- randn bf16 activations and 1/sqrt(K)-normalized randn
    weights (the tests' realistic-model data).

Two timed series per point, CUDA events per rank around each call:
  * ``e2e``     -- ``MoEEpLayer.forward`` (validation + bf16 staging +
    kernel + output copy).  This is the FI production path; it has NO drop
    counterpart column (the drop times the bare kernel launch).
  * ``compute`` -- the backend's supported plugin API (``stage_inputs`` once,
    then repeated ``MegaKernelBackend.compute(output=None)``: bare fused
    launch + standalone top-k reduce, zero-copy output).  This is the
    closest FI analogue of the drop's per-rank ``mega_us`` + ``topk_us``.
  (``MoEEpMegaLayer`` has no per-stage timing hook -- ``enable_timing`` /
  ``last_timings_ms`` are split-layer only -- so the compute series drives the
  documented ``MegaKernelBackend`` API directly; no private internals.)

Launch (one process per GPU, 4-rank EP; srun+torchrun safe, no interactivity):

    torchrun --nproc_per_node=4 benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_bf16_pull_mega.py

Rank 0 prints one ``BENCH_CSV`` row per (layout, tokens) point (header once).
A point that OOMs prints a SKIP row and the sweep continues.  Between points
the layer/session and symmetric-heap buffers are destroyed before the next
allocation (the 32768-token workspace needs the heap to itself).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import os
import sys
from dataclasses import dataclass
from statistics import fmean, median

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _here]
# This file lives in benchmarks/moe_ep/backends/mega/kernel/sm90/.
_REPO_ROOT = os.path.normpath(os.path.join(_here, *[os.pardir] * 6))

# Drop parity (run_perf_test.sh): multirank Hopper needs NVLS off unless the
# environment has a working NCCL/NVSHMEM NVLS setup. setdefault so users can
# override.
os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
os.environ.setdefault("NVSHMEM_DISABLE_NVLS", "1")

KERNEL_NAME = "sm90_bf16_bf16_bf16_pull_cutedsl"
DEFAULT_TOKENS = tuple(1 << p for p in range(3, 16))  # 8 .. 32768
# Tile K is 64 for two-byte operands (moe_hopper_bf16/heuristic_config.py).
TILE_K = 64
# The drop's perf-run magnitude (hopper_moe_utils.Bf16NonzeroValue).
PERF_UNIFORM_MAX = 0.25

# Shim per-layout manual default tiles (see module docstring).
DEFAULT_TILE = {"non_swap_ab": (64, 128), "swap_ab": (256, 32)}

CSV_FIELDS = (
    "kernel,operand_order,tile_m,tile_n,tile_k,"
    "tokens_per_rank,topk,world_size,total_experts,local_experts,hidden,"
    "intermediate_downproj,intermediate_gateup,warmup,iters,status,"
    "e2e_min_us,e2e_max_us,e2e_mean_us,e2e_median_us,"
    "compute_min_us,compute_max_us,compute_mean_us,compute_median_us,"
    "fc1_flops_per_rank,fc2_flops_per_rank,total_flops_per_rank,"
    "critical_tflops_compute,critical_tflops_e2e,tok_s_e2e,ref_csv"
)
CSV_HEADER = "BENCH_CSV," + CSV_FIELDS

# Resolved launch-config columns appended to --output-csv rows (blank for
# fixed-layout runs; filled from the drop's token-bucket table under
# --heuristic so the file records what each point actually launched).
HEUR_CSV_FIELDS = (
    "heur_swap_ab,heur_pingpong,heur_tile_m,heur_tile_n,heur_tile_k,"
    "heur_cga_m,heur_cga_n,heur_token_back,heur_token_bucket,"
    "heur_group_hint,heur_tail_split"
)


def _select_heuristic(tokens: int):
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import bootstrap_paths

    bootstrap_paths()
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_bf16.heuristic_config import (
        select_heuristic_config,
    )

    return select_heuristic_config(tokens)


def _heuristic_cols(operand_order: str, tokens: int) -> list[str]:
    """The launch config the shim resolves for this point (heuristic mode)."""
    if operand_order != "heuristic":
        return [""] * 11
    sel = _select_heuristic(tokens)
    c = sel.config
    return [
        str(int(c.swap_ab)),
        str(int(c.pingpong)),
        str(c.mma_tiler_mnk[0]),
        str(c.mma_tiler_mnk[1]),
        str(c.mma_tiler_mnk[2]),
        str(c.cluster_shape_mnk[0]),
        str(c.cluster_shape_mnk[1]),
        c.token_back_mode,
        str(sel.token_bucket),
        "" if c.group_hint is None else str(c.group_hint),
        str(int(c.tail_split_pairs)),
    ]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--tokens",
        type=str,
        default=",".join(str(t) for t in DEFAULT_TOKENS),
        help="comma-separated tokens-per-rank sweep",
    )
    order = p.add_mutually_exclusive_group()
    order.add_argument(
        "--swap-ab",
        dest="operand_order",
        action="store_const",
        const="swap_ab",
        help="swap-AB layout only",
    )
    order.add_argument(
        "--no-swap-ab",
        dest="operand_order",
        action="store_const",
        const="non_swap_ab",
        help="native (non-swap) layout only",
    )
    order.add_argument(
        "--heuristic",
        dest="operand_order",
        action="store_const",
        const="heuristic",
        help="leave swap_ab/pingpong/mma_tiler/cluster unset so the shim "
        "resolves the drop's token-bucket heuristic table per point "
        "(moe_hopper_bf16/heuristic_config.py).  This is the default.",
    )
    order.add_argument(
        "--both-orders",
        dest="operand_order",
        action="store_const",
        const="both",
        help="sweep both fixed layouts (non-swap then swap-AB) instead of "
        "the heuristic selection",
    )
    p.set_defaults(operand_order="heuristic")
    p.add_argument(
        "--mma-tiler",
        type=str,
        default=None,
        metavar="M,N",
        help=f"override the mma tile (M,N; K fixed at {TILE_K}). Default: the "
        "shim's per-layout default (non-swap 64,128 / swap-AB 256,32).",
    )
    p.add_argument(
        "--cga",
        type=str,
        default=None,
        metavar="M,N",
        help="manual-order only: cluster shape (M,N; K fixed at 1) for the "
        "explicit --swap-ab/--no-swap-ab layouts. Default: the shim's manual "
        "default (1,1).",
    )
    p.add_argument("--top-k", type=int, default=6)
    # TOTAL experts across all EP ranks (DSV4-Pro: 384), fixed regardless of
    # world size -- each rank owns num_experts // world_size local experts
    # (4 ranks -> 96/rank, 8 ranks -> 48/rank).  Do NOT scale this per rank.
    p.add_argument("--num-experts", type=int, default=384)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument(
        "--intermediate",
        type=int,
        default=3072,
        help="post-SwiGLU (downproj) width; gate+up is 2x (drop's 6144)",
    )
    p.add_argument(
        "--gate-up-clamp",
        type=float,
        default=None,
        help="SwiGLU gate/up clamp (e.g. 10.0 for DeepSeek-V4); off by default "
        "like the provider API and the kernel repo's runner",
    )
    p.add_argument(
        "--load-balance-mode",
        choices=["static", "atomic_counter"],
        default="static",
        help="static matches the provider API default and the kernel repo's "
        "runner; atomic_counter can rank tile geometries differently",
    )
    p.add_argument(
        "--token-back",
        choices=[
            "heuristic",
            "epi_warps",
            "reuse_dispatch_warps",
            "standalone_warps",
        ],
        default="heuristic",
        help="fc2 token-back path. 'heuristic' (default) follows the "
        "per-token-bucket table (epi_warps on every bucket); the explicit "
        "modes pin one path for A/B runs.",
    )
    p.add_argument(
        "--fc1-store-offload",
        dest="fc1_store_offload",
        action="store_true",
        default=True,
        help="empty-warp FC1 store offload (default on; self-gating)",
    )
    p.add_argument(
        "--no-fc1-store-offload",
        dest="fc1_store_offload",
        action="store_false",
    )
    p.add_argument(
        "--fc1-early-pub",
        dest="fc1_early_done_publish",
        action="store_true",
        default=False,
        help="early fc1_done publication (kept as a tuner axis)",
    )
    p.add_argument(
        "--no-fc1-early-pub",
        dest="fc1_early_done_publish",
        action="store_false",
    )
    p.add_argument(
        "--fold-producer-warps",
        dest="fold_producer_warps",
        action="store_true",
        default=True,
        help="fold TMA-A/TMA-B/sched into the idle dispatch-WG slots and "
        "drop the producer warpgroup (active_dispatch_warps=1 only; "
        "forces early fc1_done publish, no store offload)",
    )
    p.add_argument(
        "--no-fold-producer-warps",
        dest="fold_producer_warps",
        action="store_false",
    )
    p.add_argument(
        "--generate-c",
        action="store_true",
        default=False,
        help="training forward: also write the raw pre-SwiGLU fc1 gate+up "
        "tensor (generate_c=True on every point, both layouts); default off",
    )
    p.add_argument(
        "--epi-mode",
        choices=["auto", "basic", "pingpong", "cooperative"],
        default="auto",
        help="heuristic-order only: force every bucket's epilogue mode, "
        "deriving the tile from the bucket's heuristic entry. basic = ONE "
        "epilogue WG owning a per-WG-size task tile (non-swap N128 / swap "
        "M128); pingpong = TWO epilogue WGs, each owning its own per-WG-size "
        "tile, alternating; cooperative = TWO epilogue WGs splitting one "
        "doubled tile (N256 / M256, no pingpong). Cluster shape / token-back "
        "/ group_hint / tail split stay the bucket's; buckets already in the "
        "requested mode run unchanged (that no-op is the A/B sanity gate).",
    )
    p.add_argument(
        "--swap-token-tile",
        type=int,
        default=None,
        help="heuristic-order only: on swap-AB buckets replace the token tile "
        "(mma N) with this value, keeping the bucket's M / pingpong / cluster "
        "shape / token-back / group_hint / tail split.",
    )
    p.add_argument(
        "--pingpong",
        choices=["auto", "on", "off"],
        default="auto",
        help="force task-tile ping-pong scheduling on/off instead of the "
        "heuristic table's per-bucket choice (auto)",
    )
    p.add_argument(
        "--active-dispatch-warps",
        type=int,
        choices=[1, 2, 4],
        default=1,
        help="dispatch warps doing token-comm work; the rest stay idle "
        "(physical layout stays 4)",
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument(
        "--perf-data",
        choices=["uniform", "randn"],
        default="uniform",
        help="activation / weight payload. 'uniform' (default) is the drop "
        "harness perf recipe (dense positive uniform [0, 0.25) bf16, "
        "create_bf16_tensor(perf_run=True, perf_positive_only=True)); "
        "'randn' is randn activations with 1/sqrt(K)-normalized randn "
        "weights (realistic model data, as in the tests).",
    )
    p.add_argument(
        "--output-csv",
        type=str,
        default="auto",
        metavar="PATH",
        help="also write the BENCH_CSV rows to this file (rank 0 only), "
        "with the resolved heuristic launch-config columns appended "
        "(blank in fixed-layout modes).  Default 'auto' writes to "
        "benchmark_data/<date>/<date>_<time>_mega_sm90_bf16_<order>.csv "
        "under the SM90 kernel tree (directories created as needed); "
        "pass 'none' to disable.",
    )
    p.add_argument(
        "--cooldown-s",
        type=float,
        default=5.0,
        help="idle the GPUs this many seconds before each timed series so "
        "clocks recover from power capping, mirroring the near-idle "
        "process-startup window the drop's process-per-case sweep gets "
        "before each timed burst.  Pass 0 to disable.",
    )
    return p.parse_args()


def _flops_per_rank(tokens_per_rank: int, topk: int, hidden: int, inter: int):
    """Drop FLOP formula (run_token_sweep_benchmark.compute_gemm_flops_per_rank)."""
    routed = tokens_per_rank * topk
    gateup = 2 * inter
    fc1 = 2 * routed * hidden * gateup
    fc2 = 2 * routed * hidden * inter
    return fc1, fc2, fc1 + fc2


def _tflops(flops: int, time_us: float) -> float:
    return flops / time_us / 1e6 if time_us > 0 else float("nan")


@dataclass
class PointResult:
    status: str  # "pass" | "skip_oom" | "failed"
    e2e_us: list[float]  # cross-rank per-rank mean e2e us (len == world)
    e2e_median_us: list[float]
    compute_us: list[float]
    compute_median_us: list[float]
    error: str = ""


def _balanced_routing(
    num_tokens: int,
    topk: int,
    num_experts: int,
    rank: int,
    world_size: int,
    device,
    seed: int = 1234,
):
    """The drop runner's ``_generate_topk_idx_balanced`` (block-permutation).

    Each source rank is partitioned into padded blocks of ``num_experts``
    consecutive tokens; within a block every top-k column walks a random
    expert permutation at a distinct offset, so a token's K experts are
    pairwise distinct and scatter uniformly across target ranks.  Same
    generation for all ranks from one seed, then each rank takes its slice.
    The routing shape affects kernel time, so the drop algorithm is
    replicated verbatim for CSV comparability.
    """
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    padded = (num_tokens + num_experts - 1) // num_experts * num_experts
    num_blocks = padded // num_experts
    expert_permutations = rng.random((world_size, num_blocks, num_experts)).argsort(
        axis=-1
    )
    topk_offsets = rng.random((world_size, num_blocks, num_experts)).argsort(axis=-1)[
        ..., :topk
    ]
    token_offsets = np.arange(num_experts)[None, None, :, None]
    expert_indices = (token_offsets + topk_offsets[:, :, None, :]) % num_experts
    topk_blocks = np.take_along_axis(
        expert_permutations[..., None], expert_indices, axis=2
    )
    ids = topk_blocks.reshape(world_size, padded, topk)[rank, :num_tokens, :]
    return torch.from_numpy(ids.astype("int64")).to(device)


def _bf16_payload(args, shape, k_dim: int, generator, device, *, weight: bool):
    """One bf16 tensor in the ``--perf-data`` recipe (see module docstring)."""
    import torch

    if args.perf_data == "uniform":
        out = torch.empty(shape, dtype=torch.bfloat16, device=device)
        return out.uniform_(0.0, PERF_UNIFORM_MAX, generator=generator)
    out = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
    return out * (k_dim**-0.5) if weight else out


def _make_point_inputs(args, tokens: int, rank: int, world_size: int, device):
    import torch

    g = torch.Generator(device="cuda").manual_seed(42 + rank)
    hidden_states = _bf16_payload(
        args, (tokens, args.hidden), args.hidden, g, device, weight=False
    )
    topk_ids = _balanced_routing(
        tokens, args.top_k, args.num_experts, rank, world_size, device
    )
    topk_weights = torch.softmax(
        torch.randn(tokens, args.top_k, device=device, generator=g), dim=-1
    )
    return hidden_states, topk_ids, topk_weights.to(torch.float32)


def _make_transformed_weights(args, local_experts: int, rank, device):
    """bf16 pack -> kernel-ready K-major bf16 (fc1, fc2), releasing the source."""
    import torch

    from flashinfer.moe_ep import preprocess_sm90_pull_bf16_mega_weights
    from flashinfer.moe_ep.weights import MoEWeightPack

    g = torch.Generator(device="cuda").manual_seed(13 + rank)
    w13 = _bf16_payload(
        args,
        (local_experts, 2 * args.intermediate, args.hidden),
        args.hidden,
        g,
        device,
        weight=True,
    )
    w2 = _bf16_payload(
        args,
        (local_experts, args.hidden, args.intermediate),
        args.intermediate,
        g,
        device,
        weight=True,
    )
    transformed = preprocess_sm90_pull_bf16_mega_weights(
        MoEWeightPack(w13=w13, w2=w2),
        intermediate_size=args.intermediate,
        hidden_size=args.hidden,
    )
    del w13, w2  # release the bf16 source before the big workspaces come up
    return transformed


def _pingpong_tile_ok(swap_ab: bool, mma_tiler_mnk) -> bool:
    m, n, _ = mma_tiler_mnk
    return (n == 128) if not swap_ab else (m == 128)


def _heuristic_override_knobs(args, tokens: int, pingpong):
    """The bucket's full table row with only the requested knob(s) changed.

    Passed as ``knobs=`` rather than explicit geometry: explicit geometry
    flips the shim into manual mode, which fills every unset knob from the
    drop driver's manual defaults -- and the BF16 config has no
    ``group_hint`` field to forward the bucket's value through.  A knobs dict
    carries the whole row (geometry + token-back + group_hint + tail split),
    so the only difference really is the overridden knob.
    """
    c = _select_heuristic(tokens).config
    swap_ab = c.swap_ab
    mma_tiler_mnk = tuple(c.mma_tiler_mnk)
    epi_mode = args.epi_mode
    if epi_mode != "auto":
        m, n, k = mma_tiler_mnk
        # Epilogue modes differ in warpgroup count AND task-tile size:
        #   basic       1 WG,  per-WG tile (N128 non-swap / M128 swap)
        #   pingpong    2 WGs, per-WG tile each, alternating tiles
        #   cooperative 2 WGs, one doubled tile (N256 / M256) split
        # The tile dim that encodes this is N for non-swap, M for swap.
        per_wg_tile, doubled_tile = 128, 256
        if epi_mode == "cooperative":
            mma_tiler_mnk = (doubled_tile, n, k) if swap_ab else (m, doubled_tile, k)
            pingpong = False
        else:  # basic and pingpong share the per-WG tile size
            mma_tiler_mnk = (per_wg_tile, n, k) if swap_ab else (m, per_wg_tile, k)
            pingpong = epi_mode == "pingpong"
    if args.swap_token_tile is not None and swap_ab:
        m, _n, k = mma_tiler_mnk
        mma_tiler_mnk = (m, args.swap_token_tile, k)
    if pingpong is None:
        pingpong = c.pingpong
    if pingpong and not c.pingpong and not _pingpong_tile_ok(swap_ab, mma_tiler_mnk):
        pingpong = c.pingpong  # bucket tile can't run ping-pong
    return {
        "swap_ab": swap_ab,
        "pingpong": pingpong,
        "mma_tiler_mnk": mma_tiler_mnk,
        "cluster_shape_mnk": tuple(c.cluster_shape_mnk),
        "token_back_mode": c.token_back_mode,
        "group_hint": c.group_hint,
        "tail_split_pairs": c.tail_split_pairs,
    }


def _megakernel_config(args, operand_order: str, tile, tokens=None):
    from flashinfer.moe_ep import Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig

    pingpong = None if args.pingpong == "auto" else args.pingpong == "on"
    knobs = None
    swap_ab = None
    mma_tiler_mnk = None
    cluster_shape_mnk = None
    if operand_order == "heuristic":
        # All geometry knobs None -> the shim resolves the drop's token-bucket
        # heuristic per point (keyed on max tokens per rank).  An override
        # (pingpong / epi-mode / swap token tile) forwards the bucket's whole
        # row through knobs= with only that knob changed.
        if (
            pingpong is not None
            or args.epi_mode != "auto"
            or args.swap_token_tile is not None
        ) and tokens is not None:
            knobs = _heuristic_override_knobs(args, tokens, pingpong)
        pingpong = None
    else:
        swap_ab = operand_order == "swap_ab"
        mma_tiler_mnk = (tile[0], tile[1], TILE_K)
        if args.cga:
            cm, cn = (int(v) for v in args.cga.split(","))
            cluster_shape_mnk = (cm, cn, 1)
    return Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig(
        intermediate_size=args.intermediate,
        top_k=args.top_k,
        knobs=knobs,
        swap_ab=swap_ab,
        pingpong=pingpong,
        mma_tiler_mnk=mma_tiler_mnk,
        cluster_shape_mnk=cluster_shape_mnk,
        load_balance_mode=args.load_balance_mode,
        gate_up_clamp=args.gate_up_clamp,
        enable_in_kernel_fc2_reduce=False,
        # None keeps the table's (or the knobs row's) per-bucket choice.
        token_back_mode=None if args.token_back == "heuristic" else args.token_back,
        active_dispatch_warps=args.active_dispatch_warps,
        fc1_store_offload=args.fc1_store_offload,
        fc1_early_done_publish=args.fc1_early_done_publish,
        fold_producer_warps=args.fold_producer_warps,
        generate_c=args.generate_c,
    )


def _time_calls(call, *, warmup: int, iters: int) -> list[float]:
    """Per-rank CUDA-event timings (us) of ``call``, barrier-aligned per iter.

    Mirrors bench_moe_ep's discipline (barrier + sync fencing each sample) so
    per-rank numbers are comparable with the drop's per-rank profiler means.
    """
    import torch
    import torch.distributed as dist

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    dist.barrier()

    samples: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        dist.barrier()
        torch.cuda.synchronize()
        start.record()
        call()
        stop.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop) * 1e3)  # ms -> us
    return samples


def _cooldown(seconds: float) -> None:
    """Idle the GPUs so clocks recover before the next timed series.

    Drain all work first, then host-sleep with the device idle; the trailing
    barrier re-aligns ranks so no rank starts its timed series against peers
    still sleeping.
    """
    import time

    import torch
    import torch.distributed as dist

    if seconds <= 0:
        return
    torch.cuda.synchronize()
    dist.barrier()
    time.sleep(seconds)
    dist.barrier()


def _is_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "oom" in msg or "nvshmem_malloc" in msg


def _run_point(args, operand_order: str, tile, tokens: int) -> PointResult:
    """One (layout, tokens) point: build layer, time e2e + compute.

    Collective status agreement after the fallible phase keeps ranks in
    lockstep when one OOMs (best-effort: a failure inside a symmetric-heap
    collective typically raises on all ranks together).
    """
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        MoEEpTensors,
    )
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())
    local_experts = args.num_experts // world_size

    layer = None
    bench_backend = None
    bench_workspace = None
    result: PointResult | None = None
    error = ""
    try:
        kcfg = _megakernel_config(args, operand_order, tile, tokens=tokens)
        transformed = _make_transformed_weights(args, local_experts, rank, device)
        hidden_states, topk_ids, topk_weights = _make_point_inputs(
            args, tokens, rank, world_size, device
        )
        fleet_params = FleetParams(
            num_experts=args.num_experts,
            max_tokens_per_rank=tokens,
            token_hidden_size=args.hidden,
        )
        bootstrap = BootstrapConfig(
            world_size=world_size, rank=rank, auto_bootstrap=False
        )
        # Weights are preprocessed once above and shared by both series
        # (transformed_weights path: the layer never touches the bf16 pack).
        layer = MoEEpLayer(
            bootstrap=bootstrap,
            fleet_params=fleet_params,
            weights=None,
            backend=MegaConfig(
                megakernel=kcfg,
                quantize_input=True,
                preprocess_weights=False,
                transformed_weights=transformed,
            ),
        )
        t = MoEEpTensors(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )

        # --- series 1: FI e2e (validate + stage + kernel + output copy) ---
        _cooldown(args.cooldown_s)
        e2e = _time_calls(
            lambda: layer.forward(t), warmup=args.warmup, iters=args.iters
        )

        # --- series 2: compute-only via the documented backend plugin API.
        # prepare_workspace hits the process pool with the same key as the
        # layer's, so this shares the layer's symm buffer AND compiled kernel
        # (no second compile / allocation). Stage once, then time bare
        # compute(output=None) launches (zero-copy output) — the closest FI
        # analogue of the drop's mega+topk timed region.  The staged bf16
        # payload is already in the --perf-data recipe (no post-stage
        # overwrite needed, unlike the FP8 bench's byte recipes).
        bench_backend = create_mega_kernel(kcfg)
        bench_backend.bind_ep_bootstrap(bootstrap)
        bench_workspace = bench_backend.prepare_workspace(bootstrap, fleet_params)
        bench_backend.stage_inputs(t, bench_workspace, quantize_input=True)
        _cooldown(args.cooldown_s)
        compute = _time_calls(
            lambda: bench_backend.compute(bench_workspace, transformed, output=None),
            warmup=args.warmup,
            iters=args.iters,
        )
        torch.cuda.synchronize()

        my_stats = (
            "pass",
            fmean(e2e),
            median(e2e),
            fmean(compute),
            median(compute),
            "",
        )
    except Exception as exc:  # noqa: BLE001 - sweep must survive one bad point
        status = "skip_oom" if _is_oom(exc) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        my_stats = (
            status,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            error,
        )
    finally:
        # Free THIS point's session before the next allocation (the 32k-token
        # workspace needs the symmetric heap to itself). Backend release first
        # (drops the pool refcount), then the layer's (last release frees).
        if bench_backend is not None and bench_workspace is not None:
            with contextlib.suppress(Exception):
                bench_backend.destroy(bench_workspace)
        if layer is not None:
            with contextlib.suppress(Exception):
                layer.destroy()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Collective agreement: gather every rank's stats; any non-pass rank turns
    # the whole point into a SKIP row so the sweep stays in lockstep.
    all_stats: list = [None] * world_size
    dist.all_gather_object(all_stats, my_stats)
    dist.barrier()

    statuses = [s[0] for s in all_stats]
    if all(s == "pass" for s in statuses):
        result = PointResult(
            status="pass",
            e2e_us=[s[1] for s in all_stats],
            e2e_median_us=[s[2] for s in all_stats],
            compute_us=[s[3] for s in all_stats],
            compute_median_us=[s[4] for s in all_stats],
        )
    else:
        worst = "skip_oom" if "skip_oom" in statuses else "failed"
        errors = "; ".join(f"rank{i}:{s[5]}" for i, s in enumerate(all_stats) if s[5])
        result = PointResult(
            status=worst,
            e2e_us=[],
            e2e_median_us=[],
            compute_us=[],
            compute_median_us=[],
            error=errors,
        )
    return result


def _ref_csv_name(args, operand_order: str, tile) -> str:
    """The drop sweep CSV stem (run_token_sweep_benchmark.BenchmarkCase.stem)
    for a fixed layout, without its ``<date>_`` prefix."""
    if operand_order == "heuristic":
        # Per-point geometry follows the token bucket; no single drop CSV.
        return "heuristic(no-single-ref)"
    order_tag = "swapab" if operand_order == "swap_ab" else "nonswapab"
    schedule_tag = "pingpong" if args.pingpong == "on" else "legacy"
    cm, cn = (int(v) for v in args.cga.split(",")) if args.cga else (1, 1)
    return (
        f"multirank_{order_tag}_{schedule_tag}_CGA{cm}x{cn}_"
        f"TileM{tile[0]}_TileN{tile[1]}.csv"
    )


def _emit_row(
    args,
    *,
    operand_order: str,
    tile,
    tokens: int,
    world_size: int,
    result: PointResult,
    header_done: bool,
    csv_file=None,
) -> None:
    fc1, fc2, total = _flops_per_rank(
        tokens, args.top_k, args.hidden, args.intermediate
    )
    ref_csv = _ref_csv_name(args, operand_order, tile)
    if not header_done:
        print(CSV_HEADER, flush=True)
        if csv_file is not None:
            csv_file.write(f"{CSV_FIELDS},{HEUR_CSV_FIELDS}\n")

    prefix = (
        f"{KERNEL_NAME},{operand_order},"
        f"{tile[0]},{tile[1]},{TILE_K},"
        f"{tokens},{args.top_k},{world_size},{args.num_experts},"
        f"{args.num_experts // world_size},{args.hidden},{args.intermediate},"
        f"{2 * args.intermediate},{args.warmup},{args.iters}"
    )
    if result.status != "pass":
        row = (
            f"{prefix},{result.status},"
            + ",".join(["nan"] * 8)
            + f",{fc1},{fc2},{total},nan,nan,nan,{ref_csv}"
        )
    else:
        e2e_min, e2e_max, e2e_mean = (
            min(result.e2e_us),
            max(result.e2e_us),
            fmean(result.e2e_us),
        )
        c_min, c_max, c_mean = (
            min(result.compute_us),
            max(result.compute_us),
            fmean(result.compute_us),
        )
        e2e_med = fmean(result.e2e_median_us)
        c_med = fmean(result.compute_median_us)
        # Critical-path conventions: TFLOPS over the SLOWEST rank (the drop's
        # critical_tflops_per_rank = total_flops / max_mega_us), tok/s over
        # the slowest rank's e2e.
        tflops_c = _tflops(total, c_max)
        tflops_e2e = _tflops(total, e2e_max)
        tok_s = tokens * world_size / (e2e_max * 1e-6)
        row = (
            f"{prefix},pass,"
            f"{e2e_min:.2f},{e2e_max:.2f},{e2e_mean:.2f},{e2e_med:.2f},"
            f"{c_min:.2f},{c_max:.2f},{c_mean:.2f},{c_med:.2f},"
            f"{fc1},{fc2},{total},{tflops_c:.2f},{tflops_e2e:.2f},"
            f"{tok_s:.1f},{ref_csv}"
        )

    print(f"BENCH_CSV,{row}", flush=True)
    if result.status != "pass" and result.error:
        print(f"# SKIP detail: {result.error}", flush=True)
    if csv_file is not None:
        heur = _heuristic_cols(operand_order, tokens)
        csv_file.write(row + "," + ",".join(heur) + "\n")
        csv_file.flush()


def main() -> int:
    args = _parse_args()

    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        bootstrap_moe_ep_runtime,
        ensure_moe_ep_cuda_device,
        finalize_moe_ep_runtime,
    )
    from flashinfer.moe_ep.core.runtime import sm90_pull_bf16_runtime_requirements

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)

    if args.num_experts % world_size != 0:
        raise SystemExit(
            f"--num-experts ({args.num_experts}) must be divisible by the "
            f"torchrun world size ({world_size})"
        )
    if world_size != 4 and rank == 0:
        print(
            f"# note: world_size={world_size}; the drop's P03 sweep is "
            "EP4 — numbers are only directly comparable at 4 ranks.",
            flush=True,
        )

    tokens_list = [int(t) for t in args.tokens.split(",") if t]
    orders = (
        ("non_swap_ab", "swap_ab")
        if args.operand_order == "both"
        else (args.operand_order,)
    )
    tile_override = None
    if args.mma_tiler is not None:
        m, n = (int(v) for v in args.mma_tiler.split(","))
        tile_override = (m, n)

    # One NVSHMEM bootstrap for the whole sweep (layers run with
    # auto_bootstrap=False against this shared runtime).
    bootstrap = BootstrapConfig(world_size=world_size, rank=rank)
    ensure_moe_ep_cuda_device(bootstrap)
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, sm90_pull_bf16_runtime_requirements(bootstrap)
    )

    header_done = False
    csv_file = None
    if rank == 0 and args.output_csv and args.output_csv.lower() != "none":
        csv_path = args.output_csv
        if csv_path == "auto":
            import datetime as _dt

            now = _dt.datetime.now()
            csv_path = os.path.join(
                _REPO_ROOT,
                "flashinfer",
                "moe_ep",
                "kernel_src",
                "sm90",
                "pull_style_cutedsl_megakernel",
                "benchmark_data",
                now.strftime("%Y%m%d"),
                f"{now.strftime('%Y%m%d_%H%M%S')}_mega_sm90_bf16_"
                f"{args.operand_order}.csv",
            )
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        # Closed in the ``finally`` below (the handle outlives this block).
        csv_file = open(csv_path, "w")  # noqa: SIM115
        print(f"# output_csv: {csv_path}", flush=True)
    try:
        for operand_order in orders:
            if operand_order == "heuristic":
                tile = ("auto", "auto")
            else:
                tile = tile_override or DEFAULT_TILE[operand_order]
            for tokens in tokens_list:
                if rank == 0:
                    print(
                        f"# [sweep] bf16 {operand_order} "
                        f"TileM{tile[0]}N{tile[1]} tokens_per_rank={tokens}",
                        flush=True,
                    )
                result = _run_point(args, operand_order, tile, tokens)
                if rank == 0:
                    _emit_row(
                        args,
                        operand_order=operand_order,
                        tile=tile,
                        tokens=tokens,
                        world_size=world_size,
                        result=result,
                        header_done=header_done,
                        csv_file=csv_file,
                    )
                    header_done = True
    finally:
        if csv_file is not None:
            csv_file.close()
        finalize_moe_ep_runtime(runtime)
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
