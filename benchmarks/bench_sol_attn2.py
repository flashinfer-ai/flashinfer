# SPDX-License-Identifier: Apache-2.0
"""Sparse4 microbenchmark for one local shard or eight Ulysses ranks.

See docs/api/diffusion_ops.rst for the reference revision and timing scope.
Run with torchrun for the eight-rank benchmark. Set SINKS_JSON or pass --no-sinks.
"""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean, median

import torch
import torch.distributed as dist

from flashinfer.diffusion_ops import sol_attn2


# Same eight token counts as the MAGI-2 latency tables in FlashInfer #11630.
MAGI_LENGTHS = (25296, 46968, 93800, 183976, 227256, 364320, 544664, 678120)


def _exact(label, x, y):
    if x.dtype != y.dtype or x.shape != y.shape:
        raise AssertionError(f"{label}: incompatible shape or dtype")
    if x.is_floating_point() and not torch.isfinite(x).all():
        raise AssertionError(f"{label}: nonfinite result")
    if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
        changed = (x.view(torch.uint8) != y.view(torch.uint8)).sum().item()
        raise AssertionError(
            f"{label}: {changed} bytes differ, zero tolerance required"
        )


def _exchange(qkv, direct):
    rows = len(qkv[0])
    if direct:
        from flashinfer.experimental.sol_attn2.cute_kernels import pack_qkv

        send = pack_qkv(*qkv)
    else:
        views = [
            x.view(rows, 8, h, 128).transpose(0, 1)
            for x, h in zip(qkv, (8, 1, 1), strict=True)
        ]
        send = torch.cat([x.flatten(0, 1) for x in views], dim=1)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, [rows] * 8, [rows] * 8)
    return recv.split((8, 1, 1), dim=1)


def _restore(out, direct=False):
    rows = len(out) // 8
    recv = torch.empty_like(out)
    dist.all_to_all_single(recv, out, [rows] * 8, [rows] * 8)
    if direct:
        from flashinfer.experimental.sol_attn2.cute_kernels import restore_output

        return restore_output(recv)
    return recv.view(8, rows, 8, 128).transpose(0, 1).reshape(rows, 64, 128)


def _provider(qkv, args, save):
    import sol_attn2 as upstream

    q, k, v = (x[: args.tokens] for x in qkv)
    if args.prefix:
        q, k, v = (x.roll(args.prefix, 0) for x in (q, k, v))
    return upstream.attention(
        q.contiguous()[None],
        k.repeat_interleave(8, dim=1)[None],
        v.repeat_interleave(8, dim=1)[None],
        beta=args.beta,
        prefix=args.prefix,
        return_state=save,
    )


def _reference(qkv, args, native_sinks):
    if native_sinks is None:
        out = _provider(qkv, args, False)[0]
        if args.prefix:
            out = out.roll(-args.prefix, 0)
        return torch.nn.functional.pad(out, (0, 0, 0, 0, 0, args.padded - args.tokens))
    output, state = _provider(qkv, args, True)
    out = output[0]
    log_mass = state.denominator.log().add_(state.basis, alpha=math.log(2))
    if args.prefix:
        out = out.roll(-args.prefix, 0)
        log_mass = log_mass.roll(-args.prefix, 1)
    weights = torch.sigmoid(log_mass.T - native_sinks)
    result = out.new_empty(args.padded, 8, 128)
    from flashinfer.experimental.sol_attn2.cute_kernels import scale_output

    scale_output(out, weights, result)
    result[args.tokens :].zero_()
    return result


def _forward(qkv, args, sinks, state=False):
    return sol_attn2(
        *(x[: args.tokens] for x in qkv),
        prefix=args.prefix,
        beta=args.beta,
        sinks=sinks,
        padded_tokens=args.padded,
        return_state=state,
        fp4_format=args.fp4_format,
    )


def _check_routing(inputs, args):
    a, b = inputs
    if args.world == 8:
        a, b = _exchange(a, False), _exchange(b, True)
    for name, x, y in zip("QKV", a, b, strict=True):
        _exact(name, x, y)

    # Check the pre-sink output independently, without any logit conversion.
    raw, expected = _provider(a, args, True)
    out, state = _forward(b, args, None, state=True)
    _exact("pre-sink", raw[0].roll(-args.prefix, 0), out[: args.tokens])
    if out[args.tokens :].count_nonzero():
        raise AssertionError("nonzero pre-sink padding")
    _exact("routing", expected.words, state.words)
    _exact("basis", expected.basis, state.basis)
    _exact("denominator", expected.denominator * (32 / 9), state.denominator)

    # Discard unused high bits of the last route word for each query tile.
    nb = (args.tokens + 63) // 64
    table = torch.tensor([i.bit_count() for i in range(256)], device=out.device)
    words = state.words.view(torch.int32).clone()
    if nb % 32:
        words[..., -1].bitwise_and_((1 << (nb % 32)) - 1)
    selected = table[words.view(torch.uint8).long()].sum().item()
    possible = words.size(0) * words.size(1) * nb
    if (
        args.tokens in (*MAGI_LENGTHS, 227250)
        and args.prefix == 450
        and args.beta == 0.85
        and not 0 < selected < possible
    ):
        raise AssertionError(
            "Expected a nondegenerate Sparse4 route for the target shape"
        )
    return [selected, possible]


def _capture(fn):
    for _ in range(3):
        eager = fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()

    def replay():
        graph.replay()
        return result

    _exact("graph warmup", eager, replay())
    return eager, replay


def _gather(value, world):
    if world == 1:
        return [value]
    results = [None] * world
    dist.all_gather_object(results, value)
    return results


def _time(replays, eager, args):
    # Discard five pairs in each order. Reduce each sample across ranks
    # before the median, avoiding host synchronization in the timed loop.
    orders = ["AB", "BA"] if "A" in replays else ["B"]
    samples = {}
    for order in orders:
        events = [
            torch.cuda.Event(enable_timing=True)
            for _ in range(len(order) * args.iters + 1)
        ]
        for event in events:
            event.record()
        if args.world > 1:
            dist.barrier()
        for key in order * 5:
            replays[key]()
        events[0].record()
        outputs = {}
        for i, key in enumerate(order * args.iters):
            outputs[key] = replays[key]()
            events[i + 1].record()
        events[-1].synchronize()
        for key in order:
            _exact("graph replay " + key, eager[key], outputs[key])
        times = [
            a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)
        ]
        maxima = [max(t) for t in zip(*_gather(times, args.world), strict=True)]
        samples[order] = {k: maxima[i :: len(order)] for i, k in enumerate(order)}
    return samples


@torch.no_grad()
def _run(args, rank):
    compare = args.compare_upstream or args.compare_e2m1_port
    if compare:
        from sol_attn2.sm103.api import DEPLOY_SHA, TRAIN_SHA

        if (
            DEPLOY_SHA
            != "11debfe2e41d675deac11d324fd3f551bdad673115941a92863e2e5278e12e63"
        ):
            raise ValueError("Use the pinned Sana b7eae64b deployment kernel")
        if (
            TRAIN_SHA
            != "83e5ff64cad636976764f273e9188945a6c7e06d63d8cb07d0ba24a125f61537"
        ):
            raise ValueError("Use the pinned Sana b7eae64b saved-state kernel")

    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    rng.set_offset(rank * (1 << 40))
    rows = args.padded // args.world
    sizes = (8 * args.world, args.world, args.world)
    options = dict(generator=rng, device="cuda", dtype=torch.bfloat16)
    if args.packed:
        ref = torch.randn(rows, 10, 128, **options)
        inputs = [x.split(sizes, dim=1) for x in (ref, ref.clone())]
    else:
        qkv = tuple(torch.randn(rows, h, 128, **options) for h in sizes)
        inputs = [qkv, tuple(x.clone() for x in qkv)]

    sinks = None
    if args.logits is not None:
        sinks = torch.tensor(
            args.logits[8 * rank : 8 * rank + 8], dtype=torch.float32, device="cuda"
        )
    functions = {}
    routes = None
    if compare:
        routes = _gather(_check_routing(inputs, args), args.world)
        # Convert model logits to the upstream probability grid outside timing.
        native = None if sinks is None else sinks + math.log(9 / 32)

        def baseline():
            x = _exchange(inputs[0], False) if args.world > 1 else inputs[0]
            out = _reference(x, args, native)
            return _restore(out) if args.world > 1 else out

        functions["A"] = baseline

    def candidate():
        x = _exchange(inputs[1], True) if args.world > 1 else inputs[1]
        out = _forward(x, args, sinks)
        return _restore(out, direct=True) if args.world > 1 else out

    functions["B"] = candidate
    eager, replays = {}, {}
    for key, fn in functions.items():
        eager[key], replays[key] = _capture(fn)
    valid = max(0, min(rows, args.tokens - rank * rows))
    if eager["B"][valid:].count_nonzero():
        raise AssertionError("nonzero output padding")
    if compare:
        _exact("final", eager["A"], eager["B"])
    samples = _time(replays, eager, args)
    if rank == 0:
        ms = {
            k: math.prod(median(s[k]) for s in samples.values()) ** (1 / len(samples))
            for k in functions
        }
        result = dict(
            gpu=torch.cuda.get_device_name(),
            world=args.world,
            tokens=args.tokens,
            prefix=args.prefix,
            beta=args.beta,
            seed=args.seed,
            padded=args.padded,
            fp4_format=args.fp4_format,
            sinks=sinks is not None,
            execution="cuda_graph",
            rank_max_ms=samples,
            ms=ms,
            dense_equivalent_tflops_per_gpu=4
            * args.tokens**2
            * 8
            * 128
            / (ms["B"] * 1e9),
        )
        if compare:
            result.update(
                reference="upstream" if args.compare_upstream else "matched_port",
                zero_tolerance=True,
                selected_and_total_k64_by_rank=routes,
                speedup=ms["A"] / ms["B"],
            )
        print("SPARSE4 " + json.dumps(result, allow_nan=False), flush=True)
        return ms
    return None


def _summary(times):
    if len(times) != len(MAGI_LENGTHS):
        raise ValueError("Incomplete eight-length sweep")
    gm = {key: geometric_mean(t[key] for t in times) for key in times[0]}
    result = {"lengths": MAGI_LENGTHS, "geomean_ms": gm}
    if "A" in gm:
        ratios = [t["A"] / t["B"] for t in times]
        result.update(
            geomean_speedup=geometric_mean(ratios),
            wins=sum(x > 1 for x in ratios),
            at_least_2x=sum(x >= 2 for x in ratios),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--tokens", type=int, default=227250)
    sizes.add_argument(
        "--sweep",
        action="store_true",
        help="Benchmark all eight MAGI-2 token counts and report geometric means",
    )
    parser.add_argument("--prefix", type=int, default=450)
    parser.add_argument("--beta", type=float, default=0.85)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--fp4-format", choices=("int4", "e2m1"), default="int4")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--compare-upstream", action="store_true")
    compare.add_argument("--compare-e2m1-port", action="store_true")
    sink = parser.add_mutually_exclusive_group()
    sink.add_argument("--no-sinks", action="store_true")
    sink.add_argument(
        "--sinks-json", type=Path, help="64 model logits (default: $SINKS_JSON)"
    )
    args = parser.parse_args()
    # Slurm may set WORLD_SIZE for the parent tasks before torchrun starts.
    distributed = "TORCHELASTIC_RUN_ID" in os.environ
    args.world = int(os.environ["WORLD_SIZE"]) if distributed else 1
    if args.world not in (1, 8) or (args.packed and args.world > 1):
        parser.error("Use one GPU or eight ranks, --packed is single-GPU only")
    lengths = MAGI_LENGTHS if args.sweep else (args.tokens,)
    if min(min(lengths), args.iters) < 1 or not 0 <= args.prefix < min(lengths):
        parser.error("tokens and iters must be positive and 0 <= prefix < tokens")
    if not abs(args.beta) <= 1e10:
        parser.error("invalid beta")
    if args.compare_upstream and args.fp4_format != "int4":
        parser.error("Upstream requires the SM103 INT4 implementation")
    if args.compare_e2m1_port and args.fp4_format != "e2m1":
        parser.error("A matched SM107 port requires e2m1")
    args.logits = None
    if not args.no_sinks:
        path = args.sinks_json or os.getenv("SINKS_JSON")
        if not path:
            parser.error("Set SINKS_JSON, pass --sinks-json PATH, or use --no-sinks")
        try:
            logits = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read sink logits: {exc}")
        if (
            not isinstance(logits, list)
            or len(logits) != 64
            or not all(
                type(x) in (int, float) and abs(x) <= torch.finfo(torch.float32).max
                for x in logits
            )
        ):
            parser.error("Expected 64 finite FP32 sink logits")
        args.logits = logits
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]) if distributed else 0)
    if args.world > 1:
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
        )
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            rank = dist.get_rank() if args.world > 1 else 0
            times = []
            for tokens in lengths:
                args.tokens = tokens
                args.padded = (tokens + 7) // 8 * 8
                ms = _run(args, rank)
                if ms is not None:
                    times.append(ms)
            if args.sweep and rank == 0:
                print(
                    "SPARSE4_GM " + json.dumps(_summary(times), allow_nan=False),
                    flush=True,
                )
    finally:
        if args.world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
