"""Compare batch-invariant W4A16 and BF16 forwards through ``MoELayer`` on the same MXFP4 checkpoint.
Both layers use precomputed random top-k routing. The timed region includes the permutation, expert GEMMs,
activation and combine. Checkpoint preparation and the bitwise output check run before timing.
The default is the Kimi-K3 expert shape (H 3584, I 3072, top-16, SiTU 4 / 25).

Each forward is captured in a CUDA graph and timed by ``bench_gpu_time(enable_cupti=True, use_cuda_graph=True,
cold_l2_cache=True)``. With ``cupti-python>=13``, L2 is flushed before each replay and timing spans the first
kernel's start to the last kernel's end. The CUDA event fallback does not flush L2 for these captured inputs.
Both backends are compiled and run once before any timing, then timed in ABBA blocks (bf16,
w4a16, w4a16, bf16; ``--repeat`` replays each), so a clock or temperature drift during a shape lands on both backends; the
figure is the median of a backend's replays over its two blocks. ``--raw`` writes every replay with its block position.

    python benchmarks/bench_batch_invariant_w4a16_moe.py --experts 112 56 --tokens 1 4 16 64 256 1024 2048 4096
"""

import argparse
import contextlib
import functools
import json
import statistics
import sys
from pathlib import Path

if not __package__:
    for checkout in Path(__file__).resolve().parents:
        if (checkout / "flashinfer/fused_moe/__init__.py").is_file():
            sys.path.insert(0, str(checkout))
            break

import torch

import flashinfer.fused_moe as moe
from flashinfer.fused_moe.batch_invariant.reference_w4a16 import decode_mxfp4
from flashinfer.testing import bench_gpu_time

ABBA = ("bf16", "w4a16", "w4a16", "bf16")


def _prepare(E, H, I, k, max_tokens, g):
    activation = moe.SiTU(gate_scale=4.0, linear_scale=25.0)

    def layer(backend, quant):
        return moe.MoELayer(
            moe.MoEConfig(
                routing=moe.RoutingConfig(num_experts=E, top_k=k),
                quant=quant,
                experts=moe.ExpertConfig(intermediate_size=I, hidden_size=H),
                activation=activation,
                backend=moe.BackendOptions((backend,)),
                execution=moe.ExecutionConfig(tune_max_num_tokens=max_tokens),
            )
        )

    bf16 = moe.BatchInvariantBf16Config()
    w4a16 = moe.BatchInvariantW4A16Config()
    layers = {
        "bf16": layer(bf16, moe.QuantConfig()),
        "w4a16": layer(w4a16, moe.QuantConfig(weight=moe.QuantFormat.MXFP4)),
    }

    def checkpoint(n, width):
        return (
            torch.randint(
                256, (E, n, width // 2), generator=g, dtype=torch.uint8
            ).cuda(),
            torch.randint(
                118, 130, (E, n, width // 32), generator=g, dtype=torch.uint8
            ).cuda(),
        )

    c1, s1 = checkpoint(2 * I, H)
    c2, s2 = checkpoint(H, I)
    weights = moe.MoEWeightPack({})
    weights.prepare_for(
        "batch_invariant_bf16",
        bf16.prepare_weights(
            decode_mxfp4(c1, s1), decode_mxfp4(c2, s2), activation=activation
        ),
    )
    weights.prepare_for(
        "batch_invariant_w4a16",
        w4a16.prepare_quantized_weights(c1, s1, c2, s2, activation=activation),
    )
    return layers, weights


def bench(E, H, I, k, tokens, repeat, raw=None):
    g = torch.Generator().manual_seed(0)
    layers, weights = _prepare(E, H, I, k, max(tokens), g)
    for T in tokens:
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
        ids = ids.to(torch.int32).cuda()
        sc = torch.rand(T, k, generator=g).cuda()
        sc = (sc / sc.sum(-1, keepdim=True)).float()
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        # Keep the FP32 routing weights at full precision in both paths.
        inputs = moe.MoEActivationPack(
            x,
            None,
            topk_ids=ids,
            topk_weights=sc,
            routing_input_mode=moe.RoutingInputMode.UnpackedPrecomputed,
        )
        reference = layers["bf16"](inputs, weights)
        actual = layers["w4a16"](inputs, weights)
        if not torch.isfinite(reference).all() or not torch.equal(
            actual.view(torch.uint8), reference.view(torch.uint8)
        ):
            raise RuntimeError(f"W4A16/BF16 bitwise check failed for E={E}, T={T}")
        del reference, actual
        torch.cuda.synchronize()
        samples = {name: [] for name in layers}
        for pos, name in enumerate(ABBA):
            times = bench_gpu_time(
                functools.partial(layers[name], inputs, weights),
                enable_cupti=True,
                use_cuda_graph=True,
                cold_l2_cache=True,
                repeat_iters=repeat,
                dry_run_iters=3,
            )
            samples[name] += times
            if raw is not None:
                rec = dict(experts=E, tokens=T, block=pos, backend=name, ms=times)
                raw.write(json.dumps(rec) + "\n")
        ms = {name: statistics.median(t) for name, t in samples.items()}
        print(
            f"{E:>7} {T:>6} {ms['bf16']:>12.4f} {ms['w4a16']:>12.4f} "
            f"{ms['bf16'] / ms['w4a16']:>8.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experts", type=int, nargs="+", default=[112, 56])
    p.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024, 2048, 4096]
    )
    p.add_argument("--hidden", type=int, default=3584)
    p.add_argument("--intermediate", type=int, default=3072)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--repeat", type=int, default=30, help="replays per ABBA block")
    p.add_argument("--raw", help="write every replay's time (JSON lines) to this file")
    a = p.parse_args()
    if min(a.tokens) < 1:
        p.error(f"--tokens {a.tokens} must all be positive")
    if a.repeat < 1:
        p.error(
            f"--repeat {a.repeat} must be positive (the median of each block's replays)"
        )
    if not all(1 <= a.top_k <= E for E in a.experts):
        p.error(
            f"--top-k {a.top_k} must be in [1, E] for every --experts value {a.experts}"
        )
    print(torch.cuda.get_device_name())
    print(
        f"{'experts':>7} {'tokens':>6} {'bf16 bi ms':>12} {'w4a16 bi ms':>12} {'speedup':>8}"
    )
    with open(a.raw, "w") if a.raw else contextlib.nullcontext() as raw:
        for E in a.experts:
            bench(E, a.hidden, a.intermediate, a.top_k, a.tokens, a.repeat, raw)


if __name__ == "__main__":
    main()
