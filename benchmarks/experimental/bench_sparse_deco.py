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

"""Time eager, noncausal attention on prepared operands without CUDA graphs."""

import argparse
import statistics
from functools import partial

import torch

from flashinfer.testing import bench_gpu_time


def measure(cases, args):
    # Compile every variant up front. Keep the GPU busy before timing
    # short kernels, then rotate the order between measurement rounds.
    for name, fn in cases.items():
        result = fn()
        out = result[0] if isinstance(result, tuple) else result
        if not out.isfinite().all() or (
            isinstance(result, tuple)
            and name != "FA4"
            and name != "FA3"
            and not result[1].isfinite().all()
        ):
            raise RuntimeError(f"nonfinite output from {name}")
    warmup = next(iter(cases.values()))
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    while True:
        warmup()
        end.record()
        end.synchronize()
        if start.elapsed_time(end) >= 1000:
            break

    results = {name: [] for name in cases}
    names = list(cases)
    for r in range(args.rounds):
        idx = len(names) * r // args.rounds
        for name in names[idx:] + names[:idx]:
            times = bench_gpu_time(
                cases[name],
                dry_run_iters=args.warmup,
                repeat_iters=args.repeats,
                cold_l2_cache=False,
                enable_cupti=False,
                use_cuda_graph=False,
            )
            results[name].append(statistics.median(times))
    return {name: statistics.median(values) for name, values in results.items()}


def flash_baselines(q, k, v, cases):
    from flash_attn.cute import flash_attn_func

    if torch.cuda.get_device_capability()[0] == 9:
        from sgl_kernel.flash_attn import flash_attn_varlen_func

        b, s = q.shape[:2]
        cu = torch.arange(b + 1, dtype=torch.int32, device=q.device) * s
        cases["FA3"] = lambda: flash_attn_varlen_func(
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            cu,
            cu,
            s,
            s,
            causal=False,
            ver=3,
        )
    cases["FA4"] = lambda: flash_attn_func(q, k, v, causal=False)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # One head from a MAGI-2 Base video with 63 latent frames of 45 x 80.
    # Only complete 128-token video tiles enter BSA.
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=(63 * 45 * 80 // 128) * 128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3, help="Rotated timing rounds")
    parser.add_argument("--seed", type=int, default=42, help="QKV and mask seed")
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument(
        "--flash", action="store_true", help="Include FA4 and, on SM90, FA3"
    )
    parser.add_argument(
        "--switches", action="store_true", help="Also time each approximation"
    )
    parser.add_argument(
        "--check-linear",
        action="store_true",
        help="Fail if the default attention core is below ideal speedup at 75–90%%",
    )
    args = parser.parse_args()
    b, s, h = args.batch_size, args.seq_len, args.heads
    if s % 128 or min(b, s, h, args.warmup, args.repeats, args.rounds) <= 0:
        parser.error(
            "expected a multiple of 128 tokens and positive dimensions and iteration counts"
        )
    n = s // 128
    keeps = {pct: max(1, (n * (100 - pct) + 50) // 100) for pct in (75, 80, 85, 90, 95)}
    if args.check_linear and len(set(keeps.values())) != len(keeps):
        parser.error("sequence is too short to distinguish all sparsity levels")
    torch.manual_seed(args.seed)
    q, k, v = torch.randn(3, b, s, h, 128, device="cuda", dtype=torch.bfloat16)
    print(torch.cuda.get_device_name(), torch.__version__, q.shape, "seed", args.seed)
    print(
        "Eager attention only. Preparation, mask selection and graph replay excluded."
    )
    cases = {}
    if args.flash:
        flash_baselines(q, k, v, cases)
    if torch.cuda.get_device_capability() == (9, 0):
        if args.check_linear:
            parser.error("SM90 has no sparse DeCo path")
        if not cases:
            parser.error("use --flash on SM90")
        for name, ms in measure(cases, args).items():
            print(f"{name:28s} {ms:.6f} ms")
        return

    from flashinfer.deco import (
        deco_attention_prepare,
        deco_attention_run,
        deco_attention_workspace_size,
    )
    from flashinfer.experimental.deco_bsa import _attention_into, prepare

    size = deco_attention_workspace_size(b, s, h, q.device, "fp8")
    # Prepare once. Dense and sparse consume the very same quantized tensors.
    # The optional raw-V comparison needs its own V representation.
    workspace = torch.empty(size, device=q.device, dtype=torch.uint8)
    operands = deco_attention_prepare(q, k, v, workspace, "fp8")
    buffers = operands.operands.buffers
    out = torch.empty_like(q)
    lse = torch.empty((b, h, s), device=q.device, dtype=torch.float32)
    # All cases run sequentially on the same stream.
    cases["dense"] = partial(deco_attention_run, operands, out)
    attention = partial(_attention_into, out=out, lse=lse)
    if args.switches:
        raw = prepare(q, k, v, torch.empty_like(workspace), True)
    # Nested random masks, sorted into key order. Index construction is untimed.
    priorities = torch.rand(b, h, n, n, device=q.device)
    for pct, keep in keeps.items():
        ids = priorities.topk(keep).indices.sort().values.int()

        cases[f"sparse {pct}%"] = partial(attention, buffers, ids, False, False)
        if args.switches:
            cases[f"{pct}% mass skip"] = partial(attention, buffers, ids, True, False)
            cases[f"{pct}% raw V"] = partial(attention, raw, ids, False, True)
            cases[f"{pct}% both"] = partial(attention, raw, ids, True, True)

    times = measure(cases, args)
    for name, ms in times.items():
        print(f"{name:28s} {ms:.6f} ms")
    misses = []
    for pct, keep in keeps.items():
        speedup = times["dense"] / times[f"sparse {pct}%"]
        goal = 100 / (100 - pct)
        if pct != 95 and speedup < goal:
            misses.append(f"{pct}%")
        print(
            f"  {pct}% keep={keep}/{n} (actual {100 * (1 - keep / n):.3f}%), {speedup:.3f}x attention, "
            + (f"target {goal:.3f}x" if pct != 95 else "diagnostic only")
        )
    if args.check_linear and misses:
        parser.error("attention speedup below target at " + ", ".join(misses))


if __name__ == "__main__":
    main()
