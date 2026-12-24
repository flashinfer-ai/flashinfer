"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Compare GDN MTP state traffic strategies on fixed, warm buffers.

python benchmarks/bench_gdn_mtp_replay.py --batch 1 4 16 --tokens 3 8
python benchmarks/bench_gdn_mtp_replay.py --batch 1 --layers 30 --tokens 8

Each graph includes verification and commit (including device bounds checks).
The synthetic Triton scatter reference writes every state and gets slot selection
for free. It does not time the CuTe backend. Independent layer buffers model the
working set, not a model forward. All timings are microseconds per layer.
"""

import argparse
import json
import statistics

import torch
import triton
import triton.language as tl

from flashinfer.gdn_kernels import gdn_decode_mtp_replay as mtp
from flashinfer.testing import bench_gpu_time


@triton.jit
def _scatter(S, Q, K, V, G, Beta, O, Dest, M: tl.constexpr):
    b, h = tl.program_id(2).to(tl.int64), tl.program_id(1)
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)
    sub = row[:, None] * 128 + col[None, :]
    state = tl.load(S + (b * 32 + h) * 16384 + sub)
    for i in tl.static_range(M):
        pos = (b * M + i) * 32 + h
        key = tl.load(K + (pos // 2) * 128 + col).to(tl.float32)
        query = tl.load(Q + (pos // 2) * 128 + col).to(tl.float32)
        gate = tl.load(G + pos)
        pred = tl.sum((state * gate) * key[None, :], 1)
        z = (tl.load(V + pos * 128 + row).to(tl.float32) - pred) * tl.load(Beta + pos)
        state = mtp._advance(state, gate, key, z)
        out = tl.sum(state * query[None, :], 1) * tl.full(
            (), 0.08838834764831845, tl.float32
        )
        tl.store(O + pos * 128 + row, out)
        tl.store(Dest + pos * 16384 + sub, state)


def _inputs(b, m, dtype):
    def rand(*shape):
        return torch.randn(b, *shape, device="cuda")

    q, k = [
        torch.nn.functional.normalize(rand(m, 16, 128), dim=-1).to(dtype)
        for _ in range(2)
    ]
    return (
        q,
        k,
        rand(m, 32, 128).to(dtype),
        rand(32, 128, 128),
        rand(m, 32).sigmoid(),
        rand(m, 32).sigmoid(),
    )


def _run(mode, args, r):
    q, k, v, s, g, beta = args
    b, m = q.shape[:2]
    if mode == "replay":
        out, log = mtp.gdn_mtp_verify_log(*args)
        return out, mtp.gdn_mtp_commit_prefix_replay(s, log, r)
    grid = (16, 32, b)
    out = torch.empty_like(v)
    if mode == "scatter":
        pool = s.new_empty((b, m, 32, 128, 128))
        _scatter[grid](s, q, k, v, g, beta, out, pool, m, **mtp._OPTIONS)
        return out, pool
    # Original 8-row, two-warp replay with separate PyTorch bounds operations.
    log = s.new_empty((b, m, 32, 257))
    mtp._verify[grid](s, q, k, v, g, beta, out, log, m, 32, 2, **mtp._OPTIONS)
    torch._assert_async(((r >= 0) & (r <= m)).all(), "prefix lengths must be in [0, m]")
    result = torch.empty_like(s)
    mtp._replay[grid](s, log, result, m, 32, None, r, **mtp._OPTIONS)
    return out, result


def bench(b, m, opts):
    dtype = getattr(torch, opts.dtype)
    layers = [_inputs(b, m, dtype) for _ in range(opts.layers)]
    lengths = [m // 2] if b == 1 else [i * m // (b - 1) for i in range(b)]
    if opts.prefix == "full":
        lengths = [m] * b
    r = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    for args in layers:
        out, pool = _run("scatter", args, r)
        expected = torch.stack(
            [pool[i, x - 1] if x else args[3][i] for i, x in enumerate(lengths)]
        )
        for mode in ("original", "replay"):
            got, state = _run(mode, args, r)
            for a, e in ((got, out), (state, expected)):
                torch.testing.assert_close(
                    a.view(torch.uint8), e.view(torch.uint8), atol=0, rtol=0
                )
    results = {}
    for mode in ("original", "replay", "scatter"):

        def call(mode=mode):
            return [_run(mode, args, r) for args in layers]

        # Measure the whole graph, including inter-kernel gaps, on every device.
        samples = bench_gpu_time(
            call,
            use_cuda_graph=True,
            enable_cupti=opts.cupti,
            num_iters_within_graph=10 if opts.layers == 1 else 1,
            cold_l2_cache=False,
            dry_run_iters=8,
            repeat_iters=31,
        )
        results[mode] = statistics.median(samples) * 1000 / opts.layers
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                triton=triton.__version__,
                batch=b,
                m=m,
                lengths=lengths,
                layers=opts.layers,
                dtype=opts.dtype,
                seed=opts.seed,
                prefix=opts.prefix,
                cupti=opts.cupti,
                us=results,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--tokens", type=int, nargs="+", default=[3, 8])
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=11258)
    parser.add_argument("--prefix", choices=["mixed", "full"], default="mixed")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--cupti", action="store_true")
    opts = parser.parse_args()
    if min(*opts.batch, *opts.tokens, opts.layers) < 1:
        parser.error("batch, tokens and layers must be positive")
    torch.manual_seed(opts.seed)
    for b in opts.batch:
        for m in opts.tokens:
            bench(b, m, opts)
