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

"""Time prims-ts native FP8 sparse MLA decode across per-row length distributions.

Each case draws ``--tables`` independent index tables of shape (rows, top-k) over
one FP8 pool, with per-row live lengths from one distribution:

* ``uniform``: lengths uniform in [1, top-k];
* ``band<L>``: lengths uniform in [L - 64, L + 64) (``band512`` etc.);
* ``full``: every row uses all top-k entries.

Entries past a row's length are -1 (``--past-length neg``) or random pool rows
(``--past-length live``); the kernel must ignore them either way. One timed call
runs all tables back to back inside a CUDA graph; the printed time is per
decode call.

To compare two FlashInfer checkouts, run this same script once per checkout
with ``--flashinfer-src <checkout>`` on the same GPU with the same arguments,
alternating the runs. The output names the imported FlashInfer source and its
git revision.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
import torch

_D = 576
_D_LATENT = 512
_DEFAULT_LENGTHS = ["uniform", "band256", "band512", "band1024", "band1536", "full"]


def _length_bounds(dist: str, topk: int) -> tuple[int, int]:
    """Half-open range of live lengths for ``dist``; empty ranges raise."""
    if dist == "uniform":
        return 1, topk + 1
    if dist == "full":
        return topk, topk + 1
    if dist.startswith("band") and dist[4:].isdigit():
        center = int(dist[4:])
        lo, hi = max(center - 64, 1), min(center + 64, topk + 1)
        if lo >= hi:
            raise ValueError(f"{dist} has no live lengths for top-k {topk}")
        return lo, hi
    raise ValueError(f"unknown length distribution {dist!r}")


def _lengths(dist: str, rows: int, topk: int, g: torch.Generator) -> torch.Tensor:
    lo, hi = _length_bounds(dist, topk)
    return torch.randint(lo, hi, (rows,), device="cuda", generator=g)


def _import_flashinfer(src: str | None):
    """Import FlashInfer, from ``src`` when given, and describe what was imported."""
    if src is not None:
        src = os.path.realpath(src)
        sys.path.insert(0, src)
    import flashinfer

    path = os.path.dirname(os.path.realpath(flashinfer.__file__))
    if src is not None and not path.startswith(src + os.sep):
        raise RuntimeError(f"flashinfer imported from {path}, not from {src}")

    def git(*cmd: str) -> str:
        return subprocess.run(
            ["git", "-C", path, *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        revision = git("rev-parse", "HEAD")
        if git("status", "--porcelain", "--untracked-files=no"):
            revision += "+dirty"
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown (not a git checkout)"
    version = getattr(flashinfer, "__version__", "unknown")
    return path, revision, version


def _case(args, heads: int, rows: int, dist: str, kv: torch.Tensor, g) -> float:
    topk = args.topk
    q = (torch.randn(rows, 1, heads, _D, device="cuda", generator=g) * 0.5).to(
        torch.float8_e4m3fn
    )
    tables = []
    for _ in range(args.tables):
        idx = torch.randint(
            0, kv.shape[0], (rows, topk), device="cuda", generator=g, dtype=torch.int32
        )
        lens = _lengths(dist, rows, topk, g).to(torch.int32)
        if args.past_length == "neg":
            past = torch.arange(topk, device="cuda")[None, :] >= lens[:, None]
            idx[past] = -1
        tables.append((idx, lens))

    from flashinfer.attention.prims_ts import BatchSparseMLADecodePagedTSWrapper
    from flashinfer.testing.utils import bench_gpu_time

    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        torch.device("cuda"),
        rows,
        heads,
        max_topk=topk,
        max_q_len=1,
        packed_query=False,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=_D - _D_LATENT,
        kv_cache_format="native",
        return_lse=True,
    )
    out = torch.empty(rows, 1, heads, _D_LATENT, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(rows, 1, heads, device="cuda", dtype=torch.float32)

    def run_all() -> None:
        for idx, lens in tables:
            wrapper.run(
                q,
                kv,
                idx,
                lens,
                out=out,
                lse=lse,
                softmax_scale=args.softmax_scale,
                validate=False,
            )

    run_all()
    torch.cuda.synchronize()
    times_ms = bench_gpu_time(
        run_all,
        dry_run_time_ms=args.warmup_ms,
        repeat_time_ms=args.measure_ms,
        use_cuda_graph=True,
        cold_l2_cache=False,
    )
    return float(np.median(times_ms)) * 1e3 / len(tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", type=int, nargs="+", default=[96, 128])
    parser.add_argument("--rows", type=int, nargs="+", default=[64, 148])
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument(
        "--lengths",
        nargs="+",
        default=None,
        help=f"default: {' '.join(_DEFAULT_LENGTHS)} (bands past --topk skipped)",
    )
    parser.add_argument("--past-length", choices=("neg", "live"), default="neg")
    parser.add_argument("--pool-rows", type=int, default=1 << 21)
    parser.add_argument("--tables", type=int, default=8)
    parser.add_argument("--softmax-scale", type=float, default=None)
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--measure-ms", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--flashinfer-src",
        default=None,
        help="FlashInfer source checkout to import (default: the active environment)",
    )
    args = parser.parse_args()

    if args.lengths is None:
        args.lengths = []
        for dist in _DEFAULT_LENGTHS:
            try:
                _length_bounds(dist, args.topk)
                args.lengths.append(dist)
            except ValueError:
                print(f"skipping {dist}: no live lengths for top-k {args.topk}")
    else:
        for dist in args.lengths:
            try:
                _length_bounds(dist, args.topk)
            except ValueError as error:
                parser.error(str(error))

    path, revision, version = _import_flashinfer(args.flashinfer_src)
    print(f"flashinfer={path} revision={revision} version={version}")
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    kv = torch.empty(args.pool_rows, _D, device="cuda", dtype=torch.float8_e4m3fn)
    for start in range(0, args.pool_rows, 1 << 18):
        n = min(1 << 18, args.pool_rows - start)
        kv[start : start + n] = (
            torch.randn(n, _D, device="cuda", generator=g) * 0.5
        ).to(torch.float8_e4m3fn)

    print(f"device={torch.cuda.get_device_name()} topk={args.topk}")
    print(f"{'heads':>5} {'rows':>5} {'lengths':>10} {'us/call':>9}")
    for heads in args.heads:
        for rows in args.rows:
            for dist in args.lengths:
                us = _case(args, heads, rows, dist, kv, g)
                print(f"{heads:>5} {rows:>5} {dist:>10} {us:>9.2f}")


if __name__ == "__main__":
    main()
