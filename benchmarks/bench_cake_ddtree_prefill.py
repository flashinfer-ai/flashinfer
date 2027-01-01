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
"""Latency of the DDTree round's prompt prefill (``flashinfer.cake_ddtree_prefill``)
of Qwen3.8-27B with its DFlash2 draft model at batch 1, on random full-size
NVFP4 weights, per prompt length.

Each timed call prefills the whole prompt into the round's state (K / V, GDN
states, conv windows, the draft ring, the taps and the anchor) from a zero
state.  Timing: CUDA events around one call; the first call after the
programs are loaded (cold), then ``--warmup`` calls, then the median, minimum
and maximum of ``--reps`` calls.  ``--ops`` adds one instrumented call with
events around every op.

Usage: python benchmarks/bench_cake_ddtree_prefill.py [--prompts 4096,8192] [--chunk N] [--attention fa2|cudnn_ragged] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests", "cake"))
import cake_ddtree_round_reference as ref  # noqa: E402

import flashinfer.cake_ddtree_prefill as pf  # noqa: E402
import flashinfer.cake_ddtree_round as host  # noqa: E402

CAPACITY = 9216


class _Ops:
    """CUDA events around each named op (on the current stream)."""

    def __init__(self) -> None:
        self.events: list = []

    def __call__(self, name: str):
        ops = self

        class _Op:
            def __enter__(self):
                self.a = torch.cuda.Event(enable_timing=True)
                self.b = torch.cuda.Event(enable_timing=True)
                self.a.record()

            def __exit__(self, *exc):
                self.b.record()
                ops.events.append((name, self.a, self.b))

        return _Op()

    def totals(self) -> dict:
        torch.cuda.synchronize()
        out: dict = defaultdict(float)
        for name, a, b in self.events:
            out[name] += a.elapsed_time(b)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _timed(fn) -> float:
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="4096,8192")
    ap.add_argument("--capacity", type=int, default=CAPACITY)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--attention", default=None, choices=pf.ATTENTION_BACKENDS)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--ops", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda", 0)
    prompts = [int(p) for p in a.prompts.split(",")]
    if a.capacity % 64 or max(prompts) + 8 > a.capacity:
        ap.error(
            f"--capacity {a.capacity}: needs a multiple of 64 and P + 8 <= capacity"
        )
    target = host.target_for(dev)
    chunk = a.chunk or pf.DEFAULT_CHUNK[target]
    draft, base, _ = ref.make_model(
        capacity=a.capacity,
        gx_width=(host._gx_width("draft"), host._gx_width("verify")),
    )
    L = base["layer_kind"].shape[0]
    # one activation feeds each grouped linear: its g_x are equal (as the checkpoint's)
    base["layer_gx"][:L, 1] = base["layer_gx"][:L, 0]
    base["layer_gx"][:L, 2] = base["layer_gx"][:L, 0]
    base["layer_gx"][:L, 5] = base["layer_gx"][:L, 4]
    draft["layer_gx"][:-1, 3] = draft["layer_gx"][:-1, 2]
    state = {
        k: torch.zeros(s, dtype=d, device=dev)
        for k, (s, d) in host.state_spec(a.capacity).items()
    }
    ws = pf.allocate_prefill_workspace(chunk, dev)
    run = pf.prepare_prefill(
        base, draft, state, ws, chunk=chunk, attention_backend=a.attention
    )
    info = dict(device=torch.cuda.get_device_name(dev), target=target, chunk=chunk, attention=run.attention_backend,
                sm_count=torch.cuda.get_device_properties(dev).multi_processor_count, capacity=a.capacity,
                torch=torch.__version__, cuda=torch.version.cuda)  # fmt: skip
    rows = []
    for P in prompts:
        gen = torch.Generator(device="cpu").manual_seed(P)
        ids = torch.randint(
            0, ref.HEAD_VOCAB, (P,), generator=gen, dtype=torch.int64
        ).to(dev)
        cold = _timed(lambda: run.run(ids))
        for _ in range(a.warmup):
            _timed(lambda: run.run(ids))
        times = [_timed(lambda: run.run(ids)) for _ in range(a.reps)]
        row = dict(P=P, cold_ms=cold, median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times),
                   reps=a.reps)  # fmt: skip
        if a.ops:
            ops = _Ops()
            row["instrumented_ms"] = _timed(lambda: run.run(ids, timer=ops))
            row["ops_ms"] = ops.totals()
        rows.append(row)
        print(f"{info['device']} {target} chunk={chunk} attention={run.attention_backend} P={P} "
              f"cold {cold:.1f} ms, warm median {row['median_ms']:.1f} ms (min {row['min_ms']:.1f}, "
              f"max {row['max_ms']:.1f}, n={a.reps})", flush=True)  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(info=info, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
