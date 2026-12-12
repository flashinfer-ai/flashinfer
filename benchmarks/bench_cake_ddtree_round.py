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
"""Latency of one DDTree round (``flashinfer.cake_ddtree_round``): draft,
tree build, tree verify and greedy accept of Qwen3.8-27B with its DFlash2
draft model at batch 1, on random full-size NVFP4 weights, per tree size and
committed context length.

Each timed call restores the state's ``base_len``, ``accepted_count`` and
``anchor_token`` (three 4-byte copies) and runs the round, so every call
drafts, verifies and commits at the same position.  Timing: CUDA-graph
replays (``flashinfer.testing.bench_gpu_time``), median over the repeats.

The state's capacity (committed KV rows and RoPE table rows) is 9216 by
default, the same for every shape; ``--capacity`` changes it (a multiple of
64 with ``base_len + 8 <= capacity``).

Usage: python benchmarks/bench_cake_ddtree_round.py [--shapes 32x4096,64x8192] [--capacity 9216] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests", "cake"))
import cake_ddtree_round_reference as ref  # noqa: E402

import flashinfer.cake_ddtree_round as host  # noqa: E402
from flashinfer.testing import bench_gpu_time  # noqa: E402

SHAPES = "32x4096,32x8192,64x4096,64x8192"
CAPACITY = 9216
ACCEPTED = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--capacity", type=int, default=CAPACITY)
    ap.add_argument("--repeat-ms", type=int, default=2000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda", 0)
    shapes = [tuple(int(x) for x in s.split("x")) for s in a.shapes.split(",")]
    capacity = a.capacity
    if capacity % 64 or max(b for _, b in shapes) + 8 > capacity:
        ap.error(
            f"--capacity {capacity}: needs a multiple of 64 and base_len + 8 <= capacity"
        )
    draft, base, codebooks = ref.make_model(
        capacity=capacity, gx_width=(host._gx_width("draft"), host._gx_width("verify"))
    )
    rows = []
    info = dict(device=torch.cuda.get_device_name(dev), target=host.target_for(dev),
                sm_count=torch.cuda.get_device_properties(dev).multi_processor_count,
                capacity=capacity, torch=torch.__version__, cuda=torch.version.cuda)  # fmt: skip
    for n_tree, base_len in shapes:
        state = ref.make_state(
            capacity=capacity,
            base_len=base_len,
            accepted=ACCEPTED,
            seed=base_len + n_tree,
        )
        saved = {
            k: state[k].clone() for k in ("base_len", "accepted_count", "anchor_token")
        }
        ws = host.allocate_workspace(n_tree, dev)
        rnd = host.prepare(draft, base, codebooks, state, ws, n_tree=n_tree, vocab=ref.HEAD_VOCAB,
                           mask_token=ref.MASK_TOKEN)  # fmt: skip

        def round_at_position() -> None:
            for k, v in saved.items():
                state[k].copy_(v)
            rnd.run()

        round_at_position()
        torch.cuda.synchronize()
        accepted = int(state["accepted_count"][0])
        valid = int(ws["tree.valid_count"][0])
        times = bench_gpu_time(round_at_position, use_cuda_graph=True, num_iters_within_graph=1,
                               repeat_time_ms=a.repeat_ms, cold_l2_cache=False)  # fmt: skip
        med = statistics.median(times)
        row = dict(n_tree=n_tree, base_len=base_len, valid_count=valid, accepted=accepted,
                   median_ms=med, min_ms=min(times), max_ms=max(times), samples=len(times))  # fmt: skip
        rows.append(row)
        print(f"{info['device']} {info['target']} n_tree={n_tree} base_len={base_len} "
              f"valid={valid} accepted={accepted} round {med * 1e3:.1f} us "
              f"(min {min(times) * 1e3:.1f}, max {max(times) * 1e3:.1f}, n={len(times)})", flush=True)  # fmt: skip
        torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(info=info, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
