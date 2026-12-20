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

"""Tree vs chain verify cost on the state-updating recurrent_kda spec path (CUPTI, cold L2)."""

import numpy as np
import torch

import flashinfer
from flashinfer.testing import bench_gpu_time

H, HV, D, T = 4, 8, 128, 8
TREES = {
    "none": None,
    "chain": [-1, 0, 1, 2, 3, 4, 5, 6],
    "topk2_depth4": [-1, 0, 0, 1, 1, 2, 2, 3],
    "topk4_depth2": [-1, 0, 0, 0, 0, 1, 1, 2],
    "star": [-1, 0, 0, 0, 0, 0, 0, 0],
}


def bench(n, state_dtype, parents_list):
    torch.manual_seed(0)
    bf = torch.bfloat16
    q = torch.randn(n, T, H, D, device="cuda", dtype=bf)
    k = torch.randn(n, T, H, D, device="cuda", dtype=bf)
    v = torch.randn(n, T, HV, D, device="cuda", dtype=bf)
    g = (-torch.rand(n, T, HV, D, device="cuda") * 0.3).to(bf)
    beta = torch.rand(n, T, HV, device="cuda").to(bf)
    pool = (torch.randn(n * T + 1, HV, D, D, device="cuda") * 0.1).to(state_dtype)
    cu = torch.arange(0, n * T + 1, T, dtype=torch.int32, device="cuda")
    slots = (torch.arange(n * T, dtype=torch.int32, device="cuda") + 1).reshape(n, T)
    parents = (
        None
        if parents_list is None
        else torch.tensor([parents_list] * n, dtype=torch.int32, device="cuda")
    )

    def run():
        flashinfer.recurrent_kda(
            q.reshape(1, n * T, H, D),
            k.reshape(1, n * T, H, D),
            v.reshape(1, n * T, HV, D),
            g.reshape(1, n * T, HV, D),
            beta.reshape(1, n * T, HV),
            initial_state=pool,
            cu_seqlens=cu,
            ssm_state_indices=slots,
            num_spec_tokens=T - 1,
            use_gate_in_kernel=False,
            verify_parents=parents,
        )

    times = bench_gpu_time(
        run, enable_cupti=True, cold_l2_cache=True, dry_run_iters=10, repeat_iters=100
    )
    return float(np.median(times)) * 1e3


if __name__ == "__main__":
    print(f"flashinfer.__file__ = {flashinfer.__file__}")
    print(f"{torch.cuda.get_device_name()}  T={T} H={H} HV={HV} D={D}")
    print("median kernel time (us), CUPTI, cold L2")
    print(f"{'state':>5} {'N':>4} " + " ".join(f"{k:>13}" for k in TREES))
    for sd in (torch.float32, torch.bfloat16):
        for n in (1, 4, 16, 64, 256):
            row = [bench(n, sd, p) for p in TREES.values()]
            name = str(sd).split(".")[-1]
            print(
                f"{name:>5} {n:>4} " + " ".join(f"{t:13.1f}" for t in row), flush=True
            )
