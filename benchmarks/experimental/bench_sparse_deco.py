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

"""Time noncausal BF16 attention with and without DeCo preparation."""

import argparse
import statistics

import torch

from flashinfer.testing import bench_gpu_time


def measure(name, fn):
    result = fn()
    out = result[0] if isinstance(result, tuple) else result
    if not out.isfinite().all():
        raise RuntimeError(f"nonfinite output from {name}")
    medians = []
    for _ in range(3):
        times = bench_gpu_time(
            fn,
            dry_run_iters=5,
            repeat_iters=20,
            cold_l2_cache=False,
            enable_cupti=True,
            use_cuda_graph=True,
            num_iters_within_graph=1,
        )
        medians.append(statistics.median(times))
    ms = statistics.median(medians)
    print(f"{name:28s} {ms:.6f} ms", flush=True)
    return ms


def flash_baselines(q, k, v):
    from flash_attn.cute import flash_attn_func

    if torch.cuda.get_device_capability()[0] == 9:
        from sgl_kernel.flash_attn import flash_attn_varlen_func

        s = q.size(1)
        cu = torch.tensor([0, s], dtype=torch.int32, device=q.device)
        measure(
            "FA3",
            lambda: flash_attn_varlen_func(
                q[0], k[0], v[0], cu, cu, s, s, causal=False, ver=3
            ),
        )
    return measure("FA4", lambda: flash_attn_func(q, k, v, causal=False))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=40960)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument(
        "--flash", action="store_true", help="Include FA4 and, on SM90, FA3"
    )
    parser.add_argument(
        "--switches", action="store_true", help="Also time each approximation"
    )
    args = parser.parse_args()
    s, h = args.seq_len, args.heads
    if s <= 0 or s % 2560 or h <= 0:
        parser.error(
            "a positive multiple of 2560 tokens and a positive head count are required"
        )
    torch.manual_seed(42)
    q, k, v = torch.randn(3, 1, s, h, 128, device="cuda", dtype=torch.bfloat16)
    print(torch.cuda.get_device_name(), torch.__version__, q.shape)
    if args.flash:
        flash_baselines(q, k, v)
    if torch.cuda.get_device_capability() == (9, 0):
        return

    from flashinfer.deco import (
        deco_attention,
        deco_attention_prepare,
        deco_attention_run,
        deco_attention_workspace_size,
    )
    from flashinfer.experimental.deco_bsa_sm100 import attention
    from flashinfer.sparse_deco import sparse_deco_attention

    size = deco_attention_workspace_size(1, s, h, q.device, "fp8")
    workspace = torch.empty(size, device=q.device, dtype=torch.uint8)
    out = torch.empty_like(q)
    dense = measure("dense", lambda: deco_attention(q, k, v, out, workspace, "fp8"))
    operands = deco_attention_prepare(q, k, v, workspace, "fp8")
    core = measure("dense (prepared)", lambda: deco_attention_run(operands, out))
    # Nested random masks, sorted into key order. Index construction is untimed.
    n = s // 128
    priorities = torch.rand(1, h, n, n, device=q.device)
    for pct in (75, 80, 85, 90, 95):
        keep = n * (100 - pct) // 100
        ids = priorities.topk(keep).indices.sort().values.int()

        def sparse(skip_mass=False, skip_mean=False):
            return sparse_deco_attention(
                q,
                k,
                v,
                ids,
                workspace=workspace,
                pv_mass_skip=skip_mass,
                skip_v_mean_compensation=skip_mean,
            )

        full = measure(f"sparse {pct}%", sparse)
        packed = measure(
            f"sparse {pct}% (prepared)",
            lambda: attention(operands.operands.buffers, ids, False, False),
        )
        print(
            f"  keep={keep}/{n}, {dense / full:.3f}x total, {core / packed:.3f}x prepared"
        )
        if args.switches:
            measure(f"{pct}% mass skip", lambda: sparse(True, False))
            measure(f"{pct}% raw V", lambda: sparse(False, True))
            measure(f"{pct}% both", lambda: sparse(True, True))


if __name__ == "__main__":
    main()
