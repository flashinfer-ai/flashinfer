# SPDX-License-Identifier: Apache-2.0
"""Warm, single-request GDN prefill via the public API. See experimental README."""

import argparse
import json
import statistics
from unittest.mock import patch

import torch
import triton

import flashinfer
from flashinfer.experimental import gdn_factorized_triton
from flashinfer.testing import bench_gpu_time


def benchmark(tokens, hk, sparse, seed):
    hv = 2 * hk
    torch.manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    def ids(x):
        return torch.tensor(x, device="cuda", dtype=torch.int32)

    q, k = [
        torch.nn.functional.normalize(rand(tokens, hk, 128), dim=-1).bfloat16()
        for _ in range(2)
    ]
    v = rand(tokens, hv, 128).bfloat16()
    pool = (rand(3, hv, 128, 128) * 0.03).bfloat16()
    out = torch.empty_like(v)
    args = dict(
        q=q,
        k=k,
        v=v,
        g=(-0.03 * rand(tokens, hv).abs()).exp(),
        beta=rand(tokens, hv).sigmoid(),
        output=out,
        initial_state=pool,
        output_state=pool,
        output_final_state=True,
        state_indices=ids([1]),
        output_state_indices=ids([2]),
        use_cp=False,
        cu_seqlens=ids([0, tokens]),
    )
    outputs = [out, pool[2]]
    if sparse:
        slots = [-1] * (tokens // 512)
        slots[(len(slots) - 1) // 2] = 0
        cp = torch.empty_like(pool[:1])
        args.update(
            state_checkpoints=cp,
            checkpoint_cu_starts=ids([0, len(slots)]).long(),
            checkpoint_state_indices=ids(slots).long(),
            checkpoint_every_n_tokens=512,
        )
        outputs.append(cp)

    def native():
        flashinfer.chunk_gated_delta_rule(**args, backend="flashinfer")

    def candidate():
        flashinfer.chunk_gated_delta_rule(**args, backend="factorized_triton")

    native()
    ref = [x.clone() for x in outputs]
    for x in outputs:
        x.fill_(float("nan"))
    # Observe dispatch once outside the timing loop. Never report a fallback.
    impl = gdn_factorized_triton.try_prefill
    hits = []

    def observe(*a, **kw):
        hit = impl(*a, **kw)
        hits.append(hit)
        return hit

    with patch.object(gdn_factorized_triton, "try_prefill", observe):
        candidate()
    if hits != [True]:
        raise RuntimeError(
            "Packed32 did not run. Check GPU, shape and checkpoint eligibility."
        )
    errors = []
    for actual, expected in zip(outputs, ref, strict=True):
        x, y = actual.float().flatten(), expected.float().flatten()
        diff = x - y
        absolute = diff.abs().max().item()
        relative = (diff.norm() / y.norm()).item()
        cosine = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
        errors.append((absolute, relative, cosine))
        if not (absolute <= 0.125 and relative <= 0.04 and cosine >= 0.999):
            raise AssertionError(errors)
    times = {"native": [], "packed32": []}
    for label, fn in [
        ("native", native),
        ("packed32", candidate),
        ("packed32", candidate),
        ("native", native),
    ]:
        times[label].extend(
            bench_gpu_time(
                fn,
                enable_cupti=True,
                use_cuda_graph=False,
                cold_l2_cache=False,
                dry_run_iters=5,
                repeat_iters=30,
            )
        )
    medians = {
        label: float(statistics.median(samples)) for label, samples in times.items()
    }
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                flashinfer=flashinfer.__version__,
                triton=triton.__version__,
                tokens=tokens,
                hk=hk,
                hv=hv,
                sparse=sparse,
                seed=seed,
                median_ms=medians,
                speedup=medians["native"] / medians["packed32"],
                workspace_bytes=((tokens + 31) // 32) * 32 * hv * 132,
                errors_abs_rel_cos=errors,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--hk", type=int, choices=(8, 16), default=16)
    parser.add_argument("--sparse", action="store_true", help="SM120 only")
    parser.add_argument("--seed", type=int, default=5090)
    args = parser.parse_args()
    if not 2048 <= args.tokens <= 16384:
        parser.error("--tokens must be in [2048, 16384]")
    benchmark(args.tokens, args.hk, args.sparse, args.seed)
