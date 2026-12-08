#!/usr/bin/env python3
"""Benchmark the b12x FP4 dense GEMM at small M on SM120/SM121 GPUs.

For every (n, k) x m problem this script times the kernel the default plan
selects with and without the small-M FP4 tiles (16- and 32-row token tiles
with deeper K stages), and with --grid every (tile, tile_k) candidate.

A decode step reads each weight once, so the weights are cold. To reproduce
that, one sample replays a CUDA graph of R GEMMs over R distinct weight copies,
with R chosen so that the copies together exceed --flush-mib (default 512 MiB,
several times the L2 cache). The reported time is the replay time divided by R:
median of --samples samples.

The operands are random FP4 bytes and random block scales; only time is
measured here. Correctness is covered by tests/gemm/test_mm_fp4.py.
"""

import argparse
import statistics

import torch

import flashinfer.gemm.gemm_base as gemm_base
import flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x as b12x_dense
from flashinfer.utils import get_compute_capability, get_device_sm_count

DEFAULT_SHAPES = "34816x5120,5120x17408,16384x5120,5120x5120,4096x4096,2048x4096"
DEFAULT_MS = "1,2,4,8,16,24,32,48,64"
GRID_TILES = ((16, 64), (16, 128), (32, 64), (32, 128), (64, 64), (64, 128))
GRID_TILE_KS = (128, 256, 512)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--shapes", default=DEFAULT_SHAPES, help="comma-separated NxK list"
    )
    parser.add_argument("--ms", default=DEFAULT_MS, help="comma-separated M list")
    parser.add_argument("--mxfp4", action="store_true", help="MXFP4 instead of NVFP4")
    parser.add_argument(
        "--grid", action="store_true", help="also time every (tile, tile_k)"
    )
    parser.add_argument("--flush-mib", type=int, default=512)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--no-pdl", action="store_true")
    return parser.parse_args()


def make_runner(use_nvfp4, enable_pdl, tile_k):
    """Runner whose K depth is the default rule ("default") or forced."""
    original = b12x_dense._select_default_fp4_tile_k
    if tile_k != "default":
        forced = None if tile_k == 128 else tile_k
        b12x_dense._select_default_fp4_tile_k = lambda *args, **kwargs: forced
    try:
        major, minor = get_compute_capability(torch.device("cuda"))
        return gemm_base._b12x_gemm_fp4_runner(
            major, minor, enable_pdl, torch.bfloat16, use_nvfp4
        )
    finally:
        b12x_dense._select_default_fp4_tile_k = original


def random_scales(rows, k, use_nvfp4, generator):
    block = 16 if use_nvfp4 else 32
    shape = ((rows + 127) // 128 * 128, (k // block + 3) // 4 * 4)
    if use_nvfp4:
        sf = torch.randint(0x30, 0x48, shape, generator=generator, dtype=torch.uint8)
        return sf.cuda().view(torch.float8_e4m3fn)
    return torch.randint(
        0x7C, 0x83, shape, generator=generator, dtype=torch.uint8
    ).cuda()


def time_us(runner, tactic, inputs, samples):
    runner.forward(inputs[0], tactic=tactic)  # compile outside the graph
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for item in inputs:
            runner.forward(item, tactic=tactic)

    def sample(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0 / (reps * len(inputs))

    for _ in range(3):
        graph.replay()
    reps = max(1, min(200, int(60000.0 / (sample(2) * len(inputs)))))
    return statistics.median(sample(reps) for _ in range(samples))


def main():
    args = parse_args()
    use_nvfp4 = not args.mxfp4
    device = torch.device("cuda")
    sm_count = get_device_sm_count(device)
    generator = torch.Generator(device="cpu").manual_seed(0)
    tile_ks = ("default",) + (GRID_TILE_KS if args.grid else (128,))
    runners = {tk: make_runner(use_nvfp4, not args.no_pdl, tk) for tk in tile_ks}
    alpha = torch.tensor(1.0, device=device) if use_nvfp4 else None
    block = 16 if use_nvfp4 else 32

    print(
        f"{torch.cuda.get_device_name(0)}, {sm_count} SMs, "
        f"{'NVFP4' if use_nvfp4 else 'MXFP4'}, bf16 out, time per GEMM in us"
    )
    for shape in args.shapes.split(","):
        n, k = (int(v) for v in shape.lower().split("x"))
        copies = max(2, min(48, -(-(args.flush_mib << 20) // (n * k // 2))))
        weights = [
            torch.randint(
                0, 256, (n, k // 2), generator=generator, dtype=torch.uint8
            ).cuda()
            for _ in range(copies)
        ]
        weight_scales = [
            random_scales(n, k, use_nvfp4, generator) for _ in range(copies)
        ]
        print(f"\nN={n} K={k} ({copies} weight copies)")
        for m in (int(v) for v in args.ms.split(",")):
            a = torch.randint(
                0, 256, (m, k // 2), generator=generator, dtype=torch.uint8
            ).cuda()
            a_scale = random_scales(m, k, use_nvfp4, generator)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            inputs = [
                [
                    a,
                    w.t(),
                    a_scale,
                    s.t(),
                    alpha,
                    torch.bfloat16,
                    out,
                    block,
                    use_nvfp4,
                    None,
                ]
                for w, s in zip(weights, weight_scales, strict=True)
            ]
            old = b12x_dense._select_default_dense_gemm_plan(
                m, n, k, sm_count, expected_m=m
            )
            new = b12x_dense._select_default_dense_gemm_plan(
                m, n, k, sm_count, expected_m=m, allow_small_m_fp4=True
            )
            new_tile_k = b12x_dense._select_default_fp4_tile_k(
                new.mma_tiler_mn, k, sf_vec_size=block, swap_ab=new.swap_ab
            )
            old_tactic = (old.mma_tiler_mn, (1, 1), old.swap_ab, False, "sm120", None)
            t_old = time_us(runners[128], old_tactic, inputs, args.samples)
            t_new = time_us(runners["default"], None, inputs, args.samples)
            line = (
                f"  M={m:>4}  64-row plan {old.mma_tiler_mn} {t_old:8.2f}"
                f"  small-M plan {new.mma_tiler_mn} k{new_tile_k or 128} {t_new:8.2f}"
                f"  speedup {t_old / t_new:5.2f}x"
            )
            if args.grid:
                cells = []
                for tile in GRID_TILES:
                    if (tile[0] == 16 and m > 32) or (tile[0] == 32 and m > 64):
                        continue
                    for tile_k in GRID_TILE_KS:
                        if k % tile_k:
                            continue
                        tactic = (tile, (1, 1), False, False, "sm120", None)
                        t = time_us(runners[tile_k], tactic, inputs, args.samples)
                        cells.append((t, f"{tile[0]}x{tile[1]}k{tile_k}"))
                line += "  best: " + " ".join(
                    f"{name}={t:.2f}" for t, name in sorted(cells)[:3]
                )
            print(line, flush=True)
        del weights, weight_scales
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
