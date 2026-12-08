#!/usr/bin/env python3
"""Benchmark the b12x FP4 dense GEMM at small M on SM120/SM121 GPUs.

For every (n, k) x m problem this script times the kernel the default plan
selects with and without the small-M FP4 tiles (16- and 32-row token tiles
with deeper K stages), and with --grid every (tile, tile_k) candidate.

A decode step reads each weight once, so the weights are cold. To reproduce
that, one sample replays a CUDA graph of R GEMMs over R distinct weight copies,
with R chosen so that the copies together (packed weights plus block scales)
reach --flush-mib (default 512 MiB, several times the L2 cache). The reported
time is the replay time divided by R: median of --samples samples. The
kernels compared on one line are sampled in turn, one sample each per round.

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
    """Runner whose K depth is the default rule ("default"), the kernel's
    format default ("format": sf_vec_size * 8) or a forced integer."""
    original = b12x_dense._select_default_fp4_tile_k
    if tile_k != "default":
        forced = None if tile_k == "format" else tile_k
        b12x_dense._select_default_fp4_tile_k = lambda *args, **kwargs: forced
    try:
        major, minor = get_compute_capability(torch.device("cuda"))
        return gemm_base._b12x_gemm_fp4_runner(
            major, minor, enable_pdl, torch.bfloat16, use_nvfp4
        )
    finally:
        b12x_dense._select_default_fp4_tile_k = original


def scales_shape(rows, k, block):
    return ((rows + 127) // 128 * 128, (k // block + 3) // 4 * 4)


def random_scales(rows, k, use_nvfp4, generator):
    shape = scales_shape(rows, k, 16 if use_nvfp4 else 32)
    if use_nvfp4:
        sf = torch.randint(0x30, 0x48, shape, generator=generator, dtype=torch.uint8)
        return sf.cuda().view(torch.float8_e4m3fn)
    return torch.randint(
        0x7C, 0x83, shape, generator=generator, dtype=torch.uint8
    ).cuda()


def build_graph(runner, tactic, inputs):
    runner.forward(inputs[0], tactic=tactic)  # compile outside the graph
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for item in inputs:
            runner.forward(item, tactic=tactic)
    for _ in range(3):
        graph.replay()
    return graph


def sample_us(graph, reps, gemms):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / (reps * gemms)


def time_us(graphs, gemms, samples):
    """Median time per GEMM of each graph. A round takes one sample of every
    graph and the order reverses from round to round, so a clock or
    temperature drift during the measurement falls on all of them alike."""
    reps = [
        max(1, min(200, int(60000.0 / (sample_us(graph, 2, gemms) * gemms))))
        for graph in graphs
    ]
    times = [[] for _ in graphs]
    for round_index in range(samples):
        order = range(len(graphs))
        for i in reversed(order) if round_index % 2 else order:
            times[i].append(sample_us(graphs[i], reps[i], gemms))
    return [statistics.median(t) for t in times]


def main():
    args = parse_args()
    use_nvfp4 = not args.mxfp4
    device = torch.device("cuda")
    sm_count = get_device_sm_count(device)
    generator = torch.Generator(device="cpu").manual_seed(0)
    tile_ks = ("default", "format") + (GRID_TILE_KS if args.grid else ())
    runners = {tk: make_runner(use_nvfp4, not args.no_pdl, tk) for tk in tile_ks}
    alpha = torch.tensor(1.0, device=device) if use_nvfp4 else None
    block = 16 if use_nvfp4 else 32

    print(
        f"{torch.cuda.get_device_name(0)}, {sm_count} SMs, "
        f"{'NVFP4' if use_nvfp4 else 'MXFP4'}, bf16 out, time per GEMM in us"
    )
    for shape in args.shapes.split(","):
        n, k = (int(v) for v in shape.lower().split("x"))
        sf_rows, sf_cols = scales_shape(n, k, block)
        copy_bytes = n * (k // 2) + sf_rows * sf_cols
        copies = max(2, -(-(args.flush_mib << 20) // copy_bytes))
        weights = [
            torch.randint(
                0, 256, (n, k // 2), generator=generator, dtype=torch.uint8
            ).cuda()
            for _ in range(copies)
        ]
        weight_scales = [
            random_scales(n, k, use_nvfp4, generator) for _ in range(copies)
        ]
        print(
            f"\nN={n} K={k} ({copies} weight copies, "
            f"{copies * copy_bytes / 2**20:.0f} MiB with scales)"
        )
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
            names = []
            graphs = [
                build_graph(runners["format"], old_tactic, inputs),
                build_graph(runners["default"], None, inputs),
            ]
            if args.grid:
                for tile in GRID_TILES:
                    # The runner swaps a small tile that cannot hold M for the
                    # default plan, so such a cell would time another kernel.
                    if tile[0] < 64 and m > tile[0]:
                        continue
                    # K need not be a whole number of stages: the mainloop
                    # predicates the partial last stage.
                    for tile_k in GRID_TILE_KS:
                        tactic = (tile, (1, 1), False, False, "sm120", None)
                        graphs.append(build_graph(runners[tile_k], tactic, inputs))
                        names.append(f"{tile[0]}x{tile[1]}k{tile_k}")
            t_old, t_new, *t_cells = time_us(graphs, len(inputs), args.samples)
            line = (
                f"  M={m:>4}  64-row plan {old.mma_tiler_mn} {t_old:8.2f}"
                f"  small-M plan {new.mma_tiler_mn} k{new_tile_k or block * 8} {t_new:8.2f}"
                f"  speedup {t_old / t_new:5.2f}x"
            )
            if args.grid:
                cells = sorted(zip(t_cells, names, strict=True))
                line += "  best: " + " ".join(
                    f"{name}={t:.2f}" for t, name in cells[:3]
                )
            print(line, flush=True)
        # inputs holds views of every weight copy; drop them too, or the
        # copies stay allocated while the next shape is built.
        del graphs, inputs, a, a_scale, out, weights, weight_scales
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
