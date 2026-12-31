#!/usr/bin/env python3
"""
Benchmark the specialized SM120 Mamba2 SSD prefill backend of ``SSDCombined``
against the Triton reference chunk scan (``tests/mamba/triton_reference``).

Both arms get the same bf16 inputs and write a preallocated output.  Time is
CUDA-graph replay time per call with a cold L2 cache: ten calls captured in
one graph, each on its own copy of every tensor argument
(``flashinfer.testing.utils.bench_gpu_time`` with ``use_cuda_graph=True``,
``cold_l2_cache=True``).  The two arms are measured alternately, ``--rounds``
times, and the median of the per-round medians is reported.

Call forms (``--form``):
  plain    one sequence, zero initial state, no final state
  state    one sequence, an fp32 initial state in and the final state out
  packed   ``--seqs`` packed sequences of unequal length (``cu_seqlens``),
           initial states in and per-sequence final states out; the reference
           takes the ``seq_idx`` / ``chunk_indices`` / ``chunk_offsets`` form
  views    the packed form as a model's mixer calls it: ``x`` / ``B`` / ``C``
           are last-axis slices of one ``[1, T, d_inner + 2 * ngroups *
           dstate]`` activation, ``dt`` is the tail slice of the ``[1, T,
           2 * d_inner + 2 * ngroups * dstate + nheads]`` input projection
           (token-strided, each token's values contiguous), and ``dt_bias``
           is fp32.  ``plain``, ``state`` and ``packed`` use separate
           contiguous tensors and a bf16 ``dt_bias``.

Usage (run from the repository root, on an SM120 GPU with a CUDA 13.3+ nvcc):
    python benchmarks/bench_specialized_mamba2_ssd_prefill_sm120.py
    python benchmarks/bench_specialized_mamba2_ssd_prefill_sm120.py \
        --nheads 64 --lengths 128 8192 --form plain packed views --json out.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

from flashinfer.mamba import SSDCombined
from flashinfer.testing.utils import bench_gpu_time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "mamba"))
from triton_reference.ssd_combined import mamba_chunk_scan_combined  # noqa: E402

HD, DS, NG, CHUNK = 64, 128, 8, 128


def make_inputs(t, nheads, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).cuda()

    return dict(
        x=rnd(1, t, nheads, HD),
        dt=rnd(1, t, nheads),
        A=((-torch.rand(nheads, generator=gen) - 0.05) * 3.0).float().cuda(),
        B=rnd(1, t, NG, DS),
        C=rnd(1, t, NG, DS),
        D=rnd(nheads),
        dt_bias=rnd(nheads),
        out=torch.empty(1, t, nheads, HD, dtype=torch.bfloat16, device="cuda"),
    )


def split_lengths(t, count):
    """``count`` unequal lengths summing to ``t``, off the chunk grid."""
    weights = [1 + 2 * i for i in range(count)]
    lengths = [max(1, t * w // sum(weights)) for w in weights]
    lengths[-1] += t - sum(lengths)
    return lengths


def varlen_metadata(lengths):
    """The reference's packed-sequence metadata: per-token sequence ids and
    the logical chunks (physical chunks split at sequence starts)."""
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    total = offsets[-1]
    seq_idx = torch.zeros(1, total, dtype=torch.int32)
    for i in range(len(lengths)):
        seq_idx[0, offsets[i] : offsets[i + 1]] = i
    starts = set(offsets[:-1])
    indices, chunk_offsets = [], []
    for token in range(total):
        if token % CHUNK == 0 or token in starts:
            indices.append(token // CHUNK)
            chunk_offsets.append(token % CHUNK)
    as_int = lambda v: torch.tensor(v, dtype=torch.int32, device="cuda")  # noqa: E731
    return as_int(offsets), seq_idx.cuda(), as_int(indices), as_int(chunk_offsets)


def projection_slices(xbc, proj, nheads):
    """x, dt, B, C as slices of the fused activation and input projection."""
    t = xbc.shape[1]
    d_inner, gn = nheads * HD, NG * DS
    return (
        xbc[..., :d_inner].view(1, t, nheads, HD),
        proj[..., -nheads:],
        xbc[..., d_inner : d_inner + gn].view(1, t, NG, DS),
        xbc[..., d_inner + gn :].view(1, t, NG, DS),
    )


def build_views(t, nheads, seqs, seed):
    """The ``views`` form.  The arguments are the two wide buffers, so the
    cold-L2 rotation clones the buffers and each call slices its own copy
    (cloning a slice would hand both arms a contiguous tensor)."""
    p = make_inputs(t, nheads, seed)
    d_inner, gn = nheads * HD, NG * DS
    xbc = torch.cat(
        [p["x"].view(1, t, -1), p["B"].view(1, t, -1), p["C"].view(1, t, -1)], dim=-1
    ).contiguous()
    proj = torch.zeros(
        1, t, 2 * d_inner + 2 * gn + nheads, dtype=torch.bfloat16, device="cuda"
    )
    proj[..., -nheads:] = p["dt"]
    lengths = split_lengths(t, seqs)
    cu, seq_idx, chunk_indices, chunk_offsets = varlen_metadata(lengths)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    initial = torch.randn(seqs, nheads, HD, DS, generator=gen).cuda()
    ssd = SSDCombined(
        chunk_size=CHUNK,
        nheads=nheads,
        headdim=HD,
        dstate=DS,
        ngroups=NG,
        has_initial_states=True,
        state_dtype=torch.float32,
        backend="specialized",
    )
    args = (
        xbc,
        proj,
        p["A"],
        p["D"],
        p["dt_bias"].float(),
        p["out"],
        initial,
        cu,
        seq_idx,
        chunk_indices,
        chunk_offsets,
    )

    def spec(xbc, proj, a, d, bias, out, init, cu, seq_idx, ci, co):
        x, dt, b, c = projection_slices(xbc, proj, nheads)
        ssd.run(
            x=x,
            dt=dt,
            A=a,
            B=b,
            C=c,
            D=d,
            dt_bias=bias,
            dt_softplus=True,
            initial_states=init,
            cu_seqlens=cu,
            return_final_states=True,
            out=out,
        )

    def ref(xbc, proj, a, d, bias, out, init, cu, seq_idx, ci, co):
        x, dt, b, c = projection_slices(xbc, proj, nheads)
        mamba_chunk_scan_combined(
            x,
            dt,
            a,
            b,
            c,
            CHUNK,
            D=d,
            dt_bias=bias,
            dt_softplus=True,
            initial_states=init,
            seq_idx=seq_idx,
            chunk_indices=ci,
            chunk_offsets=co,
            cu_seqlens=cu,
            out=out,
            return_final_states=False,
            return_varlen_states=True,
            state_dtype=torch.float32,
        )

    return spec, ref, args


def build(form, t, nheads, seqs, seed):
    """Returns (specialized_fn, reference_fn, args): both take ``args``."""
    if form == "views":
        return build_views(t, nheads, seqs, seed)
    p = make_inputs(t, nheads, seed)
    base = (p["x"], p["dt"], p["A"], p["B"], p["C"], p["D"], p["dt_bias"], p["out"])
    stateful = form != "plain"
    ssd = SSDCombined(
        chunk_size=CHUNK,
        nheads=nheads,
        headdim=HD,
        dstate=DS,
        ngroups=NG,
        has_initial_states=stateful,
        state_dtype=torch.float32,
        backend="specialized",
    )
    if form == "plain":

        def spec(x, dt, a, b, c, d, bias, out):
            ssd.run(
                x=x,
                dt=dt,
                A=a,
                B=b,
                C=c,
                D=d,
                dt_bias=bias,
                dt_softplus=True,
                return_final_states=False,
                out=out,
            )

        def ref(x, dt, a, b, c, d, bias, out):
            mamba_chunk_scan_combined(
                x,
                dt,
                a,
                b,
                c,
                CHUNK,
                D=d,
                dt_bias=bias,
                dt_softplus=True,
                out=out,
                return_final_states=False,
            )

        return spec, ref, base

    count = 1 if form == "state" else seqs
    lengths = split_lengths(t, count)
    cu, seq_idx, chunk_indices, chunk_offsets = varlen_metadata(lengths)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    initial = torch.randn(count, nheads, HD, DS, generator=gen).cuda()
    args = base + (initial, cu, seq_idx, chunk_indices, chunk_offsets)

    def spec(x, dt, a, b, c, d, bias, out, init, cu, seq_idx, ci, co):
        ssd.run(
            x=x,
            dt=dt,
            A=a,
            B=b,
            C=c,
            D=d,
            dt_bias=bias,
            dt_softplus=True,
            initial_states=init,
            cu_seqlens=cu if form == "packed" else None,
            return_final_states=True,
            out=out,
        )

    def ref(x, dt, a, b, c, d, bias, out, init, cu, seq_idx, ci, co):
        packed = form == "packed"
        mamba_chunk_scan_combined(
            x,
            dt,
            a,
            b,
            c,
            CHUNK,
            D=d,
            dt_bias=bias,
            dt_softplus=True,
            initial_states=init,
            # With initial states the reference needs its chunk tables even
            # for one sequence.
            seq_idx=seq_idx,
            chunk_indices=ci,
            chunk_offsets=co,
            cu_seqlens=cu if packed else None,
            out=out,
            return_final_states=not packed,
            return_varlen_states=packed,
            state_dtype=torch.float32,
        )

    return spec, ref, args


def median_ms(fn, args):
    times = bench_gpu_time(
        fn,
        dry_run_iters=5,
        repeat_iters=30,
        use_cuda_graph=True,
        cold_l2_cache=True,
        input_args=args,
    )
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nheads", type=int, nargs="+", default=[64, 128])
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[128, 256, 512, 1024, 2048, 4096, 8192, 16384],
    )
    parser.add_argument(
        "--form",
        nargs="+",
        default=["plain", "state", "packed", "views"],
        choices=["plain", "state", "packed", "views"],
    )
    parser.add_argument(
        "--seqs", type=int, default=4, help="sequences in the packed and views forms"
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None)
    cli = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"# {props.name}, {props.multi_processor_count} SMs, torch {torch.__version__}"
    )
    print(
        "| form | nheads | T | reference us | specialized us | reference / specialized |"
    )
    print("|---|---|---|---|---|---|")
    rows = []
    for form in cli.form:
        for nheads in cli.nheads:
            for t in cli.lengths:
                spec, ref, args = build(form, t, nheads, cli.seqs, seed=t + nheads)
                spec(*args)  # first call of each entry: JIT build, never under capture
                ref(*args)
                torch.cuda.synchronize()
                spec_ms, ref_ms = [], []
                for _ in range(cli.rounds):
                    ref_ms.append(median_ms(ref, args))
                    spec_ms.append(median_ms(spec, args))
                ref_us = statistics.median(ref_ms) * 1e3
                spec_us = statistics.median(spec_ms) * 1e3
                print(
                    f"| {form} | {nheads} | {t} | {ref_us:.1f} | {spec_us:.1f} "
                    f"| {ref_us / spec_us:.2f}x |",
                    flush=True,
                )
                rows.append(
                    dict(
                        form=form,
                        nheads=nheads,
                        T=t,
                        reference_us=ref_us,
                        specialized_us=spec_us,
                    )
                )
                del spec, ref, args
                torch.cuda.empty_cache()
    if cli.json is not None:
        cli.json.write_text(json.dumps(dict(device=props.name, rows=rows), indent=2))


if __name__ == "__main__":
    main()
