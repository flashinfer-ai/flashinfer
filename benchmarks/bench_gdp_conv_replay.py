# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph benchmark of gdp_conv_replay across token counts T and batch sizes B.

For each (T, B) it reports three timings:
  op     the op alone;
  layer  an in_proj-shaped NVFP4 GEMM followed by the op, from the GEMM's start to the op's end;
  GEMM   the in_proj GEMM alone.
The GEMM maps the hidden width D (--hidden) to 772 H columns and writes the op's x / ab buffer (BF16); its weight is
[772 H, D], as nn.Linear's. For an odd H the weight gets four zero rows (772 H + 4 columns), the padding the op needs
for a 16-B row stride. --inproj nvfp4 (default): W4A4 NVFP4 through flashinfer.mm_fp4 (its default backend, else
its "cute-dsl" backend), the weight and the hidden activations quantized once, outside the timed graphs (as if the
activation quant were fused into the preceding norm); if mm_fp4 does not run, the cell uses BF16 and says so (each
record's "inproj" names what ran). --inproj bf16: a BF16 torch.mm. Under PDL the op's first kernel launches while the
GEMM runs, so layer can be shorter than GEMM + op.

Per (T, B) the op is timed first, all draws in one block, after --iters warm-up iterations of the op alone (discarded;
as many as the block times), so it runs at the op's own sustained SM clock. Then layer, then GEMM: the GEMM draws far
more power than the op, and an op timed right after it would inherit a power-capped clock.

Each iteration (sample) is one replay of the arm's CUDA graph, timed from its first kernel's start to its last kernel's
end (CUPTI kernel records; no host launch overhead). Before every sample, warm-up included, and outside that interval,
the default timer (`cupti_bench`) prepares it:
  1. restore the tensors a step evolves (conv state, checkpoint, history buffers) from a copy taken before timing, and
     copy in the sample's hist_len draw, so every sample runs the same step on the same data;
  2. synchronize, reset the persisting L2 lines (cuCtxResetPersistingL2Cache, if cuda-python's driver bindings are
     importable: lines stored with an evict_last policy survive a flush), then flush L2 by reading a buffer of twice
     its size;
  3. synchronize and sleep on the host for 4 times the graph's wall time (a cooldown: the GPU's clock and power do not
     carry over from the previous sample).
layer and op are the mean over the hist_len draws (below) of each draw's median sample time; GEMM, which does not read
hist_len, is the median over all samples. --timer flashinfer uses flashinfer.testing.bench_gpu_time instead (CUPTI,
CUDA graphs, its own cold-L2 rule: an L2-sized buffer zeroed before each iteration; no restore, L2 reset or
cooldown); --timer auto (default) picks `cupti_bench` when cupti-python is importable, else that.

Workload: H heads (--heads), every request active with valid_len = T, history buffers of gdp_kernels.hist_slots(T) slots
(per bank) in the package's default layout. hist_len (P) is drawn i.i.d. per request from the stationary law of the
acceptance chain at T (no warm-up): flush iff P >= 9, P' = c after a flush and P + c otherwise, with the accepted count
c (verifier token included, 1 <= c <= T) i.i.d. per step from the one-parameter conditional-acceptance law

    P(c = k) = p^(k - 1) (1 - p) for k < T,   P(c = T) = p^(T - 1)

(p: the probability that the next draft token is accepted given the previous one was), a one-parameter geometric
acceptance law, p = ACCEPT_P = 0.778 by default (mean accepted length 3.9 at T8).
--draft-length D --mean-acceptance A instead fits p to a mean accepted length A (verifier token included, 1 <= A <=
D + 1) at D draft tokens, and uses that p at every T. P lies in
1 .. 8 + T (never 0); with the default p the flush share is 11 % at T1 (P uniform in 1..9), 19 % at T2, 28 % at T4, 34 %
at T8. --draws hist_len vectors are drawn (seeded, the same for every path and timer) and rotated across the iterations:
each draw is timed for iters / draws iterations and the reported time is the mean over draws of each draw's median (the
expected step cost under the workload law). Kernels are compiled and graphs captured before timing.

--state-dtype fp8 times the float8_e4m3fn state: the same inputs, with the checkpoint quantized by
host.quantize_state_e4m3 (fit "lsq", the op's default fp8_scale_fit), the K history rows by host.quantize_k_rows_kqfix
and the U history rows by host.quantize_rows_e4m3 (state_scale and u_scale are restored before every sample as well).
The op runs with its defaults (fp8_scale_fit "lsq", stochastic rounding from rand_seed). The default, fp16, is the
FP16 state.

  python benchmarks/bench_gdp_conv_replay.py --T 8 4 --batches 1 16 64 256
  python benchmarks/bench_gdp_conv_replay.py --T 8 --batches 64 --fused off      # the separate conv -> GDP pair
  python benchmarks/bench_gdp_conv_replay.py --T 1 3 --heads 24 --no-gated-norm   # without the gated RMSNorm
  python benchmarks/bench_gdp_conv_replay.py --T 3 --draft-length 2 --mean-acceptance 2.4   # another acceptance law
  python benchmarks/bench_gdp_conv_replay.py --T 8 4 2 1 --batches 1 16 64 256 --state-dtype fp8   # the FP8 state

By default, both layer and op timings include the gated RMSNorm: gated_norm=(proj[:, :64 H], w, 1e-5), the gate z
being the leading 64 H columns of the in_proj output. The dispatch places the norm in the epilogue or the standalone
kernel unless --gated-norm-placement forces one. --no-gated-norm times the op without the norm.

--gated-norm-compare also reports layer_sep and op_sep (op_sep timed right after op, layer_sep after layer). That arm
runs the norm-off plan, then launches gated_norm.GatedNormKernel on its own, without PDL. Its norm-off dispatch can
pick a different fused / separate family from the norm-on arm (dispatch.GATED_NORM_TABLE).

--baseline cake-verify (or cake, cake-snapshots) also times, right after op and the same way (same timer, per-sample
preparation, draws, iteration and warm-up counts), a baseline built from FlashInfer ops (and, for cake-verify, this
package's standalone norm kernel), and reports speedup = baseline / op:
  1. flashinfer.mamba.causal_conv1d_update on the same x view and conv weights, as a speculative multi-token update:
     cu_seqlens = (0, T, 2 T, ..., B T), num_accepted_tokens drawn per request from the same acceptance law (rotated
     with the draws), its own BF16 conv state [B + 1, channels, T + 2] (channel axis contiguous), the BF16 conv + SiLU
     output written to preallocated buffers. T = 1: one launch over the 704 H channels. T > 1: one launch per channel
     block, V [3, H, 64] | K [3, H, 128] | Q [H, 128], each into a dense buffer, so that cake reads k and v in place
     (one launch into a [B T, 704 H] buffer makes cake copy k and v, which measured slower);
  2. flashinfer.cake_gated_delta_product_mtp on views of the conv output and of ab (b, a), A_log / dt_bias =
     gate_params, num_householder 3, K 128 / V 64, scale 128^-0.5, in-kernel q / k L2 norm, lower_bound None, an FP16
     state pool [B, H, 64, 128] read at state_indices, output into a preallocated BF16 buffer. With the op's rand_seed
     it rounds the FP16 stores stochastically (Philox bits per element; the op uses one shared value per step),
     without one to nearest even.
Glue: views, except that at T > 1 cake copies b out of the in_proj rows (one small elementwise kernel inside cake's
call). Every kernel of both ops is inside the timed span.
"cake" writes the final state back to the read slot (every token committed; the cheapest cake call). "cake-snapshots"
also passes ssm_state_indices, writing the state after every token to its own slot of a [B T + B]-slot pool, the
form a speculative step needs to resume from any accepted length. Neither runs the gated RMSNorm; compare them with
--no-gated-norm for the same output.
"cake-verify" is the like-for-like baseline of a verify step with the norm (it needs the gated norm on): the snapshot
form at T > 1 (a verify step must be able to roll back to any accepted length) and the in-place form at T = 1 (one
token: nothing to roll back), followed by
  3. the gated RMSNorm on cake's output, in place, with the op's gate z and weight: this package's standalone norm
     kernel (gated_norm.GatedNormKernel, one launch, no PDL), as a stand-in for a framework's norm kernel.
Compare it with the op as dispatched, with the norm (the default). No baseline runs the op's history appends
(K / U / g), its replay of the P accepted history entries or its checkpoint flush. base_conv, base_cake (and, for
cake-verify, base_norm) time each launch alone (same rules).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

import flashinfer.gdp_conv_replay_kernels as gdp_kernels  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import dispatch  # noqa: E402
from flashinfer.gdp_conv_replay_kernels.conv_math import C_HEAD  # noqa: E402

HIDDEN = 10240  # default in_proj input width (--hidden); an example hidden size
SCALE = 128**-0.5
NORM_EPS = 1e-5  # the gated norm's eps
# in_proj output columns per head: [z (the gate, 64) | the conv channels (C_HEAD = 704) | b, a logits (3 + 1)].
Z_HEAD, AB_HEAD = 64, 4
PROJ_HEAD = Z_HEAD + C_HEAD + AB_HEAD


def proj_pitch(heads):
    """in_proj output row width: 772 H, plus 4 zero columns for an odd H (the op needs a 16-B row stride)."""
    return PROJ_HEAD * heads + (4 if heads % 2 else 0)


FLUSH_MIN = 9  # a request whose history is at least this long flushes it
# P(draft token i + 1 accepted | draft token i accepted) of the one-parameter geometric acceptance law, 0.778 by default
# (mean accepted length 3.9 at T8, verifier token included).
ACCEPT_P = 0.778
EVOLVED = (
    "conv_state",
    "state",
    "k_hist",
    "u_hist",
    "g_hist",
)  # the op arguments a step writes (out aside)


def fit_acceptance(draft_length, mean):
    """The conditional acceptance p whose law at `draft_length` draft tokens has mean accepted length `mean` (verifier
    token included, 1 <= mean <= draft_length + 1), and that law: (P(c = 1), ..., P(c = draft_length + 1)). Same
    fit as FlashInfer's ReplaySSM Markov benchmark (benchmarks/ssu_markov.py)."""
    if draft_length < 0 or not math.isfinite(mean) or not 1 <= mean <= draft_length + 1:
        raise ValueError("Require draft_length >= 0 and 1 <= mean <= draft_length + 1")
    low, high = 0.0, 1.0
    for _ in range(80):
        p = (low + high) / 2
        if sum(p**k for k in range(draft_length + 1)) < mean:
            low = p
        else:
            high = p
    p = 0.0 if mean == 1 else 1.0 if mean == draft_length + 1 else (low + high) / 2
    return p, accepted_law(draft_length + 1, p)


def accepted_law(tokens, p=ACCEPT_P):
    """P(c = k) for k = 1 .. T (T = tokens): p^(k - 1) (1 - p) for k < T and p^(T - 1) at k = T (every draft token
    accepted)."""
    return tuple(
        p ** (k - 1) * ((1 - p) if k < tokens else 1.0) for k in range(1, tokens + 1)
    )


def stationary_hist_len_law(tokens, p=ACCEPT_P, tol=1e-15, max_iter=100000):
    """Stationary law of hist_len P under the acceptance chain at T = tokens: probabilities for P = 0 .. 8 + T (P = 0
    has probability 0). Chain: c ~ accepted_law(T, p), i.i.d. per step; P' = c if P >= FLUSH_MIN else P + c.
    Iterates the lazy chain (I + M) / 2, which has the same stationary law and converges for the periodic T1 chain
    (every step accepts 1 token) as well."""
    accepted = dict(enumerate(accepted_law(tokens, p), 1))
    total = float(sum(accepted.values()))
    n_states = FLUSH_MIN + tokens
    pi = [0.0] + [1.0 / (n_states - 1)] * (n_states - 1)
    for _ in range(max_iter):
        nxt = [0.0] * n_states
        for p, m in enumerate(pi):
            if m:
                start = 0 if p >= FLUSH_MIN else p
                for c, n in accepted.items():
                    nxt[start + c] += m * n / total
        nxt = [0.5 * (a + b) for a, b in zip(pi, nxt, strict=True)]
        err = max(abs(a - b) for a, b in zip(pi, nxt, strict=True))
        pi = nxt
        if err < tol:
            return torch.tensor(pi, dtype=torch.float64)
    raise RuntimeError("stationary law did not converge")


def stationary_hist_len(batch, tokens, g, p=ACCEPT_P):
    """hist_len for `batch` requests, i.i.d. from the stationary law at T = tokens (acceptance p), drawn with
    generator g."""
    return torch.multinomial(
        stationary_hist_len_law(tokens, p), batch, replacement=True, generator=g
    )


def make_inputs(tokens, batch, heads, seed=0, accept_p=ACCEPT_P, fp8=False):
    """The op's keyword arguments for one step (default history layout) and the in_proj output buffer they view.
    fp8: the same values as a float8_e4m3fn state (E4M3 checkpoint, K and U history, with state_scale and u_scale)."""
    layout = gdp_kernels.op.DEFAULT_HIST_LAYOUT
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    channels, pitch = C_HEAD * heads, proj_pitch(heads)
    proj = (
        (0.3 * torch.randn((batch * tokens, pitch), generator=g))
        .to(torch.bfloat16)
        .to(dev)
    )
    weight = torch.rand((channels, 4), generator=g) - 0.5
    rows, ring = (
        gdp_kernels.conv_state_rows(tokens),
        gdp_kernels.hist_slots(tokens, layout),
    )
    slots = (
        (2, ring) if layout == "banked" else (ring,)
    )  # banked: two banks of S = hist_slots slots
    k = torch.randn((batch, heads, *slots, 3, 128), generator=g)
    i32 = lambda t: t.to(torch.int32).to(dev)  # noqa: E731
    args = dict(
        x=proj[:, Z_HEAD * heads : (Z_HEAD + C_HEAD) * heads],
        ab=proj[:, (Z_HEAD + C_HEAD) * heads : PROJ_HEAD * heads],
        conv_weight=(weight / weight.norm(dim=1, keepdim=True))
        .to(torch.bfloat16)
        .to(dev),
        conv_state=(0.3 * torch.randn((batch + 1, rows, channels), generator=g))
        .to(torch.bfloat16)
        .to(dev),
        conv_state_indices=i32(torch.arange(1, batch + 1)),
        gate_params=torch.stack(
            [
                -2.0 + 0.15 * torch.randn(heads, generator=g),
                torch.randn(heads, generator=g),
            ]
        )
        .float()
        .to(dev),
        state=(0.1 * torch.randn((batch, heads, 64, 128), generator=g)).half().to(dev),
        k_hist=(k / k.norm(dim=-1, keepdim=True)).half().to(dev),
        u_hist=(0.05 * torch.randn((batch, heads, *slots, 3, 64), generator=g))
        .half()
        .to(dev),
        g_hist=(-torch.rand((batch, heads, *slots), generator=g)).to(dev),
        state_indices=i32(torch.randperm(batch, generator=g)),
        ring_start=i32(
            torch.randint(
                0,
                gdp_kernels.ring_start_modulus(ring, rows, layout),
                (batch,),
                generator=g,
            )
        ),
        hist_len=i32(stationary_hist_len(batch, tokens, g, accept_p)),
        valid_len=i32(torch.full((batch,), tokens)),
        rand_seed=torch.randint(0, 2**32, (1,), generator=g, dtype=torch.int64).to(dev),
        hist_layout=layout,
    )
    if layout == "banked":
        args["hist_bank"] = i32(torch.randint(0, 2, (batch,), generator=g))
    if fp8:
        from flashinfer.gdp_conv_replay_kernels.host import (
            quantize_k_rows_kqfix,
            quantize_rows_e4m3,
            quantize_state_e4m3,
        )

        args["state"], args["state_scale"] = quantize_state_e4m3(
            args["state"], fit="lsq"
        )
        args["k_hist"] = quantize_k_rows_kqfix(args["k_hist"])[0]
        args["u_hist"], args["u_scale"] = quantize_rows_e4m3(args["u_hist"])
    return proj, args


def nvfp4_quantize(x, rows_per_chunk=8192):
    """x [M, K] (K % 16 == 0) -> (E2M1 values packed two per byte (element 2i in the low nibble) as uint8 [M, K / 2],
    E4M3 scales per 16 elements as uint8 in the 128x4 swizzled layout [ceil128(M), ceil4(K / 16)], the FP32 global
    scale gs = 448 * 6 / amax(x)): value = e2m1 * scale / gs. Plain torch (no JIT), once per tensor, outside timing."""
    m, k = x.shape
    gs = 448.0 * 6.0 / x.float().abs().amax().clamp(min=1e-12)
    packed = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((m, k // 16), dtype=torch.uint8, device=x.device)
    for r in range(0, m, rows_per_chunk):
        blocks = x[r : r + rows_per_chunk].float().view(-1, k // 16, 16)
        s8 = (blocks.abs().amax(-1) / 6.0 * gs).clamp(max=448.0).to(torch.float8_e4m3fn)
        s = s8.float().unsqueeze(-1)
        q = torch.where(s > 0, blocks * gs / s, torch.zeros_like(blocks)).clamp(
            -6.0, 6.0
        )
        a = q.abs()  # E2M1 magnitude index, round to nearest even
        idx = (
            (a > 0.25).int()
            + (a >= 0.75).int()
            + (a > 1.25).int()
            + (a >= 1.75).int()
            + (a > 2.5).int()
            + (a >= 3.5).int()
            + (a > 5.0).int()
        )
        codes = (idx | ((q < 0).int() << 3)).to(torch.uint8).view(blocks.shape[0], k)
        packed[r : r + rows_per_chunk] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[r : r + rows_per_chunk] = s8.view(torch.uint8)
    prow, pcol = -(-m // 128) * 128, -(-(k // 16) // 4) * 4
    padded = torch.zeros((prow, pcol), dtype=torch.uint8, device=x.device)
    padded[:m, : k // 16] = scales
    swizzled = (
        padded.view(prow // 128, 4, 32, pcol // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(prow, pcol)
        .contiguous()
    )
    return packed, swizzled, gs.reshape(1)


NVFP4_BACKENDS = [
    "auto",
    "cute-dsl",
]  # mm_fp4 backends to try, in order; one that fails is dropped for the run


def nvfp4_gemm(hidden, w_fp4, out):
    """(fn, backend): fn() runs out <- hidden @ w.T through flashinfer.mm_fp4; w_fp4 = nvfp4_quantize(w). hidden is
    quantized here, once. Backends: mm_fp4's default ("auto"), then "cute-dsl" (no CUDA JIT build), each tried once
    here; raises if none runs."""
    from flashinfer import mm_fp4

    a, a_sf, a_gs = nvfp4_quantize(hidden)
    b, b_sf, b_gs = w_fp4
    alpha = (1.0 / (a_gs * b_gs)).float()
    errors = []
    for backend in list(NVFP4_BACKENDS):

        def fn(backend=backend):
            mm_fp4(
                a,
                b.t(),
                a_sf,
                b_sf.t(),
                alpha,
                torch.bfloat16,
                out=out,
                backend=backend,
            )

        try:
            fn()
            torch.cuda.synchronize()
            return fn, backend
        except Exception as e:  # noqa: BLE001 (any failure: try the next backend)
            errors.append(f"{backend}: {type(e).__name__}: {str(e)[:150]}")
            NVFP4_BACKENDS.remove(backend)
    raise RuntimeError("; ".join(errors) or "no mm_fp4 backend left")


COOLDOWN = 4  # host sleep before each sample, in multiples of the graph's wall time


def cupti_bench(fn, iters=200, warmup=10, prepare=None):
    """Per-sample times (ms) of fn replayed from a CUDA graph: the span from the first kernel start to the last kernel
    end among the kernels that start inside the sample's host window. Before each sample (warm-up included; warm-up
    sample j counts as sample j % iters), outside the window: prepare(i) (the caller's input restoration; may be None),
    synchronize, the persisting-L2 reset (when cuda-python is importable), an L2 flush that reads 2 x L2 bytes,
    synchronize, and a host sleep of COOLDOWN x the graph's wall time."""
    from cupti import cupti

    try:
        from cuda.bindings import driver
    except ImportError:
        driver = None
    flush = torch.empty(
        2 * torch.cuda.get_device_properties(0).L2_cache_size // 8,
        dtype=torch.int64,
        device="cuda",
    )
    sink = torch.empty(1, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    t0 = time.perf_counter()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    gap = COOLDOWN * (time.perf_counter() - t0) / 5

    def prepare_sample(i):
        if prepare is not None:
            prepare(i)
        torch.cuda.synchronize()
        if driver is not None:
            (err,) = driver.cuCtxResetPersistingL2Cache()
            if int(err):
                raise RuntimeError(f"cuCtxResetPersistingL2Cache: {err}")
        torch.sum(flush, dim=0, keepdim=True, out=sink)  # read-evict flush
        torch.cuda.synchronize()
        time.sleep(gap)

    for j in range(warmup):
        prepare_sample(j % iters)
        graph.replay()
    torch.cuda.synchronize()
    records, windows = [], []
    cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
    cupti.activity_register_callbacks(
        lambda: (8 * 1024 * 1024, 0),
        lambda acts: records.extend(
            (a.start, a.end)
            for a in acts
            if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL
        ),
    )
    for i in range(iters):
        prepare_sample(i)
        start = cupti.get_timestamp()
        graph.replay()
        torch.cuda.synchronize()
        windows.append((start, cupti.get_timestamp()))
    cupti.activity_flush_all(0)
    cupti.activity_disable(cupti.ActivityKind.CONCURRENT_KERNEL)
    cupti.finalize()
    times = []
    for start, end in windows:
        mine = [r for r in records if start <= r[0] <= end]
        if not mine:
            raise RuntimeError("no kernel records in an iteration")
        times.append((max(r[1] for r in mine) - min(r[0] for r in mine)) / 1e6)
    return times


def flashinfer_bench(fn, iters=200, warmup=10):
    """bench_gpu_time's per-iteration times (ms): CUPTI, CUDA graph, its cold-L2 rule; no per-sample preparation."""
    from flashinfer.testing import bench_gpu_time

    return bench_gpu_time(
        fn,
        dry_run_iters=warmup,
        repeat_iters=iters,
        enable_cupti=True,
        use_cuda_graph=True,
        cold_l2_cache=True,
    )


def have_cupti():
    try:
        from cupti import cupti  # noqa: F401

        return True
    except ImportError:
        return False


def have_flashinfer_timer():
    try:
        from flashinfer.testing import bench_gpu_time  # noqa: F401

        return True
    except ImportError:
        return False


BASELINES = ("cake-verify", "cake", "cake-snapshots")
BASELINE_ARMS = ("baseline", "base_conv", "base_cake", "base_norm")
BASELINE_NOTE = {
    "cake": "flashinfer.mamba.causal_conv1d_update (speculative multi-token update, own BF16 conv state "
    "[B+1, channels, T+2]; T1: one launch, T>1: one launch each for V, K, Q into dense buffers) then "
    "flashinfer.cake_gated_delta_product_mtp (num_householder 3, FP16 pool, final state written back to "
    "the read slot) on views of the conv output and ab (T>1: cake copies b, one small kernel); no gated "
    "norm, no history append / replay / checkpoint flush",
    "cake-snapshots": "as cake, plus ssm_state_indices: the state after every token written to its own slot of a "
    "[B T + B]-slot FP16 pool (no end-of-sequence writeback)",
    "cake-verify": "as cake-snapshots at T>1 and as cake (in place) at T1, then the gated RMSNorm on cake's output "
    "(gdp_conv_replay_kernels.gated_norm standalone kernel, one launch, no PDL, the op's z and "
    "weight); no history append / replay / checkpoint flush",
}


def make_baseline(kind, args, tokens, batch, heads, accept_p, norm=None):
    """The --baseline arms: (dict name -> callable for "baseline" (conv then cake, then for cake-verify the norm),
    "base_conv", "base_cake" and (cake-verify) "base_norm";
    prepare(i, draws, per_draw), which restores the baseline's evolved tensors and copies in accepted-count draw
    i // per_draw; set_draw(d, draws); draw(), a fresh accepted-count draw). Every evolved tensor is the baseline's
    own; x, ab, conv_weight, gate_params, state_indices, conv_state_indices and rand_seed are the op's (read only).
    norm: (z, weight) of the op's gated norm, for cake-verify."""
    from flashinfer import cake_gated_delta_product_mtp
    from flashinfer.mamba import causal_conv1d_update

    dev, rows = "cuda", batch * tokens
    g = torch.Generator().manual_seed(5)
    cu_seqlens = (tokens * torch.arange(batch + 1, dtype=torch.int32)).to(dev)
    law = torch.tensor(accepted_law(tokens, accept_p), dtype=torch.float64)
    accepted = torch.empty(batch, dtype=torch.int32, device=dev)
    # T > 1: one conv launch per channel block (V 192 H | K 384 H | Q 128 H), each writing a dense [B T, block]
    # buffer. cake merges k's / v's token and Householder axes, which rows of a single [B T, 704 H] output cannot
    # provide: it would copy k and v (measured slower). T = 1: one launch over the 704 H channels (no copy needed).
    # Each launch has its own conv state [B + 1, channels, T + 2] with the channel axis contiguous.
    convs, states, blocks = [], [], {}
    split = (
        (("v", 0, 192), ("k", 192, 576), ("q", 576, 704))
        if tokens > 1
        else (("all", 0, C_HEAD),)
    )
    for name, lo, hi in split:
        width = (hi - lo) * heads
        state = (
            (0.3 * torch.randn((batch + 1, tokens + 2, width), generator=g))
            .to(torch.bfloat16)
            .to(dev)
        )
        state = state.transpose(1, 2)
        y = torch.empty((rows, width), dtype=torch.bfloat16, device=dev)
        convs.append(
            (
                args["x"][:, lo * heads : hi * heads],
                args["conv_weight"][lo * heads : hi * heads],
                state,
                y,
            )
        )
        states.append(state)
        blocks[name] = y
    if tokens == 1:
        y = blocks["all"]
        blocks = dict(
            v=y[:, : 192 * heads],
            k=y[:, 192 * heads : 576 * heads],
            q=y[:, 576 * heads :],
        )
    v = blocks["v"].view(batch, tokens, 3, heads, 64)
    k = blocks["k"].view(batch, tokens, 3, heads, 128)
    q = blocks["q"].view(batch, tokens, heads, 128)
    ab = args["ab"]
    b = ab[:, : 3 * heads].view(batch, tokens, 3, heads)
    a = ab[:, 3 * heads :].view(batch, tokens, heads)
    out = torch.empty((batch, tokens, heads, 64), dtype=torch.bfloat16, device=dev)
    snapshots = kind == "cake-snapshots" or (kind == "cake-verify" and tokens > 1)
    if snapshots:  # the read slots after B T snapshot slots; row b writes slot b T + t after token t
        pool = torch.cat(
            [
                torch.empty(
                    (rows, *args["state"].shape[1:]), dtype=torch.float16, device=dev
                ),
                args["state"].clone(),
            ]
        )
        read_slots = (rows + args["state_indices"]).to(torch.int32).contiguous()
        scatter = torch.arange(rows, dtype=torch.int32, device=dev).view(batch, tokens)
    else:
        pool, read_slots, scatter = args["state"].clone(), args["state_indices"], None
    initial = [(t, t.clone()) for t in (*states, pool)]
    A_log, dt_bias = args["gate_params"][0], args["gate_params"][1]

    def conv():
        for x, weight, state, y in convs:
            causal_conv1d_update(
                x,
                weight,
                state,
                args["conv_state_indices"],
                cu_seqlens=cu_seqlens,
                num_accepted_tokens=accepted,
                out=y,
            )

    def cake():
        cake_gated_delta_product_mtp(
            q,
            k,
            v,
            pool,
            read_slots,
            A_log,
            a,
            dt_bias,
            b,
            scale=SCALE,
            output=out,
            ssm_state_indices=scatter,
            rand_seed=args.get("rand_seed"),
            lower_bound=None,
        )

    norm_fn = (
        _separate_norm(out, norm[0], norm[1], args) if kind == "cake-verify" else None
    )

    def both():
        conv()
        cake()
        if norm_fn is not None:
            norm_fn()

    gen = torch.Generator().manual_seed(6)

    def draw():
        return (
            (torch.multinomial(law, batch, replacement=True, generator=gen) + 1)
            .to(torch.int32)
            .to(dev)
        )

    def set_draw(d, draws):
        for t, t0 in initial:
            t.copy_(t0)
        accepted.copy_(draws[d])

    def prepare(i, draws, per_draw):
        set_draw(i // per_draw, draws)

    accepted.copy_(draw())
    arms = dict(baseline=both, base_conv=conv, base_cake=cake) | (
        {} if norm_fn is None else dict(base_norm=norm_fn)
    )
    return arms, prepare, set_draw, draw


def _separate_norm(out, z, weight, args):
    """A launch of the standalone gated norm on its own (no PDL): out <- norm(out) in place."""
    from flashinfer.gdp_conv_replay_kernels import gated_norm
    from flashinfer.gdp_conv_replay_kernels.host import (
        compile_arch,
        compile_ffi,
        env_stream,
        ffi_views,
    )

    batch, tokens, heads, _ = out.shape
    kernel = gated_norm.GatedNormKernel(
        tokens,
        heads,
        eps=NORM_EPS,
        null_block_id=-1,
        pdl=False,
        lanes=gated_norm.lanes_for_rows(batch * tokens * heads),
    )
    tensors = (out, z, weight, args["valid_len"], args["state_indices"])
    fn = compile_ffi(
        kernel,
        compile_arch(torch.cuda.get_device_capability()),
        *ffi_views(tensors),
        env_stream(),
    )
    return lambda: fn(*tensors)


def main(argv=None):
    """Run the benchmark on `argv` (None: sys.argv); print the table and return one record per cell."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--T",
        type=int,
        nargs="+",
        default=[8, 4],
        help="draft lengths (tokens per request)",
    )
    ap.add_argument(
        "--batches", type=int, nargs="+", default=[1, 16, 64, 256], help="batch sizes B"
    )
    ap.add_argument(
        "--heads",
        type=int,
        default=80,
        help="GDP heads H (the dispatch keys on B x H items)",
    )
    ap.add_argument(
        "--hidden",
        type=int,
        default=HIDDEN,
        help=f"in_proj input width D of the layer timing's GEMM (default {HIDDEN}, an example hidden size)",
    )
    ap.add_argument(
        "--draft-length",
        type=int,
        default=None,
        help="with --mean-acceptance: the draft length D the mean is given at (T = D + 1 tokens)",
    )
    ap.add_argument(
        "--mean-acceptance",
        type=float,
        default=None,
        help="mean accepted tokens per step at --draft-length, verifier token included; fits the "
        f"conditional acceptance p used at every T (default: p = {ACCEPT_P})",
    )
    ap.add_argument(
        "--fused",
        choices=("auto", "on", "off"),
        default="auto",
        help="auto: the dispatch's choice; on / off: gdp_conv_replay's fused=True / False",
    )
    ap.add_argument(
        "--state-dtype",
        choices=("fp16", "fp8"),
        default="fp16",
        help="fp16: the FP16 state (default); fp8: the float8_e4m3fn state, with E4M3 K and U history",
    )
    ap.add_argument(
        "--no-pdl",
        action="store_true",
        help="launch without programmatic dependent launch",
    )
    ap.add_argument(
        "--iters",
        type=int,
        default=200,
        help="timed iterations per measurement (over all draws)",
    )
    ap.add_argument(
        "--draws",
        type=int,
        default=8,
        help="hist_len draws rotated across the iterations",
    )
    ap.add_argument(
        "--timer",
        choices=("auto", "flashinfer", "cupti"),
        default="auto",
        help="auto: the built-in CUPTI timer with per-sample preparation (cupti_bench) when cupti-python "
        "is importable, else flashinfer.testing.bench_gpu_time",
    )
    ap.add_argument(
        "--json", type=Path, default=None, help="write one record per (T, B)"
    )
    ap.add_argument(
        "--inproj",
        choices=("nvfp4", "bf16"),
        default="nvfp4",
        help="in_proj GEMM of the layer timing: nvfp4 (default; flashinfer.mm_fp4, BF16 if it cannot run) "
        "or bf16 (torch.mm)",
    )
    ap.add_argument(
        "--no-gated-norm",
        action="store_true",
        help="time the op without the gated RMSNorm (default: with it, the op + norm span)",
    )
    ap.add_argument(
        "--gated-norm-compare",
        action="store_true",
        help="also time the op + a separately launched norm (layer_sep / op_sep)",
    )
    ap.add_argument(
        "--baseline",
        choices=BASELINES,
        default=None,
        help="also time a FlashInfer conv (mamba.causal_conv1d_update) followed by "
        "cake_gated_delta_product_mtp the same way as op, and report speedup = baseline / op; "
        "cake-snapshots also writes the state after every token (ssm_state_indices); cake-verify "
        "(needs the gated norm) uses snapshots at T>1, in place at T1, and adds the standalone gated "
        "norm. No baseline has the history replay: see the module docstring",
    )
    ap.add_argument(
        "--gated-norm-placement",
        choices=("epilogue_lanes", "epilogue_smem_rows", "standalone"),
        default=None,
        help="force the norm's placement (default: the dispatch's)",
    )
    opts = ap.parse_args(argv)
    if opts.no_gated_norm and (opts.gated_norm_placement or opts.gated_norm_compare):
        ap.error(
            "--gated-norm-placement / --gated-norm-compare need the gated norm (drop --no-gated-norm)"
        )
    if opts.baseline and opts.state_dtype == "fp8":
        ap.error("--baseline runs the FP16 state (drop --state-dtype fp8)")
    if opts.baseline == "cake-verify" and opts.no_gated_norm:
        ap.error(
            "--baseline cake-verify includes the gated norm (drop --no-gated-norm)"
        )
    opts.gated_norm = (
        None if opts.no_gated_norm else "compare" if opts.gated_norm_compare else "on"
    )
    if (opts.draft_length is None) != (opts.mean_acceptance is None):
        ap.error("--draft-length and --mean-acceptance go together")
    accept_p = ACCEPT_P
    if opts.mean_acceptance is not None:
        try:
            accept_p = fit_acceptance(opts.draft_length, opts.mean_acceptance)[0]
        except ValueError as e:
            ap.error(str(e))
    if opts.hidden < 1:
        ap.error("--hidden must be >= 1")
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device")
    timer = (
        opts.timer
        if opts.timer != "auto"
        else ("cupti" if have_cupti() else "flashinfer")
    )
    fused = {"auto": None, "on": True, "off": False}[opts.fused]
    w_in = (
        torch.randn(
            (PROJ_HEAD * opts.heads, opts.hidden),
            generator=torch.Generator(device="cuda").manual_seed(3),
            device="cuda",
        )
        * (0.3 / opts.hidden**0.5)
    ).to(torch.bfloat16)
    w_in = torch.nn.functional.pad(
        w_in, (0, 0, 0, proj_pitch(opts.heads) - w_in.shape[0])
    )  # odd H: 4 zero rows
    w_fp4 = None
    if opts.inproj == "nvfp4":
        try:
            w_fp4 = nvfp4_quantize(w_in)
        except Exception as e:  # noqa: BLE001 (any failure of the optional NVFP4 path: fall back to BF16)
            print(
                f"note: the NVFP4 weight quantization did not run ({e}); every cell's in_proj is BF16 torch.mm",
                flush=True,
            )
    # the timing method as it runs: bench_gpu_time without cupti-python falls back to CUDA events and, for these
    # argument-less callables, gives up its cold-L2 flush
    method = (
        "CUPTI span, CUDA graph, restore, L2 reset + read flush, cooldown"
        if timer == "cupti"
        else "CUPTI span, CUDA graph, cold L2"
        if have_cupti()
        else "CUDA events, CUDA graph, warm L2 (no cupti-python)"
    )
    state_note = ", FP8 (float8_e4m3fn) state" if opts.state_dtype == "fp8" else ""
    print(
        f"{torch.cuda.get_device_name()}{state_note}, H {opts.heads}, hidden {opts.hidden}, in_proj {opts.inproj}, "
        f"timer {timer} "
        f"({method}), PDL {not opts.no_pdl}, stationary hist_len (acceptance p = "
        f"{accept_p:.6g}), {opts.draws} draws, mean over draws of the median of {opts.iters} iterations split across "
        f"them (us)"
    )
    norm_note = (
        ""
        if not opts.gated_norm
        else "  norm"
        + ("  layer/op with op + separate norm" if opts.gated_norm == "compare" else "")
    )
    base_note = (
        ""
        if not opts.baseline
        else (
            f"  {'baseline':>9} {'b.conv':>8} {'b.cake':>8}"
            + (f" {'b.norm':>8}" if opts.baseline == "cake-verify" else "")
            + f" {'speedup':>7}"
        )
    )
    if opts.baseline:
        print(
            f"baseline {opts.baseline}: {BASELINE_NOTE[opts.baseline]}; speedup = baseline / op"
        )
    print(
        f"{'T':>2} {'B':>5} {'items':>6} {'path':>8} {'layer':>9} {'op':>9}  {'GEMM alone':>10}{base_note}"
        f"{norm_note}"
    )
    records = []
    for tokens in opts.T:
        for batch in opts.batches:
            proj, args = make_inputs(
                tokens,
                batch,
                opts.heads,
                accept_p=accept_p,
                fp8=opts.state_dtype == "fp8",
            )
            hidden = torch.randn((batch * tokens, opts.hidden), device="cuda").to(
                torch.bfloat16
            )
            out = torch.empty(
                (batch, tokens, opts.heads, 64), dtype=torch.bfloat16, device="cuda"
            )
            norm_kw = {}
            if opts.gated_norm:
                w_norm = (
                    1.0
                    + 0.1
                    * torch.randn(
                        64 * opts.heads,
                        generator=torch.Generator(device="cuda").manual_seed(4),
                        device="cuda",
                    )
                ).to(torch.bfloat16)
                norm_kw = dict(
                    gated_norm=(proj[:, : Z_HEAD * opts.heads], w_norm, NORM_EPS),
                    gated_norm_placement=opts.gated_norm_placement,
                )
            plan = dispatch.select_kernels(
                tokens,
                batch,
                opts.heads,
                torch.device("cuda"),
                fused=fused,
                hist_layout=args["hist_layout"],
                gated_norm=None
                if not opts.gated_norm
                else opts.gated_norm_placement or True,
                fp8=opts.state_dtype == "fp8",
            )

            def op():
                gdp_kernels.gdp_conv_replay(
                    **args,
                    scale=SCALE,
                    out=out,
                    enable_pdl=not opts.no_pdl,
                    fused=fused,
                    **norm_kw,
                )

            separate_norm = None
            if opts.gated_norm == "compare":
                separate_norm = _separate_norm(
                    out, proj[:, : 64 * opts.heads], norm_kw["gated_norm"][1], args
                )

            def op_then_norm():
                gdp_kernels.gdp_conv_replay(
                    **args,
                    scale=SCALE,
                    out=out,
                    enable_pdl=not opts.no_pdl,
                    fused=fused,
                )
                separate_norm()

            def layer_then_norm():
                gemm()
                op_then_norm()

            gemm, inproj = None, "bf16"
            if w_fp4 is not None:
                try:
                    gemm, backend = nvfp4_gemm(hidden, w_fp4, proj)
                    inproj = f"nvfp4 {backend}"
                except Exception as e:  # noqa: BLE001 (any failure of the optional NVFP4 path: fall back to BF16)
                    print(
                        f"note: T{tokens} B{batch}: flashinfer.mm_fp4 did not run ({e}); this cell's in_proj is "
                        "BF16 torch.mm",
                        flush=True,
                    )
            if gemm is None:

                def gemm():
                    torch.mm(hidden, w_in.t(), out=proj)

            def layer():
                gemm()
                op()

            g = torch.Generator().manual_seed(1)
            draws = [
                stationary_hist_len(batch, tokens, g, accept_p).to(torch.int32).cuda()
                for _ in range(opts.draws)
            ]
            per_draw = max(1, -(-opts.iters // opts.draws))
            for _ in range(2):  # compile and warm up outside the captures
                layer()
            torch.cuda.synchronize()
            arms = [("op", op)] + (
                [("op_sep", op_then_norm)] if separate_norm is not None else []
            )
            if opts.baseline:  # timed right after the op, with the op's warm-up rule
                base_fns, base_prepare, base_set_draw, base_draw = make_baseline(
                    opts.baseline,
                    args,
                    tokens,
                    batch,
                    opts.heads,
                    accept_p,
                    norm=(proj[:, : Z_HEAD * opts.heads], norm_kw["gated_norm"][1])
                    if norm_kw
                    else None,
                )
                base_draws = [base_draw() for _ in range(opts.draws)]
                base_fns["baseline"]()  # compile outside the captures
                torch.cuda.synchronize()
                arms += [
                    (name, base_fns[name]) for name in BASELINE_ARMS if name in base_fns
                ]
            arms += [("layer", layer)] + (
                [("layer_sep", layer_then_norm)] if separate_norm is not None else []
            )
            if separate_norm is not None:
                layer_then_norm()
            initial = {
                k: args[k].clone()
                for k in EVOLVED + ("state_scale", "u_scale")
                if k in args
            }

            def prepare(i):
                """Sample i: the step's initial tensors and draw i // per_draw (the graphs read hist_len)."""
                for k, t in initial.items():
                    args[k].copy_(t)
                args["hist_len"].copy_(draws[i // per_draw])

            med = {}
            for (
                name,
                fn,
            ) in arms:  # one block per arm, all draws; the op (and baseline) arms first
                # op, baseline: as many warm-up samples as they time, so the clock settles at the arm's own duty cycle
                is_base = name in BASELINE_ARMS
                warmup = opts.iters if name.startswith("op") or is_base else 10
                if timer == "cupti":
                    prep = (
                        (lambda i: base_prepare(i, base_draws, per_draw))
                        if is_base
                        else prepare
                    )
                    t = cupti_bench(fn, per_draw * len(draws), warmup, prep)
                    times = [
                        statistics.median(t[d * per_draw : (d + 1) * per_draw])
                        for d in range(len(draws))
                    ]
                else:
                    times = []
                    for d, hist in enumerate(draws):
                        if is_base:
                            base_set_draw(d, base_draws)
                        else:
                            args["hist_len"].copy_(hist)
                        times.append(
                            statistics.median(
                                flashinfer_bench(fn, per_draw, warmup if d == 0 else 10)
                            )
                        )
                med[name] = 1e3 * statistics.fmean(times)
            bench = cupti_bench if timer == "cupti" else flashinfer_bench
            med["gemm"] = 1e3 * statistics.median(bench(gemm, opts.iters))
            rec = dict(
                T=tokens,
                B=batch,
                H=opts.heads,
                state_dtype=opts.state_dtype,
                hidden=opts.hidden,
                inproj=inproj,
                items=batch * opts.heads,
                path="fused" if plan.fused else "separate",
                timer=timer,
                draws=opts.draws,
                accept_p=accept_p,
                flush_share=float(
                    sum(float((d >= FLUSH_MIN).float().mean()) for d in draws)
                    / len(draws)
                ),
                layer_us=med["layer"],
                op_us=med["op"],
                gemm_us=med["gemm"],
                plan=dict(
                    fused=plan.fused,
                    conv=dict(plan.conv),
                    gdp=dict(plan.gdp),
                    knobs=dict(plan.knobs),
                    gated_norm=plan.gated_norm,
                ),
                **({k + "_us": med[k] for k in ("layer_sep", "op_sep") if k in med}),
            )
            if opts.baseline:
                rec.update(
                    baseline=opts.baseline,
                    baseline_us=med["baseline"],
                    baseline_conv_us=med["base_conv"],
                    baseline_cake_us=med["base_cake"],
                    speedup=med["baseline"] / med["op"],
                    **(
                        {"baseline_norm_us": med["base_norm"]}
                        if "base_norm" in med
                        else {}
                    ),
                    baseline_snapshots=opts.baseline == "cake-snapshots"
                    or (opts.baseline == "cake-verify" and tokens > 1),
                    baseline_includes=BASELINE_NOTE[opts.baseline],
                    baseline_rounding="FP16 stores: Philox stochastic rounding (rand_seed)"
                    if args.get("rand_seed") is not None
                    else "FP16 stores: round to nearest even",
                )
            records.append(rec)
            extra = (
                ""
                if not opts.gated_norm
                else f"  {plan.gated_norm}"
                + (
                    f"  {med['layer_sep']:9.2f} {med['op_sep']:9.2f}"
                    if "layer_sep" in med
                    else ""
                )
            )
            if opts.baseline:
                extra = (
                    f"  {med['baseline']:9.2f} {med['base_conv']:8.2f} {med['base_cake']:8.2f} "
                    + (f"{med['base_norm']:8.2f} " if "base_norm" in med else "")
                    + f"{rec['speedup']:6.2f}x"
                ) + extra
            print(
                f"{tokens:>2} {batch:>5} {rec['items']:>6} {rec['path']:>8} {rec['layer_us']:9.2f} "
                f"{rec['op_us']:9.2f}  {rec['gemm_us']:10.2f}{extra}",
                flush=True,
            )
    if opts.json:
        opts.json.write_text(
            json.dumps(
                dict(args=vars(opts) | dict(json=str(opts.json)), records=records),
                indent=1,
            )
            + "\n"
        )
    return records


if __name__ == "__main__":
    main()
