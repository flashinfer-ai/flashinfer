# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pool tensors' slot count (conv_state lines, state / k_hist / u_hist / g_hist slots) is a run-time extent of the
compiled code: one process runs the same (T, B, H) form on pools of three sizes (the third allocated after the second
is freed, as a framework reallocating its cache) with exactly one compile per kernel; every size gives the first
size's bytes and the last one a fresh launcher's; CUDA graphs re-captured on a reallocated pool compile nothing; a
slot-stride change compiles once more (strides stay compile-time constants) and computes the same bytes."""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, SCALE, bits, make_step

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from flashinfer.gdp_conv_replay_kernels import fused as fused_module
from flashinfer.gdp_conv_replay_kernels import op as op_module
from flashinfer.gdp_conv_replay_kernels import pair as pair_module

POOLS = ("conv_state", "state", "k_hist", "u_hist", "g_hist")
HEADS = 10


def _step(tokens, batch, layout, seed):
    ring = 2 * (8 + tokens) if layout == "banked" else 8 + 2 * tokens
    step = make_step(
        tokens, batch, HEADS, seed=seed, ring=ring, hist_layout=layout, flush_share=0.5
    )
    g = torch.Generator(device="cuda").manual_seed(seed)
    z = (
        2.0 * torch.randn((batch * tokens, 64 * HEADS), generator=g, device="cuda")
    ).to(torch.bfloat16)
    weight = (1.0 + 0.5 * torch.randn(64 * HEADS, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    return step, z, weight


def _resized(bufs, extra, seed):
    """New pool tensors with `extra` more slots (lines): the original slots copied to the same indices, the new ones
    filled with random bytes (a reallocated cache)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for n, t in bufs.items():
        big = torch.empty(
            (t.shape[0] + extra,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device
        )
        flat = big.view(torch.int16 if t.element_size() == 2 else torch.int32)
        flat.copy_(
            torch.randint(
                -(2**14),
                2**14,
                flat.shape,
                generator=g,
                device=t.device,
                dtype=flat.dtype,
            )
        )
        big[: t.shape[0]] = t
        out[n] = big
    return out


def _call(step, bufs, fused, norm, z, weight, out):
    kw = dict(
        scale=SCALE,
        enable_pdl=True,
        fused=fused,
        zero_inactive_out=True,
        out=out,
        **step.layout_kwargs(),
    )
    if norm is not None:
        kw.update(gated_norm=(z, weight, 1e-5), gated_norm_placement=norm)
    gdp_kernels.gdp_conv_replay(*step.args(bufs), **kw)
    torch.cuda.synchronize()
    return out


def _compiled():
    return len(fused_module._COMPILED) + len(pair_module._COMPILED)


# Default: one fused (banked), one separate (canonical) and one norm-on (fused standalone, banked) case; the rest of
# the matrix with --full.
CASES = [
    (8, 16, True, "banked", None),
    (4, 64, False, "canonical", None),
    (4, 16, True, "banked", "standalone"),
    pytest.param(8, 4, True, "canonical", None, marks=pytest.mark.slow),
    pytest.param(3, 64, False, "banked", None, marks=pytest.mark.slow),
    pytest.param(4, 16, False, "canonical", "epilogue_lanes", marks=pytest.mark.slow),
    pytest.param(2, 8, True, "canonical", "epilogue_smem_rows", marks=pytest.mark.slow),
]


@GPU
@pytest.mark.parametrize("tokens,batch,fused,layout,norm", CASES)
def test_pool_resize_one_compile(tokens, batch, fused, layout, norm, monkeypatch):
    step, z, weight = _step(tokens, batch, layout, seed=7300 + tokens * 10 + batch)
    for module, name in (
        (fused_module, "_COMPILED"),
        (pair_module, "_COMPILED"),
        (op_module, "_LAUNCHERS"),
    ):
        monkeypatch.setattr(module, name, {})  # count this test's compiles from zero
    base = step.mutable()
    outs, results, sizes = [], [], (0, 37, 5)
    before = _compiled()
    held = None
    for i, extra in enumerate(sizes):
        if i == 2:
            held = bufs = (
                None  # free the second pool before allocating the third (a reallocation)
            )
            torch.cuda.empty_cache()
        bufs = (
            _resized(base, extra, seed=extra + 1)
            if extra
            else {n: t.clone() for n, t in base.items()}
        )
        filler = {n: t[base[n].shape[0] :].clone() for n, t in bufs.items()}
        out = torch.zeros(
            (batch, tokens, HEADS, 64), dtype=torch.bfloat16, device="cuda"
        )
        _call(step, bufs, fused, norm, z, weight, out)
        assert _compiled() == before + 1, (
            f"pool size +{extra}: {_compiled() - before} compiles"
        )
        for n in POOLS:
            assert torch.equal(bits(bufs[n][base[n].shape[0] :]), bits(filler[n])), (
                f"+{extra}: {n} beyond the pool"
            )
        outs.append(out)
        results.append({n: bufs[n][: base[n].shape[0]].clone() for n in POOLS})
        held = bufs
        if i < len(sizes) - 1:
            continue
        # the last size: a fresh launcher (empty in-process compile caches, no cached launcher; the kernel itself comes
        # from FlashInfer's disk cache where that is active, so this is not a fresh compile: test_compile_cache.py
        # checks that cache-loaded and compiled kernels write the same bytes) gives the same bytes
        fresh = (
            _resized(base, extra, seed=extra + 1)
            if extra
            else {n: t.clone() for n, t in base.items()}
        )
        fresh_out = torch.zeros_like(out)
        with monkeypatch.context() as m:
            m.setattr(fused_module, "_COMPILED", {})
            m.setattr(pair_module, "_COMPILED", {})
            m.setattr(op_module, "_LAUNCHERS", {})
            _call(step, fresh, fused, norm, z, weight, fresh_out)
        assert torch.equal(bits(out), bits(fresh_out)), (
            f"+{extra}: out vs a fresh launcher"
        )
        for n in POOLS:
            assert torch.equal(bits(bufs[n]), bits(fresh[n])), (
                f"+{extra}: {n} vs a fresh launcher"
            )
    del held
    for i in (1, 2):
        assert torch.equal(bits(outs[i]), bits(outs[0])), f"pool size {i}: out"
        for n in POOLS:
            assert torch.equal(bits(results[i][n]), bits(results[0][n])), (
                f"pool size {i}: {n}"
            )


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [(8, 8, True), pytest.param(4, 64, False, marks=pytest.mark.slow)],
)
def test_pool_resize_graph(tokens, batch, fused):
    """Capture on pool A, reallocate to pool B, capture again: no compile, and B's replay writes the eager bytes."""
    step, z, weight = _step(tokens, batch, "canonical", seed=7400 + batch)
    base = step.mutable()
    out = torch.zeros((batch, tokens, HEADS, 64), dtype=torch.bfloat16, device="cuda")

    def capture(bufs):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _call(
                step,
                {n: t.clone() for n, t in bufs.items()},
                fused,
                None,
                z,
                weight,
                torch.zeros_like(out),
            )
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gdp_kernels.gdp_conv_replay(
                *step.args(bufs),
                scale=SCALE,
                enable_pdl=True,
                fused=fused,
                zero_inactive_out=True,
                out=out,
                hist_layout="canonical",
            )
        return graph

    pool_a = {n: t.clone() for n, t in base.items()}
    graph_a = capture(pool_a)
    before = _compiled()
    del graph_a, pool_a
    pool_b = _resized(base, 29, seed=3)
    initial_b = {n: t.clone() for n, t in pool_b.items()}
    graph_b = capture(pool_b)
    assert _compiled() == before, "re-capture on a reallocated pool compiled"
    for n, t in pool_b.items():
        t.copy_(initial_b[n])
    out.zero_()
    graph_b.replay()
    torch.cuda.synchronize()
    replayed = (out.clone(), {n: t.clone() for n, t in pool_b.items()})
    eager = {n: t.clone() for n, t in initial_b.items()}
    eager_out = _call(step, eager, fused, None, z, weight, torch.zeros_like(out))
    assert torch.equal(bits(replayed[0]), bits(eager_out))
    for n in POOLS:
        assert torch.equal(bits(replayed[1][n]), bits(eager[n])), n


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [(8, 8, True), pytest.param(4, 64, False, marks=pytest.mark.slow)],
)
def test_slot_stride_change_recompiles(tokens, batch, fused, monkeypatch):
    """A pool with another slot stride (padded slots) is a new compile (strides are compile-time constants) and computes
    the dense pool's bytes."""
    step, z, weight = _step(tokens, batch, "canonical", seed=7500 + batch)
    for module, name in (
        (fused_module, "_COMPILED"),
        (pair_module, "_COMPILED"),
        (op_module, "_LAUNCHERS"),
    ):
        monkeypatch.setattr(
            module, name, {}
        )  # count this test's compiles from zero (also on a rerun)
    base = step.mutable()
    dense = {n: t.clone() for n, t in base.items()}
    dense_out = _call(
        step,
        dense,
        fused,
        None,
        z,
        weight,
        torch.zeros((batch, tokens, HEADS, 64), dtype=torch.bfloat16, device="cuda"),
    )
    before = _compiled()
    padded = {}
    for n, t in base.items():
        block = t[0].numel()
        pad = 16 // t.element_size() * 3
        storage = torch.full(
            (t.shape[0], block + pad), float("nan"), dtype=t.dtype, device=t.device
        )
        view = storage[:, :block].view((t.shape[0],) + tuple(t.shape[1:]))
        view.copy_(t)
        padded[n] = view
    padded_out = _call(
        step, padded, fused, None, z, weight, torch.zeros_like(dense_out)
    )
    assert _compiled() == before + 1
    assert torch.equal(bits(padded_out), bits(dense_out))
    for n in POOLS:
        assert torch.equal(bits(padded[n]), bits(dense[n])), n
