# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernels' FlashInfer CuTe DSL disk cache (host.compile_kernel): entry names, misses, hits in a later process,
invalidation, bytes of cache-loaded kernels and FLASHINFER_DISABLE_JIT, for every state dtype (the float8_e4m3fn
builds included). Runs where flashinfer.jit.cute_dsl_core is importable (the package
inside FlashInfer) and takes the keywords compile_kernel passes; skipped standalone or with an older FlashInfer, where
every kernel compiles in process.

Each GPU test runs worker processes (this file run as a script) on a private JIT directory: one with the disk cache
off (FLASHINFER_CUTE_DSL_DISABLE_CACHE=1: the in-process compile), one on an empty cache (misses: compile, export,
reload) and one on the filled cache (hits: load only). The workers run the cells of CELLS and save their outputs'
bytes, the per-cell first-call times and the number of disk-cache builds."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

core = pytest.importorskip(
    "flashinfer.jit.cute_dsl_core",
    reason="FlashInfer's CuTe DSL disk cache is not importable "
    "(standalone package: kernels compile in process)",
)

import cutlass  # noqa: E402

from fixtures import GPU, SCALE, bits, make_step  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import host  # noqa: E402

if host._disk_cache_core() is None:
    pytest.skip(
        "this FlashInfer's CuTe DSL disk cache predates the keywords the package passes "
        "(kernels compile in process)",
        allow_module_level=True,
    )

PKG = (
    host.__package__
)  # gdp_conv_replay_kernels, or flashinfer.gdp_conv_replay_kernels inside FlashInfer
CELLS = (
    "fused",
    "separate",
    "conv_gdp",
    "gated_rmsnorm",
    "materialize",
    "fp8_fused",
    "fp8_separate",
    "fp8_materialize",
)


def _rms_kernel_args(heads=10, stride=640):
    """A gated_rmsnorm kernel and its compile arguments, as op.gated_rmsnorm builds them (no GPU needed)."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_tensor
    from flashinfer.gdp_conv_replay_kernels.gated_norm import GatedRmsNormKernel

    n = cute.sym_int32()
    views = [
        make_fake_tensor(
            cutlass.BFloat16, (n, 64 * heads), (stride, 1), assumed_align=16
        )
        for _ in range(3)
    ]
    views.insert(
        2, make_fake_compact_tensor(cutlass.BFloat16, (64 * heads,), assumed_align=16)
    )
    return GatedRmsNormKernel(heads, 1e-5, True, 2), (*views, host.env_stream())


def _name(kernel, args, arch="sm_100a", ptxas=None, key=("gated_rmsnorm", (1, 2))):
    return host.disk_cache_name(key, kernel, arch, args, ptxas, True)


def test_entry_name_keys(monkeypatch):
    """The entry name is stable and changes with each compile input: the caller's key, the arch, the ptxas options
    (fused_ptxas_o2's "-O2"), the CuTe DSL version, the arguments' layouts, the kernel's attributes and its class's
    (a test's patched property)."""
    kernel, args = _rms_kernel_args()
    base = _name(kernel, args)
    assert base == _name(*_rms_kernel_args()) and base.startswith(
        "gated_rmsnorm_sm100a_"
    )
    assert _name(kernel, args, ptxas="-O2") != base
    assert _name(kernel, args, ptxas="-O2") == _name(kernel, args, ptxas="-O2")
    assert _name(kernel, args, arch="sm_103a") != base
    assert _name(kernel, args, key=("gated_rmsnorm", (1, 3))) != base
    assert _name(*_rms_kernel_args(stride=1280)) != base  # a compiled-in row stride
    assert _name(*_rms_kernel_args(heads=12)) != base
    with monkeypatch.context() as m:
        m.setattr(cutlass, "__version__", "4.99.0")
        assert _name(kernel, args) != base
    with monkeypatch.context() as m:
        m.setattr(
            type(kernel), "PATCHED_CONSTANT", 1, raising=False
        )  # a class attribute added / changed
        assert _name(kernel, args) != base
    with monkeypatch.context() as m:
        m.setattr(type(kernel), "__call__", lambda self, *a: None)
        assert _name(kernel, args) != base
    with monkeypatch.context() as m:
        m.setenv("CUTE_DSL_LINEINFO", "1")
        assert _name(kernel, args) != base
    with monkeypatch.context() as m:  # artifacts requested: compile in process
        m.setenv("CUTE_DSL_KEEP", "ptx")
        assert _name(kernel, args) is None
    assert _name(kernel, args) == base


def test_module_settings_in_entry_name(monkeypatch):
    """A package module setting read at trace time is in the entry name (host.module_settings): assigning it at run
    time (gdp_stages.FP8_L2_QV, which test_fp8.py sets to "demote"; FP8_STATIC_BATCH; conv.KQ_Q_FULL_RANGE) gives
    another entry, restoring it the same one. Launch records, compile caches and the host-only modules' state are not
    in it."""
    from flashinfer.gdp_conv_replay_kernels import conv, fused, gdp, gdp_stages, op

    kernel, args = _rms_kernel_args()
    base = _name(kernel, args)
    settings = {(m, n): v for m, n, v in host.module_settings()}
    assert settings[("gdp_stages", "FP8_L2_QV")] == gdp_stages.FP8_L2_QV
    assert ("fused", "LAST_LAUNCH") not in settings and (
        "op",
        "VALIDATE",
    ) not in settings
    for module, name, value in (
        (
            gdp_stages,
            "FP8_L2_QV",
            "demote" if gdp_stages.FP8_L2_QV != "demote" else "discard",
        ),
        (fused, "FP8_STATIC_BATCH", 4),
        (gdp, "FP8_STATIC_BATCH", 4),
        (conv, "KQ_Q_FULL_RANGE", not conv.KQ_Q_FULL_RANGE),
    ):
        with monkeypatch.context() as m:
            m.setattr(module, name, value)
            assert _name(kernel, args) not in (base, None), name
    with monkeypatch.context() as m:
        m.setattr(fused, "LAST_LAUNCH", {"tokens": 3})
        m.setattr(op, "VALIDATE", not op.VALIDATE)
        assert _name(kernel, args) == base
    assert _name(kernel, args) == base


def test_fused_ptxas_o2_entry():
    """A fused kernel with fused_ptxas_o2 gets "-O2" and an entry of its own (the knob is in the key)."""
    from flashinfer.gdp_conv_replay_kernels import fused

    make = lambda **kw: fused.FusedConvGdpKernel(
        30,
        True,
        False,
        heads=80,
        x_pitch=61760,  # noqa
        batch_plan=fused.fused_batch_plan(5120, 592, 7),
        conv_rows=12,
        pdl=True,
        resident_slots=592,
        tokens=7,
        ring_layout="banked",
        **kw,
    )
    on, off = make(knobs=(("fused_ptxas_o2", True),)), make()
    _, args = _rms_kernel_args()
    names = {
        _name(k, args, ptxas=k.ptxas_options, key=("fused", ())) for k in (on, off)
    }
    assert len(names) == 2 and None not in names
    assert on.ptxas_options == "-O2"
    # same kernel object and key, only the ptxas option differs
    assert _name(on, args, ptxas="-O2", key=("fused", ())) != _name(
        on, args, ptxas=None, key=("fused", ())
    )


def _fp8_fused_entry(**kw):
    """An FP8 fused build's entry point (fused.Fp8FusedEntry), as prepare_fused makes it (no GPU needed); `items` is
    B H, which picks the batch plan."""
    from flashinfer.gdp_conv_replay_kernels import fused

    kw = dict(dict(items=6400, q_attn_scale=128**-0.5, tokens=4), **kw)
    plan = fused.fused_batch_plan(
        kw.pop("items"), 592, kw["tokens"], fp8=dict(heads=80)
    )
    return fused.Fp8FusedEntry(
        fused.FusedConvGdpKernel(
            30,
            True,
            False,
            heads=80,
            x_pitch=61760,
            batch_plan=plan,
            conv_rows=12,
            pdl=True,
            resident_slots=592,
            ring_layout="banked",
            state_dtype="float8_e4m3fn",
            **kw,
        )
    )


def test_fp8_entry_name_keys():
    """An FP8 build has a disk-cache entry (no value without a stable description) whose name changes with each of
    its compile-time values: the batch plan (B 80 and B 96 are in the path-order table capacity 128, B 160 in 256),
    the attention scale (q_attn_scale), the scale fit, T; and it differs from the 16-bit build of the same kernel
    (another entry point). B itself is not in the name: B 80 and B 96 share the entry."""
    from flashinfer.gdp_conv_replay_kernels import fused

    _, args = _rms_kernel_args()
    key = ("fused", ())
    base = _name(_fp8_fused_entry(), args, key=key)
    assert base is not None and base == _name(_fp8_fused_entry(), args, key=key)
    assert _name(_fp8_fused_entry(items=7680), args, key=key) == base
    for kw in (
        dict(items=12800),
        dict(q_attn_scale=0.125),
        dict(fp8_scale_fit="lsq"),
        dict(tokens=3),
    ):
        assert _name(_fp8_fused_entry(**kw), args, key=key) not in (base, None), kw
    assert _name(_fp8_fused_entry().kernel, args, key=key) != base
    with pytest.MonkeyPatch.context() as m:
        m.setattr(fused.Fp8FusedEntry, "PATCHED_CONSTANT", 1, raising=False)
        assert _name(_fp8_fused_entry(), args, key=key) != base


def test_dsl_version_in_meta(tmp_path, monkeypatch):
    """FlashInfer's meta.json records the installed CuTe DSL stack (every nvidia-cutlass-dsl* distribution with its
    version, which is cutlass.__version__); a different stack makes the module's entries stale."""
    import importlib.metadata
    from flashinfer.jit import env as jit_env

    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setenv(
        "CUTE_DSL_ARCH", "sm_100a"
    )  # the compile arch without a device query (CPU-only hosts)
    spec = core.JitSpecCuteDsl(host.DISK_CACHE_MODULE, "x", lambda: None, "0" * 64)
    stack = spec.expected_meta["cute_dsl_version"]
    installed = importlib.metadata.version("nvidia-cutlass-dsl")
    assert (
        f"nvidia-cutlass-dsl=={installed}:" in stack
        and str(cutlass.__version__) == installed
    )
    assert spec.module_dir.parent == tmp_path
    assert spec.module_name == host.DISK_CACHE_MODULE
    assert spec.expected_meta["arch"] == "sm100a"


def test_key_files():
    """The key files: every package module but dispatch.py, and FlashInfer's tcgen05 helpers."""
    files = [Path(f) for f in host.disk_cache_key_files()]
    here = Path(host.__file__).resolve().parent
    assert {f.name for f in files if f.parent == here} == {
        p.name for p in here.glob("*.py")
    } - {"dispatch.py"}
    assert any(f.name == "_umma_helpers.py" for f in files) and all(
        f.is_file() for f in files
    )


# --- GPU: workers -----------------------------------------------------------------------------------------------------


def _worker_env(jit_dir, disabled=False, disable_jit=False):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    for name in ("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "FLASHINFER_DISABLE_JIT"):
        env.pop(name, None)
    if disabled:
        env["FLASHINFER_CUTE_DSL_DISABLE_CACHE"] = "1"
    if disable_jit:
        env["FLASHINFER_DISABLE_JIT"] = "1"
    env["GDP_CACHE_TEST_JIT_DIR"] = str(jit_dir)
    return env


def _run_worker(
    jit_dir, out, cells=CELLS, disabled=False, source_sha=None, disable_jit=False
):
    cmd = [sys.executable, __file__, PKG, str(out), ",".join(cells)] + (
        [source_sha] if source_sha else []
    )
    t = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=_worker_env(jit_dir, disabled, disable_jit),
        capture_output=True,
        text=True,
        timeout=3600,
    )
    wall = time.perf_counter() - t
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    result = json.loads(Path(f"{out}.json").read_text())
    result["wall"] = wall
    return result, torch.load(f"{out}.pt")


@GPU
def test_miss_hit_bytes(tmp_path):
    """Cache off vs miss (compile + export + reload) vs hit in a later process (load only, no build): the same
    bytes at every cell; the hit process builds nothing and its first calls are faster."""
    jit = tmp_path / "jit"
    off, off_out = _run_worker(jit, tmp_path / "off", disabled=True)
    assert off["builds"] == 0 and not jit.exists()
    miss, miss_out = _run_worker(jit, tmp_path / "miss")
    entries = sorted(p.name for p in jit.glob("*/*.o"))
    assert miss["builds"] == len(entries) == len(set(miss["names"])) > 0, (
        miss,
        entries,
    )
    # one module per export format (materialize: no TVM-FFI)
    assert sorted(p.name for p in jit.glob("*_cute_dsl")) == sorted(
        core.JitSpecCuteDsl(m, "test", lambda: None, "").module_dir_name
        for m in (host.DISK_CACHE_MODULE, host.DISK_CACHE_MODULE_PLAIN)
    )
    hit, hit_out = _run_worker(jit, tmp_path / "hit")
    assert not (off["errors"] or miss["errors"] or hit["errors"]), (
        off["errors"],
        miss["errors"],
        hit["errors"],
    )
    assert hit["builds"] == 0 and hit["names"] == miss["names"]
    assert sorted(p.name for p in jit.glob("*/*.o")) == entries
    for cell in CELLS:
        for name in off_out[cell]:
            assert torch.equal(off_out[cell][name], miss_out[cell][name]), (cell, name)
            assert torch.equal(off_out[cell][name], hit_out[cell][name]), (cell, name)
    print("\nfirst-call seconds per cell (off / miss / hit):")
    for cell in CELLS:
        print(
            f"  {cell:14s} {off['times'][cell]:8.2f} {miss['times'][cell]:8.2f} {hit['times'][cell]:8.2f}"
        )
    print(f"  process wall   {off['wall']:8.2f} {miss['wall']:8.2f} {hit['wall']:8.2f}")
    assert sum(hit["times"].values()) < 0.5 * sum(off["times"].values())


@GPU
def test_disable_jit(tmp_path):
    """FLASHINFER_DISABLE_JIT=1, 16-bit and float8_e4m3fn calls alike: on an empty cache the first kernel of each cell
    raises MissingJITCacheError (nothing compiles); after a process has filled the cache, a DISABLE_JIT process loads
    every kernel (no build) and writes the bytes of the filling process; with FLASHINFER_CUTE_DSL_DISABLE_CACHE=1 as
    well, kernels compile in process."""
    cells = ("separate", "fp8_fused", "fp8_separate", "fp8_materialize")
    jit = tmp_path / "jit"
    cold, _ = _run_worker(jit, tmp_path / "cold", cells=cells, disable_jit=True)
    assert cold["builds"] == 0 and cold["errors"] == dict.fromkeys(
        cells, "MissingJITCacheError"
    ), cold
    fill, fill_out = _run_worker(jit, tmp_path / "fill", cells=cells)
    assert fill["builds"] > 0 and not fill["errors"], fill
    warm, warm_out = _run_worker(jit, tmp_path / "warm", cells=cells, disable_jit=True)
    assert (
        warm["builds"] == 0 and not warm["errors"] and warm["names"] == fill["names"]
    ), warm
    for cell in cells:
        for name in fill_out[cell]:
            assert torch.equal(fill_out[cell][name], warm_out[cell][name]), (cell, name)
    both, _ = _run_worker(
        tmp_path / "jit2",
        tmp_path / "both",
        cells=("gated_rmsnorm",),
        disabled=True,
        disable_jit=True,
    )
    assert both["builds"] == 0 and not both["errors"]


@GPU
def test_source_change_invalidates(tmp_path):
    """A different source hash (an edited key file) makes the module stale: the next process rebuilds its kernels
    and the old entries are removed."""
    jit = tmp_path / "jit"
    first, _ = _run_worker(jit, tmp_path / "a", cells=("gated_rmsnorm",))
    assert first["builds"] == 1
    again, _ = _run_worker(jit, tmp_path / "b", cells=("gated_rmsnorm",))
    assert again["builds"] == 0
    edited, _ = _run_worker(
        jit, tmp_path / "c", cells=("gated_rmsnorm",), source_sha="e" * 64
    )
    assert edited["builds"] == 1 and edited["names"] == first["names"]
    meta = json.loads(next(jit.glob("*/meta.json")).read_text())
    assert meta["source_sha256"] == "e" * 64
    # the real sources are stale now: rebuilt once more
    back, _ = _run_worker(jit, tmp_path / "d", cells=("gated_rmsnorm",))
    assert back["builds"] == 1


def test_source_hash_follows_content(tmp_path):
    """FlashInfer's source hash of the key files changes with any byte of them."""
    from flashinfer.jit._cute_dsl_source import _hash_source_files

    copies = []
    for f in host.disk_cache_key_files():
        c = tmp_path / Path(f).name
        c.write_bytes(Path(f).read_bytes())
        copies.append(str(c))
    before = _hash_source_files(tuple(copies))
    with open(copies[0], "a") as fh:
        fh.write("\n# edit\n")
    assert _hash_source_files(tuple(copies)) != before


# --- the worker (this file run as a script) ----------------------------------------------------------------------------


def _cell_outputs(cell, pkg):
    """Run one cell: returns {name: raw bits on the host} of everything it writes."""
    kernels = sys.modules[pkg]
    tokens, batch, heads = {"fused": (4, 8, 10), "separate": (3, 9, 10)}.get(
        cell, (4, 8, 10)
    )
    if cell in ("fp8_fused", "fp8_separate"):
        from fixtures import fp8_bufs, run8

        step = make_step(tokens, batch, 8, seed=13, flush_share=0.5)
        bufs = fp8_bufs(step)
        out = run8(step, bufs, fused=cell == "fp8_fused", zero_inactive_out=True)
        return {"out": bits(out), **{n: bits(t) for n, t in bufs.items()}}
    if cell in ("fused", "separate"):
        ring = 2 * (8 + tokens)
        step = make_step(
            tokens,
            batch,
            heads,
            seed=11 * tokens + batch,
            ring=ring,
            hist_layout="banked",
        )
        g = torch.Generator(device="cuda").manual_seed(7)
        z = step.proj[:, : 64 * heads]
        z.copy_(
            (2.0 * torch.randn(z.shape, generator=g, device="cuda")).to(torch.bfloat16)
        )
        weight = (1.0 + 0.5 * torch.randn(64 * heads, generator=g, device="cuda")).to(
            torch.bfloat16
        )
        bufs = step.mutable()
        out = torch.full(
            (batch, tokens, heads, 64),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        # fused: the epilogue norm; separate: the standalone norm kernel after the pair
        placement = "epilogue_lanes" if cell == "fused" else "standalone"
        kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            out=out,
            zero_inactive_out=True,
            fused=cell == "fused",
            gated_norm=(z, weight, 1e-5),
            gated_norm_placement=placement,
            **step.layout_kwargs(),
        )
        return {"out": bits(out), **{n: bits(t) for n, t in bufs.items()}}
    if cell == "conv_gdp":
        conv, gdp = sys.modules[f"{pkg}.conv"], sys.modules[f"{pkg}.gdp"]
        step = make_step(tokens, batch, heads, seed=5, ring=8 + 2 * tokens)
        conv_state, k_hist = step.conv_state.clone(), step.k_hist.clone()
        # sentinel-filled: the conv stores no Q / V for padding rows and tokens >= valid_len, and the rows it leaves
        # are compared across processes
        q_buf = torch.full(
            (batch, heads, tokens, 128),
            float("nan"),
            dtype=torch.float16,
            device="cuda",
        )
        v_buf = torch.full(
            (batch, heads, tokens, 192),
            float("nan"),
            dtype=torch.float16,
            device="cuda",
        )
        log_alpha = torch.full(
            (batch, tokens, heads), float("nan"), dtype=torch.float32, device="cuda"
        )
        beta = torch.full(
            (batch, tokens, heads, 3), float("nan"), dtype=torch.float32, device="cuda"
        )
        a_log, dt_bias = (
            step.gate_params[0].contiguous(),
            step.gate_params[1].contiguous(),
        )
        conv.run_conv(
            step.x,
            step.conv_weight,
            conv_state,
            q_buf,
            k_hist,
            v_buf,
            step.state_indices,
            step.conv_state_indices,
            step.ring_start,
            step.hist_len,
            step.valid_len,
            scale=SCALE,
            tokens=tokens,
            pdl_wait=False,
            trigger="none",
            a_log=a_log,
            dt_bias=dt_bias,
            log_alpha=log_alpha,
            beta=beta,
            silu="tanh",
        )
        state, u_hist, g_hist = (
            step.state.clone(),
            step.u_hist.clone(),
            step.g_hist.clone(),
        )
        out = torch.full(
            (batch, tokens, heads, 64),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
        diag = torch.zeros(
            (batch, tokens, heads, 3, 64), dtype=torch.float32, device="cuda"
        )
        gdp.run_gdp(
            q_buf.permute(0, 2, 1, 3),
            v_buf.view(batch, heads, tokens, 3, 64).permute(0, 2, 1, 3, 4),
            log_alpha,
            beta,
            state,
            step.state_indices,
            out,
            diag,
            k_hist,
            u_hist,
            g_hist,
            step.hist_len,
            step.ring_start,
            step.valid_len,
            step.seed,
        )
        return {
            n: bits(t)
            for n, t in (
                ("q", q_buf),
                ("v", v_buf),
                ("log_alpha", log_alpha),
                ("beta", beta),
                ("conv_state", conv_state),
                ("k_hist", k_hist),
                ("out", out),
                ("state", state),
                ("u_hist", u_hist),
                ("g_hist", g_hist),
            )
        }
    if cell == "gated_rmsnorm":
        g = torch.Generator(device="cuda").manual_seed(3)
        x, z = (
            torch.randn((300, heads, 64), generator=g, device="cuda").to(torch.bfloat16)
            for _ in range(2)
        )
        weight = torch.randn(64 * heads, generator=g, device="cuda").to(torch.bfloat16)
        return {"out": bits(kernels.gdp_gated_rmsnorm(x, z, weight, 1e-5))}
    assert cell in ("materialize", "fp8_materialize")
    ring = kernels.hist_slots(tokens, "banked")  # S slots per bank
    rows = kernels.conv_state_rows(tokens)
    pool = 2 * batch + 4
    step = make_step(
        tokens,
        batch,
        heads,
        seed=9,
        ring=2 * ring,
        conv_rows=rows,
        pool=pool,
        ring_start_max=kernels.ring_start_modulus(ring, rows, "banked"),
        hist_layout="banked",
        flush_share=0.5,
    )
    fp8 = cell == "fp8_materialize"
    if fp8:
        from fixtures import fp8_bufs

        bufs = fp8_bufs(step)
        bufs.pop("k_scale")
    else:
        bufs = step.mutable()
    bufs["conv_state"] = bufs["conv_state"][:pool].contiguous()
    slots = step.state_indices
    used = set(slots.tolist())
    free = [s for s in range(pool) if s not in used][:batch]
    src = slots.view(1, batch).contiguous()  # padding rows (-1) are skipped
    dst = torch.tensor(free, dtype=torch.int32, device="cuda").view(1, batch)
    active = torch.arange(batch, dtype=torch.int32, device="cuda")
    tables = kernels.gdp_conv_replay_materialize_tables(
        *([bufs[n]] for n in ("state", "k_hist", "u_hist", "g_hist", "conv_state"))
    )
    scales = (
        kernels.gdp_conv_replay_materialize_scale_tables(
            [bufs["state_scale"]], [bufs["u_scale"]]
        )._asdict()
        if fp8
        else {}
    )
    kernels.gdp_conv_replay_materialize(
        *tables,
        src,
        dst,
        step.ring_start,
        step.hist_len.clone(),
        active,
        None,
        num_heads=heads,
        hist_slots=ring,
        conv_rows=rows,
        state_dtype=bufs["state"].dtype,
        hist_layout="banked",
        hist_bank=step.hist_bank,
        stochastic_rounding="none",
        **scales,
    )
    return {n: bits(t) for n, t in bufs.items()}


def _worker(pkg, out, cells, source_sha=None):
    import importlib
    from flashinfer.jit import env as jit_env

    jit_env.FLASHINFER_JIT_DIR = Path(os.environ["GDP_CACHE_TEST_JIT_DIR"])
    importlib.import_module(pkg)
    host_module = sys.modules[f"{pkg}.host"]
    for sub in ("conv", "gdp"):
        importlib.import_module(f"{pkg}.{sub}")
    if source_sha:  # as if a key file had been edited
        host_module._disk_cache_sources.cache_clear()
        files = host_module.disk_cache_key_files()
        host_module._disk_cache_sources = lambda: dict(
            extra_key_files=files, source_sha256=source_sha
        )
    builds, names = [0], []
    build, init = core.JitSpecCuteDsl.build, core.JitSpecCuteDsl.__init__

    def counted_build(self):
        builds[0] += 1
        return build(self)

    def recorded_init(self, module_name, kernel_name, *args, **kw):
        names.append(kernel_name)
        return init(self, module_name, kernel_name, *args, **kw)

    core.JitSpecCuteDsl.build, core.JitSpecCuteDsl.__init__ = (
        counted_build,
        recorded_init,
    )
    outputs, times, errors = {}, {}, {}
    for cell in cells:
        torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            outputs[cell] = _cell_outputs(cell, pkg)
        except (
            core.MissingJITCacheError
        ) as e:  # FLASHINFER_DISABLE_JIT=1 and not in the cache
            errors[cell] = type(e).__name__
        torch.cuda.synchronize()
        times[cell] = time.perf_counter() - t
    torch.save(outputs, f"{out}.pt")
    Path(f"{out}.json").write_text(
        json.dumps(dict(builds=builds[0], names=names, times=times, errors=errors))
    )


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2], sys.argv[3].split(","), *(sys.argv[4:5]))
