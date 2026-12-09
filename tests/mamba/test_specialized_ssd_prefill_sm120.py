"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Tests for the "specialized" SM120 backend of ``SSDCombined`` (the
agent-generated Mamba2 SSD chunk-scan prefill kernel: chunk_size=128,
headdim=64, dstate=128, ngroups=8, bf16 io, dt_softplus, no z; one or more
packed sequences with optional per-sequence initial and final states).

On SM120 the stock backends refuse the arch outright, so the dispatch tests
verify fail-closed semantics: auto constructs the specialized backend
exactly on its dispatch surface and keeps today's refusal everywhere else;
an explicitly selected backend is never silently swapped; the kill switch
restores the refusal. Numeric correctness is checked against a sequential
fp64 reference recurrence, plus a CUDA-graph capture/replay smoke.

Accuracy policy. The backend must (i) never round the carried SSM state to
a single bf16 image where a later row reads it, and (ii) never be less
accurate than the reference chunk scan in ``triton_reference/ssd_combined.py``
(``mamba_chunk_scan_combined``).  Tests that the reference also passes, and
every carried-state test, assert an absolute bound against the fp64
recurrence.  Inputs on which the reference itself is wrong by most of the
output peak assert ``error <= reference error * (1 + margin)`` instead, with
the reference run in the test when Triton is importable and a recorded
reference error otherwise; each such test says why.
"""

import math

import pytest
import torch
import torch.nn.functional as F


def _is_sm120_exactly():
    # Check the device the suite actually runs on (the current device, which
    # every DEVICE="cuda" tensor resolves to), not ordinal 0.
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 0)


def _has_min_cuda_toolkit():
    # Require the actual nvcc the JIT build uses: get_cuda_version() falls
    # back to torch.version.cuda when nvcc is absent, which would enable
    # these JIT tests on a host that cannot compile the module.  The Ninja
    # build honors FLASHINFER_NVCC, so probe the same compiler it selects.
    import os
    import re
    import subprocess

    from packaging.version import Version

    nvcc = os.environ.get("FLASHINFER_NVCC")
    if nvcc is None:
        from flashinfer.jit.cpp_ext import get_cuda_path

        try:
            nvcc = os.path.join(get_cuda_path(), "bin", "nvcc")
        except (FileNotFoundError, RuntimeError):
            return False
    try:
        txt = subprocess.check_output([nvcc, "--version"], text=True)
    except FileNotFoundError:
        if "FLASHINFER_NVCC" in os.environ:
            raise
        return False
    match = re.search(r"release (\d+\.\d+),", txt)
    if match is None:
        raise ValueError(f"Unrecognized {nvcc} --version output: {txt}")
    return Version(match[1]) >= Version("13.3")


pytestmark = [
    pytest.mark.skipif(
        not _is_sm120_exactly(),
        reason="the specialized SSD prefill backend is SM120-only",
    ),
]


# Only the tests that actually launch the kernel JIT-build the sm_120a
# module; the construction/refusal tests run without a toolkit.
@pytest.fixture(scope="module")
def _launch_toolkit():
    if not _has_min_cuda_toolkit():
        pytest.skip("the specialized backend requires a CUDA >= 13.3 toolkit")


requires_toolkit = pytest.mark.usefixtures("_launch_toolkit")


def _skip_unless_resident(nheads):
    # The NH128 variant is one cooperative launch of nheads + 8 CTAs at one
    # CTA per SM; a device with fewer SMs refuses it (insufficient_sm_count)
    # while NH64 remains fully supported there.
    if nheads >= 96:
        sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        if sms < nheads + 8:
            pytest.skip(
                f"NH{nheads} needs {nheads + 8} resident CTAs, device has {sms} SMs"
            )


DEVICE = "cuda"
HD, DS, NG, CHUNK = 64, 128, 8, 128
REL_TOL = 2e-2


def _make_ssd(nheads, headdim=HD, backend=None, **extra):
    from flashinfer.mamba import SSDCombined

    kwargs = dict(
        chunk_size=CHUNK,
        nheads=nheads,
        headdim=headdim,
        dstate=DS,
        ngroups=NG,
        **extra,
    )
    if backend is not None:
        kwargs["backend"] = backend
    return SSDCombined(**kwargs)


def _make_inputs(t, nheads, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).to(DEVICE)

    a_coef = ((-torch.rand(nheads, generator=gen) - 0.05) * 3.0).float()
    return dict(
        x=rnd(t, nheads, HD),
        dt=rnd(t, nheads),
        A=a_coef.to(DEVICE),
        B=rnd(t, NG, DS),
        C=rnd(t, NG, DS),
        D=rnd(nheads),
        dt_bias=rnd(nheads),
    )


def _reference(p, t, nheads):
    """Sequential fp64 SSM recurrence (the op's defining equations)."""
    rep = nheads // NG
    gidx = torch.arange(nheads, device=DEVICE) // rep
    x = p["x"].to(torch.float64)
    b = p["B"].to(torch.float64)
    c = p["C"].to(torch.float64)
    a = p["A"].to(torch.float64)
    dts = F.softplus(p["dt"].to(torch.float64) + p["dt_bias"].to(torch.float64)[None])
    d_coef = p["D"].to(torch.float64)
    y = torch.empty(t, nheads, HD, dtype=torch.float64, device=DEVICE)
    state = torch.zeros(nheads, HD, DS, dtype=torch.float64, device=DEVICE)
    for step in range(t):
        decay = torch.exp(dts[step] * a)
        b_t, c_t = b[step][gidx], c[step][gidx]
        state.mul_(decay[:, None, None]).add_(
            (dts[step][:, None] * x[step])[:, :, None] * b_t[:, None, :]
        )
        y[step] = torch.einsum("hpn,hn->hp", state, c_t) + d_coef[:, None] * x[step]
    return y


def _run(ssd, p, t, nheads, out=None):
    o, final_states = ssd.run(
        x=p["x"].view(1, t, nheads, HD),
        dt=p["dt"].view(1, t, nheads),
        A=p["A"],
        B=p["B"].view(1, t, NG, DS),
        C=p["C"].view(1, t, NG, DS),
        D=p["D"],
        dt_bias=p["dt_bias"],
        dt_softplus=True,
        return_final_states=False,
        out=out,
    )
    assert final_states is None
    return o.view(t, nheads, HD)


def _rel_max(out, ref):
    return ((out.double() - ref).abs().max() / (ref.abs().max() + 1e-9)).item()


def _peak_error(out, ref):
    """Largest error over the output peak, without the absolute floor of
    ``_rel_max`` (some inputs below have peaks far under 1e-9)."""
    return ((out.double() - ref).abs().max() / ref.abs().max()).item()


# Allowance over the reference's own error in the "no worse than the
# reference" assertions: both errors are measured after bf16 output rounding.
REFERENCE_MARGIN = 0.05


def _triton_reference():
    """The vendored reference chunk scan, or None where Triton is missing."""
    try:
        from .triton_reference.ssd_combined import mamba_chunk_scan_combined
    except ImportError:
        return None
    return mamba_chunk_scan_combined


def _run_triton_reference(fn, p, t, nheads):
    # The reference works on whole chunks: pad with zero tokens (they follow
    # every real token, so they cannot change a real output) and drop them.
    padded = -(-t // CHUNK) * CHUNK

    def grow(v):
        full = torch.zeros((padded,) + tuple(v.shape[1:]), dtype=v.dtype, device=DEVICE)
        full[:t] = v
        return full

    x, dt, b, c = (grow(p[k]) for k in ("x", "dt", "B", "C"))
    out = torch.empty(1, padded, nheads, HD, dtype=torch.bfloat16, device=DEVICE)
    fn(
        x.view(1, padded, nheads, HD),
        dt.view(1, padded, nheads),
        p["A"],
        b.view(1, padded, NG, DS),
        c.view(1, padded, NG, DS),
        CHUNK,
        D=p["D"],
        dt_bias=p["dt_bias"],
        dt_softplus=True,
        out=out,
        return_final_states=False,
    )
    return out.view(padded, nheads, HD)[:t]


def _assert_no_worse_than_reference(out, p, t, nheads, recorded_reference_error):
    """``out`` may miss the fp64 recurrence only as far as the reference
    chunk scan does on the same input."""
    exact = _reference(p, t, nheads)
    error = _peak_error(out, exact)
    fn = _triton_reference()
    if fn is None:
        bound = recorded_reference_error
    else:
        bound = _peak_error(_run_triton_reference(fn, p, t, nheads), exact)
    assert error <= bound * (1 + REFERENCE_MARGIN), (error, bound)


@requires_toolkit
@pytest.mark.parametrize("t,nheads", [(120, 64), (128, 128), (500, 128)])
def test_auto_constructs_specialized_and_matches_reference(t, nheads):
    from flashinfer.mamba import specialized_ssd_prefill_stats

    _skip_unless_resident(nheads)
    ssd = _make_ssd(nheads)
    p = _make_inputs(t, nheads, seed=t)
    before = specialized_ssd_prefill_stats()["specialized_dispatches"]
    out = _run(ssd, p, t, nheads)
    torch.cuda.synchronize()
    after = specialized_ssd_prefill_stats()["specialized_dispatches"]
    assert after == before + 1
    rel = _rel_max(out.float(), _reference(p, t, nheads))
    assert rel <= REL_TOL, f"rel {rel} at T={t} nheads={nheads}"


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("t,step_pos", [(3, 0), (129, 0), (129, 64)])
def test_large_step_decay_protection(nheads, t, step_pos):
    """A dt step that dominates the fp32 mantissa (2**30) must not erase the
    later tokens' decays: subtracting its cumulative prefix used to collapse
    every following decay to exp(0)=1, silently returning [1, 1, 1] where the
    recurrence gives [1, 0.5, 0.25] (Codex review on the 64-head path; also
    exercised across a chunk boundary and on the protected 128-head path)."""
    _skip_unless_resident(nheads)
    ssd = _make_ssd(nheads)
    dt = torch.zeros(t, nheads, dtype=torch.bfloat16, device=DEVICE)
    dt[step_pos] = 2.0**30
    bc = torch.zeros(t, NG, DS, dtype=torch.bfloat16, device=DEVICE)
    bc[:, :, 0] = 1.0
    p = dict(
        x=torch.full((t, nheads, HD), 2.0**-30, dtype=torch.bfloat16, device=DEVICE),
        dt=dt,
        A=torch.full((nheads,), -1.0, device=DEVICE),
        B=bc,
        C=bc.clone(),
        D=torch.zeros(nheads, dtype=torch.bfloat16, device=DEVICE),
        dt_bias=torch.zeros(nheads, dtype=torch.bfloat16, device=DEVICE),
    )
    out = _run(ssd, p, t, nheads)
    rel = _rel_max(out.float(), _reference(p, t, nheads))
    assert rel <= REL_TOL, f"rel {rel} at T={t} nheads={nheads} step at {step_pos}"


def test_missing_default_nvcc(monkeypatch, tmp_path):
    from flashinfer.jit import cpp_ext

    monkeypatch.delenv("FLASHINFER_NVCC", raising=False)
    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: tmp_path)
    assert not _has_min_cuda_toolkit()


@pytest.mark.parametrize("failure", ["missing", "exit", "banner"])
def test_invalid_nvcc_override(monkeypatch, tmp_path, failure):
    import subprocess

    compiler = tmp_path / "nvcc"
    monkeypatch.setenv("FLASHINFER_NVCC", str(compiler))
    if failure != "missing":
        compiler.write_text(
            "#!/bin/sh\n" + ("exit 2\n" if failure == "exit" else "echo unknown\n")
        )
        compiler.chmod(0o755)
    error = {
        "missing": FileNotFoundError,
        "exit": subprocess.CalledProcessError,
        "banner": ValueError,
    }
    with pytest.raises(error[failure]):
        _has_min_cuda_toolkit()


@pytest.mark.parametrize("release,supported", [("13.2", False), ("13.3", True)])
def test_nvcc_override_without_default_toolkit(monkeypatch, release, supported):
    import subprocess

    from flashinfer.jit import cpp_ext

    compiler = "/override/bin/nvcc"
    monkeypatch.setenv("FLASHINFER_NVCC", compiler)
    monkeypatch.setattr(
        cpp_ext, "get_cuda_path", lambda: pytest.fail("unexpected lookup")
    )

    def version(argv, *, text):
        assert argv == [compiler, "--version"] and text
        return f"Cuda compilation tools, release {release}, V{release}.0"

    monkeypatch.setattr(subprocess, "check_output", version)
    assert _has_min_cuda_toolkit() is supported


@requires_toolkit
def test_nh128_score_cancellation(record_property):
    nheads, t = 128, 2
    _skip_unless_resident(nheads)
    p = _make_inputs(t, nheads, seed=0)
    for v in p.values():
        v.zero_()
    p["A"].fill_(-(2.0**-30))
    p["x"][0].fill_(1)
    p["x"][1].fill_(-1)
    # Row 0 emits nothing. Row 1 subtracts dots 1+2^-9 and 1,
    # which are distinct in the recurrence but equal if staged in bf16.
    p["B"][:, :, 0] = 1
    p["B"][0, :, 1] = 2.0**-9
    p["C"][1, :, :2] = 1
    ref = _reference(p, t, nheads)
    out = _run(_make_ssd(nheads), p, t, nheads)
    rel = _rel_max(out, ref)
    actual, expected = out[1, 0, 0].item(), ref[1, 0, 0].item()
    record_property("row1_actual", actual)
    record_property("row1_fp64", expected)
    record_property("rel_max", rel)
    assert rel <= REL_TOL, (actual, expected, rel)


@requires_toolkit
@pytest.mark.parametrize("row", [15, 29, 56])
def test_nh128_weighted_score_cancellation(row):
    # An exactly representable raw Gram does not suffice: the two steps
    # below differ by less than one BF16 spacing. Exercise both diagonal
    # halves and the off-diagonal tile loads on the full-window route.
    t, nh = 64, 128
    _skip_unless_resident(nh)
    p = _make_inputs(t, nh, seed=1)
    for value in p.values():
        value.zero_()
    p["B"][:, :, 0] = 1
    p["C"][row, :, 0] = 1
    p["x"][1].fill_(1)
    p["x"][row].fill_(-1)
    p["dt"][row].fill_(2.0**-10)
    out = _run(_make_ssd(nh), p, t, nh)
    ref = _reference(p, t, nh)
    assert ref[row, 0, 0].abs().item() > 4e-4
    assert _rel_max(out, ref) <= REL_TOL


@requires_toolkit
@pytest.mark.parametrize("row", [1, 15, 29, 56])
def test_nh64_score_cancellation_no_worse_than_reference(row):
    """The two score-cancellation inputs above on the 64-head kernel, which
    stages its scores as one bf16 plane.

    No-worse-than-the-reference cases: the reference chunk scan casts the same
    scores to bf16 before the product with x and misses these outputs by 1.9
    (row 1) and 7.0 (the weighted rows) times the peak, so the 64-head kernel
    is held to the reference's error, not to the fp64 value.
    """
    nh = 64
    if row == 1:
        t = 2
        p = _make_inputs(t, nh, seed=0)
        for v in p.values():
            v.zero_()
        p["A"].fill_(-(2.0**-30))
        p["x"][0].fill_(1)
        p["x"][1].fill_(-1)
        p["B"][:, :, 0] = 1
        p["B"][0, :, 1] = 2.0**-9
        p["C"][1, :, :2] = 1
        recorded = 1.8853910373152056
    else:
        t = 64
        p = _make_inputs(t, nh, seed=1)
        for v in p.values():
            v.zero_()
        p["B"][:, :, 0] = 1
        p["C"][row, :, 0] = 1
        p["x"][1].fill_(1)
        p["x"][row].fill_(-1)
        p["dt"][row].fill_(2.0**-10)
        recorded = 6.998047351800768
    out = _run(_make_ssd(nh), p, t, nh)
    assert torch.isfinite(out.float()).all()
    _assert_no_worse_than_reference(out, p, t, nh, recorded)


@requires_toolkit
@pytest.mark.parametrize("nh", [64, 128])
def test_large_steps_scaled_before_interval_and_suffix_sum(nh):
    _skip_unless_resident(nh)
    t = 129
    p = _make_inputs(t, nh, seed=0)
    for value in p.values():
        value.zero_()
    p["A"].fill_(-(2.0**-126))
    p["x"][125].fill_(1)
    p["B"][125, :, 0] = 1
    p["dt"][126:128].fill_(2.0**127)
    p["C"][127:, :, 0] = 1
    # Both steps scale to -2; their unscaled FP32 sum would be infinite.
    # The last two readouts probe the intra-chunk interval and carried state.
    ref = _reference(p, t, nh)
    out = _run(_make_ssd(nh, backend="specialized"), p, t, nh)
    for row in (127, 128):
        assert ref[row, 0, 0].item() > 0.01
        assert _rel_max(out[row], ref[row]) <= REL_TOL


def test_backends_declared_and_bogus_backend_raises():
    from flashinfer.mamba import SSD_BACKENDS

    assert "specialized" in SSD_BACKENDS
    with pytest.raises(ValueError):
        _make_ssd(64, backend="bogus")


def test_explicit_stock_backend_keeps_refusal():
    """An explicitly selected stock backend must never be swapped to the
    specialized kernel: it keeps today's SM120 refusal."""
    with pytest.raises(ValueError):
        _make_ssd(64, backend="cute")


def test_auto_off_surface_keeps_refusal():
    """Off the dispatch surface (headdim 128), auto keeps today's refusal
    (fail-closed)."""
    with pytest.raises(ValueError):
        _make_ssd(64, headdim=128)


def test_explicit_specialized_off_surface_raises():
    with pytest.raises(NotImplementedError, match="specialized"):
        _make_ssd(64, headdim=128, backend="specialized")


def test_unservable_call_form_raises():
    ssd = _make_ssd(64)
    p = _make_inputs(256, 64, seed=1)
    with pytest.raises(NotImplementedError, match="dt_softplus_required"):
        ssd.run(
            x=p["x"].view(1, 256, 64, HD),
            dt=p["dt"].view(1, 256, 64),
            A=p["A"],
            B=p["B"].view(1, 256, NG, DS),
            C=p["C"].view(1, 256, NG, DS),
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=False,
            return_final_states=False,
        )


@pytest.mark.parametrize(
    "extra",
    [
        "final_states",
        "initial_state_slots",
        "final_state_slots",
        "initial_state_flags",
        "null_slot_id",
    ],
)
def test_state_slot_arguments_raise(monkeypatch, extra):
    # Caller-owned final states and state slots are outside the dispatch
    # surface: the call raises before the kernel instead of ignoring them.
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as backend

    monkeypatch.setattr(backend, "_kernel_entry", lambda: pytest.fail("entered JIT"))
    ssd = _make_ssd(64, backend="specialized")
    p = _make_inputs(256, 64, seed=1)
    value = (
        0
        if extra == "null_slot_id"
        else torch.zeros(1, dtype=torch.int32, device="cuda")
    )
    with pytest.raises(
        NotImplementedError, match=r"reason: unsupported_call_arguments\)"
    ):
        ssd.run(
            x=p["x"].view(1, 256, 64, HD),
            dt=p["dt"].view(1, 256, 64),
            A=p["A"],
            B=p["B"].view(1, 256, NG, DS),
            C=p["C"].view(1, 256, NG, DS),
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            return_final_states=False,
            **{extra: value},
        )


@pytest.mark.parametrize(
    "case",
    [
        "out_rank",
        "out_cpu",
        "device_mismatch",
        "alignment",
        "out_overlap",
        "capture_unwarmed",
    ],
)
def test_refusal_before_kernel_entry(monkeypatch, case):
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as backend

    monkeypatch.setattr(backend, "_kernel_entry", lambda: pytest.fail("entered JIT"))
    t, nh = 256, 64
    p = _make_inputs(t, nh, seed=1)
    ssd = _make_ssd(nh, backend="specialized")
    out = None
    reason = "out_form" if case in ("out_rank", "out_cpu") else case
    if case == "out_rank":
        out = torch.empty_like(p["x"])
    elif case == "out_cpu":
        out = torch.empty_like(p["x"].unsqueeze(0), device="cpu")
    elif reason == "device_mismatch":
        p["D"] = p["D"].cpu()
    elif reason == "alignment":
        b = p["B"]
        p["B"] = b.new_empty(b.numel() + 1)[1:].view_as(b)
    elif reason == "out_overlap":
        x = p["x"]
        backing = x.new_empty(x.numel() + 8)
        p["x"] = backing[:-8].view_as(x)
        out = backing[8:].view(1, t, nh, HD)
    else:
        monkeypatch.setattr(backend, "_warmed", set())
        monkeypatch.setattr(backend, "_native_device", None)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    before = backend.specialized_ssd_prefill_stats()["fallback_reasons"].get(reason, 0)
    with pytest.raises(NotImplementedError, match=rf"reason: {reason}\)"):
        _run(ssd, p, t, nh, out=out)
    assert (
        backend.specialized_ssd_prefill_stats()["fallback_reasons"][reason]
        == before + 1
    )


@requires_toolkit
@pytest.mark.parametrize("nh", [64, 128])
def test_native_operand_checks(nh):
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as backend

    _skip_unless_resident(nh)
    t = 256
    p = _make_inputs(t, nh, seed=1)
    run = backend._kernel_entry()
    y = torch.empty_like(p["x"])
    keys = ("x", "dt", "A", "B", "C", "D", "dt_bias")

    def call(inputs, dst):
        run(*(inputs[k] for k in keys), dst)

    # Every accepted call is exactly one SSD kernel launch.  Count device
    # events independently of the Python dispatch statistics; the valid
    # control also checks that device events are actually visible.
    def profile():
        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        )

    def launches(trace):
        return sum(
            e.device_type == torch.autograd.DeviceType.CUDA and "ssd_kernel" in e.name
            for e in trace.events()
        )

    with profile() as control:
        call(p, y)
        torch.cuda.synchronize()
    assert launches(control) == 1
    assert _rel_max(y, _reference(p, t, nh)) <= REL_TOL
    saved_y = y.clone()
    with profile() as refused:
        # Keep full-size backing even for the short destination. A missing
        # check must fail the test, not write beyond a test allocation.
        for key, view, message in (
            ("x", p["x"].unsqueeze(-1), "x must have rank 3"),
            ("x", p["x"][:0], "invalid SSD sequence length"),
            ("x", p["x"][:, :32], "SSD requires 64 or 128 heads"),
            ("y", y[:-1], "y has wrong shape"),
            ("dt", p["dt"].view(torch.float16), "dt has wrong dtype"),
            (
                "C",
                p["C"].transpose(1, 2).contiguous().transpose(1, 2),
                "C must be contiguous",
            ),
        ):
            with pytest.raises(RuntimeError, match=message):
                call(dict(p, **{key: view}), view if key == "y" else y)
            assert torch.equal(y, saved_y)
        for key in ("x", "B", "C", "y"):
            value = y if key == "y" else p[key]
            backing = value.new_full((value.numel() + 1,), 3)
            view = backing[1:].view_as(value)
            assert view.data_ptr() % 16 == 2
            bad = dict(p, **{key: view})
            with pytest.raises(RuntimeError, match="16-byte aligned"):
                call(bad, view if key == "y" else y)
            assert (backing == 3).all() and torch.equal(y, saved_y)
        for key in keys:
            # Distinct, aligned starts; exactly 16 bytes in common. Use a
            # byte view so A's fp32 footprint is tested as bytes, not bf16s.
            value = p[key]
            n = value.numel() * value.element_size()
            backing = torch.full(
                (n + y.numel() * 2 - 16,), 7, device=DEVICE, dtype=torch.uint8
            )
            src = backing[:n].view(value.dtype).view_as(value)
            dst = backing[n - 16 :].view(y.dtype).view_as(y)
            with pytest.raises(RuntimeError, match=f"y must not overlap {key}"):
                call(dict(p, **{key: src}), dst)
            assert (backing == 7).all()
        torch.cuda.synchronize()
    assert launches(refused) == 0


def test_kill_switch(monkeypatch):
    # Set at construction time: auto resolves to today's refusal.
    monkeypatch.setenv("FLASHINFER_SPECIALIZED_KERNEL_DISABLE", "1")
    with pytest.raises(ValueError):
        _make_ssd(64)
    # Set after construction: the call raises with the recorded reason.
    monkeypatch.delenv("FLASHINFER_SPECIALIZED_KERNEL_DISABLE")
    ssd = _make_ssd(64)
    monkeypatch.setenv("FLASHINFER_SPECIALIZED_KERNEL_DISABLE", "1")
    p = _make_inputs(128, 64, seed=2)
    with pytest.raises(NotImplementedError, match="kill_switch"):
        _run(ssd, p, 128, 64)


def _retry_worker(a, b, nh):
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as backend

    t = 3
    torch.cuda.set_device(a)
    run = backend._kernel_entry()
    p = _make_inputs(t, nh, seed=4)
    y = torch.full_like(p["x"], 7)
    torch.cuda.synchronize(a)
    # Only the submission uses the foreign stream. Attribute setup (and
    # cooperative occupancy validation) uses the valid current device A.
    owner = torch.cuda.Stream(device=b)
    foreign = torch.cuda.ExternalStream(owner.cuda_stream, device=a)
    with (
        torch.cuda.stream(foreign),
        pytest.raises(RuntimeError, match="stream belongs to another CUDA context"),
    ):
        run(*p.values(), y)
    assert (y == 7).all()

    torch.cuda.set_device(b)
    q = _make_inputs(t, nh, seed=5)
    dst = torch.full_like(q["x"], float("nan"))
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as trace:
        run(*q.values(), dst)
        torch.cuda.synchronize(b)
    assert (
        sum(
            e.device_type == torch.autograd.DeviceType.CUDA and "ssd_kernel" in e.name
            for e in trace.events()
        )
        == 1
    )
    assert _rel_max(dst, _reference(q, t, nh)) <= REL_TOL
    torch.cuda.set_device(a)
    with pytest.raises(RuntimeError, match="SSD bound to another CUDA device"):
        run(*p.values(), y)
    assert (y == 7).all()


@requires_toolkit
@pytest.mark.parametrize("nh", [64, 128])
@pytest.mark.gpu_resources(count=2)
def test_failed_first_submission_retries_on_another_device(nh):
    import multiprocessing

    devices = [
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(i) == (12, 0)
        and (
            nh == 64
            or torch.cuda.get_device_properties(i).multi_processor_count >= nh + 8
        )
    ]
    if len(devices) < 2:
        pytest.skip(f"requires two eligible SM120 devices for NH{nh}")
    child = multiprocessing.get_context("spawn").Process(
        target=_retry_worker, args=(*devices[:2], nh)
    )
    child.start()
    try:
        child.join(timeout=600)
        assert child.exitcode == 0, f"retry worker exit code: {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
            child.join()


def _graph_worker(device, nh, t):
    from flashinfer.mamba import specialized_ssd_prefill_warmup

    torch.cuda.set_device(device)
    specialized_ssd_prefill_warmup(nh, device=device)  # T=128 only
    ssd = _make_ssd(nh)
    p = _make_inputs(t, nh, seed=3)
    out = torch.empty(1, t, nh, HD, dtype=torch.bfloat16, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(ssd, p, t, nh, out=out)
    for sign in (1, -1):
        p["x"].mul_(sign)
        out.fill_(float("nan"))
        graph.replay()
        eager = _run(ssd, p, t, nh)
        assert eager.count_nonzero() > 0
        assert torch.equal(out.view_as(eager), eager)


@requires_toolkit
@pytest.mark.parametrize("nh,t", [(64, 256), (128, 129), (128, 256 * 64 + 1)])
def test_cuda_graph_replay_matches_eager(nh, t):
    import multiprocessing

    _skip_unless_resident(nh)
    child = multiprocessing.get_context("spawn").Process(
        target=_graph_worker, args=(torch.cuda.current_device(), nh, t)
    )
    child.start()
    try:
        child.join(timeout=600)
        assert child.exitcode == 0, f"graph worker exit code: {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
            child.join()


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("readout", [64, 192])
@pytest.mark.parametrize("amplitude", [1.0, 1024.0])
@pytest.mark.parametrize("backend", ["auto", "specialized"])
def test_carried_state_cancellation(nheads, readout, amplitude, backend):
    from flashinfer.mamba import SSDCombined

    t = readout + 1
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    if (
        nheads == 128
        and torch.cuda.get_device_properties(device).multi_processor_count < 136
    ):
        pytest.skip("NH128 requires 136 resident CTAs")
    x = torch.zeros((1, t, nheads, 64), dtype=torch.bfloat16, device=device)
    dt = torch.zeros((1, t, nheads), dtype=torch.bfloat16, device=device)
    A = torch.full((nheads,), -1.0, dtype=torch.float32, device=device)
    B = torch.zeros((1, t, 8, 128), dtype=torch.bfloat16, device=device)
    C = torch.zeros_like(B)
    D = torch.zeros((nheads,), dtype=torch.bfloat16, device=device)
    bias = torch.zeros_like(D)
    x[:, readout - 2 : readout].fill_(amplitude)
    B[:, readout - 2, :, :2] = 1.0
    B[:, readout - 1, :, 0] = 2.0**-10
    C[:, readout, :, 0] = 1.0
    C[:, readout, :, 1] = -1.0
    # softplus(0)=ln(2), exp(-ln(2))=1/2. The equal carried
    # components cancel, leaving the small injection times one decay.
    expected = torch.zeros_like(x)
    expected[:, readout].fill_(math.log(2.0) * amplitude * 2.0**-11)
    op = SSDCombined(
        chunk_size=128,
        nheads=nheads,
        headdim=64,
        dstate=128,
        ngroups=8,
        backend=backend,
    )
    for supplied in (False, True):
        out = torch.full_like(x, float("nan")) if supplied else None
        actual, state = op.run(
            x=x,
            dt=dt,
            A=A,
            B=B,
            C=C,
            D=D,
            dt_bias=bias,
            dt_softplus=True,
            return_final_states=False,
            out=out,
        )
        assert state is None
        if supplied:
            assert actual is out
        assert torch.equal(actual, expected)


# Peak-normalized error of the reference chunk scan on the three inputs of
# test_precision_before_staging, measured on SM120 silicon.  Used as the bound
# only where Triton is not importable; otherwise the reference runs in the test.
_REFERENCE_ERROR_BEFORE_STAGING = {
    "weighted_state": 1.0,
    "gram_cancellation": 1.0,
    "gram_underflow": 1.0,
}


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("backend", ["auto", "specialized"])
@pytest.mark.parametrize(
    "case", ["weighted_state", "gram_cancellation", "gram_underflow"]
)
def test_precision_before_staging(nheads, backend, case):
    """Three inputs that need more than bf16 operands or an fp32 Gram.

    No-worse-than-the-reference cases: the reference chunk scan returns 0 on
    all three (it rounds the weighted state-update operand to bf16 and forms
    C.B in fp32), so they no longer assert the fp64 value; they assert that
    this backend's error does not exceed the reference's.
    """
    from flashinfer.mamba import SSDCombined
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    _skip_unless_resident(nheads)
    length = 65 if case == "weighted_state" else 2
    p = _make_inputs(length, nheads, seed=0)
    for value in p.values():
        value.zero_()
    if case == "weighted_state":
        # With A=0 the two injections are 256 and -256.5: weights that agree
        # to more than eight bits, with opposite B.
        p["dt_bias"].fill_(256)
        p["dt"][63] = 0.5
        p["x"][62:64] = 1
        p["B"][62, :, 0], p["B"][63, :, 0] = 1, -1
        p["C"][64, :, 0] = 1
    elif case == "gram_cancellation":
        # Sequential FP32 Gram summation loses 2^-30 between +1 and -1.
        p["dt"].fill_(32)
        p["x"][0] = 1
        p["B"][0, :, 0], p["B"][0, :, 1], p["B"][0, :, 2] = 1, 2.0**-30, -1
        p["C"][1, :, :3] = 1
    else:
        # B*C underflows FP32 before the large X rescales the normal output.
        p["dt"].fill_(32)
        p["x"][0] = 2.0**100
        p["B"][0, :, 0] = p["C"][1, :, 0] = 2.0**-80
    op = SSDCombined(
        chunk_size=128,
        nheads=nheads,
        headdim=64,
        dstate=128,
        ngroups=8,
        backend=backend,
    )
    for supplied in (False, True):
        out = (
            torch.full(
                (1, length, nheads, HD),
                float("nan"),
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            if supplied
            else None
        )
        before = dict(impl._stats)
        actual = _run(op, p, length, nheads, out=out)
        if supplied:
            assert actual.data_ptr() == out.data_ptr()
        assert (
            impl._stats["specialized_dispatches"]
            == before["specialized_dispatches"] + 1
        )
        assert impl._stats["fallback_dispatches"] == before["fallback_dispatches"]
        assert torch.isfinite(actual.float()).all()
        _assert_no_worse_than_reference(
            actual, p, length, nheads, _REFERENCE_ERROR_BEFORE_STAGING[case]
        )


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("readout", [128, 256])
def test_carried_state_at_chunk_boundary(nheads, readout):
    """The carried-state reproducer moved to the first row of a 128-token
    chunk, where the reference chunk scan itself reads a bf16 state image
    (and returns 0).  The two-plane state resolves it here as well."""
    _skip_unless_resident(nheads)
    t = readout + 1
    p = _make_inputs(t, nheads, seed=0)
    for value in p.values():
        value.zero_()
    p["A"].fill_(-1.0)
    p["x"][readout - 2 : readout].fill_(1.0)
    p["B"][readout - 2, :, :2] = 1.0
    p["B"][readout - 1, :, 0] = 2.0**-10
    p["C"][readout, :, 0] = 1.0
    p["C"][readout, :, 1] = -1.0
    out = _run(_make_ssd(nheads, backend="specialized"), p, t, nheads)
    expected = torch.zeros_like(p["x"])
    expected[readout].fill_(math.log(2.0) * 2.0**-11)
    assert torch.equal(out, expected)


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("kind,t", [("random", 500), ("random", 2519), ("serve", 2519)])
def test_ordinary_inputs_no_worse_than_reference(nheads, kind, t):
    """On ordinary inputs both this backend and the reference chunk scan sit
    at bf16 output rounding (a few 1e-3 of the peak); this backend must stay
    within the reference's error, up to that rounding."""
    fn = _triton_reference()
    if fn is None:
        pytest.skip("the reference chunk scan needs Triton")
    _skip_unless_resident(nheads)
    p = _make_inputs(t, nheads, seed=t + nheads)
    if kind == "serve":
        # Serving-like per-head constants: decay rates from 1e-3 to 1e3, large
        # positive and negative dt biases, skip gains up to 26.
        gen = torch.Generator(device="cpu").manual_seed(nheads)
        a_log = torch.rand(nheads, generator=gen) * 15.0 - 7.5
        p["A"] = (-torch.exp(a_log)).float().to(DEVICE)
        p["dt_bias"] = (
            (torch.rand(nheads, generator=gen) * 31.0 - 10.0)
            .to(torch.bfloat16)
            .to(DEVICE)
        )
        p["D"] = (
            (torch.rand(nheads, generator=gen) * 26.0).to(torch.bfloat16).to(DEVICE)
        )
    out = _run(_make_ssd(nheads, backend="specialized"), p, t, nheads)
    exact = _reference(p, t, nheads)
    error = _peak_error(out, exact)
    bound = _peak_error(_run_triton_reference(fn, p, t, nheads), exact)
    assert error <= REL_TOL
    # One bf16 spacing of the peak covers which way the peak element rounds.
    assert error <= bound * (1 + REFERENCE_MARGIN) + 2.0**-8, (error, bound)


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_skip_path_is_exact_and_allocates_nothing(nheads, monkeypatch):
    """With B = C = 0 and D = 1 the output is x bit for bit.  The call is
    one kernel launch with no per-call scratch: it must not allocate (this
    replaces the allocation-failure tests of the removed recovery
    workspace, which no longer exists)."""
    _skip_unless_resident(nheads)
    t = 65
    p = _make_inputs(t, nheads, seed=91)
    p["B"].zero_()
    p["C"].zero_()
    p["D"].fill_(1)
    ssd = _make_ssd(nheads)
    out = torch.empty_like(p["x"]).unsqueeze(0)
    _run(ssd, p, t, nheads, out)
    torch.cuda.synchronize()
    assert torch.equal(out[0], p["x"])
    out.fill_(-19)
    with monkeypatch.context() as patch:
        for name in ("empty", "zeros", "full"):
            patch.setattr(
                torch, name, lambda *a, **k: pytest.fail("allocated per call")
            )
        _run(ssd, p, t, nheads, out)
    torch.cuda.synchronize()
    assert torch.equal(out[0], p["x"])


# ---------------------------------------------------------------------------
# dt = softplus(dt + dt_bias).  The reference forms it as log(exp(z) + 1) in
# fp32 (z itself above 20) and rounds every dt-weighted operand to bf16, so a
# cheaper softplus can land in the neighbouring bf16 bin.
# ---------------------------------------------------------------------------


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_softplus_skip_cancellation(nheads):
    """One token, dt = 0, fp32 dt_bias = -5.0186..., x = 1, B = C = e0 and
    D = -216/32768.  softplus(dt_bias) is 216/32768 + 8.8e-10, so the output
    is 8.8e-10.  The reference rounds its dt-weighted diagonal to 216/32768
    and returns 0.  exp(z) in place of softplus(z) rounds to 217/32768 and
    leaves 3.05e-5 after the skip connection.  The backend's error must not
    exceed the reference's."""
    _skip_unless_resident(nheads)
    p = dict(
        x=torch.ones(1, nheads, HD, dtype=torch.bfloat16, device=DEVICE),
        dt=torch.zeros(1, nheads, dtype=torch.bfloat16, device=DEVICE),
        A=-torch.ones(nheads, dtype=torch.float32, device=DEVICE),
        B=torch.zeros(1, NG, DS, dtype=torch.bfloat16, device=DEVICE),
        C=torch.zeros(1, NG, DS, dtype=torch.bfloat16, device=DEVICE),
        D=torch.full((nheads,), -216 / 32768, dtype=torch.bfloat16, device=DEVICE),
        dt_bias=torch.full(
            (nheads,), -5.018631458282471, dtype=torch.float32, device=DEVICE
        ),
    )
    p["B"][:, :, 0] = 1.0
    p["C"][:, :, 0] = 1.0
    assert p["D"][0].item() == -216 / 32768
    exact = _reference(p, 1, nheads)
    assert 8.7e-10 < exact.min().item() <= exact.max().item() < 8.9e-10
    out = _run(_make_ssd(nheads, backend="specialized"), p, 1, nheads)
    error = (out.double() - exact).abs().max().item()
    fn = _triton_reference()
    if fn is None:
        bound = 8.7715e-10  # the reference returns 0 (measured on SM120)
    else:
        reference = _run_triton_reference(fn, p, 1, nheads)
        bound = (reference.double() - exact).abs().max().item()
    assert error <= bound, (error, bound)


def _bf16_ulp(value):
    """Spacing of the bf16 grid at ``value`` (fp64 tensor)."""
    exponent = torch.floor(torch.log2(value.abs().clamp_min(2.0**-126)))
    return torch.pow(2.0, exponent - 7)


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
def test_softplus_image_against_reference(nheads, bias_dtype):
    """The bf16 image of dt = softplus(dt + dt_bias) over the argument range,
    for both dt_bias dtypes.  Token t of head h contributes only its own
    dt-weighted diagonal to output channel (t // CHUNK) % HD (x is one-hot in
    that channel, B = C one-hot in state t % CHUNK, D = 0), so that output is
    the image of softplus(dt[t] + dt_bias[h]), half a million arguments per
    call.

    The 64-head kernel forms dt as the reference does and rounds its scores
    to one bf16 image, as the reference does: bit for bit the reference's
    image.  The 128-head kernel carries a residual plane and uses
    log1p(exp(z)), which is closer to the fp64 value than the reference's
    log(exp(z) + 1) wherever the two differ (below about z = -5 the
    reference's sum loses the low bits of exp(z)): its error must not exceed
    the reference's, up to the double rounding of its two planes on output
    (under 1/256 of a bf16 step)."""
    _skip_unless_resident(nheads)
    t = CHUNK * HD
    gen = torch.Generator(device="cpu").manual_seed(17)

    def uniform(count, low, high):
        return low + torch.rand(count, generator=gen) * (high - low)

    # The whole range, then denser where a cheaper softplus would branch
    # (very negative z, the linear threshold) and around zero.
    raw = torch.cat(
        [
            uniform(t // 2, -34.0, 34.0),
            uniform(t // 8, -18.0, -4.0),
            uniform(t // 8, 7.0, 21.0),
            uniform(t // 8, -6.0, 1.0),
            uniform(t // 16, -120.0, -30.0),
            uniform(t // 16, 30.0, 400.0),
        ]
    )
    assert raw.numel() == t
    token = torch.arange(t, device=DEVICE)
    channel = (token // CHUNK) % HD
    p = dict(
        x=torch.zeros(t, nheads, HD, dtype=torch.bfloat16, device=DEVICE),
        dt=raw.to(torch.bfloat16).to(DEVICE)[:, None].expand(t, nheads).contiguous(),
        A=-torch.ones(nheads, dtype=torch.float32, device=DEVICE),
        B=torch.zeros(t, NG, DS, dtype=torch.bfloat16, device=DEVICE),
        C=torch.zeros(t, NG, DS, dtype=torch.bfloat16, device=DEVICE),
        D=torch.zeros(nheads, dtype=torch.bfloat16, device=DEVICE),
        dt_bias=uniform(nheads, -0.5, 0.5).to(bias_dtype).to(DEVICE),
    )
    p["x"][token, :, channel] = 1.0
    p["B"][token, :, token % CHUNK] = 1.0
    p["C"][token, :, token % CHUNK] = 1.0
    out = _run(_make_ssd(nheads, backend="specialized"), p, t, nheads)
    image = out[token, :, channel]
    # z as both implementations form it: the fp32 sum of dt and dt_bias.
    z = p["dt"].float() + p["dt_bias"].float()[None]
    exact = torch.logaddexp(z.double(), torch.zeros_like(z, dtype=torch.float64))
    step = _bf16_ulp(exact)
    error = (image.double() - exact).abs()
    # Against fp64, with or without the reference: half a bf16 step (plus the
    # two-plane double rounding), fp32 rounding of dt, and the 2^-24 absolute
    # granularity of exp(z) + 1.
    assert bool((error <= step * (0.5 + 2.0**-8) + 4e-7 * exact + 1.3e-7).all())
    fn = _triton_reference()
    if fn is None:
        return
    reference = _run_triton_reference(fn, p, t, nheads)[token, :, channel]
    assert bool(torch.isfinite(reference.float()).all())
    if nheads == 64:
        different = image.view(torch.int16) != reference.view(torch.int16)
        assert not bool(different.any()), (
            int(different.sum()),
            z[different][:4].tolist(),
        )
    else:
        reference_error = (reference.double() - exact).abs()
        worse = error > reference_error + step * 2.0**-8
        assert not bool(worse.any()), (int(worse.sum()), z[worse][:4].tolist())


# ---------------------------------------------------------------------------
# Sequence/state form: packed sequences (cu_seqlens), dense per-sequence
# initial states, returned final states, bf16 or fp32 state, strided views,
# fp32 dt_bias.
# ---------------------------------------------------------------------------


def _reference_sequences(p, lengths, nheads, initial=None):
    """The fp64 recurrence run sequence by sequence over a packed stream:
    outputs ``[T, nheads, HD]`` and final states ``[S, nheads, HD, DS]``."""
    rep = nheads // NG
    gidx = torch.arange(nheads, device=DEVICE) // rep
    x = p["x"].to(torch.float64)
    b = p["B"].to(torch.float64)
    c = p["C"].to(torch.float64)
    a = p["A"].to(torch.float64)
    dts = F.softplus(p["dt"].to(torch.float64) + p["dt_bias"].to(torch.float64)[None])
    d_coef = p["D"].to(torch.float64)
    total = sum(lengths)
    y = torch.empty(total, nheads, HD, dtype=torch.float64, device=DEVICE)
    finals = torch.empty(
        len(lengths), nheads, HD, DS, dtype=torch.float64, device=DEVICE
    )
    step = 0
    for index, length in enumerate(lengths):
        if initial is None:
            state = torch.zeros(nheads, HD, DS, dtype=torch.float64, device=DEVICE)
        else:
            state = initial[index].to(torch.float64).clone()
        for _ in range(length):
            decay = torch.exp(dts[step] * a)
            b_t, c_t = b[step][gidx], c[step][gidx]
            state.mul_(decay[:, None, None]).add_(
                (dts[step][:, None] * x[step])[:, :, None] * b_t[:, None, :]
            )
            y[step] = torch.einsum("hpn,hn->hp", state, c_t) + d_coef[:, None] * x[step]
            step += 1
        finals[index] = state
    return y, finals


def _cu(lengths):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return torch.tensor(offsets, dtype=torch.int32, device=DEVICE)


def _run_sequences(ssd, p, lengths, nheads, initial=None, final=True, cu=True):
    t = sum(lengths)
    out, states = ssd.run(
        x=p["x"].view(1, t, nheads, HD),
        dt=p["dt"].view(1, t, nheads),
        A=p["A"],
        B=p["B"].view(1, t, NG, DS),
        C=p["C"].view(1, t, NG, DS),
        D=p["D"],
        dt_bias=p["dt_bias"],
        dt_softplus=True,
        initial_states=initial,
        cu_seqlens=_cu(lengths) if cu else None,
        return_final_states=final,
    )
    return out.view(t, nheads, HD), states


def _initial_states(count, nheads, state_dtype, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(count, nheads, HD, DS, generator=gen).to(state_dtype).to(DEVICE)


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_initial", [False, True])
@pytest.mark.parametrize(
    "lengths",
    [(120,), (64, 300, 1), (128, 128), (5, 0, 200, 129), (700, 63, 65)],
)
def test_packed_sequences_with_states(nheads, state_dtype, with_initial, lengths):
    """Packed sequences with boundaries off the chunk grid (and an empty
    sequence), against the fp64 recurrence run per sequence: outputs and
    final states.  The packed call must also equal, bit for bit, one call
    per sequence."""
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    _skip_unless_resident(nheads)
    t = sum(lengths)
    p = _make_inputs(t, nheads, seed=t + nheads)
    initial = (
        _initial_states(len(lengths), nheads, state_dtype, seed=t)
        if with_initial
        else None
    )
    ssd = _make_ssd(
        nheads,
        backend="specialized",
        has_initial_states=with_initial,
        state_dtype=state_dtype,
        has_varlen=True,
    )
    before = impl.specialized_ssd_prefill_stats()["sequence_form_dispatches"]
    out, finals = _run_sequences(ssd, p, lengths, nheads, initial)
    assert (
        impl.specialized_ssd_prefill_stats()["sequence_form_dispatches"] == before + 1
    )
    assert finals.shape == (len(lengths), nheads, HD, DS)
    assert finals.dtype == state_dtype
    ref_y, ref_states = _reference_sequences(p, lengths, nheads, initial)
    assert _rel_max(out, ref_y) <= REL_TOL
    assert _rel_max(finals, ref_states) <= REL_TOL
    start = 0
    for index, length in enumerate(lengths):
        if length == 0:
            # An empty sequence keeps its initial state exactly.
            expected = (
                torch.zeros_like(finals[index]) if initial is None else initial[index]
            )
            assert torch.equal(finals[index], expected)
            continue
        q = {
            k: (v[start : start + length] if v.shape[0] == t and v.dim() > 1 else v)
            for k, v in p.items()
        }
        one_out, one_state = _run_sequences(
            ssd,
            q,
            (length,),
            nheads,
            None if initial is None else initial[index : index + 1],
        )
        assert torch.equal(out[start : start + length], one_out)
        assert torch.equal(finals[index : index + 1], one_state)
        start += length


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_chunked_prefill_continues_from_final_state(nheads):
    """A prefill split into two calls, the second starting from the first
    call's fp32 final state, against the fp64 recurrence over the whole
    sequence (the form a serving engine uses for chunked prefill)."""
    _skip_unless_resident(nheads)
    t, cut = 1000, 437
    p = _make_inputs(t, nheads, seed=77)
    ssd = _make_ssd(
        nheads,
        backend="specialized",
        has_initial_states=True,
        state_dtype=torch.float32,
    )
    head = {k: (v[:cut] if v.dim() > 1 else v) for k, v in p.items()}
    tail = {k: (v[cut:] if v.dim() > 1 else v) for k, v in p.items()}
    out0, state0 = _run_sequences(ssd, head, (cut,), nheads, cu=False)
    out1, state1 = _run_sequences(ssd, tail, (t - cut,), nheads, state0, cu=False)
    ref_y, ref_states = _reference_sequences(p, (t,), nheads)
    assert _rel_max(torch.cat([out0, out1]), ref_y) <= REL_TOL
    assert _rel_max(state1, ref_states) <= REL_TOL


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_sequence_form_matches_triton_reference(nheads):
    """Initial states in, final states out, against the reference chunk scan
    (one reference call per sequence; whole chunks, which it requires)."""
    fn = _triton_reference()
    if fn is None:
        pytest.skip("the reference chunk scan needs Triton")
    _skip_unless_resident(nheads)
    lengths = (256, 128, 384)
    t = sum(lengths)
    p = _make_inputs(t, nheads, seed=5)
    initial = _initial_states(len(lengths), nheads, torch.float32, seed=6)
    ssd = _make_ssd(
        nheads,
        backend="specialized",
        has_initial_states=True,
        state_dtype=torch.float32,
    )
    out, finals = _run_sequences(ssd, p, lengths, nheads, initial)
    start = 0
    for index, length in enumerate(lengths):
        ref_out = torch.empty(
            1, length, nheads, HD, dtype=torch.bfloat16, device=DEVICE
        )
        ref_state = fn(
            p["x"][start : start + length].view(1, length, nheads, HD),
            p["dt"][start : start + length].view(1, length, nheads),
            p["A"],
            p["B"][start : start + length].view(1, length, NG, DS),
            p["C"][start : start + length].view(1, length, NG, DS),
            CHUNK,
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            initial_states=initial[index : index + 1],
            # With initial states the reference wants its chunk tables: one
            # sequence, whole chunks, each starting at offset 0.
            seq_idx=torch.zeros(1, length, dtype=torch.int32, device=DEVICE),
            chunk_indices=torch.arange(
                length // CHUNK, dtype=torch.int32, device=DEVICE
            ),
            chunk_offsets=torch.zeros(
                length // CHUNK, dtype=torch.int32, device=DEVICE
            ),
            out=ref_out,
            return_final_states=True,
            state_dtype=torch.float32,
        )
        assert _rel_max(out[start : start + length], ref_out[0].double()) <= REL_TOL
        assert _rel_max(finals[index], ref_state[0].double()) <= REL_TOL
        start += length


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_strided_views_and_fp32_dt_bias(nheads):
    """x / dt / B / C as strided views of wider tensors and an fp32 dt_bias
    (the forms a model's mixer passes) give the bits of the contiguous bf16
    call when the bias is bf16-representable, and follow the fp32 bias
    otherwise."""
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    _skip_unless_resident(nheads)
    t = 300
    p = _make_inputs(t, nheads, seed=31)
    ssd = _make_ssd(nheads, backend="specialized")
    base = _run(ssd, p, t, nheads)

    def widen(v):
        # The wanted tensor as every other element of a wider last dim.
        wide = torch.zeros(v.shape + (2,), dtype=v.dtype, device=DEVICE)
        wide[..., 0] = v
        view = wide[..., 0]
        assert not view.is_contiguous()
        return view

    q = dict(p)
    for key in ("x", "dt", "B", "C"):
        q[key] = widen(p[key])
    q["dt_bias"] = p["dt_bias"].float()
    before = impl.specialized_ssd_prefill_stats()["strided_input_copies"]
    out, state = ssd.run(
        x=q["x"].unsqueeze(0),
        dt=q["dt"].unsqueeze(0),
        A=q["A"],
        B=q["B"].unsqueeze(0),
        C=q["C"].unsqueeze(0),
        D=q["D"],
        dt_bias=q["dt_bias"],
        dt_softplus=True,
        return_final_states=False,
    )
    assert state is None
    assert impl.specialized_ssd_prefill_stats()["strided_input_copies"] == before + 1
    assert _rel_max(out.view(t, nheads, HD), _reference(p, t, nheads)) <= REL_TOL
    # The plain entry and the sequence entry are different kernel variants,
    # so the comparison with the contiguous bf16 call is numerical.
    assert _rel_max(out.view(t, nheads, HD), base.double()) <= REL_TOL
    # A bias that bf16 cannot hold: the result follows the fp32 value.
    q["dt_bias"] = q["dt_bias"] + 2.0**-12
    out2, _ = ssd.run(
        x=p["x"].unsqueeze(0),
        dt=p["dt"].unsqueeze(0),
        A=p["A"],
        B=p["B"].unsqueeze(0),
        C=p["C"].unsqueeze(0),
        D=p["D"],
        dt_bias=q["dt_bias"],
        dt_softplus=True,
        return_final_states=False,
    )
    ref = _reference(dict(p, dt_bias=q["dt_bias"]), t, nheads)
    assert _rel_max(out2.view(t, nheads, HD), ref) <= REL_TOL


def _projection_views(p, t, nheads):
    """``p`` laid out as a model's mixer passes it: x / B / C are last-axis
    slices of one ``[1, t, d_inner + 2 * ngroups * dstate]`` activation and dt
    is the tail slice of the ``[1, t, 2 * d_inner + 2 * ngroups * dstate +
    nheads]`` input projection.  Token-strided, each token's values packed."""
    d_inner, gn = nheads * HD, NG * DS
    xbc = torch.cat(
        [p["x"].reshape(1, t, -1), p["B"].reshape(1, t, -1), p["C"].reshape(1, t, -1)],
        dim=-1,
    ).contiguous()
    proj = torch.zeros(
        1, t, 2 * d_inner + 2 * gn + nheads, dtype=torch.bfloat16, device=DEVICE
    )
    proj[..., -nheads:] = p["dt"]
    views = dict(
        x=xbc[..., :d_inner].view(1, t, nheads, HD),
        B=xbc[..., d_inner : d_inner + gn].view(1, t, NG, DS),
        C=xbc[..., d_inner + gn :].view(1, t, NG, DS),
        dt=proj[..., -nheads:],
    )
    assert not any(v.is_contiguous() for v in views.values())
    return views


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
@pytest.mark.parametrize(
    "lengths", [(300,), (40,), (5, 0, 200, 129), (12416,)], ids=str
)
@pytest.mark.parametrize("states", [False, True])
def test_projection_views_are_read_in_place(nheads, lengths, states, monkeypatch):
    """Slices of a fused projection (token-strided, packed within a token)
    with an fp32 dt_bias are read by the kernel directly: no input is copied,
    and outputs and final states are bit for bit those of the same call on
    contiguous copies."""
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    _skip_unless_resident(nheads)
    t = sum(lengths)
    p = _make_inputs(t, nheads, seed=41)
    p["dt_bias"] = p["dt_bias"].float() + 2.0**-12
    packed = len(lengths) > 1
    initial = (
        _initial_states(len(lengths), nheads, torch.float32, seed=42)
        if states
        else None
    )
    ssd = _make_ssd(
        nheads,
        backend="specialized",
        has_initial_states=states,
        state_dtype=torch.float32,
    )
    cu = _cu(lengths) if packed else None

    def call(x, dt, b, c):
        return ssd.run(
            x=x,
            dt=dt,
            A=p["A"],
            B=b,
            C=c,
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            initial_states=initial,
            cu_seqlens=cu,
            return_final_states=states,
        )

    base_out, base_states = call(
        p["x"].view(1, t, nheads, HD),
        p["dt"].view(1, t, nheads),
        p["B"].view(1, t, NG, DS),
        p["C"].view(1, t, NG, DS),
    )
    v = _projection_views(p, t, nheads)
    before = impl.specialized_ssd_prefill_stats()
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.Tensor, "contiguous", lambda *a, **k: pytest.fail("input copied")
        )
        out, final = call(v["x"], v["dt"], v["B"], v["C"])
    after = impl.specialized_ssd_prefill_stats()
    assert after["strided_input_dispatches"] == before["strided_input_dispatches"] + 1
    assert after["strided_input_copies"] == before["strided_input_copies"]
    assert after["fallback_dispatches"] == before["fallback_dispatches"]
    assert torch.equal(out, base_out)
    if states:
        assert torch.equal(final, base_states)
    else:
        assert final is None and base_states is None
    ref_y, ref_states = _reference_sequences(p, lengths, nheads, initial)
    assert _rel_max(out.view(t, nheads, HD), ref_y) <= REL_TOL
    if states:
        assert _rel_max(final, ref_states) <= REL_TOL


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_projection_views_large_step(nheads):
    """The large-step replay path reads token-strided inputs in place too."""
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    _skip_unless_resident(nheads)
    lengths = (129, 70)
    t = sum(lengths)
    p = _make_inputs(t, nheads, seed=3)
    for value in p.values():
        value.zero_()
    p["dt"][64] = 2.0**30
    p["B"][:, :, 0] = 1.0
    p["C"][:, :, 0] = 1.0
    p["x"].fill_(2.0**-30)
    p["A"].fill_(-1.0)
    p["dt_bias"] = p["dt_bias"].float()
    initial = torch.zeros(2, nheads, HD, DS, dtype=torch.float32, device=DEVICE)
    initial[:, :, :, 0] = 0.25
    ssd = _make_ssd(
        nheads,
        backend="specialized",
        has_initial_states=True,
        state_dtype=torch.float32,
    )
    v = _projection_views(p, t, nheads)
    before = impl.specialized_ssd_prefill_stats()["strided_input_dispatches"]
    out, finals = ssd.run(
        x=v["x"],
        dt=v["dt"],
        A=p["A"],
        B=v["B"],
        C=v["C"],
        D=p["D"],
        dt_bias=p["dt_bias"],
        dt_softplus=True,
        initial_states=initial,
        cu_seqlens=_cu(lengths),
        return_final_states=True,
    )
    assert (
        impl.specialized_ssd_prefill_stats()["strided_input_dispatches"] == before + 1
    )
    ref_y, ref_states = _reference_sequences(p, lengths, nheads, initial)
    assert _rel_max(out.view(t, nheads, HD), ref_y) <= REL_TOL
    assert _rel_max(finals, ref_states) <= REL_TOL


def _projection_graph_worker(device, nh):
    from flashinfer.mamba import specialized_ssd_prefill_warmup
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    torch.cuda.set_device(device)
    lengths = (130, 60, 194)
    t = sum(lengths)
    p = _make_inputs(t, nh, seed=9)
    p["dt_bias"] = p["dt_bias"].float()
    v = _projection_views(p, t, nh)
    initial = _initial_states(len(lengths), nh, torch.float32, seed=10)
    ssd = _make_ssd(nh, has_initial_states=True, state_dtype=torch.float32)
    cu = _cu(lengths)

    def call():
        return ssd.run(
            x=v["x"],
            dt=v["dt"],
            A=p["A"],
            B=v["B"],
            C=v["C"],
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            initial_states=initial,
            cu_seqlens=cu,
            return_final_states=True,
        )

    # The entry that reads strided inputs has its own first-call setup: a
    # process that has only run the contiguous entries does not dispatch it
    # under capture, and warmup() covers it.
    ssd.run(
        x=p["x"].view(1, t, nh, HD),
        dt=p["dt"].view(1, t, nh),
        A=p["A"],
        B=p["B"].view(1, t, NG, DS),
        C=p["C"].view(1, t, NG, DS),
        D=p["D"],
        dt_bias=p["dt_bias"],
        dt_softplus=True,
        initial_states=initial,
        cu_seqlens=cu,
        return_final_states=True,
    )
    torch.cuda.synchronize()
    refused = impl.specialized_ssd_prefill_stats()["fallback_reasons"]
    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(NotImplementedError, match="capture_unwarmed"),
        torch.cuda.graph(graph),
    ):
        call()
    assert (
        impl.specialized_ssd_prefill_stats()["fallback_reasons"]["capture_unwarmed"]
        == refused.get("capture_unwarmed", 0) + 1
    )
    specialized_ssd_prefill_warmup(nh, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, states = call()
    for other in ((130, 60, 194), (1, 250, 133)):
        cu.copy_(_cu(other))
        initial.neg_()
        out.fill_(float("nan"))
        states.fill_(float("nan"))
        graph.replay()
        eager_out, eager_states = call()
        assert torch.equal(out, eager_out)
        assert torch.equal(states, eager_states)
        ref_y, ref_states = _reference_sequences(p, other, nh, initial)
        assert _rel_max(eager_out.view(t, nh, HD), ref_y) <= REL_TOL
        assert _rel_max(eager_states, ref_states) <= REL_TOL


@requires_toolkit
@pytest.mark.parametrize("nh", [64, 128])
def test_projection_views_graph_replay(nh):
    import multiprocessing

    _skip_unless_resident(nh)
    child = multiprocessing.get_context("spawn").Process(
        target=_projection_graph_worker, args=(torch.cuda.current_device(), nh)
    )
    child.start()
    try:
        child.join(timeout=600)
        assert child.exitcode == 0, f"graph worker exit code: {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
            child.join()


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_unaligned_token_stride_is_copied(nheads):
    """A view the kernel cannot read in place (here: a token stride that is
    not a multiple of 16 bytes for x) is copied and gives the same bits."""
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    _skip_unless_resident(nheads)
    t = 200
    p = _make_inputs(t, nheads, seed=43)
    p["dt_bias"] = p["dt_bias"].float()
    ssd = _make_ssd(nheads, backend="specialized")
    wide = torch.zeros(t, nheads * HD + 3, dtype=torch.bfloat16, device=DEVICE)
    wide[:, : nheads * HD] = p["x"].reshape(t, -1)
    x = wide[:, : nheads * HD].view(1, t, nheads, HD)
    assert not x.is_contiguous() and not impl._reads_in_place(x, True)

    def call(xv):
        out, _ = ssd.run(
            x=xv,
            dt=p["dt"].view(1, t, nheads),
            A=p["A"],
            B=p["B"].view(1, t, NG, DS),
            C=p["C"].view(1, t, NG, DS),
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            return_final_states=False,
        )
        return out

    base = call(p["x"].view(1, t, nheads, HD))
    before = impl.specialized_ssd_prefill_stats()
    out = call(x)
    after = impl.specialized_ssd_prefill_stats()
    assert after["strided_input_copies"] == before["strided_input_copies"] + 1
    assert after["strided_input_dispatches"] == before["strided_input_dispatches"]
    assert torch.equal(out, base)


def _sequence_graph_worker(device, nh):
    from flashinfer.mamba import specialized_ssd_prefill_warmup

    torch.cuda.set_device(device)
    specialized_ssd_prefill_warmup(nh, device=device)
    lengths = (130, 60, 194)
    t = sum(lengths)
    p = _make_inputs(t, nh, seed=9)
    initial = _initial_states(len(lengths), nh, torch.bfloat16, seed=10)
    ssd = _make_ssd(nh, has_initial_states=True)
    cu = _cu(lengths)

    def call():
        return ssd.run(
            x=p["x"].view(1, t, nh, HD),
            dt=p["dt"].view(1, t, nh),
            A=p["A"],
            B=p["B"].view(1, t, NG, DS),
            C=p["C"].view(1, t, NG, DS),
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            initial_states=initial,
            cu_seqlens=cu,
            return_final_states=True,
        )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, states = call()
    # The offsets and the states are read on the device at replay time.
    for other in ((130, 60, 194), (1, 250, 133), (384, 0, 0)):
        cu.copy_(_cu(other))
        initial.neg_()
        out.fill_(float("nan"))
        states.fill_(float("nan"))
        graph.replay()
        eager_out, eager_states = call()
        assert torch.equal(out, eager_out)
        assert torch.equal(states, eager_states)
        ref_y, ref_states = _reference_sequences(p, other, nh, initial)
        assert _rel_max(eager_out.view(t, nh, HD), ref_y) <= REL_TOL
        assert _rel_max(eager_states, ref_states) <= REL_TOL


@requires_toolkit
@pytest.mark.parametrize("nh", [64, 128])
def test_sequence_form_graph_replay_reads_offsets_on_device(nh):
    import multiprocessing

    _skip_unless_resident(nh)
    child = multiprocessing.get_context("spawn").Process(
        target=_sequence_graph_worker, args=(torch.cuda.current_device(), nh)
    )
    child.start()
    try:
        child.join(timeout=600)
        assert child.exitcode == 0, f"graph worker exit code: {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
            child.join()


@requires_toolkit
@pytest.mark.parametrize("nheads", [64, 128])
def test_large_step_with_states(nheads):
    """The large-step replay path starts from the initial state and returns
    the final state as well."""
    _skip_unless_resident(nheads)
    lengths = (129, 70)
    t = sum(lengths)
    p = _make_inputs(t, nheads, seed=3)
    for value in p.values():
        value.zero_()
    p["dt"][64] = 2.0**30
    p["B"][:, :, 0] = 1.0
    p["C"][:, :, 0] = 1.0
    p["x"].fill_(2.0**-30)
    p["A"].fill_(-1.0)
    initial = torch.zeros(2, nheads, HD, DS, dtype=torch.float32, device=DEVICE)
    initial[:, :, :, 0] = 0.25
    ssd = _make_ssd(
        nheads,
        backend="specialized",
        has_initial_states=True,
        state_dtype=torch.float32,
    )
    out, finals = _run_sequences(ssd, p, lengths, nheads, initial)
    ref_y, ref_states = _reference_sequences(p, lengths, nheads, initial)
    assert _rel_max(out, ref_y) <= REL_TOL
    assert _rel_max(finals, ref_states) <= REL_TOL


@pytest.mark.parametrize(
    "case",
    [
        "initial_without_flag",
        "initial_shape",
        "initial_dtype",
        "cu_dtype",
        "cu_cpu",
        "num_seqs",
        "fp16_state",
    ],
)
def test_sequence_form_refusals(monkeypatch, case):
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as backend

    monkeypatch.setattr(
        backend, "_kernel_entry_seq", lambda: pytest.fail("entered JIT")
    )
    nh, lengths = 64, (100, 156)
    t = sum(lengths)
    p = _make_inputs(t, nh, seed=1)
    kwargs = dict(has_initial_states=True)
    initial = torch.zeros(2, nh, HD, DS, dtype=torch.bfloat16, device=DEVICE)
    cu = _cu(lengths)
    num_seqs = None
    reason = {
        "initial_without_flag": "initial_states_without_constructor_flag",
        "initial_shape": "initial_states_form",
        "initial_dtype": "initial_states_form",
        "cu_dtype": "cu_seqlens_form",
        "cu_cpu": "cu_seqlens_form",
        "num_seqs": "num_seqs_mismatch",
    }.get(case)
    if case == "fp16_state":
        with pytest.raises(NotImplementedError, match=r"reason: state_dtype\)"):
            _make_ssd(nh, backend="specialized", state_dtype=torch.float16)
        return
    if case == "initial_without_flag":
        kwargs = {}
    elif case == "initial_shape":
        initial = initial[:1]
    elif case == "initial_dtype":
        initial = initial.float()
    elif case == "cu_dtype":
        cu = cu.long()
    elif case == "cu_cpu":
        cu = cu.cpu()
    elif case == "num_seqs":
        num_seqs = 3
    ssd = _make_ssd(nh, backend="specialized", **kwargs)
    with pytest.raises(NotImplementedError, match=rf"reason: {reason}\)"):
        ssd.run(
            x=p["x"].view(1, t, nh, HD),
            dt=p["dt"].view(1, t, nh),
            A=p["A"],
            B=p["B"].view(1, t, NG, DS),
            C=p["C"].view(1, t, NG, DS),
            D=p["D"],
            dt_bias=p["dt_bias"],
            dt_softplus=True,
            initial_states=initial,
            cu_seqlens=cu,
            num_seqs=num_seqs,
            return_final_states=True,
        )


@requires_toolkit
@pytest.mark.parametrize("nh", [64, 128])
@pytest.mark.gpu_resources(count=2)
def test_capture_guard_uses_operand_device(nh, monkeypatch):
    from flashinfer.mamba.specialized import ssd_prefill_sm120 as impl

    devices = [
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(i) == (12, 0)
        and (
            nh == 64 or torch.cuda.get_device_properties(i).multi_processor_count >= 136
        )
    ]
    if len(devices) < 2:
        pytest.skip("requires two eligible SM120 devices")
    a, b = devices[:2]
    t = 65
    with torch.cuda.device(a):
        ssd = _make_ssd(nh)
        p = _make_inputs(t, nh, seed=71)
        out = torch.empty_like(p["x"]).unsqueeze(0)
        _run(ssd, p, t, nh, out)
        torch.cuda.synchronize(a)
        stream = torch.cuda.Stream(device=a)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.cuda.device(b):
            _run(ssd, p, t, nh, out)
            assert torch.cuda.current_device() == b
        for _ in range(3):
            p["x"].neg_()
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(a)
            with torch.cuda.device(b):
                expected = _run(ssd, p, t, nh)
                assert torch.cuda.current_device() == b
            torch.cuda.synchronize(a)
            assert torch.equal(out[0].view(torch.int16), expected.view(torch.int16))
        # Capture status remains dynamic even after immutable facts are cached.
        with monkeypatch.context() as patch:
            patch.setattr(impl, "_warmed", set())
            empty = torch.cuda.CUDAGraph()
            with torch.cuda.graph(empty, stream=stream), torch.cuda.device(b):
                with pytest.raises(NotImplementedError, match="capture_unwarmed"):
                    _run(ssd, p, t, nh, out)
                assert torch.cuda.current_device() == b
