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

"""Correctness, numerical stress, CUDA Graph, and concurrency tests for the
experimental SM90 Mamba2 SSD prefill backend (Issue #9563)."""

import math
import os
import subprocess
import sys
import warnings
from typing import Optional, Tuple

import pytest
import torch
import torch.nn.functional as F

from flashinfer.api_logging import ExperimentalWarning
from flashinfer.experimental.sm90_ssd_combined import (
    bmm_cb,
    chunk_cumsum,
    chunk_scan,
    chunk_state,
    pass_state,
    sm90_ssd_combined_fwd,
)
from flashinfer.experimental.sm90_ssd_combined.support import (
    sm90_ssd_combined_requirement,
)
from flashinfer.utils import is_sm90a_supported


def _is_sm90() -> bool:
    if not torch.cuda.is_available():
        return False
    return is_sm90a_supported(torch.device("cuda"))


_requires_sm90 = pytest.mark.skipif(
    not _is_sm90(),
    reason="SM90 Mamba2 SSD prefill tests require an SM90a (Hopper) GPU with CUDA >= 12.3",
)


# ---------------------------------------------------------------------------
# Reference Oracle & Test Helpers
# ---------------------------------------------------------------------------


def _fp64_reference(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    initial_states: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    num_seqs: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token FP64 recurrence oracle (batched and packed varlen)."""
    batch, seqlen, nheads, headdim = x.shape
    _, _, ngroups, dstate = B.shape
    rep = nheads // ngroups

    xf = x.to(torch.float64)
    dtf = dt.to(torch.float64)
    if dt_bias is not None:
        dtf = dtf + dt_bias.to(torch.float64)[None, None, :]
    if dt_softplus:
        dtf = F.softplus(dtf)
    dtf = dtf.clamp(min=dt_limit[0], max=dt_limit[1])

    Af = A.to(torch.float64)
    Bf = B.to(torch.float64).repeat_interleave(rep, dim=2)
    Cf = C.to(torch.float64).repeat_interleave(rep, dim=2)
    Df = (
        None
        if D is None
        else (
            D.to(torch.float64).reshape(nheads, 1)
            if D.ndim == 1
            else D.to(torch.float64)
        )
    )
    zf = z.to(torch.float64) if z is not None else None

    if cu_seqlens is not None or seq_idx is not None:
        assert batch == 1
        if cu_seqlens is not None:
            cs = cu_seqlens.cpu().tolist()
            n_seqs = len(cs) - 1
            bounds = [(cs[s], cs[s + 1]) for s in range(n_seqs)]
        else:
            assert seq_idx is not None
            si = seq_idx[0].cpu().tolist()
            n_seqs = (
                num_seqs
                if num_seqs is not None
                else (
                    initial_states.shape[0]
                    if initial_states is not None
                    else max(si) + 1
                )
            )
            bounds = [(0, 0) for _ in range(n_seqs)]
            for t, s in enumerate(si):
                if t == 0 or si[t - 1] != s:
                    bounds[s] = (t, bounds[s][1])
                if t == seqlen - 1 or si[t + 1] != s:
                    bounds[s] = (bounds[s][0], t + 1)

        out = torch.empty_like(xf)
        final_h = torch.zeros(
            n_seqs, nheads, headdim, dstate, dtype=torch.float64, device=x.device
        )
        for s, (start, end) in enumerate(bounds):
            if initial_states is not None:
                h = initial_states[s].to(torch.float64).clone()
            else:
                h = torch.zeros(
                    nheads, headdim, dstate, dtype=torch.float64, device=x.device
                )
            for t in range(start, end):
                step = dtf[0, t, :]
                decay = torch.exp(step * Af)
                h = decay[:, None, None] * h + step[:, None, None] * (
                    xf[0, t, :, :, None] * Bf[0, t, :, None, :]
                )
                y = torch.einsum("hdn,hn->hd", h, Cf[0, t, :, :])
                if Df is not None:
                    y = y + Df * xf[0, t, :, :]
                if zf is not None:
                    zt = zf[0, t, :, :]
                    y = y * (zt * torch.sigmoid(zt))
                out[0, t, :, :] = y
            final_h[s] = h
        return out, final_h

    if initial_states is not None:
        h = initial_states.to(torch.float64).clone()
    else:
        h = torch.zeros(
            batch, nheads, headdim, dstate, dtype=torch.float64, device=x.device
        )

    out = torch.empty_like(xf)
    for t in range(seqlen):
        step = dtf[:, t, :]
        decay = torch.exp(step * Af[None, :])
        h = decay[:, :, None, None] * h + step[:, :, None, None] * (
            xf[:, t, :, :, None] * Bf[:, t, :, None, :]
        )
        y = torch.einsum("bhdn,bhn->bhd", h, Cf[:, t, :, :])
        if Df is not None:
            y = y + Df[None, :, :] * xf[:, t, :, :]
        if zf is not None:
            zt = zf[:, t, :, :]
            y = y * (zt * torch.sigmoid(zt))
        out[:, t, :, :] = y

    return out, h


def _make_inputs(
    batch: int,
    seqlen: int,
    nheads: int,
    ngroups: int,
    headdim: int,
    dstate: int,
    *,
    seed: int = 42,
    scale: float = 1.0,
    d_mode: Optional[str] = "1d",
    use_z: bool = True,
    use_dt_bias: bool = True,
    use_initial_states: bool = True,
    state_dtype: torch.dtype = torch.float32,
    dt_dtype: torch.dtype = torch.float32,
    dt_bias_dtype: torch.dtype = torch.float32,
    device: str = "cuda",
) -> dict:
    """Create reproducible random inputs matching the SM90 SSD contract."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def _randn(shape, dtype=torch.float32, mult=1.0):
        return (
            torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * mult
        ).to(dtype)

    x = _randn((batch, seqlen, nheads, headdim), dtype=torch.bfloat16, mult=0.5 * scale)
    B = _randn(
        (batch, seqlen, ngroups, dstate), dtype=torch.bfloat16, mult=0.25 * scale
    )
    C = _randn(
        (batch, seqlen, ngroups, dstate), dtype=torch.bfloat16, mult=0.25 * scale
    )
    dt = (_randn((batch, seqlen, nheads), dtype=torch.float32) - 1.5).to(dt_dtype)
    A = -(
        torch.rand((nheads,), generator=gen, device=device, dtype=torch.float32) * 0.5
        + 0.1
    )
    dt_bias = _randn((nheads,), dtype=dt_bias_dtype, mult=0.3) if use_dt_bias else None

    if d_mode == "1d":
        D = _randn((nheads,), dtype=torch.bfloat16)
    elif d_mode == "2d":
        D = _randn((nheads, headdim), dtype=torch.bfloat16)
    else:
        D = None

    z = (
        _randn((batch, seqlen, nheads, headdim), dtype=torch.bfloat16)
        if use_z
        else None
    )
    initial_states = (
        _randn((batch, nheads, headdim, dstate), dtype=state_dtype, mult=0.2 * scale)
        if use_initial_states
        else None
    )

    return dict(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        initial_states=initial_states,
    )


def _assert_ssd_close(
    got_out: torch.Tensor,
    got_fs: Optional[torch.Tensor],
    ref_out: torch.Tensor,
    ref_fs: Optional[torch.Tensor],
    *,
    out_rel_l2_tol: float = 1e-2,
    out_peak_tol: float = 2e-2,
    max_outlier_frac: float = 0.01,
    fs_rel_l2_tol: float = 1e-3,
) -> None:
    """Assert numerical accuracy against the FP64 recurrence oracle."""
    assert torch.isfinite(got_out).all(), "out contains non-finite values"
    out_diff = (got_out.to(torch.float64) - ref_out).abs()
    out_rel_l2 = float(
        out_diff.norm().item() / max(float(ref_out.norm().item()), 1e-12)
    )
    out_peak = float(
        out_diff.max().item() / max(float(ref_out.abs().max().item()), 1e-12)
    )
    ref_f32 = ref_out.float()
    outlier_frac = float(
        ((got_out.float() - ref_f32).abs() > (1e-2 + 1e-2 * ref_f32.abs()))
        .float()
        .mean()
        .item()
    )
    assert out_rel_l2 <= out_rel_l2_tol, (
        f"out rel_l2={out_rel_l2:.4e} > {out_rel_l2_tol}"
    )
    assert out_peak <= out_peak_tol, f"out peak_err={out_peak:.4e} > {out_peak_tol}"
    assert outlier_frac <= max_outlier_frac, (
        f"out outlier_frac={outlier_frac:.4%} > {max_outlier_frac:.2%}"
    )

    if ref_fs is not None:
        assert got_fs is not None, "Expected final_states tensor, got None"
        assert torch.isfinite(got_fs).all(), "final_states contains non-finite values"
        fs_diff = (got_fs.to(torch.float64) - ref_fs).abs()
        fs_rel_l2 = float(
            fs_diff.norm().item() / max(float(ref_fs.norm().item()), 1e-12)
        )
        assert fs_rel_l2 <= fs_rel_l2_tol, (
            f"final_states rel_l2={fs_rel_l2:.4e} > {fs_rel_l2_tol}"
        )


# ---------------------------------------------------------------------------
# Section A: Stage-by-Stage Parity & Caller Buffer Contract
# ---------------------------------------------------------------------------


@_requires_sm90
def test_combined_matches_five_stage_pipeline_bitwise():
    inputs = _make_inputs(
        batch=2,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )
    dt_softplus = True
    dt_limit = (0.0, 20.0)

    # Run the 5 stages individually
    dt_proc, dA_cs = chunk_cumsum(
        inputs["dt"],
        inputs["A"],
        chunk_size=128,
        dt_bias=inputs["dt_bias"],
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )
    S_local = chunk_state(inputs["x"], inputs["B"], dt_proc, dA_cs)
    S_in, fs_5stage = pass_state(S_local, dA_cs, init_state=inputs["initial_states"])
    CB = bmm_cb(inputs["B"], inputs["C"], chunk_size=128)
    assert torch.all(CB[..., :64, 64:] == 0), (
        "standalone bmm_cb must zero-initialize the strictly upper 64x64 quadrant"
    )
    out_5stage = chunk_scan(
        inputs["x"],
        inputs["C"],
        CB,
        dt_proc,
        dA_cs,
        S_in,
        D=inputs["D"],
        z=inputs["z"],
    )

    # Run the single-call combined entry point
    out_comb, fs_comb = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    assert fs_comb is not None
    assert torch.equal(out_comb, out_5stage)
    assert torch.equal(fs_comb, fs_5stage)


@_requires_sm90
def test_caller_buffers_and_return_final_states_flag():
    inputs = _make_inputs(
        batch=2,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )
    dt_softplus = True
    dt_limit = (0.0, 20.0)

    out_ref, fs_ref = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    out_buf = torch.full_like(inputs["x"], float("nan"))
    fs_buf = torch.full_like(inputs["initial_states"], float("nan"))

    out_got, fs_got = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        out=out_buf,
        final_states=fs_buf,
    )

    assert fs_got is not None
    assert out_got.data_ptr() == out_buf.data_ptr()
    assert fs_got.data_ptr() == fs_buf.data_ptr()
    assert torch.equal(out_got, out_ref)
    assert torch.equal(fs_got, fs_ref)

    out_nf, fs_nf = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=False,
    )

    assert fs_nf is None
    assert torch.equal(out_nf, out_ref)

    with pytest.raises(ValueError, match="return_final_states=False"):
        sm90_ssd_combined_fwd(
            **inputs,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            final_states=fs_buf,
            return_final_states=False,
        )

    with pytest.raises(ValueError, match="overlap"):
        sm90_ssd_combined_fwd(
            **inputs, dt_softplus=dt_softplus, dt_limit=dt_limit, out=inputs["x"]
        )

    with pytest.raises(ValueError, match="overlap"):
        sm90_ssd_combined_fwd(
            **inputs, dt_softplus=dt_softplus, dt_limit=dt_limit, out=inputs["z"]
        )

    with pytest.raises(ValueError, match="overlap"):
        sm90_ssd_combined_fwd(
            **inputs,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            final_states=inputs["initial_states"],
        )


# ---------------------------------------------------------------------------
# Section B: Functional & Shape Matrix vs FP64 Oracle
# ---------------------------------------------------------------------------


@_requires_sm90
@pytest.mark.parametrize(
    "seqlen", [1, 3, 37, 63, 64, 65, 127, 128, 129, 257, 300, 4240]
)
def test_seqlen_edge_and_partial_chunks(seqlen: int):
    inputs = _make_inputs(
        batch=1,
        seqlen=seqlen,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )
    dt_softplus = True
    dt_limit = (0.0, 20.0)

    out_ref, fs_ref = _fp64_reference(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    out_got, fs_got = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
    )

    _assert_ssd_close(out_got, fs_got, out_ref, fs_ref)


@_requires_sm90
@pytest.mark.parametrize(
    "batch,nheads,ngroups,headdim,dstate",
    [
        (1, 8, 1, 64, 128),  # Primary Nemotron-3-Ultra target
        (2, 8, 1, 64, 128),  # Batched Nemotron target
        (1, 8, 2, 64, 64),  # Multi-group + smaller state
        (1, 8, 8, 128, 128),  # G == H + larger D & N (64 KB SMEM)
        (1, 16, 1, 64, 128),  # H=16 scale check
    ],
)
def test_geometry_matrix(
    batch: int, nheads: int, ngroups: int, headdim: int, dstate: int
):
    inputs = _make_inputs(
        batch=batch,
        seqlen=300,
        nheads=nheads,
        ngroups=ngroups,
        headdim=headdim,
        dstate=dstate,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )

    dt_softplus = True
    dt_limit = (0.0, 20.0)

    out_ref, fs_ref = _fp64_reference(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    out_got, fs_got = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
    )

    _assert_ssd_close(out_got, fs_got, out_ref, fs_ref)


@_requires_sm90
@pytest.mark.parametrize("d_mode", [None, "1d", "2d"])
@pytest.mark.parametrize("use_z", [False, True])
@pytest.mark.parametrize("use_dt_bias", [False, True])
@pytest.mark.parametrize("dt_softplus", [False, True])
@pytest.mark.parametrize("use_initial_states", [False, True])
def test_optional_arguments_matrix(
    d_mode: Optional[str],
    use_z: bool,
    use_dt_bias: bool,
    dt_softplus: bool,
    use_initial_states: bool,
):
    inputs = _make_inputs(
        batch=1,
        seqlen=193,
        nheads=8,
        ngroups=2,
        headdim=64,
        dstate=128,
        d_mode=d_mode,
        use_z=use_z,
        use_dt_bias=use_dt_bias,
        use_initial_states=use_initial_states,
    )

    dt_limit = (0.0, 20.0)

    out_ref, fs_ref = _fp64_reference(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    out_got, fs_got = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
    )

    _assert_ssd_close(out_got, fs_got, out_ref, fs_ref)


# ---------------------------------------------------------------------------
# Section C: Numerical & Adversarial Stress Tests (Issue #9563 / PR #9574)
# ---------------------------------------------------------------------------


@_requires_sm90
def test_4x_operand_magnitude_scaling():
    inputs = _make_inputs(
        batch=2,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="2d",
        scale=4.0,
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )
    dt_softplus = True
    dt_limit = (0.0, 20.0)

    out_ref, fs_ref = _fp64_reference(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    out_got, fs_got = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
    )

    _assert_ssd_close(out_got, fs_got, out_ref, fs_ref)


@_requires_sm90
@pytest.mark.parametrize(
    "dt_val,A_val,dt_softplus",
    [
        (1e-6, -0.5, False),  # Tiny dt (near-identity decay)
        (10.0, -0.5, False),  # Large dt (fast decay)
        (0.0, -1.0, False),  # Exact zero dt (zero decay, zero update)
        (0.5, -10.0, False),  # Large negative A
    ],
)
def test_extreme_dt_and_A_regimes(dt_val: float, A_val: float, dt_softplus: bool):
    inputs = _make_inputs(
        batch=2,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="1d",
        use_z=True,
        use_dt_bias=False,  # Keep exact dt_val without bias shift
        use_initial_states=True,
    )
    inputs["dt"] = torch.full_like(inputs["dt"], dt_val)
    inputs["A"] = torch.full_like(inputs["A"], A_val)

    dt_limit = (0.0, 20.0)

    out_ref, fs_ref = _fp64_reference(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    out_got, fs_got = sm90_ssd_combined_fwd(
        **inputs,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
    )

    _assert_ssd_close(out_got, fs_got, out_ref, fs_ref)


@_requires_sm90
@pytest.mark.parametrize("seqlen", [3, 129])
def test_large_step_prefix_sum_absorption(seqlen: int):
    # PR #9574 Review #34 repro: a single giant dt step must not absorb
    # subsequent smaller dA steps in the FP32 prefix sum.
    device = torch.device("cuda")
    x = torch.zeros((1, seqlen, 1, 8), device=device, dtype=torch.bfloat16)
    x[:, :, :, 0] = 2.0**-30
    dt = torch.zeros((1, seqlen, 1), device=device, dtype=torch.float32)
    dt[0, 0, 0] = float(2**30)
    A = torch.tensor([-1.0], device=device, dtype=torch.float32)
    B = torch.zeros((1, seqlen, 1, 8), device=device, dtype=torch.bfloat16)
    C = torch.zeros((1, seqlen, 1, 8), device=device, dtype=torch.bfloat16)
    B[:, :, :, 0] = 1.0
    C[:, :, :, 0] = 1.0

    out_ref, fs_ref = _fp64_reference(x, dt, A, B, C, dt_softplus=True)
    out_got, fs_got = sm90_ssd_combined_fwd(
        x, dt, A, B, C, dt_softplus=True, state_dtype=torch.float32
    )

    assert fs_got is not None
    assert torch.isfinite(out_got).all() and torch.isfinite(fs_got).all()
    got_first3 = out_got[0, :3, 0, 0].float()
    ref_first3 = out_ref[0, :3, 0, 0].float()
    assert torch.allclose(got_first3, ref_first3, atol=1e-2, rtol=1e-2), (
        f"Prefix-sum absorption detected: got {got_first3.tolist()}, expected {ref_first3.tolist()}"
    )
    assert torch.allclose(fs_got.float(), fs_ref.float(), atol=1e-5, rtol=1e-5)


@_requires_sm90
@pytest.mark.parametrize("seqlen,boundary", [(65, 64), (129, 128), (193, 128)])
def test_cross_boundary_cancellation(seqlen: int, boundary: int):
    # PR #9574 Review #62 repro: large cancelling state components across
    # chunk/sub-chunk boundaries must preserve the small 2^-10 signal.
    device = torch.device("cuda")
    x = torch.zeros((1, seqlen, 1, 8), device=device, dtype=torch.bfloat16)
    x[:, boundary - 2 : boundary, :, 0] = 1024.0
    B = torch.zeros((1, seqlen, 1, 8), device=device, dtype=torch.bfloat16)
    B[:, boundary - 2, :, 0] = 1.0
    B[:, boundary - 2, :, 1] = 1.0
    B[:, boundary - 1, :, 0] = 2.0**-10
    C = torch.zeros((1, seqlen, 1, 8), device=device, dtype=torch.bfloat16)
    C[:, boundary, :, 0] = 1.0
    C[:, boundary, :, 1] = -1.0
    dt = torch.zeros((1, seqlen, 1), device=device, dtype=torch.float32)
    A = torch.tensor([-1.0], device=device, dtype=torch.float32)

    out_ref, _ = _fp64_reference(x, dt, A, B, C, dt_softplus=True)
    out_got, _ = sm90_ssd_combined_fwd(x, dt, A, B, C, dt_softplus=True)

    got_val = float(out_got[0, boundary, 0, 0].float().item())
    ref_val = float(out_ref[0, boundary, 0, 0].item())
    expected = math.log(2.0) / 2.0
    assert abs(ref_val - expected) < 1e-6
    assert abs(got_val - ref_val) < 5e-3, (
        f"Cross-boundary cancellation lost at boundary={boundary}: "
        f"got={got_val:.6f}, expected={ref_val:.6f}"
    )


@_requires_sm90
def test_bitwise_determinism():
    inputs = _make_inputs(
        batch=2,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )
    out1, fs1 = sm90_ssd_combined_fwd(**inputs, dt_softplus=True)
    out2, fs2 = sm90_ssd_combined_fwd(**inputs, dt_softplus=True)

    assert fs1 is not None and fs2 is not None
    assert torch.equal(out1, out2)
    assert torch.equal(fs1, fs2)


# ---------------------------------------------------------------------------
# Section D: CUDA Graph Replay & Multi-Stream Concurrency (PR #9574)
# ---------------------------------------------------------------------------


@_requires_sm90
def test_cuda_graph_changed_input_replay():
    inputs = _make_inputs(
        batch=1,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )

    out_buf = torch.empty_like(inputs["x"])
    fs_buf = torch.empty_like(inputs["initial_states"])

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sm90_ssd_combined_fwd(
            **inputs, dt_softplus=True, out=out_buf, final_states=fs_buf
        )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sm90_ssd_combined_fwd(
            **inputs, dt_softplus=True, out=out_buf, final_states=fs_buf
        )

    new_inputs = _make_inputs(
        batch=1,
        seqlen=300,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        seed=123,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
    )

    out_buf.fill_(float("nan"))
    fs_buf.fill_(float("nan"))

    for k, v in new_inputs.items():
        if v is not None:
            inputs[k].copy_(v)

    g.replay()

    # Verify bitwise equality against fresh eager run
    out_ref = torch.empty_like(inputs["x"])
    fs_ref = torch.empty_like(inputs["initial_states"])
    sm90_ssd_combined_fwd(
        **new_inputs, dt_softplus=True, out=out_ref, final_states=fs_ref
    )
    assert torch.equal(out_buf, out_ref)
    assert torch.equal(fs_buf, fs_ref)


@_requires_sm90
def test_cuda_graph_cold_shape_capture():
    # 1. Warm up JIT on tiny shape T=3 (D=64, N=128) on a non-default stream.
    warm_inputs = _make_inputs(
        batch=1, seqlen=3, nheads=8, ngroups=1, headdim=64, dstate=128, seed=7
    )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sm90_ssd_combined_fwd(**warm_inputs, dt_softplus=True)
    torch.cuda.current_stream().wait_stream(s)

    # 2. Capture a different, never-warmed shape (T=5350, D=64, N=128) into a CUDAGraph.
    cold_inputs = _make_inputs(
        batch=1, seqlen=5350, nheads=8, ngroups=1, headdim=64, dstate=128, seed=99
    )
    out_buf = torch.full_like(cold_inputs["x"], float("nan"))
    fs_buf = torch.full_like(cold_inputs["initial_states"], float("nan"))

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sm90_ssd_combined_fwd(
            **cold_inputs, dt_softplus=True, out=out_buf, final_states=fs_buf
        )

    out_buf.fill_(float("nan"))
    fs_buf.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()

    out_ref, fs_ref = sm90_ssd_combined_fwd(**cold_inputs, dt_softplus=True)
    assert fs_ref is not None
    assert torch.equal(out_buf, out_ref)
    assert torch.equal(fs_buf, fs_ref)


@_requires_sm90
def test_concurrent_two_stream_execution():
    inputs_a = _make_inputs(
        batch=1, seqlen=512, nheads=8, ngroups=1, headdim=64, dstate=128, seed=11
    )
    inputs_b = _make_inputs(
        batch=2, seqlen=300, nheads=8, ngroups=2, headdim=64, dstate=128, seed=29
    )

    # Serial ground-truth controls on default stream
    ref_out_a, ref_fs_a = sm90_ssd_combined_fwd(**inputs_a, dt_softplus=True)
    ref_out_b, ref_fs_b = sm90_ssd_combined_fwd(**inputs_b, dt_softplus=True)
    torch.cuda.synchronize()
    assert ref_fs_a is not None and ref_fs_b is not None

    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()

    for _ in range(5):
        with torch.cuda.stream(stream_a):
            got_out_a, got_fs_a = sm90_ssd_combined_fwd(**inputs_a, dt_softplus=True)
        with torch.cuda.stream(stream_b):
            got_out_b, got_fs_b = sm90_ssd_combined_fwd(**inputs_b, dt_softplus=True)

        stream_a.synchronize()
        stream_b.synchronize()

        assert got_fs_a is not None and got_fs_b is not None
        assert torch.equal(got_out_a, ref_out_a)
        assert torch.equal(got_fs_a, ref_fs_a)
        assert torch.equal(got_out_b, ref_out_b)
        assert torch.equal(got_fs_b, ref_fs_b)


# ---------------------------------------------------------------------------
# Section E: CPU-Only Validation Tests (must pass with CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


def test_cpu_validation_rejects_invalid_inputs():
    x_cpu = torch.zeros((1, 16, 8, 64), dtype=torch.bfloat16)
    dt_cpu = torch.zeros((1, 16, 8), dtype=torch.float32)
    A_cpu = -torch.ones((8,), dtype=torch.float32)
    B_cpu = torch.zeros((1, 16, 1, 128), dtype=torch.bfloat16)
    C_cpu = torch.zeros((1, 16, 1, 128), dtype=torch.bfloat16)
    dt_proc_cpu = torch.zeros((1, 8, 1, 128), dtype=torch.float32)
    dA_cs_cpu = torch.zeros((1, 8, 1, 128), dtype=torch.float32)
    S_cpu = torch.zeros((1, 1, 8, 64, 128), dtype=torch.float32)
    CB_cpu = torch.zeros((1, 1, 1, 128, 128), dtype=torch.float32)

    with pytest.raises(ValueError, match="chunk_size must be 128"):
        sm90_ssd_combined_fwd(x_cpu, dt_cpu, A_cpu, B_cpu, C_cpu, chunk_size=64)

    with pytest.raises(ValueError, match="4D"):
        sm90_ssd_combined_fwd(x_cpu[0], dt_cpu, A_cpu, B_cpu, C_cpu)

    with pytest.raises(ValueError, match="CUDA"):
        sm90_ssd_combined_fwd(x_cpu, dt_cpu, A_cpu, B_cpu, C_cpu)

    with pytest.raises(ValueError, match="CUDA"):
        chunk_cumsum(dt_cpu, A_cpu)

    with pytest.raises(ValueError, match="CUDA"):
        chunk_state(x_cpu, B_cpu, dt_proc_cpu, dA_cs_cpu)

    with pytest.raises(ValueError, match="CUDA"):
        pass_state(S_cpu, dA_cs_cpu)

    with pytest.raises(ValueError, match="CUDA"):
        bmm_cb(B_cpu, C_cpu)

    with pytest.raises(ValueError, match="CUDA"):
        chunk_scan(x_cpu, C_cpu, CB_cpu, dt_proc_cpu, dA_cs_cpu, S_cpu)


@_requires_sm90
def test_wgmma_contract_validation():
    dev = torch.device("cuda")
    x_ok = torch.zeros((1, 16, 2, 16), dtype=torch.bfloat16, device=dev)
    dt_ok = torch.zeros((1, 16, 2), dtype=torch.float32, device=dev)
    A_ok = -torch.ones((2,), dtype=torch.float32, device=dev)
    B_ok = torch.zeros((1, 16, 1, 16), dtype=torch.bfloat16, device=dev)
    C_ok = torch.zeros((1, 16, 1, 16), dtype=torch.bfloat16, device=dev)
    dt_proc_ok = torch.zeros((1, 2, 1, 128), dtype=torch.float32, device=dev)
    dA_cs_ok = torch.zeros((1, 2, 1, 128), dtype=torch.float32, device=dev)
    CB_ok = torch.zeros((1, 1, 1, 128, 128), dtype=torch.float32, device=dev)

    # Non-multiple-of-8 headdim
    x_bad_d = torch.zeros((1, 16, 2, 12), dtype=torch.bfloat16, device=dev)
    S_bad_d = torch.zeros((1, 1, 2, 12, 16), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="headdim must be divisible by 8"):
        sm90_ssd_combined_fwd(x_bad_d, dt_ok, A_ok, B_ok, C_ok)
    with pytest.raises(ValueError, match="headdim must be divisible by 8"):
        chunk_state(x_bad_d, B_ok, dt_proc_ok, dA_cs_ok)
    with pytest.raises(ValueError, match="headdim must be divisible by 8"):
        chunk_scan(x_bad_d, C_ok, CB_ok, dt_proc_ok, dA_cs_ok, S_bad_d)

    # Non-multiple-of-8 dstate
    B_bad_n = torch.zeros((1, 16, 1, 12), dtype=torch.bfloat16, device=dev)
    C_bad_n = torch.zeros((1, 16, 1, 12), dtype=torch.bfloat16, device=dev)
    S_bad_n = torch.zeros((1, 1, 2, 16, 12), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="dstate must be divisible by 8"):
        sm90_ssd_combined_fwd(x_ok, dt_ok, A_ok, B_bad_n, C_bad_n)
    with pytest.raises(ValueError, match="dstate must be divisible by 8"):
        chunk_state(x_ok, B_bad_n, dt_proc_ok, dA_cs_ok)
    with pytest.raises(ValueError, match="dstate must be divisible by 8"):
        bmm_cb(B_bad_n, C_bad_n)
    with pytest.raises(ValueError, match="dstate must be divisible by 8"):
        chunk_scan(x_ok, C_bad_n, CB_ok, dt_proc_ok, dA_cs_ok, S_bad_n)

    # Misaligned 16-byte data pointer (offset by 1 bf16 = 2 bytes)
    flat = torch.zeros((1 * 16 * 2 * 16 + 1,), dtype=torch.bfloat16, device=dev)
    x_unaligned = flat[1:].view(1, 16, 2, 16)
    S_ok = torch.zeros((1, 1, 2, 16, 16), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="16-byte aligned"):
        sm90_ssd_combined_fwd(x_unaligned, dt_ok, A_ok, B_ok, C_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        chunk_state(x_unaligned, B_ok, dt_proc_ok, dA_cs_ok)
    with pytest.raises(ValueError, match="16-byte aligned"):
        chunk_scan(x_unaligned, C_ok, CB_ok, dt_proc_ok, dA_cs_ok, S_ok)

    flat_b = torch.zeros((1 * 16 * 1 * 16 + 1,), dtype=torch.bfloat16, device=dev)
    B_unaligned = flat_b[1:].view(1, 16, 1, 16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        bmm_cb(B_unaligned, C_ok)


# ---------------------------------------------------------------------------
# Section F: Super-Chunk K3b_sc Unit, Stress, and CUDA Graph Tests
# ---------------------------------------------------------------------------


@_requires_sm90
@pytest.mark.parametrize(
    "batch,seqlen,nheads,ngroups,headdim,dstate,num_sc,d_mode,use_z,use_init",
    [
        (1, 512, 8, 1, 64, 128, 1, "1d", False, False),
        (1, 600, 8, 1, 64, 128, 2, "2d", True, True),
        (1, 1000, 16, 2, 128, 64, 3, "1d", True, True),
        (2, 700, 8, 2, 64, 128, 3, None, False, True),
        (1, 512, 8, 1, 32, 32, 2, "1d", False, True),
        (1, 600, 8, 1, 48, 96, 2, "2d", False, True),
    ],
)
def test_super_chunk_scan_direct_vs_fp64(
    batch, seqlen, nheads, ngroups, headdim, dstate, num_sc, d_mode, use_z, use_init
):
    """Direct K1_sc -> K2_sc -> K3a -> K3b_sc parity against the FP64 oracle."""
    from flashinfer.experimental.sm90_ssd_combined.jit import get_sm90_ssd_module

    inputs = _make_inputs(
        batch=batch,
        seqlen=seqlen,
        nheads=nheads,
        ngroups=ngroups,
        headdim=headdim,
        dstate=dstate,
        d_mode=d_mode,
        use_z=use_z,
        use_initial_states=use_init,
        seed=101,
    )
    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=True)

    nchunks = (seqlen + 127) // 128
    dev = inputs["x"].device
    dt_proc = torch.empty(
        (batch, nheads, nchunks, 128), dtype=torch.float32, device=dev
    )
    dA_cs = torch.empty((batch, nheads, nchunks, 128), dtype=torch.float32, device=dev)
    S_sc = torch.empty(
        (batch, num_sc, nheads, headdim, dstate), dtype=torch.float32, device=dev
    )
    dA_sc_end = torch.empty((batch, nheads, num_sc), dtype=torch.float32, device=dev)
    CB = torch.empty(
        (batch, nchunks, ngroups, 128, 128), dtype=torch.float32, device=dev
    )
    out = torch.empty_like(inputs["x"])
    final_state = torch.empty(
        (batch, nheads, headdim, dstate), dtype=torch.float32, device=dev
    )

    mod = get_sm90_ssd_module()
    mod.super_chunk_state(
        inputs["x"],
        inputs["B"],
        inputs["dt"],
        inputs["A"],
        inputs["dt_bias"],
        True,
        0.0,
        float("inf"),
        dt_proc,
        dA_cs,
        S_sc,
        dA_sc_end,
    )
    mod.pass_state(S_sc, dA_sc_end, inputs["initial_states"], S_sc, final_state)
    mod.bmm_cb(inputs["B"], inputs["C"], CB)
    mod.super_chunk_scan(
        inputs["x"],
        inputs["B"],
        inputs["C"],
        CB,
        dt_proc,
        dA_cs,
        S_sc,
        inputs["D"],
        inputs["D"] is not None and inputs["D"].ndim == 2,
        inputs["z"],
        out,
    )
    _assert_ssd_close(out, final_state, ref_out, ref_fs)


@_requires_sm90
@pytest.mark.parametrize("use_z", [False, True])
@pytest.mark.parametrize("use_init", [False, True])
def test_super_chunk_combined_fwd_and_cuda_graph(use_z, use_init):
    """End-to-end super-chunk path (H=32, T=5350 > 16 MB state) accuracy, determinism, and Graph."""
    inputs = _make_inputs(
        batch=1,
        seqlen=5350,
        nheads=32,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="1d",
        use_z=use_z,
        use_initial_states=use_init,
        seed=77,
    )
    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, dt_softplus=True, state_dtype=torch.float32
    )
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)

    # Bitwise determinism across repeated calls
    got_out2, got_fs2 = sm90_ssd_combined_fwd(
        **inputs, dt_softplus=True, state_dtype=torch.float32
    )
    assert torch.equal(got_out, got_out2)
    assert got_fs is not None and got_fs2 is not None
    assert torch.equal(got_fs, got_fs2)

    # CUDA Graph capture and replay with updated inputs
    out_buf = torch.empty_like(inputs["x"])
    fs_buf = torch.empty_like(got_fs)
    sm90_ssd_combined_fwd(**inputs, dt_softplus=True, out=out_buf, final_states=fs_buf)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sm90_ssd_combined_fwd(
            **inputs, dt_softplus=True, out=out_buf, final_states=fs_buf
        )
    # Mutate input in place and poison output buffers so assertions prove replay
    # computes fresh outputs from the updated inputs rather than reusing warmup values.
    inputs["x"].mul_(0.75)
    expected_out, expected_fs = sm90_ssd_combined_fwd(
        **inputs, dt_softplus=True, state_dtype=torch.float32
    )
    assert not torch.equal(expected_out, got_out)
    out_buf.fill_(float("nan"))
    fs_buf.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, expected_out)
    assert expected_fs is not None and torch.equal(fs_buf, expected_fs)


@_requires_sm90
def test_super_chunk_extreme_dt_absorption():
    """PR #9574 extreme dt=2^30 absorption on the super-chunk path."""
    inputs = _make_inputs(
        batch=1,
        seqlen=4240,
        nheads=32,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="1d",
        use_z=False,
        use_initial_states=True,
        seed=91,
    )
    # Inject extreme dt=2^30 inside a super-chunk to verify zero NaN/Inf and exact absorption.
    inputs["dt"][:, 512, :] = float(2**30)
    inputs["dt"][:, 2000, :] = float(2**30)

    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=False)
    got_out, got_fs = sm90_ssd_combined_fwd(**inputs, dt_softplus=False)
    assert torch.isfinite(got_out).all()
    assert got_fs is not None and torch.isfinite(got_fs).all()
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)


@_requires_sm90
@pytest.mark.parametrize("a_scale", [1.8, 4.5])
def test_super_chunk_fast_decay_regimes(a_scale: float):
    """Verify super-chunk shifted pivot (-110 <= dA_end < -55) and exact fallback (dA_end < -110)."""
    inputs = _make_inputs(
        batch=1,
        seqlen=4240,
        nheads=32,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="1d",
        use_z=False,
        use_initial_states=True,
        seed=123,
    )
    inputs["A"] = torch.full_like(inputs["A"], -a_scale)

    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(**inputs, dt_softplus=True)
    assert torch.isfinite(got_out).all()
    assert got_fs is not None and torch.isfinite(got_fs).all()
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)


# ---------------------------------------------------------------------------
# Section G: Multi-Dtype State & dt/dt_bias Support (Step 6.1)
# ---------------------------------------------------------------------------


@_requires_sm90
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_init", [False, True])
@pytest.mark.parametrize(
    "nheads,seqlen",
    [
        (8, 300),  # 4-kernel path + scalar pass_state
        (32, 4240),  # super-chunk path + vec4 pass_state
    ],
    ids=["4kernel-H8", "superchunk-H32"],
)
def test_multi_dtype_states(state_dtype, use_init, nheads, seqlen):
    inputs = _make_inputs(
        batch=1,
        seqlen=seqlen,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="1d",
        use_z=False,
        use_initial_states=use_init,
        state_dtype=state_dtype,
        seed=201,
    )
    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=True)

    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, dt_softplus=True, state_dtype=state_dtype
    )
    assert got_fs is not None
    assert got_fs.dtype == state_dtype
    fs_tol = {
        torch.float32: 1e-3,
        torch.float16: 2e-3,
        torch.bfloat16: 1e-2,
    }[state_dtype]
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs, fs_rel_l2_tol=fs_tol)

    # Caller-provided final_states buffer should match bitwise without passing state_dtype
    fs_buf = torch.empty_like(got_fs)
    got_out2, got_fs2 = sm90_ssd_combined_fwd(
        **inputs, dt_softplus=True, final_states=fs_buf
    )
    assert got_fs2 is fs_buf
    assert torch.equal(got_out2, got_out)
    assert torch.equal(got_fs2, got_fs)


@_requires_sm90
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "nheads,seqlen",
    [(8, 300), (32, 4240)],
    ids=["4kernel-H8", "superchunk-H32"],
)
def test_return_final_states_false_matches_bitwise(state_dtype, nheads, seqlen):
    for use_init in (False, True):
        inputs = _make_inputs(
            batch=1,
            seqlen=seqlen,
            nheads=nheads,
            ngroups=1,
            headdim=64,
            dstate=128,
            d_mode="1d",
            use_z=False,
            use_initial_states=use_init,
            state_dtype=state_dtype,
            seed=211,
        )
        out_with_fs, fs = sm90_ssd_combined_fwd(
            **inputs,
            dt_softplus=True,
            state_dtype=state_dtype,
            return_final_states=True,
        )
        assert fs is not None and fs.dtype == state_dtype

        out_no_fs, fs_none = sm90_ssd_combined_fwd(
            **inputs,
            dt_softplus=True,
            state_dtype=state_dtype,
            return_final_states=False,
        )
        assert fs_none is None
        assert torch.equal(out_no_fs, out_with_fs)


@_requires_sm90
@pytest.mark.parametrize(
    "dt_dtype,dt_bias_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
    ids=["dt_bf16-bias_bf16", "dt_bf16-bias_fp32", "dt_fp32-bias_bf16"],
)
@pytest.mark.parametrize(
    "nheads,seqlen",
    [(8, 300), (32, 4240)],
    ids=["4kernel-H8", "superchunk-H32"],
)
def test_bf16_dt_and_dt_bias(dt_dtype, dt_bias_dtype, nheads, seqlen):
    inputs = _make_inputs(
        batch=1,
        seqlen=seqlen,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode="1d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
        dt_dtype=dt_dtype,
        dt_bias_dtype=dt_bias_dtype,
        seed=223,
    )
    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(**inputs, dt_softplus=True)
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)

    # Standalone chunk_cumsum + 5-stage pipeline must also accept bf16 dt / dt_bias.
    if nheads == 8:
        dt_proc, dA_cs = chunk_cumsum(
            inputs["dt"],
            inputs["A"],
            dt_bias=inputs["dt_bias"],
            dt_softplus=True,
        )
        S_local = chunk_state(inputs["x"], inputs["B"], dt_proc, dA_cs)
        S_in, fs_stage = pass_state(S_local, dA_cs, inputs["initial_states"])
        CB = bmm_cb(inputs["B"], inputs["C"])
        out_stage = chunk_scan(
            inputs["x"],
            inputs["C"],
            CB,
            dt_proc,
            dA_cs,
            S_in,
            D=inputs["D"],
            z=inputs["z"],
        )
        assert torch.equal(out_stage, got_out)
        assert got_fs is not None and torch.equal(fs_stage, got_fs)


@_requires_sm90
def test_step6_1_dtype_validation_errors():
    inputs = _make_inputs(
        batch=1,
        seqlen=128,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        state_dtype=torch.bfloat16,
        seed=233,
    )
    # state_dtype mismatch against initial_states
    with pytest.raises(ValueError, match="initial_states dtype"):
        sm90_ssd_combined_fwd(**inputs, state_dtype=torch.float32)

    # state_dtype mismatch against final_states
    bad_fs = torch.empty_like(inputs["initial_states"], dtype=torch.float16)
    with pytest.raises(ValueError, match="final_states dtype"):
        sm90_ssd_combined_fwd(**inputs, final_states=bad_fs)

    # Unsupported state_dtype
    with pytest.raises(ValueError, match="state_dtype"):
        sm90_ssd_combined_fwd(
            **{**inputs, "initial_states": None}, state_dtype=torch.float64
        )

    # Unsupported dt dtype
    with pytest.raises(ValueError, match="dt must be"):
        sm90_ssd_combined_fwd(**{**inputs, "dt": inputs["dt"].to(torch.float16)})

    # Unsupported dt_bias dtype
    with pytest.raises(ValueError, match="dt_bias must be"):
        sm90_ssd_combined_fwd(
            **{**inputs, "dt_bias": inputs["dt_bias"].to(torch.float16)}
        )

    # Direct export defaults final_states dtype to bfloat16 when no state tensor is given
    no_state_inputs = {**inputs, "initial_states": None}
    _, default_fs = sm90_ssd_combined_fwd(**no_state_inputs, dt_softplus=True)
    assert default_fs is not None and default_fs.dtype == torch.bfloat16

    # dt_softplus=True rejects dt_max <= 0 across direct runtime, cumsum, and support checker
    for bad_dt_limit in ((-2.0, -1.0), (-1.0, 0.0), (0.0, 0.0)):
        with pytest.raises(ValueError, match="dt_max"):
            sm90_ssd_combined_fwd(
                **no_state_inputs, dt_softplus=True, dt_limit=bad_dt_limit
            )
        with pytest.raises(ValueError, match="dt_max"):
            chunk_cumsum(
                inputs["dt"], inputs["A"], dt_softplus=True, dt_limit=bad_dt_limit
            )
        assert (
            sm90_ssd_combined_requirement(
                **no_state_inputs,
                dt_softplus=True,
                dt_limit=bad_dt_limit,
                backend="auto",
            )
            is False
        )
        with pytest.raises(ValueError, match="dt_max"):
            sm90_ssd_combined_requirement(
                **no_state_inputs,
                dt_softplus=True,
                dt_limit=bad_dt_limit,
                backend="sm90_cuda",
            )


# ---------------------------------------------------------------------------
# Section H: Packed Varlen Support (Step 6.2)
# ---------------------------------------------------------------------------


def _make_varlen_metadata(
    lengths: Tuple[int, ...],
    *,
    device: str = "cuda",
    seq_idx_dtype: torch.dtype = torch.int32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cu = [0]
    ids = []
    for s, length in enumerate(lengths):
        cu.append(cu[-1] + length)
        ids.extend([s] * length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    seq_idx = torch.tensor([ids], dtype=seq_idx_dtype, device=device)
    return cu_seqlens, seq_idx


def _make_varlen_inputs(
    lengths: Tuple[int, ...],
    nheads: int,
    ngroups: int,
    headdim: int,
    dstate: int,
    *,
    seed: int = 301,
    scale: float = 1.0,
    d_mode: Optional[str] = "1d",
    use_z: bool = False,
    use_dt_bias: bool = True,
    use_initial_states: bool = True,
    state_dtype: torch.dtype = torch.float32,
    dt_dtype: torch.dtype = torch.float32,
    device: str = "cuda",
) -> dict:
    seqlen = sum(lengths)
    inputs = _make_inputs(
        batch=1,
        seqlen=seqlen,
        nheads=nheads,
        ngroups=ngroups,
        headdim=headdim,
        dstate=dstate,
        seed=seed,
        scale=scale,
        d_mode=d_mode,
        use_z=use_z,
        use_dt_bias=use_dt_bias,
        use_initial_states=False,
        state_dtype=state_dtype,
        dt_dtype=dt_dtype,
        device=device,
    )
    if use_initial_states:
        gen = torch.Generator(device=device).manual_seed(seed + 999)
        inputs["initial_states"] = (
            torch.randn(
                (len(lengths), nheads, headdim, dstate),
                generator=gen,
                device=device,
                dtype=torch.float32,
            )
            * (0.2 * scale)
        ).to(state_dtype)
    return inputs


@_requires_sm90
@pytest.mark.parametrize(
    "mode", ["cu_seqlens", "seq_idx_i32", "seq_idx_i64"], ids=["cu", "si32", "si64"]
)
@pytest.mark.parametrize("use_init", [False, True], ids=["zero_init", "nonzero_init"])
@pytest.mark.parametrize("use_z", [False, True], ids=["no_z", "with_z"])
@pytest.mark.parametrize(
    "nheads,lengths,state_dtype",
    [
        # 4-kernel path: tiny seqs packed inside one chunk + exact/mid-chunk boundaries
        (8, (1, 3, 7, 15, 2, 100, 128, 129, 45), torch.float32),
        (8, (64, 64, 128, 127, 1, 130), torch.bfloat16),
        # Super-chunk path (H=32, T=4240 > 16 MB state)
        (32, (128, 256, 700, 127, 129, 1, 3, 200, 2696), torch.float32),
        (32, (1, 127, 128, 500, 1280, 2204), torch.float16),
    ],
    ids=["4k-multi-fp32", "4k-edges-bf16", "sc-multi-fp32", "sc-edges-fp16"],
)
def test_varlen_cu_seqlens_and_seq_idx_matrix(
    mode, use_init, use_z, nheads, lengths, state_dtype
):
    inputs = _make_varlen_inputs(
        lengths,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=use_z,
        use_initial_states=use_init,
        state_dtype=state_dtype,
        seed=307,
    )
    si_dtype = torch.int64 if mode == "seq_idx_i64" else torch.int32
    cu_seqlens, seq_idx = _make_varlen_metadata(lengths, seq_idx_dtype=si_dtype)

    varlen_kwargs = (
        {"cu_seqlens": cu_seqlens}
        if mode == "cu_seqlens"
        else {"seq_idx": seq_idx, "num_seqs": len(lengths)}
    )
    ref_out, ref_fs = _fp64_reference(**inputs, **varlen_kwargs, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, **varlen_kwargs, dt_softplus=True, state_dtype=state_dtype
    )

    assert got_fs is not None
    assert got_fs.shape == (len(lengths), nheads, 64, 128)
    assert got_fs.dtype == state_dtype
    fs_tol = {torch.float32: 1e-3, torch.float16: 2e-3, torch.bfloat16: 1e-2}[
        state_dtype
    ]
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs, fs_rel_l2_tol=fs_tol)


@_requires_sm90
@pytest.mark.parametrize("mode", ["cu_seqlens", "seq_idx_i32", "seq_idx_i64"])
@pytest.mark.parametrize("use_init", [False, True])
@pytest.mark.parametrize(
    "nheads,lengths,state_dtype",
    [
        (8, (128, 0, 200), torch.float32),
        (8, (0, 300, 0), torch.bfloat16),
        (8, (100, 0, 0, 156), torch.float16),
        (32, (0, 1024, 0, 2000, 0, 1216, 0), torch.float32),
        (32, (0, 127, 0, 129, 3984, 0), torch.bfloat16),
    ],
    ids=[
        "4k-empty-mid",
        "4k-empty-ends-bf16",
        "4k-two-empty-fp16",
        "sc-empty-many-fp32",
        "sc-empty-midchunk-bf16",
    ],
)
def test_varlen_empty_sequences(mode, use_init, nheads, lengths, state_dtype):
    """Empty (0-length) packed sequences must preserve initial_states[s] (or 0)."""
    inputs = _make_varlen_inputs(
        lengths,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=use_init,
        state_dtype=state_dtype,
        seed=313,
    )
    si_dtype = torch.int64 if mode == "seq_idx_i64" else torch.int32
    cu_seqlens, seq_idx = _make_varlen_metadata(lengths, seq_idx_dtype=si_dtype)
    varlen_kwargs = (
        {"cu_seqlens": cu_seqlens}
        if mode == "cu_seqlens"
        else {"seq_idx": seq_idx, "num_seqs": len(lengths)}
    )
    ref_out, ref_fs = _fp64_reference(**inputs, **varlen_kwargs, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, **varlen_kwargs, dt_softplus=True, state_dtype=state_dtype
    )

    assert got_fs is not None
    assert got_fs.shape == (len(lengths), nheads, 64, 128)
    fs_tol = {torch.float32: 1e-3, torch.float16: 2e-3, torch.bfloat16: 1e-2}[
        state_dtype
    ]
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs, fs_rel_l2_tol=fs_tol)

    for s, length in enumerate(lengths):
        if length == 0:
            if use_init:
                assert torch.equal(got_fs[s], inputs["initial_states"][s])
            else:
                assert not got_fs[s].to(torch.float32).any()


@_requires_sm90
def test_varlen_single_partial_chunk_many_tiny_seqs():
    """12 tiny sequences (including empty ones) packed into a single partial 64-token chunk."""
    lengths = (1, 2, 0, 3, 5, 1, 8, 13, 0, 7, 4, 20)
    inputs = _make_varlen_inputs(
        lengths,
        nheads=8,
        ngroups=2,
        headdim=64,
        dstate=128,
        d_mode="2d",
        use_z=True,
        use_initial_states=True,
        state_dtype=torch.float32,
        seed=331,
    )
    cu_seqlens, _ = _make_varlen_metadata(lengths)
    ref_out, ref_fs = _fp64_reference(**inputs, cu_seqlens=cu_seqlens, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, cu_seqlens=cu_seqlens, dt_softplus=True
    )
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)


@_requires_sm90
@pytest.mark.parametrize(
    "nheads,lengths",
    [(8, (100, 128, 72)), (32, (127, 257, 1500, 2356))],
    ids=["4k", "sc"],
)
def test_varlen_return_final_states_false_and_caller_buffers(nheads, lengths):
    inputs = _make_varlen_inputs(
        lengths,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=True,
        state_dtype=torch.bfloat16,
        seed=337,
    )
    cu_seqlens, _ = _make_varlen_metadata(lengths)
    out_ref, fs_ref = sm90_ssd_combined_fwd(
        **inputs,
        cu_seqlens=cu_seqlens,
        dt_softplus=True,
        state_dtype=torch.bfloat16,
    )
    out_no_fs, fs_none = sm90_ssd_combined_fwd(
        **inputs,
        cu_seqlens=cu_seqlens,
        dt_softplus=True,
        state_dtype=torch.bfloat16,
        return_final_states=False,
    )
    assert fs_none is None
    assert torch.equal(out_no_fs, out_ref)

    out_buf = torch.empty_like(inputs["x"])
    fs_buf = torch.empty_like(fs_ref)
    out_buf_ret, fs_buf_ret = sm90_ssd_combined_fwd(
        **inputs,
        cu_seqlens=cu_seqlens,
        dt_softplus=True,
        out=out_buf,
        final_states=fs_buf,
    )
    assert out_buf_ret is out_buf and fs_buf_ret is fs_buf
    assert torch.equal(out_buf, out_ref)
    assert torch.equal(fs_buf, fs_ref)


@_requires_sm90
@pytest.mark.parametrize(
    "nheads,lengths_cap,lengths_rep",
    [
        (8, (100, 150, 200, 62), (0, 256, 127, 129)),
        (32, (500, 1000, 1500, 1240), (128, 0, 2000, 2112)),
    ],
    ids=["4k-graph-mutated", "sc-graph-mutated"],
)
def test_varlen_cuda_graph_mutated_cu_seqlens_replay(nheads, lengths_cap, lengths_rep):
    """Capture CUDA Graph with cu_seqlens, mutate split points & inputs in-place, replay bitwise."""
    assert sum(lengths_cap) == sum(lengths_rep)
    assert len(lengths_cap) == len(lengths_rep)

    cap_inputs = _make_varlen_inputs(
        lengths_cap,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=True,
        state_dtype=torch.float32,
        seed=347,
    )
    cu_buf, _ = _make_varlen_metadata(lengths_cap)
    out_buf = torch.empty_like(cap_inputs["x"])
    fs_buf = torch.empty_like(cap_inputs["initial_states"])

    # Warmup outside graph
    sm90_ssd_combined_fwd(
        **cap_inputs,
        cu_seqlens=cu_buf,
        dt_softplus=True,
        out=out_buf,
        final_states=fs_buf,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sm90_ssd_combined_fwd(
            **cap_inputs,
            cu_seqlens=cu_buf,
            dt_softplus=True,
            out=out_buf,
            final_states=fs_buf,
        )

    # Mutate cu_seqlens (different boundaries including an empty sequence!) and inputs in-place
    rep_inputs = _make_varlen_inputs(
        lengths_rep,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=True,
        state_dtype=torch.float32,
        seed=353,
    )
    cu_rep, _ = _make_varlen_metadata(lengths_rep)
    for k in ("x", "dt", "A", "B", "C", "D", "dt_bias", "initial_states"):
        if cap_inputs[k] is not None:
            cap_inputs[k].copy_(rep_inputs[k])
    cu_buf.copy_(cu_rep)

    g.replay()
    torch.cuda.synchronize()

    eager_out, eager_fs = sm90_ssd_combined_fwd(
        **rep_inputs, cu_seqlens=cu_rep, dt_softplus=True
    )
    assert torch.equal(out_buf, eager_out)
    assert eager_fs is not None and torch.equal(fs_buf, eager_fs)

    ref_out, ref_fs = _fp64_reference(**rep_inputs, cu_seqlens=cu_rep, dt_softplus=True)
    _assert_ssd_close(out_buf, fs_buf, ref_out, ref_fs)


@_requires_sm90
@pytest.mark.parametrize(
    "nheads,lengths",
    [(8, (130, 126, 200)), (32, (600, 1400, 2240))],
    ids=["4k-stress", "sc-stress"],
)
def test_varlen_stress_extreme_dt_and_magnitude(nheads, lengths):
    """Verify 4x operand scaling and extreme dt=2^30 absorption in packed varlen mode."""
    inputs = _make_varlen_inputs(
        lengths,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        scale=4.0,
        use_z=False,
        use_initial_states=True,
        seed=359,
    )
    cu_seqlens, _ = _make_varlen_metadata(lengths)
    inputs["dt"][:, 50, :] = float(2**30)
    inputs["dt"][:, sum(lengths) // 2, :] = float(2**30)

    ref_out, ref_fs = _fp64_reference(
        **inputs, cu_seqlens=cu_seqlens, dt_softplus=False
    )
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, cu_seqlens=cu_seqlens, dt_softplus=False
    )
    assert torch.isfinite(got_out).all()
    assert got_fs is not None and torch.isfinite(got_fs).all()
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)


@_requires_sm90
def test_varlen_validation_errors():
    inputs = _make_inputs(
        batch=2,
        seqlen=128,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_initial_states=False,
        seed=367,
    )
    cu = torch.tensor([0, 64, 128], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="batch == 1"):
        sm90_ssd_combined_fwd(**inputs, cu_seqlens=cu)

    inputs_b1 = _make_inputs(
        batch=1,
        seqlen=128,
        nheads=8,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_initial_states=False,
        seed=373,
    )
    with pytest.raises(ValueError, match="num_seqs is only valid"):
        sm90_ssd_combined_fwd(**inputs_b1, num_seqs=2)

    with pytest.raises(ValueError, match="contiguous int32"):
        sm90_ssd_combined_fwd(**inputs_b1, cu_seqlens=cu.to(torch.int64))

    si = torch.zeros((1, 128), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="requires num_seqs"):
        sm90_ssd_combined_fwd(**inputs_b1, seq_idx=si)

    with pytest.raises(ValueError, match="must match cu_seqlens"):
        sm90_ssd_combined_fwd(**inputs_b1, cu_seqlens=cu, num_seqs=5)


# ---------------------------------------------------------------------------
# Section I: Broader Production Shapes, Long Context & Multi-SKU Routing (Step 6.3)
# ---------------------------------------------------------------------------


@_requires_sm90
@pytest.mark.parametrize(
    "nheads,ngroups,seqlen,varlen",
    [
        # Nemotron-H / Nemotron-3-Ultra TP=8 / TP=4 / TP=2 / TP=1 shapes
        (16, 1, 4240, False),
        (16, 2, 1024, True),
        (64, 4, 2048, False),
        (64, 4, 2048, True),
        (128, 8, 1024, False),
        (128, 8, 1024, True),
        # Short prefill edge cases
        (8, 1, 1, False),
        (8, 1, 16, True),
        (8, 1, 127, True),
        (8, 1, 128, False),
    ],
    ids=[
        "TP8-H16-G1",
        "TP8-H16-G2-vl",
        "TP2-H64-G4",
        "TP2-H64-G4-vl",
        "TP1-H128-G8",
        "TP1-H128-G8-vl",
        "short-T1",
        "short-T16-vl",
        "short-T127-vl",
        "short-T128",
    ],
)
def test_nemotron_tp_and_short_shapes(nheads, ngroups, seqlen, varlen):
    if varlen:
        lengths = (seqlen,) if seqlen < 8 else (seqlen // 3, seqlen - seqlen // 3)
        inputs = _make_varlen_inputs(
            lengths,
            nheads=nheads,
            ngroups=ngroups,
            headdim=64,
            dstate=128,
            use_z=False,
            use_initial_states=True,
            state_dtype=torch.bfloat16,
            seed=379,
        )
        cu_seqlens, _ = _make_varlen_metadata(lengths)
        ref_out, ref_fs = _fp64_reference(
            **inputs, cu_seqlens=cu_seqlens, dt_softplus=True
        )
        got_out, got_fs = sm90_ssd_combined_fwd(
            **inputs,
            cu_seqlens=cu_seqlens,
            dt_softplus=True,
            state_dtype=torch.bfloat16,
        )
        _assert_ssd_close(got_out, got_fs, ref_out, ref_fs, fs_rel_l2_tol=1e-2)
    else:
        inputs = _make_inputs(
            batch=1,
            seqlen=seqlen,
            nheads=nheads,
            ngroups=ngroups,
            headdim=64,
            dstate=128,
            use_z=False,
            use_initial_states=True,
            state_dtype=torch.bfloat16,
            seed=383,
        )
        ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=True)
        got_out, got_fs = sm90_ssd_combined_fwd(
            **inputs, dt_softplus=True, state_dtype=torch.bfloat16
        )
        _assert_ssd_close(got_out, got_fs, ref_out, ref_fs, fs_rel_l2_tol=1e-2)


@_requires_sm90
def test_long_context_16384_varlen_and_batched():
    """Verify T=16384 (128 chunks) without 32-bit offset overflow in both batched and varlen."""
    lengths = (4096, 5000, 7288)
    inputs = _make_varlen_inputs(
        lengths,
        nheads=32,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=False,
        state_dtype=torch.float32,
        seed=389,
    )
    cu_seqlens, _ = _make_varlen_metadata(lengths)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs,
        cu_seqlens=cu_seqlens,
        dt_softplus=True,
        state_dtype=torch.float32,
    )
    assert torch.isfinite(got_out).all()
    assert got_fs is not None and torch.isfinite(got_fs).all()

    # Check exact parity of first sequence [0:4096] against standalone batched run on same slice
    seq0_out, seq0_fs = sm90_ssd_combined_fwd(
        x=inputs["x"][:, :4096].contiguous(),
        dt=inputs["dt"][:, :4096].contiguous(),
        A=inputs["A"],
        B=inputs["B"][:, :4096].contiguous(),
        C=inputs["C"][:, :4096].contiguous(),
        D=inputs["D"],
        dt_bias=inputs["dt_bias"],
        dt_softplus=True,
        state_dtype=torch.float32,
    )
    _assert_ssd_close(
        got_out[:, :4096],
        got_fs[0:1],
        seq0_out.to(torch.float64),
        seq0_fs.to(torch.float64),
    )


@_requires_sm90
@pytest.mark.parametrize(
    "sm_count",
    [78, 114, 132],
    ids=["H20-78SM", "H100PCIe-114SM", "H100SXM-H200-132SM"],
)
def test_multi_sku_sm_count_routing(monkeypatch, sm_count):
    """Simulate Hopper SKUs (H20 / H100 PCIe / H100 SXM / H200) SM-count super-chunk routing."""
    import flashinfer.experimental.sm90_ssd_combined.runtime as rt

    monkeypatch.setattr(rt, "_get_sm_count", lambda _dev: sm_count)

    lengths = (512, 1234, 2494)
    inputs = _make_varlen_inputs(
        lengths,
        nheads=32,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=True,
        state_dtype=torch.float32,
        seed=397,
    )
    cu_seqlens, _ = _make_varlen_metadata(lengths)
    ref_out, ref_fs = _fp64_reference(**inputs, cu_seqlens=cu_seqlens, dt_softplus=True)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, cu_seqlens=cu_seqlens, dt_softplus=True
    )
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)


# ==============================================================================
# Section J: Support Checker, Public Dispatch, Warning & Feature-Gate Tests
# ==============================================================================


def _make_cpu_dummy_inputs():
    x = torch.empty((1, 128, 4, 64), dtype=torch.bfloat16)
    dt = torch.empty((1, 128, 4), dtype=torch.float32)
    A = torch.empty((4,), dtype=torch.float32)
    B = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
    C = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
    return dict(x=x, dt=dt, A=A, B=B, C=C)


def test_support_metadata_and_lazy_import_cpu():
    """CPU-only: support checker carries experimental/SM90 metadata and stays import-light."""
    assert getattr(sm90_ssd_combined_requirement, "is_experimental", False)
    assert sm90_ssd_combined_requirement.is_compute_capability_supported(90)
    assert not sm90_ssd_combined_requirement.is_compute_capability_supported(80)
    assert not sm90_ssd_combined_requirement.is_compute_capability_supported(100)

    # Importing support in a fresh interpreter must NOT pull in runtime or jit.
    code = (
        "import json, sys\n"
        "from flashinfer.experimental.sm90_ssd_combined.support import "
        "sm90_ssd_combined_requirement\n"
        "loaded = [m for m in sys.modules if m.startswith("
        "'flashinfer.experimental.sm90_ssd_combined')]\n"
        "print(json.dumps(sorted(loaded)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    loaded = proc.stdout.strip().splitlines()[-1]
    assert "runtime" not in loaded
    assert "jit" not in loaded


def test_support_rejects_cpu_and_deferred_features():
    """CPU-only: support checker fails closed on CPU tensors and deferred Cake features."""
    dummy = _make_cpu_dummy_inputs()

    assert sm90_ssd_combined_requirement(**dummy, backend="auto") is False
    with pytest.raises(ValueError, match="CUDA"):
        sm90_ssd_combined_requirement(**dummy, backend="sm90_cuda")

    # Deferred Cake-specific features reject before device checks
    deferred_cases = [
        (
            dict(checkpoint_token_indices=torch.zeros(1, dtype=torch.int32)),
            "checkpoint",
        ),
        (
            dict(checkpoint_state_slots=torch.zeros(1, dtype=torch.int32)),
            "checkpoint",
        ),
        (
            dict(
                checkpoint_states=torch.zeros(1, 4, 64, 128, dtype=torch.bfloat16),
            ),
            "checkpoint",
        ),
        (dict(initial_state_slots=torch.zeros(1, dtype=torch.int32)), "state-pool"),
        (dict(final_state_slots=torch.zeros(1, dtype=torch.int32)), "state-pool"),
        (dict(initial_state_flags=torch.ones(1, dtype=torch.bool)), "state-pool"),
        (dict(null_slot_id=0), "state-pool"),
        (dict(chunk_indices=torch.zeros(1, dtype=torch.int32)), "chunk_indices"),
        (dict(chunk_offsets=torch.zeros(1, dtype=torch.int32)), "chunk_indices"),
        (dict(seq_chunk_cumsum=torch.zeros(2, dtype=torch.int32)), "chunk_indices"),
        (dict(update_seq_chunk_cumsum=True), "chunk_indices"),
    ]
    for extra, expected_msg in deferred_cases:
        assert sm90_ssd_combined_requirement(**dummy, **extra, backend="auto") is False
        with pytest.raises(ValueError, match=expected_msg):
            sm90_ssd_combined_requirement(**dummy, **extra, backend="sm90_cuda")


@_requires_sm90
@pytest.mark.parametrize("varlen", [False, True], ids=["batched", "varlen"])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_public_ssd_combined_fwd_explicit_sm90_cuda(varlen, state_dtype):
    """Public flashinfer.mamba.ssd_combined_fwd(..., backend='sm90_cuda') matches FP64."""
    mamba = pytest.importorskip("flashinfer.mamba.ssd_combined")
    ssd_combined_fwd = mamba.ssd_combined_fwd

    if varlen:
        lengths = (170, 0, 210)
        inputs = _make_varlen_inputs(
            lengths,
            nheads=8,
            ngroups=2,
            headdim=64,
            dstate=128,
            use_z=True,
            use_initial_states=True,
            state_dtype=state_dtype,
            seed=401,
        )
        cu_seqlens, _ = _make_varlen_metadata(lengths)
        extra = dict(cu_seqlens=cu_seqlens)
    else:
        inputs = _make_inputs(
            batch=2,
            seqlen=300,
            nheads=8,
            ngroups=2,
            headdim=64,
            dstate=128,
            use_z=True,
            use_initial_states=True,
            state_dtype=state_dtype,
            seed=409,
        )
        extra = {}

    ref_out, ref_fs = _fp64_reference(**inputs, **extra, dt_softplus=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        got_out, got_fs = ssd_combined_fwd(
            **inputs,
            **extra,
            dt_softplus=True,
            state_dtype=state_dtype,
            backend="sm90_cuda",
        )
    assert got_fs is not None and got_fs.dtype == state_dtype
    fs_tol = (
        1e-2
        if state_dtype == torch.bfloat16
        else (2e-3 if state_dtype == torch.float16 else 1e-3)
    )
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs, fs_rel_l2_tol=fs_tol)


@_requires_sm90
def test_public_ssd_combined_fwd_rejects_invalid_and_deferred():
    """Public ssd_combined_fwd rejects unknown backends and deferred features on sm90_cuda."""
    mamba = pytest.importorskip("flashinfer.mamba.ssd_combined")
    ssd_combined_fwd = mamba.ssd_combined_fwd

    inputs = _make_inputs(
        batch=1,
        seqlen=128,
        nheads=4,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=False,
        seed=419,
    )

    with pytest.raises(ValueError, match="backend must be"):
        ssd_combined_fwd(**inputs, backend="nonexistent")

    with pytest.raises(ValueError, match="checkpoint"):
        ssd_combined_fwd(
            **inputs,
            checkpoint_token_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
            backend="sm90_cuda",
        )

    with pytest.raises(ValueError, match="state-pool"):
        ssd_combined_fwd(
            **inputs,
            initial_state_slots=torch.zeros(1, dtype=torch.int32, device="cuda"),
            backend="sm90_cuda",
        )

    with pytest.raises(ValueError, match="chunk_indices"):
        ssd_combined_fwd(
            **inputs,
            chunk_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
            backend="sm90_cuda",
        )

    non_contig_x = inputs["x"].transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        ssd_combined_fwd(
            **{**inputs, "x": non_contig_x},
            backend="sm90_cuda",
        )

    # Support probe rejects overlapping output/input and final_states/initial_states buffers.
    assert (
        sm90_ssd_combined_requirement(**inputs, out=inputs["x"], backend="auto")
        is False
    )
    with pytest.raises(ValueError, match="overlap"):
        sm90_ssd_combined_requirement(**inputs, out=inputs["x"], backend="sm90_cuda")

    init_s = torch.randn(1, 4, 64, 128, dtype=torch.bfloat16, device="cuda")
    assert (
        sm90_ssd_combined_requirement(
            **{**inputs, "initial_states": init_s},
            final_states=init_s,
            state_dtype=torch.bfloat16,
            backend="auto",
        )
        is False
    )
    with pytest.raises(ValueError, match="overlap"):
        sm90_ssd_combined_requirement(
            **{**inputs, "initial_states": init_s},
            final_states=init_s,
            state_dtype=torch.bfloat16,
            backend="sm90_cuda",
        )


@_requires_sm90
def test_public_ssd_combined_fwd_warning_and_auto_gate_subprocess():
    """Verify ExperimentalWarning-once and FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS gate."""
    pytest.importorskip("flashinfer.mamba.ssd_combined")

    common_setup = (
        "import warnings, torch\n"
        "from flashinfer.api_logging import ExperimentalWarning\n"
        "from flashinfer.mamba.ssd_combined import ssd_combined_fwd\n"
        "dev = torch.device('cuda')\n"
        "x = torch.randn(1, 128, 4, 64, dtype=torch.bfloat16, device=dev)\n"
        "dt = torch.randn(1, 128, 4, dtype=torch.float32, device=dev)\n"
        "A = -torch.ones(4, dtype=torch.float32, device=dev)\n"
        "B = torch.randn(1, 128, 1, 128, dtype=torch.bfloat16, device=dev)\n"
        "C = torch.randn(1, 128, 1, 128, dtype=torch.bfloat16, device=dev)\n"
    )

    env_off = {
        k: v
        for k, v in os.environ.items()
        if k != "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS"
    }

    # 1. Explicit backend="sm90_cuda" works without env var and warns exactly once.
    explicit_code = (
        common_setup
        + "with warnings.catch_warnings(record=True) as caught:\n"
        + "    warnings.simplefilter('always', ExperimentalWarning)\n"
        + "    out1, fs1 = ssd_combined_fwd(x, dt, A, B, C, backend='sm90_cuda')\n"
        + "    out2, fs2 = ssd_combined_fwd(x, dt, A, B, C, backend='sm90_cuda')\n"
        + "hits = [w for w in caught if issubclass(w.category, ExperimentalWarning)]\n"
        + "assert len(hits) == 1, f'expected 1 ExperimentalWarning, got {len(hits)}'\n"
        + "assert fs1 is not None and fs1.dtype == torch.bfloat16\n"
        + "assert torch.equal(out1, out2)\n"
    )
    subprocess.run(
        [sys.executable, "-c", explicit_code],
        env=env_off,
        check=True,
        timeout=300,
    )

    # 2. backend="auto" without env var refuses to silently pick sm90_cuda.
    auto_off_code = (
        common_setup
        + "try:\n"
        + "    ssd_combined_fwd(x, dt, A, B, C, backend='auto')\n"
        + "except RuntimeError as exc:\n"
        + "    assert 'FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1' in str(exc), str(exc)\n"
        + "else:\n"
        + "    raise AssertionError('expected RuntimeError without opt-in env var')\n"
    )
    subprocess.run(
        [sys.executable, "-c", auto_off_code],
        env=env_off,
        check=True,
        timeout=300,
    )

    # 3. backend="auto" WITH env var selects sm90_cuda and warns once.
    env_on = {**env_off, "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS": "1"}
    auto_on_code = (
        common_setup
        + "with warnings.catch_warnings(record=True) as caught:\n"
        + "    warnings.simplefilter('always', ExperimentalWarning)\n"
        + "    out, fs = ssd_combined_fwd(x, dt, A, B, C, backend='auto')\n"
        + "    ssd_combined_fwd(x, dt, A, B, C, backend='auto')\n"
        + "hits = [w for w in caught if issubclass(w.category, ExperimentalWarning)]\n"
        + "assert len(hits) == 1, f'expected 1 ExperimentalWarning, got {len(hits)}'\n"
        + "assert torch.isfinite(out).all() and fs is not None and fs.dtype == torch.bfloat16\n"
    )
    subprocess.run(
        [sys.executable, "-c", auto_on_code],
        env=env_on,
        check=True,
        timeout=300,
    )


@_requires_sm90
@pytest.mark.parametrize(
    "seqlen,nheads,varlen",
    [
        (1, 4, False),  # 4-kernel single-token growth
        (160, 8, True),  # 4-kernel packed varlen growth
        (4240, 32, False),  # super-chunk batched growth
    ],
    ids=["4k-T1", "4k-varlen", "sc-T4240"],
)
def test_positive_log_transitions_match_fp64(seqlen, nheads, varlen):
    """Positive dt * A > 0 transitions (positive A or negative dt) match FP64 oracle."""
    inputs = _make_inputs(
        batch=1,
        seqlen=seqlen,
        nheads=nheads,
        ngroups=1,
        headdim=64,
        dstate=128,
        use_z=False,
        use_initial_states=True,
        seed=431,
    )
    extra = {}
    if varlen:
        lengths = (70, 90)
        cu_seqlens, _ = _make_varlen_metadata(lengths)
        inputs["initial_states"] = (
            torch.randn((len(lengths), nheads, 64, 128), device="cuda") * 0.25
        ).to(torch.float32)
        extra = dict(cu_seqlens=cu_seqlens)

    if seqlen == 1:
        # Exact Codex P1 reproducer: dt=1, A=+1, zero B -> final_state = exp(1) * initial_state.
        inputs["dt"].fill_(1.0)
        inputs["dt_bias"].zero_()
        inputs["A"].fill_(1.0)
        inputs["B"].zero_()
    else:
        # Small positive A so cumulative growth stays well within bf16/fp32 range.
        inputs["A"].fill_(0.002 if seqlen == 4240 else 0.01)
        inputs["dt"].fill_(0.5)
        inputs["dt_bias"].zero_()

    ref_out, ref_fs = _fp64_reference(**inputs, **extra, dt_softplus=False)
    got_out, got_fs = sm90_ssd_combined_fwd(**inputs, **extra, dt_softplus=False)
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)

    # Also verify negative processed dt (dt_softplus=False, dt_limit=(-0.5, 0.5)) with A < 0.
    if seqlen == 160 and varlen:
        inputs["A"].fill_(-0.02)
        inputs["dt"].uniform_(-0.4, 0.4)
        ref_out2, ref_fs2 = _fp64_reference(
            **inputs, **extra, dt_softplus=False, dt_limit=(-0.5, 0.5)
        )
        got_out2, got_fs2 = sm90_ssd_combined_fwd(
            **inputs, **extra, dt_softplus=False, dt_limit=(-0.5, 0.5)
        )
        _assert_ssd_close(got_out2, got_fs2, ref_out2, ref_fs2)


@_requires_sm90
def test_super_chunk_extreme_dt_factored_overflow_fallback():
    """Super-chunk factored weight overflow (dt=2^60, A=-50/2^60) matches FP64 oracle."""
    inputs = _make_inputs(
        batch=1,
        seqlen=4240,
        nheads=32,
        ngroups=1,
        headdim=64,
        dstate=128,
        d_mode=None,
        use_z=False,
        use_initial_states=False,
        seed=433,
    )
    # Exact Codex P2 reproducer: one step with dt=2^60, A=-50/2^60 (passes -55 check,
    # but exp(+50) * 2^60 overflows FP32) and all other steps 0; x scaled by 2^-60 so
    # true output and state remain finite and match the FP64 recurrence oracle.
    inputs["dt"].zero_()
    inputs["dt"][:, 10, :] = float(2**60)
    inputs["dt_bias"].zero_()
    inputs["A"].fill_(-50.0 / float(2**60))
    inputs["x"].fill_(float(2**-60))
    inputs["B"].fill_(1.0)
    inputs["C"].fill_(1.0)

    ref_out, ref_fs = _fp64_reference(**inputs, dt_softplus=False)
    got_out, got_fs = sm90_ssd_combined_fwd(
        **inputs, dt_softplus=False, state_dtype=torch.float32
    )
    _assert_ssd_close(got_out, got_fs, ref_out, ref_fs)


@_requires_sm90
@pytest.mark.parametrize(
    "seqlen,splits,mode",
    [
        # 4-kernel path: 3 packed sequences with non-16-aligned mid-chunk splits
        # inside chunk 0 (token 20) and chunk 1 (token 150), partial trailing chunk.
        (260, (0, 20, 150, 260), "cu_seqlens"),
        (260, (0, 20, 150, 260), "seq_idx"),
        # Super-chunk streaming path (>16 MiB intermediate state footprint at H=32, D=64, N=128):
        # tests mid-chunk boundaries inside super-chunk 0 and mid-stream super-chunks.
        (6000, (0, 20, 150, 3013, 6000), "cu_seqlens"),
        (6000, (0, 20, 150, 3013, 6000), "seq_idx"),
    ],
)
@pytest.mark.parametrize(
    "poison_field",
    ["x", "dt", "B", "C", "z", "initial_states", "all"],
)
def test_varlen_midchunk_nan_isolation(seqlen, splits, mode, poison_field):
    """A NaN in one packed sequence must not corrupt neighboring sequences across mid-chunk splits."""
    nheads, ngroups, headdim, dstate = 32, 1, 64, 128
    num_seqs = len(splits) - 1
    lengths = tuple(splits[i + 1] - splits[i] for i in range(num_seqs))
    inputs = _make_varlen_inputs(
        lengths=lengths,
        nheads=nheads,
        ngroups=ngroups,
        headdim=headdim,
        dstate=dstate,
        d_mode="2d",
        use_z=True,
        use_dt_bias=True,
        use_initial_states=True,
        state_dtype=torch.float32,
        seed=509 + seqlen,
    )

    cu_seqlens = torch.tensor(splits, dtype=torch.int32, device="cuda")
    if mode == "cu_seqlens":
        varlen_kwargs = dict(cu_seqlens=cu_seqlens)
    else:
        seq_idx = torch.empty((1, seqlen), dtype=torch.int32, device="cuda")
        for s in range(num_seqs):
            seq_idx[0, splits[s] : splits[s + 1]] = s
        varlen_kwargs = dict(seq_idx=seq_idx, num_seqs=num_seqs)

    # Use unbounded dt_limit=(-inf, inf) so NaN in dt is not clamped away by dt_min=0.
    dt_limit = (-float("inf"), float("inf"))
    ref_out, ref_fs = _fp64_reference(
        **inputs,
        cu_seqlens=cu_seqlens,
        dt_softplus=True,
        dt_limit=dt_limit,
    )
    clean_out, clean_fs = sm90_ssd_combined_fwd(
        **inputs,
        **varlen_kwargs,
        dt_softplus=True,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
    )
    assert clean_fs is not None
    _assert_ssd_close(clean_out, clean_fs, ref_out, ref_fs)

    # Poison sequence 0 (forward leak check) and sequence 1 (bidirectional leak check).
    for bad_seq in (0, 1):
        lo, hi = splits[bad_seq], splits[bad_seq + 1]
        poisoned = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        fields = (
            ("x", "dt", "B", "C", "z", "initial_states")
            if poison_field == "all"
            else (poison_field,)
        )
        for f in fields:
            if f == "initial_states":
                poisoned["initial_states"][bad_seq] = float("nan")
            else:
                poisoned[f][:, lo:hi] = float("nan")

        got_out, got_fs = sm90_ssd_combined_fwd(
            **poisoned,
            **varlen_kwargs,
            dt_softplus=True,
            dt_limit=dt_limit,
            state_dtype=torch.float32,
        )
        assert got_fs is not None

        for s in range(num_seqs):
            if s == bad_seq:
                continue
            s_lo, s_hi = splits[s], splits[s + 1]
            assert torch.isfinite(got_out[:, s_lo:s_hi]).all(), (
                f"NaN leaked from seq {bad_seq} ({poison_field}) into seq {s} out"
            )
            assert torch.isfinite(got_fs[s]).all(), (
                f"NaN leaked from seq {bad_seq} ({poison_field}) into seq {s} final_state"
            )
            assert torch.equal(got_fs[s], clean_fs[s])
            if poison_field not in ("x", "all"):
                assert torch.equal(got_out[:, s_lo:s_hi], clean_out[:, s_lo:s_hi])
            else:
                _assert_ssd_close(
                    got_out[:, s_lo:s_hi],
                    got_fs[s : s + 1],
                    ref_out[:, s_lo:s_hi],
                    ref_fs[s : s + 1],
                )
