# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 path (stage P3: E4M3 checkpoint + per-dv-row scales, E4M3 K / Q with per-row scales written by the conv,
E4M3 U ring with per-row scales written by the GDP) on the GPU, against bit-exact host models of the quantizers
(fp8_reference/e4m3.py, fp8_reference/quant.py) and the FP64 FP8 reference (fp8_reference/reference.py, contract P3
below = the full FP8 contract).

  bits_conv   K / Q codes and scales bit-exact vs the RN row quantizer on the conv's own FP32 values (kq_dump build),
              and the op's conv stores the same bytes as the dump build.
  bits_u      U-ring codes and scales bit-exact vs the RN row quantizer on the GDP's own FP32 U (write_diagnostic_fp32_u run of
              the GDP on the op's conv outputs), and that run's U ring equal to the op's.
  bits_state  the exact-fold fixture (fp8_reference/bits_fixture.py: every fold value exact in FP32 for any correct
              fold): flushed codes bit-exact to the SR model for every seed of the bits gate, scales to 2^-20.
  conv        the conv role of the draft standard (section 4.7): codes vs the oracle's RNE codes of fl32(k_hat), the
              per-element budget, scales.
  step        the GDP role (section 4): S0-S5, U / out from the kernel's stored checkpoint, with the window's K / Q the
              bytes the kernel read (oracle window_kq); edge rows (6 seeds); lockstep chains (T1-T8, small batch and
              CLC, H8 and H80, short windows).
  range       the history operand D's range (F1 of/REVIEW.md): no overflow where the FP16 kernel's is finite
              (flush; non-flush up to |w u| = 57316 / amax_k).
  emulator    the flushed checkpoint bit-exact to a kernel-arithmetic emulator (`kemu` of an external FP8 tree, see
              below) with the FP8 standard's declared fold split (K operand code x 2^-8); also at T2..T4 with hist_len
              9..16 on rings sized for T_max 8 (long history: old-K rows 36..47 live), together with the FP8 standard.
  layouts     strided pools (state, state_scale, k_ring, k_scale, u_ring, u_scale); the gated norm at every placement.
              (Null block, graph replay, determinism, all-padding batches and banked vs canonical run for float8_e4m3fn
              in test_contract.py / test_hist_layout.py through their state_dtype parameter.)
  rate        the conv's packed rate e4m3_rate_x2 bit-exact to IEEE 448 / den on a stratified den sample.
  fused       the FP8 fused kernel (fused=True): lockstep chains where every step runs the separate pair
              (conv forced to vec 8, the fused conv's channel split) on a copy and the fused kernel on the live
              buffers. Since (FUSED_BYTE_IDENTICAL = False: relaxed fused quantizer scalars) only the conv
              state and the g ring must be bit-identical; the other buffers' byte differences are counted
              (FUSED_DIFFS), and the fused outputs are judged by the FP8 standard on the fused kernel's OWN K ring and Q (a
              test-only Q-dump build, write_diagnostic_fp32_u=True). A dispatch row with the register conv engine runs the
              SMEM engine.
  validation  argument errors.
The gate is the FP8 standard (judge fp8_reference/standard.py: verdict(g_gate=False), conv role on; the g ring
is report-only). The draft standard's metrics (judge, sections 4.1-4.7) are logged as a report only. The module skips
without an sm_100 / sm_103 GPU. FP8_TREE (optional) names a directory with an FP8 reference package `oracle` (modules
bits_fixture, quant, reference_fp8, std2, kemu) to use instead of fp8_reference; its `kemu` (a bit-exact CPU emulator
of the kernels' arithmetic, which needs tabulated MUFU results) enables the emulator checks, which skip without it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
FP8_TREE = os.environ.get("FP8_TREE")

from fixtures import GPU, SCALE, bits, fp8_bufs, fp8_workspace, make_step, run8  # noqa: E402
from test_gdp_conv_replay import TOL, written_masks  # noqa: E402

import flashinfer.gdp_conv_replay_kernels as gdp_kernels  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import conv as conv_module  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import op as op_module  # noqa: E402

if FP8_TREE:
    sys.path.insert(0, str(Path(FP8_TREE).resolve()))
    from oracle import bits_fixture as BF  # noqa: E402
    from oracle import quant as Q  # noqa: E402
    from oracle import reference_fp8 as R  # noqa: E402
    from oracle import std2  # noqa: E402

    try:
        from oracle import kemu  # noqa: E402
    except ImportError:
        kemu = None
else:
    from fp8_reference import bits_fixture as BF  # noqa: E402
    from fp8_reference import quant as Q  # noqa: E402
    from fp8_reference import reference as R  # noqa: E402
    from fp8_reference import standard as std2  # noqa: E402

    kemu = None
NEEDS_EMULATOR = pytest.mark.skipif(
    kemu is None, reason="needs the kernel-arithmetic emulator (FP8_TREE's oracle.kemu)"
)

pytestmark = GPU
# Workspace readers: the separate GDP's l2qv (gdp_stages.FP8_L2_QV = "discard") drops
# the workspace Q / V lines from L2 without write-back once read, so after the op the workspace holds no valid Q / V.
# The tests below that read the conv's stored Q / V from the workspace (bits_conv, bits_u, step, gated_norm, edge rows,
# chains: judge2's stored-Q KQ gate and the GDP's window Q) run the "demote" build (applypriority evict_normal: the
# same arithmetic and outputs, workspace intact). FP8_L2_QV is read at trace time and is not in the GDP's compile key,
# so it is set here, at collection, before this process compiles any FP8 GDP. The shipped "discard" build is covered by
# test_l2qv_discard_matches_demote (a subprocess: out, checkpoint and rings byte-identical to this build's).
from flashinfer.gdp_conv_replay_kernels import gdp_stages as stages_module  # noqa: E402

L2QV_SHIPPED = stages_module.FP8_L2_QV
stages_module.FP8_L2_QV = "demote"
# fixed K / Q grid (conv.KQ_FIXED_SCALE): K / Q on the constant E4M3 grid 1/448, the oracle's "e4m3_fixed" K / Q codec (std2's
# conv-role gate then takes its fixed-grid form, which fails on saturation); else the row contract (= R.FP8).
KQ = "e4m3_fixed" if conv_module.KQ_FIXED_SCALE else "e4m3"
# (conv.KQ_Q_FULL_RANGE): Q codes are unit-q codes on the full E4M3 range; the GDP applies the
# attention scale as the per-layer constant fl32(scale x fl32(1/448)) (the oracle's Contract.q_full, R.q_grid_scale).
# The stored Q (workspace / fused dump) keeps the code grid fl32(1/448) as its row scale (the conv-role gate judges the
# unit-q codes there); the GDP-role window decodes Q with the effective constant (window_kq).
Q_FULL = bool(getattr(conv_module, "kq_q_full_range", lambda: False)())
_QF = dict(q_full=True) if Q_FULL else {}
P3_NORM = R.Contract(state="e4m3_sr", state_norm=True, kq=KQ, u="e4m3", v="fp16", **_QF)
P3_RN = R.Contract(state="e4m3_rn", state_norm=True, kq=KQ, u="e4m3", v="fp16", **_QF)
# The least-squares checkpoint scale (op fp8_scale_fit="lsq"): judged with the oracle's Contract.state_fit "lsq" when
# the installed oracle has it (skipped otherwise).
LSQ_ORACLE = "state_fit" in getattr(R.Contract, "__dataclass_fields__", {})
P3_LSQ = (
    R.Contract(
        state="e4m3_sr",
        state_norm=True,
        kq=KQ,
        u="e4m3",
        v="fp16",
        state_fit="lsq",
        **_QF,
    )
    if LSQ_ORACLE
    else None
)
P3_RN_LSQ = (
    R.Contract(
        state="e4m3_rn",
        state_norm=True,
        kq=KQ,
        u="e4m3",
        v="fp16",
        state_fit="lsq",
        **_QF,
    )
    if LSQ_ORACLE
    else None
)
# The FP8 state flavours: rounding {RNE, SR} x decode-scale fit {norm, lsq} (op stochastic_rounding "none" /
# "shared_value", fp8_scale_fit). The default tier runs the default flavour only (stochastic rounding, least-squares
# fit: "sr-lsq", conftest.SMOKE); --full runs the whole grid, and the norm twin of the lsq cases. Gates per flavour: SR is judged by the FP8 standard (check2: its S4 gates model
# SR with the launch's noise); RNE by the draft standard's hard verdicts (check_draft); the lsq fit additionally by the
# least-squares S5 form of its scales (_lsq_scale_check) and by byte identity of its codes with the norm fit's.
# The op's default fit (fp8_scale_fit's default): the tests that run default options are judged by its contract, P3.
import inspect  # noqa: E402

DEFAULT_FIT = (
    inspect.signature(gdp_kernels.gdp_conv_replay).parameters["fp8_scale_fit"].default
)
if DEFAULT_FIT == "lsq" and not LSQ_ORACLE:
    pytest.skip(
        "the op's default fp8_scale_fit is 'lsq'; the FP8 oracle under FP8_TREE has no Contract.state_fit",
        allow_module_level=True,
    )
P3 = P3_LSQ if DEFAULT_FIT == "lsq" else P3_NORM
NEEDS_LSQ = pytest.mark.skipif(
    not LSQ_ORACLE,
    reason="needs the oracle's least-squares state fit (Contract.state_fit)",
)
FLAVOURS = {
    "sr-norm": (True, "norm"),
    "rn-norm": (False, "norm"),
    "sr-lsq": (True, "lsq"),
    "rn-lsq": (False, "lsq"),
}


def flavour_params(names=tuple(FLAVOURS)):
    """pytest params of the state flavours (the lsq ones skipped without the lsq oracle)."""
    return [
        pytest.param(f, id=f, marks=NEEDS_LSQ if FLAVOURS[f][1] == "lsq" else ())
        for f in names
    ]


def flavour_contract(flavour):
    sr, fit = FLAVOURS[flavour]
    return {
        (True, "norm"): P3_NORM,
        (False, "norm"): P3_RN,
        (True, "lsq"): P3_LSQ,
        (False, "lsq"): P3_RN_LSQ,
    }[(sr, fit)]


def flavour_kw(flavour):
    """run8's keyword arguments of a flavour (the fit always explicit: the op's default is DEFAULT_FIT)."""
    sr, fit = FLAVOURS[flavour]
    return dict(stochastic_rounding="shared_value" if sr else "none", fp8_scale_fit=fit)


SCALES = ("state_scale", "k_scale", "u_scale")
# The draft standard's metrics are a report only (the FP8 standard is the gate); values over these draft limits are logged.
REPORT_ONLY = dict(S2=2.0, S4_share=0.01)
LOG = []


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def u8(t):
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


# ------------------------------------------------------------------------------------------------ buffers / runs
# fp8_bufs, run8 and the FP8 workspace live in fixtures.py (shared with the state-dtype parametrized suites).
workspace = fp8_workspace


def ws_q(step, ws):
    """The conv's stored Q of the step (workspace): codes [B, H, T, 128] uint8, scales [B, H, T]. ws may be the
    (codes, scales) pair of the fused kernel's Q dump (`_fused_q_run`)."""
    if isinstance(ws, tuple):
        return ws
    views = op_module._workspace_views(
        ws, step.state_indices.shape[0], step.tokens, step.heads, fp8=True
    )
    if not conv_module.kq_scales_stored():
        # the conv stores no Q scales; every stored Q row is on the fixed K / Q grid fl32(1/448).
        return views[0].view(torch.uint8).cpu(), torch.full(
            tuple(views[4].shape), R.KQ_FIXED_SCALE, dtype=torch.float32
        )
    return views[0].view(torch.uint8).cpu(), views[4].cpu()


def decode(codes, scale):
    return torch.from_numpy(Q.decode_rows(u8(codes).cpu().numpy(), scale.cpu().numpy()))


def window_kq(step, bufs, ws):
    """{slot: (k [n, H, 3, 128], q [n, H, 128])}: the decoded K / Q bytes the kernel's GDP read (the conv's stores),
    for the oracle's window (the FP8 standard: a GDP is judged on the K / Q it reads)."""
    qc, qs = ws_q(step, ws)
    kd = decode(bufs["k_hist"], implied_k_scale(bufs["k_scale"]))
    if Q_FULL:
        # the GDP reads the unit-q codes times the per-layer constant (not the code grid).
        qs = torch.full(
            tuple(qs.shape), float(R.q_grid_scale(SCALE)), dtype=torch.float32
        )
    qd = decode(qc, qs)
    ring = step.k_hist.shape[2]
    out = {}
    for r, (slot, n, b, p) in enumerate(
        zip(
            *(
                t.tolist()
                for t in (
                    step.state_indices,
                    step.valid_len,
                    step.ring_start,
                    step.hist_len,
                )
            ),
            strict=False,
        )
    ):
        if slot < 0 or n <= 0:
            continue
        k = torch.stack([kd[slot, :, (b + p + t) % ring] for t in range(n)])
        out[slot] = (k, qd[r].transpose(0, 1)[:n].clone())
    return out


def implied_k_scale(k_scale):
    """The K-ring row scales the kernels imply. With the fixed K / Q grid ring contract (KQ_HIST_FREE: neither
    FP8 kernel reads or writes k_scale) every row's scale is fl32(1/448), whatever k_scale holds (tests may poison it);
    otherwise k_scale itself."""
    if KQ_HIST_FREE:
        return torch.full(
            tuple(k_scale.shape), float(R.KQ_FIXED_SCALE), dtype=torch.float32
        )
    return k_scale.cpu()


def oracle_step(step, before, contract=P3, **kw):
    st = R.F8(u8(before["state"]).cpu(), before["state_scale"].cpu())
    kr = R.F8(u8(before["k_hist"]).cpu(), before["k_scale"].cpu())
    ur = R.F8(u8(before["u_hist"]).cpu(), before["u_scale"].cpu())
    rec = {}
    ref = R.reference_step(
        step.x,
        step.ab,
        step.conv_weight,
        before["conv_state"].cpu(),
        step.conv_state_indices,
        step.gate_params,
        st,
        kr,
        ur,
        before["g_hist"].cpu(),
        step.state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        scale=SCALE,
        seed=step.seed,
        contract=contract,
        record=rec,
        **kw,
    )
    return ref, rec


def _grid_index(c):
    c = c.astype(np.int64)
    return np.where(c & 0x80, -(c & 0x7F), c & 0x7F)


def _kq_role(got_codes, got_scale, pre, atol_scale=1.0):
    """The draft standard's conv-role check (section 4.7) of stored rows (codes [..., 128], scales [...]) against the
    oracle's FP64 normalized rows `pre`: flips vs RNE(fl32(pre)), element budget, scale vs inv_r."""
    want_codes, want_scale = (
        Q.quantize_rows(pre, mode="rn") if KQ == "e4m3" else R.quantize_rows_fixed(pre)
    )
    gi = np.abs(_grid_index(got_codes) - _grid_index(want_codes))
    dec = Q.decode_rows(got_codes, got_scale)
    u = Q.ulp8(pre, want_scale)
    budget = 2e-3 * atol_scale + 1e-2 * np.abs(pre) + 0.5 * (1 + 2**-6) * u
    return dict(
        flip_share=float((gi > 0).mean()),
        flip_max=int(gi.max()),
        elem=float((np.abs(dec - pre) / budget).max()),
        scale_rel=float(np.abs(got_scale.astype(np.float64) / want_scale - 1).max()),
    )


def structural(step, bufs, out, before):
    """The oracle-free structural checks of one step: out rows of padding / dead tokens are +0, and the U / g / K rings
    and k_scale / u_scale are unchanged outside the step's window slots."""
    rows, slots, _ = written_masks(step)
    assert bool((bits(out)[~rows] == 0).all()), (
        "out rows of padding / dead tokens must be +0"
    )
    for name in ("g_hist",):
        g, b0 = bufs[name].cpu(), before[name].cpu()
        keep = (~slots[..., None, None] if g.dim() == 5 else ~slots).expand(g.shape)
        assert torch.equal(bits(g)[keep], bits(b0)[keep]), (
            f"{name}: a slot outside the window changed"
        )
    for name in ("k_hist", "k_scale", "u_hist", "u_scale"):
        g, b0 = u8(bufs[name]).cpu(), u8(before[name]).cpu()
        keep = (~slots[..., None, None] if g.dim() == 5 else ~slots[..., None]).expand(
            g.shape
        )
        assert torch.equal(
            bits(g)[keep] if g.dtype != torch.uint8 else g[keep],
            bits(b0)[keep] if b0.dtype != torch.uint8 else b0[keep],
        ), f"{name}: a slot outside changed"


def judge2(step, bufs, out, before, ws, contract=P3):
    """One kernel step judged by the FP8 standard (std2.judge, conv role on): the GDP role against the FP64 oracle
    on the kernel's input bytes with the window's K / Q = the bytes the GDP read (kq_dec), and the conv-role gate KQ on
    the stored K-ring rows and the conv's stored Q codes + scales (kq_st). Plus the structural checks. Returns std2's
    metrics; std2.verdict(m) lists the failing gates."""
    structural(step, bufs, out, before)
    c = lambda t: t.cpu() if torch.is_tensor(t) else t  # noqa: E731
    qc, qs = ws_q(step, ws)
    kq_st = {}
    for r, (slot, n) in enumerate(
        zip(step.state_indices.tolist(), step.valid_len.tolist(), strict=False)
    ):
        if slot >= 0 and n > 0:
            kq_st[slot] = (
                None,
                R.F8(
                    qc[r].transpose(0, 1)[:n].contiguous(),
                    qs[r].transpose(0, 1)[:n].contiguous(),
                ),
            )
    st_in = R.F8(u8(before["state"]).cpu(), before["state_scale"].cpu())
    kr_in = R.F8(u8(before["k_hist"]).cpu(), implied_k_scale(before["k_scale"]))
    ur_in = R.F8(u8(before["u_hist"]).cpu(), before["u_scale"].cpu())
    args = (
        c(step.x),
        c(step.ab),
        c(step.conv_weight),
        before["conv_state"].cpu(),
        c(step.conv_state_indices),
        c(step.gate_params),
        st_in,
        kr_in,
        ur_in,
        before["g_hist"].cpu(),
        c(step.state_indices),
        c(step.ring_start),
        c(step.hist_len),
        c(step.valid_len),
    )
    pre = dict(
        conv_state=before["conv_state"].cpu(),
        state=st_in,
        k_ring=kr_in,
        u_ring=ur_in,
        g_ring=before["g_hist"].cpu(),
    )
    cand = dict(
        state=R.F8(u8(bufs["state"]).cpu(), bufs["state_scale"].cpu()),
        k_ring=R.F8(u8(bufs["k_hist"]).cpu(), implied_k_scale(bufs["k_scale"])),
        u_ring=R.F8(u8(bufs["u_hist"]).cpu(), bufs["u_scale"].cpu()),
        g_ring=bufs["g_hist"].cpu(),
        out=out.double().cpu(),
        kq_dec=window_kq(step, bufs, ws),
        kq_st=kq_st,
    )
    return std2.judge(
        args,
        pre,
        cand,
        seed=c(step.seed),
        contract=contract,
        scale=SCALE,
        conv_role=True,
        arith=_fold_arith(),
    )


def _fold_arith():
    """(which fold the tests' gates assume; see gdp_stages.FP8_D_SINGLE_ROUNDING): the fold
    arithmetic the last launch declared. op.LAST_FP8_FOLD["d_c16"] (the kernel built the two-rounding D, D = fl16(fl16(c) code)):
    the two-rounding D gates (std2.FoldArith(c16=True)); else the single-rounding D, judged by the FP8 standard's tighter S4a
    (c16=False). No launch recorded: the two-rounding D gates (the looser bound)."""
    force = os.environ.get(
        "FP8_FOLD_C16"
    )  # negative control only: "0" / "1" forces the declaration
    if force in ("0", "1"):
        return std2.FoldArith(c16=force == "1")
    return std2.FoldArith(c16=bool(op_module.LAST_FP8_FOLD.get("d_c16", True)))


V21_KEYS = (
    "S1",
    "S2",
    "S3",
    "S4b",
    "S4c",
    "S5",
    "S4a_viol",
    "U",
    "out",
    "g_abs",
    "KQ_viol",
    "KQ_scale",
)


def check2(m, where, g_gate=False):
    """The FP8 standard's verdict (std2.verdict): every gate of section 4 + KQ. The g ring is report-only (g_gate=False;
    FP8 standard 10.2) and logged when it exceeds the installed rule."""
    fails = std2.verdict(m, g_gate=g_gate)
    if not g_gate and m["g_abs"] > std2.G_ABS:
        log(f"  REPORT-ONLY {where}: g ring {m['g_abs']:.3g} (FP8 standard 10.2)")
    assert not fails, (where, fails, {k: m.get(k) for k in V21_KEYS})


def fmt2(m):
    return " ".join(f"{k} {m[k]:.3g}" for k in V21_KEYS if k in m)


def judge(step, bufs, out, before, ws, contract=P3):
    """One kernel step on the FP8 path, judged by the draft standard: the conv
    role on the stored K / Q (section 4.7), and the GDP role (section 4) against the oracle run on the kernel's input
    bytes with the window's K / Q = the kernel's stored ones: S0 (unflushed codes / scales byte-identical), S1-S3
    (decoded checkpoint vs the oracle's FP64 fold, E4M3 units), S4 (codes vs the oracle's seed-exact codes), S5
    (scale consistency), U ring / out from the kernel's stored checkpoint (section 4.5, installed budgets + the stored
    U's ... FP16 here). Returns a dict of metrics."""
    rows, slots, flushed = written_masks(step)
    kq = window_kq(step, bufs, ws)
    ref, rec = oracle_step(step, before, contract, window_kq=kq)
    m = {}
    # conv role: K window rows and Q rows of the live tokens
    kc, ks = u8(bufs["k_hist"]).cpu().numpy(), bufs["k_scale"].cpu().numpy()
    qc, qs = (t.numpy() for t in ws_q(step, ws))
    ring = step.k_hist.shape[2]
    kg, ksg, kp, qg, qsg, qp = [], [], [], [], [], []
    for r, (slot, n, b, p) in enumerate(
        zip(
            *(
                t.tolist()
                for t in (
                    step.state_indices,
                    step.valid_len,
                    step.ring_start,
                    step.hist_len,
                )
            ),
            strict=False,
        )
    ):
        if slot < 0 or n <= 0:
            continue
        for t in range(n):
            s = (b + p + t) % ring
            kg.append(kc[slot, :, s])
            ksg.append(ks[slot, :, s])
            kp.append(rec["k_pre"][slot][t].numpy())
            qg.append(qc[r, :, t])
            qsg.append(qs[r, :, t])
            qp.append(rec["q_unit_pre" if Q_FULL else "q_pre"][slot][t].numpy())
    mk = _kq_role(np.stack(kg), np.stack(ksg), np.stack(kp))
    mq = _kq_role(
        np.stack(qg), np.stack(qsg), np.stack(qp), atol_scale=1.0 if Q_FULL else SCALE
    )
    for name, mm in (("K", mk), ("Q", mq)):
        for key, v in mm.items():
            m[f"{name}_{key}"] = v
    # S0
    codes, scale = u8(bufs["state"]).cpu(), bufs["state_scale"].cpu()
    st_in = R.F8(u8(before["state"]).cpu(), before["state_scale"].cpu())
    m["S0"] = int(
        torch.equal(codes[~flushed], st_in.codes[~flushed])
        and torch.equal(bits(scale[~flushed]), bits(st_in.scale[~flushed]))
    )
    window = {}
    if flushed.any():
        fl_slots = torch.nonzero(flushed)[:, 0].tolist()
        x = torch.stack([rec["fold"][s] for s in fl_slots]).numpy()
        dec = decode(codes, scale)[flushed].numpy()
        u = Q.ulp8(x, Q.rn_scale(x))
        d = np.abs(dec - x)
        m["S1"] = float((d / (5e-4 + 3 * u)).max())
        dom = 3 * u >= 5e-4
        m["S2"] = float((d / u)[dom].max()) if dom.any() else 0.0
        m["S3"] = float(np.sqrt(np.mean((d / u) ** 2)))
        oc = ref["state"].codes[flushed].numpy()
        cc = codes[flushed].numpy()
        gi = np.abs(_grid_index(cc) - _grid_index(oc))
        m["S4_share"] = float((gi > 0).mean())
        m["S4_maxstep"] = int(gi.max())
        m["S4_maxstep_ulpdom"] = int(gi[dom].max()) if dom.any() else 0
        far = gi > 1
        m["S4_far_absmax"] = float(np.abs(x[far]).max()) if far.any() else 0.0
        y = np.stack([rec["qdiag"][s]["y"] for s in fl_slots]).astype(np.float64)
        inv_r = np.stack([rec["qdiag"][s]["inv_r"] for s in fl_slots]).astype(
            np.float64
        )
        q = Q.TABLE64[cc]
        sq2 = (q * q).sum(-1)
        s_exp = np.where(
            sq2 > 0,
            inv_r * np.sqrt((y * y).sum(-1) / np.where(sq2 > 0, sq2, 1.0)),
            inv_r,
        )
        sc = scale[flushed].double().numpy()
        m["S5"] = float(np.abs(sc / s_exp - 1).max())
        m["scale_finite_pos"] = int(np.isfinite(sc).all() and (sc > 0).all())
        dec_t = decode(codes, scale)
        window = {s: dec_t[s].clone() for s in fl_slots}
    ref45, rec45 = ref, rec
    if window:
        ref45, rec45 = oracle_step(
            step, before, contract, window_state=window, window_kq=kq
        )
    got = out.double().cpu()
    want = ref45["out"]
    m["out_budget"] = float(
        ((got[rows] - want[rows]).abs() / (2e-3 + 1e-2 * want[rows].abs())).max()
    )
    m["out"] = float((got[rows] - want[rows]).abs().max() / want[rows].abs().max())
    assert bool((bits(out)[~rows] == 0).all()), (
        "out rows of padding / dead tokens must be +0"
    )
    structural(step, bufs, out, before)
    for name in ("u_hist", "g_hist"):
        if name == "u_hist":
            g, w = decode(bufs["u_hist"], bufs["u_scale"]), R.decoded(ref45["u_ring"])
        else:
            g, w = bufs[name].cpu(), ref45[name.replace("_hist", "_ring")]
        gw, ww = g[slots].double(), w[slots].double()
        m[name] = float((gw - ww).abs().max() / ww.abs().max())
        if name == "u_hist":
            # the draft's installed (FP16-store) U budget vs the oracle's stored U: report only (an E4M3 store's
            # half-ulp alone exceeds it); the gate is the FP8 standard's U (section 3.7) against the PRE-STORE U: U_v21.
            m["u_budget"] = float(((gw - ww).abs() / (2e-3 + 1e-2 * ww.abs())).max())
    m["U_v21"] = _u_v21(step, bufs, rec45)
    for name in ("k_hist", "k_scale"):
        g, b0 = u8(bufs[name]).cpu(), u8(before[name]).cpu()
        keep = (~slots[..., None, None] if g.dim() == 5 else ~slots[..., None]).expand(
            g.shape
        )
        assert torch.equal(
            bits(g)[keep] if g.dtype != torch.uint8 else g[keep],
            bits(b0)[keep] if b0.dtype != torch.uint8 else b0[keep],
        ), f"{name}: a slot outside changed"
    assert torch.equal(bits(bufs["conv_state"].cpu()), bits(ref["conv_state"])), (
        "conv state differs"
    )
    return m


def _u_v21(step, bufs, rec):
    """the FP8 standard's U gate (section 3.7, std2.judge's U) on the candidate's stored E4M3 U rows against the oracle's pre-store
    U: max |U_c - U_pre| / (2e-3 + 1e-2 |U_pre| + 0.5 (1 + 2^-6) ulp8(U_pre)) over the live tokens' rows."""
    uc = decode(bufs["u_hist"], bufs["u_scale"]).numpy()
    ring = step.k_hist.shape[2]
    worst = 0.0
    for slot, n, b, p in zip(
        *(
            t.tolist()
            for t in (
                step.state_indices,
                step.valid_len,
                step.ring_start,
                step.hist_len,
            )
        ),
        strict=False,
    ):
        if slot < 0 or n <= 0:
            continue
        up = rec["u_pre"][slot].numpy()
        for t in range(n):
            ur = up[t]
            half = 0.5 * (1 + 2.0**-6) * Q.ulp8(ur, Q.rn_scale(ur))
            d = np.abs(uc[slot, :, (b + p + t) % ring] - ur)
            worst = max(worst, float((d / (2e-3 + 1e-2 * np.abs(ur) + half)).max()))
    return worst


def report_draft(m, where):
    """The draft standard's metrics (judge()) as a report; the FP8 standard (check2) is the gate. Logs every draft limit a value
    exceeds (the draft's S2 / S4-share limits are known miscalibrated; its U budget is against the stored U)."""
    over = []
    if "S1" in m:
        over += [
            k for k, lim in (("S1", 1.0), ("S3", 0.722), ("S5", 2.0**-9)) if m[k] > lim
        ]
        over += [k for k, lim in REPORT_ONLY.items() if m[k] > lim]
        if m["S4_maxstep_ulpdom"] > 1:
            over.append("S4_maxstep_ulpdom")
    over += [k for k in ("out_budget", "U_v21") if m.get(k, 0.0) > 1.0]
    over += [f"{n}_elem" for n in ("K", "Q") if m[f"{n}_elem"] > 1.0]
    if over:
        log(
            f"  DRAFT-REPORT {where}: over the draft's limits: "
            + ", ".join(f"{k} {m[k]:.3g}" for k in over)
        )


def check_draft(m, where, s5=True):
    """The draft standard's hard verdicts, for the RN-state test option only (std2's S4 gates model SR with the launch's
    noise; RN is a test-only constexpr option of the contract): S0, S1, S3, S5, scales finite, S4 ulp-dominated steps
    <= 1, out budget and the FP8 standard's U gate (the draft's U budget is for an FP16 U store), conv-role element budget and
    adjacency, g ring."""
    assert m["S0"] == 1, where
    if "S1" in m:
        assert m["S1"] <= 1.0 and m["S3"] <= 0.722, (where, m)
        assert m["S4_maxstep_ulpdom"] <= 1, (where, m)
        assert (m["S5"] <= 2.0**-9 or not s5) and m["scale_finite_pos"] == 1, (
            where,
            m,
        )  # s5=False: lsq
    assert m["out_budget"] <= 1.0 and m["U_v21"] <= 1.0, (where, m)
    assert m.get("g_hist", 0.0) <= TOL["g_hist"], (where, m)
    for name in ("K", "Q"):
        assert (
            m[f"{name}_elem"] <= 1.0
            and m[f"{name}_flip_max"] <= 1
            and m[f"{name}_flip_share"] <= 1e-3
        ), (where, m)
        assert m[f"{name}_scale_rel"] <= 2.0**-12, (where, m)


def fmt(m):
    return " ".join(
        f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()
    )


# ------------------------------------------------------------------------------------------------ bits: conv K / Q
@pytest.mark.parametrize(
    "tokens,batch,heads",
    [(8, 16, 80), (4, 64, 80), (1, 600, 8), (3, 9, 8), (8, 512, 8), (2, 4, 80)],
)
def test_bits_conv(tokens, batch, heads):
    """K / Q codes and scales bit-exact vs quant.quantize_rows(mode="rn") of the conv's own FP32 values (the kq_dump
    build of the op's dispatched conv), and the op's conv (no dump) stores the same bytes. fixed K / Q grid: the dump holds the
    values in grid units, fl(y fl(inv_norm 448)); codes = RNE of them (satfinite), scales fl32(1/448)."""
    step = make_step(tokens, batch, heads, seed=300 + tokens + batch, flush_share=0.5)
    bufs = fp8_bufs(step)
    ws = workspace(step)
    run8(step, bufs, ws)  # the op's own conv
    q_op, qs_op = ws_q(step, ws)
    if not conv_module.kq_scales_stored():
        qs_op = torch.full(tuple(qs_op.shape), R.KQ_FIXED_SCALE, dtype=torch.float32)
    k_op, ks_op = u8(bufs["k_hist"]).cpu().clone(), bufs["k_scale"].cpu().clone()
    # the same conv with the FP32 dump, on the step's input buffers
    plan = op_module.select_kernels(
        tokens,
        batch,
        heads,
        step.x.device,
        fused=False,
        hist_layout="canonical",
        fp8=True,
    )
    b2 = fp8_bufs(step)
    views = op_module._workspace_views(workspace(step), batch, tokens, heads, fp8=True)
    dump = torch.full((batch, heads, tokens, 4, 128), float("nan"), device="cuda")
    ab_offset = (step.ab.data_ptr() - step.x.data_ptr()) // 2
    conv_module.run_conv(
        step.x,
        step.conv_weight,
        b2["conv_state"],
        views[0],
        b2["k_hist"],
        views[1],
        step.state_indices,
        step.conv_state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        scale=SCALE,
        tokens=tokens,
        pdl_wait=False,
        trigger="none",
        a_log=step.gate_params[0],
        dt_bias=step.gate_params[1],
        log_alpha=views[2],
        beta=views[3],
        ab_offset=ab_offset,
        silu="tanh",
        q_scale=views[4],
        k_scale=b2["k_scale"],
        kq_dump=dump,
        **plan.conv,
    )
    torch.cuda.synchronize()
    d = dump.cpu().numpy()
    ring = step.k_hist.shape[2]
    n_rows = mism_c = mism_s = 0
    for r, (slot, n, b, p) in enumerate(
        zip(
            *(
                t.tolist()
                for t in (
                    step.state_indices,
                    step.valid_len,
                    step.ring_start,
                    step.hist_len,
                )
            ),
            strict=False,
        )
    ):
        if slot < 0 or n <= 0:
            continue
        for t in range(n):
            want_q, want_qs = _conv_rows_want(d[r, :, t, 0])
            got_q = views[0].view(torch.uint8)[r, :, t].cpu().numpy()
            got_qs = views[4][r, :, t].cpu().numpy()
            s = (b + p + t) % ring
            want_k, want_ks = _conv_rows_want(d[r, :, t, 1:4])
            got_k = u8(b2["k_hist"])[slot, :, s].cpu().numpy()
            got_ks = b2["k_scale"][slot, :, s].cpu().numpy()
            if not conv_module.kq_scales_stored():
                # no scale stores; the Q scale region keeps its +0 and k_scale its prefill (the
                # fixture's constant), and the implied scale is fl32(1/448).
                assert (got_qs == 0).all() and (
                    got_ks.view(np.int32) == want_ks.view(np.int32)
                ).all()
                got_qs = np.full_like(got_qs, R.KQ_FIXED_SCALE)
            mism_c += int((got_q != want_q).sum() + (got_k != want_k).sum())
            mism_s += int(
                (got_qs.view(np.int32) != want_qs.view(np.int32)).sum()
                + (got_ks.view(np.int32) != want_ks.view(np.int32)).sum()
            )
            n_rows += heads * 4
            # the op's conv (no dump) stored the same bytes
            assert np.array_equal(q_op[r, :, t].numpy(), got_q) and np.array_equal(
                k_op[slot, :, s].numpy(), got_k
            )
            assert np.array_equal(
                qs_op[r, :, t].numpy().view(np.int32), got_qs.view(np.int32)
            )
            assert np.array_equal(
                ks_op[slot, :, s].numpy().view(np.int32), got_ks.view(np.int32)
            )
    assert mism_c == 0 and mism_s == 0, (mism_c, mism_s)
    log(
        f"bits_conv T{tokens} B{batch} H{heads}: {n_rows} rows ({n_rows * 128} codes) bit-exact, scales bit-exact"
    )


def _conv_rows_want(values):
    """The conv's quantizer model on its dumped FP32 values: the RN row quantizer, or (fixed K / Q grid) RNE of the grid-unit
    values with the constant scale fl32(1/448)."""
    if KQ == "e4m3":
        return Q.quantize_rows(values, mode="rn")
    v32 = np.asarray(values, np.float32)
    return Q.e4m3.rn_bits(v32), np.full(v32.shape[:-1], R.KQ_FIXED_SCALE, np.float32)


def _guard_call(step, scale):
    bufs = fp8_bufs(step)
    args = step.args({k: v for k, v in bufs.items() if k not in SCALES})
    return gdp_kernels.gdp_conv_replay(
        *args,
        scale=scale,
        state_scale=bufs["state_scale"],
        u_scale=bufs["u_scale"],
        hist_layout="canonical",
        stochastic_rounding="shared_value",
    )


@pytest.mark.skipif(not conv_module.KQ_FIXED_SCALE, reason="kqfix only")
def test_kq_fixed_scale_guard():
    """Fixed K / Q grid: the constant K / Q grid needs |scale| <= 1; the FP8 op rejects a larger |scale| (also
    on the cached launcher path) instead of saturating Q codes silently; |scale| <= 1 runs."""
    step = make_step(4, 8, 8, seed=7301, flush_share=0.5)
    for bad in (1.0000001, 2.0, -4.0, float("nan")):
        with pytest.raises(ValueError, match="scale"):
            _guard_call(step, bad)
    for ok in (
        1.0,
        -1.0,
        SCALE,
        SCALE,
    ):  # the repeated call form takes the cached launcher path
        _guard_call(step, ok)
    with pytest.raises(
        ValueError, match="scale"
    ):  # a cached launcher exists for this form now
        _guard_call(step, 2.0)
    torch.cuda.synchronize()
    log(
        "kq_fixed_scale_guard: |scale| > 1 / NaN rejected (full and cached paths), |scale| <= 1 runs"
    )


@pytest.mark.skipif(not Q_FULL, reason="q_full only (conv.KQ_Q_FULL_RANGE)")
@pytest.mark.parametrize("fused", [True, False])
def test_q_code_mul_guard(fused, monkeypatch):
    """(finding 2): on the FP8 q_full path the attention scale is compiled in and the prepared
    functions' run-time Float32 argument is q_code_mul, exactly 1.0. prepare_fused / prepare_pair / prepare_conv return
    a host.QCodeMulChecked there: passing the attention scale (or anything but 1.0) raises ValueError before anything
    launches (buffers untouched); 1.0 launches and writes the op's bytes. The op's cached launcher keeps the unchecked
    function (no per-call host check)."""
    from flashinfer.gdp_conv_replay_kernels.host import QCodeMulChecked

    step = make_step(4, 8, 8, seed=7311, flush_share=0.5)
    cap = {}

    def spy(name):
        real = getattr(op_module, name)

        def call(*a, **k):
            r = real(*a, **k)
            cap[name] = (a, k, r)
            return r

        monkeypatch.setattr(op_module, name, call)

    for name in (
        ("prepare_fused",) if fused else ("prepare_conv", "prepare_gdp", "prepare_pair")
    ):
        spy(name)
    op_module._clear_launchers()
    bufs = fp8_bufs(step)
    names = sorted(bufs)
    before = {n: bufs[n].clone() for n in names}
    x0 = step.x.clone()
    out = run8(step, bufs, fused=fused, zero_inactive_out=True)  # every out row written
    want = {n: bits(bufs[n]).clone() for n in names}
    want_out = bits(out).clone()
    assert not any(
        isinstance(lr.fn, QCodeMulChecked) for lr in op_module._LAUNCHERS.values()
    )
    tail = (None, None, bufs["state_scale"], bufs["k_scale"], bufs["u_scale"])
    if fused:
        a, k, (fn, tensors) = cap["prepare_fused"]
        head, rest = tensors, (int(k["flush_min"]),) + tail
    else:
        fn = cap["prepare_pair"][2]
        conv_args = cap["prepare_conv"][2][2]
        head = cap["prepare_pair"][0][4]
        rest = (
            *conv_args[13:18],
            conv_args[22],
            int(cap["prepare_gdp"][1]["flush_min"]),
        ) + tail
        # the standalone conv's prepared function (prepare_conv without kernel_only) is checked the same way
        ca, ck, _ = cap["prepare_conv"]
        cfn, cargs = conv_module.prepare_conv(*ca, **dict(ck, kernel_only=False))
        assert (
            isinstance(cfn, QCodeMulChecked)
            and cargs[conv_module.CONV_Q_CODE_MUL_ARG] == 1.0
        )
        for bad in (SCALE, 0.5):
            with pytest.raises(ValueError, match="q_code_mul"):
                cfn(
                    *(
                        cargs[: conv_module.CONV_Q_CODE_MUL_ARG]
                        + (bad,)
                        + cargs[conv_module.CONV_Q_CODE_MUL_ARG + 1 :]
                    )
                )
    assert isinstance(fn, QCodeMulChecked) and fn.index == len(head)
    for n in names:
        bufs[n].copy_(before[n])
    out.zero_()
    torch.cuda.synchronize()
    for bad in (SCALE, 1.0000001, 0.0, float("nan")):
        with pytest.raises(ValueError, match="q_code_mul"):
            fn(*head, bad, *rest)
    torch.cuda.synchronize()
    assert (
        all(torch.equal(bits(bufs[n]), bits(before[n])) for n in names)
        and not bits(out).any()
    )
    fn(*head, 1.0, *rest)
    torch.cuda.synchronize()
    for n in names:
        assert torch.equal(bits(bufs[n]), want[n]), n
    assert torch.equal(bits(out), want_out) and torch.equal(step.x, x0)
    log(
        f"q_code_mul_guard fused={fused}: q_code_mul != 1.0 rejected before launch, 1.0 = the op's bytes"
    )


@pytest.mark.parametrize("fused", [True, False])
def test_fp8_launcher_reuse(fused, monkeypatch):
    """FP8 calls keep a cached launcher (op._LAUNCHERS), as 16-bit calls do: the route key holds `scale` (compiled into
    the FP8 kernels) and whether state_scale / u_scale are given; the scale tensors are passed per call. A second call of
    the same form on other buffers, with other scale tensors and values (state_scale and u_scale doubled, the codes
    unchanged), launches through the cached launcher (no prepare_* call) and stores the same bytes as the full path on
    the same inputs. Another `scale` takes the full path once and keeps its own launcher; a call with the private
    options (op._fp8_private_options) and a call with a uint8 k_hist (not float8_e4m3fn: the full path's ValueError)
    take the full path."""
    step = make_step(4, 8, 8, seed=7400, flush_share=0.5)
    ws = fp8_workspace(step)

    def scaled():
        b = fp8_bufs(step)
        b["state_scale"].mul_(2.0)
        b["u_scale"].mul_(2.0)
        return b

    op_module._clear_launchers()
    run8(step, fp8_bufs(step), ws, fused=fused, zero_inactive_out=True)
    assert len(op_module._LAUNCHERS) == 1
    cached = dict(op_module._LAUNCHERS)
    # the full path on the scaled inputs (no launcher)
    op_module._clear_launchers()
    ref = scaled()
    out_ref = run8(step, ref, ws, fused=fused, zero_inactive_out=True)
    # the cached launcher on the same inputs: no prepare_* call
    op_module._clear_launchers()
    op_module._LAUNCHERS.update(cached)

    class FullPath(Exception):
        pass

    def no_prepare(*a, **k):
        raise FullPath

    for name in ("prepare_fused", "prepare_conv", "prepare_gdp", "prepare_pair"):
        monkeypatch.setattr(op_module, name, no_prepare)
    new = scaled()
    out_new = run8(step, new, ws, fused=fused, zero_inactive_out=True)
    assert op_module.LAST_FP8_FOLD.get("fused") is fused
    for name in ref:
        assert torch.equal(bits(ref[name]), bits(new[name])), name
    assert torch.equal(bits(out_ref), bits(out_new))
    with pytest.raises(FullPath):  # private options: the full path
        run8(
            step,
            fp8_bufs(step),
            ws,
            fused=fused,
            zero_inactive_out=True,
            norm_grid="flat",
        )
    with pytest.raises(FullPath):  # another scale: another route
        run8(
            step,
            fp8_bufs(step),
            ws,
            fused=fused,
            zero_inactive_out=True,
            scale=SCALE / 2,
        )
    monkeypatch.undo()
    bad = fp8_bufs(step)
    bad["k_hist"] = bad["k_hist"].view(torch.uint8)
    with pytest.raises(ValueError, match="k_hist"):
        run8(step, bad, ws, fused=fused, zero_inactive_out=True)
    run8(step, fp8_bufs(step), ws, fused=fused, zero_inactive_out=True, scale=SCALE / 2)
    assert len(op_module._LAUNCHERS) == 2
    log(
        f"launcher_reuse fused={fused}: the cached FP8 launcher takes new scale tensors, same bytes as the full path"
    )


@pytest.mark.skipif(not conv_module.KQ_FIXED_SCALE, reason="kqfix only")
def test_kq_fixed_gate_saturation():
    """The fixed-grid conv-role gate (std2.conv_row_gate_fixed) FAILS on saturated rows: rows normalized to |q| = 2 / 4
    (one-hot and random) stored with satfinite codes are violations; the same rows at |q| <= 1 pass; a wrong scale is
    inf (CPU)."""
    rng = np.random.default_rng(7302)
    y = rng.standard_normal((40, 8, 128))
    y[:, 0, :] = 0.0
    y[:, 0, 5] = 1.0
    for qs, want_fail in ((SCALE, False), (1.0, False), (2.0, True), (4.0, True)):
        v = qs * y / np.sqrt((y * y).sum(-1, keepdims=True))
        eps = 2.0**-22 * np.abs(v) + 1e-12
        codes, sc = R.quantize_rows_fixed(v)
        m = std2.conv_row_gate(
            v, eps, R.F8(torch.from_numpy(codes), torch.from_numpy(sc)), fixed=True
        )
        assert (m["viol"] > 0 and m["sat"] > 0) == want_fail and m["scale"] == 0.0, (
            qs,
            m,
        )
    m = std2.conv_row_gate(
        v / 4,
        eps / 4,
        R.F8(
            torch.from_numpy(R.quantize_rows_fixed(v / 4)[0]), torch.from_numpy(sc * 2)
        ),
        fixed=True,
    )
    assert m["scale"] == float("inf"), m
    log(
        "kq_fixed_gate_saturation: saturated K / Q rows fail the fixed-grid KQ gate; wrong scale -> inf"
    )


# ------------------------------------------------------------------------------------------------ bits: U ring
@pytest.mark.parametrize(
    "tokens,batch,heads",
    [
        (8, 16, 80),
        (4, 64, 8),
        (1, 600, 8),
        (3, 9, 8),
        (8, 512, 8),
        (2, 4, 80),
        (6, 33, 8),
        (5, 100, 8),
    ],
)
def test_bits_u(tokens, batch, heads):
    """U-ring codes and scales bit-exact vs quant.quantize_rows(mode="rn") of the GDP's own FP32 U: the op runs (conv +
    GDP); then the GDP alone (gdp.run_gdp, write_diagnostic_fp32_u) reruns on the op's conv outputs (workspace Q codes / scales,
    V, gates; the K ring the conv wrote) from the step's input state and rings. Its stored U rows (live tokens) equal
    the RN quantizer of its fresh FP32 U bit for bit, codes and scales, and its U ring / u_scale equal the op's
    (same values: the run_gdp options do not change the arithmetic) everywhere; slots outside the window untouched."""
    from flashinfer.gdp_conv_replay_kernels import gdp as gdp_module

    step = make_step(tokens, batch, heads, seed=600 + tokens + batch, flush_share=0.5)
    bufs = fp8_bufs(step)
    before = {k: v.clone() for k, v in bufs.items()}
    ws = workspace(step)
    # the fit explicit: gdp.run_gdp below runs its own default (norm), and the flushed checkpoint feeds U
    run8(step, bufs, ws, zero_inactive_out=True, fp8_scale_fit="norm")
    views = op_module._workspace_views(ws, batch, tokens, heads, fp8=True)
    q_buf, v_buf, log_alpha, beta, q_scale = views[:5]
    st, ss, ur, us, gr = (
        before[n].clone()
        for n in ("state", "state_scale", "u_hist", "u_scale", "g_hist")
    )
    out = torch.zeros((batch, tokens, heads, 64), dtype=torch.bfloat16, device="cuda")
    fresh = torch.full(
        (batch, tokens, heads, 3, 64), float("nan"), dtype=torch.float32, device="cuda"
    )
    modulus = op_module.ring_start_modulus(
        step.k_hist.shape[2], step.conv_state.shape[1], "canonical"
    )
    gdp_module.run_gdp(
        q_buf.permute(0, 2, 1, 3),
        v_buf.view(batch, heads, tokens, 3, 64).permute(0, 2, 1, 3, 4),
        log_alpha,
        beta,
        st,
        step.state_indices,
        out,
        fresh,
        bufs["k_hist"],
        ur,
        gr,
        step.hist_len,
        step.ring_start,
        step.valid_len,
        step.seed,
        flush_min=9,
        stochastic_rounding=True,
        write_diagnostic_fp32_u=True,
        state_scale=ss,
        k_scale=bufs["k_scale"],
        q_scale=q_scale.permute(0, 2, 1),
        scale=SCALE,
        u_scale=us,
        ring_start_modulus=modulus if modulus != step.k_hist.shape[2] else None,
    )
    torch.cuda.synchronize()
    assert torch.equal(u8(ur).cpu(), u8(bufs["u_hist"]).cpu()), (
        "GDP-alone U codes differ from the op's"
    )
    assert torch.equal(bits(us), bits(bufs["u_scale"])), (
        "GDP-alone U scales differ from the op's"
    )
    f = fresh.cpu().numpy()
    uc, usc = u8(ur).cpu().numpy(), us.cpu().numpy()
    ring = step.k_hist.shape[2]
    rows = mism_c = mism_s = off_nearest = 0
    # GdpStages.fp8_relaxed_scalars -> the relaxed RN model (quant.rows_relaxed_check:
    # scale = fl32(den fl32(1/448)) bit-exact, codes = RNE(fl32(x r)) with r within 1 ulp of 1 / scale, one r per row)
    relaxed = gdp_module.GdpReplayKernel.fp8_relaxed_scalars
    for r, (slot, n, b, p) in enumerate(
        zip(
            *(
                t.tolist()
                for t in (
                    step.state_indices,
                    step.valid_len,
                    step.ring_start,
                    step.hist_len,
                )
            ),
            strict=False,
        )
    ):
        if slot < 0 or n <= 0:
            continue
        for t in range(n):
            s = (
                b + p + t
            ) % ring  # token t's append slot (canonical; the K window's slot)
            got_c, got_s = uc[slot, :, s], usc[slot, :, s]
            if relaxed:
                bad_c, bad_s, _, off = Q.rows_relaxed_check(
                    f[r, t], got_c, got_s
                )  # rows of [H, 3, 64]
                mism_c, mism_s, off_nearest = (
                    mism_c + bad_c,
                    mism_s + bad_s,
                    off_nearest + off,
                )
            else:
                want_c, want_s = Q.quantize_rows(
                    f[r, t], mode="rn"
                )  # [H, 3, 64] / [H, 3]
                mism_c += int((got_c != want_c).sum())
                mism_s += int((got_s.view(np.int32) != want_s.view(np.int32)).sum())
            rows += heads * 3
    assert mism_c == 0 and mism_s == 0, (mism_c, mism_s, rows)
    log(
        f"bits_u T{tokens} B{batch} H{heads}: {rows} U rows ({rows * 64} codes) bit-exact to the "
        f"{'relaxed (rcp.approx rate; ' + str(off_nearest) + ' rows took a neighbour rate)' if relaxed else 'RN'} model, "
        "scales bit-exact; GDP-alone ring == op ring"
    )


# ------------------------------------------------------------------------------------------------ bits: state
def _fixture_bufs(inp):
    """The exact-fold fixture's reference_step inputs as the op's GPU buffers (FP8 state, E4M3 K ring + k_scale, E4M3 U
    ring + u_scale: the fixture's own codes and scales)."""
    d = lambda t: t.cuda()  # noqa: E731
    return dict(
        conv_state=d(inp["conv_state"]),
        state=d(inp["state"].codes).view(torch.float8_e4m3fn),
        state_scale=d(inp["state"].scale),
        k_hist=d(inp["k_ring"].codes).view(torch.float8_e4m3fn),
        k_scale=d(inp["k_ring"].scale),
        u_hist=d(inp["u_ring"].codes).view(torch.float8_e4m3fn),
        u_scale=d(inp["u_ring"].scale),
        g_hist=d(inp["g_ring"]),
    )


def _fixture_run(inp, bufs, seed, fused=False):
    i = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in inp.items()}
    tokens = i["x"].shape[0] // i["state_indices"].shape[0]
    heads = i["gate_params"].shape[1]
    pitch = 772 * heads
    proj = torch.zeros((i["x"].shape[0], pitch), dtype=torch.bfloat16, device="cuda")
    proj[:, : 704 * heads] = i["x"]
    proj[:, 704 * heads : 708 * heads] = i["ab"]
    out = gdp_kernels.gdp_conv_replay(
        proj[:, : 704 * heads],
        proj[:, 704 * heads : 708 * heads],
        i["conv_weight"],
        bufs["conv_state"],
        i["conv_state_indices"],
        i["gate_params"],
        bufs["state"],
        bufs["k_hist"],
        bufs["u_hist"],
        bufs["g_hist"],
        i["state_indices"],
        i["base"],
        i["hist_len"],
        i["valid_len"],
        torch.tensor([seed], dtype=torch.int64, device="cuda"),
        scale=SCALE,
        hist_layout="canonical",
        stochastic_rounding="shared_value",
        state_scale=bufs["state_scale"],
        u_scale=bufs["u_scale"],
        fused=fused,  # fused=None: the dispatch's family
        fp8_scale_fit="norm",
    )  # the fixture's scale model (bits_fixture.expected) is the norm fit
    torch.cuda.synchronize()
    assert out.shape[1] == tokens
    return out


# (GdpStages.fp8_kq_free_hist): the GDPs take every K-ring row scale as fl32(1/448).
# The exact-fold fixture's fixed K / Q grid variant (bits_fixture kq="fixed": K-ring scales fl32(1/448), the history
# entry's U scale chosen so the declared history weight is still 2^-6, so the fold stays exact) runs on such builds,
# on the separate pair and on the fused kernel.
KQ_HIST_FREE = (
    conv_module.KQ_FIXED_SCALE and gdp_kernels.gdp.GdpReplayKernel.fp8_kq_free_hist
)
FIXTURE_KQ = "fixed" if KQ_HIST_FREE else "row"


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("seed", BF.BITS_SEEDS)
def test_bits_state_fixture(seed, fused):
    """checkpoint_bits_fp8 on the P3 kernel: the fixture's fold is exact for any correct fold (here D = FP16(fl(fl(w
    s_k 2^8) s_u) code_u), Kt = code 2^-8: both exact), so the stored codes equal the SR model's for the seed word bit for bit and
    the scales agree to 2^-20; slot 1 (unused) byte-identical."""
    q_old, s_old, kc, uc = BF.fixture_rows()
    x = BF.fold_rows(q_old, s_old, kc, uc)
    inp = BF.step_inputs(q_old, s_old, kc, uc, seed=seed, kq=FIXTURE_KQ)
    bufs = _fixture_bufs(inp)
    _fixture_run(inp, bufs, seed, fused=fused)
    got_c, got_s = u8(bufs["state"]).cpu().numpy(), bufs["state_scale"].cpu().numpy()
    wc, ws = BF.expected(x, seed)
    for h in range(got_c.shape[1]):
        ok, det = BF.compare(got_c[0, h], got_s[0, h], wc, ws)
        assert ok, (seed, h, det)
    assert np.array_equal(got_c[1], inp["state"].codes.numpy()[1])
    assert np.array_equal(
        got_s[1].view(np.int32), inp["state"].scale.numpy()[1].view(np.int32)
    )
    log(
        f"bits_state seed {seed:#x} fused={fused} kq={FIXTURE_KQ}: codes bit-exact, scale max rel "
        f"{det['scale_max_rel']:.2e}"
    )


@pytest.mark.parametrize("fused", [False, True])
def test_bits_state_multi(fused):
    """R3: H80, batch 3, two flushing requests (one with permuted rows) and one non-flushing: every head's codes
    bit-exact, scales to 2^-20, the other slots untouched."""
    inp, xs = BF.step_inputs_multi(seed=0x9E086B2A, kq=FIXTURE_KQ)
    bufs = _fixture_bufs(inp)
    _fixture_run(inp, bufs, 0x9E086B2A, fused=fused)
    ok, det = BF.compare_multi(
        inp,
        xs,
        u8(bufs["state"]).cpu().numpy(),
        bufs["state_scale"].cpu().numpy(),
        0x9E086B2A,
    )
    assert ok, det
    log(f"bits_state multi (H80, 3 requests) fused={fused} kq={FIXTURE_KQ}: bit-exact")


# ------------------------------------------------------------------------------------------------ the standard
@pytest.mark.parametrize("flavour", flavour_params())
@pytest.mark.parametrize(
    "tokens,batch,heads",
    [
        (8, 16, 80),
        (4, 64, 80),
        (8, 9, 8),
        (4, 4, 80),
        (1, 600, 8),
        (8, 128, 8),
        (4, 600, 8),
        (2, 64, 80),
        (6, 33, 8),
        (8, 512, 8),
    ],
)
def test_step(tokens, batch, heads, flavour, request):
    """One separate-pair step per state flavour (FLAVOURS), judged by the flavour's gate on the kernel's own input
    bytes. lsq: the flushed scales match the least-squares fit of the codes, and (--full) the checkpoint codes and
    every unflushed scale are byte-identical to the norm fit's on the same inputs (the fit changes only the flushed
    rows' scales)."""
    sr, fit = FLAVOURS[flavour]
    norm_twin = fit == "lsq" and request.config.getoption("--full", default=False)
    step = make_step(
        tokens, batch, heads, seed=900 + tokens + batch + heads, flush_share=0.5
    )
    bufs = fp8_bufs(step)
    before = {k: v.cpu().clone() for k, v in bufs.items()}
    twin = {k: v.clone() for k, v in bufs.items()} if norm_twin else None
    ws = workspace(step)
    out = run8(step, bufs, ws, zero_inactive_out=True, **flavour_kw(flavour))
    where = f"T{tokens} B{batch} H{heads} {flavour}"
    contract = flavour_contract(flavour)
    msg = ""
    if norm_twin:
        run8(
            step,
            twin,
            workspace(step),
            zero_inactive_out=True,
            **flavour_kw(flavour.replace("lsq", "norm")),
        )
        _, _, flushed = written_masks(step)
        assert torch.equal(u8(bufs["state"]).cpu(), u8(twin["state"]).cpu()), where
        assert torch.equal(
            bits(bufs["state_scale"].cpu()[~flushed]),
            bits(twin["state_scale"].cpu()[~flushed]),
        ), where
    if fit == "lsq":
        msg = f" | lsq S5 {_lsq_scale_check(step, bufs, before, where):.3g}"
    if not sr:
        # RNE state: std2's S4 gates model SR with the launch's noise, so the draft gate applies.
        m = judge(step, bufs, out, before, ws, contract)
        log(f"step {where}: draft {fmt(m)}{msg}")
        check_draft(m, where, s5=fit == "norm")
        return
    m2 = judge2(step, bufs, out, before, ws, contract)
    m = judge(step, bufs, out, before, ws, contract)
    log(f"step {where}: standard {fmt2(m2)} | draft {fmt(m)}{msg}")
    report_draft(m, where)
    check2(m2, where)


@pytest.mark.parametrize(
    "tokens,batch,heads,placement",
    [
        (8, 64, 80, "epilogue_lanes"),
        (4, 64, 80, None),
        (2, 64, 80, None),
        (1, 64, 80, None),
        (8, 512, 80, None),
        (8, 64, 80, "standalone"),
        (4, 16, 8, "epilogue_lanes"),
        (2, 100, 8, "epilogue_smem_rows"),
    ],
)
def test_gated_norm(tokens, batch, heads, placement):
    """The gated norm on the FP8 path at the dispatched placement (None) and forced ones: state, rings and conv state
    byte-identical to the plain run; normed out vs the FP64 norm of the kernel's own plain out (package rule 2^-7 of
    the row max); dead rows +0."""
    step = make_step(tokens, batch, heads, seed=4242 + tokens, flush_share=0.5)
    bufs = fp8_bufs(step)
    g = torch.Generator().manual_seed(7)
    z = torch.randn((batch * tokens, 64 * heads), generator=g).to(torch.bfloat16).cuda()
    w = (1 + 0.1 * torch.randn(64 * heads, generator=g)).to(torch.bfloat16).cuda()
    bn = {k: v.clone() for k, v in bufs.items()}
    kw = {} if placement is None else dict(gated_norm_placement=placement)
    normed = run8(step, bn, zero_inactive_out=True, gated_norm=(z, w, 1e-5), **kw)
    plain = run8(step, bufs, zero_inactive_out=True)
    for name in bufs:
        assert torch.equal(
            bits(u8(bufs[name]))
            if bufs[name].dtype != torch.float8_e4m3fn
            else u8(bufs[name]),
            bits(u8(bn[name]))
            if bn[name].dtype != torch.float8_e4m3fn
            else u8(bn[name]),
        ), name
    rows, _, _ = written_masks(step)
    y = plain.double() * torch.nn.functional.silu(z.double()).view(
        batch, tokens, heads, 64
    )
    y = (
        y
        * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)
        * w.double().view(heads, 64)
    )
    ref, got = y[rows.cuda()], normed[rows.cuda()].double()
    err = float(((got - ref).abs() / ref.abs().amax(-1, keepdim=True)).max())
    assert err <= 2.0**-7 and bool((bits(normed)[~rows] == 0).all())
    log(
        f"gated norm T{tokens} B{batch} H{heads} placement={placement}: normed vs own plain {err:.2e}"
    )


# STOP-class finding (F2 of): on the saturating (one 3000 state element) and huge_key
# draws the U ring can exceed the FP8 standard's U budget. P2 (FP16 U ring): saturating 4 / 6 seeds up to 2.8, huge_key 2 / 6 up
# to 1.09. P3 (E4M3 U ring): saturating seeds 1604 / 1605 at 1.19 / 4.20, huge_key passes. The FP8-contract
# kernel-arithmetic emulator (kemu) reproduces the P3 ratios to 3 digits
# (0.987 0.772 0.781 0.774 1.193 4.199), so it is a precision loss of the FP8 contract on this draw, not a kernel bug;
# the shipped FP16 kernel fails the same budget at saturating seeds 1604 / 1605. The FP8 standard has no edge-draw policy. Kept as
# a visible non-strict xfail (the gate is not relaxed; no precision added) (a known gap).
_EDGE_U_STOP = pytest.mark.xfail(
    strict=False,
    reason="STOP-class F2: edge-row U budget of the FP8 contract (the "
    "emulator reproduces it); known gap",
)
EDGE_SEEDS = tuple(range(1600, 1606))


@pytest.mark.parametrize("seed", EDGE_SEEDS)
@pytest.mark.parametrize(
    "case",
    [
        "zero_rows",
        pytest.param("saturating", marks=_EDGE_U_STOP),
        "subnormal",
        pytest.param("huge_key", marks=_EDGE_U_STOP),
        "long_memory",
        "strong_decay",
    ],
)
def test_edge_rows(case, seed):
    tokens, batch = 4, 16
    step = make_step(
        tokens, batch, 8, seed=seed, flush_share=1.0, padding=False, short=False
    )
    state = step.state.float().clone()
    if case == "zero_rows":
        state[:, :, ::3] = 0.0
        step.u_hist.zero_()
        step.u_hist[torch.isnan(step.k_hist[..., :64])] = float("nan")
    elif case == "saturating":
        state[:, :, 1, 5] = 3000.0
    elif case == "subnormal":
        state.mul_(1e-6)
        state[:, :, :, 0] = 1.0
    elif case == "huge_key":
        state[:, :, 2, 7] = 1e3
    elif case == "long_memory":
        step.gate_params[0].fill_(-9.0)
    elif case == "strong_decay":
        step.gate_params[0].fill_(1.5)
    bufs = fp8_bufs(step, state=state)
    before = {k: v.cpu().clone() for k, v in bufs.items()}
    ws = workspace(step)
    out = run8(step, bufs, ws, zero_inactive_out=True)
    m2 = judge2(step, bufs, out, before, ws)
    m = judge(step, bufs, out, before, ws)
    codes = u8(bufs["state"]).cpu()
    assert not bool(((codes & 0x7F) == 0x7F).any()), "NaN code stored"
    assert bool(torch.isfinite(bufs["state_scale"]).all())
    if case == "zero_rows":
        zr = (codes == 0).all(-1)
        assert bool(zr.any()) and bool(
            (bufs["state_scale"].cpu()[zr] == 2.0**-117).all()
        )
    log(f"edge {case} seed {seed}: standard {fmt2(m2)} | draft {fmt(m)}")
    report_draft(m, f"edge {case} seed {seed}")
    check2(m2, f"edge {case} seed {seed}")


def _chain(tokens, batch, heads, steps, *, seed, stress, contract=P3, run_kw=None):
    """A lockstep chain: every step's kernel output judged by the FP8 standard on the kernel's own input bytes (judge2). Each live
    request's valid_len is drawn short (1..T) with probability 1/3, accepted <= valid_len (review p2_dump.py)."""
    step = make_step(
        tokens, batch, heads, seed=seed, padding=True, short=True, flush_share=0.5
    )
    g = torch.Generator().manual_seed(seed)
    if stress:
        step.gate_params[0].fill_(-7.0)
    initial = step.mutable()
    if stress:
        initial["state"].mul_(10)
    bufs = fp8_bufs(step, state=initial["state"])
    from fixtures import head_to_op_channels
    from reference import commit

    hist = []
    live = (step.state_indices >= 0).cpu()
    for _ in range(steps):
        draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
        step.x.copy_(head_to_op_channels(draw, step.heads))
        step.ab.copy_(torch.randn(step.ab.shape, generator=g).to(torch.bfloat16))
        if stress:
            step.ab[:, 3 * heads :].fill_(-4.0)
        short = torch.rand((batch,), generator=g) < 1 / 3
        vl = torch.where(
            short,
            torch.randint(1, tokens + 1, (batch,), generator=g),
            torch.full((batch,), tokens),
        )
        step.valid_len.copy_(vl.to(torch.int32))
        step.seed.copy_(
            torch.randint(0, 2**31 - 1, (1,), generator=g, dtype=torch.int64)
        )
        before = {k: v.cpu().clone() for k, v in bufs.items()}
        ws = workspace(step)
        out = run8(step, bufs, ws, zero_inactive_out=True, **(run_kw or {}))
        hist.append(judge2(step, bufs, out, before, ws, contract))
        accepted = torch.minimum(
            torch.randint(1, tokens + 1, (batch,), generator=g), vl
        ).to(torch.int32)
        accepted = torch.where(live, accepted, 0).to(step.ring_start.device)
        base, hl = commit(step.ring_start, step.hist_len, accepted, step.state_indices)
        step.ring_start.copy_(base)
        step.hist_len.copy_(hl)
    return hist


CHAINS = [
    (8, False, 8, 8, 48),
    (4, True, 8, 8, 48),
    (8, True, 8, 8, 48),
    (2, False, 8, 8, 48),
    (1, False, 8, 8, 48),
    (2, True, 8, 8, 32),
    (1, True, 8, 8, 32),
    (8, False, 100, 8, 6),
    (4, True, 100, 8, 6),
    (1, False, 100, 8, 6),  # CLC (> 1 wave of items)
    (8, False, 8, 80, 4),
]
CHAINS_LSQ = [
    (8, False, 8, 8, 32),
    (4, True, 8, 8, 32),
    (2, False, 8, 8, 24),
    (1, True, 8, 8, 24),
    (8, False, 100, 8, 6),
]


@pytest.mark.parametrize(
    "tokens,stress,batch,heads,steps,flavour",
    [c + ("sr-norm",) for c in CHAINS]
    + [pytest.param(*c, "sr-lsq", marks=NEEDS_LSQ) for c in CHAINS_LSQ],
)
def test_chain_lockstep(tokens, stress, batch, heads, steps, flavour):
    """Lockstep chains judged by the FP8 standard at every step (FP8 standard section 6; g ring report-only), in the SR flavours (fit norm
    and lsq; the RNE state is a test-only option, checked per step by test_step)."""
    where = f"chain T{tokens} B{batch} H{heads} stress={stress} {flavour}"
    seed = (
        (1300 if flavour == "sr-norm" else 1900)
        + 10 * tokens
        + batch
        + heads
        + 7 * stress
    )
    hist = _chain(
        tokens,
        batch,
        heads,
        steps,
        seed=seed,
        stress=stress,
        contract=flavour_contract(flavour),
        run_kw=flavour_kw(flavour),
    )
    worst = {k: max(r.get(k, 0.0) for r in hist) for k in V21_KEYS}
    log(f"{where} {steps} steps, worst: {fmt2(worst)}")
    for i, r in enumerate(hist):
        check2(r, f"{where} step {i}")


# ------------------------------------------------------------------------------------------------ scale fit "lsq"
def _lsq_scale_check(step, bufs, before, where):
    """The flushed rows' scales against the least-squares fit of the kernel's own codes (oracle y, FP64): S5 form,
    |s / s_exp - 1| <= std2's S5 limit."""
    _, slots, flushed = written_masks(step)
    if not flushed.any():
        return 0.0
    _, rec = oracle_step(step, before, P3_LSQ)
    fl_slots = torch.nonzero(flushed)[:, 0].tolist()
    y = np.stack([rec["qdiag"][s]["y"] for s in fl_slots]).astype(np.float64)
    inv_r = np.stack([rec["qdiag"][s]["inv_r"] for s in fl_slots]).astype(np.float64)
    q = Q.TABLE64[u8(bufs["state"]).cpu()[flushed].numpy()]
    sq2 = (q * q).sum(-1)
    s_exp = np.where(
        sq2 > 0, inv_r * (y * q).sum(-1) / np.where(sq2 > 0, sq2, 1.0), inv_r
    )
    sc = bufs["state_scale"].cpu()[flushed].double().numpy()
    s5 = float(np.abs(sc / s_exp - 1).max())
    assert np.isfinite(sc).all() and (sc > 0).all(), where
    assert s5 <= std2.LIMITS["S5"], (where, s5)
    return s5


@NEEDS_LSQ
@pytest.mark.parametrize(
    "tokens,batch,heads", [(8, 16, 80), (4, 64, 80), (1, 64, 80), (8, 160, 8)]
)
def test_fused_scale_fit_lsq(tokens, batch, heads):
    """The lsq flavour on the fused kernel (the separate pair's is test_step's): fp8_scale_fit="lsq" vs "norm" on the
    same inputs, the checkpoint codes and every unflushed scale byte-identical, the lsq scales the least-squares
    fit of the codes (S5 form)."""
    step = make_step(
        tokens, batch, heads, seed=1700 + tokens + batch + heads, flush_share=0.5
    )
    bufs = fp8_bufs(step)
    before = {k: v.cpu().clone() for k, v in bufs.items()}
    twin = {k: v.clone() for k, v in bufs.items()}
    where = f"lsq T{tokens} B{batch} H{heads} fused"
    run8(
        step,
        bufs,
        workspace(step),
        zero_inactive_out=True,
        fused=True,
        fp8_scale_fit="lsq",
    )
    run8(
        step,
        twin,
        workspace(step),
        zero_inactive_out=True,
        fused=True,
        fp8_scale_fit="norm",
    )
    _, _, flushed = written_masks(step)
    assert torch.equal(u8(bufs["state"]).cpu(), u8(twin["state"]).cpu()), where
    assert torch.equal(
        bits(bufs["state_scale"].cpu()[~flushed]),
        bits(twin["state_scale"].cpu()[~flushed]),
    ), where
    log(f"{where}: S5 {_lsq_scale_check(step, bufs, before, where):.3g}")


# ------------------------------------------------------------------------------------------------ layouts
@pytest.mark.parametrize("tokens,batch", [(8, 16), (4, 64), (1, 600), (2, 200), (3, 9)])
def test_strided_pools_match_dense(tokens, batch):
    """state, state_scale, k_ring, k_scale, u_ring and u_scale as slot-strided views (gaps, different strides) give the
    dense run's bytes."""
    step = make_step(tokens, batch, seed=1700 + tokens, flush_share=0.5)
    dense = fp8_bufs(step)
    strided = {k: v.clone() for k, v in dense.items()}
    pads = {}
    for name in ("state", "state_scale", "k_hist", "k_scale", "u_hist", "u_scale"):
        t = dense[name]
        pool, block = t.shape[0], t[0].numel()
        el = 1 if t.dtype == torch.float8_e4m3fn else 4
        extra = 256 // el
        big = torch.zeros(
            (pool, block + extra),
            dtype=torch.uint8 if el == 1 else torch.float32,
            device="cuda",
        )
        view = big[:, :block]
        view = (view.view(torch.float8_e4m3fn) if el == 1 else view).view(t.shape)
        view.copy_(t)
        strided[name] = view
        pads[name] = big[:, block:]
    o1 = run8(step, dense, zero_inactive_out=True)
    o2 = run8(step, strided, zero_inactive_out=True)
    assert torch.equal(bits(o1), bits(o2))
    for name in ("state", "state_scale", "k_hist", "k_scale", "u_hist", "u_scale"):
        a, b = u8(dense[name]), u8(strided[name])
        assert (
            torch.equal(a.cpu(), b.cpu())
            if a.dtype == torch.uint8
            else torch.equal(bits(a), bits(b))
        ), name
        assert bool((pads[name] == 0).all()), name
    log(f"strided pools T{tokens} B{batch}: identical")


# null block, determinism, graph replay and banked vs canonical run for float8_e4m3fn in the shared suites
# (test_contract.py test_null_block_id / test_deterministic / test_graph_replay / test_all_padding,
# test_hist_layout.py test_banked_matches_canonical: the state_dtype parameter).


# ------------------------------------------------------------------------------------------------------ range
def _finite(t):
    if t.dtype == torch.float8_e4m3fn:
        return bool(((t.view(torch.uint8) & 0x7F) != 0x7F).all())
    return bool(torch.isfinite(t.float()).all())


@pytest.mark.parametrize(
    "u,flush", [(16000.0, True), (16000.0, False), (30000.0, False), (50000.0, False)]
)
def test_d_range(u, flush):
    """F1 of the history operand D must not overflow FP16 where the FP16 kernel's
    D = FP16(w u) is finite. Request 0's newest history entry (w = 1) gets a one-hot K row (amax 1, the largest K-row
    scale) and a U row of magnitude u: P2's first form, D = FP16(w s_k 2^11 u), overflowed at |u| > 14.3k (non-finite
    checkpoint / out) where the FP16 kernel stays finite (flush 16000; non-flush 16000, 30000, 50000). Now flush D =
    FP16(w s_k 2^8 u) <= 0.57 |w u| and non-flush D = FP16(w s_k 2^9 u) <= 1.143 |w u| (finite up to |w u| = 57316):
    finite, and out within a few % of the FP16 kernel's."""
    step = make_step(
        4,
        4,
        8,
        seed=2468,
        flush_share=1.0 if flush else 0.0,
        padding=False,
        short=False,
    )
    s, b, p = (int(t[0]) for t in (step.state_indices, step.ring_start, step.hist_len))
    assert (p >= 9) == flush
    e = (b + p - 1) % step.k_hist.shape[2]
    step.k_hist[s, :, e].zero_()
    step.u_hist[s, :, e].zero_()
    step.k_hist[s, :, e, :, 0] = 1.0
    step.u_hist[s, :, e] = u
    b16 = step.mutable()
    o16 = gdp_kernels.gdp_conv_replay(
        *step.args(b16),
        scale=SCALE,
        hist_layout="canonical",
        zero_inactive_out=True,
        fused=False,
    )
    torch.cuda.synchronize()
    assert _finite(b16["state"][s]) and _finite(o16[0]), (
        "the FP16 kernel itself overflows here: not a range case"
    )
    bufs = fp8_bufs(step)
    o8 = run8(step, bufs, workspace(step), zero_inactive_out=True)
    assert _finite(bufs["state"][s]) and _finite(bufs["state_scale"][s]), (
        "checkpoint codes / scales non-finite"
    )
    assert _finite(o8), "out non-finite"
    rel = float(
        (o8[0].double() - o16[0].double()).abs().max() / o16[0].double().abs().max()
    )
    assert rel <= 0.05, rel
    log(
        f"d_range u {u:g} {'flush' if flush else 'non-flush'}: finite, out vs FP16 kernel {rel:.2e}"
    )


# ------------------------------------------------------------------------------------------------ emulator
@NEEDS_EMULATOR
@pytest.mark.parametrize("tokens,batch,heads", [(8, 16, 80), (4, 64, 8)])
def test_fold_matches_emulator(tokens, batch, heads):
    """The flushed checkpoint vs the kernel-arithmetic emulator (kemu, contract P3) on the kernel's input bytes,
    with the FP8 standard's declared fold: K operand code x 2^-8, D = FP16(fl(fl(w fl(s_k 2^8)) s_u) code_u) (kemu.KPRE;:
    D = FP16(FP16(fl(fl(w fl(s_k 2^8)) s_u)) code_u) where the kernel builds the two-rounding D, kemu d_c16, _kemu_d_kw). Codes
    bit-exact, scales to 2^-20 (the FP32 sums of the norm correction differ by a few ulps, kemu docstring). Under P2's
    first form (2^11 split) about 1e-5 of the codes differed by one step (FP16-subnormal D of the declared form)."""
    assert kemu.KPRE == 2.0**-8
    step = make_step(
        tokens,
        batch,
        heads,
        seed=5300 + tokens,
        flush_share=1.0,
        padding=True,
        short=True,
    )
    bufs = fp8_bufs(step)
    before = {k: v.cpu().clone() for k, v in bufs.items()}
    run8(step, bufs, workspace(step), zero_inactive_out=True)
    mism, srel = _emulator_compare(
        step, bufs, before, f"emulator T{tokens} B{batch} H{heads}"
    )
    assert mism == 0 and srel <= 2.0**-20, (mism, srel)


# Long history on shared rings: make_step draws flush history from [flush_min, flush_min + T),
# so at T <= 4 no other test reaches P >= 13, and old-K rows 36..47 (live up to 3P - 1 = 47) of the 96-thread expansion
# (T2..T4) are never live. P <= min(16, R - T) and P < flush_min + T_max are legal when the rings are sized for a
# larger T_max (op.hist_slots(8, "canonical") = 24 = fixtures.HIST_SLOTS, canonical). Every flush P 9..16 is live in every case (asserted):
# P 13 (mutant mutP3, pass-3 guard 3P > 39, skips rows 36..38), P 9 / 10 (mutP2 zeroes rows
# 24..31) and P 15 (only row 44 wrong without the fix) included. B9 has only 7 live rows under the default
# padding rule (every 5th row from r = 2), so the H80 B9 late-claim case runs without padding rows;
# padding rows stay covered by the B24 cases.
LONG_HIST = (13, 14, 15, 16, 9, 10, 11, 12)


@pytest.mark.parametrize(
    "tokens,batch,heads,padding",
    [(2, 24, 8, True), (3, 24, 8, True), (4, 24, 8, True), (4, 9, 80, False)],
)
def test_long_history_shared_ring(tokens, batch, heads, padding):
    """T2..T4 steps with explicit hist_len 13..16 (and 9..12) on rings sized for T_max 8: the step judged by the FP8 standard and,
    with the emulator (kemu), the flushed checkpoint bit-exact to it (codes; scales to 2^-20). H80 B9 is the
    FP8 late-first-claim CLC path (<= 1.25 waves)."""
    assert op_module.hist_slots(8, "canonical") == 24
    hist = [LONG_HIST[r % len(LONG_HIST)] for r in range(batch)]
    step = make_step(
        tokens,
        batch,
        heads,
        seed=5400 + 10 * tokens + heads,
        ring=24,
        hist_len=hist,
        padding=padding,
    )
    assert all(p <= min(16, 24 - tokens) and p < 9 + 8 for p in hist)
    live = [
        p for p, s in zip(hist, step.state_indices.tolist(), strict=False) if s >= 0
    ]
    assert set(LONG_HIST) <= set(live), (
        sorted(set(live)),
        "every flush P 9..16 on a live row",
    )
    bufs = fp8_bufs(step)
    before = {k: v.cpu().clone() for k, v in bufs.items()}
    ws = workspace(step)
    out = run8(step, bufs, ws, zero_inactive_out=True)
    where = f"long history T{tokens} B{batch} H{heads}"
    if kemu is not None:
        mism, srel = _emulator_compare(step, bufs, before, where)
        assert mism == 0 and srel <= 2.0**-20, (where, mism, srel)
    m2 = judge2(step, bufs, out, before, ws, P3)
    log(f"{where}: standard {fmt2(m2)}")
    check2(m2, where)


def _kemu_d_kw(tokens):
    """(see gdp_stages.FP8_D_SINGLE_ROUNDING): the separate GDP's flush D form at
    T (run8 = separate): the two-rounding D, D = fl16(fl16(c) code) -> kemu d_c16=True; the old single rounding -> d_c16=False."""
    from flashinfer.gdp_conv_replay_kernels import gdp_stages as _gs

    k = gdp_kernels.gdp.GdpReplayKernel
    c16 = (
        not _gs.FP8_D_SINGLE_ROUNDING
        and k.FP8_D_HMUL2 is True
        and tokens not in k.FP8_D_SINGLE_T
    )
    return {"d_c16": True} if c16 else {}


def _emulator_compare(step, bufs, before, where):
    """(codes that differ, scale max rel) of the flushed slots' checkpoint vs kemu (contract P3) run on the
    kernel's input bytes `before`; +0 / -0 codes compare equal."""
    c = lambda t: t.cpu() if torch.is_tensor(t) else t  # noqa: E731
    args = (
        c(step.x),
        c(step.ab),
        c(step.conv_weight),
        before["conv_state"],
        c(step.conv_state_indices),
        c(step.gate_params),
        R.F8(u8(before["state"]).clone(), before["state_scale"].clone()),
        R.F8(u8(before["k_hist"]).clone(), before["k_scale"].clone()),
        R.F8(u8(before["u_hist"]).clone(), before["u_scale"].clone()),
        before["g_hist"],
        c(step.state_indices),
        c(step.ring_start),
        c(step.hist_len),
        c(step.valid_len),
    )
    e = kemu.emulate_step(
        *args, scale=SCALE, seed=c(step.seed), contract=P3, **_kemu_d_kw(step.tokens)
    )
    sidx, hl = step.state_indices.tolist(), step.hist_len.tolist()
    flushed = [sl for sl, p in zip(sidx, hl, strict=False) if sl >= 0 and p >= 9]
    assert flushed
    ec = e["state"].codes[flushed].numpy()
    kc = u8(bufs["state"]).cpu()[flushed].numpy()
    ec, kc = np.where(ec == 0x80, 0, ec), np.where(kc == 0x80, 0, kc)
    mism = int((ec != kc).sum())
    es, ks = (
        e["state"].scale[flushed].double(),
        bufs["state_scale"].cpu()[flushed].double(),
    )
    srel = float(((es - ks).abs() / ks.abs()).max())
    log(
        f"{where}: {len(flushed)} flushed slots, {ec.size} codes, {mism} differ, scale max rel {srel:.2e}"
    )
    return mism, srel


# ------------------------------------------------------------------------------------------------ packed rate
class _RateX2:
    """ra[i], rb[i] = conv.e4m3_rate_x2(a[i], b[i]) (module level: the DSL resolves names in module globals)."""

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        ra: cute.Tensor,
        rb: cute.Tensor,
        n: Int32,
        stream,
    ):
        self.kernel(a, b, ra, rb, n).launch(
            grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, a: cute.Tensor, b: cute.Tensor, ra: cute.Tensor, rb: cute.Tensor, n: Int32
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * 256 + tid
        if i < n:
            ra[i], rb[i] = conv_module.e4m3_rate_x2(a[i], b[i])


def _rate_dens():
    """Stratified den bit patterns over [448 2^-117, FLT_MAX] (the conv quantizer's den range): every binade's first,
    second and last two mantissas plus 4096 random ones (fixed seed), the floor and FLT_MAX; even count."""
    lo = int(np.array([conv_module.E4M3_AMAX_FLOOR], np.float32).view(np.int32)[0])
    top = 0x7F7FFFFF
    rng = np.random.default_rng(20261202)
    parts = [np.array([lo, lo + 1, top - 1, top], np.int64)]
    for e in range(lo >> 23, 255):
        m = np.concatenate(
            [[0, 1, (1 << 23) - 2, (1 << 23) - 1], rng.integers(0, 1 << 23, 4096)]
        )
        parts.append((e << 23) + m)
    bits_ = np.concatenate(parts)
    bits_ = bits_[(bits_ >= lo) & (bits_ <= top)].astype(np.int32)
    return bits_[: bits_.size // 2 * 2]


def test_conv_rate_x2_exact():
    """conv.e4m3_rate_x2 (the vec-4 FP8 quantizer's packed rate) is IEEE 448 / den on both lanes and in both
    pair orders, with unrelated partners (den[i] with den[n-1-i]). The exhaustive sweep (1.98e9 dens) lives in
    this stratified sample (~0.97e6 dens over every binade) catches a
    lane-1-only 1-ulp error (review F5 mutant m1), which the whole-op fixtures miss."""
    from cutlass.cute.runtime import from_dlpack
    import cuda.bindings.driver as cuda

    dens = torch.from_numpy(_rate_dens().view(np.float32)).cuda()
    want = (np.float32(448.0) / dens.cpu().numpy()).view(np.int32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = None
    for name, a, b, wa, wb in (
        ("fwd", dens, dens.flip(0), want, want[::-1]),
        ("swapped", dens.flip(0), dens, want[::-1], want),
    ):
        ra, rb = torch.empty_like(a), torch.empty_like(b)
        args = (
            from_dlpack(a),
            from_dlpack(b),
            from_dlpack(ra),
            from_dlpack(rb),
            Int32(a.numel()),
            stream,
        )
        if fn is None:
            fn = cute.compile(_RateX2(), *args)
        fn(*args)
        torch.cuda.synchronize()
        bad0 = int((ra.cpu().numpy().view(np.int32) != wa).sum())
        bad1 = int((rb.cpu().numpy().view(np.int32) != wb).sum())
        log(
            f"rate_x2 {name}: {a.numel()} dens, lane 0 {bad0} / lane 1 {bad1} mismatches vs IEEE 448 / den"
        )
        assert bad0 == 0 and bad1 == 0, (name, bad0, bad1)


# ------------------------------------------------------------------------------------------------ dispatch: FP8 delta
def test_fp8_plan_delta():
    """FP8 separate plans (select_kernels fp8=True): the separate row of H's bucket in FP8_GATED_NORM_TABLE, norm on
    and off. Norm on: its options (which carry fp8_separate_gdp_update's) and the family row's separate placement, a
    forced placement kept. Norm off: its options without FP8_NORM_ONLY_OPTIONS, no placement. Both add
    fp8_gram_mma_local on DSL >= 4.8; the memo keeps fp8 and 16-bit plans apart. fp8_separate_update (the rules the
    table rows were built with): FP8_SEPARATE_DELTA's conv dicts, the GDP options of fp8_separate_gdp_update,
    inverse_branchless_select from FP8_SEPARATE_ISD_FROM's item count on column_inverse plans. Plans only (no
    kernel)."""
    from flashinfer.gdp_conv_replay_kernels import dispatch

    for arch in ("sm_100", "sm_103"):
        for tokens in range(1, 9):
            isd_from = dispatch.FP8_SEPARATE_ISD_FROM.get(arch, {}).get(tokens)
            gram = (
                {"fp8_gram_mma_local": True}
                if dispatch.fp8_gram_mma_local(arch)
                else {}
            )
            for heads in (8, 20, 80):
                for batch in (
                    1,
                    8,
                    16,
                    32,
                    40,
                    48,
                    63,
                    64,
                    65,
                    96,
                    112,
                    127,
                    128,
                    129,
                    160,
                    512,
                    1024,
                ):
                    items = batch * heads
                    for norm in (None, True, "epilogue_smem_rows"):
                        off = dispatch._select(
                            arch, tokens, batch, heads, False, "banked", norm
                        )
                        on = dispatch._select(
                            arch, tokens, batch, heads, False, "banked", norm, True
                        )
                        assert not on.fused and on.knobs == off.knobs == ()
                        if norm is None:
                            delta = dispatch.fp8_separate_delta(
                                arch, tokens, items, heads
                            )
                            isd = (
                                {"inverse_branchless_select": True}
                                if isd_from is not None
                                and items >= isd_from
                                and off.gdp.get("column_inverse")
                                else {}
                            )
                            conv = (
                                off.conv
                                if delta is None
                                else {
                                    **(delta[0] if delta[0] is not None else off.conv),
                                    **delta[1],
                                }
                            )
                            gdp = {
                                **off.gdp,
                                **dispatch.fp8_separate_gdp_update(arch, tokens),
                                **isd,
                            }
                            assert (conv, gdp) == dispatch.fp8_separate_update(
                                arch, tokens, items, heads, off.conv, off.gdp
                            )
                        tables = dispatch.fp8_gated_norm_tables(arch, tokens, heads)
                        sep = next(
                            r for r in tables["separate"] if r[0] <= items <= r[1]
                        )
                        fam = next(r for r in tables["family"] if r[0] <= items <= r[1])
                        conv = dict(sep[2])
                        gdp = {
                            k: v
                            for k, v in sep[3].items()
                            if k not in dispatch.FP8_TABLE_PLAN_KEYS
                        }
                        if norm is None:
                            gdp = {
                                k: v
                                for k, v in gdp.items()
                                if k not in dispatch.FP8_NORM_ONLY_OPTIONS
                            }
                            assert (on.pdl_trigger, on.norm_grid) == ("none", None)
                            placement = None
                        else:
                            assert (
                                dispatch.fp8_separate_gdp_update(arch, tokens).items()
                                <= gdp.items()
                            )
                            placement = fam[4] if norm is True else norm
                        assert dict(on.conv) == dict(conv), (
                            arch,
                            tokens,
                            batch,
                            heads,
                            norm,
                        )
                        assert dict(on.gdp) == {**gdp, **gram}, (
                            arch,
                            tokens,
                            batch,
                            heads,
                            norm,
                        )
                        assert on.gated_norm == placement, (
                            arch,
                            tokens,
                            batch,
                            heads,
                            norm,
                        )
    assert dispatch.fp8_separate_delta(
        "sm_100", 2, 1159
    ) is None and dispatch.fp8_separate_delta("sm_100", 2, 1160)
    assert dispatch.fp8_separate_delta("sm_103", 2, 6400) is None
    t7 = dispatch._select(
        "sm_100", 7, 128, 80, False, "banked", True, True
    )  # FP8 separate T7 takes isd
    assert t7.gdp.get("inverse_branchless_select") and not dispatch._select(
        "sm_100", 7, 128, 80, False, "banked", True
    ).gdp.get("inverse_branchless_select")
    a = dispatch.select_kernels(2, 64, 80, None, fused=False)
    b = dispatch.select_kernels(2, 64, 80, None, fused=False, fp8=True)
    assert a is dispatch.select_kernels(2, 64, 80, None, fused=False) and a != b


def test_fp8_norm_on_table():
    """FP8_GATED_NORM_TABLE[arch] (FP8_GATED_NORM_TABLE_SM100 / _SM103): the shape of GATED_NORM_TABLE[arch] (the same
    T and head buckets), each of family / knobs / separate covering 1 .. _UNBOUNDED items in order without gaps, knob
    names that fused.py accepts on FP8 builds, no list values (the tables' tuples); FP8 norm-on plans read it and 16-bit
    plans do not (it emptied, every 16-bit plan stands). Plans only."""
    from flashinfer.gdp_conv_replay_kernels import dispatch, fused

    names = (
        set(fused.FusedConvGdpKernel.KNOBS)
        | set(getattr(fused.FusedConvGdpKernel, "FP8_KNOBS", ()))
        | set(dispatch.FP8_TABLE_PLAN_KEYS)
    )
    assert set(dispatch.FP8_GATED_NORM_TABLE) == set(dispatch.GATED_NORM_TABLE)
    for arch, by_t in dispatch.FP8_GATED_NORM_TABLE.items():
        assert set(by_t) == set(dispatch.GATED_NORM_TABLE[arch]), arch
        for tokens, by_b in by_t.items():
            assert (
                set(by_b)
                == set(dispatch.GATED_NORM_TABLE[arch][tokens])
                == set(dispatch.GATED_NORM_HEADS[arch])
            )
            for bucket, tables in by_b.items():
                for field in ("family", "knobs", "separate"):
                    rows = tables[field]
                    assert rows[0][0] == 1 and rows[-1][1] == dispatch._UNBOUNDED, (
                        arch,
                        tokens,
                        bucket,
                        field,
                    )
                    assert all(
                        a[1] + 1 == b[0] for a, b in zip(rows, rows[1:], strict=False)
                    ), (arch, tokens, bucket, field)
                for _, _, knobs in tables["knobs"]:
                    assert set(knobs) <= names, (
                        arch,
                        tokens,
                        bucket,
                        set(knobs) - names,
                    )
                    assert not any(isinstance(v, list) for v in knobs.values()), (
                        arch,
                        tokens,
                        bucket,
                    )
    cells = [
        (arch, t, b, h)
        for arch in ("sm_100", "sm_103")
        for t in (1, 4, 8)
        for b in (1, 64, 512)
        for h in (5, 20, 80)
    ]
    want = {c: dispatch._select(*c, None, "banked", True) for c in cells}
    saved = dict(dispatch.FP8_GATED_NORM_TABLE)
    try:
        dispatch.FP8_GATED_NORM_TABLE.clear()
        assert all(dispatch._select(*c, None, "banked", True) == want[c] for c in cells)
        with pytest.raises(KeyError):
            dispatch._select("sm_100", 4, 64, 20, None, "banked", True, True)
    finally:
        dispatch.FP8_GATED_NORM_TABLE.update(saved)


def test_fp8_table_plan_keys_and_seeds(monkeypatch):
    """FP8_TABLE_PLAN_KEYS in a norm-on table row (fused knob set / separate gdp options) replace the Plan's rule
    fields and leave the knobs / options; seed rows: sm_100 fused_fp8_x_raw_plain and separate fp8_norm_spread
    at T2..T4. Plans only."""
    from flashinfer.gdp_conv_replay_kernels import dispatch

    x = {
        3: ((1, 5120, True),),
        5: ((1, 5120, True),),
        6: ((1, 1280, True),),
        7: ((7241, 28960, False),),
        8: ((1, 5120, True),),
    }
    for tokens in range(1, 9):
        for heads in (5, 20, 80):
            tables = dispatch.fp8_gated_norm_tables("sm_100", tokens, heads)
            for batch in (1, 2, 16, 64, 90, 128, 256, 362, 363, 512):
                items = batch * heads
                k = dict(
                    dispatch._select(
                        "sm_100", tokens, batch, heads, True, "banked", True, True
                    ).knobs
                )
                row = dict(next(r for r in tables["knobs"] if r[0] <= items <= r[1])[2])
                want = next(
                    (v for lo, hi, v in x.get(tokens, ()) if lo <= items <= hi), None
                )
                if want is not None:
                    assert (
                        k.get("fused_fp8_x_raw_plain")
                        == row.get("fused_fp8_x_raw_plain", want)
                        is not None
                    )
                g = dispatch._select(
                    "sm_100", tokens, batch, heads, False, "banked", True, True
                ).gdp
                assert (g.get("fp8_norm_spread") is True) == (2 <= tokens <= 4), (
                    tokens,
                    batch,
                    heads,
                )
    for tokens in range(1, 9):
        assert all(
            "fp8_norm_spread" not in r[3]
            for b in dispatch.FP8_GATED_NORM_TABLE_SM103[tokens].values()
            for r in b["separate"]
        )
    sm = dispatch.FP8_GATED_NORM_TABLE_SM100
    t4 = {b: dict(t) for b, t in sm[4].items()}
    fam, kn, sp = t4[80]["family"], t4[80]["knobs"], t4[80]["separate"]
    monkeypatch.setitem(
        sm,
        4,
        {
            **t4,
            80: dict(
                family=fam,
                knobs=tuple(
                    (
                        lo,
                        hi,
                        {
                            **k,
                            "plan_norm_grid": "flat+pre",
                            "plan_pdl_trigger": "last_end",
                            "plan_work_table": False,
                        },
                    )
                    for lo, hi, k in kn
                ),
                separate=tuple(
                    (
                        lo,
                        hi,
                        c,
                        {**g, "plan_norm_grid": "flat+pre", "plan_pdl_trigger": "none"},
                    )
                    for lo, hi, c, g in sp
                ),
            ),
        },
    )
    dispatch._PLANS.clear()
    f = dispatch._select("sm_100", 4, 64, 80, True, "banked", True, True)
    s = dispatch._select("sm_100", 4, 64, 80, False, "banked", True, True)
    assert (f.norm_grid, f.pdl_trigger, f.work_table) == ("flat+pre", "last_end", False)
    assert (s.norm_grid, s.pdl_trigger, s.work_table) == ("flat+pre", "none", True)
    assert not any(n.startswith("plan_") for n, _ in f.knobs) and not any(
        n.startswith("plan_") for n in s.gdp
    )
    dispatch._PLANS.clear()


@pytest.mark.parametrize(
    "tokens,batch,heads,fused,forced,want",
    [
        (
            1,
            512,
            80,
            False,
            True,
            True,
        ),  # separate T1 above its 320 cap (default no order): caps lifted
        (4, 64, 80, False, False, False),  # separate T4 B64 (default order on): off
        (
            1,
            1400,
            8,
            True,
            True,
            True,
        ),  # fused T1 H8 above its 1254 cap (default no order): caps lifted
        (4, 64, 80, True, False, False),
    ],
)  # fused T4 B64 (default order on): off
def test_fp8_path_order_knob(tokens, batch, heads, fused, forced, want, monkeypatch):
    """The in-kernel order as a per-row tuning field: the separate GDP option fp8_path_order and the fused
    knob fused_fp8_path_order, forced True (caps lifted) / False, give the default plan's bytes (out, state, rings,
    conv state; only the order of the items changes) and build the order as asked."""
    import dataclasses
    from flashinfer.gdp_conv_replay_kernels import (
        dispatch,
        fused as fused_module,
        gdp as gdp_module,
    )

    step = make_step(tokens, batch, heads, seed=7300 + tokens, flush_share=0.5)
    b0 = fp8_bufs(step)
    b1 = {k: v.clone() for k, v in b0.items()}
    o0 = run8(step, b0, fused=fused)
    seen = []
    order = fused_module.FusedConvGdpKernel._fp8_item_order

    def rec(self, *a, **kw):
        order(self, *a, **kw)
        seen.append(self.path_order)

    monkeypatch.setattr(fused_module.FusedConvGdpKernel, "_fp8_item_order", rec)
    select = dispatch.select_kernels

    def sel(*a, **kw):
        p = select(*a, **kw)
        if p.fused:
            return dataclasses.replace(
                p,
                knobs=tuple(
                    sorted({**dict(p.knobs), "fused_fp8_path_order": forced}.items())
                ),
            )
        return dataclasses.replace(p, gdp={**p.gdp, "fp8_path_order": forced})

    monkeypatch.setattr(op_module, "select_kernels", sel)
    o1 = run8(step, b1, fused=fused)
    if fused:
        assert seen and seen[-1] is want, seen
    else:
        ks = [
            k
            for k in gdp_module._KERNELS.values()
            if getattr(k, "fp8_path_order", None) is forced
            and k.tokens == tokens
            and k.grid_ctas == batch * heads
        ]
        assert ks and all(k.path_order is want for k in ks), [
            (k.path_order) for k in ks
        ]
    rows = written_masks(step)[0]
    assert torch.equal(bits(o0)[rows], bits(o1)[rows]), (
        "out differs from the default plan"
    )
    for k in b0:
        assert torch.equal(
            b0[k].contiguous().view(torch.uint8).cpu(),
            b1[k].contiguous().view(torch.uint8).cpu(),
        ), k
    log(
        f"path order knob T{tokens} B{batch} H{heads} fused={fused} forced={forced}: order {want}, identical"
    )


# ------------------------------------------------------------------------------------------------ conv gate prep: log1p
_G_FIN = np.concatenate([np.arange(0x0000, 0x7F80), np.arange(0x8000, 0xFF80)]).astype(
    np.uint16
)  # finite BF16


@pytest.mark.parametrize("tokens,batch,heads", [(2, 128, 80), (1, 600, 8)])
def test_conv_g_log1p(tokens, batch, heads):
    """The FP8 conv's softplus is log1p-accurate ("comp2", _ptx._LOG1P_PRE / _LOG1P_POLY): with A_log = 0 and
    dt_bias = 0, log_alpha = -softplus(x) exactly up to the softplus (ex2.approx(0) = 1), so the op's log_alpha workspace
    on a stratified set of finite BF16 logits x in [-22, 20] (plus 8 values > 20, where softplus = x) is within 2e-6
    relative of float64 softplus (review: <= 9.8e-7 there; the remaining error is the contract's fast exp).
    The old log(1 + e) form fails it (4e-6 near x = -4, 100 % below x ~ -17.3, where it returns 0)."""
    step = make_step(
        tokens, batch, heads, seed=4400 + tokens, padding=False, short=False
    )
    step.gate_params = torch.zeros((2, heads), dtype=torch.float32, device="cuda")
    x_all = (_G_FIN.astype(np.uint32) << 16).view(np.float32)
    keep = (x_all >= -22.0) & (x_all <= 20.0)
    big = np.array(
        [20.125, 21.0, 24.0, 64.0, 1000.0, 3.0e4, 1.0e30, 3.0e38], dtype=np.float32
    )
    n = batch * tokens * heads
    pick = np.sort(x_all[keep])[
        np.linspace(0, keep.sum() - 1, n - len(big)).astype(np.int64)
    ]
    x = np.concatenate([pick, big]).astype(np.float32)
    bits = (x.view(np.uint32) >> 16).astype(np.uint16)  # exact: every x is a BF16 value
    a = (
        torch.from_numpy(bits.view(np.int16).reshape(batch * tokens, heads).copy())
        .cuda()
        .view(torch.bfloat16)
    )
    step.ab[:, 3 * heads : 4 * heads].copy_(a)
    bufs = fp8_bufs(step)
    ws = workspace(step)
    ws.fill_(0xFF)
    run8(step, bufs, ws, **step.layout_kwargs())
    la = (
        op_module._workspace_views(ws, batch, tokens, heads, fp8=True)[2]
        .contiguous()
        .cpu()
        .numpy()
    )
    la = la.reshape(-1).astype(np.float64)
    xd = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    assert np.isfinite(la).all(), "log_alpha workspace not written / non-finite"
    sp = np.where(xd > 20.0, xd, np.log1p(np.exp(np.minimum(xd, 20.0))))
    rel = np.abs(-la - sp) / sp
    worst = int(np.argmax(rel))
    log(
        f"conv_g_log1p T{tokens} B{batch} H{heads}: {n} logits, max rel {rel.max():.3e} at x = {xd[worst]:.6g}"
    )
    assert rel.max() <= 2e-6, (rel.max(), xd[worst], la[worst], sp[worst])


# ------------------------------------------------------------------------------------------------ fused
def _vec8_select(orig):
    """op.select_kernels with the separate plan's conv at 8 channels per thread (the fused conv's split, so the two
    families compute the same K / Q bytes; dispatch rows pick vec 4 at small item counts)."""
    import dataclasses
    from types import MappingProxyType

    def select(*a, **kw):
        plan = orig(*a, **kw)
        if not plan.fused:
            plan = dataclasses.replace(
                plan,
                conv=MappingProxyType({**dict(plan.conv), "channels_per_thread": 8}),
            )
        return plan

    return select


# the fused FP8 kernel's numerics are relaxed (byte identity with the separate pair is NOT
# required): its K / Q / U quantizer scalars are not the separate pair's correctly rounded forms. The fused
# chains judge the fused kernel's own window Q (its test-only Q dump, FusedConvGdpKernel.fp8_q_dump) and K ring by
# the FP8 standard; the separate twin's byte differences are reported (FUSED_DIFFS), and the buffers the relaxation cannot touch
# (conv state, g ring) must stay identical.
FUSED_BYTE_IDENTICAL = False
FUSED_DIFFS = {}
_QDUMP = {}


def _qdump_fresh_u(batch_size, tokens, heads, device):
    key = (batch_size, tokens, heads)
    if key not in _QDUMP:
        _QDUMP[key] = torch.full(
            (batch_size, tokens, heads, 3, 64),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
    return _QDUMP[key]


def _fused_q_run(step, bufs, fused=True):
    """The fused kernel on `bufs` with its Q dump (write_diagnostic_fp32_u=True into a real diagnostic_u). Returns (out, (Q codes
    [B, H, T, 128] uint8, Q scales [B, H, T]))."""
    batch, tokens, heads = step.state_indices.shape[0], step.tokens, step.heads
    fu = _qdump_fresh_u(batch, tokens, heads, step.x.device)
    fu.fill_(float("nan"))
    orig_u, orig_p = op_module._unused_diagnostic_u, op_module.prepare_fused

    def prep(*a, **kw):
        kw["write_diagnostic_fp32_u"] = True
        return orig_p(*a, **kw)

    op_module._unused_diagnostic_u, op_module.prepare_fused = _qdump_fresh_u, prep
    op_module._clear_launchers()
    try:
        out = run8(
            step, bufs, zero_inactive_out=True, fused=fused, scale=SCALE
        )  # SCALE: test_negative_scale flips it
    finally:
        op_module._unused_diagnostic_u, op_module.prepare_fused = orig_u, orig_p
        op_module._clear_launchers()
    q = fu[:, :, :, 0, :33].cpu()
    codes = q[..., :32].contiguous().view(torch.uint8).permute(0, 2, 1, 3).contiguous()
    return out, (codes, q[..., 32].permute(0, 2, 1).contiguous())


def _fused_twin_step(step, bufs):
    """One step: the separate pair (vec 8) on a copy, then the fused kernel on `bufs`. FUSED_BYTE_IDENTICAL: asserts
    every buffer and out bit-identical and returns (out, separate workspace); else only the conv state and
    the g ring must be identical, the other buffers' byte differences are counted in FUSED_DIFFS, and it returns (out,
    the fused kernel's own Q dump)."""
    twin = {k: v.clone() for k, v in bufs.items()}
    ws = workspace(step)
    orig = op_module.select_kernels
    op_module.select_kernels = _vec8_select(orig)
    try:
        out_sep = run8(step, twin, ws, zero_inactive_out=True, fused=False).clone()
    finally:
        op_module.select_kernels = orig
    gdp_kernels.fused.LAST_LAUNCH.clear()
    if FUSED_BYTE_IDENTICAL:
        out = run8(step, bufs, zero_inactive_out=True, fused=True)
    else:
        out, ws = _fused_q_run(step, bufs)
    assert gdp_kernels.fused.LAST_LAUNCH.get("tokens") == step.tokens
    for name in bufs:
        same = torch.equal(bits(u8(bufs[name])), bits(u8(twin[name])))
        if FUSED_BYTE_IDENTICAL or name in ("conv_state", "g_hist"):
            assert same, name
        elif not same:
            FUSED_DIFFS[name] = FUSED_DIFFS.get(name, 0) + int(
                (bits(u8(bufs[name])) != bits(u8(twin[name]))).sum()
            )
    if FUSED_BYTE_IDENTICAL:
        assert torch.equal(bits(out), bits(out_sep)), "out"
    elif not torch.equal(bits(out), bits(out_sep)):
        FUSED_DIFFS["out"] = FUSED_DIFFS.get("out", 0) + int(
            (bits(out) != bits(out_sep)).sum()
        )
    return out, ws


@pytest.mark.parametrize(
    "tokens,stress,batch,heads,steps",
    [
        (8, False, 8, 8, 24),
        (4, True, 8, 8, 24),
        (2, False, 8, 8, 24),
        (1, False, 8, 8, 24),
        (3, False, 8, 8, 16),
        (6, True, 8, 8, 12),
        (8, False, 100, 8, 6),
        (4, True, 100, 8, 6),
        (2, False, 100, 8, 6),  # CLC (> 1 wave of items)
        (8, False, 160, 8, 4),
        (4, False, 160, 8, 4),  # CLC > 2 waves
        (8, False, 8, 80, 4),
    ],
)
def test_fused_chain(tokens, stress, batch, heads, steps):
    """Fused FP8 lockstep chains: every step judged by the FP8 standard on the fused kernel's own K ring / Q dump (g report-only);
    conv state and g ring bit-identical to the separate twin, other byte differences reported (FUSED_BYTE_IDENTICAL)."""
    where = f"fused chain T{tokens} B{batch} H{heads} stress={stress}"
    seed = 2300 + 10 * tokens + batch + heads + 7 * stress
    step = make_step(
        tokens, batch, heads, seed=seed, padding=True, short=True, flush_share=0.5
    )
    g = torch.Generator().manual_seed(seed)
    if stress:
        step.gate_params[0].fill_(-7.0)
    initial = step.mutable()
    if stress:
        initial["state"].mul_(10)
    bufs = fp8_bufs(step, state=initial["state"])
    from fixtures import head_to_op_channels
    from reference import commit

    live = (step.state_indices >= 0).cpu()
    hist = []
    for _ in range(steps):
        draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
        step.x.copy_(head_to_op_channels(draw, step.heads))
        step.ab.copy_(torch.randn(step.ab.shape, generator=g).to(torch.bfloat16))
        if stress:
            step.ab[:, 3 * heads :].fill_(-4.0)
        short = torch.rand((batch,), generator=g) < 1 / 3
        vl = torch.where(
            short,
            torch.randint(1, tokens + 1, (batch,), generator=g),
            torch.full((batch,), tokens),
        )
        step.valid_len.copy_(vl.to(torch.int32))
        step.seed.copy_(
            torch.randint(0, 2**31 - 1, (1,), generator=g, dtype=torch.int64)
        )
        before = {k: v.cpu().clone() for k, v in bufs.items()}
        out, ws = _fused_twin_step(step, bufs)
        hist.append(judge2(step, bufs, out, before, ws))
        accepted = torch.minimum(
            torch.randint(1, tokens + 1, (batch,), generator=g), vl
        ).to(torch.int32)
        accepted = torch.where(live, accepted, 0).to(step.ring_start.device)
        base, hl = commit(step.ring_start, step.hist_len, accepted, step.state_indices)
        step.ring_start.copy_(base)
        step.hist_len.copy_(hl)
    worst = {k: max(r.get(k, 0.0) for r in hist) for k in V21_KEYS}
    log(
        f"{where} {steps} steps, worst: {fmt2(worst)}; KQ_scale_rel_max "
        f"{max(r.get('KQ_scale_rel_max', 0.0) for r in hist):.3g}; byte diffs vs the separate twin {dict(FUSED_DIFFS)}"
    )
    FUSED_DIFFS.clear()
    for i, r in enumerate(hist):
        check2(r, f"{where} step {i}")


# ------------------------------------------------------------------------------------------------ mixed dispatch
# merge gate: the fused kernel and the separate pair share one ring / state contract (fixed K / Q grid K ring: every
# K-ring row on the 1/448 grid, k_scale / q_scale neither read nor written by either; U ring, checkpoint and g ring as
# before), so a pool may see both paths in any order. Each chain runs ONE pool through steps whose path follows
# `pattern` ("alt": True, False, True, ...; "alt_f": False, True, ...; "rand": a seeded draw of None / True / False per
# step; None takes the dispatch's family); every step is judged by the FP8 standard on the bytes the step's kernel read and
# stored (fused steps: its Q dump; separate steps: the workspace Q, demote build).
def _mixed_modes(pattern, steps, seed):
    if pattern == "alt":
        return [i % 2 == 0 for i in range(steps)]
    if pattern == "alt_f":
        return [i % 2 == 1 for i in range(steps)]
    g = torch.Generator().manual_seed(seed + 99)
    # steps 0 / 1 are True / False (both kernels run on the pool whatever the draw); the rest None / True / False
    return [True, False] + [
        (None, True, False)[int(v)]
        for v in torch.randint(0, 3, (steps - 2,), generator=g)
    ]


def _mixed_chain(tokens, batch, heads, steps, *, seed, stress, pattern, scale=None):
    step = make_step(
        tokens, batch, heads, seed=seed, padding=True, short=True, flush_share=0.5
    )
    g = torch.Generator().manual_seed(seed)
    if stress:
        step.gate_params[0].fill_(-7.0)
    initial = step.mutable()
    if stress:
        initial["state"].mul_(10)
    bufs = fp8_bufs(step, state=initial["state"])
    if KQ_HIST_FREE:
        # The shared ring contract: no FP8 kernel reads k_scale, so its contents are poisoned (NaN); the judge takes the
        # implied constant (implied_k_scale). A kernel that still read history k_scale (the fused kernel
        # before f3) fails here.
        bufs["k_scale"].fill_(float("nan"))
    from fixtures import head_to_op_channels
    from reference import commit

    live = (step.state_indices >= 0).cpu()
    hist, ran = [], []
    for mode in _mixed_modes(pattern, steps, seed):
        draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
        step.x.copy_(head_to_op_channels(draw, step.heads))
        step.ab.copy_(torch.randn(step.ab.shape, generator=g).to(torch.bfloat16))
        if stress:
            step.ab[:, 3 * heads :].fill_(-4.0)
        short = torch.rand((batch,), generator=g) < 1 / 3
        vl = torch.where(
            short,
            torch.randint(1, tokens + 1, (batch,), generator=g),
            torch.full((batch,), tokens),
        )
        step.valid_len.copy_(vl.to(torch.int32))
        step.seed.copy_(
            torch.randint(0, 2**31 - 1, (1,), generator=g, dtype=torch.int64)
        )
        before = {k: v.cpu().clone() for k, v in bufs.items()}
        plan = op_module.select_kernels(
            tokens,
            batch,
            heads,
            step.x.device,
            fused=mode,
            hist_layout="canonical",
            fp8=True,
        )
        gdp_kernels.fused.LAST_LAUNCH.clear()
        if plan.fused:
            out, ws = _fused_q_run(step, bufs, fused=mode)
            assert gdp_kernels.fused.LAST_LAUNCH.get("tokens") == tokens
        else:
            ws = workspace(step)
            out = run8(step, bufs, ws, zero_inactive_out=True, fused=mode)
            assert not gdp_kernels.fused.LAST_LAUNCH, (
                "a separate plan launched the fused kernel"
            )
        ran.append(bool(plan.fused))
        hist.append(judge2(step, bufs, out, before, ws))
        accepted = torch.minimum(
            torch.randint(1, tokens + 1, (batch,), generator=g), vl
        ).to(torch.int32)
        accepted = torch.where(live, accepted, 0).to(step.ring_start.device)
        base, hl = commit(step.ring_start, step.hist_len, accepted, step.state_indices)
        step.ring_start.copy_(base)
        step.hist_len.copy_(hl)
    return hist, ran


@pytest.mark.parametrize(
    "tokens,stress,batch,heads,steps,pattern",
    [
        (8, False, 8, 8, 24, "alt"),
        (4, True, 8, 8, 24, "alt_f"),
        (2, False, 8, 8, 24, "alt"),
        (1, False, 8, 8, 24, "alt"),
        (3, False, 8, 8, 12, "alt"),
        (5, True, 8, 8, 12, "alt_f"),
        (6, False, 8, 8, 12, "alt"),
        (7, True, 8, 8, 12, "alt"),
        (8, True, 8, 8, 24, "rand"),
        (4, False, 8, 8, 24, "rand"),
        (1, True, 8, 8, 24, "rand"),
        (8, False, 160, 8, 6, "alt"),
        (4, False, 160, 8, 6, "alt_f"),
        (2, True, 160, 8, 6, "rand"),  # CLC > 2 waves
        (8, False, 8, 80, 4, "alt"),
        (4, False, 12, 80, 6, "rand"),
    ],
)
def test_mixed_chain(tokens, stress, batch, heads, steps, pattern):
    """Merge gate: fused / separate / None steps on ONE pool, every step judged by the FP8 standard (g report-only)."""
    where = f"mixed chain T{tokens} B{batch} H{heads} stress={stress} {pattern}"
    hist, ran = _mixed_chain(
        tokens,
        batch,
        heads,
        steps,
        seed=3300 + 10 * tokens + batch + heads + 7 * stress,
        stress=stress,
        pattern=pattern,
    )
    assert any(ran) and not all(ran), (where, ran)  # both paths ran on the pool
    worst = {k: max(r.get(k, 0.0) for r in hist) for k in V21_KEYS}
    log(f"{where} {steps} steps (fused steps {sum(ran)}), worst: {fmt2(worst)}")
    for i, r in enumerate(hist):
        check2(r, f"{where} step {i} fused={ran[i]}")


def test_negative_scale():
    """A negative attention scale (|scale| <= 1) is accepted on the FP8 path and judged by the FP8 standard
    (std2.conv_value_bound takes |scale|); separate and fused steps on one pool."""
    step = make_step(4, 16, 8, seed=3391, padding=True, short=True, flush_share=0.5)
    bufs = fp8_bufs(step)
    global SCALE
    saved = SCALE
    SCALE = -saved
    try:
        for mode in (False, True, False):
            before = {k: v.cpu().clone() for k, v in bufs.items()}
            if mode:
                out, ws = _fused_q_run(step, bufs)
            else:
                ws = workspace(step)
                out = run8(step, bufs, ws, zero_inactive_out=True, scale=SCALE)
            check2(judge2(step, bufs, out, before, ws), f"negative scale fused={mode}")
    finally:
        SCALE = saved
    log(
        "negative scale: the FP8 standard passes on separate and fused steps (scale = -128^-0.5)"
    )


_L2QV_CHILD = r"""
import sys, torch
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import test_fp8 as TF
from flashinfer.gdp_conv_replay_kernels import gdp_stages
gdp_stages.FP8_L2_QV = sys.argv[3]
TF.op_module._clear_launchers()
outs = {}
for tokens, batch, heads in ((8, 100, 8), (4, 160, 8), (2, 64, 80)):
    step = TF.make_step(tokens, batch, heads, seed=3395 + tokens, padding=True, short=True, flush_share=0.5)
    bufs = TF.fp8_bufs(step)
    ws = TF.workspace(step)
    out = TF.run8(step, bufs, ws, zero_inactive_out=True, fused=False)
    outs[(tokens, batch, heads)] = dict({k: TF.u8(v).cpu() for k, v in bufs.items()}, out=out.cpu())
torch.save(outs, sys.argv[4])
"""


def test_l2qv_discard_matches_demote(tmp_path):
    """The shipped l2qv build ("discard": workspace Q / V dropped from L2 after the reads) gives
    the same out, checkpoint, scales and rings as the "demote" build this module runs (CLC launches, H8 / H80; each in
    its own process: FP8_L2_QV is a trace-time constant)."""
    import subprocess

    res = {}
    for mode in (L2QV_SHIPPED, "demote"):
        path = tmp_path / f"{mode}.pt"
        subprocess.run(
            [
                sys.executable,
                "-c",
                _L2QV_CHILD,
                str(HERE),
                str(HERE.parent),
                mode,
                str(path),
            ],
            check=True,
            env=dict(os.environ),
        )
        res[mode] = torch.load(path)
    for key, got in res[L2QV_SHIPPED].items():
        for name, t in got.items():
            raw = lambda x: x if x.dtype == torch.uint8 else bits(x)  # noqa: E731  (bit patterns: NaN ring slots)
            assert torch.equal(raw(t), raw(res["demote"][key][name])), (key, name)
    log(
        f"l2qv: {L2QV_SHIPPED!r} build == demote build (out, checkpoint, rings) at 3 CLC cells"
    )


def test_flush_range():
    """checkpoint values near 2^124 (scale 2^115, codes up to 448) through a flush. The separate GDP's
    2^8-scaled drain (and the fused kernel with FP8_FUSED_SEP_FORMS) overflows above ~2^120: with GdpStages.FP8_FLUSH_RANGE_GUARD the flushed rows stay finite (codes saturate, scale ~2^119) on both
    paths; without it the limit is documented (op.py) and only logged here."""
    step = make_step(2, 8, 8, seed=3397, padding=False, short=False, flush_share=1.0)
    bufs = fp8_bufs(step)
    bufs["state_scale"].fill_(2.0**115)
    guard = bool(getattr(stages_module.GdpStages, "FP8_FLUSH_RANGE_GUARD", False))
    _, slots, flushed = written_masks(step)
    for mode in (False, True):
        b = {k: v.clone() for k, v in bufs.items()}
        if mode:
            _fused_q_run(step, b)
        else:
            run8(step, b, workspace(step), zero_inactive_out=True)
        sc, cd = b["state_scale"].cpu(), u8(b["state"]).cpu()
        live = (step.state_indices >= 0).cpu()
        rows = step.state_indices.cpu()[live].long()
        finite = bool(torch.isfinite(sc[rows]).all()) and bool(
            ((cd[rows] & 0x7F) != 0x7F).all()
        )
        log(
            f"flush range fused={mode} guard={guard}: flushed checkpoint finite={finite}"
        )
        if guard:
            assert finite, f"fused={mode}: non-finite checkpoint with the range guard"


def test_fused_default_and_regs():
    """FP8: fused=None follows the FP8 table's family here (T3 B1 H80, norm off); a dispatch row with
    fused_conv_engine="registers"
    (B200's T3 B1 H80 row) runs (the SMEM engine) and matches the separate pair."""
    arch = "sm_103" if torch.cuda.get_device_capability() == (10, 3) else "sm_100"
    step = make_step(3, 1, 80, seed=91, flush_share=0.5, padding=False)
    plan = op_module.select_kernels(
        3, 1, 80, step.x.device, fused=True, hist_layout="canonical", fp8=True
    )
    if arch == "sm_100":
        assert dict(plan.knobs).get("fused_conv_engine") == "registers", dict(
            plan.knobs
        )  # (the T3 B1 H80 row)
    bufs = fp8_bufs(step)
    _fused_twin_step(step, bufs)
    assert (
        gdp_kernels.fused.LAST_LAUNCH["knobs"].get("fused_conv_engine", "smem_staged")
        == "smem_staged"
    )
    gdp_kernels.fused.LAST_LAUNCH.clear()
    run8(step, fp8_bufs(step), workspace(step), zero_inactive_out=True, fused=None)
    want = gdp_kernels.dispatch._select(
        arch, 3, 1, 80, None, "canonical", None, True
    ).fused
    assert bool(gdp_kernels.fused.LAST_LAUNCH) == want, (
        f"fused=None on FP8 must follow the dispatch family ({want})"
    )


def test_fp8_fused_flush_min_ct():
    """the fused rows that compile flush_min in (sm_100 T2 / T4, every item count; none on sm_103), and
    the q_full checker rejects a run-time flush_min other than the compiled one. Plans and host only."""
    from flashinfer.gdp_conv_replay_kernels import dispatch, host

    assert [
        t for t in range(1, 9) if dispatch.fp8_fused_flush_min_ct("sm_100", t, 1280)
    ] == [2, 4]
    assert not any(
        dispatch.fp8_fused_flush_min_ct("sm_103", t, 1280) for t in range(1, 9)
    )
    f = host.QCodeMulChecked(lambda *a: "ran", 2, 9)
    assert f(0, 0, 1.0, 9) == "ran"
    with pytest.raises(ValueError):
        f(0, 0, 1.0, 8)


def test_fp8_fused_family():
    """FP8 fused=None, norm on and off: the family row of H's bucket in FP8_GATED_NORM_TABLE (a bucket outside
    FP8_GATED_NORM_OWN_HEADS: the sm_100 plan where it is fused). Fused plans: the bucket's FP8 knob set; norm on with
    the fused placement, norm off without FP8_NORM_ONLY_OPTIONS and no placement. fp8_fused_update (the rules the
    tables were built with: FP8_FUSED_DELTA's knob update, then the FP8 knob rows, in that order) on the H80
    (FP8_FUSED_HEADS) 16-bit fused knob set. 16-bit plans are unaffected. Plans only."""
    from flashinfer.gdp_conv_replay_kernels import dispatch

    for arch in ("sm_100", "sm_103"):
        {"fused_fp8_gram_mma_local": True} if dispatch.fp8_gram_mma_local(
            arch
        ) else {}  # (DSL 4.8)
        for tokens in range(1, 9):
            for heads in (8, 10, 20, 40, 80):
                for batch in (
                    1,
                    8,
                    10,
                    14,
                    15,
                    16,
                    29,
                    60,
                    64,
                    74,
                    75,
                    128,
                    150,
                    160,
                    224,
                    448,
                    512,
                    768,
                    800,
                    960,
                    1024,
                    2048,
                ):
                    items = batch * heads
                    h = dispatch.FP8_FUSED_HEADS
                    k80 = next(
                        k
                        for lo, hi, k in dispatch.fused_knobs(arch, tokens, h)
                        if lo <= items <= hi
                    )
                    for norm in (None, True):
                        # fp8_fused_update: FP8_FUSED_DELTA, then the FP8 knob rows
                        knobs = dict(k80)
                        delta = dispatch.fp8_fused_delta(arch, tokens, items, heads)
                        if delta is not None:
                            knobs = {**knobs, **delta[1]}
                        if (
                            arch in dispatch.FP8_FUSED_EVICT_FIRST_ARCHS
                            and "fused_state_evict_first" not in knobs
                        ):
                            knobs = {**knobs, "fused_state_evict_first": "waves"}
                        w1_off = dispatch.fp8_fused_bal_w1_off(arch, tokens, items)
                        if w1_off is not None:
                            knobs = {**knobs, "fused_fp8_w1_ports_balance_off": w1_off}
                        if dispatch.fp8_fused_flush_min_ct(arch, tokens, items):
                            knobs = {**knobs, "fused_fp8_flush_min_ct": True}
                        if dispatch.fp8_fused_fad(arch, tokens, items):
                            knobs = {**knobs, "fused_fp8_fad": True}
                        if dispatch.fp8_fused_tmem_hoist(arch, tokens, items):
                            knobs = {**knobs, "fused_fp8_tmem_hoist": True}
                        if dispatch.fp8_fused_uscale_early(arch, tokens, items):
                            knobs = {**knobs, "fused_fp8_u_scale_early": True}
                        phase = dispatch.fp8_fused_phase(arch, tokens, items, heads)
                        if phase is not None:
                            knobs = {**knobs, "fused_fp8_phase": phase}
                            roles = dispatch.fp8_fused_phase_roles(arch, tokens, items)
                            if roles is not None:
                                knobs = {**knobs, "fused_fp8_phase_roles": roles}
                        fix = dispatch.fp8_fused_48_spill_fix(
                            arch, tokens, items, norm is not None
                        )
                        if fix is not None:
                            knobs = {**knobs, **fix}  # (DSL 4.8 spill rows)
                        small = dispatch.fp8_fused_small_b(
                            arch, tokens, items, norm is not None, heads
                        )
                        if small is not None:
                            knobs = {**knobs, **small}  # (below about one wave)
                        assert (
                            dispatch.fp8_fused_update(
                                arch, tokens, items, heads, k80, norm is not None
                            )
                            == knobs
                        )
                        p = dispatch._select(
                            arch, tokens, batch, heads, None, "banked", norm, True
                        )
                        f = dispatch._select(
                            arch, tokens, batch, heads, True, "banked", norm, True
                        )
                        # a head bucket outside FP8_GATED_NORM_OWN_HEADS takes the sm_100 plan where it is fused
                        own = dispatch.FP8_GATED_NORM_OWN_HEADS.get(arch)
                        t_arch = (
                            arch
                            if own is None
                            or dispatch.gated_norm_heads(heads, arch) in own
                            else "sm_100"
                        )
                        g = (
                            {"fused_fp8_gram_mma_local": True}
                            if dispatch.fp8_gram_mma_local(t_arch)
                            else {}
                        )
                        tables = dispatch.fp8_gated_norm_tables(t_arch, tokens, heads)
                        fam = next(r for r in tables["family"] if r[0] <= items <= r[1])
                        want, placement = fam[2], (fam[3] if norm is not None else None)
                        if t_arch != arch and not want:
                            own_t = dispatch.fp8_gated_norm_tables(arch, tokens, heads)
                            want = next(
                                r for r in own_t["family"] if r[0] <= items <= r[1]
                            )[2]
                        drop = set(dispatch.FP8_TABLE_PLAN_KEYS) | (
                            dispatch.FP8_NORM_ONLY_OPTIONS if norm is None else set()
                        )
                        knobs = {
                            k: v
                            for k, v in next(
                                k for lo, hi, k in tables["knobs"] if lo <= items <= hi
                            ).items()
                            if k not in drop
                        }
                        assert p.fused == want, (arch, tokens, batch, heads, norm)
                        assert dict(f.knobs) == {**knobs, **g}, (
                            arch,
                            tokens,
                            batch,
                            heads,
                            norm,
                        )
                        assert f.gated_norm == placement, (
                            arch,
                            tokens,
                            batch,
                            heads,
                            norm,
                        )
    assert dispatch.fp8_fused_default(
        "sm_100", 4, 980, 20
    ) and not dispatch.fp8_fused_default("sm_100", 4, 981, 20)
    assert dispatch.fp8_fused_default(
        "sm_100", 4, 1040, 40
    ) and not dispatch.fp8_fused_default("sm_100", 4, 1041, 20)
    assert dispatch.fp8_fused_default(
        "sm_100", 4, 1600, 80
    ) and not dispatch.fp8_fused_default("sm_100", 4, 1201, 40)
    assert dispatch.fp8_fused_default(
        "sm_100", 4, 1184, 40
    ) and not dispatch.fp8_fused_default("sm_100", 4, 1185, 40)
    assert dispatch.fp8_fused_default(
        "sm_100", 4, 1185, 60
    ) and not dispatch.fp8_fused_default("sm_100", 4, 1121, 39)
    for tokens in (
        5,
        6,
        7,
        8,
    ):  # up to one wave (592 slots) at every H, then the separate pair to 720
        assert dispatch.fp8_fused_default(
            "sm_100", tokens, 592, 8
        ) and not dispatch.fp8_fused_default("sm_100", tokens, 593, 8)
        assert not dispatch.fp8_fused_default(
            "sm_100", tokens, 720, 80
        ) and dispatch.fp8_fused_default("sm_100", tokens, 721, 8)
    assert dispatch.fp8_fused_default(
        "sm_100", 6, 2240, 8
    ) and not dispatch.fp8_fused_default("sm_100", 6, 2241, 80)
    # T6 at exactly 2560 items: separate at H8 / H16 / H20, fused at H10 and from 21 heads; 2561 fused at every H.
    assert [
        dispatch.fp8_fused_default("sm_100", 6, 2560, h)
        for h in (8, 10, 16, 20, 21, 40, 80)
    ] == [False, True, False, False, True, True, True]
    assert dispatch.fp8_fused_default(
        "sm_100", 6, 2561, 8
    ) and dispatch.fp8_fused_default("sm_100", 6, 2560)
    assert dispatch.fp8_fused_default(
        "sm_100", 5, 880, 8
    ) and not dispatch.fp8_fused_default("sm_100", 5, 881, 40)
    assert dispatch.fp8_fused_default(
        "sm_100", 5, 1120, 80
    ) and not dispatch.fp8_fused_default("sm_100", 5, 1120, 40)
    for tokens in (7, 8):
        assert dispatch.fp8_fused_default(
            "sm_100", tokens, 1184, 8
        ) and not dispatch.fp8_fused_default("sm_100", tokens, 1185, 80)
    assert dispatch.fp8_fused_default(
        "sm_100", 2, 1184, 8
    ) and not dispatch.fp8_fused_default("sm_100", 2, 1185, 20)
    assert dispatch.fp8_fused_default(
        "sm_100", 2, 1600, 40
    ) and not dispatch.fp8_fused_default("sm_100", 2, 1601, 80)
    assert dispatch.fp8_fused_default(
        "sm_100", 4, 35840
    ) and not dispatch.fp8_fused_default("sm_100", 4, 35839)
    assert dispatch.fp8_fused_default(
        "sm_100", 1, 1280, 8
    ) and not dispatch.fp8_fused_default("sm_100", 1, 1281, 8)
    assert dispatch.fp8_fused_default(
        "sm_100", 1, 3840, 80
    ) and not dispatch.fp8_fused_default("sm_100", 1, 3839, 8)
    assert dispatch.fp8_fused_default(
        "sm_100", 5, 8960
    ) and not dispatch.fp8_fused_default("sm_100", 5, 8959)
    assert dispatch.fp8_fused_default(
        "sm_100", 7, 10240, 80
    ) and not dispatch.fp8_fused_default("sm_100", 7, 10239, 41)
    # T7 below 10240 items: 6400..8959 up to 20 heads, 8960..10239 up to 40 heads (most heads)
    assert dispatch.fp8_fused_default(
        "sm_100", 7, 6400, 20
    ) and dispatch.fp8_fused_default("sm_100", 7, 8959, 8)
    assert not dispatch.fp8_fused_default(
        "sm_100", 7, 6399, 8
    ) and not dispatch.fp8_fused_default("sm_100", 7, 6400, 21)
    assert dispatch.fp8_fused_default(
        "sm_100", 7, 8960, 40
    ) and dispatch.fp8_fused_default("sm_100", 7, 10239, 40)
    assert not dispatch.fp8_fused_default("sm_100", 7, 8960, 41)
    # T2 (with the split form) from 20480 items
    assert dispatch.fp8_fused_default(
        "sm_100", 2, 20480, 8
    ) and not dispatch.fp8_fused_default("sm_100", 2, 20479, 80)
    assert dispatch.fp8_fused_default(
        "sm_100", 8, 7680
    ) and not dispatch.fp8_fused_default("sm_100", 8, 7679)
    assert not dispatch.fp8_fused_default("sm_103", 4, 80)
    assert (
        dispatch.fp8_fused_phase("sm_100", 8, 7680) == "split"
        and dispatch.fp8_fused_phase("sm_100", 8, 7679) is None
    )
    assert (
        dispatch.fp8_fused_phase("sm_100", 4, 35840) == "switch"
        and dispatch.fp8_fused_phase("sm_100", 4, 35839) is None
    )
    assert (
        dispatch.fp8_fused_phase("sm_100", 6, 7680) == "split"
        and dispatch.fp8_fused_phase("sm_100", 6, 7679) is None
    )
    assert (
        dispatch.fp8_fused_phase("sm_100", 1, 7680) == "split"
        and dispatch.fp8_fused_phase("sm_100", 1, 7679) is None
    )
    # T1 7680..8959 from 10 heads (least heads), from 8960 at every H
    assert (
        dispatch.fp8_fused_phase("sm_100", 1, 7680, 10) == "split"
        and dispatch.fp8_fused_phase("sm_100", 1, 8959, 8) is None
    )
    assert dispatch.fp8_fused_phase("sm_100", 1, 8960, 8) == "split"
    assert (
        dispatch.fp8_fused_phase("sm_100", 5, 8960) == "split"
        and dispatch.fp8_fused_phase("sm_100", 7, 8959) is None
    )
    assert (
        dispatch.fp8_fused_phase("sm_100", 7, 8960) == "split"
        and dispatch.fp8_fused_phase("sm_100", 2, 20479) is None
    )
    assert (
        dispatch.fp8_fused_phase("sm_100", 2, 20480, 8) == "split"
        and dispatch.fp8_fused_phase("sm_100", 3, 20480) is None
    )
    assert dispatch.fp8_fused_phase("sm_103", 8, 40960) is None
    # the phase form per role (FP8_FUSED_PHASE_ROLES): T4 switch on the math warps only from 35840 items, T5 / T6 split
    # on W1 + math at 8960..15360 / from 7680 (the FP8_FUSED_PHASE starts); elsewhere every role (None)
    roles = dispatch.fp8_fused_phase_roles
    assert roles("sm_100", 4, 35840) == roles("sm_100", 4, 327680) == ("math",)
    assert roles("sm_100", 4, 35839) is None
    assert roles("sm_100", 5, 8960) == roles("sm_100", 5, 15360) == ("w1", "math")
    assert roles("sm_100", 5, 8959) is None and roles("sm_100", 5, 15361) is None
    assert roles("sm_100", 6, 7680) == roles("sm_100", 6, 327680) == ("w1", "math")
    assert roles("sm_100", 6, 7679) is None and roles("sm_103", 4, 40960) is None
    assert all(roles("sm_100", t, 20480) is None for t in (1, 2, 3, 7, 8))
    for tokens, batch, want in (
        (4, 512, ("math",)),
        (5, 128, ("w1", "math")),
        (5, 192, ("w1", "math")),
        (5, 193, None),
        (6, 1024, ("w1", "math")),
        (8, 512, None),
    ):
        for norm in (None, True):
            plan = dispatch._select(
                "sm_100", tokens, batch, 80, None, "banked", norm, True
            )
            knobs = dict(plan.knobs)
            assert knobs.get("fused_fp8_phase") is not None, (tokens, batch, norm)
            assert knobs.get("fused_fp8_phase_roles") == want, (tokens, batch, norm)
    # T4 81..160 items with the norm: W0's history loads before its gate tables, U-row scales at the item top
    lf = dict(fused_fp8_u_scale_early_nt=True, fused_fp8_w0_loads_first=True)
    assert (
        dispatch.fp8_fused_small_b("sm_100", 4, 160, True) == lf
        and dispatch.fp8_fused_small_b("sm_100", 4, 81, True) == lf
    )
    assert (
        dispatch.fp8_fused_small_b("sm_100", 4, 161, True) is None
        and dispatch.fp8_fused_small_b("sm_100", 4, 160, False) is None
    )
    # T4 up to 80 items with the norm, up to 20 heads (most heads): pw2 plus the 81..160 update; else pw2 alone
    pw2 = dict(fused_prewait_history_max_waves=2)
    assert dispatch.fp8_fused_small_b("sm_100", 4, 80, True, 20) == {**pw2, **lf}
    assert dispatch.fp8_fused_small_b("sm_100", 4, 1, True, 8) == {**pw2, **lf}
    assert (
        dispatch.fp8_fused_small_b("sm_100", 4, 80, True, 21) == pw2
        and dispatch.fp8_fused_small_b("sm_100", 4, 80, False, 8) == pw2
    )
    # T3 to 400 items, T8 161..320 items with the norm
    assert (
        dispatch.fp8_fused_small_b("sm_100", 3, 400, True) == pw2
        and dispatch.fp8_fused_small_b("sm_100", 3, 401, True) is None
    )
    pw2m = dict(
        fused_prewait_history_max_waves=2, fused_prewait_history_on_math_warp=True
    )
    assert (
        dispatch.fp8_fused_small_b("sm_100", 8, 320, True) == pw2m
        and dispatch.fp8_fused_small_b("sm_100", 8, 321, True) is None
    )
    assert (
        dispatch.fp8_fused_small_b("sm_100", 8, 160, False) == pw2m
        and dispatch.fp8_fused_small_b("sm_100", 8, 161, False) is None
    )
    # separate GDP: fp8_history_after_wait on every FP8 separate plan at T4 / T5 / T7 / T8 (it acts on launches of more
    # than 1.25 and at most 2 waves only), not at T6
    for tokens in range(1, 9):
        gdp = dict(
            dispatch._select("sm_100", tokens, 12, 80, False, "banked", True, True).gdp
        )
        assert gdp.get("fp8_history_after_wait", False) == (tokens in (4, 5, 7, 8)), (
            tokens
        )
    assert "fp8_history_after_wait" not in dict(
        dispatch._select("sm_100", 5, 12, 80, False, "banked", True).gdp
    )


def test_fp8_row_heads(monkeypatch):
    """The optional head bounds of FP8_FUSED_ITEMS (third / fourth field), FP8_FUSED_PHASE (fourth / fifth) and
    FP8_FUSED_SMALL_B (fifth / sixth) rows: least / most head count, None = no bound, heads=None = any row; first match
    wins (the plans read FP8_GATED_NORM_TABLE, built with these rows). Helpers only (synthetic rows)."""
    from flashinfer.gdp_conv_replay_kernels import dispatch

    U = dispatch._UNBOUNDED
    pw2 = dict(fused_prewait_history_max_waves=2)
    lf = dict(fused_fp8_u_scale_early_nt=True, fused_fp8_w0_loads_first=True)
    monkeypatch.setitem(
        dispatch.FP8_FUSED_ITEMS,
        "sm_100",
        {
            7: ((1, 592), (7680, 10239, None, 20), (10240, U)),
            6: ((2560, 4095, 10), (4096, U)),
            4: ((1121, 1184, 40, 64),),
        },
    )
    monkeypatch.setitem(
        dispatch.FP8_FUSED_PHASE,
        "sm_100",
        {1: ((7680, U, "split", 20),), 7: ((7680, U, "split", None, 16),)},
    )
    monkeypatch.setitem(
        dispatch.FP8_FUSED_SMALL_B,
        "sm_100",
        {
            4: (
                (1, 80, True, {**pw2, **lf}, None, 8),
                (1, 80, None, pw2),
                (81, 160, True, lf, 10),
            )
        },
    )
    monkeypatch.setattr(dispatch, "_PLANS", {})
    d, ph, sb = (
        dispatch.fp8_fused_default,
        dispatch.fp8_fused_phase,
        dispatch.fp8_fused_small_b,
    )
    # FP8_FUSED_ITEMS: most heads only (None least), least only, both
    assert (
        d("sm_100", 7, 7680, 8)
        and d("sm_100", 7, 10239, 20)
        and not d("sm_100", 7, 7680, 21)
    )
    assert (
        d("sm_100", 7, 7680)
        and d("sm_100", 7, 10240, 80)
        and not d("sm_100", 7, 7679, 8)
    )
    assert (
        not d("sm_100", 6, 2560, 8)
        and d("sm_100", 6, 2560, 10)
        and d("sm_100", 6, 4096, 8)
    )
    assert (
        d("sm_100", 4, 1160, 40)
        and d("sm_100", 4, 1160, 64)
        and not d("sm_100", 4, 1160, 20)
    )
    assert not d("sm_100", 4, 1160, 80)
    # FP8_FUSED_PHASE
    assert (
        ph("sm_100", 1, 7680, 20) == "split"
        and ph("sm_100", 1, 7680, 8) is None
        and ph("sm_100", 1, 7680) == "split"
    )
    assert ph("sm_100", 7, 7680, 16) == "split" and ph("sm_100", 7, 7680, 20) is None
    # FP8_FUSED_SMALL_B: the head-bounded row first, then the any-H row
    assert (
        sb("sm_100", 4, 80, True, 8) == {**pw2, **lf}
        and sb("sm_100", 4, 80, True, 10) == pw2
    )
    assert sb("sm_100", 4, 80, False, 8) == pw2 and sb("sm_100", 4, 80, True) == {
        **pw2,
        **lf,
    }
    assert (
        sb("sm_100", 4, 160, True, 10) == lf and sb("sm_100", 4, 160, True, 8) is None
    )
    # fp8_fused_update takes the small-B rows at the call's H
    for heads, batch, want in ((8, 10, True), (10, 8, False)):
        knobs = dispatch.fp8_fused_update("sm_100", 4, batch * heads, heads, {}, True)
        assert (
            knobs.get("fused_fp8_w0_loads_first", False) == want
            and knobs.get("fused_prewait_history_max_waves") == 2
        )


@pytest.mark.parametrize(
    "form,roles",
    [
        ("switch", None),
        ("split", None),
        ("switch", ("math",)),
        ("split", ("w1", "math")),
        ("split", ("w0",)),
    ],
)
@pytest.mark.parametrize("tokens,batch,heads", [(1, 96, 8), (4, 96, 8), (8, 96, 8)])
def test_fp8_fused_phase_bytes(tokens, batch, heads, form, roles, monkeypatch):
    """FP8 fused phase forms (knob fused_fp8_phase; dispatch.FP8_FUSED_PHASE), on every role or only on some
    (knob fused_fp8_phase_roles; dispatch.FP8_FUSED_PHASE_ROLES): the same checkpoint, scales, rings and out rows as the
    same fused plan without the form (flush and non-flush items, padding and short drafts). 768 items: more than the
    resident slots, so the in-kernel path order is on and the form is in effect."""
    import dataclasses

    step = make_step(tokens, batch, heads, seed=60 + tokens, flush_share=0.5)
    ref, new = fp8_bufs(step), fp8_bufs(step)
    monkeypatch.setattr(
        op_module, "_LAUNCHERS", {}
    )  # the full path (LAST_LAUNCH) for both calls
    out_ref = run8(step, ref, workspace(step), fused=True)
    assert "fused_fp8_phase" not in dict(gdp_kernels.fused.LAST_LAUNCH["knobs"])
    orig = op_module.select_kernels

    def select(*a, **kw):
        plan = orig(*a, **kw)
        if not plan.fused:
            return plan
        knobs = {**dict(plan.knobs), "fused_fp8_phase": form}
        if roles is not None:
            knobs["fused_fp8_phase_roles"] = roles
        return dataclasses.replace(plan, knobs=tuple(sorted(knobs.items())))

    monkeypatch.setattr(op_module, "select_kernels", select)
    monkeypatch.setattr(op_module, "_LAUNCHERS", {})
    out_new = run8(step, new, workspace(step), fused=True)
    assert dict(gdp_kernels.fused.LAST_LAUNCH["knobs"])["fused_fp8_phase"] == form
    assert (
        dict(gdp_kernels.fused.LAST_LAUNCH["knobs"]).get("fused_fp8_phase_roles")
        == roles
    )
    assert gdp_kernels.fused.LAST_LAUNCH["fp8_phase"] == form
    for name in ref:
        assert torch.equal(bits(ref[name]), bits(new[name])), name
    t = torch.arange(step.tokens, device=step.valid_len.device)
    rows = (
        (t[None, :] < step.valid_len[:, None]) & (step.state_indices >= 0)[:, None]
    ).cpu()
    assert torch.equal(bits(out_ref)[rows], bits(out_new)[rows])


@pytest.mark.slow
def test_fp8_fused_raw_v_after_flush(monkeypatch):
    """W1's V conv of a live flush item (sRawV reads) is ordered before the next item's raw-V TMA (fused._v_tma_flush_guard,
    FusedConvGdpKernel.FP8_V_FLUSH_ORDER / _T: on flush items math warp 2 commits r_done[1], so W0's r_done[1] wait does not
    order it). Plans where the raw-V TMA is ahead of the retire (fused_fp8_v_tma_after_retire off: the dispatched T4
    rows from 35840 items, T2 from 20480) take the guard. CUDA-graph replays at T4 H8 B2048 (16384 items, path order on) with the raw-V TMA ahead of the retire --
    the one item loop, the "switch" form and the "switch" form with a code-placement pad, interleaved in a shuffled
    order, 8000 rounds, each replay from restored buffers after an L2 write flush -- store the bytes of the first
    replay every time. Without the guard about 1 in 1000 to 1 in 2000 of the "switch" replays here (about 1 % in
    stress runs) stored one flush item's token-3 conv-state row, U and out from the next item's raw V;
    the one item loop about 1 in 20000. About 2 minutes (slow)."""
    import dataclasses
    import random

    # (B200: the dispatched T4 B512 H80 plan is such a row. B300 dispatches the separate pair there; the stress below
    # forces its own fused knobs, so it runs on both.)
    if gdp_kernels.dispatch.device_arch(torch.device("cuda")) == "sm_100":
        plan = op_module.select_kernels(
            4, 512, 80, torch.device("cuda"), fp8=True, gated_norm=True
        )
        assert (
            plan.fused and dict(plan.knobs).get("fused_fp8_v_tma_after_retire") is False
        )
    step = make_step(4, 2048, 8, seed=62, flush_share=0.3, padding=False, short=False)
    orig = op_module.select_kernels
    extra = {}

    def select(*a, **kw):
        p = orig(*a, **kw)
        knobs = {**dict(p.knobs), "fused_fp8_v_tma_after_retire": False, **extra}
        return dataclasses.replace(p, knobs=tuple(sorted(knobs.items())))

    monkeypatch.setattr(op_module, "select_kernels", select)
    monkeypatch.setattr(op_module, "_LAUNCHERS", {})
    initial = fp8_bufs(step)
    bufs = {k: v.clone() for k, v in initial.items()}
    ws = workspace(step)
    out = torch.zeros(
        (step.state_indices.shape[0], step.tokens, step.heads, 64),
        dtype=torch.bfloat16,
        device="cuda",
    )
    args = step.args({k: v for k, v in bufs.items() if k not in SCALES})

    def call():
        gdp_kernels.gdp_conv_replay(
            *args,
            scale=SCALE,
            out=out,
            hist_layout="canonical",
            state_scale=bufs["state_scale"],
            u_scale=bufs["u_scale"],
            workspace=ws,
            fused=True,
            stochastic_rounding="shared_value",
        )

    flush = torch.empty(64 << 20, dtype=torch.int32, device="cuda")

    def restore():
        for n, t in bufs.items():
            t.copy_(initial[n])
        out.zero_()
        flush.fill_(1)  # an L2 write flush (256 MiB) before every replay

    forms = {
        "loop": {},
        "switch": {"fused_fp8_phase": "switch"},
        "switch_pad1": {"fused_fp8_phase": "switch", "cp_layout_pad": 1},
    }
    graphs = {}
    for name, knobs in forms.items():
        extra.clear()
        extra.update(knobs)
        op_module._LAUNCHERS.clear()  # a new launch plan per form (the launcher keeps the last validated plan)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            call()
        torch.cuda.current_stream().wait_stream(stream)
        kernel_cls = gdp_kernels.fused.FusedConvGdpKernel
        order = kernel_cls.FP8_V_FLUSH_ORDER_T.get(
            step.tokens, kernel_cls.FP8_V_FLUSH_ORDER
        )
        assert gdp_kernels.fused.LAST_LAUNCH["fp8_v_after_flush"] == order
        assert gdp_kernels.fused.LAST_LAUNCH["fp8_phase"] == knobs.get(
            "fused_fp8_phase"
        )
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            call()
    raw = lambda t: u8(t).contiguous().view(torch.uint8)  # noqa: E731
    restore()
    graphs["loop"].replay()
    ref = {n: raw(t).clone() for n, t in bufs.items()}
    ref_out = raw(out).clone()
    rng = random.Random(62)
    bad = {name: [] for name in graphs}
    order = list(graphs)
    for rep in range(8000):
        rng.shuffle(order)
        for name in order:
            restore()
            graphs[name].replay()
            diff = [n for n in bufs if not torch.equal(raw(bufs[n]), ref[n])]
            if not torch.equal(raw(out), ref_out):
                diff.append("out")
            if diff:
                bad[name].append((rep, diff))
    torch.cuda.synchronize()
    assert not any(bad.values()), {name: (len(b), b[:4]) for name, b in bad.items()}


def test_fp8_fused_phase_needs_order(monkeypatch):
    """A phase form needs the in-kernel path order: at 320 items (no CLC, so no path order) and no caller table the
    fused kernel runs the one item loop even when the plan asks for "split"."""
    import dataclasses

    step = make_step(1, 40, 8, seed=61, flush_share=0.5)
    orig = op_module.select_kernels

    def select(*a, **kw):
        plan = orig(*a, **kw)
        return dataclasses.replace(
            plan,
            knobs=tuple(
                sorted({**dict(plan.knobs), "fused_fp8_phase": "split"}.items())
            ),
        )

    monkeypatch.setattr(op_module, "select_kernels", select)
    monkeypatch.setattr(op_module, "_LAUNCHERS", {})
    bufs = fp8_bufs(step)
    run8(step, bufs, workspace(step), fused=True)
    assert dict(gdp_kernels.fused.LAST_LAUNCH["knobs"])["fused_fp8_phase"] == "split"
    assert gdp_kernels.fused.LAST_LAUNCH["fp8_phase"] is None


# ------------------------------------------------------------------------------------------------ validation
def test_validation():
    step = make_step(4, 8, seed=11, flush_share=0.5)
    bufs = fp8_bufs(step)
    with pytest.raises(
        TypeError, match="k_scale"
    ):  # K rows are on the fixed grid: no K scale tensor
        run8(step, bufs, k_scale=bufs["k_scale"])
    for name in (
        "work_table",
        "pdl_trigger",
        "norm_grid",
    ):  # private options (op._fp8_private_options)
        with pytest.raises(TypeError, match=name):
            args = step.args({k: v for k, v in bufs.items() if k not in SCALES})
            gdp_kernels.gdp_conv_replay(
                *args,
                scale=SCALE,
                state_scale=bufs["state_scale"],
                u_scale=bufs["u_scale"],
                hist_layout="canonical",
                **{name: None},
            )
    with pytest.raises(ValueError, match="fp8_scale_fit"):
        run8(step, bufs, fp8_scale_fit="ls")
    with pytest.raises(ValueError, match="float8_e4m3fn k_hist"):
        run8(step, dict(bufs, k_hist=step.k_hist.clone()))
    with pytest.raises(ValueError, match="u_scale"):
        run8(step, dict(bufs, u_scale=None))
    with pytest.raises(ValueError, match="u_scale"):
        run8(step, dict(bufs, u_scale=bufs["u_scale"].double()))
    with pytest.raises(ValueError, match="u_scale"):
        run8(step, dict(bufs, u_scale=bufs["u_scale"][..., :2]))
    with pytest.raises(ValueError, match="float8_e4m3fn u_hist"):
        run8(step, dict(bufs, u_hist=step.u_hist.clone()))
    with pytest.raises(ValueError):
        b16 = step.mutable()
        args = step.args(b16)
        gdp_kernels.gdp_conv_replay(
            *args, scale=SCALE, hist_layout="canonical", u_scale=bufs["u_scale"]
        )
    with pytest.raises(ValueError, match="u_scale"):
        run8(step, dict(bufs, u_scale=None), fused=True)
    with pytest.raises(ValueError, match="u_scale"):
        run8(step, dict(bufs, u_scale=bufs["u_scale"][..., :2]), fused=True)
    log(
        "validation: removed / private keywords, u_scale, fp8_scale_fit, K- and U-ring dtype errors (separate and "
        "fused)"
    )


def teardown_module(module):
    out = os.environ.get("F8P2_LOG")
    if out:
        with open(out, "a") as f:
            f.write("\n".join(LOG) + "\n")
