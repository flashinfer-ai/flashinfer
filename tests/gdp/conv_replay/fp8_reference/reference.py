# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 reference of `gdp_conv_replay` on the FP8 path (CPU): tests/reference.py's step with the FP8 storage contract.

Arithmetic is FP64; values are rounded only where the op stores them, under a storage `Contract`:

  checkpoint (flush)   E4M3 codes + one FP32 scale per dv row (64 per head): quant.quantize_rows(norm=True) with SR
                       (the launch's shared 32-bit seed word) or RN, and the decode-scale fit `state_fit`
  K history / window   E4M3 RNE + one FP32 scale per 128-key row ("e4m3"), or the constant grid fl32(1/448)
                       ("e4m3_fixed": L2-normalized rows need no row amax)
  Q buffer             as K; with q_full the codes are those of the unit q and the stored rows decode with the
                       per-layer constant q_grid_scale(scale)
  V buffer             FP16
  U history            E4M3 RNE + one FP32 scale per 64-wide dv row
  g history, beta, log_alpha   FP32;  out   BF16

On a flush the window starts from the STORED checkpoint (decoded: scale x code value, exact), as the kernels do.
Within the window the delta-rule corrections U are used unrounded (the kernel's in-step solve); only the U history
store is rounded. Every stored FP8 tensor is an `F8` (codes uint8, scale float32). The matmuls need no modelling here:
the reference uses the exact decoded operands; the kernels' accumulation is judged by the bounds in standard.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import quant

DK, DV, NU, WIDTH = 128, 64, 3, 4
CONV_POS_OFFSET = WIDTH - 1
EPS = 1e-6


@dataclass
class F8:
    """A stored E4M3 tensor: codes [..., n] uint8 and one FP32 scale per row [...]."""

    codes: torch.Tensor
    scale: torch.Tensor

    def decoded(self):
        return torch.from_numpy(
            quant.decode_rows(self.codes.numpy(), self.scale.numpy())
        )

    def clone(self):
        return F8(self.codes.clone(), self.scale.clone())

    def __getitem__(self, idx):
        return F8(self.codes[idx], self.scale[idx])

    def __setitem__(self, idx, other):
        self.codes[idx] = other.codes
        self.scale[idx] = other.scale

    @property
    def shape(self):
        return self.codes.shape


def decoded(t):
    """FP64 values of a stored tensor (F8 or a float tensor)."""
    return t.decoded() if isinstance(t, F8) else t.double()


STATE_CODECS = ("e4m3_sr", "e4m3_rn")
ROW_CODECS = ("fp16", "e4m3", "e4m3_fixed")
KQ_FIXED_SCALE = np.float32(1.0 / 448.0)


def q_grid_scale(scale):
    """The FP32 row scale of every stored Q row whose codes are unit-q codes on the full E4M3 range:
    fl32(fl32(scale) x fl32(1/448)) (one FP32 multiply in the kernels)."""
    return np.float32(np.float32(scale) * KQ_FIXED_SCALE)


def quantize_rows_fixed(x):
    """(codes uint8 [..., n], scales FP32 [...] = fl32(1/448)) of FP64 rows x on the constant grid: RNE(fl32(x 448))."""
    x = np.asarray(x, np.float64)
    codes = quant.e4m3.rn_bits((x * 448.0).astype(np.float32))
    return codes, np.full(x.shape[:-1], KQ_FIXED_SCALE, np.float32)


@dataclass(frozen=True)
class Contract:
    """Storage contract. state: checkpoint codec (state_norm: apply the decode-scale fit state_fit, "norm" or "lsq");
    kq: K history / K window / Q buffer; u: U history; v: V buffer; q_full: Q codes of the unit q (kq "e4m3_fixed")."""

    state: str = "e4m3_sr"
    state_norm: bool = True
    kq: str = "e4m3"
    u: str = "e4m3"
    v: str = "fp16"
    q_full: bool = False
    state_fit: str = "norm"

    def __post_init__(self):
        assert (
            self.state in STATE_CODECS
            and self.kq in ROW_CODECS
            and self.u in ROW_CODECS
        ), self
        assert not self.q_full or self.kq == "e4m3_fixed", self
        assert self.v in ("fp32", "fp16", "bf16"), self
        assert self.state_fit in ("norm", "lsq"), self


FP8 = Contract()
_TORCH = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def store_rows(codec, x):
    """Store FP64 rows x [..., n] with a row codec. Returns (stored, decoded FP64): stored is an F8 for e4m3."""
    if codec in ("e4m3", "e4m3_fixed"):
        codes, scale = (
            quant.quantize_rows(x.numpy(), mode="rn")
            if codec == "e4m3"
            else quantize_rows_fixed(x.numpy())
        )
        st = F8(torch.from_numpy(codes), torch.from_numpy(scale))
        return st, st.decoded()
    st = x.to(_TORCH[codec])
    return st, st.double()


def store_state(contract, x, rbits, diag=None):
    """The flush store of FP64 checkpoint rows x [H, 64, 128] (V x K). Returns (stored, decoded FP64); diag (a dict)
    receives the quantizer's diagnostics."""
    out = quant.quantize_rows(
        x.numpy(),
        mode=contract.state[5:],
        rbits=rbits,
        norm=contract.state_norm,
        diag=diag is not None,
        fit=contract.state_fit,
    )
    if diag is not None:
        codes, scale, d = out
        diag.update(d)
    else:
        codes, scale = out
    st = F8(torch.from_numpy(codes), torch.from_numpy(scale))
    return st, st.decoded()


def _silu(z):
    return z * (0.5 + 0.5 * torch.tanh(0.5 * z))


def _softplus(x):
    return torch.clamp(x, min=0) + torch.log1p(torch.exp(-x.abs()))


def _rbits(seed):
    return (
        int(seed.reshape(-1)[0]) & 0xFFFFFFFF
        if torch.is_tensor(seed)
        else int(seed) & 0xFFFFFFFF
    )


def reference_step(
    x,
    ab,
    conv_weight,
    conv_state,
    conv_state_indices,
    gate_params,
    state,
    k_ring,
    u_ring,
    g_ring,
    state_indices,
    base,
    hist_len,
    valid_len,
    *,
    scale,
    seed=0,
    contract=FP8,
    flush_min=9,
    window_state=None,
    record=None,
    window_kq=None,
):
    """One step (tests/reference.reference_step + the storage contract). state / k_ring / u_ring: F8 (state: codes
    [pool, H, 64, 128], scale [pool, H, 64]; k_ring: [pool, H, R, 3, 128] / [pool, H, R, 3]; u_ring: [pool, H, R, 3, 64]
    / [pool, H, R, 3]). seed: the launch's seed (low 32 bits = the SR word).
    window_state: {slot: FP64 [H, 64, 128]} to start a flushing row's window from (a candidate's stored checkpoint)
    instead of the reference's own store. window_kq: {slot: (k [n, H, 3, 128], q [n, H, 128])} decoded K / Q the window
    uses instead of the reference's own stored K / Q (a GDP is judged on the K / Q bytes it reads; the conv's stores are
    judged separately); the reference's own K store still goes to its K history. record: dict filled per slot with
    'fold' (FP64 [H, 64, 128], the value before the checkpoint store), 'stored', 'qdiag' (quantizer diagnostics),
    'k_pre' / 'q_pre' / 'q_unit_pre' (FP64 normalized K / Q before their store), 'conv_z' / 'conv_zabs', 'win' (the
    window's operands) and 'u_pre' (FP64 U [n, H, 3, 64] before the U-history store). Returns dict(out, conv_state,
    state, k_ring, u_ring, g_ring)."""
    cpu = lambda t: t.detach().cpu() if torch.is_tensor(t) else t  # noqa: E731
    x, ab, conv_weight, gate_params = (
        cpu(x),
        cpu(ab),
        cpu(conv_weight),
        cpu(gate_params),
    )
    conv_state, state, k_ring, u_ring, g_ring = (
        cpu(t).clone() for t in (conv_state, state, k_ring, u_ring, g_ring)
    )
    conv_state_indices, state_indices, base, hist_len, valid_len = (
        cpu(t).long()
        for t in (conv_state_indices, state_indices, base, hist_len, valid_len)
    )
    rbits = _rbits(seed)
    batch = state_indices.shape[0]
    tokens = x.shape[0] // batch
    heads = gate_params.shape[1]
    ring, conv_rows = k_ring.shape[2], conv_state.shape[1]
    channels = (NU * (DV + DK) + DK) * heads
    w = conv_weight.double()
    a_log, dt_bias = gate_params[0].double(), gate_params[1].double()
    out = torch.full((batch, tokens, heads, DV), float("nan"), dtype=torch.float64)
    kdec = decoded(k_ring)  # FP64 views of the stored rings (updated as we store)
    udec = decoded(u_ring)
    for r in range(batch):
        slot, n = int(state_indices[r]), int(valid_len[r])
        b, p = int(base[r]), int(hist_len[r])
        if slot < 0:
            out[r] = 0.0
            continue
        out[r, n:] = 0.0
        if n == 0:
            continue
        line, pos = int(conv_state_indices[r]), b + p + CONV_POS_OFFSET
        seq = [
            conv_state[line, (pos - WIDTH + 1 + i) % conv_rows, :channels].double()
            for i in range(WIDTH - 1)
        ]
        seq += [x[r * tokens + t, :channels].double() for t in range(n)]
        z = torch.stack(
            [sum(w[:, j] * seq[t + j] for j in range(WIDTH)) for t in range(n)]
        )
        if (
            record is not None
        ):  # the conv-role bound: pre-activation and its tap-magnitude sum
            record.setdefault("conv_z", {})[slot] = z.clone()
            record.setdefault("conv_zabs", {})[slot] = torch.stack(
                [
                    sum((w[:, j] * seq[t + j]).abs() for j in range(WIDTH))
                    for t in range(n)
                ]
            )
        y = _silu(z)
        for t in range(n):
            conv_state[line, (pos + t) % conv_rows, :channels] = x[
                r * tokens + t, :channels
            ]
        v = y[:, : heads * NU * DV].view(n, NU, heads, DV).transpose(1, 2)
        k = (
            y[:, heads * NU * DV : heads * NU * (DV + DK)]
            .view(n, NU, heads, DK)
            .transpose(1, 2)
        )
        q = y[:, heads * NU * (DV + DK) :].view(n, heads, DK)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + EPS)
        q_unit = q / torch.sqrt((q * q).sum(-1, keepdim=True) + EPS)
        q = scale * q_unit
        if record is not None:
            record.setdefault("k_pre", {})[slot] = k.clone()
            record.setdefault("q_pre", {})[slot] = q.clone()
            if contract.q_full:
                record.setdefault("q_unit_pre", {})[slot] = q_unit.clone()
        k_st, k = store_rows(contract.kq, k.contiguous())
        if contract.q_full:
            # unit-q codes on the 1/448 grid, decoded with the per-layer constant q_grid_scale(scale)
            q_codes = quantize_rows_fixed(q_unit.contiguous().numpy())[0]
            q = F8(
                torch.from_numpy(q_codes),
                torch.full(
                    q_codes.shape[:-1], float(q_grid_scale(scale)), dtype=torch.float32
                ),
            ).decoded()
        else:
            _, q = store_rows(contract.kq, q.contiguous())
        if window_kq is not None and slot in window_kq:
            k, q = (t.double().clone() for t in window_kq[slot])
        v = v.to(_TORCH[contract.v]).double()
        logits = ab[r * tokens : r * tokens + n].double()
        beta = (
            torch.sigmoid(logits[:, : NU * heads].view(n, NU, heads).permute(0, 2, 1))
            .float()
            .double()
        )
        log_alpha = (
            (-torch.exp(a_log) * _softplus(logits[:, NU * heads :] + dt_bias))
            .float()
            .double()
        )
        if (
            record is not None
        ):  # the window's (stored) operands, for the linear storage-error propagation
            record.setdefault("win", {})[slot] = dict(
                k=k.clone(),
                q=q.clone(),
                beta=beta.clone(),
                log_alpha=log_alpha.clone(),
                n=n,
                row=r,
            )
        current = decoded(state[slot]).transpose(-1, -2).clone()  # [H, 128, 64]
        if p:
            slots = [(b + j) % ring for j in range(p)]
            last = g_ring[slot, :, slots[-1]].double()
            current = last.exp()[:, None, None] * current
            for s in slots:
                weight = (last - g_ring[slot, :, s].double()).exp()
                for u in range(NU):
                    current = (
                        current
                        + weight[:, None, None]
                        * kdec[slot, :, s, u][:, :, None]
                        * udec[slot, :, s, u][:, None, :]
                    )
        flush = p >= flush_min
        if flush:
            fold = current.transpose(-1, -2).contiguous()
            qd = {} if record is not None else None
            st, dec = store_state(contract, fold, rbits, qd)
            state[slot] = st
            if record is not None:
                record.setdefault("fold", {})[slot] = fold.clone()
                record.setdefault("stored", {})[slot] = dec.clone()
                record.setdefault("qdiag", {})[slot] = qd
            start = (
                window_state[slot]
                if window_state is not None and slot in window_state
                else dec
            )
            current = start.double().transpose(-1, -2).clone()
        appended_u = torch.empty((n, heads, NU, DV), dtype=torch.float64)
        for t in range(n):
            current = log_alpha[t].exp()[:, None, None] * current
            for u in range(NU):
                key = k[t, :, u]
                correction = beta[t, :, u, None] * (
                    v[t, :, u] - torch.einsum("hk,hkv->hv", key, current)
                )
                appended_u[t, :, u] = correction
                current = current + key[:, :, None] * correction[:, None, :]
            out[r, t] = torch.einsum("hk,hkv->hv", q[t], current).bfloat16().double()
        cumulative = log_alpha.cumsum(0)
        if p and not flush:
            cumulative = cumulative + g_ring[slot, :, (b + p - 1) % ring].double()
        if record is not None:  # FP64 pre-store U (the U gate's reference)
            record.setdefault("u_pre", {})[slot] = appended_u.clone()
        u_st, u_dec = store_rows(contract.u, appended_u.contiguous())
        for t in range(n):
            s = (b + p + t) % ring
            k_ring[slot, :, s] = k_st[t]
            kdec[slot, :, s] = k[t]
            u_ring[slot, :, s] = u_st[t]
            udec[slot, :, s] = u_dec[t]
            g_ring[slot, :, s] = cumulative[t].float()
    return dict(
        out=out,
        conv_state=conv_state,
        state=state,
        k_ring=k_ring,
        u_ring=u_ring,
        g_ring=g_ring,
    )
