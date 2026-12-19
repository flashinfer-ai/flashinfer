# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 reference of `gdp_conv_replay` (CPU). Arithmetic is FP64; values are rounded only where the op stores them
(the K history buffer, the Q / V buffers and U history buffer in FP16, log_alpha / beta and the g history buffer in
FP32, out in BF16, the checkpoint in its own dtype with round-to-nearest: FP16, or FP32 for a float32 state; a float64
state is never rounded), so the reference sees the same operands the kernels read back. On a flush the window starts
from the stored checkpoint, as the kernels do.

Conv-state position: x_0 of request r sits at position ring_start + hist_len + CONV_POS_OFFSET
(row = position mod R_c) and its taps at the 3 positions before it, so all-zero metadata ("fresh after prefill") reads
rows 0..2, where a token-major prefill conv (e.g. causal_conv1d_fn) leaves the last 3 prompt tokens.

Conv channel order: x, conv_weight and the conv-state rows are in the checkpoint's
householder-major order V [3, H, 64] | K [3, H, 128] | Q [H, 128] (update-major).
"""

from __future__ import annotations

import torch

DK, DV, NU, WIDTH = 128, 64, 3, 4
CONV_POS_OFFSET = (
    WIDTH - 1
)  # = conv_math.CONV_POS_OFFSET (tests/test_framework_layouts.py checks it)
EPS = 1e-6


def _op_silu():
    """gdp_conv_replay's default SiLU form, so the reference models the op's choice. Falls back to "tanh" (the op's
    default) when gdp_conv_replay_kernels cannot be imported."""
    try:
        import inspect

        import flashinfer.gdp_conv_replay_kernels as gdp_kernels

        return inspect.signature(gdp_kernels.gdp_conv_replay).parameters["silu"].default
    except Exception:  # noqa: BLE001 (CPU-only use without the package's dependencies)
        return "tanh"


def _silu(z, form="tanh"):
    """SiLU in FP64; "tanh" is the same function written as z (0.5 + 0.5 tanh(z / 2)) (the kernels' single-instruction
    form)."""
    if form == "tanh":
        return z * (0.5 + 0.5 * torch.tanh(0.5 * z))
    return z / (1.0 + torch.exp(-z))


def _softplus(x):
    return torch.clamp(x, min=0) + torch.log1p(torch.exp(-x.abs()))


def reference_step(
    x,
    ab,
    conv_weight,
    conv_state,
    conv_state_indices,
    gate_params,
    state,
    k_hist,
    u_hist,
    g_hist,
    state_indices,
    ring_start,
    hist_len,
    valid_len,
    *,
    scale,
    flush_min=9,
    silu=None,
    g_clamp=None,
):
    """One step. Every tensor is read on the CPU and left unchanged; returns a dict with out [B, T, H, 64] (FP64 of the
    BF16-rounded values; +0 for padding requests and tokens >= valid_len), and the updated conv_state, state, k_hist,
    u_hist, g_hist (copies in the input dtypes and shapes). silu: the SiLU form ("ex2rcp" | "tanh"; None = the op's
    default). The history slot math is canonical; banked [pool, H, 2, S, ...] buffers are read as their
    [pool, H, 2 S, ...] view, which agrees with the banked slots where both rules give the same slot (e.g. hist_len = 0
    and bank 0)."""
    silu = _op_silu() if silu is None else silu
    cpu = lambda t: t.detach().cpu()  # noqa: E731
    x, ab, conv_weight, gate_params = (
        cpu(x),
        cpu(ab),
        cpu(conv_weight),
        cpu(gate_params),
    )
    conv_state, state, k_hist, u_hist, g_hist = (
        cpu(t).clone() for t in (conv_state, state, k_hist, u_hist, g_hist)
    )
    shapes = [t.shape for t in (k_hist, u_hist, g_hist)]
    k_hist, u_hist, g_hist = (
        t.flatten(2, 3) if t.dim() in (4, 6) else t for t in (k_hist, u_hist, g_hist)
    )
    conv_state_indices, state_indices, ring_start, hist_len, valid_len = (
        cpu(t).long()
        for t in (conv_state_indices, state_indices, ring_start, hist_len, valid_len)
    )
    batch = state_indices.shape[0]
    tokens = x.shape[0] // batch
    heads = gate_params.shape[1]
    ring, conv_rows = k_hist.shape[2], conv_state.shape[1]
    channels = (NU * (DV + DK) + DK) * heads
    w = conv_weight.double()  # [704 H, 4]
    a_log, dt_bias = gate_params[0].double(), gate_params[1].double()
    out = torch.full((batch, tokens, heads, DV), float("nan"), dtype=torch.float64)
    for r in range(batch):
        slot, n = int(state_indices[r]), int(valid_len[r])
        b, p = int(ring_start[r]), int(hist_len[r])
        if slot < 0:
            out[r] = 0.0
            continue
        out[r, n:] = 0.0
        if n == 0:
            continue
        line, pos = int(conv_state_indices[r]), b + p + CONV_POS_OFFSET
        # conv: taps = the conv inputs of positions pos-3 .. pos-1 (rows (b + p + i) mod R_c), then the n new tokens
        seq = [
            conv_state[line, (pos - WIDTH + 1 + i) % conv_rows, :channels].double()
            for i in range(WIDTH - 1)
        ]
        seq += [x[r * tokens + t, :channels].double() for t in range(n)]
        z = torch.stack(
            [sum(w[:, j] * seq[t + j] for j in range(WIDTH)) for t in range(n)]
        )  # [n, 704 H]
        y = _silu(z, silu)
        for t in range(n):
            conv_state[line, (pos + t) % conv_rows, :channels] = x[
                r * tokens + t, :channels
            ]
        v = (
            y[:, : heads * NU * DV].view(n, NU, heads, DV).transpose(1, 2)
        )  # [n, H, 3, 64]
        k = (
            y[:, heads * NU * DV : heads * NU * (DV + DK)]
            .view(n, NU, heads, DK)
            .transpose(1, 2)
        )
        q = y[:, heads * NU * (DV + DK) :].view(n, heads, DK)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + EPS)
        q = scale * q / torch.sqrt((q * q).sum(-1, keepdim=True) + EPS)
        # storage rounding: K history buffer / Q / V buffers FP16
        k, q, v = (t.half().double() for t in (k, q, v))
        logits = ab[r * tokens : r * tokens + n].double()  # [n, 4 H]: b (u, h), then a
        beta = (
            torch.sigmoid(logits[:, : NU * heads].view(n, NU, heads).permute(0, 2, 1))
            .float()
            .double()
        )
        log_alpha = (
            (-torch.exp(a_log) * _softplus(logits[:, NU * heads :] + dt_bias))
            .float()
            .double()
        )  # [n, H]
        if (
            g_clamp is not None
        ):  # the op's g_clamp: max(g, -c) on the FP32 g, c rounded to FP32
            log_alpha = log_alpha.clamp_min(
                -float(torch.tensor(float(g_clamp), dtype=torch.float32))
            )
        # history: checkpoint + stored U over slots b .. b + P - 1 (state is [V, K]; the math state is [K, V])
        current = state[slot].double().transpose(-1, -2).clone()  # [H, 128, 64]
        if p:
            slots = [(b + j) % ring for j in range(p)]
            last = g_hist[slot, :, slots[-1]].double()
            current = last.exp()[:, None, None] * current
            for s in slots:
                weight = (last - g_hist[slot, :, s].double()).exp()
                for u in range(NU):
                    current = (
                        current
                        + weight[:, None, None]
                        * k_hist[slot, :, s, u].double()[:, :, None]
                        * u_hist[slot, :, s, u].double()[:, None, :]
                    )
        flush = p >= flush_min
        if flush:
            # The folded checkpoint is stored in the state's dtype (FP16; FP32 for a float32 state; FP64 keeps the
            # exact fold), and the window starts from the stored state.
            state[slot] = current.transpose(-1, -2).to(state.dtype)
            current = state[slot].double().transpose(-1, -2).clone()
        # the window: n tokens of the delta-product recurrence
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
            cumulative = cumulative + g_hist[slot, :, (b + p - 1) % ring].double()
        for t in range(n):
            s = (b + p + t) % ring
            k_hist[slot, :, s] = k[t].half()
            u_hist[slot, :, s] = appended_u[t].half()
            g_hist[slot, :, s] = cumulative[t].float()
    k_hist, u_hist, g_hist = (
        t.view(shape) for t, shape in zip((k_hist, u_hist, g_hist), shapes, strict=True)
    )
    return dict(
        out=out,
        conv_state=conv_state,
        state=state,
        k_hist=k_hist,
        u_hist=u_hist,
        g_hist=g_hist,
    )


def commit(
    ring_start, hist_len, accepted, state_indices, *, ring=24, flush_min=9, modulus=None
):
    """The caller's metadata update after a step (on the host): a flushing row (P >= flush_min) restarts its history
    at ring_start' = (ring_start + P) mod M (M = modulus, default R; the op's gdp_kernels.ring_start_modulus(R, R_c));
    every active row's history grows by its accepted count."""
    active = state_indices >= 0
    flush = active & (hist_len >= flush_min)
    new_ring_start = torch.where(
        flush, (ring_start + hist_len) % (modulus or ring), ring_start
    )
    new_hist = torch.where(active, torch.where(flush, 0, hist_len) + accepted, hist_len)
    return new_ring_start.to(ring_start.dtype), new_hist.to(hist_len.dtype)


def history_slot(t, ring_start, ring, *, hist_layout="canonical", bank=0):
    """The physical history slot of history entry t: canonical (ring_start + t) mod R, banked S bank + t (S = R / 2)."""
    return (
        ring // 2 * int(bank) + t
        if hist_layout == "banked"
        else (int(ring_start) + t) % ring
    )


def reference_materialize(
    state,
    k_hist,
    u_hist,
    g_hist,
    slot,
    ring_start,
    prefix_len,
    *,
    hist_layout="canonical",
    bank=0,
    conv_state=None,
):
    """FP64 replay of pool slot `slot`'s checkpoint through its first m = prefix_len history entries (all heads): the
    state `gdp_conv_replay_materialize` publishes, S_m = exp(g[m-1]) S_0 + sum_{s<m} exp(g[m-1] - g[s]) sum_u K U^T, as
    the reference step folds a flush (state [H, 64, 128], V x K; S_0 when m = 0). Returns (state FP64 [H, 64, 128],
    conv window or None): with conv_state, the 3 conv-input rows of positions ring_start + m + i (rows (ring_start + m +
    i) mod R_c of line `slot`): the conv window copy, the rows a request restarted from the published state reads (raw
    values, [3, 704 H])."""
    cpu = lambda t: t.detach().cpu()  # noqa: E731
    # banked [pool, H, 2, S, ...] buffers as [pool, H, R = 2 S, ...] (bank k's slot s at S k + s)
    k_hist, u_hist, g_hist = (
        t.flatten(2, 3) if t.dim() in (4, 6) else t for t in (k_hist, u_hist, g_hist)
    )
    ring = k_hist.shape[2]
    current = cpu(state[slot]).double().transpose(-1, -2).clone()  # [H, 128, 64]
    m = int(prefix_len)
    if m:
        slots = [
            history_slot(t, ring_start, ring, hist_layout=hist_layout, bank=bank)
            for t in range(m)
        ]
        g = cpu(g_hist[slot]).double()
        last = g[:, slots[-1]]
        current = last.exp()[:, None, None] * current
        k, u = cpu(k_hist[slot]).double(), cpu(u_hist[slot]).double()
        for s in slots:
            weight = (last - g[:, s]).exp()
            for v in range(NU):
                current = (
                    current
                    + weight[:, None, None]
                    * k[:, s, v][:, :, None]
                    * u[:, s, v][:, None, :]
                )
    taps = None
    if conv_state is not None:
        rows = conv_state.shape[1]
        taps = torch.stack(
            [
                cpu(conv_state[slot, (int(ring_start) + m + i) % rows])
                for i in range(WIDTH - 1)
            ]
        )
    return current.transpose(-1, -2), taps


# ---- stochastic rounding (the decode flush's and gdp_conv_replay_materialize's stochastic_rounding="shared_value")
_M32 = 0xFFFFFFFF


def stochastic_round(values, rbits, dtype):
    """cvt.rs of FP32 `values` [64, 128] with the pair words `rbits` [64, 64] (the shared_value scheme: every word the
    seed's low 32 bits): FP16 adds rbits[12:0] (even key) /
    rbits[28:16] (odd key) to the 13 dropped mantissa bits and truncates (exact for results in the FP16 normal range;
    returns those bits and the mask of values whose result is normal), BF16 adds rbits[15:0] / [31:16] to the 16
    dropped bits and truncates (every value). Returns (int16 bits [64, 128], bool mask)."""
    raw = values.contiguous().view(torch.int32).long() & _M32
    if dtype == torch.bfloat16:
        noise = torch.stack([rbits & 0xFFFF, (rbits >> 16) & 0xFFFF], -1).reshape(
            64, 128
        )
        out = (((raw + noise) >> 16) & 0xFFFF).to(torch.int32).to(torch.int16)
        return out, torch.ones_like(out, dtype=torch.bool)
    noise = torch.stack([rbits & 0x1FFF, (rbits >> 16) & 0x1FFF], -1).reshape(64, 128)
    truncated = ((raw + noise) & ~0x1FFF & _M32).to(torch.int64)
    as_float = (
        (truncated - ((truncated >> 31) << 32)).to(torch.int32).view(torch.float32)
    )
    normal = (values.abs() >= 2.0**-14) & (as_float.abs() < 65504)
    return as_float.half().view(torch.int16), normal
