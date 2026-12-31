# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random inputs for one `gdp_conv_replay` step: an in_proj output buffer, conv weights and history buffers, gate
parameters, and a replay pool whose history slots outside each request's history are NaN (a kernel that reads them
produces NaN). History buffers are canonical by default (the tests' reference reads canonical slots);
hist_layout="banked" builds the package's default layout instead, with its bank dimension (Step.layout_kwargs() gives
the op's hist_layout / hist_bank arguments; flat_hist / bank_hist convert between the op's [pool, H, 2, S, ...] banked
buffers and the kernels' [pool, H, R = 2 S, ...] views of the same memory).

Conv channel order: the op takes the checkpoint's householder-major order V [3, H, 64] | K [3, H, 128] | Q [H, 128].
The random conv channels are drawn in the head-major order V [H, 3, 64] | K [H, 3, 128] | Q [H, 128] and permuted into
the op's order (head_to_op_channels), so a seed gives the same per-head values in either order."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

DK, DV, NU = 128, 64, 3
SCALE = 128**-0.5
# The GPU tests' skip mark: an sm_100 / sm_103 device.
GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="needs an sm_100 / sm_103 GPU",
)
# Cases outside the default test tier: conftest.py deselects them unless pytest runs with --full (upstream FlashInfer's
# option).
FULL = pytest.mark.full


def tier(cases, *keys):
    """The default tier of a parametrize case list: a case stays in it if some key gives it a value no earlier case had
    (keys: functions of the case tuple returning a hashable, or None for no value); every other case is marked FULL.
    pytest.param cases keep their own marks (slow cases run with --full only)."""
    seen, out = set(), []
    for case in cases:
        if not isinstance(case, tuple):  # a pytest.param
            out.append(case)
            continue
        values = {(i, v) for i, key in enumerate(keys) if (v := key(case)) is not None}
        out.append(case if values - seen else pytest.param(*case, marks=FULL))
        seen |= values
    return out


def b200_fused(tokens, batch, heads=80, fused=None, hist_layout="banked"):
    """The kernel path (True fused, False the separate pair) of a call on the B200 (sm_100) tables: `fused` if given,
    else the tables' choice. The tiers pick their representatives by it, so they do not depend on the test GPU."""
    if fused is not None:
        return bool(fused)
    from flashinfer.gdp_conv_replay_kernels import dispatch

    return dispatch._select("sm_100", tokens, batch, heads, None, hist_layout).fused


def bits(t):
    """t's raw bits on the host (uint8 for 1-byte dtypes such as float8_e4m3fn, int16 for 2-byte dtypes, else int32):
    exact comparisons, NaN payloads included."""
    return (
        t.contiguous()
        .view({1: torch.uint8, 2: torch.int16}.get(t.element_size(), torch.int32))
        .cpu()
    )


# State dtypes: the tests that check the op against itself (bytes of two runs, layouts, graphs, padding) run each
# dtype through the same body. float8_e4m3fn buffers come from fp8_bufs (codes + per-row scales); fp16 from
# Step.mutable(). The id is part of the test id ("...-fp8"), so conftest's SMOKE table selects the dtypes per test.
FP8 = torch.float8_e4m3fn
STATE_DTYPES = [pytest.param(torch.float16, id="fp16"), pytest.param(FP8, id="fp8")]
FP8_SCALES = (
    "state_scale",
    "k_scale",
    "u_scale",
)  # fp8_bufs' scale tensors (k_scale: the K ring's implied rows)


def fp8_bufs(step, state=None):
    """step.mutable() on the FP8 path: the checkpoint as E4M3 codes + row scales (host.quantize_state_e4m3, RN, norm
    on), the K ring and the U ring as E4M3 codes + row scales (the K ring on the conv's grid: the fixed grid 1/448 with
    conv.KQ_FIXED_SCALE, else quantize_rows_e4m3; the fixture's NaN slots stay non-finite)."""
    from flashinfer.gdp_conv_replay_kernels import conv
    from flashinfer.gdp_conv_replay_kernels.host import (
        quantize_k_rows_kqfix,
        quantize_rows_e4m3,
        quantize_state_e4m3,
    )

    bufs = step.mutable()
    codes, scale = quantize_state_e4m3(bufs["state"] if state is None else state)
    kqfix = getattr(
        conv, "KQ_FIXED_SCALE", True
    )  # the fixed K / Q grid (the only K / Q form)
    k_codes, k_scale = (quantize_k_rows_kqfix if kqfix else quantize_rows_e4m3)(
        bufs["k_hist"]
    )
    u_codes, u_scale = quantize_rows_e4m3(bufs["u_hist"])
    bufs.update(
        state=codes,
        state_scale=scale.contiguous(),
        k_hist=k_codes.contiguous(),
        k_scale=k_scale.contiguous(),
        u_hist=u_codes.contiguous(),
        u_scale=u_scale.contiguous(),
    )
    return bufs


def state_bufs(step, state_dtype=torch.float16):
    """The buffers a step updates for a state dtype: Step.mutable() (fp16) or fp8_bufs (float8_e4m3fn)."""
    return fp8_bufs(step) if state_dtype == FP8 else step.mutable()


def scale_kwargs(bufs):
    """gdp_conv_replay's state_scale / u_scale keyword arguments of an fp8_bufs dict ({} for 16-bit buffers)."""
    return {k: bufs[k] for k in ("state_scale", "u_scale") if k in bufs}


def fp8_workspace(step):
    """A zeroed FP8 workspace for the step (op.workspace_bytes(fp8=True))."""
    from flashinfer.gdp_conv_replay_kernels import op

    return torch.zeros(
        op.workspace_bytes(
            step.tokens, step.state_indices.shape[0], step.heads, fp8=True
        ),
        dtype=torch.uint8,
        device="cuda",
    )


def run8(step, bufs, ws=None, **kw):
    """One FP8 op call on fp8_bufs buffers (synchronized). Defaults: the separate pair (fused=False: the bit / step /
    chain tests read the separate pair's workspace and intermediates), canonical history, stochastic_rounding
    "shared_value", scale SCALE. The private FP8 options (work_table, pdl_trigger, norm_grid) go through
    op._fp8_private_options."""
    import flashinfer.gdp_conv_replay_kernels as gdp_kernels
    from flashinfer.gdp_conv_replay_kernels import op

    kw.setdefault("fused", False)
    kw.setdefault("hist_layout", "canonical")
    kw.setdefault("stochastic_rounding", "shared_value")
    args = step.args({k: v for k, v in bufs.items() if k not in FP8_SCALES})
    op.LAST_FP8_FOLD.clear()  # a stale fold declaration never reaches a judge (the launch below records its own)
    private = {
        k: kw.pop(k) for k in ("work_table", "pdl_trigger", "norm_grid") if k in kw
    }
    scale = kw.pop("scale", SCALE)
    with op._fp8_private_options(**private):
        out = gdp_kernels.gdp_conv_replay(
            *args,
            scale=scale,
            state_scale=bufs["state_scale"],
            u_scale=bufs["u_scale"],
            workspace=ws,
            **kw,
        )
    torch.cuda.synchronize()
    return out


_PERMS = {}
HIST_SLOTS = 24
FLUSH_MIN = 9


def flat_hist(t):
    """A history buffer as the kernels see it: canonical as is, banked [pool, H, 2, S, ...] as its [pool, H, 2 S, ...]
    view (bank k's slot s at S k + s)."""
    return t.flatten(2, 3) if t.dim() in (4, 6) else t


def bank_hist(t):
    """The inverse of flat_hist for a banked buffer: [pool, H, R, ...] as the op's [pool, H, 2, R / 2, ...] view."""
    return t.unflatten(2, (2, t.shape[2] // 2))


@dataclass
class Step:
    tokens: int
    heads: int
    proj: torch.Tensor  # [B*T, pitch] BF16 in_proj: [64 H other | 704 H conv channels | 3 H b | H a | pad]
    x: torch.Tensor  # view of proj's conv channels
    ab: torch.Tensor  # view of proj's b | a logits
    conv_weight: torch.Tensor
    conv_state: torch.Tensor
    conv_state_indices: torch.Tensor
    gate_params: torch.Tensor
    state: torch.Tensor
    k_hist: torch.Tensor
    u_hist: torch.Tensor
    g_hist: torch.Tensor
    state_indices: torch.Tensor
    ring_start: torch.Tensor
    hist_len: torch.Tensor
    valid_len: torch.Tensor
    seed: torch.Tensor
    hist_layout: str = "canonical"
    hist_bank: torch.Tensor | None = None

    @property
    def ring_slots(self):
        """The kernels' history slots R (banked: both banks, 2 S)."""
        return flat_hist(self.k_hist).shape[2]

    @property
    def conv_pos(self):
        """The position of x_0 under the draw position rule, ring_start + hist_len (used by the repository's verify
        scripts; the op's position is that + 3, see cursor_to_op_conv)."""
        return (self.ring_start + self.hist_len).to(torch.int32)

    def layout_kwargs(self):
        """gdp_conv_replay's hist_layout (and, banked, hist_bank) keyword arguments for these history buffers."""
        if self.hist_layout == "banked":
            return dict(hist_layout="banked", hist_bank=self.hist_bank)
        return dict(hist_layout="canonical")

    def mutable(self):
        """The tensors a step updates, cloned."""
        return {
            n: getattr(self, n).clone()
            for n in ("conv_state", "state", "k_hist", "u_hist", "g_hist")
        }

    def args(self, bufs=None):
        """gdp_conv_replay's positional arguments, with `bufs` (from mutable()) in place of the stored tensors."""
        bufs = bufs or {}
        pick = lambda n: bufs.get(n, getattr(self, n))  # noqa: E731
        return (
            self.x,
            self.ab,
            self.conv_weight,
            pick("conv_state"),
            self.conv_state_indices,
            self.gate_params,
            pick("state"),
            pick("k_hist"),
            pick("u_hist"),
            pick("g_hist"),
            self.state_indices,
            self.ring_start,
            self.hist_len,
            self.valid_len,
            self.seed,
        )


def cursor_to_op_conv(conv_state, inverse=False):
    """Move a conv-state ring from the draw position rule (x_0 at row (ring_start + hist_len) mod R_c) to the
    op's rule (x_0 at (ring_start + hist_len + 3) mod R_c): every row moves 3 rows on, cyclically and bit-exact.
    inverse=True maps the op's ring back."""
    return torch.roll(conv_state, -3 if inverse else 3, dims=1)


def head_to_op_channels(t, heads, dim=-1, inverse=False):
    """Conv channels (704 H along `dim`) from the head-major order V [H, 3, 64] | K [H, 3, 128] | Q [H, 128] (the
    order the tests draw in) to the op's householder-major order V [3, H, 64] |
    K [3, H, 128] | Q [H, 128] (gdp_conv_replay_kernels.conv_math.head_to_ckpt_perm); inverse=True maps the op's order
    back. Returns a new tensor (bit-exact gather)."""
    key = (heads, str(t.device))
    if key not in _PERMS:
        from flashinfer.gdp_conv_replay_kernels.conv_math import head_to_ckpt_perm

        perm = torch.tensor(head_to_ckpt_perm(heads), device=t.device)
        _PERMS[key] = (perm, torch.argsort(perm))
    return t.index_select(dim, _PERMS[key][1 if inverse else 0])


def _ints(values, batch, name):
    t = torch.as_tensor(values, dtype=torch.int32)
    if t.shape != (batch,):
        raise ValueError(f"{name}: {batch} values expected")
    return t


def make_step(
    tokens,
    batch,
    heads=80,
    *,
    seed=0,
    padding=True,
    short=True,
    flush_share=0.35,
    conv_rows=None,
    ring=None,
    flush_min=FLUSH_MIN,
    pitch_pad=0,
    pool=None,
    ring_start=None,
    hist_len=None,
    valid_len=None,
    state_indices=None,
    ring_start_max=None,
    device="cuda",
    hist_layout="canonical",
):
    """One step's inputs. padding: every 5th request is a padding row (state_indices -1); short: every 3rd request has a
    short draft (valid_len < T); about flush_share of the requests flush (hist_len >= flush_min). ring_start, hist_len,
    valid_len, state_indices: explicit per-request values instead of the random ones (state_indices: pool slots, < 0 for
    padding rows). ring: the history slots R (default 24 canonical, 32 banked: banked buffers are
    [pool, H, 2, R / 2, ...]); ring_start_max: random ring_start
    values in [0, ring_start_max) (default R, banked R_c; the op accepts ring_start < ring_start_modulus(R, R_c));
    pitch_pad: extra BF16 columns at the end of each in_proj row. hist_layout="banked": request r's history entry j at
    slot S bank[r] + j (S = R / 2, random banks). The conv-state ring is drawn with x_0 at ring_start + hist_len and
    moved to the op's rule (cursor_to_op_conv); x, conv_weight and the conv-state ring are in the op's channel order
    (head_to_op_channels of the head-major draws)."""
    g = torch.Generator().manual_seed(seed)
    channels = 704 * heads
    pitch = 772 * heads + pitch_pad
    pool = pool or batch + 2
    conv_rows = conv_rows or (12 if tokens >= 7 else 8 if tokens >= 3 else 4)
    proj = torch.zeros((batch * tokens, pitch))
    proj[:, 64 * heads : 768 * heads] = 0.3 * torch.randn(
        (batch * tokens, channels), generator=g
    )
    proj[:, 768 * heads : 772 * heads] = torch.randn(
        (batch * tokens, 4 * heads), generator=g
    )
    proj[:, 64 * heads : 768 * heads] = head_to_op_channels(
        proj[:, 64 * heads : 768 * heads], heads
    )
    proj = proj.to(torch.bfloat16)
    raw_weight = torch.rand((channels, 4), generator=g) - 0.5
    conv_weight = head_to_op_channels(
        (raw_weight / raw_weight.norm(dim=1, keepdim=True)).to(torch.bfloat16),
        heads,
        dim=0,
    )
    # Drawn with x_0 at ring_start + hist_len and rotated 3 rows on (cursor_to_op_conv): x_0 at
    # ring_start + hist_len + 3.
    conv_state = cursor_to_op_conv(
        (0.3 * torch.randn((pool + 1, conv_rows, channels), generator=g)).to(
            torch.bfloat16
        )
    )
    conv_state = head_to_op_channels(conv_state, heads)
    gate_params = torch.stack(
        [-2.0 + 0.15 * torch.randn(heads, generator=g), torch.randn(heads, generator=g)]
    ).float()
    slots = torch.randperm(pool, generator=g)[:batch].to(torch.int32)
    if padding and batch >= 3:
        slots[2::5] = -1
    if state_indices is not None:
        slots = _ints(state_indices, batch, "state_indices")
    conv_state_indices = (slots + 1).clamp(min=0).to(torch.int32)
    banked = hist_layout == "banked"
    if ring is None:
        ring = 32 if banked else HIST_SLOTS
    random_ring_start = torch.randint(
        0,
        ring_start_max or (conv_rows if banked else ring),
        (batch,),
        generator=g,
        dtype=torch.int32,
    )
    bank = (
        torch.randint(0, 2, (batch,), generator=g, dtype=torch.int32)
        if banked
        else None
    )
    flush = torch.rand((batch,), generator=g) < flush_share
    hist_nonflush = torch.randint(
        0, flush_min, (batch,), generator=g, dtype=torch.int32
    )
    hist_flush = torch.randint(
        flush_min, flush_min + tokens, (batch,), generator=g, dtype=torch.int32
    )
    random_hist = torch.where(flush, hist_flush, hist_nonflush).to(torch.int32)
    random_valid = torch.full((batch,), tokens, dtype=torch.int32)
    if short and tokens > 1:
        random_valid[1::3] = torch.randint(
            1, tokens, (len(range(1, batch, 3)),), generator=g, dtype=torch.int32
        )
    ring_start = (
        random_ring_start
        if ring_start is None
        else _ints(ring_start, batch, "ring_start")
    )
    hist_len = random_hist if hist_len is None else _ints(hist_len, batch, "hist_len")
    valid_len = (
        random_valid if valid_len is None else _ints(valid_len, batch, "valid_len")
    )
    state = (0.1 * torch.randn((pool, heads, DV, DK), generator=g)).half()
    k_hist = torch.full((pool, heads, ring, NU, DK), float("nan")).half()
    u_hist = torch.full((pool, heads, ring, NU, DV), float("nan")).half()
    g_hist = torch.full((pool, heads, ring), float("nan"))
    for r in range(batch):
        slot = int(slots[r])
        if slot < 0:
            continue
        p, b = int(hist_len[r]), int(ring_start[r])
        decay = -torch.cumsum(0.02 + 0.2 * torch.rand((heads, p), generator=g), dim=1)
        for j in range(p):
            s = ring // 2 * int(bank[r]) + j if banked else (b + j) % ring
            k = torch.randn((heads, NU, DK), generator=g)
            k_hist[slot, :, s] = (k / k.norm(dim=-1, keepdim=True)).half()
            u_hist[slot, :, s] = (
                0.05 * torch.randn((heads, NU, DV), generator=g)
            ).half()
            g_hist[slot, :, s] = decay[:, j]
    seed_t = torch.randint(0, 2**31 - 1, (1,), generator=g, dtype=torch.int64)
    to = lambda t: t.to(device).contiguous()  # noqa: E731
    proj = to(proj)
    k_hist, u_hist, g_hist = (
        bank_hist(to(t)) if banked else to(t) for t in (k_hist, u_hist, g_hist)
    )
    return Step(
        tokens,
        heads,
        proj,
        proj[:, 64 * heads : 768 * heads],
        proj[:, 768 * heads : 772 * heads],
        to(conv_weight),
        to(conv_state),
        to(conv_state_indices),
        to(gate_params),
        to(state),
        k_hist,
        u_hist,
        g_hist,
        to(slots),
        to(ring_start),
        to(hist_len),
        to(valid_len),
        to(seed_t),
        hist_layout,
        to(bank) if banked else None,
    )
