# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay on the serving frameworks' state buffers as they are allocated: every pool tensor (conv_state,
state, k_hist, u_hist, g_hist) is slot-dense with its own slot stride.

  * vLLM's paged mamba cache: one byte page per (block, layer), all layers of a block side by side (block-outermost
    KVCacheTensor), the layer's states packed back to back in its page (MambaBase.bind_kv_cache:
    pages[:, off:off + n].view(dtype).view(-1, *shape)), the page padded past the states: every view's slot stride is
    the block's bytes, not its own block.
  * A unified pool [layers, blocks, ssm | conv]: the checkpoint first, the token-major conv ring at byte offset
    ssm_bytes; the K / U / g history buffers either in the same block (a per-slot state-buffer layout) or as separate
    dense per-layer tensors [layers, blocks, ...][layer] (a separate extra-state allocation).
The op on the aliased views writes exactly the bytes it writes on dense copies of them (out, every pool tensor), and
no byte of the buffer outside the views changes. Each layout compiles its own kernels (the slot strides are compiled
in and are part of every compile key; a dense call with the same shapes runs first, so a stale cache entry would show).

The prefill -> decode handoff (all-zero ring_start / hist_len / hist_bank = "fresh after prefill"): the frameworks'
prefill convs leave the last 3 prompt tokens' conv inputs in rows 0..2 of the line (oldest first; zeros before the
prompt); with zeroed metadata the op's conv reads exactly those rows, as vLLM's causal_conv1d_update does
(test_handoff_reference_matches_vllm_update, against a local model of vLLM's update: vLLM itself is not imported).
"""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, SCALE, bits, make_step, tier
from reference import WIDTH, reference_step
from test_gdp_conv_replay import compare

import flashinfer.gdp_conv_replay_kernels as gdp_kernels

POOL = ("conv_state", "state", "k_hist", "u_hist", "g_hist")
_DTYPE = dict(
    conv_state=torch.bfloat16,
    k_hist=torch.float16,
    u_hist=torch.float16,
    g_hist=torch.float32,
)


def _shapes(step, state_dtype, blocks):
    """(name, dtype, per-block shape) of the five pool tensors at `blocks` rows, in vLLM's page order (g history buffer
    last)."""
    s = {n: getattr(step, n) for n in POOL}
    return [
        (
            n,
            state_dtype if n == "state" else _DTYPE[n],
            (blocks,) + tuple(s[n].shape[1:]),
        )
        for n in POOL
    ]


def _nbytes(dtype, shape):
    n = torch.empty((), dtype=dtype).element_size()
    for d in shape[1:]:
        n *= d
    return n


def _carve(region, dtype, shape):
    """A [blocks, *shape[1:]] view of `dtype` over the uint8 rows of region [blocks, >= bytes] at its byte offset 0."""
    return region[:, : _nbytes(dtype, shape)].view(dtype).view(shape)


def vllm_views(raw, shapes, layer, gap=0):
    """raw: uint8 [blocks, layers, page]; the layer's page holds the states back to back (16-B aligned sizes), `gap`
    bytes apart."""
    page, views, offset = raw[:, layer], {}, gap
    for name, dtype, shape in shapes:
        views[name] = _carve(page[:, offset:], dtype, shape)
        offset += _nbytes(dtype, shape) + gap
    assert offset <= page.shape[1]
    return views


def trt_views(raw, shapes, layer, hists=None):
    """raw: uint8 [layers, blocks, slot]; the slot holds ssm then conv (then the history buffers unless `hists` gives
    separate dense per-layer tensors {name: [layers, blocks, ...]})."""
    block, views, offset = raw[layer], {}, 0
    order = ["state", "conv_state"] + ([] if hists else ["k_hist", "u_hist", "g_hist"])
    spec = {n: (d, s) for n, d, s in shapes}
    for name in order:
        dtype, shape = spec[name]
        views[name] = _carve(block[:, offset:], dtype, shape)
        offset += _nbytes(dtype, shape)
    assert offset <= block.shape[1]
    for name, t in (hists or {}).items():
        views[name] = t[layer]
    return views


def _layout(kind, shapes, device, gen, pad=4096, layers=3, layer=1):
    """(views, raw buffers, a function giving the same views over other buffers of raw's shapes)."""
    blocks = shapes[0][2][0]
    total = sum(_nbytes(d, s) for _, d, s in shapes)
    rand = lambda *size: torch.randint(
        0, 256, size, generator=gen, dtype=torch.uint8
    ).to(device)  # noqa: E731
    if kind == "vllm":
        raws = [rand(blocks, layers, total + pad)]
        make = lambda rs: vllm_views(rs[0], shapes, layer)  # noqa: E731
    elif kind == "vllm16":
        # 16-B minimal alignment: views 16 B apart from a 16-B page offset, page = states + 6 x 16 B, so every view
        # base and slot stride is 16 (mod 128) B (H80 blocks are KiB multiples)
        raws = [rand(blocks, layers, total + 16 * (len(shapes) + 1))]
        make = lambda rs: vllm_views(rs[0], shapes, layer, gap=16)  # noqa: E731
    elif kind == "trt":
        raws = [rand(layers, blocks, total + pad)]
        make = lambda rs: trt_views(rs[0], shapes, layer)  # noqa: E731
    elif kind == "trt_sep":
        slot = sum(_nbytes(d, s) for n, d, s in shapes if n in ("state", "conv_state"))
        ring_shapes = [
            (n, d, s) for n, d, s in shapes if n in ("k_hist", "u_hist", "g_hist")
        ]
        raws = [rand(layers, blocks, slot)] + [
            rand(layers, _nbytes(d, s) * blocks) for _, d, s in ring_shapes
        ]

        def make(rs):
            hists = {
                n: r.view(d).view((layers,) + s)
                for (n, d, s), r in zip(ring_shapes, rs[1:], strict=True)
            }
            return trt_views(rs[0], shapes, layer, hists)
    else:
        raise ValueError(kind)
    return make(raws), raws, make


def _call(step, pool, **kw):
    return gdp_kernels.gdp_conv_replay(
        step.x,
        step.ab,
        step.conv_weight,
        pool["conv_state"],
        step.conv_state_indices,
        step.gate_params,
        pool["state"],
        pool["k_hist"],
        pool["u_hist"],
        pool["g_hist"],
        step.state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        step.seed,
        scale=SCALE,
        zero_inactive_out=True,
        **step.layout_kwargs(),
        **{"enable_pdl": True, **kw},
    )


def _aliased_matches_dense(step, kind, state_dtype=torch.float16, **kw):
    """Fill the framework layout's views with step's pool (block b <- slot b; the conv state's line b), run the op on
    dense copies and on the views, and compare every byte."""
    dev = step.x.device
    gen = torch.Generator().manual_seed(17)
    blocks = step.conv_state.shape[
        0
    ]  # pool + 1: the conv lines and the state slots share a block
    shapes = _shapes(step, state_dtype, blocks)
    views, raws, make = _layout(kind, shapes, dev, gen)
    for name in POOL:
        src = getattr(step, name)
        src = src.to(state_dtype) if name == "state" else src
        views[name][: src.shape[0]].copy_(src)
    for name, view in views.items():
        paged = kind != "trt_sep" or name in ("state", "conv_state")
        assert view.is_contiguous() != paged, (
            kind,
            name,
            view.stride(),
        )  # the paged views are not dense
    dense = {n: v.clone() for n, v in views.items()}
    assert all(t.is_contiguous() for t in dense.values())
    if kind == "vllm16":
        # slot strides 3 (states + 96 B) = 32 (mod 128) B; view bases 112, 0, 16, 32, 48 (mod 128)
        assert all(v.stride(0) * v.element_size() % 128 == 32 for v in views.values())
        assert sorted(v.data_ptr() % 128 for v in views.values()) == [
            0,
            16,
            32,
            48,
            112,
        ]
    marks = [torch.zeros_like(r) for r in raws]
    for v in make(marks).values():
        v.view(torch.uint8).fill_(1)
    outside = [m == 0 for m in marks]
    before = [r.clone() for r in raws]
    out_dense = _call(step, dense, **kw)
    out_views = _call(step, views, **kw)
    torch.cuda.synchronize()
    assert torch.equal(bits(out_views), bits(out_dense)), "out"
    for name in POOL:
        assert torch.equal(bits(views[name]), bits(dense[name])), name
    for raw, old, mask in zip(raws, before, outside, strict=True):
        assert torch.equal(raw[mask], old[mask]), "a byte outside the views changed"
    changed = sum(int((bits(dense[n]) != bits(make(before)[n])).sum()) for n in POOL)
    assert changed > 0, "the step wrote nothing (vacuous comparison)"


# (T, B, fused): separate rows at T8 B4 / 12 / 32 / 72, T4 B8 / 64 and T1 B8; the fused kernel (SMEM K / Q conv, T1's
# register conv, CLC above one wave).
CASES = [
    (8, 4, False),
    (8, 12, False),
    (8, 32, False),
    (8, 72, False),
    (4, 8, False),
    (4, 64, False),
    (1, 8, False),
    (8, 4, True),
    (8, 12, True),
    (8, 128, True),
    (4, 7, True),
    (1, 4, True),
]


@GPU
# Default tier: each layout kind once per kernel path, and every case once.
@pytest.mark.parametrize(
    "tokens,batch,fused,kind",
    tier(
        [c + (k,) for k in ("vllm", "vllm16", "trt", "trt_sep") for c in CASES],
        lambda c: (c[3], c[2]),
    ),
)
def test_framework_layout_bytes(kind, tokens, batch, fused):
    step = make_step(
        tokens, batch, seed=300 + 10 * tokens + batch, hist_layout="banked"
    )
    _aliased_matches_dense(step, kind, fused=fused)


@GPU
@pytest.mark.parametrize("kind", ["vllm", "trt"])
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [(8, 4, True), (8, 4, False), (8, 32, False), (8, 12, False), (4, 64, False)],
)
def test_framework_layout_canonical(kind, tokens, batch, fused):
    """Canonical history buffers (ring_start positions the K history buffer too; T8 R 24 / R_c 12: the conv's hoisted
    path derives the conv row from the K slot) with ring_start values that wrap."""
    step = make_step(
        tokens, batch, seed=500 + 10 * tokens + batch, hist_layout="canonical"
    )
    _aliased_matches_dense(step, kind, fused=fused)


@GPU
@pytest.mark.parametrize("kind", ["vllm", "trt"])
@pytest.mark.parametrize(
    "state_dtype,tokens,batch,fused",
    [
        (torch.bfloat16, 8, 4, True),
        (torch.bfloat16, 8, 32, False),
        (torch.bfloat16, 4, 64, False),
        (torch.float32, 8, 4, False),
        (torch.float32, 8, 72, False),
    ],
)
def test_framework_layout_state_dtypes(kind, state_dtype, tokens, batch, fused):
    """BF16 / FP32 checkpoints (FP32 is a common framework default for recurrent state): the narrowed-state address
    math."""
    step = make_step(
        tokens,
        batch,
        seed=700 + 10 * tokens + batch,
        hist_layout="banked",
        flush_share=0.6,
    )
    _aliased_matches_dense(step, kind, state_dtype=state_dtype, fused=fused)


@GPU
def test_same_shapes_other_strides_recompile():
    """The same shapes with dense and with paged strides, alternately, in one process: each call runs the kernels
    compiled for its strides (every pool stride is part of the conv / GDP / fused compile keys)."""
    for fused in (True, False):
        step = make_step(8, 4, seed=91, hist_layout="banked")
        for _ in range(2):
            _aliased_matches_dense(step, "vllm", fused=fused)


# vLLM-style pages 2 MiB apart at H8 (one layer per block): 4400 blocks = 9.2 GB, so every pool view spans >= 2^31
# elements (the g history buffer's 2.3e9 FP32 elements; the K / U history buffers 4.6e9 FP16): the slot offsets must be
# 64-bit everywhere.
BIG_BLOCKS, BIG_PAGE = 4400, 2 << 20


@GPU
@pytest.mark.slow
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [
        (8, 4, True),
        (8, 4, False),
        (8, 9, True),
        (8, 72, False),
        (4, 64, False),
        (1, 8, True),
    ],
)
def test_paged_pool_beyond_2_31(tokens, batch, fused):
    """Requests at the last blocks of the big paged pool (g history buffer element offsets >= 2^31) write the bytes the
    same requests write on dense pools at slots 0..B-1 (flushing and non-flushing); the neighbouring blocks stay
    untouched."""
    step = make_step(
        tokens,
        batch,
        8,
        seed=60 + tokens + batch,
        padding=False,
        flush_share=0.5,
        state_indices=list(range(batch)),
        pool=batch,
        hist_layout="banked",
    )
    dense = {n: getattr(step, n).clone() for n in POOL}
    out_dense = _call(step, dense, fused=fused)
    shapes = _shapes(step, torch.float16, BIG_BLOCKS)
    raw = torch.zeros(
        (BIG_BLOCKS, 1, BIG_PAGE), dtype=torch.uint8, device=step.x.device
    )
    views = vllm_views(raw, shapes, 0)
    first = BIG_BLOCKS - batch - 4
    assert first * views["g_hist"].stride(0) >= 2**31
    rows = slice(first, first + batch)
    for name in ("state", "k_hist", "u_hist", "g_hist"):
        views[name][rows] = getattr(step, name)
    views["conv_state"][first + 1 : first + 1 + batch] = step.conv_state[1 : 1 + batch]
    step.state_indices.add_(first)
    step.conv_state_indices.add_(first)
    out_big = _call(step, views, fused=fused)
    torch.cuda.synchronize()
    assert torch.equal(bits(out_big), bits(out_dense))
    for name in ("state", "k_hist", "u_hist", "g_hist"):
        assert torch.equal(bits(views[name][rows]), bits(dense[name])), name
    assert torch.equal(
        bits(views["conv_state"][first + 1 : first + 1 + batch]),
        bits(dense["conv_state"][1 : 1 + batch]),
    )
    for block in (0, first - 1, first + batch + 1, BIG_BLOCKS - 1):
        assert not bool(raw[block].any()), f"block {block} written"


def _bad_layouts(step):
    """(name, pool edit) of layouts every path must reject before any launch."""

    def padded(t, extra):
        buf = torch.zeros(
            (t.shape[0], t[0].numel() + extra), dtype=t.dtype, device=t.device
        )
        return buf[:, : t[0].numel()].view(t.shape)

    return [
        ("state slot stride not 16 B", "state", lambda t: padded(t, 1)),
        ("k_hist slot stride not 16 B", "k_hist", lambda t: padded(t, 4)),
        ("g_hist slot stride not 16 B", "g_hist", lambda t: padded(t, 2)),
        ("conv_state line stride not 16 B", "conv_state", lambda t: padded(t, 3)),
        (
            "u_hist slots overlap",
            "u_hist",
            lambda t: t.as_strided(t.shape, (t[0].numel() - 64,) + t.stride()[1:]),
        ),
        (
            "state not dense in a slot",
            "state",
            lambda t: t.transpose(2, 3).contiguous().transpose(2, 3),
        ),
        (
            "conv_state rows padded",
            "conv_state",
            lambda t: torch.zeros(
                (t.shape[0], t.shape[1], t.shape[2] + 8), dtype=t.dtype, device=t.device
            )[..., 8:],
        ),
        (
            "k_hist base not 16 B",
            "k_hist",
            lambda t: torch.zeros(t.numel() + 4, dtype=t.dtype, device=t.device)[
                4:
            ].view(t.shape),
        ),
        (
            "g_hist banks not adjacent",
            "g_hist",  # (banked [pool, H, 2, S]: 4 slots between the banks)
            lambda t: torch.zeros(
                t.shape[:3] + (t.shape[3] + 4,), dtype=t.dtype, device=t.device
            )[..., : t.shape[3]],
        ),
    ]


@GPU
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("index", range(9))
def test_bad_pool_layouts_rejected(fused, index):
    step = make_step(8, 4, seed=5, hist_layout="banked", padding=False)
    name, target, edit = _bad_layouts(step)[index]
    pool = {n: getattr(step, n).clone() for n in POOL}
    pool[target] = edit(pool[target])
    with pytest.raises(ValueError):
        _call(step, pool, fused=fused)


# ------------------------------------------------------------------------------------------- prefill handoff
def test_conv_pos_offset_is_the_kernels():
    """The reference's conv position rule (ring_start + hist_len + 3) is the kernels'."""
    import reference
    from flashinfer.gdp_conv_replay_kernels.conv_math import CONV_POS_OFFSET

    assert reference.CONV_POS_OFFSET == CONV_POS_OFFSET == WIDTH - 1


def _silu(z):
    return z / (1.0 + torch.exp(-z))


def vllm_prefill_rows(prompt, rows):
    """A conv-state line after vLLM's prefill causal_conv1d_fn on a fresh sequence (state_len = width - 1 rows written:
    the conv inputs of prompt tokens L-3..L-1 in rows 0..2, zeros for positions before the prompt); the other rows
    hold whatever the line held (NaN here: any read of them shows)."""
    line = torch.full((rows, prompt.shape[1]), float("nan"), dtype=prompt.dtype)
    for i in range(WIDTH - 1):
        t = prompt.shape[0] - (WIDTH - 1) + i
        line[i] = prompt[t] if t >= 0 else 0
    return line


def vllm_update(line, x, w):
    """A local model of vLLM's causal_conv1d_update on the first decode step after prefill (num_accepted_tokens None /
    1): taps rows 0..2 of the line, then the n new tokens; SiLU(conv) in FP64 (the reference's sum order)."""
    seq = [line[i].double() for i in range(WIDTH - 1)] + [
        x[t].double() for t in range(x.shape[0])
    ]
    w = w.double()
    return torch.stack(
        [
            _silu(sum(w[:, j] * seq[t + j] for j in range(WIDTH)))
            for t in range(x.shape[0])
        ]
    )


def _handoff_step(tokens, batch, prompt_len, conv_rows, hist_layout, device):
    """A fresh-after-prefill batch: metadata all zero, each request's conv line holding vLLM's prefill rows."""
    zeros = [0] * batch
    step = make_step(
        tokens,
        batch,
        seed=40 + 7 * tokens + prompt_len,
        padding=False,
        ring_start=zeros,
        hist_len=zeros,
        valid_len=None,
        conv_rows=conv_rows,
        hist_layout=hist_layout,
        device=device,
    )
    if step.hist_bank is not None:
        step.hist_bank.zero_()
    g = torch.Generator().manual_seed(prompt_len)
    channels = step.conv_state.shape[2]
    lines = step.conv_state.cpu()
    for r in range(batch):
        prompt = (0.3 * torch.randn((prompt_len, channels), generator=g)).to(
            torch.bfloat16
        )
        lines[int(step.conv_state_indices[r])] = vllm_prefill_rows(prompt, conv_rows)
    step.conv_state.copy_(lines.to(device))
    return step


@pytest.mark.parametrize("prompt_len", [1, 2, 3, 17])
@pytest.mark.parametrize("tokens,conv_rows", [(1, 3), (4, 6), (4, 8), (8, 10), (8, 12)])
def test_handoff_reference_matches_vllm_update(tokens, conv_rows, prompt_len):
    """CPU: with zeroed metadata the reference's conv reads rows 0..2 (vLLM's prefill rows) and computes vLLM's
    causal_conv1d_update conv (vllm_update, a local model of it): the K history buffer's appended rows equal vLLM's conv
    output normalized and rounded to FP16 bit for bit, and the n new conv inputs land in rows (3 + t) mod R_c (positions
    3 + t)."""
    conv_rows = max(conv_rows, tokens + 2)
    step = _handoff_step(tokens, 3, prompt_len, conv_rows, "canonical", "cpu")
    heads = step.heads
    ref = reference_step(
        step.x,
        step.ab,
        step.conv_weight,
        step.conv_state,
        step.conv_state_indices,
        step.gate_params,
        step.state,
        step.k_hist,
        step.u_hist,
        step.g_hist,
        step.state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        scale=SCALE,
        silu="ex2rcp",
    )
    for r in range(3):
        n, line, slot = (
            int(step.valid_len[r]),
            int(step.conv_state_indices[r]),
            int(step.state_indices[r]),
        )
        x = step.x[r * tokens : r * tokens + n]
        y = vllm_update(step.conv_state[line], x, step.conv_weight)
        k = (
            y[:, heads * 192 : heads * 576].view(n, 3, heads, 128).transpose(1, 2)
        )  # K [3, H, 128] (checkpoint order)
        k = (k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)).half()
        assert torch.equal(
            ref["k_hist"][slot, :, :n].view(torch.int16),
            k.permute(1, 0, 2, 3).view(torch.int16),
        )
        rows = [(3 + t) % conv_rows for t in range(n)]
        assert torch.equal(
            ref["conv_state"][line, rows].view(torch.int16), x.view(torch.int16)
        )
        kept = [i for i in range(3) if i not in rows]
        assert torch.equal(
            ref["conv_state"][line, kept].view(torch.int16),
            step.conv_state[line, kept].view(torch.int16),
        ), "a prompt row rewritten"


HANDOFF = [
    (8, 4, 10),
    (8, 4, 12),
    (8, 32, 12),
    (4, 8, 6),
    (4, 64, 8),
    (1, 8, 3),
    (3, 4, 5),
]


@GPU
# Default tier: each kernel path and history layout once, each T once, and vLLM's R_c = T + 2 once per path.
@pytest.mark.parametrize(
    "tokens,batch,conv_rows,fused,hist_layout",
    tier(
        [
            c + (f, lay)
            for lay in ("banked", "canonical")
            for f in (True, False)
            for c in HANDOFF
        ],
        lambda c: c[3:],
        lambda c: c[0],
        lambda c: c[3] if c[2] <= c[0] + 2 else None,
    ),
)
def test_handoff_zero_metadata(tokens, batch, conv_rows, fused, hist_layout):
    """GPU: a fresh-after-prefill batch (ring_start = hist_len = hist_bank = 0, vLLM's prefill rows 0..2, every other
    conv row NaN) at vLLM's history size R_c = T + 2 and the package's: the op matches the reference (which
    test_handoff_reference_matches_vllm_update ties to vLLM's causal_conv1d_update), reads no other conv row, and
    writes rows 3..."""
    conv_rows = max(conv_rows, tokens + 2)
    step = _handoff_step(
        tokens, batch, 17 if tokens != 3 else 2, conv_rows, hist_layout, "cuda"
    )
    bufs = step.mutable()
    out = gdp_kernels.gdp_conv_replay(
        *step.args(bufs),
        scale=SCALE,
        enable_pdl=True,
        stochastic_rounding="none",
        zero_inactive_out=True,
        fused=fused,
        **step.layout_kwargs(),
    )
    torch.cuda.synchronize()
    # (banked with hist_len 0 and bank 0: the append slots S k + t = t, the reference's canonical (0 + 0 + t) mod R.)
    ref = reference_step(
        step.x,
        step.ab,
        step.conv_weight,
        step.conv_state,
        step.conv_state_indices,
        step.gate_params,
        step.state,
        step.k_hist,
        step.u_hist,
        step.g_hist,
        step.state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        scale=SCALE,
    )
    assert not out.isnan().any()
    compare(step, bufs, out, ref, zero_rows=True)
