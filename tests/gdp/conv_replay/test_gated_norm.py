# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay(..., gated_norm=(z, weight, eps)) (gdp_conv_replay_kernels/gated_norm.py) and launch_dependents.

- Numerics: against an FP64 gated RMSNorm of the op's un-normed output (same step), every live value within one BF16
  step of the row's largest value (|got - ref| <= 2^-7 max_row |ref|), and at most 1 % of values not the FP64 value's
  BF16 rounding (the kernel's FP32 approximate ex2 / rcp / sqrt and summation order); every evolved tensor
  byte-identical to the norm-off step; rows the op does not compute untouched / +0.
- Placements: every epilogue implementation and the standalone kernel write the same bytes (fused and separate, small
  batch and CLC multi-wave); a norm-on call's plan is its dispatch.GATED_NORM_TABLE bucket's (family, placement,
  fused knobs, separate options), independent of the norm-off tables.
- Host path: the cached launcher (a second call of the same form) gives the full path's bytes; a bad z / weight raises
  ValueError there as on the full path; CUDA-graph capture and replay.
- launch_dependents: a PDL dependent that copies out right after its griddepcontrol.wait sees the final out.
- gated_rmsnorm (generic rows): against FP64, and the standalone placement's bytes on the op's un-normed output.
Agreement with vLLM's Triton RMSNormGated (<= 1 BF16 ulp on few elements: another operation order) needs that kernel
and is not checked here."""

from __future__ import annotations

import cutlass.cute as cute
import pytest
import torch
import torch.nn.functional as F

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from fixtures import GPU, SCALE, bits, make_step, tier
from flashinfer.gdp_conv_replay_kernels import dispatch, op

EPS = 1e-5
HEADS = 10


def _setup(tokens, batch, layout="banked", seed=0):
    ring = 2 * (8 + tokens) if layout == "banked" else 8 + 2 * tokens
    step = make_step(
        tokens,
        batch,
        HEADS,
        seed=seed or tokens * 100 + batch,
        ring=ring,
        hist_layout=layout,
    )
    g = torch.Generator(device="cuda").manual_seed(7)
    z = step.proj[:, : 64 * HEADS]
    z.copy_((2.0 * torch.randn(z.shape, generator=g, device="cuda")).to(torch.bfloat16))
    z[
        :, ::97
    ] = -100.0  # gates below -88.7: the fast exp overflows, the gate factor is -0 (gated_norm.silu_gate)
    weight = (1.0 + 0.5 * torch.randn(64 * HEADS, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    return step, z, weight


def _run(step, fused, zero_inactive_out=True, out=None, **kw):
    kw.setdefault("enable_pdl", True)
    bufs = step.mutable()
    if out is None:
        out = torch.full(
            (step.valid_len.shape[0], step.tokens, step.heads, 64),
            float("nan"),
            dtype=torch.bfloat16,
            device="cuda",
        )
    gdp_kernels.gdp_conv_replay(
        *step.args(bufs),
        scale=SCALE,
        out=out,
        zero_inactive_out=zero_inactive_out,
        fused=fused,
        **step.layout_kwargs(),
        **kw,
    )
    return out, bufs


def _live(step):
    batch, tokens = step.valid_len.shape[0], step.tokens
    active = (step.state_indices >= 0).cpu()
    live = torch.zeros(batch, tokens, dtype=torch.bool)
    for r in range(batch):
        live[r, : int(step.valid_len[r])] = bool(active[r])
    return live


def _reference64(x, z, weight, eps):
    """FP64 gated RMSNorm per (token, head) of x [B, T, H, 64] with z [B*T, 64 H] (unrounded)."""
    b, t, h, v = x.shape
    y = x.double() * F.silu(z.double()).view(b, t, h, v)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return y * weight.double().view(h, v)


# (T, B, fused, layout, zero_inactive_out). B * H > 4 x SMs (B >= 60 at H10 on 148 SMs) runs several items per CTA.
CASES = [
    (1, 4, True, "banked", True),
    (1, 4, False, "banked", True),
    (2, 6, True, "banked", False),
    (3, 9, True, "banked", True),
    (3, 9, False, "canonical", True),
    (4, 40, False, "banked", True),
    (5, 7, True, "banked", True),
    (6, 7, False, "banked", False),
    (8, 4, True, "banked", True),
    (8, 12, False, "banked", True),
    (8, 80, True, "banked", True),
    (8, 80, False, "banked", False),
    (6, 80, True, "canonical", True),
    (1, 96, False, "banked", True),
]


@GPU
# Default tier: every placement once per kernel path, the canonical layout and zero_inactive_out=False once per
# placement.
@pytest.mark.parametrize(
    "tokens,batch,fused,layout,zero_inactive_out,placement",
    tier(
        [
            c + (p,)
            for p in ("epilogue_lanes", "standalone", "epilogue_smem_rows")
            for c in CASES
        ],
        lambda c: (c[5], c[2]),
        lambda c: (c[5], c[3]),
        lambda c: (c[5], c[4]),
    ),
)
def test_gated_norm(tokens, batch, fused, layout, zero_inactive_out, placement):
    step, z, weight = _setup(tokens, batch, layout)
    plain, plain_bufs = _run(step, fused, zero_inactive_out)
    normed, normed_bufs = _run(
        step,
        fused,
        zero_inactive_out,
        gated_norm=(z, weight, EPS),
        gated_norm_placement=placement,
    )
    for name in plain_bufs:
        assert torch.equal(bits(plain_bufs[name]), bits(normed_bufs[name])), name
    live = _live(step)
    # Rows the op does not compute: +0 with zero_inactive_out, else as the op without the norm leaves them.
    assert torch.equal(bits(normed)[~live], bits(plain)[~live])
    if zero_inactive_out:
        assert (bits(normed)[~live] == 0).all(), "padding and dead rows stay +0"
    ref = _reference64(plain, z, weight, EPS)[live.cuda()]
    got = normed[live.cuda()].double()
    assert torch.isfinite(got).all()
    row_max = ref.abs().amax(-1, keepdim=True)
    assert ((got - ref).abs() <= 2.0**-7 * row_max).all()
    assert (got != ref.to(torch.bfloat16).double()).double().mean() < 0.01


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [
        (1, 4, True),
        (1, 96, False),
        (3, 9, False),
        (8, 12, True),
        (8, 80, True),
        (8, 80, False),
        (2, 200, None),
        (3, 3300, None),
    ],
)
def test_placements_bit_identical(tokens, batch, fused):
    """Every epilogue implementation and the standalone kernel write the same bytes (one arithmetic, gated_norm.py)."""
    step, z, weight = _setup(tokens, batch)
    a, _ = _run(
        step, fused, gated_norm=(z, weight, EPS), gated_norm_placement="epilogue_lanes"
    )
    for placement in gdp_kernels.gated_norm.PLACEMENTS[
        1:
    ]:  # the other epilogue implementations, then standalone
        b, _ = _run(
            step, fused, gated_norm=(z, weight, EPS), gated_norm_placement=placement
        )
        assert torch.equal(bits(a), bits(b)), placement


def test_placement_dispatch():
    """GATED_NORM_TABLE: per arch, T and head bucket three tables (family, knobs, separate), each covering every item
    count in order (GATED_NORM_LAYOUT's replacements likewise). A norm-on call's plan is its bucket's rows: the family
    (unless the call forces one), that family's placement (unless forced), the fused knob set (with the layout's
    LAYOUT_FUSED_KNOBS) or the separate options; norm off has no placement."""
    knob_names = gdp_kernels.fused.FusedConvGdpKernel.KNOBS
    tops = {
        "sm_100": (3, 5, 7, 10, 15, 21, 30, 56),
        "sm_103": (3, 5, 7, 10, 15, 21, 30, 56),
    }
    for arch, buckets in dispatch.GATED_NORM_HEADS.items():
        assert len(buckets) == len(tops[arch]) + 1
        for heads in range(1, 2049):
            assert dispatch.gated_norm_heads(heads, arch) == next(
                (
                    b
                    for b, top in zip(buckets, tops[arch], strict=False)
                    if heads <= top
                ),
                80,
            )

    def check(tables, names):
        assert set(tables) == set(names)
        for name in names:
            rows = tables[name]
            assert rows[0][0] == 1 and rows[-1][1] == dispatch._UNBOUNDED
            for a, b in zip(rows, rows[1:], strict=False):
                assert b[0] == a[1] + 1 and a[0] <= a[1]
            for r in rows:
                if name == "family":
                    assert len(r) == 5 and r[2] in (True, False)
                    assert (
                        r[3] in gdp_kernels.gated_norm.PLACEMENTS
                        and r[4] in gdp_kernels.gated_norm.PLACEMENTS
                    )
                elif name == "knobs":
                    assert (
                        len(r) == 3
                        and isinstance(r[2], dict)
                        and set(r[2]) <= knob_names
                    ), r
                else:
                    assert (
                        len(r) == 4
                        and isinstance(r[2], dict)
                        and isinstance(r[3], dict)
                    )
                    # codegen_options: a tuple of known option names (a bare string would be read letter by letter)
                    options = r[2].get("codegen_options", ())
                    assert (
                        isinstance(options, tuple)
                        and set(options) <= gdp_kernels.conv.CODEGEN_OPTIONS
                    ), options

    def row(rows, items):
        return next(r for r in rows if r[0] <= items <= r[1])

    for layout in dispatch.GATED_NORM_LAYOUT.values():
        for arch, by_t in layout.items():
            for by_h in by_t.values():
                assert set(by_h) <= set(dispatch.GATED_NORM_HEADS[arch])
                for tables in by_h.values():
                    check(tables, [n for n in ("family", "knobs") if n in tables])
    for arch in ("sm_100", "sm_103"):
        for tokens in range(1, 9):
            assert set(dispatch.GATED_NORM_TABLE[arch][tokens]) == set(
                dispatch.GATED_NORM_HEADS[arch]
            )
            for tables in dispatch.GATED_NORM_TABLE[arch][tokens].values():
                check(tables, ("family", "knobs", "separate"))
            for heads in (3, 5, 6, 10, 12, 15, 24, 30, 80):
                for batch in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512):
                    items = batch * heads
                    for layout in ("banked", "canonical"):
                        tables = dispatch.gated_norm_tables(arch, tokens, heads, layout)
                        _, _, fused, fused_placement, separate_placement = row(
                            tables["family"], items
                        )
                        placement = {True: fused_placement, False: separate_placement}
                        off = dispatch._select(arch, tokens, batch, heads, None, layout)
                        assert off.gated_norm is None
                        on = dispatch._select(
                            arch, tokens, batch, heads, None, layout, True
                        )
                        assert on.fused == fused and on.gated_norm == placement[fused]
                        knobs = row(tables["knobs"], items)[
                            2
                        ] | dispatch.LAYOUT_FUSED_KNOBS.get(layout, {})
                        knobs = tuple(sorted(knobs.items()))
                        _, _, conv, gdp = row(tables["separate"], items)
                        for fam in (True, False):
                            forced = dispatch._select(
                                arch, tokens, batch, heads, fam, layout, True
                            )
                            assert (
                                forced.fused == fam
                                and forced.gated_norm == placement[fam]
                            )
                            if fam:
                                assert (
                                    forced.knobs == knobs
                                    and not forced.conv
                                    and not forced.gdp
                                )
                            else:
                                assert (
                                    dict(forced.conv) == conv
                                    and dict(forced.gdp) == gdp
                                    and forced.knobs == ()
                                )
                            assert (on == forced) == (fam == fused)
                        forced = dispatch._select(
                            arch, tokens, batch, heads, None, layout, "standalone"
                        )
                        assert (
                            forced.gated_norm == "standalone" and forced.fused == fused
                        )
                        assert (forced.knobs, dict(forced.conv), dict(forced.gdp)) == (
                            on.knobs,
                            dict(on.conv),
                            dict(on.gdp),
                        )


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused", [(1, 4, True), (3, 16, False), (8, 80, None)]
)
def test_fast_path(tokens, batch, fused, monkeypatch):
    """The cached launcher (second and later calls of a form) writes the full path's bytes, also with a new z / weight
    of the same layout; a bad z or weight raises ValueError on the fast path as on the full path; norm on and off
    calls of one shape keep separate launchers."""
    step, z, weight = _setup(tokens, batch)
    kw = dict(gated_norm=(z, weight, EPS))
    monkeypatch.setattr(op, "VALIDATE", True)
    full, _ = _run(step, fused, **kw)
    monkeypatch.setattr(op, "VALIDATE", False)
    op._LAUNCHERS.clear()
    for _ in range(3):
        fast, _ = _run(step, fused, **kw)
        assert torch.equal(bits(fast), bits(full))
        plain, _ = _run(step, fused)
    assert not torch.equal(bits(plain), bits(full))
    z2 = torch.empty_strided(z.shape, z.stride(), dtype=z.dtype, device="cuda")
    z2.copy_(z)
    fast, _ = _run(step, fused, gated_norm=(z2, weight.clone(), EPS))
    assert torch.equal(bits(fast), bits(full))
    misaligned = torch.empty(z.numel() + 8, dtype=z.dtype, device="cuda")[
        1 : 1 + z.numel()
    ].view(z.shape)
    for bad in (
        (misaligned, weight, EPS),
        (z.float(), weight, EPS),
        (z, weight.float(), EPS),
        (z, weight[:-8], EPS),
        (z, weight, float("nan")),
        (z, weight),
        "nope",
    ):
        with pytest.raises(ValueError):
            _run(step, fused, gated_norm=bad)
    with pytest.raises(ValueError, match="gated_norm_placement"):
        _run(step, fused, gated_norm_placement="standalone")
    with pytest.raises(ValueError, match="gated_norm_placement"):
        _run(step, fused, gated_norm=(z, weight, EPS), gated_norm_placement="nowhere")


@GPU
@pytest.mark.parametrize(
    "tokens,batch,placement",
    [(1, 4, "epilogue_lanes"), (3, 80, "standalone"), (8, 12, None)],
)
def test_cuda_graph(tokens, batch, placement):
    """Captured with the norm (and launch_dependents), a replay writes the eager call's bytes."""
    step, z, weight = _setup(tokens, batch)
    kw = dict(
        gated_norm=(z, weight, EPS),
        gated_norm_placement=placement,
        launch_dependents=True,
    )
    eager, _ = _run(step, None, **kw)
    bufs = step.mutable()
    initial = {n: t.clone() for n, t in bufs.items()}
    out = torch.full_like(eager, float("nan"))

    def call():
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            out=out,
            zero_inactive_out=True,
            **step.layout_kwargs(),
            **{"enable_pdl": True, **kw},
        )

    call()
    for n, t in initial.items():
        bufs[n].copy_(t)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for n, t in initial.items():
        bufs[n].copy_(t)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out), bits(eager))


class _Copy:
    """A PDL dependent kernel: copies a BF16 tensor right after griddepcontrol.wait."""

    @cute.jit
    def __call__(self, src: cute.Tensor, dst: cute.Tensor, stream):
        n = cute.size(src)
        self.kernel(src, dst).launch(
            grid=((n + 255) // 256, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, src: cute.Tensor, dst: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * 256 + tidx
        cute.arch.griddepcontrol_wait()
        if i < cute.size(src):
            dst[i] = src[i]


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused,placement",
    [
        (1, 4, True, None),
        (3, 80, False, "standalone"),
        (8, 80, True, "epilogue_lanes"),
        (8, 200, False, None),
        (2, 16, None, "standalone"),
    ],
)
def test_launch_dependents_dependent_reads_final_out(tokens, batch, fused, placement):
    """With launch_dependents the op's last kernel releases its PDL dependents early; a dependent that reads out right
    after its griddepcontrol.wait sees every byte of the finished step (also without the norm)."""
    from flashinfer.gdp_conv_replay_kernels.host import (
        compile_arch,
        compile_ffi,
        env_stream,
        ffi_views,
    )

    step, z, weight = _setup(tokens, batch)
    for kw in (dict(gated_norm=(z, weight, EPS), gated_norm_placement=placement), {}):
        want, _ = _run(step, fused, **kw)
        bufs = step.mutable()
        initial = {n: t.clone() for n, t in bufs.items()}
        out = torch.full_like(want, float("nan"))
        dst = torch.full_like(want, float("nan"))
        fn = compile_ffi(
            _Copy(),
            compile_arch(torch.cuda.get_device_capability()),
            *ffi_views((out.view(-1), dst.view(-1))),
            env_stream(),
        )
        for _ in range(3):
            out.fill_(float("nan"))
            dst.fill_(float("nan"))
            for n, t in initial.items():
                bufs[n].copy_(t)
            gdp_kernels.gdp_conv_replay(
                *step.args(bufs),
                scale=SCALE,
                out=out,
                zero_inactive_out=True,
                fused=fused,
                launch_dependents=True,
                **step.layout_kwargs(),
                **{"enable_pdl": True, **kw},
            )
            fn(out.view(-1), dst.view(-1))
            torch.cuda.synchronize()
            assert torch.equal(bits(dst), bits(want)) and torch.equal(
                bits(out), bits(want)
            )


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused", [(1, 9, True), (3, 9, False), (8, 80, None)]
)
def test_null_block_id_and_no_pdl(tokens, batch, fused):
    """null_block_id=0 with padding rows on slot 0 (the standalone kernel's own padding test), and pdl=False (the
    first kernel launched without PDL; the standalone norm still the PDL dependent of the GDP / fused kernel): the same
    bytes as the plain call, padding rows +0, history buffers untouched."""
    slots = torch.arange(1, batch + 1, dtype=torch.int32)
    slots[2::5] = 0
    ring = 2 * (8 + tokens)
    step = make_step(
        tokens,
        batch,
        HEADS,
        seed=77 + batch,
        ring=ring,
        hist_layout="banked",
        pool=batch + 1,
        state_indices=slots.tolist(),
    )
    g = torch.Generator(device="cuda").manual_seed(3)
    z = step.proj[:, : 64 * HEADS]
    z.copy_((2.0 * torch.randn(z.shape, generator=g, device="cuda")).to(torch.bfloat16))
    weight = (1.0 + 0.5 * torch.randn(64 * HEADS, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    plain, plain_bufs = _run(step, fused, null_block_id=0)
    ref = None
    for placement in ("epilogue_lanes", "standalone"):
        for pdl in (True, False):
            normed, bufs = _run(
                step,
                fused,
                null_block_id=0,
                enable_pdl=pdl,
                gated_norm=(z, weight, EPS),
                gated_norm_placement=placement,
            )
            for name in plain_bufs:
                assert torch.equal(bits(plain_bufs[name]), bits(bufs[name])), (
                    placement,
                    pdl,
                    name,
                )
            assert (bits(normed)[2::5] == 0).all(), (placement, pdl)
            ref = normed if ref is None else ref
            assert torch.equal(bits(normed), bits(ref)), (placement, pdl)


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused", [(1, 4, True), (3, 9, False), (8, 80, True), (3, 3300, None)]
)
def test_gated_rmsnorm_matches_standalone(tokens, batch, fused):
    """gdp_kernels.gdp_gated_rmsnorm on the op's un-normed output writes the standalone placement's bytes on every live row
    (same kernel arithmetic and lane layout; T3 B3300 H10 = 99000 rows x heads takes the 4-lane form), out of place and
    in place."""
    step, z, weight = _setup(tokens, batch)
    plain, _ = _run(step, fused)
    normed, _ = _run(
        step, fused, gated_norm=(z, weight, EPS), gated_norm_placement="standalone"
    )
    live = _live(step).cuda()
    x = plain.view(-1, HEADS, 64)
    got = gdp_kernels.gdp_gated_rmsnorm(x, z, weight, EPS, enable_pdl=True)
    assert torch.equal(bits(got.view(plain.shape)[live]), bits(normed[live]))
    inplace = plain.clone()
    assert (
        gdp_kernels.gdp_gated_rmsnorm(
            inplace.view(-1, HEADS, 64),
            z.view(-1, HEADS, 64),
            weight,
            EPS,
            out=inplace.view(-1, HEADS, 64),
            enable_pdl=False,
        ).data_ptr()
        == inplace.data_ptr()
    )
    assert torch.equal(bits(inplace[live]), bits(normed[live]))


@GPU
@pytest.mark.parametrize("rows,heads", [(1, 1), (7, 6), (300, 24), (2049, 80)])
def test_gated_rmsnorm_fp64(rows, heads):
    """gdp_kernels.gdp_gated_rmsnorm on generic rows against FP64 (the bounds of test_gated_norm), with a strided z (a
    column window of a wider buffer), the 2-D and 3-D forms; bad arguments raise ValueError."""
    g = torch.Generator(device="cuda").manual_seed(rows + heads)
    x = (0.5 * torch.randn(rows, heads, 64, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    wide = (2.0 * torch.randn(rows, 72 * heads + 8, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    z = wide[:, 8 : 8 + 64 * heads]
    z[:, ::97] = -100.0
    weight = (1.0 + 0.5 * torch.randn(64 * heads, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    got = gdp_kernels.gdp_gated_rmsnorm(x, z, weight, EPS)
    assert torch.equal(
        bits(
            gdp_kernels.gdp_gated_rmsnorm(x.view(rows, -1), z, weight, EPS).view(
                got.shape
            )
        ),
        bits(got),
    )
    ref = _reference64(x.view(1, rows, heads, 64), z, weight, EPS).view(got.shape)
    row_max = ref.abs().amax(-1, keepdim=True)
    assert (
        torch.isfinite(got).all()
        and ((got.double() - ref).abs() <= 2.0**-7 * row_max).all()
    )
    assert (got.double() != ref.to(torch.bfloat16).double()).double().mean() < 0.01
    for bad in (
        dict(x=x.float()),
        dict(z=z[:, 1 : 65 * heads - 63]),
        dict(weight=weight[1:]),
        dict(eps=-1.0),
        dict(x=x[:, :, :32]),
        dict(x=x[:, :0]),
    ):
        kw = dict(x=x, z=z, weight=weight, eps=EPS) | bad
        with pytest.raises(ValueError):
            gdp_kernels.gdp_gated_rmsnorm(**kw)


@GPU
def test_gated_rmsnorm_rows_dynamic():
    """Row counts share one compiled function per layout (rows is a run-time extent; the lane layout switches at
    GatedNormKernel.FOUR_LANES_FROM_ROWS rows x heads); rows == 0 returns out untouched; each result matches the same
    rows normed alone."""
    heads = 6
    g = torch.Generator(device="cuda").manual_seed(3)
    weight = (1.0 + 0.5 * torch.randn(64 * heads, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    x = (0.5 * torch.randn(512, heads, 64, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    z = (2.0 * torch.randn(512, heads, 64, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    full = gdp_kernels.gdp_gated_rmsnorm(x, z, weight, EPS)
    compiled = len(op._RMSNORM_COMPILED)
    for rows in (1, 7, 100, 511):
        assert torch.equal(
            bits(gdp_kernels.gdp_gated_rmsnorm(x[:rows], z[:rows], weight, EPS)),
            bits(full[:rows]),
        )
    assert len(op._RMSNORM_COMPILED) == compiled
    empty = torch.empty(0, heads, 64, dtype=torch.bfloat16, device="cuda")
    assert gdp_kernels.gdp_gated_rmsnorm(empty, empty, weight, EPS).shape == (
        0,
        heads,
        64,
    )
