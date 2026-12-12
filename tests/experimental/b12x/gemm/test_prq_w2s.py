"""Dense PRQ A4 with W2-s block scales (shared experts): the packed PRQ GEMM against an
NVFP4 control fed with the W2-s operand (codes unchanged, s8 = T_G[|g|], global G)."""

import pytest
import torch

from tests.experimental.b12x.moe.prq2_validation import expand_prq2_projection
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

SHAPES = [(1, 128, 512), (64, 256, 1024), (2048, 1024, 1024)]


def _device():
    from ..conftest import require_b12x

    return require_b12x()


def _weights(recipe, group, n, k, generator, device):
    from b12x._lib.prq_codec import pack_p3_seeds

    if recipe == "prq3":
        seeds = pack_p3_seeds(torch.randint(0, 4096, (n, k // 4), generator=generator))
    else:
        per_seed = 16 if recipe == "prq1" else 8
        seeds = torch.randint(0, 65536, (n, k // per_seed), generator=generator).to(
            torch.uint16
        )
    # |g| bytes 2..24 with signs and 2 % zero groups, like the Nemotron-H export.
    mag = torch.randint(2, 25, (n, k // group), generator=generator)
    mag = torch.where(torch.rand(mag.shape, generator=generator) < 0.02, 0, mag)
    sign = torch.randint(2, mag.shape, generator=generator) << 7
    scales = (mag | sign).to(torch.uint8).view(torch.float8_e4m3fn)
    a_w = (6.0 * scales.float().abs().max() * 2.1).reshape(1).bfloat16()
    return seeds.to(device).view(torch.uint8), scales.to(device), a_w


@parametrize_product(
    {"recipe": ["prq2", "prq1", "prq3"], "group": [128, 32, 16], "m,n,k": SHAPES},
    regular=pairwise_product_cases,  # --full: all 27 cells
)
def test_dense_w2s_matches_nvfp4_control(recipe, group, m, n, k):
    device = _device()
    from b12x._lib.prq_codec import w2s_global, w2s_scale_table
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    generator = torch.Generator().manual_seed(1207 + m + group)
    seeds, scales, a_w = _weights(recipe, group, n, k, generator, device)
    g = w2s_global(a_w).to(device)
    codec = {"prq2": "p2", "prq1": "p1", "prq3": "p3"}[recipe]
    payload, swizzled = expand_prq2_projection(seeds[None], scales[None], codec=codec)
    table = w2s_scale_table(g).to(device)  # [1, 128]
    w2s_bytes = table[0][swizzled[0].view(torch.uint8).long()]
    unit = torch.ones(1, device=device, dtype=torch.float32)
    weights = {
        "w1": blockscaled.pack_weight(seeds, scales, recipe=recipe),
        "w2s": blockscaled.pack_weight(seeds, scales, recipe=recipe, global_scale=g),
        "w1_control": blockscaled.pack_weight(
            payload[0], swizzled[0].view(torch.uint8), global_scale=unit, recipe="nvfp4"
        ),
        "w2s_control": blockscaled.pack_weight(
            payload[0],
            w2s_bytes.to(torch.uint8),
            global_scale=g.reshape(1).contiguous(),
            recipe="nvfp4",
        ),
    }
    source = torch.randn(
        m,
        k,
        device=device,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=device).manual_seed(5 + m),
    )
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    out = {}
    for name, weight in weights.items():
        with prepared(source, weight, **options) as plan:
            out[name] = blockscaled.mm(
                source, weight, plan=plan, activation_global_scale=unit
            )
            if name == "w2s":
                # A producer-quantized activation (global 1) gives the same bits.
                from b12x.preparation.types import require_prepared

                state = require_prepared(
                    plan, "gemm.blockscaled_precision", source.device
                )
                state = getattr(state, "resolve_rows", lambda rows: state)(m)
                sf_start = state.offsets[0]
                scale_size = (m + 127) // 128 * ((k // 16 + 3) // 4) * 512
                values = state.workspace[: m * k // 2].view(m, k // 2).clone()
                block_scales = state.workspace[sf_start : sf_start + scale_size].clone()
                prequantized = blockscaled.mm_nvfp4_input(
                    values, block_scales, weight, plan=plan
                )
                assert torch.equal(prequantized, out[name])
    # W2-s keeps the W1 relation to its control (bitwise when W1 is bitwise).
    w1_bitwise = torch.equal(out["w1"], out["w1_control"])
    w2s_bitwise = torch.equal(out["w2s"], out["w2s_control"])
    rel = (
        (out["w2s"].float() - out["w2s_control"].float()).norm()
        / out["w2s_control"].float().norm()
    ).item()
    # Evidence line (pytest -s): which cells match bit for bit, which use the 0.004 limit.
    print(
        f"W2S-DENSE recipe={recipe} group={group} m={m} n={n} k={k} "
        f"w1_bitwise={w1_bitwise} w2s_bitwise={w2s_bitwise} rel_l2={rel:.3e} "
        f"check={'bitwise' if w1_bitwise else 'rel_l2<0.004'}"
    )
    if w1_bitwise:
        assert w2s_bitwise
    else:
        assert rel < 0.004
    # The scales change the result (the W2-s scale differs from |g| in most blocks).
    change = (out["w2s"].float() - out["w1"].float()).norm() / out["w1"].float().norm()
    assert change > 1e-3


def test_dense_w2s_a16_ignores_the_w2s_global():
    """A16 (decode) of a W2-s weight equals A16 of the plain weight."""
    device = _device()
    from b12x._lib.prq_codec import w2s_global
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    generator = torch.Generator().manual_seed(77)
    seeds, scales, a_w = _weights("prq2", 128, 256, 1024, generator, device)
    source = torch.randn(4, 1024, device=device, dtype=torch.bfloat16)
    out = []
    for weight in (
        blockscaled.pack_weight(seeds, scales, recipe="prq2"),
        blockscaled.pack_weight(
            seeds, scales, recipe="prq2", global_scale=w2s_global(a_w).to(device)
        ),
    ):
        with prepared(source, weight, activation_mode="a16") as plan:
            out.append(blockscaled.mm(source, weight, plan=plan))
    assert torch.equal(out[0], out[1])


@parametrize_product(
    {
        "book": ["dual32", "lcg64", "knuth64"],
        "group": [128, 32, 16],
        "m,n,k": SHAPES[1:],
    },
    regular=pairwise_product_cases,  # --full: all 18 cells
)
def test_dense_w2s_p1_codebooks(book, group, m, n, k, monkeypatch):
    """Dense PRQ1 W2-s for every P1 seed codebook (dual32 passed explicitly):
    bitwise equal to the NVFP4 control fed with the W2-s operand."""
    device = _device()
    from b12x._lib.prq_codec import w2s_global, w2s_scale_table
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # The control expansion decodes P1 seeds with the default codebook; point it at `book`.
    monkeypatch.setenv("B12X_PRQ1_PRNG", book)
    generator = torch.Generator().manual_seed(1211 + m + group + len(book))
    seeds, scales, a_w = _weights("prq1", group, n, k, generator, device)
    g = w2s_global(a_w).to(device)
    payload, swizzled = expand_prq2_projection(seeds[None], scales[None], codec="p1")
    # Pack and run under a different default: the kernels must follow p1_codebook.
    monkeypatch.setenv(
        "B12X_PRQ1_PRNG",
        {"dual32": "lcg64", "lcg64": "knuth64", "knuth64": "dual32"}[book],
    )
    table = w2s_scale_table(g).to(device)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    weights = {
        "w1": blockscaled.pack_weight(seeds, scales, recipe="prq1", p1_codebook=book),
        "w2s": blockscaled.pack_weight(
            seeds, scales, recipe="prq1", p1_codebook=book, global_scale=g
        ),
        "w1_control": blockscaled.pack_weight(
            payload[0], swizzled[0].view(torch.uint8), global_scale=unit, recipe="nvfp4"
        ),
        "w2s_control": blockscaled.pack_weight(
            payload[0],
            table[0][swizzled[0].view(torch.uint8).long()].to(torch.uint8),
            global_scale=g.reshape(1).contiguous(),
            recipe="nvfp4",
        ),
    }
    source = torch.randn(
        m,
        k,
        device=device,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=device).manual_seed(7 + m),
    )
    out = {}
    for name, weight in weights.items():
        with prepared(
            source, weight, activation_mode="quantized", activation_global_scale=unit
        ) as plan:
            out[name] = blockscaled.mm(
                source, weight, plan=plan, activation_global_scale=unit
            )
    w1_bitwise = torch.equal(out["w1"], out["w1_control"])
    w2s_bitwise = torch.equal(out["w2s"], out["w2s_control"])
    print(
        f"W2S-P1-DENSE book={book} group={group} m={m} n={n} k={k} w1_bitwise={w1_bitwise} w2s_bitwise={w2s_bitwise}"
    )
    assert (
        w2s_bitwise
        if w1_bitwise
        else (
            (out["w2s"].float() - out["w2s_control"].float()).norm()
            / out["w2s_control"].float().norm()
            < 0.004
        )
    )


@parametrize_product(
    {"recipe": ["prq2", "prq1", "prq3"], "group": [128, 16], "m,n,k": SHAPES},
    regular=pairwise_product_cases,  # --full: all 18 cells
)
def test_dense_static_input_scale_matches_nvfp4_control(recipe, group, m, n, k):
    """Dense PRQ A4 with a static activation multiplier gs = 1 / input_scale
    (ModelOpt input_scale = A_x / 2688), W1 and W2-s: the same bits as the NVFP4
    control fed with the same gs (bitwise when W1 at gs 1 is bitwise)."""
    device = _device()
    from b12x._lib.prq_codec import w2s_global, w2s_scale_table
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    generator = torch.Generator().manual_seed(1301 + m + group)
    seeds, scales, a_w = _weights(recipe, group, n, k, generator, device)
    g = w2s_global(a_w).to(device)
    codec = {"prq2": "p2", "prq1": "p1", "prq3": "p3"}[recipe]
    payload, swizzled = expand_prq2_projection(seeds[None], scales[None], codec=codec)
    w2s_bytes = w2s_scale_table(g).to(device)[0][swizzled[0].view(torch.uint8).long()]
    unit = torch.ones(1, device=device, dtype=torch.float32)
    a_x = 11.3125  # a measured routed FC1 A_x
    gs = torch.div(
        unit, torch.tensor([a_x], dtype=torch.float32, device=device) / 2688.0
    )
    weights = {
        "w1": blockscaled.pack_weight(seeds, scales, recipe=recipe),
        "w2s": blockscaled.pack_weight(seeds, scales, recipe=recipe, global_scale=g),
        "w1_control": blockscaled.pack_weight(
            payload[0], swizzled[0].view(torch.uint8), global_scale=unit, recipe="nvfp4"
        ),
        "w2s_control": blockscaled.pack_weight(
            payload[0],
            w2s_bytes.to(torch.uint8),
            global_scale=g.reshape(1).contiguous(),
            recipe="nvfp4",
        ),
    }
    # Inputs around A_x with outliers past it (saturated block scales).
    source = torch.randn(
        m, k, device=device, generator=torch.Generator(device=device).manual_seed(9 + m)
    )
    source = (source * (a_x / 8)).bfloat16()
    source[:, ::97] = a_x * 1.5
    out = {}
    for name, weight in weights.items():
        for tag, scale in (("unit", unit), ("static", gs)):
            with prepared(
                source,
                weight,
                activation_mode="quantized",
                activation_global_scale=scale,
            ) as plan:
                out[name, tag] = blockscaled.mm(
                    source, weight, plan=plan, activation_global_scale=scale
                )
    for kind in ("w1", "w2s"):
        unit_bitwise = torch.equal(out[kind, "unit"], out[kind + "_control", "unit"])
        bitwise = torch.equal(out[kind, "static"], out[kind + "_control", "static"])
        ref = out[kind + "_control", "static"].float()
        rel = ((out[kind, "static"].float() - ref).norm() / ref.norm()).item()
        print(
            f"AX-DENSE {kind} recipe={recipe} group={group} m={m} n={n} k={k} "
            f"unit_bitwise={unit_bitwise} static_bitwise={bitwise} rel_l2={rel:.3e}"
        )
        assert bitwise if unit_bitwise else rel < 0.004
        change = (out[kind, "static"].float() - out[kind, "unit"].float()).norm() / out[
            kind, "unit"
        ].float().norm()
        assert change > 1e-3  # the static multiplier is in effect


@pytest.mark.parametrize("recipe,group", [("prq2", 128), ("prq3", 16)])
@pytest.mark.parametrize("factor", [1e-3, 1e3])
def test_dense_w2s_extreme_globals(recipe, group, factor):
    """The dense kernel's host-built T_G for extreme G (448 saturation for small G,
    zero and subnormal bytes for large G): bitwise equal to the NVFP4 control fed
    with the CPU reference table."""
    device = _device()
    from b12x._lib.prq_codec import w2s_global, w2s_scale_table
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    generator = torch.Generator().manual_seed(1401 + group)
    n, k, m = 256, 1024, 64
    seeds, scales, a_w = _weights(recipe, group, n, k, generator, device)
    g = (w2s_global(a_w) * factor).to(device)
    codec = {"prq2": "p2", "prq3": "p3"}[recipe]
    payload, swizzled = expand_prq2_projection(seeds[None], scales[None], codec=codec)
    table = w2s_scale_table(g).to(device)
    used = table[0][swizzled[0].view(torch.uint8).long()]
    assert (
        (used == 126).any() if factor < 1 else (used < 8).any()
    )  # saturated / subnormal or zero
    unit = torch.ones(1, device=device, dtype=torch.float32)
    weights = {
        "w2s": blockscaled.pack_weight(seeds, scales, recipe=recipe, global_scale=g),
        "control": blockscaled.pack_weight(
            payload[0],
            used.to(torch.uint8),
            global_scale=g.reshape(1).contiguous(),
            recipe="nvfp4",
        ),
    }
    source = torch.randn(
        m,
        k,
        device=device,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=device).manual_seed(3),
    )
    out = {}
    for name, weight in weights.items():
        with prepared(
            source, weight, activation_mode="quantized", activation_global_scale=unit
        ) as plan:
            out[name] = blockscaled.mm(
                source, weight, plan=plan, activation_global_scale=unit
            )
    assert torch.equal(out["w2s"], out["control"])
