"""PRQ2 G128 storage and dense A16/A4 execution through the packed API."""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)


def test_prq2_storage_contract_does_not_change_generic_codecs():
    path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/_lib/quant/block_codec.py"
    )
    spec = importlib.util.spec_from_file_location("prq2_test_block_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        prq2 = module.dense_block_codec("prq2")
        xxs = module.block_codec("iq2_xxs")
        with pytest.raises(ValueError, match="unsupported"):
            module.block_codec("prq2")
        assert "prq2" not in module.BLOCK_CODECS
        assert "prq2" in module.DENSE_BLOCK_CODECS
        assert (
            prq2.block_weights,
            prq2.payload_bytes,
            prq2.metadata_bytes,
            prq2.pack_factor,
        ) == (
            xxs.block_weights,
            xxs.payload_bytes,
            xxs.metadata_bytes,
            xxs.pack_factor,
        )
        assert prq2.lut_bytes() == 0
    finally:
        sys.modules.pop(spec.name, None)


def _device():
    from ..conftest import require_b12x

    return require_b12x()


def _weights(n, k, *, all_scales=False):
    # The arithmetic oracle stays independent of the production packing/decoder.
    seeds = torch.arange(n * (k // 8), dtype=torch.int64).reshape(n, k // 8)
    seeds = (seeds % 65536).to(torch.uint16)
    index = torch.arange(n * (k // 128)).reshape(n, k // 128)
    if all_scales:
        raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
        scales = raw.view(torch.float8_e4m3fn)
    else:
        scales = torch.where(index % 2 == 0, 0.03125, -0.0625).to(torch.float8_e4m3fn)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    reference = (
        values[codes] * scales.float().repeat_interleave(128, dim=1)
    ).bfloat16()
    return seeds, scales, reference


def _assert_close(actual, expected):
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm()
    assert (error / expected.float().norm().clamp_min(1e-12)).item() < 0.004
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=0.015, atol=0.03125
    )


@pytest.mark.parametrize(
    "tile_m,tile_n,tile_k", [(16, 128, 256), (8, 64, 128), (1, 4, 256)]
)
def test_prq2_storage_and_every_seed_matches_oracle(tile_m, tile_n, tile_k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # These dimensions cover all 65536 seeds and both scale bytes per block.
    n, k = 1024, 512
    seeds, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    restored = (
        weight.values.cpu()
        .view(n // 128, k // 256, 128, 64)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.uint16)
        .reshape_as(seeds)
    )
    assert torch.equal(restored, seeds)
    restored_scales = weight.metadata.cpu().permute(1, 0, 2).contiguous()
    assert torch.equal(restored_scales.reshape(n, k // 128), scales.view(torch.uint8))
    assert weight.values.numel() + weight.metadata.numel() == (
        seeds.numel() * seeds.element_size() + scales.numel()
    )
    source = torch.eye(k, dtype=torch.bfloat16, device=device)
    with prepared(
        source,
        weight,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, split_k=1
        ),
    ) as plan:
        actual = blockscaled.mm(source, weight, plan=plan)
    torch.testing.assert_close(actual, reference.T.to(device), rtol=0, atol=0)


@pytest.mark.parametrize(
    "recipe,m,n,k,expected",
    [
        ("prq2", 1, 5376, 4096, (8, 128, 256, 1)),
        ("prq2", 1, 264, 256, (1, 4, 256, 1)),
        ("prq2", 1, 4096, 5376, (8, 128, 256, 1)),
        ("prq2", 1, 136, 768, (16, 64, 128, 1)),
        ("prq2", 2, 5376, 4096, (8, 128, 256, 1)),
        ("prq2", 8, 5376, 4096, (8, 128, 256, 1)),
        ("prq2", 16, 5376, 4096, (16, 128, 256, 1)),
        ("prq3", 8, 18560, 4096, (8, 128, 256, 1)),
        # Narrow N: N128 tiles would fill 1 of 48 SMs; the split-K choice stays.
        ("prq2", 1, 128, 32768, (16, 64, 128, 8)),
        ("prq2", 4096, 5376, 4096, (16, 128, 256, 1)),
        ("iq2_xxs", 1, 5376, 4096, (1, 4, 256, 1)),
    ],
)
def test_prq2_gemv_default_dispatch(recipe, m, n, k, expected):
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        _a16_default_config,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    query = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode="a16",
        codegen={},
    )
    config = _a16_default_config(query, device)
    bm, bn, bk, split = expected
    assert config == BlockscaledConfig(
        mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=split
    )
    _validate_config(query, config, device)


@pytest.mark.parametrize("m", [1, 2, 8])
def test_prq2_gemv_search_is_m1_only(m, monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledConfig,
        BlockscaledQuery,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    query = BlockscaledQuery(
        recipe="prq2",
        num_tokens=m,
        in_features=768,
        padded_in_features=768,
        out_features=136,
        activation_mode="a16",
        codegen={},
    )
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    assert any(config.tile_n == 4 for _, config in TUNING.choices(query, device)) == (
        m == 1
    )
    # Explicit plans retain the kernel's dynamic-row support.
    _validate_config(
        query,
        BlockscaledConfig(mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1),
        device,
    )


@pytest.mark.parametrize("n,k", [(5376, 4096), (264, 256), (136, 768)])
def test_prq2_gemv_output_ownership_and_graph_replay(n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(n, k)
    scales.view(torch.uint8)[::7] = 0
    reference[::7] = 0
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    reference = reference.to(device)
    initial = torch.randn(1, k, device=device, dtype=torch.bfloat16)
    source = initial.clone()
    # The default for N128-aligned decode is the K256 GEMM; this test pins the GEMV.
    override = blockscaled.BlockscaledConfig(
        mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1
    )
    with prepared(source, weight, activation_mode="a16", override=override) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        assert state.config.tile_n == 4
        program = state.programs["gemm"]
        retained = blockscaled.mm(source, weight, plan=plan)
        saved = retained.clone()
        _assert_close(retained, (initial.float() @ reference.float().T).bfloat16())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = blockscaled.mm(source, weight, plan=plan)
        assert captured.data_ptr() != retained.data_ptr()
        try:
            for changed in (
                -initial,
                torch.zeros_like(initial),
                torch.randn_like(initial),
            ):
                source.copy_(changed)
                graph.replay()
                expected = (changed.float() @ reference.float().T).bfloat16()
                _assert_close(captured, expected)
                torch.testing.assert_close(retained, saved, rtol=0, atol=0)
                assert state.programs["gemm"] is program
        finally:
            graph.reset()


@pytest.mark.parametrize(
    "n,capacity,config",
    [
        (256, 4096, (16, 128, 256, 1)),
        (136, 65, (16, 128, 128, 4)),
        (256, 8, (8, 64, 128, 1)),
    ],
)
def test_prq2_capacity_reuses_program_and_preserves_outputs(n, capacity, config):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    k = 768
    seeds, scales, reference = _weights(n, k)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    reference = reference.to(device)
    torch.manual_seed(42)
    source = torch.randn(capacity, k, dtype=torch.bfloat16, device=device)
    bm, bn, bk, split = config
    with prepared(
        source,
        weight,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=split
        ),
    ) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        program = state.programs["gemm"]
        retained = []
        for m in (1, 8, capacity, 1):
            x = source[:m]
            output = blockscaled.mm(x, weight, plan=plan)
            expected = (x.float() @ reference.float().T).bfloat16()
            _assert_close(output, expected)
            retained.append((output, output.clone()))
            changed = blockscaled.mm(-x, weight, plan=plan)
            _assert_close(changed, -expected)
            assert output.data_ptr() != changed.data_ptr()
            assert state.programs["gemm"] is program
        for output, saved in retained:
            torch.testing.assert_close(output, saved, rtol=0, atol=0)


def test_prq2_rejects_nonfinite_scale_and_unsupported_geometry():
    device = _device()
    from b12x.gemm import blockscaled

    seeds, scales, _ = _weights(128, 256)
    seeds, scales = seeds.to(device), scales.to(device)
    invalid = scales.float()
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        blockscaled.pack_weight(
            seeds.view(torch.uint8), invalid.to(scales.dtype), recipe="prq2"
        )
    with pytest.raises(ValueError, match="scales must have shape"):
        blockscaled.pack_weight(seeds.view(torch.uint8), scales[:-1], recipe="prq2")
    # K % 64 suffices (K tail, test_prq_k_tail.py); K 96 is rejected.
    with pytest.raises(ValueError, match="K64"):
        blockscaled.pack_weight(
            seeds[:, :12].contiguous().view(torch.uint8), scales, recipe="prq2"
        )
    # Seeds are contiguous, 16-byte-aligned uint8 bytes; words name the fix.
    for words in (seeds, seeds.view(torch.int32)):
        with pytest.raises(ValueError, match=r"uint8 seed bytes.*view\(torch.uint8\)"):
            blockscaled.pack_weight(words, scales, recipe="prq2")
    raw = seeds.view(torch.uint8)
    backing = torch.empty(raw.numel() + 1, dtype=torch.uint8, device=device)
    backing[1:].copy_(raw.flatten())
    for view, match in (
        (raw.t().contiguous().t(), "contiguous"),
        (backing[1:].view(raw.shape), "16-byte aligned"),
    ):
        with pytest.raises(ValueError, match=match):
            blockscaled.pack_weight(view, scales, recipe="prq2")
    one = torch.ones(1, device=device)

    def pack(**kw):
        return blockscaled.pack_weight(
            seeds.view(torch.uint8), scales, recipe="prq2", **kw
        )

    for bad in (2.0, one.double(), one.repeat(2)):
        with pytest.raises(
            TypeError, match=r"weight_scale_2 must be a float32 .*\[1\]"
        ):
            pack(weight_scale_2=bad)
    for bad in (one * float("nan"), one * float("inf"), -one, one * 0):
        with pytest.raises(ValueError, match="weight_scale_2 must be finite"):
            pack(weight_scale_2=bad)
    with pytest.raises(ValueError, match="weight_scale_2 is not supported with W2-s"):
        pack(global_scale=one, weight_scale_2=one)
    parameter = torch.nn.Parameter(one.clone())
    with torch.inference_mode():  # a normal tensor without autograd history
        weight = pack(weight_scale_2=parameter)
    assert not weight.weight_scale_2.is_inference()
    assert not weight.weight_scale_2.requires_grad


@pytest.mark.parametrize(
    "recipe,mode,scaled,valid",
    [
        ("prq2", "quantized", True, True),
        ("prq2", "quantized", False, False),
        ("prq2", "a16", False, True),
        # The A16 child of a quantized regime plan keeps the scale and ignores it.
        ("prq2", "a16", True, True),
        ("prq2", "auto", True, False),
        ("iq2_xxs", "quantized", True, False),
    ],
)
def test_prq2_w2a4_precision_contract(recipe, mode, scaled, valid, monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledQuery,
        _default_config,
        _validate_config,
        _validate_query,
    )
    from b12x.preparation import DeviceIdentity

    query = BlockscaledQuery(
        recipe=recipe,
        num_tokens=1,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        activation_mode=mode,
        activation_scale_available=scaled,
        global_scale_kind="none",
        codegen={},
    )
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")

    def validate():
        _validate_query(query, device)
        selected = _default_config(query, device)
        _validate_config(query, selected, device)
        return selected

    if valid:
        assert validate().mode == mode
        assert {config.mode for _, config in TUNING.choices(query, device)} == {mode}
    else:
        with pytest.raises(ValueError):
            validate()


def test_prq2_quantized_regime_plan_takes_an_a16_cutoff(monkeypatch):
    """plan_regimes turns rows <= a16_max_tokens into an A16 child of a quantized PRQ plan."""
    pytest.importorskip("triton")  # plan preparation imports Triton
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    query = BlockscaledQuery(
        recipe="prq2",
        num_tokens=64,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        activation_mode="quantized",
        activation_scale_available=True,
        global_scale_kind="none",
        codegen={},
    )
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    plan = blockscaled.plan_regimes(query, a16_max_tokens=8)
    assert plan.capacity_metadata["a16_max_tokens"] == 8
    assert plan.variants[8].query.activation_mode == "a16"
    assert plan.variants[64].query.activation_mode == "quantized"


def _fp4_scale_offsets(rows, k, device):
    row = torch.arange(rows, device=device)[:, None]
    group = torch.arange(k // 16, device=device)[None, :]
    return (
        (row // 128 * ((k // 16 + 3) // 4) + group // 4) * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + group % 4
    )


def _expanded_prq2_fp4(seeds, scales):
    """Build a full FP4 comparison operand only inside the numerical test."""
    n, seed_k = seeds.shape
    k = seed_k * 8
    raw = scales.view(torch.uint8).to(torch.int64)
    sign = (raw >> 7).repeat_interleave(16, dim=1)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    words ^= sign * 0x88888888
    packed = ((words[..., None] >> (8 * torch.arange(4))) & 255).to(torch.uint8)
    packed = packed.reshape(n, k // 2)
    metadata = torch.zeros(
        ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512, dtype=torch.uint8
    )
    metadata[_fp4_scale_offsets(n, k, "cpu")] = (
        (raw & 127).to(torch.uint8).repeat_interleave(8, dim=1)
    )
    return packed, metadata


def _quantized_activation_reference(state, source, activation_scale, weight_reference):
    m, k = source.shape
    values = state.workspace[: m * k // 2].view(m, k // 2).to(torch.int64)
    codes = torch.stack((values & 15, values >> 4), dim=-1).reshape(m, k)
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=source.device,
    )
    sf_start = state.offsets[0]
    scale_bytes = state.workspace[sf_start + _fp4_scale_offsets(m, k, source.device)]
    scales = scale_bytes.contiguous().view(torch.float8_e4m3fn).float()
    decoded = lut[codes] * scales.repeat_interleave(16, dim=1) / activation_scale
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        return (decoded @ weight_reference.float().T).bfloat16()
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous


@pytest.mark.parametrize(
    "m,n,k,gain",
    [
        (1, 128, 256, 1.0),
        (1, 136, 768, 2.0),
        # Narrow N with long K: the NVFP4 heuristic's 64x32 tile needs the swap
        # that PRQ A4 disables, so the plan must widen it to 64 columns.
        (1, 256, 4096, 1.0),
        (128, 128, 512, 1.0),
        (4096, 128, 256, 1.0),
    ],
)
def test_prq2_w2a4_matches_quantized_reference_and_nvfp4(m, n, k, gain):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(n, k)
    payload, expanded_scales = _expanded_prq2_fp4(seeds, scales)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    activation_scale = torch.full_like(unit, gain)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    expanded = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=unit,
        recipe="nvfp4",
    )
    generator = torch.Generator(device=device).manual_seed(317 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(
        activation_mode="quantized", activation_global_scale=activation_scale
    )
    with prepared(source, expanded, **options) as nvfp4_plan:
        control = blockscaled.mm(
            source, expanded, plan=nvfp4_plan, activation_global_scale=activation_scale
        )
    with prepared(source, compact, **options) as plan:
        assert plan.selection.config.mode == "quantized"
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        assert state.dense.lowering.weight_codec == "prq2"
        actual = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=activation_scale
        )
        expected = _quantized_activation_reference(
            state, source, activation_scale, reference.to(device)
        )
        _assert_close(actual, expected)
        _assert_close(actual, control)
        before = actual.clone()
        if m == 1:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = blockscaled.mm(
                    source, compact, plan=plan, activation_global_scale=activation_scale
                )
            source.mul_(1.25)
            graph.replay()
            expected = _quantized_activation_reference(
                state, source, activation_scale, reference.to(device)
            )
            _assert_close(captured, expected)
            assert actual.data_ptr() != captured.data_ptr()
            assert torch.equal(actual, before)


@parametrize_product(
    {
        "recipe": ["prq2", "prq1", "prq3"],
        "group": [128, 32, 16],
        "m,n,k": [(1, 136, 768), (200, 256, 512), (1024, 384, 1280)],
    },
    regular=pairwise_product_cases,
)
def test_prq_w2a4_nvfp4_input_matches_internal_quantizer(recipe, group, m, n, k):
    """A producer-quantized activation (same format, global scale 1) gives the same bits."""
    device = _device()
    from b12x._lib.prq_codec import pack_p3_seeds
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    generator = torch.Generator(device=device).manual_seed(911 + m)
    if recipe == "prq3":
        seeds = pack_p3_seeds(
            torch.randint(0, 4096, (n, k // 4), device=device, generator=generator)
        )
    else:
        per_seed = 16 if recipe == "prq1" else 8
        seeds = torch.randint(
            0, 65536, (n, k // per_seed), device=device, generator=generator
        ).to(torch.uint16)
    scales = (
        torch.rand(n, k // group, device=device, generator=generator) * 0.05 + 0.01
    ).to(torch.float8_e4m3fn)
    compact = blockscaled.pack_weight(seeds.view(torch.uint8), scales, recipe=recipe)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, compact, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        state = getattr(state, "resolve_rows", lambda rows: state)(m)
        expected = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=unit
        )
        # The plan's own quantizer output, as a producer would hand it over.
        sf_start = state.offsets[0]
        scale_size = (m + 127) // 128 * ((k // 16 + 3) // 4) * 512
        values = state.workspace[: m * k // 2].view(m, k // 2).clone()
        block_scales = state.workspace[sf_start : sf_start + scale_size].clone()
        state.workspace.fill_(0xA5)  # the prequantized path must not read it
        actual = blockscaled.mm_nvfp4_input(values, block_scales, compact, plan=plan)
        assert torch.equal(actual, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = blockscaled.mm_nvfp4_input(
                values, block_scales, compact, plan=plan
            )
        captured.zero_()
        graph.replay()
        assert torch.equal(captured, expected)
        # Each case compiles the same lambda code object with a new closure;
        # reset so the 27 format cases stay under the Dynamo recompile limit.
        torch._dynamo.reset()
        compiled = torch.compile(
            lambda v, s: blockscaled.mm_nvfp4_input(v, s, compact, plan=plan),
            fullgraph=True,
        )
        assert torch.equal(compiled(values, block_scales), expected)
        if m == 200:
            # A strided view of the same bytes names the expected layout.
            from b12x._lib.intrinsics import as_grouped_scale_view

            view = as_grouped_scale_view(block_scales.view(1, -1), m, k)
            assert not view.is_contiguous()
            with pytest.raises(ValueError, match="contiguous F8_128x4"):
                blockscaled.mm_nvfp4_input(values, view, compact, plan=plan)
            # Scales of a producer with a larger K (different tile stride).
            wide = torch.zeros(
                (m + 127) // 128 * 128,
                ((k + 64) // 16 + 3) // 4 * 4,
                dtype=torch.uint8,
                device=device,
            )
            with pytest.raises(ValueError, match="padded to 128 rows"):
                blockscaled.mm_nvfp4_input(values, wide, compact, plan=plan)
            # The 2-D producer layout of the same bytes is accepted.
            rows2d = block_scales.view((m + 127) // 128 * 128, -1)
            assert torch.equal(
                blockscaled.mm_nvfp4_input(values, rows2d, compact, plan=plan), expected
            )


def test_prq_nvfp4_input_caller_workspace_plan_needs_no_scratch():
    """A caller-workspace plan without split-K runs the prequantized GEMM without
    a workspace: the producer supplies the quantized activation and its scales."""
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    m, n, k = 200, 256, 512
    seeds, scales, _ = _weights(n, k)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    unit = torch.ones(1, device=device, dtype=torch.float32)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    options = dict(
        activation_mode="quantized", activation_global_scale=unit, workspace=workspace
    )
    with prepared(source, compact, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        state = getattr(state, "resolve_rows", lambda rows: state)(m)
        _, _, partial_start, needed = state.offsets
        assert needed == partial_start  # no split-K partials at this shape
        expected = blockscaled.mm(
            source,
            compact,
            plan=plan,
            workspace=workspace,
            activation_global_scale=unit,
        )
        sf_start = state.offsets[0]
        scale_size = (m + 127) // 128 * ((k // 16 + 3) // 4) * 512
        values = workspace[: m * k // 2].view(m, k // 2).clone()
        block_scales = workspace[sf_start : sf_start + scale_size].clone()
        actual = blockscaled.mm_nvfp4_input(values, block_scales, compact, plan=plan)
        assert torch.equal(actual, expected)
        # The producer may keep its tensors in the workspace prefix: no partials
        # are written at this shape, so passing the workspace is safe too.
        in_place = blockscaled.mm_nvfp4_input(
            workspace[: m * k // 2].view(m, k // 2),
            workspace[sf_start : sf_start + scale_size],
            compact,
            plan=plan,
            workspace=workspace,
        )
        assert torch.equal(in_place, expected)
        # No rows: an empty result, without resolving a (hybrid A16) state, after
        # the same input checks as a non-empty call.
        empty = blockscaled.mm_nvfp4_input(
            values[:0], block_scales[:0], compact, plan=plan
        )
        assert empty.shape == (0, n)
        with pytest.raises(ValueError, match="activation values"):
            blockscaled.mm_nvfp4_input(
                values[:0, :-16], block_scales[:0], compact, plan=plan
            )
        with pytest.raises(ValueError, match="activation scales"):
            blockscaled.mm_nvfp4_input(values[:0], block_scales, compact, plan=plan)


def test_prq_nvfp4_input_on_a_hybrid_plan_runs_a4_below_the_cutoff():
    """A prequantized call on a hybrid plan runs A4 at every M, also at or below
    a16_max_tokens (exact A16 children included)."""
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    capacity, n, k = 64, 256, 512
    seeds, scales, _ = _weights(n, k)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    parts = _weight_parts(compact)[:3]
    unit = torch.ones(1, device=device, dtype=torch.float32)
    source = torch.randn(capacity, k, device=device, dtype=torch.bfloat16)
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    query = blockscaled.query_from_call(source, compact, **options)
    hybrid = blockscaled.plan_regimes(query, exact_m=(4, 16), a16_max_tokens=8)
    calls = {
        rows: lambda state, rows=rows: PreparedCall(
            run=lambda: state.run(source[:rows], *parts, activation_scale=unit)
        )
        for rows in hybrid.token_counts
    }
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=2) as s:
        s.prepare((hybrid.request(name="hybrid", prepare_calls=calls),))
        with prepared(source, compact, workspace=workspace, **options) as plan:
            state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
            sf_start = getattr(state, "resolve_rows", lambda rows: state)(64).offsets[0]
            for rows in (1, 4, 8, 16, 33):
                # The A4 reference plan quantizes the rows into its workspace.
                expected = blockscaled.mm(
                    source[:rows],
                    compact,
                    plan=plan,
                    workspace=workspace,
                    activation_global_scale=unit,
                )
                scale_size = (rows + 127) // 128 * ((k // 16 + 3) // 4) * 512
                values = workspace[: rows * k // 2].view(rows, k // 2).clone()
                block_scales = workspace[sf_start : sf_start + scale_size].clone()
                actual = blockscaled.mm_nvfp4_input(
                    values, block_scales, compact, plan=hybrid
                )
                # Same quantized inputs; the tiles may differ, so compare closely.
                atol = 2e-2 * float(expected.float().abs().max())
                torch.testing.assert_close(
                    actual.float(), expected.float(), rtol=2e-2, atol=atol
                )


@pytest.mark.parametrize("w2s", [False, True])
def test_prq_a4_caller_workspace_of_any_shape_uses_byte_offsets(w2s):
    """A 2D [1, n] caller workspace gives the same A4 output as a flat one: the
    quantizer, scale and alpha slices are byte ranges of the flat workspace."""
    device = _device()
    from b12x._lib.prq_codec import w2s_global
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    m, n, k = 200, 256, 512
    seeds, scales, _ = _weights(n, k)
    options = {}
    if w2s:  # one FP32 G = A_w / 2688 per weight (W2-s)
        options["global_scale"] = w2s_global(torch.tensor([12.0], device=device))
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2", **options
    )
    unit = torch.ones(1, device=device, dtype=torch.float32)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    flat = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    call = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, compact, workspace=flat, **call) as plan:
        expected = blockscaled.mm(
            source, compact, plan=plan, workspace=flat, activation_global_scale=unit
        )
        actual = blockscaled.mm(
            source,
            compact,
            plan=plan,
            workspace=torch.zeros_like(flat).view(1, -1),
            activation_global_scale=unit,
        )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("recipe,group", [("prq2", 128), ("prq1", 32), ("prq3", 16)])
def test_prq_nvfp4_input_out_fills_in_place(recipe, group):
    """out= writes the preallocated BF16 output in place (plan prepared with out),
    bitwise equal to the call without out; eager, CUDA graph and torch.compile."""
    device = _device()
    from b12x._lib.prq_codec import pack_p3_seeds
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    m, n, k = 200, 256, 512
    generator = torch.Generator(device=device).manual_seed(313)
    if recipe == "prq3":
        seeds = pack_p3_seeds(
            torch.randint(0, 4096, (n, k // 4), device=device, generator=generator)
        )
    else:
        per_seed = 16 if recipe == "prq1" else 8
        seeds = torch.randint(
            0, 65536, (n, k // per_seed), device=device, generator=generator
        ).to(torch.uint16)
    scales = (
        torch.rand(n, k // group, device=device, generator=generator) * 0.05 + 0.01
    ).to(torch.float8_e4m3fn)
    compact = blockscaled.pack_weight(seeds.view(torch.uint8), scales, recipe=recipe)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(activation_mode="quantized", activation_global_scale=unit)
    with prepared(source, compact, **options) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        state = getattr(state, "resolve_rows", lambda rows: state)(m)
        blockscaled.mm(source, compact, plan=plan, activation_global_scale=unit)
        sf_start = state.offsets[0]
        scale_size = (m + 127) // 128 * ((k // 16 + 3) // 4) * 512
        values = state.workspace[: m * k // 2].view(m, k // 2).clone()
        block_scales = state.workspace[sf_start : sf_start + scale_size].clone()
        expected = blockscaled.mm_nvfp4_input(values, block_scales, compact, plan=plan)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    with prepared(source, compact, out=out, **options) as plan:
        # prepared() ran the plan once into out: reset it before the checked call.
        out.fill_(float("nan"))
        actual = blockscaled.mm_nvfp4_input(
            values, block_scales, compact, plan=plan, out=out
        )
        assert actual.data_ptr() == out.data_ptr()
        assert torch.equal(out, expected)
        out.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.mm_nvfp4_input(
                values, block_scales, compact, plan=plan, out=out
            )
        graph.replay()
        assert torch.equal(out, expected)
        out.fill_(float("nan"))
        torch._dynamo.reset()
        compiled = torch.compile(
            lambda v, s, o: blockscaled.mm_nvfp4_input(v, s, compact, plan=plan, out=o),
            fullgraph=True,
        )
        compiled(values, block_scales, out)
        assert torch.equal(out, expected)
        wrong = torch.empty((m, n + 8), device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="shape"):
            blockscaled.mm_nvfp4_input(
                values, block_scales, compact, plan=plan, out=wrong
            )


def test_prq_nvfp4_input_rejects_iq2_xxs_weight():
    """IQ2_XXS has the PRQ2 G128 storage geometry; mm_nvfp4_input must reject it."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 128, 256
    seeds, scales, _ = _weights(n, k)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    blocks = torch.zeros((n, k // 256, 66), dtype=torch.uint8)
    iq2 = blockscaled.pack_weight(blocks.to(device), recipe="iq2_xxs")
    assert iq2.values.shape == compact.values.shape
    unit = torch.ones(1, device=device, dtype=torch.float32)
    source = torch.randn(1, k, device=device, dtype=torch.bfloat16)
    with prepared(
        source, compact, activation_mode="quantized", activation_global_scale=unit
    ) as plan:
        values = torch.zeros(1, k // 2, dtype=torch.uint8, device=device)
        block_scales = torch.zeros(512, dtype=torch.uint8, device=device)
        with pytest.raises(TypeError, match="PRQ"):
            blockscaled.mm_nvfp4_input(values, block_scales, iq2, plan=plan)


def test_prq2_weight_rejected_by_an_iq2_xxs_plan():
    """Same storage geometry, other codec: mm must not decode PRQ2 seeds as IQ2."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 128, 256
    seeds, scales, _ = _weights(n, k)
    compact = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    blocks = torch.zeros((n, k // 256, 66), dtype=torch.uint8)
    iq2 = blockscaled.pack_weight(blocks.to(device), recipe="iq2_xxs")
    source = torch.randn(1, k, device=device, dtype=torch.bfloat16)
    with prepared(source, iq2, activation_mode="a16") as plan:
        with pytest.raises(ValueError, match="codec"):
            blockscaled.mm(source, compact, plan=plan)
    with prepared(source, compact, activation_mode="a16") as plan:
        with pytest.raises(ValueError, match="codec"):
            blockscaled.mm(source, iq2, plan=plan)


def test_prq2_w2a4_every_seed_and_signed_scale_matches_exact_oracle():
    """Exercise every seed and finite signed scale without activation quantization loss."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 1024, 512
    seeds, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    # Six quantizes exactly to E2M1 with an exact unit SF16 scale.
    source = torch.eye(k, dtype=torch.bfloat16, device=device) * 6
    unit = torch.ones(1, dtype=torch.float32, device=device)
    with prepared(
        source,
        weight,
        activation_mode="quantized",
        activation_global_scale=unit,
    ) as plan:
        assert plan.selection.config.mode == "quantized"
        actual = blockscaled.mm(source, weight, plan=plan, activation_global_scale=unit)
    expected = (reference.T.to(device).float() * 6).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "recipe,group,m,n,k,mode,path",
    [
        ("prq2", 128, 1, 1024, 512, "a16", "mm"),  # SIMT GEMV
        ("prq1", 32, 8, 1024, 1024, "a16", "mm"),
        ("prq3", 16, 64, 256, 1024, "a16", "mm"),
        ("prq2", 128, 64, 256, 1024, "quantized", "mm"),
        ("prq3", 32, 1, 128, 512, "quantized", "mm"),
        ("prq2", 128, 33, 136, 768, "a16", "split_k"),
        ("prq2", 128, 64, 256, 512, "quantized", "activation_scale"),  # A_x = 2
        ("prq2", 128, 64, 256, 512, "quantized", "hybrid"),  # A16 child at 8 rows
        ("prq2", 128, 64, 256, 512, "quantized", "nvfp4_input"),
    ],
)
def test_prq_weight_scale_2_matches_folded_block_scales(
    recipe, group, m, n, k, mode, path
):
    """scale_2 = 4 gives the bits of the same weight with 4 folded into its E4M3
    block scales; scale_2 = 1 gives the bits of no scale_2."""
    device = _device()
    from b12x._lib.prq_codec import pack_p3_seeds
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    gen = torch.Generator().manual_seed(1210 + m)
    if recipe == "prq3":
        seeds = pack_p3_seeds(torch.randint(0, 4096, (n, k // 4), generator=gen))
    else:
        cols = k // (16 if recipe == "prq1" else 8)
        seeds = torch.randint(0, 65536, (n, cols), generator=gen).to(torch.uint16)
    # Scale bytes 24..80 with random signs: x4 stays exact in E4M3.
    mag = torch.randint(24, 81, (n, k // group), generator=gen)
    raw = mag | (torch.randint(2, mag.shape, generator=gen) << 7)
    seeds = seeds.to(device).view(torch.uint8)
    scales = raw.to(torch.uint8).view(torch.float8_e4m3fn).to(device)
    folded = (scales.float() * 4).to(torch.float8_e4m3fn)
    unit = torch.ones(1, device=device)
    weights = {
        "none": blockscaled.pack_weight(seeds, scales, recipe=recipe),
        "ones": blockscaled.pack_weight(
            seeds, scales, recipe=recipe, weight_scale_2=unit
        ),
        "scaled": blockscaled.pack_weight(
            seeds, scales, recipe=recipe, weight_scale_2=unit * 4
        ),
        "folded": blockscaled.pack_weight(seeds, folded, recipe=recipe),
    }
    source = torch.randn(m, k, generator=gen).to(device, torch.bfloat16)
    options = dict(activation_mode=mode)
    call = {}
    if mode == "quantized":
        scale = unit * 2 if path == "activation_scale" else unit
        options["activation_global_scale"] = call["activation_global_scale"] = scale
    if path == "split_k":
        options["override"] = blockscaled.BlockscaledConfig(
            mode="a16", tile_m=16, tile_n=128, tile_k=128, split_k=4
        )
    out = {}
    for name, weight in weights.items():
        if path == "hybrid":
            query = blockscaled.query_from_call(source, weight, **options)
            plan = blockscaled.plan_regimes(query, a16_max_tokens=8)
            parts = _weight_parts(weight)[:3]
            calls = {
                rows: lambda state, rows=rows, parts=parts: PreparedCall(
                    run=lambda: state.run(source[:rows], *parts, activation_scale=unit)
                )
                for rows in plan.token_counts
            }
            with PreparationSession(device=device, autotune=False) as session:
                session.prepare((plan.request(name=name, prepare_calls=calls),))
                out[name] = torch.cat(
                    [
                        blockscaled.mm(x, weight, plan=plan, **call)
                        for x in (source[:8], source)
                    ]
                )
            continue
        with prepared(source, weight, **options) as plan:
            out[name] = blockscaled.mm(source, weight, plan=plan, **call)
            if path == "nvfp4_input":  # the plan's own quantized activation
                state = require_prepared(
                    plan, "gemm.blockscaled_precision", source.device
                )
                state = getattr(state, "resolve_rows", lambda rows: state)(m)
                sf_start = state.offsets[0]
                scale_size = (m + 127) // 128 * ((k // 16 + 3) // 4) * 512
                values = state.workspace[: m * k // 2].view(m, k // 2).clone()
                block_scales = state.workspace[sf_start : sf_start + scale_size].clone()
                out[name] = blockscaled.mm_nvfp4_input(
                    values, block_scales, weight, plan=plan
                )
    assert torch.equal(out["ones"], out["none"])
    assert torch.equal(out["scaled"], out["folded"])
    assert not torch.equal(out["scaled"], out["none"])
    if path == "mm" and recipe == "prq2":  # a plan of the other global scale kind
        with prepared(source, weights["none"], **options) as plan:
            with pytest.raises(ValueError, match="weight scale semantics differ"):
                blockscaled.mm(source, weights["scaled"], plan=plan, **call)


def test_prq2_execution_mode_graph_replay():
    """Replay both precisions at the same shape with one weight and plan."""
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.preparation import PreparationSession, PreparedCall
    from ._blockscaled import prepared

    seeds, scales, _ = _weights(256, 512)
    weight = blockscaled.pack_weight(
        seeds.to(device).view(torch.uint8), scales.to(device), recipe="prq2"
    )
    scale = torch.ones(1, device=device, dtype=torch.float32)
    x = torch.randn(32, 512, device=device, dtype=torch.bfloat16)
    fresh = torch.randn_like(x)
    expected = {}
    for mode in ("a16", "quantized"):
        with prepared(
            x, weight, activation_mode=mode, activation_global_scale=scale
        ) as fixed:
            expected[mode] = blockscaled.mm(
                fresh, weight, plan=fixed, activation_global_scale=scale
            )
    assert not torch.equal(expected["a16"], expected["quantized"])

    query = blockscaled.query_from_call(
        x, weight, activation_mode="quantized", activation_global_scale=scale
    )
    plan = blockscaled.plan_regimes(query, prepare_both_modes=True)
    parts = _weight_parts(weight)[:3]

    def prepare(state):
        return PreparedCall(run=lambda: state.run(x, *parts, activation_scale=scale))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((plan.request(name="dual", prepare_calls={32: prepare}),))
        session.freeze()
        graphs, outputs = {}, {}
        for mode in expected:
            graphs[mode] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[mode]):
                outputs[mode] = blockscaled.mm(
                    x,
                    weight,
                    plan=plan,
                    activation_global_scale=scale,
                    required_mode=mode,
                )
        x.copy_(fresh)
        for mode in ("a16", "quantized", "a16"):
            graphs[mode].replay()
            torch.testing.assert_close(outputs[mode], expected[mode], rtol=0, atol=0)
