# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Host conformance of E4M3/E5M2 MegaMoE arithmetic and receipts."""

import tracemalloc
from itertools import product

import pytest

from flashinfer.batch_invariant import fingerprint, class_name
from flashinfer.batch_invariant.fp_interface import term
from flashinfer.batch_invariant.fp_interface.term import sexpr
from flashinfer.moe_ep.batch_invariant import mxfp8_spec as spec

pytestmark = pytest.mark.cpu_only
SHAPE = dict(hidden=256, intermediate=256, top_k=3, num_experts=4)
CLASSES = tuple(
    product(("sm_100", "sm_103", "sm_107"), ("standard", "genphase"), spec.KINDS)
)
GOLDEN = (
    "afe194d9d256f5e9",
    "cbc7be0c55fc8936",
    "82a58012463b1333",
    "b56df098589b2dcb",
    "0bd30ebfe192e065",
    "f74cecb86d9be110",
    "aea481c6f8e65a3b",
    "953221b48a9e7cac",
    "c3235421adf6e226",
    "a64f0fd46fc946e8",
    "159a26a0f8cbc532",
    "f891cbef7895999a",
)


@pytest.mark.parametrize("arch,provider,kind", CLASSES)
@pytest.mark.parametrize("k", (0, 1, 32, 64, 128, 192, 256))
def test_native_mma_steps_padding_and_operand_orientation(arch, provider, kind, k):
    fp = spec.OrderedTermAlgebra()
    cls = spec.numerical_class(arch, kind, provider)
    kwargs = dict(arch=arch, quant_kind=kind, implementation=provider)
    flat = spec.mma_fold(fp, k, "input_w13.gate", **kwargs)
    assert flat is spec.mma_fold(fp, k, "input_w13.gate", blocked=True, **kwargs)
    text = sexpr(flat)
    steps = ((k + 127) // 128) * 128 // cls.instruction_k
    assert text.count("op:mma.init.") == bool(k)
    assert text.count("op:mma.acc.") == max(0, steps - 1)
    assert text.count("op:operand.") == steps
    if k:
        assert "A.weight_B.activation" in text
        assert "m256n128.cta2" in text
        assert "A.weight_B.activation" in sexpr(
            spec.mma_fold(fp, k, "handoff_w2", **kwargs)
        )
        assert cls.instruction_k == (64 if arch == "sm_107" else 32)
    if k == 1:
        assert f"input_w13.gate {steps - 1} 0 " in text


@pytest.mark.parametrize(
    "kind,constant", (("mxfp8_e4m3", "3b124925"), ("mxfp8_e5m2", "37924925"))
)
def test_paired_amax_scale_and_staging_floor(kind, constant):
    fp = spec.OrderedTermAlgebra()
    values = tuple(fp.op("x", i) for i in range(32))
    maximum = spec.block_amax(fp, values)
    assert sexpr(maximum).count("op:max.xorsign.abs.f32") == 30
    assert sexpr(maximum).count("op:abs.bits.f32") == 2
    assert maximum is not spec.block_amax(fp, values[::-1])
    scale = spec.quantization_scale_value(fp, maximum, kind)
    staging = spec.quantization_scale_value(fp, maximum, kind, staging=True)
    assert constant in sexpr(scale) and constant in sexpr(staging)
    assert sexpr(scale).count("op:mul.rn.f32") == 1
    assert "00800000" in sexpr(staging) and "00800000" not in sexpr(scale)
    assert "7149f2ca" in sexpr(spec.quantization_encoding_scale(fp, scale))
    assert "7149f2ca" not in sexpr(
        spec.quantization_encoding_scale(fp, staging, staging=True)
    )
    with pytest.raises(ValueError, match="normal scales"):
        spec.input_quantize_amax_precast(fp, values, maximum, kind, normal_scales=False)


@pytest.mark.parametrize("early", (False, True))
@pytest.mark.parametrize("arch,provider,kind", CLASSES)
def test_compositional_trace_and_incremental_hash(arch, provider, kind, early):
    kwargs = dict(
        **SHAPE,
        arch=arch,
        quant_kind=kind,
        implementation=provider,
        apply_routing_weights_before_fc2=early,
        gate_up_clamp=-2,
        valid_routes=(False, True, False),
    )
    terms = spec.component_terms(**kwargs)
    blocked = spec.component_terms(**kwargs, blocked=True)
    assert len(terms) == 15
    assert all(blocked[name] is value for name, value in terms.items())
    assert "00800000" in sexpr(terms["input_scale_value"])
    activation = sexpr(terms["activation"])
    assert "op:min.f32" in activation and "op:min.xorsign.abs.f32" in activation
    assert ("route_weight" in activation) == early
    for value in terms.values():
        assert spec._fingerprint_component(value) == term.fingerprint(value)
    final = sexpr(terms["finalize"])
    assert final.count("op:add.rn.f32" if early else "op:fma.rn.f32") == 3
    assert final.count("op:bf16_bits 0000") == 2


@pytest.mark.parametrize("arch,provider,kind", CLASSES)
def test_public_registry_golden_and_class_dimensions(arch, provider, kind):
    kwargs = dict(**SHAPE, arch=arch, quant_kind=kind, implementation=provider)
    receipt = spec.spec_fingerprint(**kwargs)
    assert receipt == "megamoe-mxfp8-" + GOLDEN[CLASSES.index((arch, provider, kind))]
    assert fingerprint("megamoe_mxfp8", **kwargs) == receipt
    assert class_name("megamoe_mxfp8") == "megamoe.mxfp8"
    if provider == "standard" and kind == "mxfp8_e4m3":
        assert fingerprint("megamoe_mxfp8", **SHAPE, arch=arch) == receipt
    assert spec.spec_fingerprint(**(kwargs | dict(gate_up_clamp=0))) != receipt
    assert (
        spec.spec_fingerprint(**(kwargs | dict(apply_routing_weights_before_fc2=False)))
        != receipt
    )
    assert spec.spec_fingerprint(
        **(kwargs | dict(gate_up_clamp=-2))
    ) == spec.spec_fingerprint(**(kwargs | dict(gate_up_clamp=2)))


def test_classes_are_isolated_and_large_receipts_do_not_retain_global_terms():
    assert len(set(GOLDEN)) == len(CLASSES) == 12
    before = len(term._TABLE)
    tracemalloc.start()
    value = spec.spec_fingerprint(65536, 65536, 32, 256, arch="sm_100")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert value.startswith("megamoe-mxfp8-") and len(term._TABLE) == before
    assert peak < 16 * 1024**2
    fp = spec.OrderedTermAlgebra()
    with pytest.raises(ValueError, match="generic ordered primitives"):
        spec._fingerprint_component(fp.op("mma_mxfp8_k32", fp.const(0)))


@pytest.mark.parametrize(
    "changes",
    (
        dict(hidden=64),
        dict(intermediate=0),
        dict(top_k=0),
        dict(num_experts=0),
        dict(quant_kind="mxfp4"),
        dict(arch="sm_90"),
        dict(arch="sm_100", implementation="legacy"),
        dict(arch="sm_103", implementation="legacy"),
        dict(arch="sm_107", implementation="legacy"),
        dict(apply_routing_weights_before_fc2=1),
    ),
)
def test_invalid_class_dimensions_are_rejected(changes):
    with pytest.raises(ValueError):
        spec.spec_fingerprint(**(SHAPE | dict(arch="sm_100") | changes))
