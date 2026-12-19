# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU: the geometry, the support probe (never raises; typed declines), the plan-time errors, the backend registry
and plan cache with a fake backend, plans that take b and a precomputed (``ba_input``), and import isolation (no kernel
or DSL load until a FROST plan is built)."""

import os
import pathlib
import subprocess
import sys

import pytest
import torch

from flashinfer.experimental.qwen_3_5_gdn_block import api, support
from flashinfer.experimental.qwen_3_5_gdn_block.backends.cutedsl import (
    admission as cutedsl_admission,
)
from flashinfer.experimental.qwen_3_5_gdn_block.backends.frost import admission
from flashinfer.qwen_3_5_gdn_block import (
    Qwen35GdnDecline,
    Qwen35GdnGeometry,
    prepare_qwen_3_5_gdn_block,
    qwen_3_5_gdn_block_decode,
    qwen_3_5_gdn_block_support,
    qwen_3_5_gdn_block_verify,
)
from tests.experimental.qwen_3_5_gdn_block.reference import QWEN36_35B_A3B, QWEN38_27B

pytestmark = pytest.mark.cpu_only

FROST = Qwen35GdnGeometry(**QWEN38_27B)
CPU = torch.device("cpu")


def test_geometry_form_checks_and_derived_widths():
    assert (FROST.key_dim, FROST.value_dim, FROST.conv_dim) == (2048, 6144, 10240)
    assert FROST.conv_state_len(1) == 3 and FROST.conv_state_len(6) == 8
    for bad, match in (
        (dict(QWEN38_27B, d_model=0), "positive int"),
        (dict(QWEN38_27B, num_k_heads=True), "positive int"),
        (dict(QWEN38_27B, head_k_dim=128.0), "positive int"),
        (dict(QWEN38_27B, num_v_heads=40), "multiple of"),
        (dict(QWEN38_27B, conv_kernel=1), "at least 2"),
        (dict(QWEN38_27B, norm_eps=0.0), "norm_eps"),
        (dict(QWEN38_27B, output_gate="relu"), "output_gate"),
    ):
        with pytest.raises(ValueError, match=match):
            Qwen35GdnGeometry(**bad)


@pytest.mark.parametrize(
    "args, kind, needle",
    [
        ((CPU, "not a geometry", "decode"), "argument", "Qwen35GdnGeometry"),
        ((CPU, FROST, "prefill"), "form", "prefill"),
        ((CPU, FROST, "decode", "nope"), "backend", "nope"),
        ((CPU, FROST, "decode", 7), "backend", "7"),
        (
            (CPU, Qwen35GdnGeometry(**dict(QWEN38_27B, d_model=4096)), "decode"),
            "geometry",
            "d_model",
        ),
        (
            (CPU, Qwen35GdnGeometry(**dict(QWEN38_27B, num_v_heads=32)), "verify"),
            "geometry",
            "num_v_heads",
        ),
        (
            (CPU, Qwen35GdnGeometry(**QWEN38_27B, output_gate="sigmoid"), "decode"),
            "geometry",
            "SiLU(z)",
        ),
        ((CPU, FROST, "decode"), "device", "no CUDA device"),
        (("not a device", FROST, "verify"), "device", "no CUDA device"),
    ],
)
def test_support_declines_are_typed_and_never_raise(args, kind, needle):
    sup = qwen_3_5_gdn_block_support(*args)
    assert not sup.served and sup.kind == kind, sup
    assert needle in sup.reason, sup.reason
    assert support.unsupported_reason(*args) == sup.reason


@pytest.mark.parametrize(
    "kw, kind",
    [
        (dict(requests=0), "argument"),
        (dict(requests=2.0), "argument"),
        (dict(tokens_per_request=-1), "argument"),
        (dict(tokens_per_request=True), "argument"),
    ],
)
def test_malformed_step_shapes_are_argument_declines(kw, kind):
    sup = qwen_3_5_gdn_block_support(CPU, FROST, "verify", **kw)
    assert not sup.served and sup.kind == kind, sup


@pytest.fixture
def as_sm100(monkeypatch):
    """The FROST admission as it reads on a 148-SM SM100 part with CuTe DSL installed (device facts and DSL probe
    patched)."""
    monkeypatch.setattr(admission, "device_cc", lambda device: (10, 0))
    monkeypatch.setattr(admission, "_sm_count", lambda device: 148)
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_available", lambda: True
    )


@pytest.mark.parametrize(
    "form, requests, tokens, served",
    [
        ("decode", None, None, True),
        ("decode", 1, None, True),
        ("decode", 512, 1, True),
        ("decode", 65535, 1, True),
        ("decode", 65536, 1, False),
        ("decode", 4, 2, False),
        ("verify", None, None, True),
        ("verify", 1, 10, True),
        ("verify", 1, 11, False),
        ("verify", 2, 8, True),
        ("verify", 2, 9, False),
        ("verify", 4, 6, True),
        ("verify", 5, 4, False),
        ("verify", 3, 1, False),
        ("verify", None, 11, False),
    ],
)
def test_frost_step_shape_envelope(as_sm100, form, requests, tokens, served):
    sup = qwen_3_5_gdn_block_support(
        "cuda:0", FROST, form, requests=requests, tokens_per_request=tokens
    )
    assert sup.served == served, sup
    if not served:
        assert sup.kind == "shape", sup


def test_a_raising_support_function_is_a_backend_decline():
    def support_fn(*args):
        raise RuntimeError("boom")

    api.register_backend("raises", support_fn, lambda spec: None)
    try:
        sup = qwen_3_5_gdn_block_support(CPU, FROST, "decode", "raises")
        assert not sup.served and sup.kind == "backend" and "boom" in sup.reason
    finally:
        api.unregister_backend("raises")


def test_plan_time_errors_are_typed():
    with pytest.raises(NotImplementedError, match="cc 10.0"):
        prepare_qwen_3_5_gdn_block("decode", geometry=FROST, device=CPU, requests=1)
    with pytest.raises(NotImplementedError, match="d_model"):
        prepare_qwen_3_5_gdn_block(
            "decode",
            geometry=Qwen35GdnGeometry(**dict(QWEN38_27B, d_model=2048)),
            device=CPU,
            requests=1,
        )
    with pytest.raises(ValueError, match="requests"):
        prepare_qwen_3_5_gdn_block("decode", geometry=FROST, device=CPU, requests=0)
    with pytest.raises(ValueError, match="param_dtypes"):
        prepare_qwen_3_5_gdn_block(
            "decode",
            geometry=FROST,
            device=CPU,
            requests=1,
            param_dtypes=(torch.float16,) * 3,
        )


# --------------------------------------------------------------------------- backend=None: the automatic choice

AUTO_GEOMETRIES = {
    "27b": FROST,
    "27b_sigmoid": Qwen35GdnGeometry(**QWEN38_27B, output_gate="sigmoid"),
    "35b": Qwen35GdnGeometry(**QWEN36_35B_A3B),
    "other": Qwen35GdnGeometry(**dict(QWEN38_27B, d_model=4096)),
}


@pytest.fixture
def both_as(monkeypatch):
    """Both built-in admissions as they read on a 148-SM part of compute capability ``cc``, CuTe DSL installed."""

    def patch(cc):
        for module in (admission, cutedsl_admission):
            monkeypatch.setattr(module, "device_cc", lambda device: cc)
        monkeypatch.setattr(admission, "_sm_count", lambda device: 148)
        for probe in ("is_cute_dsl_available", "is_cute_dsl_experimental_available"):
            monkeypatch.setattr(
                f"flashinfer.cute_dsl.availability.{probe}", lambda: True
            )

    return patch


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (9, 0)], ids=str)
@pytest.mark.parametrize("out_bf16", [False, True], ids=["one_out", "out_bf16"])
@pytest.mark.parametrize("ba_input", [False, True], ids=["hidden", "ba"])
@pytest.mark.parametrize(
    "form, requests, tokens",
    [
        ("decode", None, None),
        ("decode", 1, 1),
        ("decode", 128, 1),
        ("decode", 129, 1),
        ("verify", 1, 6),
        ("verify", 4, 6),
        ("verify", 5, 6),
    ],
)
@pytest.mark.parametrize("geometry", list(AUTO_GEOMETRIES))
def test_auto_picks_the_first_backend_that_serves(
    both_as, cc, geometry, form, requests, tokens, ba_input, out_bf16
):
    both_as(cc)
    g = AUTO_GEOMETRIES[geometry]
    shape = dict(requests=requests, tokens_per_request=tokens, ba_input=ba_input)
    binding = dict(out_bf16=torch.empty(0)) if out_bf16 else None
    serving = [
        name
        for name in api.AUTO_BACKENDS
        if qwen_3_5_gdn_block_support("cuda:0", g, form, name, **shape).served
        and not (
            binding is not None
            and api.get_backend(name).binding_fn is not None
            and api.get_backend(name).binding_fn(binding) is not None
        )
    ]
    static = [
        name
        for name in api.AUTO_BACKENDS
        if qwen_3_5_gdn_block_support("cuda:0", g, form, name, **shape).served
    ]
    if static and not serving:  # each backend that serves the step declines the tensors
        with pytest.raises(NotImplementedError, match="no backend serves"):
            api.select_backend("cuda:0", g, form, binding=binding, **shape)
        return
    pick = api.select_backend("cuda:0", g, form, binding=binding, **shape)
    # a backend that serves the step whenever one does; else frost, whose decline prepare then raises
    assert pick == (serving[0] if serving else "frost")
    probe = qwen_3_5_gdn_block_support("cuda:0", g, form, None, **shape)
    assert probe.backend == (static[0] if static else "frost")
    assert probe.served == bool(static)
    if (
        pick == "cutedsl"
    ):  # never outside cutedsl's envelope, nor for a call that also wants out_bf16
        assert cc == (10, 0) and form == "decode" and not out_bf16
        assert requests is None or requests <= cutedsl_admission.DECODE_MAX_BATCH_SIZE


def test_backend_none_resolves_through_auto_backends(fake_backend, monkeypatch):
    monkeypatch.setattr(api, "AUTO_BACKENDS", ("unregistered", "frost", "fake"))
    t = _tensors(SMALL, 3, 1, "decode")
    qwen_3_5_gdn_block_decode(**t, geometry=SMALL)  # frost declines SMALL on the CPU
    assert [r.spec.backend for r in fake_backend] == ["fake"]
    plan = prepare_qwen_3_5_gdn_block("decode", geometry=SMALL, device=CPU, requests=3)
    assert plan.spec.backend == "fake"
    monkeypatch.setattr(api, "AUTO_BACKENDS", ("frost",))
    with pytest.raises(NotImplementedError, match="FROST"):
        prepare_qwen_3_5_gdn_block("decode", geometry=SMALL, device=CPU, requests=3)


def test_backend_none_passes_over_a_declined_binding(fake_backend, monkeypatch):
    """A functional call without a plan skips a backend whose binding_fn declines the call's tensors; an explicit
    backend or plan does not consult binding_fn."""
    asked = []

    def picky(tensors):
        asked.append(sorted(k for k, v in tensors.items() if v is not None))
        if tensors.get("out_bf16") is not None:
            return Qwen35GdnDecline("argument", "picky writes one output")
        return None

    support = api.get_backend("fake").support_fn
    api.register_backend(
        "picky", support, lambda spec: fake_backend[0], binding_fn=picky
    )
    try:
        monkeypatch.setattr(api, "AUTO_BACKENDS", ("picky", "fake"))
        t = _tensors(SMALL, 3, 1, "decode")
        q8 = torch.empty(3, 4, 16, dtype=torch.float8_e4m3fn)
        y = torch.empty(3, 4, 16, dtype=torch.bfloat16)
        qwen_3_5_gdn_block_decode(**t, geometry=SMALL, out=q8, out_bf16=y)
        assert [r.spec.backend for r in fake_backend] == ["fake"]
        assert fake_backend[-1].ran[-1].out_bf16 is y
        assert asked == [["conv_state", "out_bf16", "qkv", "z"]]
        with pytest.raises(ValueError, match="binding_fn must be callable"):
            api.register_backend("bad", support, lambda spec: None, binding_fn=1)
    finally:
        api.unregister_backend("picky")


def test_backend_none_keeps_a_binding_decline_no_backend_overrides(fake_backend):
    """A replacement frost that serves verify but declines the call's tensors: backend=None raises its decline
    instead of returning "frost", before building or running a plan, cold or cached."""

    def picky(tensors):
        if tensors.get("out_bf16") is not None:
            return Qwen35GdnDecline("argument", "picky writes one output")
        return None

    fake, builtin = api.get_backend("fake"), api.get_backend("frost")
    assert api.AUTO_BACKENDS[-1] == "frost"
    api.register_backend(
        "frost", fake.support_fn, fake.build_fn, replace=True, binding_fn=picky
    )
    try:
        tv = _tensors(SMALL, 2, 4, "verify")
        q8 = torch.empty(8, 4, 16, dtype=torch.float8_e4m3fn)
        y = torch.empty(8, 4, 16, dtype=torch.bfloat16)
        with pytest.raises(NotImplementedError, match="frost: picky writes one output"):
            qwen_3_5_gdn_block_verify(**tv, geometry=SMALL, out=q8, out_bf16=y)
        assert fake_backend == []
        qwen_3_5_gdn_block_verify(**tv, geometry=SMALL, out=q8)  # caches a frost plan
        assert [(r.spec.backend, len(r.ran)) for r in fake_backend] == [("frost", 1)]
        with pytest.raises(NotImplementedError, match="frost: picky writes one output"):
            qwen_3_5_gdn_block_verify(**tv, geometry=SMALL, out=q8, out_bf16=y)
        assert [(r.spec.backend, len(r.ran)) for r in fake_backend] == [("frost", 1)]
    finally:
        api.register_backend(
            "frost",
            builtin.support_fn,
            builtin.build_fn,
            replace=True,
            ba_input=builtin.ba_input,
            binding_fn=builtin.binding_fn,
        )


def test_support_probe_with_backend_none(fake_backend, monkeypatch):
    """backend=None probes the backend the functional calls and prepare(backend=None) pick for the step."""
    monkeypatch.setattr(api, "AUTO_BACKENDS", ("frost", "fake"))
    sup = qwen_3_5_gdn_block_support(CPU, SMALL, "decode", None, requests=3)
    assert sup.served and sup.backend == "fake"
    plan = prepare_qwen_3_5_gdn_block("decode", geometry=SMALL, device=CPU, requests=3)
    assert plan.spec.backend == sup.backend
    monkeypatch.setattr(api, "AUTO_BACKENDS", ("frost",))
    sup = qwen_3_5_gdn_block_support(CPU, SMALL, "decode", None)
    assert not sup.served and sup.backend == "frost"


def test_cutedsl_binding_mirrors_the_kernel_layouts():
    """cutedsl's binding_fn accepts the two conv pool layouts the kernel reads (gdn.conv_layout_of) and declines
    out_bf16, a broadcast row and any other conv pool."""
    slots, rows, c = 5, 4, 10240
    qkv = torch.zeros(rows, c, dtype=torch.bfloat16)
    ok = dict(qkv=qkv, z=qkv, conv_state=torch.zeros(slots, c, 3, dtype=torch.bfloat16))
    channel_last = torch.zeros(slots, 3, c, dtype=torch.bfloat16).transpose(1, 2)
    assert cutedsl_admission.binding(ok) is None
    assert cutedsl_admission.binding(dict(ok, conv_state=channel_last)) is None
    declined = {
        "out_bf16": dict(ok, out_bf16=torch.zeros(rows, 48, 128, dtype=torch.bfloat16)),
        "row stride": dict(ok, qkv=qkv[:1].expand(rows, -1)),
        "conv pool": dict(
            ok, conv_state=torch.zeros(slots, c, 6, dtype=torch.bfloat16)[:, :, ::2]
        ),
    }
    for match, tensors in declined.items():
        sup = cutedsl_admission.binding(tensors)
        assert sup is not None and sup.kind == "argument" and match in sup.reason, sup


# --------------------------------------------------------------------------- the registry with a fake backend

SMALL = Qwen35GdnGeometry(
    d_model=64,
    num_v_heads=4,
    num_k_heads=2,
    head_k_dim=16,
    head_v_dim=16,
    conv_kernel=4,
)


class _Recorder:
    def __init__(self, spec):
        self.spec, self.prepared, self.ran = spec, 0, []

    def prepare(self, inputs):
        self.prepared += 1

    def run(self, inputs):
        if inputs.out.dtype == torch.bfloat16:
            inputs.out.fill_(2.0)
        else:
            inputs.out.view(torch.uint8).fill_(1)
        if inputs.out_bf16 is not None:
            inputs.out_bf16.fill_(3.0)
        self.ran.append(inputs)


@pytest.fixture
def fake_backend():
    built = []

    def support_fn(device, geometry, form, requests, tokens_per_request):
        if torch.device(device).type != "cpu":
            return Qwen35GdnDecline("device", "the fake backend runs on the CPU")
        return None

    def build_fn(spec):
        built.append(_Recorder(spec))
        return built[-1]

    api.register_backend("fake", support_fn, build_fn)
    yield built
    api.unregister_backend("fake")
    api.clear_plan_cache()


def _tensors(g, requests, tokens, form, slots=6, param_dtype=torch.bfloat16):
    rows = requests * tokens
    hv, dv, dk = g.num_v_heads, g.head_v_dim, g.head_k_dim
    qkvz = torch.zeros(rows, g.conv_dim + hv * dv, dtype=torch.bfloat16)
    t = dict(
        qkv=qkvz[:, : g.conv_dim],
        z=qkvz[:, g.conv_dim :].view(rows, hv, dv),
        hidden=torch.zeros(rows, g.d_model, dtype=torch.bfloat16),
        ba_weight=torch.zeros(2 * hv, g.d_model, dtype=torch.bfloat16),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv, dtype=param_dtype),
        ssm_state=torch.zeros(slots, hv, dv, dk),
        norm_weight=torch.ones(dv, dtype=param_dtype),
        out_scale=torch.ones(1),
        conv_state=torch.zeros(
            slots, g.conv_state_len(tokens), g.conv_dim, dtype=torch.bfloat16
        ).transpose(1, 2),
        conv_weight=torch.zeros(g.conv_dim, g.conv_kernel, dtype=torch.bfloat16),
    )
    if form == "decode":
        t["state_indices"] = torch.arange(1, rows + 1, dtype=torch.int32)
    else:
        t["state_indices"] = torch.arange(1, rows + 1, dtype=torch.int32).view(
            requests, tokens
        )
        t["cu_seqlens"] = torch.arange(0, rows + 1, tokens, dtype=torch.int32)
        t["num_accepted_tokens"] = torch.ones(requests, dtype=torch.int32)
    return t


def test_registry_and_plan_cache_with_a_fake_backend(fake_backend):
    assert "frost" in api.registered_backends() and "fake" in api.registered_backends()
    with pytest.raises(ValueError, match="already registered"):
        api.register_backend("fake", lambda *a: None, lambda s: None)
    assert qwen_3_5_gdn_block_support(CPU, SMALL, "verify", "fake").served

    t = _tensors(SMALL, 3, 1, "decode")
    q = qwen_3_5_gdn_block_decode(**t, geometry=SMALL, backend="fake")
    assert q.shape == (3, 4, 16) and q.dtype == torch.float8_e4m3fn
    assert bool((q.view(torch.uint8) == 1).all())
    q2 = qwen_3_5_gdn_block_decode(**t, geometry=SMALL, backend="fake")
    assert q2 is q  # the cached plan's own output
    assert len(fake_backend) == 1 and fake_backend[0].prepared == 2
    spec = fake_backend[0].spec
    assert (spec.backend, spec.form, spec.requests, spec.tokens_per_request) == (
        "fake",
        "decode",
        3,
        1,
    )
    assert spec.param_dtypes == (torch.float32, torch.bfloat16, torch.bfloat16)

    # another dtype of the parameters, another row count, another form: other plans
    qwen_3_5_gdn_block_decode(
        **_tensors(SMALL, 3, 1, "decode", param_dtype=torch.float32),
        geometry=SMALL,
        backend="fake",
    )
    qwen_3_5_gdn_block_decode(
        **_tensors(SMALL, 4, 1, "decode"), geometry=SMALL, backend="fake"
    )
    tv = _tensors(SMALL, 2, 4, "verify")
    out = torch.empty(8, 4, 16, dtype=torch.bfloat16)
    # a BF16 output: no scale (a given one is not passed on)
    ret = qwen_3_5_gdn_block_verify(
        **dict(tv, out_scale=None), geometry=SMALL, backend="fake", out=out
    )
    assert ret is out and bool((out == 2.0).all())
    assert len(fake_backend) == 4
    inputs = fake_backend[-1].ran[-1]
    assert inputs.num_accepted_tokens is tv["num_accepted_tokens"]
    assert inputs.out_scale is None
    qwen_3_5_gdn_block_verify(**tv, geometry=SMALL, backend="fake", out=out)
    assert fake_backend[-1].ran[-1].out_scale is None
    # the deprecated out_bf16 next to an FP8 out reaches the runner
    q8 = torch.empty(8, 4, 16, dtype=torch.float8_e4m3fn)
    ret = qwen_3_5_gdn_block_verify(
        **tv, geometry=SMALL, backend="fake", out=q8, out_bf16=out
    )
    assert ret is q8 and bool((out == 3.0).all())
    assert fake_backend[-1].ran[-1].out_bf16 is out

    # an explicit plan; a plan of another form is refused
    plan = prepare_qwen_3_5_gdn_block(
        "verify",
        geometry=SMALL,
        device=CPU,
        requests=2,
        tokens_per_request=4,
        backend="fake",
    )
    plan.run(**tv)
    with pytest.raises(ValueError, match="form='verify'"):
        qwen_3_5_gdn_block_decode(**t, geometry=SMALL, plan=plan)

    api.clear_plan_cache()
    qwen_3_5_gdn_block_decode(**t, geometry=SMALL, backend="fake")
    assert len(fake_backend) == 6  # rebuilt after the clear


@pytest.mark.parametrize(
    "name, value, match",
    [
        ("qkv", torch.zeros(3, 99, dtype=torch.bfloat16), "qkv must have shape"),
        ("hidden", torch.zeros(3, 64, dtype=torch.float16), "hidden must be"),
        ("A_log", torch.zeros(5), "A_log must have shape"),
        (
            "ssm_state",
            torch.zeros(6, 4, 16, 16).transpose(2, 3),
            "each slot contiguous",
        ),
        (
            "conv_state",
            torch.zeros(6, 10, 128, dtype=torch.bfloat16).transpose(1, 2),
            "conv_state must have shape",
        ),
        ("state_indices", torch.zeros(3, dtype=torch.int64), "state_indices must be"),
        ("out_scale", torch.ones(2), "one-element"),
        ("out_scale", None, "an FP8 out needs out_scale"),
        ("out", torch.empty(3, 4, 16, dtype=torch.float16), "out must be"),
        ("out_bf16", torch.empty(3, 4, 16, dtype=torch.float16), "out_bf16 must be"),
        ("out_bf16", torch.empty(2, 4, 16, dtype=torch.bfloat16), "out_bf16 must"),
    ],
)
def test_bind_inputs_names_the_operand(fake_backend, name, value, match):
    t = _tensors(SMALL, 3, 1, "decode")
    t[name] = value
    with pytest.raises(ValueError, match=match):
        qwen_3_5_gdn_block_decode(**t, geometry=SMALL, backend="fake")


def test_out_bf16_goes_with_an_fp8_out(fake_backend):
    t = _tensors(SMALL, 3, 1, "decode")
    y = torch.empty(3, 4, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="next to an FP8 out"):
        qwen_3_5_gdn_block_decode(
            **dict(t, out_scale=None), geometry=SMALL, backend="fake", out=y, out_bf16=y
        )


# --------------------------------------------------------------------------- b and a precomputed (ba_input)


def test_ba_input_support():
    """FROST is registered without ba_input: a typed decline before any device check. cutedsl serves ba_input decode
    plans and then drops its d_model rule (no BA projection)."""
    for form in ("decode", "verify"):
        sup = qwen_3_5_gdn_block_support(CPU, FROST, form, ba_input=True)
        assert not sup.served and sup.kind == "form" and "precomputed" in sup.reason, (
            sup
        )
    with pytest.raises(NotImplementedError, match="precomputed"):
        prepare_qwen_3_5_gdn_block(
            "decode", geometry=FROST, device=CPU, requests=1, ba_input=True
        )
    sup = qwen_3_5_gdn_block_support(CPU, FROST, "decode", ba_input=1)
    assert not sup.served and sup.kind == "argument", sup


def test_cutedsl_dsl_decline(monkeypatch):
    """On SM100 without ``cutlass.experimental`` (an older DSL) cutedsl declines with kind ``dsl``."""
    monkeypatch.setattr(cutedsl_admission, "device_cc", lambda device: (10, 0))
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_experimental_available",
        lambda: False,
    )
    sup = qwen_3_5_gdn_block_support(
        "cuda:0", Qwen35GdnGeometry(**QWEN36_35B_A3B), "decode", "cutedsl"
    )
    assert not sup.served and sup.kind == "dsl" and "upgrade" in sup.reason, sup


def test_cutedsl_ba_input_admission(monkeypatch):
    monkeypatch.setattr(cutedsl_admission, "device_cc", lambda device: (10, 0))
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_experimental_available",
        lambda: True,
    )
    odd = Qwen35GdnGeometry(**dict(QWEN36_35B_A3B, d_model=1000))
    for g in (Qwen35GdnGeometry(**QWEN36_35B_A3B), odd):
        sup = qwen_3_5_gdn_block_support(
            "cuda:0", g, "decode", "cutedsl", requests=128, ba_input=True
        )
        assert sup.served, sup
    sup = qwen_3_5_gdn_block_support("cuda:0", odd, "decode", "cutedsl")
    assert not sup.served and sup.kind == "geometry", sup
    sup = qwen_3_5_gdn_block_support(
        "cuda:0", FROST, "verify", "cutedsl", ba_input=True
    )
    assert not sup.served and sup.kind == "shape", sup


@pytest.fixture
def fake_ba_backend():
    built = []

    def support_fn(
        device, geometry, form, requests, tokens_per_request, ba_input=False
    ):
        return None

    def build_fn(spec):
        built.append(_Recorder(spec))
        return built[-1]

    api.register_backend("fake_ba", support_fn, build_fn, ba_input=True)
    yield built
    api.unregister_backend("fake_ba")
    api.clear_plan_cache()


def test_ba_input_plans_with_a_fake_backend(fake_ba_backend):
    t = _tensors(SMALL, 3, 1, "decode")
    hidden, ba_weight = t.pop("hidden"), t.pop("ba_weight")
    ba = torch.zeros(5, 16, dtype=torch.bfloat16)[
        :3, :8
    ]  # [rows, 2 Hv], row stride 32 bytes
    qwen_3_5_gdn_block_decode(
        **t, hidden=None, ba_weight=None, ba=ba, geometry=SMALL, backend="fake_ba"
    )
    qwen_3_5_gdn_block_decode(
        **t, hidden=hidden, ba_weight=ba_weight, geometry=SMALL, backend="fake_ba"
    )
    assert [r.spec.ba_input for r in fake_ba_backend] == [True, False]
    inputs = fake_ba_backend[0].ran[-1]
    assert inputs.ba is ba and inputs.hidden is None and inputs.ba_weight is None
    assert fake_ba_backend[1].ran[-1].ba is None

    for kw, match in (
        (dict(hidden=hidden, ba_weight=ba_weight, ba=ba), "not both"),
        (dict(hidden=None, ba_weight=None), "hidden must be"),
        (
            dict(
                hidden=None, ba_weight=None, ba=torch.zeros(3, 6, dtype=torch.bfloat16)
            ),
            "ba must have shape",
        ),
        (
            dict(
                hidden=None,
                ba_weight=None,
                ba=torch.zeros(3, 8, 2, dtype=torch.bfloat16)[:, :, 0],
            ),
            "column axis must be contiguous",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            qwen_3_5_gdn_block_decode(**t, **kw, geometry=SMALL, backend="fake_ba")

    # a cached ba_input plan is not served to ba_input=1
    with pytest.raises(ValueError, match="ba_input must be a bool"):
        api.cached_plan(
            "decode",
            geometry=SMALL,
            device=CPU,
            requests=3,
            backend="fake_ba",
            ba_input=1,
        )

    plan = prepare_qwen_3_5_gdn_block(
        "decode", geometry=SMALL, device=CPU, requests=3, backend="fake_ba"
    )
    with pytest.raises(ValueError, match="ba_input=False"):
        qwen_3_5_gdn_block_decode(
            **t, hidden=None, ba_weight=None, ba=ba, geometry=SMALL, plan=plan
        )
    with pytest.raises(ValueError, match="hidden and ba_weight must be None"):
        prepare_qwen_3_5_gdn_block(
            "decode",
            geometry=SMALL,
            device=CPU,
            requests=3,
            backend="fake_ba",
            ba_input=True,
        ).run(**t, hidden=hidden, ba_weight=ba_weight, ba=ba)


def test_ba_input_capability_is_declared_at_registration():
    """A backend registered without ba_input=True declines ba_input plans without its support function being asked,
    even when that function takes a ba_input parameter."""
    asked = []

    def support_fn(
        device, geometry, form, requests, tokens_per_request, ba_input=False
    ):
        asked.append(ba_input)
        return None

    api.register_backend("no_ba", support_fn, lambda spec: None)
    try:
        sup = qwen_3_5_gdn_block_support(CPU, SMALL, "decode", "no_ba", ba_input=True)
        assert not sup.served and sup.kind == "form" and "ba_input=True" in sup.reason
        assert asked == []
    finally:
        api.unregister_backend("no_ba")
    with pytest.raises(ValueError, match="ba_input must be a bool"):
        api.register_backend("bad", support_fn, lambda spec: None, ba_input=1)


# --------------------------------------------------------------------------- import isolation

_REPO_ROOT = pathlib.Path(__file__).parents[3]

_ISOLATION = """
import sys
import flashinfer
before = set(sys.modules)
import flashinfer.qwen_3_5_gdn_block as q
added = set(sys.modules) - before
assert not any(k.startswith("flashinfer.experimental.qwen_3_5_gdn_block") for k in added), sorted(added)
for name in ("qwen_3_5_gdn_block_support", "qwen_3_5_gdn_block_decode", "qwen_3_5_gdn_block_verify",
             "prepare_qwen_3_5_gdn_block"):
    assert getattr(q, name).is_experimental is True, name
import torch
g = q.Qwen35GdnGeometry(d_model=5120, num_v_heads=48, num_k_heads=16, head_k_dim=128, head_v_dim=128, conv_kernel=4)
sup = q.qwen_3_5_gdn_block_support(torch.device("cpu"), g, "verify")
assert not sup.served and sup.kind == "device", sup
sup = q.qwen_3_5_gdn_block_support(torch.device("cpu"), g, "decode", None)
assert not sup.served and sup.backend == "frost" and sup.kind == "device", sup
loaded = {k for k in sys.modules if k.startswith("flashinfer.experimental.qwen_3_5_gdn_block")}
for heavy in ("runner", "gdn", "gdn_verify"):
    assert f"flashinfer.experimental.qwen_3_5_gdn_block.backends.frost.{heavy}" not in loaded, sorted(loaded)
print("ok")
"""


def test_import_and_probe_load_no_kernel():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(_REPO_ROOT), env.get("PYTHONPATH")))
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _ISOLATION],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(_REPO_ROOT),
    )
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stderr[
        -4000:
    ]
