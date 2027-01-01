"""Spec of the specialized MoE kernel ``bf16_prefill_sm120_qwen4``.

One served configuration (Qwen4-35B-A3B prefill: 256 experts, top-8 routing computed
by the caller, hidden 2048, intermediate 512, SwiGLU, BF16) on SM120 GPUs with 188 SMs
and the CuTe DSL. It reads the ``cutlass_bf16`` weight view; the layer skips it for
every other configuration and device and leaves every other call on the backends that
read the same view, ``cutlass_bf16`` and ``cudnn_frost_bf16``.
The shared tests are in ``tests/moe/test_unified_moe_specialized.py``; the checks below
are this kernel's own: token counts around its tile and routing blocks, uneven routing,
input magnitude, unused routing slots and repeatability.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

import flashinfer.utils as fi_utils
from flashinfer.cute_dsl.availability import is_cute_dsl_available
from flashinfer.fused_moe import (
    CutlassBf16Config,
    ExecutionConfig,
    ExpertConfig,
    GeGLU,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    SwiGLU,
)
from flashinfer.fused_moe.backends.specialized.kernels import (
    bf16_prefill_sm120_qwen4 as kernel_package,
)
from flashinfer.fused_moe.backends.specialized.kernels.bf16_prefill_sm120_qwen4 import (
    kernel as bf16_prefill,
)
from flashinfer.utils import get_compute_capability

from . import Check, KernelSpec

_NAME = "bf16_prefill_sm120_qwen4"
_SIBLING = "cutlass_bf16"
_KEY = "specialized"  # SpecializedMoERunner.backend_key
_E = bf16_prefill.NUM_EXPERTS
_TOP_K = bf16_prefill.TOP_K
_H = bf16_prefill.HIDDEN_SIZE
_I = bf16_prefill.INTERMEDIATE_SIZE
_MAX = bf16_prefill.MAX_TOKENS
_BF16 = QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16)

# Against the FP32 reference. The SwiGLU output and each expert's output row are
# rounded to BF16, whose relative rounding error is at most 2**-8 (0.4%).
_MAX_REL_L2, _ATOL, _RTOL = 0.01, 0.01, 0.02


def _here() -> bool:
    return (
        torch.cuda.is_available()
        and get_compute_capability(torch.device("cuda")) == (12, 0)
        and torch.cuda.get_device_properties("cuda").multi_processor_count
        == bf16_prefill.SM_COUNT
        and is_cute_dsl_available()
    )


def _config(**overrides) -> MoEConfig:
    """The served configuration (default backend list), with field overrides."""
    routing = dict(num_experts=_E, top_k=_TOP_K)
    experts = dict(intermediate_size=_I)
    for key in list(overrides):
        if key in routing:
            routing[key] = overrides.pop(key)
        elif key in ("intermediate_size", "local_expert_offset", "local_num_experts"):
            experts[key] = overrides.pop(key)
    overrides.setdefault("quant", _BF16)
    overrides.setdefault("execution", ExecutionConfig(tune_max_num_tokens=2 * _MAX))
    return MoEConfig(
        routing=RoutingConfig(**routing),
        experts=ExpertConfig(**experts),
        **overrides,
    )


_CONFIG_CASES = {
    "served": ({}, None),
    "num_experts": ({"num_experts": 128, "local_num_experts": 128}, "serves only"),
    "top_k": ({"top_k": 4}, "serves only"),
    "intermediate": ({"intermediate_size": 1024}, "serves only"),
    "expert_parallel": ({"local_num_experts": 128}, "expert parallelism"),
    "expert_offset": (
        {"local_expert_offset": 128, "local_num_experts": 128},
        "expert parallelism",
    ),
    "mxfp8": (
        {"quant": QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)},
        "does not support",
    ),
    "swiglu_limit": ({"activation": SwiGLU(limit=7.0)}, "default SwiGLU"),
    "geglu": ({"activation": GeGLU()}, "does not support"),
    "no_finalize": ({"finalize": MoEFinalizeConfig(do_finalize=False)}, "do_finalize"),
    "sm100": ({"_arch": 100}, "exact SM120"),
    "sm121": ({"_arch": 121}, "exact SM120"),
    "no_cute_dsl": ({"_cute_dsl": False}, "CuTe DSL"),
    "fewer_sms": ({"_sms": 84}, "needs 188 SMs"),
}


def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _meta_call(num_tokens=None):
    """A served call (activation pack + weight view) on meta tensors."""
    num_tokens = 4096 if num_tokens is None else num_tokens
    pack = dict(
        hidden_states_q=_meta((num_tokens, _H), torch.bfloat16),
        hidden_states_scale=None,
        topk_ids=_meta((num_tokens, _TOP_K), torch.int32),
        topk_weights=_meta((num_tokens, _TOP_K), torch.float32),
        routing_input_mode=RoutingInputMode.PackedPrecomputed,
    )
    view = {
        "fc1_expert_weights": _meta((_E, 2 * _I, _H), torch.bfloat16),
        "fc2_expert_weights": _meta((_E, _H, _I), torch.bfloat16),
    }
    return pack, view


_MIN = bf16_prefill._load_allowlist()["min"]

# (pack overrides, weight-view overrides, expected reject reason). Meta tensors
# pass every check but the device check, the last one.
_CALL_CASES = {
    "served": ({}, {}, "device"),
    "tokens_min": ({"num_tokens": _MIN}, {}, "device"),
    "tokens_max": ({"num_tokens": _MAX}, {}, "device"),
    "tokens_below_min": ({"num_tokens": _MIN - 1}, {}, "num_tokens"),
    "tokens_above_max": ({"num_tokens": _MAX + 1}, {}, "num_tokens"),
    "fp32_hidden": (
        {"hidden_states_q": _meta((4096, _H), torch.float32)},
        {},
        "input_layout",
    ),
    "hidden_4096": (
        {"hidden_states_q": _meta((4096, 4096), torch.bfloat16)},
        {},
        "input_layout",
    ),
    "hidden_strided": (
        {"hidden_states_q": _meta((4096, 2 * _H), torch.bfloat16)[:, :_H]},
        {},
        "input_layout",
    ),
    "bf16_topk_weights": (
        {"topk_weights": _meta((4096, _TOP_K), torch.bfloat16)},
        {},
        "input_layout",
    ),
    "top_4": (
        {
            "topk_ids": _meta((4096, 4), torch.int32),
            "topk_weights": _meta((4096, 4), torch.float32),
        },
        {},
        "input_layout",
    ),
    "swiglu_params_in_view": (
        {},
        {"swiglu_limit": _meta((_E,), torch.float32)},
        "weight_view_extras",
    ),
    "weights_transposed": (
        {},
        {"fc2_expert_weights": _meta((_E, _I, _H), torch.bfloat16).transpose(1, 2)},
        "weight_layout",
    ),
    "weights_fp32": (
        {},
        {"fc1_expert_weights": _meta((_E, 2 * _I, _H), torch.float32)},
        "weight_layout",
    ),
}


# ---------------------------------------------------------------------------
# The served path on SM120 with the CuTe DSL
# ---------------------------------------------------------------------------

_WEIGHTS: dict = {}


def _weights():
    """(w1, w2) with a trained model's magnitude, and the weight pack registering
    them under "cutlass_bf16" only (built once)."""
    if "pack" not in _WEIGHTS:
        g = torch.Generator(device="cuda").manual_seed(1234)
        w1, w2 = (
            (torch.randn(shape, generator=g, device="cuda") * 0.027).bfloat16()
            for shape in ((_E, 2 * _I, _H), (_E, _H, _I))
        )
        pack = MoEWeightPack()
        pack.prepare_for(
            _SIBLING,
            CutlassBf16Config.prepare_weights(
                w1, w2, num_local_experts=_E, hidden_size=_H, intermediate_size=_I
            ),
        )
        _WEIGHTS["tensors"], _WEIGHTS["pack"] = (w1, w2), pack
    return _WEIGHTS["tensors"], _WEIGHTS["pack"]


def _routing(kind, num_tokens, g):
    """int32 [T, 8] expert ids, distinct within a token."""
    if kind == "spread":  # every expert as evenly as possible
        ids = torch.arange(num_tokens * _TOP_K, device="cuda") % _E
        return ids.view(num_tokens, _TOP_K).int()
    scores = torch.rand((num_tokens, _E), generator=g, device="cuda")
    if kind == "same8":  # 8 experts with T rows each, 248 with none
        return scores[:1].topk(_TOP_K, dim=-1).indices.int().repeat(num_tokens, 1)
    if kind == "hot":  # expert 0 in every token
        scores[:, 0] = 2.0
    else:
        assert kind == "serving", kind
    return scores.topk(_TOP_K, dim=-1).indices.int()


def _inputs(num_tokens, kind="serving", seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((num_tokens, _H), generator=g, device="cuda").bfloat16()
    logits = torch.randn((num_tokens, _TOP_K), generator=g, device="cuda")
    return x, _routing(kind, num_tokens, g), torch.softmax(logits, dim=-1)


def _pack(x, ids, weights):
    return MoEActivationPack(
        hidden_states_q=x,
        hidden_states_scale=None,
        topk_ids=ids,
        topk_weights=weights,
        routing_input_mode=RoutingInputMode.PackedPrecomputed,
    )


@torch.no_grad()
def _reference(x, ids, weights):
    """FP32: per route, (silu(gate @ x) * (up @ x)) @ w2^T times its weight. Ids
    outside [0, 256) are unused slots."""
    (w1, w2), _ = _weights()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in ids.unique().tolist():
        if not 0 <= e < _E:
            continue
        token, slot = torch.where(ids == e)
        up, gate = (x[token].float() @ w1[e].float().T).chunk(2, dim=1)
        rows = (F.silu(gate) * up) @ w2[e].float().T
        out.index_add_(0, token, rows * weights[token, slot, None])
    return out


def _assert_close(out, ref, what, elementwise=True):
    assert out.shape == ref.shape and out.dtype == torch.bfloat16, what
    assert bool(torch.isfinite(out).all()), what
    err = (out.double() - ref.double()).abs()
    rel = float(err.norm() / ref.double().norm())
    assert rel <= _MAX_REL_L2, f"{what}: relative L2 error {rel}"
    if elementwise:
        excess = float((err - (_ATOL + _RTOL * ref.double().abs())).max())
        assert excess <= 0, f"{what}: over the elementwise tolerance by {excess}"


# ---------------------------------------------------------------------------
# This kernel's own checks: the pipeline called directly, so they also cover token
# counts outside the allowlist
# ---------------------------------------------------------------------------


def _run_kernel(x, ids, weights):
    from flashinfer.fused_moe.cute_dsl.blackwell import bf16_moe_prefill as kernels

    (w1, w2), _ = _weights()
    kernels.compile_kernels(x.device)
    # every element must be written: a NaN left over fails the comparison
    out = torch.full_like(x, float("nan"))
    return kernels.run(x, ids, weights, w1, w2, out)


def _check_constants(spec, ctx):
    """kernel.py must not import the CuTe DSL, so it repeats the geometry."""
    from flashinfer.fused_moe.cute_dsl.blackwell import bf16_moe_prefill as kernels

    assert (kernels.NUM_EXPERTS, kernels.TOP_K) == (_E, _TOP_K)
    assert (kernels.HIDDEN, kernels.INTER) == (_H, _I)
    assert kernels.MAX_TOKENS == _MAX


def _check_sizes(spec, ctx):
    inputs = _inputs(ctx.num_tokens, seed=ctx.num_tokens)
    _assert_close(_run_kernel(*inputs), _reference(*inputs), f"T={ctx.num_tokens}")


def _check_uneven_routing(spec, ctx):
    inputs = _inputs(ctx.num_tokens, ctx.kind, seed=100)
    out = _run_kernel(*inputs)
    _assert_close(out, _reference(*inputs), ctx.kind)
    # where a route is stored varies between runs, the output must not
    assert torch.equal(out, _run_kernel(*inputs))


def _check_input_magnitude(spec, ctx):
    x, ids, weights = _inputs(2048, seed=300)
    inputs = ((x.float() * ctx.scale).bfloat16(), ids, weights)
    # the absolute tolerance is for inputs of unit variance
    _assert_close(
        _run_kernel(*inputs), _reference(*inputs), f"x * {ctx.scale}", elementwise=False
    )


def _check_unused_slots(spec, ctx):
    """Unused slots in some tokens, and in every slot of the last 40."""
    x, ids, weights = _inputs(ctx.num_tokens, seed=500)
    g = torch.Generator(device="cuda").manual_seed(500)
    ids[torch.rand(ids.shape, generator=g, device="cuda") < 0.2] = ctx.unused_id
    ids[-40:] = ctx.unused_id
    out = _run_kernel(x, ids, weights)
    assert bool((out[-40:] == 0).all())
    _assert_close(out, _reference(x, ids, weights), f"id {ctx.unused_id}")


def _check_concurrent_streams(spec, ctx):
    """Every call allocates its own workspace, so calls on two streams may overlap."""
    calls = [_inputs(2048, "hot", seed=600), _inputs(4096, seed=601)]
    expected = [_run_kernel(*inputs).clone() for inputs in calls]
    streams = [torch.cuda.Stream() for _ in calls]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    outs = []
    for _ in range(8):
        for i, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                outs.append((i, _run_kernel(*calls[i])))
    torch.cuda.synchronize()
    for i, out in outs:
        assert torch.equal(out, expected[i]), i


def _check_misaligned_input(spec, ctx):
    """The kernels load 16 bytes at a time, so the kernel declines a call whose
    hidden states are not 16-byte aligned (the CUTLASS backend raises on one)."""
    _, weight_pack = _weights()
    x, ids, weights = _inputs(spec.lazy_admitted_tokens, seed=2)
    shifted = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)[1:].view_as(x)
    assert x.data_ptr() % 16 == 0 and shifted.data_ptr() % 16 == 2
    (runner,) = [r for r in MoELayer(_config()).runners if r.backend_key == _KEY]
    assert not runner.accepts(_pack(shifted, ids, weights), weight_pack)
    assert bf16_prefill.stats()["rejects"] == {"input_layout": 1}
    assert runner.accepts(_pack(x, ids, weights), weight_pack)


def _params(**axis):
    ((key, values),) = axis.items()
    return tuple((str(v), {key: v}) for v in values)


# ---------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------


class _Bf16PrefillSpec(KernelSpec):
    def available(self):
        return _here()

    def config(self, **overrides):
        return _config(**overrides)

    def pin_device(self, monkeypatch, overrides):
        arch = overrides.pop("_arch", 120)
        sms = overrides.pop("_sms", bf16_prefill.SM_COUNT)
        cute_dsl = overrides.pop("_cute_dsl", True)
        monkeypatch.setattr(bf16_prefill, "cute_dsl_available", lambda: cute_dsl)
        monkeypatch.setattr(
            fi_utils, "get_compute_capability", lambda d: divmod(arch, 10)
        )
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(multi_processor_count=sms),
        )
        return overrides

    def meta_call(self, num_tokens=None):
        return _meta_call(num_tokens)

    def contract_violation(self):
        return {"topk_weights": _meta((4096, _TOP_K), torch.bfloat16)}

    def check_allowlist(self, allowlist, payload):
        assert allowlist["min"] == payload["num_tokens"]["min"]
        assert allowlist["max"] == payload["num_tokens"]["max"] <= _MAX
        assert tuple(payload["compute_capability"]) == bf16_prefill.COMPUTE_CAPABILITY

    def check_aot(self, monkeypatch):
        """The CuTe DSL programs compile at run time; nothing goes to flashinfer.aot."""
        assert (
            kernel_package.KERNEL.aot_jit_specs({"sm120": True, "sm120f": True}) == []
        )

    def weights(self):
        return _weights()

    def inputs(self, num_tokens, kind="serving", seed=1):
        return _inputs(num_tokens, kind, seed)

    def pack(self, *inputs):
        return _pack(*inputs)

    def check_numerics(self, inputs, out, stock, layered, on_kernel):
        if on_kernel:
            assert torch.equal(layered, out)
        reference = _reference(*inputs)
        for what, o in ((_NAME, out), (_SIBLING, stock), ("layer", layered)):
            _assert_close(o, reference, what)

    def check_replay(self, inputs, replayed, eager, on_kernel):
        reference = _reference(*inputs)
        _assert_close(replayed, reference, "replayed")
        _assert_close(eager, reference, "eager")
        if on_kernel:
            assert torch.equal(replayed, eager)


SPEC = _Bf16PrefillSpec(
    name=_NAME,
    kernel_module=bf16_prefill,
    package=kernel_package,
    kernel_class=bf16_prefill.Bf16PrefillSm120Qwen4Kernel,
    sibling=_SIBLING,
    sibling_config=CutlassBf16Config(),
    other_backends=("cudnn_frost_bf16",),
    quant_variants=((QuantFormat.BF16, QuantFormat.BF16),),
    routing_modes=(RoutingInputMode.PackedPrecomputed,),
    activation_classes=(SwiGLU,),
    compute_capabilities=(120,),
    skip_reason=f"{_NAME} runs on SM120 GPUs with 188 SMs and the CuTe DSL",
    kernel_module_path="flashinfer.fused_moe.cute_dsl.blackwell.bf16_moe_prefill",
    config_cases=_CONFIG_CASES,
    call_cases=_CALL_CASES,
    meta_tokens=4096,
    meta_rejected_tokens=_MAX + 1,
    numerics_cases=(
        ("2048", {"num_tokens": 2048}),
        ("7646", {"num_tokens": 7646}),
        ("8192_hot", {"num_tokens": 8192, "kind": "hot"}),
    ),
    lazy_rejected_tokens=_MAX + 1,
    lazy_admitted_tokens=2048,
    graph_tokens=4096,
    perf_cases=(("2048", 2048), ("4096", 4096), ("8192", 8192)),
    min_speedup=1.15,
    checks=(
        Check("constants", _check_constants),
        # around the 128-row tile and the 256-token routing block, and the
        # sizes of prefill chunks
        Check(
            "sizes",
            _check_sizes,
            _params(
                num_tokens=(1, 2, 7, 64, 127, 128, 129, 255, 257)
                + (1000, 2047, 2049, 4095, 4097, 7646, 8192)
            ),
        ),
        Check(
            "uneven_routing",
            _check_uneven_routing,
            tuple(
                (f"{t}-{kind}", {"num_tokens": t, "kind": kind})
                for t in (2048, 7646)
                for kind in ("same8", "spread", "hot")
            ),
        ),
        Check("input_magnitude", _check_input_magnitude, _params(scale=(8.0, 0.125))),
        Check(
            "unused_slots",
            _check_unused_slots,
            (
                ("2048-minus_1", {"num_tokens": 2048, "unused_id": -1}),
                ("7646-minus_1", {"num_tokens": 7646, "unused_id": -1}),
                ("2048-256", {"num_tokens": 2048, "unused_id": 256}),
            ),
        ),
        Check("concurrent_streams", _check_concurrent_streams),
        Check("misaligned_input", _check_misaligned_input),
    ),
)
