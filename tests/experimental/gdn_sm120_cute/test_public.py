# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import warnings
from types import SimpleNamespace

import pytest
import torch
from flashinfer import gdn_prefill as fi
from flashinfer.utils import get_compute_capability
from .test_cute import _assert_relative


@pytest.fixture(autouse=True)
def sm120(request):
    if request.function.__name__ in (
        "test_import_isolation",
        "test_reject_pool_metadata",
    ):
        return
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) != (12, 0):
        pytest.skip("requires SM120")


def inputs(lengths=(64, 96), dtype=torch.bfloat16, index_dtype=torch.int32):
    torch.manual_seed(6342)
    total = sum(lengths)
    hq, hv = 2, 6
    q, k = [
        torch.nn.functional.normalize(
            torch.randn(total, hq, 128, device="cuda"), dim=-1
        ).to(dtype)
        for _ in range(2)
    ]
    v = torch.randn(total, hv, 128, device="cuda", dtype=dtype)
    g = torch.nn.functional.logsigmoid(torch.randn(total, hv, device="cuda")) / 16
    beta = torch.rand_like(g)
    initial = torch.randn(len(lengths), hv, 128, 128, device="cuda")
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    cu = torch.tensor(offsets, device="cuda", dtype=index_dtype)
    kwargs = dict(
        g=g,
        beta=beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=offsets,
        gate_domain="log",
        max_seqlen=max(lengths),
    )
    return (q, k, v), kwargs


@pytest.mark.parametrize("lengths", [(64, 96), (65, 95)])
@pytest.mark.parametrize("use_cp", ["auto", False, True])
@pytest.mark.parametrize("preallocated", [False, True])
@pytest.mark.parametrize("scale", [None, 0.0, 0.25])
@torch.inference_mode()
def test_public_forward(lengths, use_cp, preallocated, scale, monkeypatch):
    from flashinfer.experimental.gdn_sm120_cute import _api

    args, kwargs = inputs(lengths)
    kwargs.update(use_cp=use_cp, scale=scale)
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    calls = []
    original = _api.chunk_gated_delta_rule

    def capture(*a, **kw):
        calls.append(kw["plan"].full_chunks)
        return original(*a, **kw)

    monkeypatch.setattr(_api, "chunk_gated_delta_rule", capture)
    if preallocated:
        kwargs.update(
            output=torch.empty_like(args[2]),
            output_state=torch.empty_like(kwargs["initial_state"]),
        )
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    # The public adapter is supported on every SM120 SKU; only the qualified
    # 156-SM part should enter the experimental implementation.
    expected_calls = (
        [all(n % 32 == 0 for n in lengths)]
        if torch.cuda.get_device_properties(args[0].device).multi_processor_count == 156
        else []
    )
    assert calls == expected_calls
    for x, y in zip(actual, expected, strict=True):
        _assert_relative(x, y.double())
    if preallocated:
        assert actual[0] is kwargs["output"] and actual[1] is kwargs["output_state"]


@pytest.mark.parametrize("sm_count", [170, 188])
@torch.inference_mode()
def test_public_unqualified_sm120_fallback(sm_count, monkeypatch):
    from flashinfer.experimental.gdn_sm120_cute import _api, backend

    args, kwargs = inputs()
    kwargs["use_cp"] = False
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)

    # Override only the adapter's view of the SKU. Patching torch.cuda itself
    # would also change the official implementation that must remain runnable.
    adapter_cuda = SimpleNamespace(**vars(torch.cuda))
    adapter_cuda.get_device_properties = lambda device: SimpleNamespace(
        major=12, minor=0, multi_processor_count=sm_count
    )
    adapter_torch = SimpleNamespace(**vars(torch))
    adapter_torch.cuda = adapter_cuda
    monkeypatch.setattr(backend, "torch", adapter_torch)

    def forbidden(*a, **kw):
        raise AssertionError("unqualified SM120 SKU must use official implementation")

    monkeypatch.setattr(_api, "chunk_gated_delta_rule", forbidden)
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y)


@torch.inference_mode()
def test_public_plan_cache_overflow_preserves_capture(monkeypatch):
    if torch.cuda.get_device_properties("cuda").multi_processor_count != 156:
        pytest.skip("CuTe metadata-cache qualification requires 156 SMs")
    from flashinfer.experimental.gdn_sm120_cute import _api, backend

    plans = {}
    monkeypatch.setattr(backend, "_plans", plans)
    monkeypatch.setattr(backend, "_plan_cache_full_warned", False)
    calls = []
    original = _api.chunk_gated_delta_rule

    def capture(*a, **kw):
        calls.append(kw["plan"])
        return original(*a, **kw)

    monkeypatch.setattr(_api, "chunk_gated_delta_rule", capture)
    first_args, first_kwargs = inputs((33,))
    first_kwargs["use_cp"] = False
    expected = fi.chunk_gated_delta_rule(
        *first_args, backend="flashinfer", **first_kwargs
    )
    fi.chunk_gated_delta_rule(*first_args, backend="sm120_cute", **first_kwargs)
    for length in range(34, 97):
        args, kwargs = inputs((length,))
        kwargs["use_cp"] = False
        fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    assert len(plans) == len(calls) == 64
    warmed_plans = plans.copy()
    first_plan = calls[0]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fi.chunk_gated_delta_rule(
            *first_args, backend="sm120_cute", **first_kwargs
        )
    assert len(calls) == 65 and calls[-1] is first_plan

    args, kwargs = inputs((97,))
    kwargs["use_cp"] = False
    fallback_expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    with pytest.warns(RuntimeWarning, match="64"):
        actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    for x, y in zip(actual, fallback_expected, strict=True):
        torch.testing.assert_close(x, y)

    args, kwargs = inputs((98,))
    kwargs["use_cp"] = False
    fallback_expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", RuntimeWarning)
        actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    assert not any(issubclass(w.category, RuntimeWarning) for w in recorded)
    for x, y in zip(actual, fallback_expected, strict=True):
        torch.testing.assert_close(x, y)
    assert len(calls) == 65
    assert tuple(plans) == tuple(warmed_plans)
    assert all(plans[key] is plan for key, plan in warmed_plans.items())

    actual = fi.chunk_gated_delta_rule(
        *first_args, backend="sm120_cute", **first_kwargs
    )
    assert len(calls) == 66 and calls[-1] is first_plan
    for x, y in zip(actual, expected, strict=True):
        _assert_relative(x, y.double())
    # Overflow must not release metadata still referenced by an existing graph.
    graph.replay()
    torch.cuda.synchronize()
    for x, y in zip(captured, expected, strict=True):
        _assert_relative(x, y.double())


@pytest.mark.parametrize(
    "name", ["prefix_lens", "checkpoint_state_indices", "output_state_indices"]
)
def test_reject_pool_metadata(name):
    x = torch.empty(1, 1, 128, dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match=name):
        fi.chunk_gated_delta_rule(
            x, x, x, backend="sm120_cute", **{name: torch.tensor([0], device="cpu")}
        )


@pytest.mark.parametrize(
    "checkpoint_dtype", [torch.float32, torch.bfloat16, torch.float16]
)
@pytest.mark.parametrize(
    "lengths,every,use_cp,index_dtype",
    [
        (lengths, 64, False, torch.int64)
        for lengths in ((100,), (64, 32), (200, 200), (32,))
    ]
    # Only the 2048-token sequence is long enough to be split into CP segments.
    + [
        (lengths, 192, cp, torch.int32)
        for lengths in ((200, 450), (200, 2048))
        for cp in ("auto", True)
    ],
)
@torch.inference_mode()
def test_public_checkpoint_remainders(
    lengths, every, use_cp, index_dtype, checkpoint_dtype, monkeypatch
):
    from flashinfer.experimental.gdn_sm120_cute import _api

    args, kwargs = inputs(lengths)
    kwargs["use_cp"] = False
    counts = [n // every for n in lengths]
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n)
    kwargs.update(
        checkpoint_every_n_tokens=every,
        checkpoint_cu_starts=torch.tensor(starts, device="cuda", dtype=index_dtype),
    )
    shape = (sum(counts), 6, 128, 128)
    reference_checkpoints = torch.full(
        shape, float("nan"), device="cuda", dtype=checkpoint_dtype
    )
    kwargs["state_checkpoints"] = reference_checkpoints
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)

    kwargs["use_cp"] = use_cp
    calls = []
    original = _api.chunk_gated_delta_rule

    def capture(*a, **kw):
        split = kw["plan"].segments.shape[0] > len(lengths)
        calls.append((kw["checkpoint_every_n_tokens"], split))
        return original(*a, **kw)

    monkeypatch.setattr(_api, "chunk_gated_delta_rule", capture)
    actual_checkpoints = torch.full(
        shape, float("nan"), device="cuda", dtype=checkpoint_dtype
    )
    kwargs["state_checkpoints"] = actual_checkpoints
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    native = (
        torch.cuda.get_device_properties(args[0].device).multi_processor_count == 156
    )
    split = max(lengths) >= 2048
    assert calls == ([(every, split)] if native else [])
    if native and split and checkpoint_dtype == torch.float32:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
        actual_checkpoints.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    for x, y in zip(actual, expected, strict=True):
        _assert_relative(x, y.double())
    if sum(counts) > 0:
        assert torch.isfinite(actual_checkpoints).all()
        _assert_relative(actual_checkpoints, reference_checkpoints.double())


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2]
)
@torch.inference_mode()
def test_public_low_precision_state_fallback(dtype, monkeypatch):
    from flashinfer.experimental.gdn_sm120_cute import _api

    args, kwargs = inputs()
    kwargs["use_cp"] = False
    kwargs["initial_state"] = (kwargs["initial_state"] * 0.01).to(dtype)
    kwargs["output_state"] = torch.empty_like(kwargs["initial_state"])
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    expected = (expected[0].clone(), expected[1].float().clone())

    def forbidden(*a, **kw):
        raise AssertionError("non-FP32 state must fall back")

    monkeypatch.setattr(_api, "chunk_gated_delta_rule", forbidden)
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1].float(), expected[1])


@torch.inference_mode()
def test_public_state_pool_fallback():
    args, kwargs = inputs()
    kwargs.update(
        use_cp=False,
        state_indices=torch.tensor([0, 2], device="cuda", dtype=torch.int32),
    )
    initial = torch.randn(3, 6, 128, 128, device="cuda")
    kwargs["initial_state"] = initial
    kwargs["output_state"] = initial.clone()
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    expected = (expected[0].clone(), expected[1].clone())
    kwargs["output_state"] = initial.clone()
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y)


@torch.inference_mode()
def test_public_output_state_without_return_and_graph():
    args, kwargs = inputs()
    kwargs.update(
        use_cp=False,
        output=torch.empty_like(args[2]),
        output_state=torch.empty_like(kwargs["initial_state"]),
        output_final_state=False,
    )
    fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    expected = kwargs["output_state"].clone()
    out = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    assert isinstance(out, torch.Tensor)
    _assert_relative(kwargs["output_state"], expected.double())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    graph.replay()
    torch.cuda.synchronize()
    _assert_relative(kwargs["output_state"], expected.double())


@torch.inference_mode()
def test_public_mutated_metadata():
    args, kwargs = inputs((64, 96))
    fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    kwargs["cu_seqlens"].copy_(
        torch.tensor([0, 65, 160], device="cuda", dtype=torch.int32)
    )
    kwargs["cu_seqlens_cpu"] = [0, 65, 160]
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    for x, y in zip(actual, expected, strict=True):
        _assert_relative(x, y.double())


def test_import_isolation():
    code = "import sys; import flashinfer.gdn_prefill; assert not any(n.startswith('flashinfer.experimental.gdn_sm120_cute') for n in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("mode", ["linear", "beta_logits", "no_cpu_metadata"])
@torch.inference_mode()
def test_public_gate_and_metadata_fallback(mode, monkeypatch):
    from flashinfer.experimental.gdn_sm120_cute import _api

    args, kwargs = inputs()
    if mode == "linear":
        kwargs.update(g=kwargs["g"].exp(), gate_domain="linear")
    elif mode == "beta_logits":
        kwargs["beta_is_logit"] = True
    else:
        kwargs["cu_seqlens_cpu"] = None
    expected = fi.chunk_gated_delta_rule(*args, backend="flashinfer", **kwargs)

    def forbidden(*a, **kw):
        raise AssertionError("unsupported gate/metadata call must fall back")

    monkeypatch.setattr(_api, "chunk_gated_delta_rule", forbidden)
    actual = fi.chunk_gated_delta_rule(*args, backend="sm120_cute", **kwargs)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y)
