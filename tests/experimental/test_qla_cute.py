# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Validate the integrated prefill backend against the independent reference."""

import importlib.util
import json
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).absolute().parents[2]
NAME = "qla_cute"
spec = importlib.util.spec_from_file_location(
    "official_backend_benchmark", ROOT / "benchmarks/bench_qla_cute.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("heads", [0, 3, 6])
@pytest.mark.parametrize("seq", [5, 6, 12])
def test_official_configuration(heads, seq):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    torch.manual_seed(42)
    official = bench.load(bench.SOURCE, "official_gdn_shapes")
    hq, hv, d, _label = official.HEAD_CONFIGS[heads]
    ends, _label = official.SEQ_CONFIGS[seq]
    q, k, v, g, beta, state, cu, maximum = bench.make_inputs(ends, hq, hv, d)
    actual, final = chunk_gated_delta_rule(
        q, k, v, g, beta, None, state, True, cu, False, backend=NAME, max_seqlen=maximum
    )
    reference = bench.load(bench.REFERENCE, "independent_gdn_reference")
    lengths = [b - a for a, b in zip((0, *ends[:-1]), ends, strict=True)]
    expected, expected_state = reference.blockwise_delta_rule(
        q.float(),
        k.float(),
        v.float(),
        lengths,
        alpha=g,
        beta=beta,
        initial_state=state.transpose(-1, -2).contiguous(),
        scale_factor=d**-0.5,
    )
    assert torch.isfinite(actual).all() and torch.isfinite(final).all()
    assert bench.rel_l2(actual, expected) <= 0.005
    assert bench.rel_l2(final, expected_state.transpose(-1, -2)) <= 0.005


def test_cpu_rejected_before_kernel_loading():
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q = torch.zeros(16, 2, 128, dtype=torch.float16)
    v = torch.zeros(16, 8, 128, dtype=torch.float16)
    gate = torch.ones(16, 8)
    state = torch.zeros(1, 8, 128, 128)
    with pytest.raises(ValueError, match="CUDA"):
        chunk_gated_delta_rule(
            q,
            q,
            v,
            gate,
            gate,
            initial_state=state,
            cu_seqlens=torch.tensor([0, 16]),
            backend=NAME,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [2048, 8192])
def test_graph_replay_and_output_buffers(dtype, tokens):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    torch.manual_seed(47)
    q = torch.randn(tokens, 2, 128, device="cuda", dtype=dtype) / 12
    k = torch.nn.functional.normalize(torch.randn_like(q).float(), dim=-1).to(dtype)
    v = torch.randn(tokens, 8, 128, device="cuda", dtype=dtype)
    gate = torch.full((tokens, 8), 0.95, device="cuda")
    beta = torch.rand_like(gate)
    initial = torch.randn(1, 8, 128, 128, device="cuda") * 0.01
    saved = initial.clone()
    cu = torch.tensor([0, tokens], dtype=torch.int64, device="cuda")
    out, state = torch.empty_like(v), torch.empty_like(initial)

    def run():
        return chunk_gated_delta_rule(
            q,
            k,
            v,
            gate,
            beta,
            initial_state=initial,
            output_final_state=False,
            cu_seqlens=cu,
            max_seqlen=tokens,
            output=out,
            output_state=state,
            backend=NAME,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert run().data_ptr() == out.data_ptr()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    q.mul_(0.5)
    graph.replay()
    expected, expected_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        gate,
        beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=cu,
        max_seqlen=tokens,
        backend="flashinfer",
    )
    assert captured.data_ptr() == out.data_ptr()
    graph_out, graph_state = out.clone(), state.clone()
    run()
    torch.testing.assert_close(out, graph_out, atol=0, rtol=0)
    torch.testing.assert_close(state, graph_state, atol=0, rtol=0)
    reference = bench.load(bench.REFERENCE, "graph_gdn_reference")
    ref_out, ref_state = reference.blockwise_delta_rule(
        q.float(),
        k.float(),
        v.float(),
        [tokens],
        alpha=gate,
        beta=beta,
        initial_state=initial.transpose(-1, -2).contiguous(),
        scale_factor=128**-0.5,
    )
    for observed in (out, expected):
        assert bench.rel_l2(observed, ref_out) <= 0.005
    for observed in (state, expected_state):
        assert bench.rel_l2(observed, ref_state.transpose(-1, -2)) <= 0.005
    torch.testing.assert_close(initial, saved, atol=0, rtol=0)


@pytest.mark.parametrize("baseline_value", [2.0, float("nan")])
@pytest.mark.parametrize("candidate_value", [1.0, 2.0, float("nan")])
def test_benchmark_candidate_qualification(
    monkeypatch, tmp_path, baseline_value, candidate_value
):
    from flashinfer import gdn_prefill

    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setattr(
        torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False)
    )
    official = SimpleNamespace(
        HEAD_CONFIGS=[(1, 1, 2, "test")],
        SEQ_CONFIGS=[((2,), "first"), ((3,), "second")],
    )
    reference = SimpleNamespace(
        blockwise_delta_rule=lambda q, k, v, lengths, **kwargs: (
            torch.ones_like(v),
            torch.ones_like(kwargs["initial_state"]),
        )
    )
    monkeypatch.setattr(
        bench,
        "load",
        lambda path, name: official if path == bench.SOURCE else reference,
    )

    def inputs(endpoints, hq, hv, d):
        tokens = endpoints[-1]
        q = torch.ones(tokens, hq, d, dtype=torch.float16)
        v = torch.ones(tokens, hv, d, dtype=torch.float16)
        gate = torch.ones(tokens, hv)
        state = torch.ones(1, hv, d, d)
        return (
            q,
            q.clone(),
            v,
            gate,
            gate.clone(),
            state,
            torch.tensor([0, tokens]),
            tokens,
        )

    def kernel(q, k, v, g, beta, scale, state, *args, backend, **kwargs):
        value = (
            baseline_value
            if backend == "flashinfer"
            else (1.0 if q.shape[0] == 2 else candidate_value)
        )
        return torch.full_like(v, value), torch.full_like(state, value)

    monkeypatch.setattr(bench, "make_inputs", inputs)
    monkeypatch.setattr(gdn_prefill, "chunk_gated_delta_rule", kernel)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "CPU benchmark test")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    timings = iter(
        value
        for baseline_us in (10.0, 20.0)
        for sample in range(7)
        for value in (
            (baseline_us, 5.0)
            if (int(baseline_us / 10) - 1 + sample) % 2 == 0
            else (5.0, baseline_us)
        )
    )

    def timing(*args, **kwargs):
        assert kwargs["repeat_iters"] == 1
        us = next(timings)
        return us, [us], 1

    monkeypatch.setattr(bench, "bench", timing)
    git_output = {
        ("git", "rev-parse", "HEAD"): "test-revision\n",
        (
            "git",
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "flashinfer",
            "benchmarks/bench_qla_cute.py",
        ): "",
    }
    monkeypatch.setattr(
        bench,
        "subprocess",
        SimpleNamespace(
            check_output=lambda command, **kwargs: git_output[tuple(command)]
        ),
    )
    output = tmp_path / "results.json"
    monkeypatch.setattr(
        bench.sys, "argv", ["bench_qla_cute.py", "--output", str(output)]
    )
    passed = candidate_value == 1.0
    assert bench.main() == (0 if passed else 1)
    report = json.loads(output.read_text())
    assert report["measured_commit"] == "test-revision"
    assert report["measured_source_dirty"] is False
    first, second = report["cases"]
    for index, row in enumerate(report["cases"]):
        assert row["measurement_order"] == [
            ["baseline", "candidate"]
            if (index + sample) % 2 == 0
            else ["candidate", "baseline"]
            for sample in range(7)
        ]
        assert len(row["candidate_samples_us"]) == len(row["baseline_samples_us"]) == 7
    assert first["status"] == "passed" and first["speedup"] == 2.0
    assert all(
        "baseline_relative_l2" in row and "baseline_finite" in row
        for row in (first, second)
    )
    assert first["baseline_finite"] == (baseline_value == 2.0)
    if first["baseline_finite"]:
        assert first["baseline_relative_l2"] == [1.0, 1.0]
    else:
        assert torch.isnan(torch.tensor(first["baseline_relative_l2"])).all()
    assert report["passed"] == (2 if passed else 1)
    assert report["failed"] == (0 if passed else 1)
    assert report["geomean_speedup"] == pytest.approx(8**0.5 if passed else 2.0)
    assert second["status"] == ("passed" if passed else "failed")
    if not passed:
        assert "candidate" in second["error"] and "baseline" not in second["error"]
        assert f"candidate finite={second['candidate_finite']}" in second["error"]
        assert str(second["candidate_relative_l2"]) in second["error"]


def test_regression_benchmark_pairs_samples(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "paired_regression_benchmark", ROOT / "benchmarks/bench_qla_cute_regression.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "WORKLOADS", [{"name": "sample"}])
    monkeypatch.setattr(runner, "inputs", lambda spec: ())
    baseline, candidate = (lambda: None), (lambda: None)
    monkeypatch.setattr(runner, "calls", lambda data, spec: (baseline, candidate))
    monkeypatch.setattr(runner, "reference", lambda data, spec: ())
    monkeypatch.setattr(runner, "errors", lambda actual, expected: [0.0])
    monkeypatch.setattr(runner, "version", lambda name: "13.0.0")
    monkeypatch.setattr(
        torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False)
    )
    props = SimpleNamespace(name="CPU test", multi_processor_count=148)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    executed = []

    def measure(fn, *, repeat_iters):
        assert repeat_iters == 1
        label = "baseline" if fn is baseline else "candidate"
        executed.append(label)
        return [float(10 if fn is baseline else 5)]

    monkeypatch.setattr(runner, "measure", measure)
    output = tmp_path / "regression.json"
    monkeypatch.setattr(runner.sys, "argv", ["benchmark", "--output", str(output)])
    assert runner.main() == 0
    row = json.loads(output.read_text())["cases"][0]
    order = [
        ["baseline", "candidate"] if sample % 2 == 0 else ["candidate", "baseline"]
        for sample in range(7)
    ]
    assert row["measurement_order"] == order
    assert executed == [label for pair in order for label in pair]
    assert row["baseline_samples_us"] == [10.0] * 7
    assert row["candidate_samples_us"] == [5.0] * 7
    assert row["speedup"] == 2.0
