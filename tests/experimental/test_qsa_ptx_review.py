# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Review regressions for alignment, benchmark identity and paired timing."""

from contextlib import nullcontext

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).absolute().parents[2]
spec = importlib.util.spec_from_file_location(
    "qsa_review_benchmark", ROOT / "benchmarks/bench_qsa_ptx.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_provenance_identifies_clean_and_dirty_source(monkeypatch, tmp_path):
    root = tmp_path / "checkout"
    package = root / "flashinfer/experimental/qsa_ptx"
    package.mkdir(parents=True)
    header = "# Copyright 2026 Co-developed by KDA (Kernel Design Agents)\n"
    (package / "kernel.py").write_text(header + "value = 1\n")
    (root / "flashinfer/qsa.py").write_text(header)
    (root / "flashinfer/__init__.py").write_text(header)
    script = root / "benchmarks/bench_qsa_ptx.py"
    script.parent.mkdir()
    script.write_text(header)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    git("init", "-q")
    git("add", ".")
    options = ("-c", "user.name=Test Contributor", "-c", "user.email=tests@example.com")
    git(*options, "commit", "-qm", "Initial source")
    revision = git("rev-parse", "HEAD")
    monkeypatch.setattr(bench, "ROOT", root)
    monkeypatch.setattr(bench, "__file__", str(script))
    command = [
        "python",
        "-u",
        "benchmarks/bench_qsa_ptx.py",
        "--output",
        "results.json",
    ]
    monkeypatch.setattr(bench.sys, "orig_argv", command)
    monkeypatch.setattr(
        bench, "accelerator_mode", lambda props: {"compute_mode": "Default"}
    )
    imported = SimpleNamespace(__file__=str(root / "flashinfer/__init__.py"))
    props = SimpleNamespace(major=10, minor=3, multi_processor_count=148)
    clean = bench.provenance(imported, props)
    assert clean["candidate_commit"] == revision and not clean["candidate_dirty"]
    assert (
        clean["command"] == command
        and clean["import_location"] == "flashinfer/__init__.py"
    )
    (package / "kernel.py").write_text(header + "value = 2\n")
    dirty = bench.provenance(imported, props)
    assert dirty["candidate_commit"] == revision and dirty["candidate_dirty"]
    assert dirty["candidate_source_sha256"] != clean["candidate_source_sha256"]
    assert (
        dirty["candidate_files_sha256"]["flashinfer/experimental/qsa_ptx/kernel.py"]
        == hashlib.sha256((package / "kernel.py").read_bytes()).hexdigest()
    )
    git("add", ".")
    git(*options, "commit", "-qm", "Updated source")
    updated = bench.provenance(imported, props)
    assert updated["candidate_commit"] != revision and not updated["candidate_dirty"]
    assert updated["candidate_source_sha256"] == dirty["candidate_source_sha256"]
    with pytest.raises(RuntimeError, match="this checkout"):
        bench.provenance(SimpleNamespace(__file__=str(tmp_path / "wheel.py")), props)


def test_accelerator_mode_records_actual_query_and_unavailability(monkeypatch):
    commands = []

    def query(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="Disabled, Default, 1400, 1500, 1600\n")

    monkeypatch.setattr(
        bench.subprocess,
        "run",
        query,
    )
    mode = bench.accelerator_mode(SimpleNamespace(uuid="test-device"))
    assert commands[0][1] == "--id=GPU-test-device"
    assert mode["mig.mode.current"] == "Disabled" and mode["compute_mode"] == "Default"
    assert mode["power.limit"] == "1400"

    def unavailable(*args, **kwargs):
        raise OSError("Not installed")

    monkeypatch.setattr(bench.subprocess, "run", unavailable)
    assert bench.accelerator_mode(SimpleNamespace(uuid="test-device")) == {
        "status": "unavailable"
    }


def test_benchmark_records_paired_execution_order(monkeypatch, tmp_path):
    import flashinfer

    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setattr(
        torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name="CPU test", uuid="test"),
    )
    monkeypatch.setattr(
        bench,
        "provenance",
        lambda package, props: {
            "candidate_commit": "tested-source",
            "candidate_dirty": False,
        },
    )
    monkeypatch.setattr(bench, "version", lambda name: "13.0.0")
    data = {key: torch.ones(1) for key in ("q", "k", "v")}
    expected = tuple(torch.ones(1) for _ in range(3))
    fixture = SimpleNamespace(
        _inputs=lambda **kwargs: data,
        _indices=lambda data: torch.zeros(1, dtype=torch.int32),
        _reference=lambda data, scale: expected,
    )
    monkeypatch.setattr(bench, "fixtures", lambda: fixture)
    configs = [
        dict(name="bitmap", indexed=False, lengths=(1,), scale=1 / 16, heads=12),
        dict(name="indexed", indexed=True, lengths=(1,), scale=1 / 16, heads=12),
    ]
    monkeypatch.setattr(bench, "cases", lambda: configs)
    calls, executed = [], []

    def forward(*args, backend, **kwargs):
        calls.append("baseline" if backend == "cudnn" else "candidate")
        return expected

    monkeypatch.setattr(flashinfer, "qsa_forward", forward)
    monkeypatch.setattr(flashinfer, "qsa_indexed_forward", forward)

    def measure(function, *, repeat_iters):
        assert repeat_iters == 1
        function()
        label = calls[-1]
        case = len(executed) // 14
        executed.append(label)
        return [float(10 + 10 * case if label == "baseline" else 5)]

    monkeypatch.setattr(bench, "measure", measure)
    output = tmp_path / "results.json"
    monkeypatch.setattr(bench.sys, "argv", ["benchmark", "--output", str(output)])
    assert bench.main() == 0
    report = json.loads(output.read_text())
    assert report["baseline_commit"] == bench.BASELINE_COMMIT
    assert report["candidate_provenance"]["candidate_commit"] == "tested-source"
    assert "flashinfer_commit" not in report
    orders = []
    for index, row in enumerate(report["cases"]):
        order = [
            ["baseline", "candidate"]
            if (index + sample) % 2 == 0
            else ["candidate", "baseline"]
            for sample in range(7)
        ]
        assert row["measurement_order"] == order
        assert len(row["baseline_samples_us"]) == len(row["candidate_samples_us"]) == 7
        orders.extend(label for pair in order for label in pair)
    assert executed == orders
    assert report["passed"] == 2 and report["failed"] == 0
    assert report["geomean_speedup"] == pytest.approx(8**0.5)


def test_indexed_realigns_only_misaligned_views(monkeypatch):
    from flashinfer.experimental.qsa_ptx import sparse_backend, sparse_kernel

    monkeypatch.setattr(sparse_backend, "validate", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    captured = []

    def run(q, k, v, selection, *args):
        captured.append(selection)
        return selection

    monkeypatch.setattr(sparse_kernel, "run", run)
    q = torch.zeros((33, 12, 256), dtype=torch.bfloat16)
    k = v = torch.zeros((33, 1, 256), dtype=torch.bfloat16)
    for offset in (1, 4):
        storage = torch.arange(33 * 4 + offset, dtype=torch.int32)
        indices = storage[offset:].view(33, 4)
        assert indices.is_contiguous()
        result = sparse_backend.indexed(q, k, v, indices, 1 / 16)
        assert result.data_ptr() % 16 == 0
        assert (result is indices) == (offset == 4)
        torch.testing.assert_close(result, indices)
    assert len(captured) == 2


@pytest.fixture
def supported_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")


def single_key(rows, dot):
    data = bench.fixtures()._inputs(lengths=(rows,), heads=12)
    data["q"].zero_()
    data["k"].zero_()
    data["q"][:, :, 0] = 1
    data["k"][:, :, 0] = dot
    data["v"].fill_(1)
    data["lo"].zero_()
    data["hi"].zero_()
    data["sel_blocks"].zero_()
    data["sel_blocks"][:, 0] = 1
    return data


@pytest.mark.parametrize("rows", [17, 33])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("dot", [0.0, 1.0])
@pytest.mark.parametrize("scale", [1 / 16, 0.0, -0.1, 3e38])
def test_finite_scale_and_natural_log_lse(supported_gpu, rows, indexed, dot, scale):
    import flashinfer

    data = single_key(rows, dot)
    if indexed:
        indices = bench.fixtures()._indices(data)
        actual = flashinfer.qsa_indexed_forward(
            data["q"], data["k"], data["v"], indices, scale=scale, backend="qsa_ptx"
        )
    else:
        actual = flashinfer.qsa_forward(**data, scale=scale, backend="qsa_ptx")
    for output in actual[:2]:
        torch.testing.assert_close(
            output, torch.ones_like(output), atol=0.02, rtol=0.02
        )
    torch.testing.assert_close(
        actual[2], torch.full_like(actual[2], dot * scale), atol=0.02, rtol=0.02
    )


@pytest.mark.parametrize("rows", [17, 33])
def test_misaligned_indices_eager_and_graph_replay(supported_gpu, rows):
    import flashinfer

    data = single_key(rows, 0.0)
    storage = torch.full((rows * 4 + 1,), -1, dtype=torch.int32, device="cuda")
    indices = storage[1:].view(rows, 4)
    indices[:, 0] = 0
    assert indices.is_contiguous() and indices.data_ptr() % 16 == 4

    def call():
        return flashinfer.qsa_indexed_forward(
            data["q"], data["k"], data["v"], indices, backend="qsa_ptx"
        )

    for value in call()[:2]:
        torch.testing.assert_close(value, torch.ones_like(value), atol=0.02, rtol=0.02)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = call()
    graph.replay()
    for value in actual[:2]:
        torch.testing.assert_close(value, torch.ones_like(value), atol=0.02, rtol=0.02)
    indices.fill_(-1)
    graph.replay()
    for value in actual[:2]:
        torch.testing.assert_close(value, torch.zeros_like(value), atol=0.0, rtol=0.0)
    assert torch.isneginf(actual[2]).all()
