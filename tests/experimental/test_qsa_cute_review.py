# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Review regressions for alignment, benchmark identity and paired timing."""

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
    "qsa_review_benchmark", ROOT / "benchmarks/bench_qsa_cute.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("dtype", [torch.int32, torch.uint8])
def test_metadata_alignment_and_aligned_offsets(dtype):
    from flashinfer.experimental.qsa_cute.sparse_backend import metadata

    step = 16 // torch.tensor([], dtype=dtype).element_size()
    storage = torch.zeros(64 + step, dtype=dtype)
    good = storage[step : step + 64].view(8, 8)
    bad = storage[1:65].view(8, 8)
    assert good.data_ptr() % 16 == 0 and bad.data_ptr() % 16 != 0
    metadata(good, good.shape, dtype, good.device)
    with pytest.raises(ValueError, match="alignment"):
        metadata(bad, bad.shape, dtype, bad.device)


def test_provenance_identifies_clean_and_dirty_source(monkeypatch, tmp_path):
    root = tmp_path / "checkout"
    package = root / "flashinfer/experimental/qsa_cute"
    package.mkdir(parents=True)
    header = "# Copyright 2026 Co-developed by KDA (Kernel Design Agents)\n"
    (package / "kernel.py").write_text(header + "value = 1\n")
    (root / "flashinfer/qsa.py").write_text(header)
    (root / "flashinfer/__init__.py").write_text(header)
    script = root / "benchmarks/bench_qsa_cute.py"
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
        "benchmarks/bench_qsa_cute.py",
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
        dirty["candidate_files_sha256"]["flashinfer/experimental/qsa_cute/kernel.py"]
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
            "import_location": "flashinfer/__init__.py",
            "candidate_files_sha256": {"flashinfer/qsa.py": "qsa-source-hash"},
        },
    )
    monkeypatch.setattr(bench, "version", lambda name: "13.0.0")
    data = {key: torch.ones(1, 1, 1, dtype=torch.bfloat16) for key in ("q", "k", "v")}
    fixture = SimpleNamespace(
        _inputs=lambda **kwargs: data,
        _indices=lambda data: torch.zeros(1, dtype=torch.int32),
        _allowed=lambda data: torch.ones(1, 1, dtype=torch.bool),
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
        out = data["v"]
        return (
            out,
            None if backend == "cudnn" else out.float(),
            torch.full((1, 1), 1 / 16),
        )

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
    assert report["reference_commit"] == bench.REFERENCE_COMMIT
    assert report["candidate_provenance"]["candidate_commit"] == "tested-source"
    assert report["baseline_provenance"] == {
        "checkout_commit": "tested-source",
        "checkout_dirty": False,
        "import_location": "flashinfer/__init__.py",
        "qsa_source_sha256": "qsa-source-hash",
    }
    assert "baseline_commit" not in report
    assert "flashinfer_commit" not in report
    orders = []
    for index, row in enumerate(report["cases"]):
        assert [error["field"] for error in row["baseline_errors"]] == ["out", "lse"]
        assert [error["field"] for error in row["candidate_errors"]] == [
            "out",
            "out_fp32",
            "lse",
        ]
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


@pytest.mark.parametrize(
    "field",
    [
        "sel_blocks",
        "lo",
        "hi",
        "blk_base",
        "tok_base",
        "block_first",
        "block_last",
        "indices",
    ],
)
def test_public_api_rejects_misaligned_metadata(field):
    import flashinfer

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")
    data = bench.fixtures()._inputs(lengths=(3, 5, 9), heads=12)
    original = bench.fixtures()._indices(data) if field == "indices" else data[field]
    storage = torch.empty(
        original.numel() + 1, device=original.device, dtype=original.dtype
    )
    bad = storage[1:].view_as(original)
    bad.copy_(original)
    assert bad.is_contiguous() and bad.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="alignment"):
        if field == "indices":
            flashinfer.qsa_indexed_forward(
                data["q"], data["k"], data["v"], bad, backend="qsa_cute"
            )
        else:
            data[field] = bad
            flashinfer.qsa_forward(**data, backend="qsa_cute")
