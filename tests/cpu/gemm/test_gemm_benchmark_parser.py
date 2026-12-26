# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlashInfer project

import importlib
import shlex
from pathlib import Path

import pytest
import torch

import flashinfer
from flashinfer.autotuner import AutoTuner

_BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"


def _entry(monkeypatch):
    monkeypatch.syspath_prepend(str(_BENCHMARKS))
    return importlib.import_module("flashinfer_benchmark")


def _gemm_routines():
    import sys

    sys.path.insert(0, str(_BENCHMARKS))
    try:
        from routines.flashinfer_benchmark_utils import benchmark_apis
    finally:
        sys.path.remove(str(_BENCHMARKS))
    return benchmark_apis["gemm"]


def _sample_gemm_lines():
    routines = set(_gemm_routines())
    lines = []
    for line in (
        (_BENCHMARKS / "samples" / "sample_testlist.txt").read_text().split("\n")
    ):
        tokens = shlex.split(line, comments=True)
        if "--routine" in tokens and tokens[tokens.index("--routine") + 1] in routines:
            lines.append(tokens)
    return lines


def test_sample_gemm_lines_parse(monkeypatch):
    entry = _entry(monkeypatch)
    lines = _sample_gemm_lines()
    assert lines
    for tokens in lines:
        assert entry.parse_args(list(tokens)).routine in _gemm_routines()


@pytest.mark.parametrize("routine", _gemm_routines())
def test_gemm_help_formats(routine, monkeypatch, capsys):
    # argparse %-formats help strings: a bare "%" raises here (and, on
    # Python 3.14+, already in add_argument).
    entry = _entry(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        entry.parse_args(["--routine", routine, "--help"])
    assert exc.value.code == 0
    assert "--routine" in capsys.readouterr().out


def test_probe_reraises_benchmark_bugs_only(monkeypatch):
    _entry(monkeypatch)
    gemm = importlib.import_module("routines.gemm")

    # A NameError whose innermost frame is under benchmarks/ fails the line.
    ns = {}
    fake = str(_BENCHMARKS / "routines" / "fake_closure.py")
    exec(compile("def bad():\n    return undefined_name\n", fake, "exec"), ns)
    with pytest.raises(NameError):
        gemm._drop_failing_backends(["x"], lambda backend: ns["bad"]())

    # The same error types raised outside benchmarks/ only drop the backend.
    def rejects(backend):
        raise TypeError("unsupported configuration")

    assert gemm._drop_failing_backends(["x"], rejects) == []


@pytest.mark.parametrize("batch_dependent", [False, True])
def test_mm_tf32_batch_invariant_backend(batch_dependent, monkeypatch):
    # --autotune times the batch_invariant backend as it is: no warmup in tuning mode and no "_autotune" suffix.
    # --refcheck compares its rows bit for bit: a last bit that moves with the batch fails, which a cosine check misses.
    torch.manual_seed(0)
    entry = _entry(monkeypatch)
    gemm = importlib.import_module("routines.gemm")
    m, tuned = 8, set()

    def mm_tf32(a, b, pdl=False, backend="auto", batch_invariant=False):
        if AutoTuner.get().is_tuning_mode:
            tuned.add("batch_invariant" if batch_invariant else backend)
        out = (a.double() @ b.double()).float()
        if batch_invariant and batch_dependent and a.shape[0] < m:
            out = torch.nextafter(out, torch.full_like(out, torch.inf))
        return out

    monkeypatch.setattr(flashinfer, "mm_tf32", mm_tf32)
    monkeypatch.setattr(gemm, "get_device", lambda _args: torch.device("cpu"))
    monkeypatch.setattr(
        gemm,
        "filter_backends_by_compute_capability",
        lambda backends, _routine, _device: list(backends),
    )
    monkeypatch.setattr(gemm, "bench_gpu_time", lambda **_kwargs: [0.1])
    line = f"--routine mm_tf32 --backends batch_invariant cublas --m {m} --n 16 --k 32"
    args = entry.parse_args(
        [*line.split(), "--autotune", "--refcheck", "--output_path", "unused.csv"]
    )
    if batch_dependent:
        with pytest.raises(AssertionError, match="batch-invariance check"):
            gemm.testMmTf32(args)
        return
    results = gemm.testMmTf32(args)
    assert [r["backend"] for r in results] == ["batch_invariant", "cublas_autotune"]
    assert tuned == {"cublas"}
