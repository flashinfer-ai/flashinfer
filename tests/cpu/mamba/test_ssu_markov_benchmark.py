# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlashInfer project

import argparse
import ast
import bisect
import hashlib
import importlib
import json
import os
import shutil
from pathlib import Path
import sys
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest


BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"


def benchmark_parts(filename, names, **namespace):
    tree = ast.parse((BENCHMARKS / filename).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), namespace)
    return namespace


@pytest.fixture
def markov(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(BENCHMARKS))
    mixed = ModuleType("bench_ssu_checkpoint_mixed")
    mixed.__dict__.update(
        benchmark_parts(
            "bench_ssu_checkpoint_mixed.py", ("markov_stationary",), np=np, sys=sys
        )
    )
    monkeypatch.setitem(sys.modules, mixed.__name__, mixed)
    return importlib.import_module("ssu_markov")


@pytest.mark.parametrize("draft_length", [0, 1, 3, 7])
@pytest.mark.parametrize("p", [0.0, 0.1, 0.8109348502411851, 0.99, 1.0])
def test_acceptance_fit_roundtrip(markov, draft_length, p):
    mean = sum(p**k for k in range(draft_length + 1))
    fitted, histogram = markov.fit_acceptance(draft_length, mean)
    assert sum(histogram) == pytest.approx(1.0)
    assert sum(a * mass for a, mass in enumerate(histogram, 1)) == pytest.approx(mean)
    if draft_length:
        assert fitted == pytest.approx(p, abs=1e-12)
        assert histogram[-1] == pytest.approx(p**draft_length)


@pytest.mark.parametrize(
    "draft,mean", [(-1, 1), (0, 2), (7, 0.9), (7, 8.1), (7, float("nan"))]
)
def test_acceptance_fit_invalid(markov, draft, mean):
    with pytest.raises(ValueError):
        markov.fit_acceptance(draft, mean)


def test_acceptance_csv_counts(markov, tmp_path):
    csv = tmp_path / "histogram.csv"
    csv.write_text("accepted_tokens,probability\n1,1\n2,2\n3,1\n")
    assert markov.load_acceptance_csv(csv) == (0.25, 0.5, 0.25)


def test_stationary_metadata_law(markov):
    _, acceptance = markov.fit_acceptance(7, 4.3)
    law = markov.stationary_workload(acceptance)
    assert sum(mass for _, _, mass in law.joint) == pytest.approx(1.0)
    assert law.balance_residual < 1e-12
    assert law.flush_share == pytest.approx(0.37043333661416344)
    assert law.draws(1, 64, 7601) == law.draws(1, 64, 7601)
    assert len({row[0].history for row in law.draws(1, 64, 7601)}) > 1


def test_iqm_uses_whole_pass_means(markov):
    pairs = [
        dict(round=i, us_saved=d, fractional_improvement=d / 200)
        for i, d in enumerate([1, 2, 3, 100])
    ]
    result = markov.paired_pass_iqm(pairs)
    assert result["iqm_us_saved"] == 2.5
    assert result["paired_pass_count"] == 4


def test_course_means_are_averaged_before_trimming(markov):
    benchmark = importlib.import_module("bench_checkpointing_ssu_markov")
    courses = [dict(A0=a, A1=a, B0=10.0, B1=10.0) for a in (10.0, 10.0, 10.0, 110.0)]
    result = benchmark.summarize([courses] * 4)
    assert result["effects"]["AB"]["iqm_us_saved"] == 25.0


@pytest.mark.parametrize("sr_rng", ["philox", "shared_seed"])
@pytest.mark.parametrize("supports_shared_seed", [False, True])
def test_reference_lock_matches_generation_policy(
    markov, monkeypatch, tmp_path, sr_rng, supports_shared_seed
):
    benchmark = importlib.import_module("bench_checkpointing_ssu_markov")
    uri_calls, generation_calls = [], []

    def uri(*values, sr_rng="philox"):
        uri_calls.append((values, sr_rng))
        return f"reference_{sr_rng}"

    def generate(*values, sr_rng="philox"):
        generation_calls.append((values, sr_rng))
        return SimpleNamespace(name=f"reference_{sr_rng}")

    def legacy_uri(*values):
        return uri(*values)

    def legacy_generate(*values):
        return generate(*values)

    for name in ("flashinfer", "flashinfer.jit", "flashinfer.jit.mamba"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    module = ModuleType("flashinfer.jit.mamba.checkpointing_ssu")
    module.get_checkpointing_ssu_uri = uri if supports_shared_seed else legacy_uri
    module.gen_checkpointing_ssu_module = (
        generate if supports_shared_seed else legacy_generate
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    core = ModuleType("flashinfer.jit.core")
    core.get_tmpdir = lambda: tmp_path
    monkeypatch.setitem(sys.modules, core.__name__, core)
    monkeypatch.setattr(
        benchmark,
        "torch",
        SimpleNamespace(float16="f16", bfloat16="bf16", float32="f32", int32="i32"),
        raising=False,
    )
    args = SimpleNamespace(
        state_dtype="fp16",
        dt_dtype="float32",
        weight_dtype="bfloat16",
        tokens=8,
        philox_rounds=5,
        sr_rng=sr_rng,
    )
    if sr_rng == "shared_seed" and not supports_shared_seed:
        for call in (benchmark.module_lock_path, benchmark.module_spec):
            with pytest.raises(ValueError, match="does not support"):
                call(args)
        assert not uri_calls and not generation_calls
    else:
        lock_path = benchmark.module_lock_path(args)
        assert not generation_calls
        spec = benchmark.module_spec(args)
        assert lock_path == tmp_path / f"{spec.name}.lock"
        assert uri_calls == generation_calls


def test_reference_library_snapshot_stays_bound_to_record(
    markov, monkeypatch, tmp_path
):
    from filelock import FileLock

    benchmark = importlib.import_module("bench_checkpointing_ssu_markov")
    cached = tmp_path / "cache.so"
    lock = FileLock(tmp_path / "build.lock", thread_local=False)

    class Spec:
        name = "reference"

        def build(self, *, need_lock):
            assert lock.is_locked and not need_lock
            cached.write_bytes(b"reference binary")

    def generate(args):
        # module_spec() writes the generated sources; it must run under the lock.
        assert lock.is_locked
        return Spec()

    def record(spec, checkout):
        assert lock.is_locked
        return {"library": str(cached), "sha256": benchmark.sha(cached)}

    copyfile = shutil.copyfile

    def copy_locked(source, destination):
        assert lock.is_locked
        return copyfile(source, destination)

    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr("filelock.FileLock", lambda *args, **kwargs: lock)
    monkeypatch.setattr(benchmark, "module_lock_path", lambda args: lock.lock_file)
    monkeypatch.setattr(benchmark, "module_spec", generate)
    monkeypatch.setattr(benchmark, "module_record", record)
    monkeypatch.setattr(shutil, "copyfile", copy_locked)
    metadata = tmp_path / "reference_module.json"
    args = SimpleNamespace(checkout=tmp_path, module_record=metadata)
    benchmark.build_module(args)
    cached.write_bytes(b"another build")
    result = json.loads(metadata.read_text())
    assert Path(result["library"]).read_bytes() == b"reference binary"
    assert result["sha256"] == benchmark.sha(result["library"])
    assert not lock.is_locked
    # Sequential reuse of the same workspace still works.
    benchmark.build_module(args)
    assert not lock.is_locked


@pytest.mark.parametrize("artifact", ["json", "data"])
def test_existing_output_artifacts_are_preserved(
    markov, monkeypatch, tmp_path, artifact
):
    benchmark = importlib.import_module("bench_checkpointing_ssu_markov")
    output = tmp_path / "result.json"
    occupied = output.with_suffix("." + artifact)
    if artifact == "data":
        occupied.mkdir()
    sentinel = occupied / "samples" if artifact == "data" else occupied
    sentinel.write_text("retained samples")
    monkeypatch.setattr(
        sys, "argv", ["bench", "--state-dtype", "fp16", "--output", str(output)]
    )
    with pytest.raises(RuntimeError, match="Choose a fresh --output") as error:
        benchmark.main()
    assert str(occupied) in str(error.value)
    assert sentinel.read_text() == "retained samples"


@pytest.fixture
def mixed_main(monkeypatch, tmp_path):
    calls = []
    namespace = benchmark_parts(
        "bench_ssu_checkpoint_mixed.py",
        ("main",),
        argparse=argparse,
        Path=Path,
        sys=sys,
        hashlib=hashlib,
        CSV_DIR=tmp_path,
        IMG_DIR=tmp_path,
        bench_ssu=SimpleNamespace(
            NHEADS=128, TP_SIZE=1, HEAD_DIM=64, D_STATE=128, NGROUPS=8
        ),
        read_csv=lambda path: ["existing row"],
        plot_results=lambda rows, path: calls.append(path),
        write_csv=lambda rows, path: None,
        run_in_process_bench=lambda **kwargs: (
            [dict(kernel="test", batch=1, sample_idx=0)],
            {},
        ),
    )

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["bench", *map(str, args)])
        namespace["main"]()
        return calls[-1]

    return run


def test_plot_only_ignores_acceptance_arguments(markov, mixed_main, tmp_path):
    csv = tmp_path / "existing.csv"
    assert mixed_main("--plot-only", csv, "--T", 4) == csv.with_suffix(".png")


def test_default_outputs_distinguish_acceptance_models(markov, mixed_main, tmp_path):
    paths = [mixed_main(), mixed_main("--mean-acceptance", 3), mixed_main("--T", 7)]
    csv = tmp_path / "measured.csv"
    csv.write_text("accepted_tokens,count\n1,10\n")
    paths.append(mixed_main("--al-csv", csv))
    csv.write_text("accepted_tokens,count\n1,20\n")
    paths.append(mixed_main("--al-csv", csv))
    assert len(set(paths)) == len(paths)
    assert (
        mixed_main("--output-prefix", "chosen", "--mean-acceptance", 3).name
        == "chosen.png"
    )


@pytest.mark.parametrize("timestamps", [(1000, 3000), (0, 0), (3000, 1000)])
def test_cupti_validates_timestamps_and_cleans_up(monkeypatch, timestamps):
    active, events, callback = set(), [], []
    kinds = SimpleNamespace(
        RUNTIME=1, CONCURRENT_KERNEL=2, DRIVER=3, MEMCPY=4, MEMSET=5
    )

    def flush(_):
        callback[-1](
            [
                SimpleNamespace(kind=1, start=100, end=200, correlation_id=1),
                SimpleNamespace(
                    kind=2,
                    start=timestamps[0],
                    end=timestamps[1],
                    correlation_id=1,
                    name="checkpointing_ssu",
                    stream_id=0,
                ),
            ]
        )
        events.append("flush")

    clock = iter([50, 4000])
    cupti = SimpleNamespace(
        ActivityKind=kinds,
        activity_enable=active.add,
        activity_disable=active.remove,
        activity_register_callbacks=lambda requested, completed: callback.append(
            completed
        ),
        activity_flush_all=flush,
        get_timestamp=lambda: next(clock),
    )
    monkeypatch.setitem(sys.modules, "cupti", SimpleNamespace(cupti=cupti))
    nvtx = SimpleNamespace(
        range_push=lambda tag: events.append("push"),
        range_pop=lambda: events.append("pop"),
    )
    namespace = benchmark_parts(
        "bench_checkpointing_ssu.py",
        ("_time_kernel_cupti",),
        torch=SimpleNamespace(
            cuda=SimpleNamespace(synchronize=lambda: None, nvtx=nvtx)
        ),
        partial=partial,
        bisect=bisect,
        os=os,
        sys=sys,
    )
    run = namespace["_time_kernel_cupti"]
    args = SimpleNamespace(warmup=0, iters=1)
    kwargs = dict(
        graph=SimpleNamespace(replay=lambda: None),
        prepare_sample=lambda i: None,
        return_samples=True,
    )
    if timestamps[0] <= 0 or timestamps[1] <= timestamps[0]:
        with pytest.raises(ValueError, match="CUPTI timestamps"):
            run(args, None, None, "test", **kwargs)
    else:
        assert run(args, None, None, "test", **kwargs) == [2.0]
    assert not active and events == ["push", "pop", "flush"]

    events.clear()

    def fail(index):
        raise RuntimeError("preparation failed")

    with pytest.raises(RuntimeError, match="preparation failed"):
        run(args, None, None, "test", **{**kwargs, "prepare_sample": fail})
    assert not active and events == ["push", "pop", "flush"]
