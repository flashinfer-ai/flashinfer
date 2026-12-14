# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Review regressions for exported geometry, alias safety and retained flags."""

import json
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified for B300 SM103 with 148 SMs")


def test_missing_cuda_toolkit_is_actionable(monkeypatch):
    from flashinfer.experimental.qla_ptx import _runtime

    monkeypatch.setattr(_runtime, "CUDA_HOME", None)
    with pytest.raises(RuntimeError, match="CUDA toolkit.*CUDA_HOME"):
        _runtime.Module(next(iter(_runtime.records().values())))


def test_exported_geometries_are_module_specific():
    from flashinfer.experimental.qla_ptx import _runtime

    for key in _runtime.records():
        module, factory, args = json.loads(key.rsplit(":", 1)[0])
        if factory == "modules":
            _runtime.require_geometry(module, args["hq"], args["hv"])
    _runtime.require_geometry("gdn", 8, 24)
    _runtime.require_geometry("gdn_cp", 8, 24)
    for module in ("gdn16", "gdn_cp16"):
        with pytest.raises(NotImplementedError, match="Hq=8, Hv=24"):
            _runtime.require_geometry(module, 8, 24)
    for module in ("gdn", "gdn16", "gdn_cp", "gdn_cp16"):
        with pytest.raises(NotImplementedError, match="Hq=1, Hv=1"):
            _runtime.require_geometry(module, 1, 1)


@pytest.mark.parametrize("tokens", [32768, 262144])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_long_geometry_is_rejected_before_selected_path(monkeypatch, tokens, dtype):
    from flashinfer.experimental.qla_ptx import kernel

    called = []

    def plain(*args, **kwargs):
        called.append(True)
        return "supported"

    plain.__module__ = "flashinfer.experimental.qla_ptx." + (
        "gdn_cp16" if dtype == torch.float16 else "gdn_cp"
    )
    plain.__name__ = "run_plain"
    monkeypatch.setitem(kernel.PATHS, dtype, (None, None, plain))
    q = SimpleNamespace(shape=(1, tokens, 8, 128), dtype=dtype)
    v = SimpleNamespace(shape=(1, tokens, 24, 128), dtype=dtype)
    offsets = SimpleNamespace(numel=lambda: 5)
    if dtype == torch.float16:
        with pytest.raises(NotImplementedError, match="Hq=8, Hv=24"):
            kernel.dispatch(q, q, v, None, None, 1.0, None, offsets)
        assert not called
    else:
        assert kernel.dispatch(q, q, v, None, None, 1.0, None, offsets) == "supported"
        assert called == [True]


def test_alias_checks_cover_partial_ranges_and_empty_tensors():
    from flashinfer.experimental.qla_ptx.api import _reject_overlap

    storage = torch.zeros(64)
    for source, target in (
        (storage[:32], storage[16:48]),
        (storage[::2], storage[62:]),
        (storage, storage),
    ):
        with pytest.raises(ValueError, match="overlap"):
            _reject_overlap((source,), (target, None))
    _reject_overlap((storage[:32],), (storage[32:], None))
    _reject_overlap((storage[:0],), (storage, None))
    _reject_overlap((storage,), (storage[:0], None))
    with pytest.raises(ValueError, match="overlap"):
        _reject_overlap((), (storage[:32], storage[16:]))


@pytest.mark.parametrize("module_name", ["gdn_cp", "gdn_cp16"])
def test_flag_growth_is_geometric_and_capture_safe(monkeypatch, module_name):
    import importlib

    module = importlib.import_module("flashinfer.experimental.qla_ptx." + module_name)
    monkeypatch.setattr(module, "FLAGS", {})
    monkeypatch.setattr(module, "RETIRED", [])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    allocated = []

    def zeros(count, **kwargs):
        buffer = SimpleNamespace(numel=lambda: count)
        allocated.append(buffer)
        return buffer

    monkeypatch.setattr(torch, "zeros", zeros)
    first = module.flag_buffer("test", 65536)
    for count in range(65537, 100000, 24):
        last = module.flag_buffer("test", count)
    assert len(allocated) == 2
    assert last.numel() == 2 * first.numel()
    assert [first] == module.RETIRED
    assert sum(x.numel() for x in module.RETIRED) < last.numel()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert module.flag_buffer("test", last.numel()) is last
    assert module.flag_buffer("test", last.numel() + 1) is None
    assert len(allocated) == 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_default_and_zero_scale_match(gpu, dtype):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q = torch.zeros(64, 4, 128, device="cuda", dtype=dtype)
    q[:, :, 0] = 1
    v = torch.zeros(64, 16, 128, device="cuda", dtype=dtype)
    v[:, :, 0] = 1
    gate = torch.ones(64, 16, device="cuda")
    offsets = torch.tensor([0, 64], device="cuda", dtype=torch.int64)
    options = dict(cu_seqlens=offsets, output_final_state=True, backend="qla_ptx")
    expected = chunk_gated_delta_rule(q, q, v, gate, gate, scale=None, **options)
    actual = chunk_gated_delta_rule(q, q, v, gate, gate, scale=0.0, **options)
    assert expected[0].abs().max() > 0
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["output", "output_state", "both_outputs"])
def test_public_api_rejects_aliases(gpu, target):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q = torch.zeros(256, 2, 128, device="cuda", dtype=torch.float16)
    v = torch.zeros(256, 8, 128, device="cuda", dtype=q.dtype)
    gate = torch.ones(256, 8, device="cuda")
    initial = torch.zeros(1, 8, 128, 128, device="cuda")
    offsets = torch.tensor([0, 256], device="cuda", dtype=torch.int64)
    options = dict(initial_state=initial, cu_seqlens=offsets, backend="qla_ptx")
    if target == "output":
        options["output"] = v
    elif target == "output_state":
        options["output_state"] = initial
    else:
        output = torch.empty_like(v)
        options.update(
            output=output, output_state=output.view(torch.float32).reshape_as(initial)
        )
    with pytest.raises(ValueError, match="overlap"):
        chunk_gated_delta_rule(q, q, v, gate, gate, **options)


@pytest.mark.parametrize("gate_value", [torch.finfo(torch.float32).tiny / 2, 2.0**-149])
def test_subnormal_linear_gates_remain_finite(gpu, gate_value):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    q = torch.zeros(2, 2, 128, device="cuda", dtype=torch.float16)
    q[:, :, 0] = 1
    v = torch.zeros(2, 8, 128, device="cuda", dtype=q.dtype)
    v[0, :, 0] = 1
    gate = torch.full((2, 8), gate_value, device="cuda")
    beta = torch.zeros_like(gate)
    beta[0] = 1
    saved = gate.clone()
    offsets = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
    output, state = chunk_gated_delta_rule(
        q,
        q,
        v,
        gate,
        beta,
        output_final_state=True,
        cu_seqlens=offsets,
        backend="qla_ptx",
    )
    assert torch.isfinite(output).all() and torch.isfinite(state).all()
    assert output[0].abs().max() > 0
    assert output[1].abs().max() < 1e-6 and state.abs().max() < 1e-36
    torch.testing.assert_close(gate, saved, atol=0, rtol=0)


@pytest.mark.parametrize("module_name", ["gdn_cp", "gdn_cp16"])
def test_flag_growth_keeps_captured_address_alive(gpu, monkeypatch, module_name):
    import importlib

    module = importlib.import_module("flashinfer.experimental.qla_ptx." + module_name)
    monkeypatch.setattr(module, "FLAGS", {})
    monkeypatch.setattr(module, "RETIRED", [])
    first = module.flag_buffer(torch.device("cuda"), 65536)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first.view(torch.int32).fill_(7)
    current = module.flag_buffer(torch.device("cuda"), first.numel() + 1)
    assert [first] == module.RETIRED
    assert first.data_ptr() != current.data_ptr()
    first.view(torch.int32).zero_()
    graph.replay()
    assert (first.view(torch.int32) == 7).all()


def test_standalone_regression_prefers_checkout(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).absolute().parents[2]
    shadow = tmp_path / "flashinfer"
    shadow.mkdir()
    (shadow / "__init__.py").write_text(
        "# Copyright 2026 Co-developed by KDA (Kernel Design Agents)\n"
        'raise AssertionError("External wheel imported")\n'
    )
    program = """
import runpy
import sys
from pathlib import Path
import torch
class Finished(Exception):
    pass
root = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
def stop_after_import(device):
    assert Path(sys.modules['flashinfer'].__file__).is_relative_to(root)
    raise Finished
torch.cuda.get_device_properties = stop_after_import
sys.argv = ['benchmark', '--output', sys.argv[3]]
try:
    runpy.run_path(str(root / 'benchmarks/bench_qla_ptx_regression.py'), run_name='__main__')
except Finished:
    pass
else:
    raise AssertionError('Did not reach checkout import')
""".replace(
        " torch_placeholder", "torch.cuda.get_device_properties = stop_after_import"
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            str(root),
            str(tmp_path),
            str(tmp_path / "output.json"),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )


def test_missing_base_flag_is_rejected_before_call():
    from flashinfer.experimental.qla_ptx.kernel import checked_run

    def run(*args, **kwargs):
        raise AssertionError("Unsupported path executed")

    run.__module__ = "flashinfer.experimental.qla_ptx.gdn"
    q = SimpleNamespace(shape=(1, 64, 2, 128), dtype=torch.bfloat16)
    v = SimpleNamespace(shape=(1, 64, 8, 128))
    with pytest.raises(NotImplementedError, match="No exported gdn.modules"):
        checked_run(run, q, q, v)
