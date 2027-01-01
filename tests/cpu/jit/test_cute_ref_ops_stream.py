"""CPU checks for stream ordering in the MoE EP CuTe reference helpers."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_KERNELS = Path(__file__).resolve().parents[3] / "flashinfer/moe_ep/kernels"
_QUANTIZE = ("rcp_approx_ftz_f32", "pack_f32_to_fp4_u8")
_SWAPAB = (*_QUANTIZE, "swiglu_pair_hw_match", "bf16_seq_sum_k", "bf16_all_perm_sums")
_COPIES = {
    "cutedsl_internal/pre_unification/moe_nvfp4_swapab": _SWAPAB,
    "cutedsl_megamoe/pre_unification/moe_nvfp4_swapab": _SWAPAB,
    "flashinfer/sm120_swapab/moe_nvfp4_swapab": _SWAPAB,
    "flashinfer/sm120_nvfp4_split/moe_sm120_nvfp4_split": _QUANTIZE,
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("directory", _COPIES)
def test_host_launches_on_stream(directory):
    # Include the nested @cute.jit hosts generated for the two BF16 reductions.
    tree = ast.parse((_KERNELS / directory / "cute_ref_ops.py").read_text())
    hosts = launches = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            ast.unparse(d) == "cute.jit" for d in node.decorator_list
        ):
            hosts += 1
            assert "stream: cuda.CUstream" in [ast.unparse(a) for a in node.args.args]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch"
        ):
            launches += 1
            assert any(
                kw.arg == "stream" and ast.unparse(kw.value) == "stream"
                for kw in node.keywords
            ), node.lineno
    assert hosts == launches == len(_COPIES[directory])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "directory, name",
    [(directory, name) for directory, names in _COPIES.items() for name in names],
)
def test_cached_helper_follows_current_stream(directory, name, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cutlass.cute")
    cuda = pytest.importorskip("cuda.bindings.driver")
    spec = importlib.util.spec_from_file_location(
        "cute_ref_ops", _KERNELS / directory / "cute_ref_ops.py"
    )
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)

    # Meta tensors exercise the real allocation and shape logic without CUDA.
    x = torch.empty((1, 2, 4), device="meta")
    args = (x, x) if name == "swiglu_pair_hw_match" else (x,)
    active = SimpleNamespace(cuda_stream=17)

    def current_stream(device=None):
        if "cutedsl_internal" in directory or "sm120_nvfp4_split" in directory:
            assert device == x.device
        return active

    compile_mock = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(cuda, "CUstream", lambda handle: ("stream", handle))
    monkeypatch.setattr(ops.cute, "compile", compile_mock)
    monkeypatch.setattr(ops, "_flat_dyn", lambda tensor: tensor)

    helper = getattr(ops, name)
    helper(*args)
    active.cuda_stream = 29
    helper(*args)

    compile_mock.assert_called_once()
    assert compile_mock.call_args.args[-1] == ("stream", 17)
    calls = compile_mock.return_value.call_args_list
    assert [call.args[-1] for call in calls] == [("stream", 17), ("stream", 29)]
