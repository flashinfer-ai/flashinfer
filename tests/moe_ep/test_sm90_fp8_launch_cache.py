"""SM90 FP8 MegaMoE launch cache: executor args follow the cached launch kwargs.

CPU-only: the compiled kernel, input validation and kwargs construction are
stubbed, so the test checks only the frontend's cache bookkeeping.
"""

from __future__ import annotations

import types

import pytest

hopper_fp8 = pytest.importorskip(
    "flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_fp8"
)
comm = pytest.importorskip("flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm")


class _FakeCompiled:
    def __init__(self) -> None:
        self.launched: list[str] = []

    def generate_execution_args(self, **kwargs):
        return (kwargs["name"],), object()

    def run_compiled_program(self, exe_args) -> None:
        self.launched.append(exe_args[0])


def _frontend(monkeypatch):
    frontend = hopper_fp8.MegaMoEHopperFp8Frontend.__new__(
        hopper_fp8.MegaMoEHopperFp8Frontend
    )
    compiled = _FakeCompiled()
    mega = comm._CompiledMega.__new__(comm._CompiledMega)
    mega.compiled = compiled
    mega.launch_key = mega.launch_kwargs = mega.launch_output = None
    mega.launch_exe = None
    frontend._mega = mega
    cls = hopper_fp8.MegaMoEHopperFp8Frontend
    monkeypatch.setattr(
        cls,
        "config",
        property(lambda self: types.SimpleNamespace(in_kernel_fc2_reduce=False)),
    )
    monkeypatch.setattr(cls, "_resolve_num_tokens", lambda self, inputs, n: 8)
    monkeypatch.setattr(
        cls, "_launch_cache_key", staticmethod(lambda inputs, n: (inputs.name, n))
    )
    monkeypatch.setattr(
        cls, "_prepare_launch_inputs", lambda self, inputs, num_tokens=None: inputs
    )
    monkeypatch.setattr(cls, "_ensure_mega_compiled", lambda self, inputs: mega)
    monkeypatch.setattr(
        cls,
        "_build_mega_runtime_kwargs",
        lambda self, inputs, mega: {"name": inputs.name},
    )
    return frontend, compiled


def _inputs(name: str):
    return types.SimpleNamespace(name=name, output_activation=f"out_{name}")


def test_prepare_launch_after_run_launches_new_args(monkeypatch):
    frontend, compiled = _frontend(monkeypatch)
    a, b = _inputs("A"), _inputs("B")

    assert frontend.run(a, sync=False) == "out_A"
    frontend.prepare_launch(b)
    assert frontend.run(b, sync=False) == "out_B"
    frontend.warmup(a)
    assert frontend.run(a, sync=False) == "out_A"

    assert compiled.launched == ["A", "B", "A"]


def test_steady_state_reuses_executor_args(monkeypatch):
    frontend, compiled = _frontend(monkeypatch)
    a = _inputs("A")

    frontend.prepare_launch(a)
    frontend.run(a, sync=False)
    exe = frontend._mega.launch_exe
    frontend.prepare_launch(a)
    frontend.run(a, sync=False)

    assert frontend._mega.launch_exe is exe
    assert compiled.launched == ["A", "A"]
