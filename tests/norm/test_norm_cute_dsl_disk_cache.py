"""The CuTe-DSL norm kernels go through the CuTe-DSL disk cache."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("cutlass.cute")

from flashinfer.jit import cute_dsl_core  # noqa: E402
from flashinfer.norm import utils as norm_utils  # noqa: E402


def _use_tmp_jit_dir(monkeypatch, tmp_path):
    """Point the CuTe-DSL disk cache and its locks at ``tmp_path``."""
    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    # JitSpecCuteDsl names the module after the arch; keep these tests GPU-free.
    monkeypatch.setattr(cute_dsl_core, "_get_compile_arch", lambda: "sm100a")


@pytest.fixture(autouse=True)
def _fixed_device_limits(monkeypatch):
    """In-process tests run GPU-free; give the key a fixed device."""
    monkeypatch.setattr(norm_utils, "norm_device_limits", lambda: (101376, 16))


def test_key_parts_are_exact():
    """Booleans, floats and strings each get a distinct, exact spelling."""
    assert norm_utils._norm_key_part(True) == "1"
    assert norm_utils._norm_key_part(False) == "0"
    assert norm_utils._norm_key_part("bfloat16") == "bfloat16"
    assert norm_utils._norm_key_part(1.0) != norm_utils._norm_key_part(1.0000001)
    assert norm_utils._norm_key_part(0.0) != norm_utils._norm_key_part(-0.0)


def test_kernel_name_covers_every_config_value(monkeypatch):
    """Configurations that differ in any value get different kernel names."""
    names = []
    monkeypatch.setattr(
        cute_dsl_core,
        "build_and_load_cute_dsl_kernel",
        lambda module, name, fn, extra_key_files: names.append((module, name)),
    )
    base = dict(kind="rmsnorm", dtype="bfloat16", h=4096, wb=0.0, pdl=False)
    variants = [
        base,
        {**base, "kind": "qk_rmsnorm"},
        {**base, "dtype": "float16"},
        {**base, "h": 2048},
        {**base, "wb": 1.0},
        {**base, "pdl": True},
    ]
    for config in variants:
        norm_utils.build_and_load_norm_kernel(
            "cute_rmsnorm", lambda: None, (__file__,), **config
        )
    norm_utils.build_and_load_norm_kernel(
        "cute_rmsnorm", lambda: None, (__file__,), **base
    )
    assert len(set(names)) == len(variants)
    assert names[-1] == names[0]


def test_kernel_name_covers_device_limits(monkeypatch):
    """GPUs with a different shared-memory or cluster limit get different kernels."""
    names = []
    monkeypatch.setattr(
        cute_dsl_core,
        "build_and_load_cute_dsl_kernel",
        lambda module, name, fn, extra_key_files: names.append(name),
    )
    for limits in ((101376, 16), (101376, 8), (232448, 16)):
        monkeypatch.setattr(norm_utils, "norm_device_limits", lambda: limits)
        norm_utils.build_and_load_norm_kernel(
            "cute_rmsnorm", lambda: None, (__file__,), kind="rmsnorm", h=4096
        )
    assert len(set(names)) == 3
    assert names[0].endswith("smem101376_maxc16")


def test_key_files_include_shared_helpers(monkeypatch):
    """Edits to the shared norm or CuTe helper sources invalidate every norm kernel."""
    from flashinfer.cute_dsl import utils as cute_dsl_utils

    seen = []
    monkeypatch.setattr(
        cute_dsl_core,
        "build_and_load_cute_dsl_kernel",
        lambda module, name, fn, extra_key_files: seen.append(extra_key_files),
    )
    norm_utils.build_and_load_norm_kernel(
        "cute_rmsnorm", lambda: None, (__file__,), kind="rmsnorm"
    )
    (key_files,) = seen
    assert __file__ in key_files
    assert norm_utils.__file__ in key_files
    assert cute_dsl_utils.__file__ in key_files


def test_disabled_disk_cache_compiles_without_artifacts(monkeypatch, tmp_path):
    """FLASHINFER_CUTE_DSL_DISABLE_CACHE=1 compiles but writes nothing."""
    _use_tmp_jit_dir(monkeypatch, tmp_path)
    monkeypatch.setenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "1")
    compiled = norm_utils.build_and_load_norm_kernel(
        "cute_rmsnorm", lambda: "compiled", (__file__,), kind="rmsnorm", h=128
    )
    assert compiled == "compiled"
    assert not any(tmp_path.rglob("*.o"))


def test_unwritable_cache_dir_compiles_in_process(monkeypatch, tmp_path):
    """A JIT dir where the cache cannot create its lock files still compiles."""
    _use_tmp_jit_dir(monkeypatch, tmp_path)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)

    def unwritable():
        raise PermissionError(13, "Permission denied", str(tmp_path / "tmp"))

    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", unwritable)
    compiled = norm_utils.build_and_load_norm_kernel(
        "cute_rmsnorm", lambda: "compiled", (__file__,), kind="rmsnorm", h=256
    )
    assert compiled == "compiled"


def test_compile_os_error_propagates(monkeypatch, tmp_path):
    """An OSError raised by the compiler itself is not retried or swallowed."""
    _use_tmp_jit_dir(monkeypatch, tmp_path)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    calls = []

    def failing_compile():
        calls.append(1)
        raise OSError("compiler failed")

    with pytest.raises(OSError, match="compiler failed"):
        norm_utils.build_and_load_norm_kernel(
            "cute_rmsnorm", failing_compile, (__file__,), kind="rmsnorm", h=512
        )
    assert len(calls) == 1


_NORM_SCRIPT = textwrap.dedent(
    """
    import sys, torch
    if sys.argv[2] == "forbid_compile":
        import cutlass.cute as cute

        def _no_compile(*a, **k):
            raise AssertionError("kernel was recompiled")

        cute.compile = _no_compile
    from flashinfer.norm.kernels.fused_add_rmsnorm import (
        fused_add_rmsnorm_cute,
        fused_add_rmsnorm_quant_cute,
    )
    from flashinfer.norm.kernels.layernorm import layernorm_cute, layernorm_quant_cute
    from flashinfer.norm.kernels.rmsnorm import (
        qk_rmsnorm_cute,
        rmsnorm_cute,
        rmsnorm_quant_cute,
    )

    torch.manual_seed(0)
    m, h, fp8 = 37, 1024, torch.float8_e4m3fn
    out = {}
    with torch.device("cuda"):
        x = torch.randn(m, h, dtype=torch.bfloat16)
        w = torch.randn(h, dtype=torch.bfloat16)
        r = torch.randn(m, h, dtype=torch.bfloat16)
        scale = torch.tensor([0.5], dtype=torch.float32)
        gamma = torch.randn(h, dtype=torch.float32)
        beta = torch.randn(h, dtype=torch.float32)

        y = torch.empty_like(x)
        rmsnorm_cute(x, w, y, 1e-6, 0.0, False)
        out["rmsnorm"] = y
        # Strided rows take the non-contiguous compile path.
        xs = torch.randn(m, 2 * h, dtype=torch.bfloat16)[:, :h]
        ys = torch.empty(m, 2 * h, dtype=torch.bfloat16)[:, :h]
        rmsnorm_cute(xs, w, ys, 1e-6, 1.0, False)
        out["rmsnorm_strided"] = ys.clone()

        q = torch.randn(3, 8, 128, dtype=torch.bfloat16)
        qo = torch.empty_like(q)
        qk_rmsnorm_cute(q, torch.randn(128, dtype=torch.bfloat16), qo)
        out["qk_rmsnorm"] = qo

        yq = torch.empty(m, h, dtype=fp8)
        rmsnorm_quant_cute(yq, x, w, scale)
        out["rmsnorm_quant"] = yq.view(torch.uint8)

        xi, ri = x.clone(), r.clone()
        fused_add_rmsnorm_cute(xi, ri, w)
        out["fused_add_rmsnorm"] = torch.cat([xi, ri])

        yq, ri = torch.empty(m, h, dtype=fp8), r.clone()
        fused_add_rmsnorm_quant_cute(yq, x, ri, w, scale)
        out["fused_add_rmsnorm_quant"] = torch.cat([yq.view(torch.uint8).float(), ri.float()])

        yl = torch.empty_like(x)
        layernorm_cute(yl, x, gamma, beta)
        out["layernorm"] = yl

        yq = torch.empty(m, h, dtype=fp8)
        layernorm_quant_cute(yq, x, gamma, beta, scale)
        out["layernorm_quant"] = yq.view(torch.uint8)
    torch.cuda.synchronize()
    torch.save({k: v.cpu() for k, v in out.items()}, sys.argv[1])
    """
)


def _skip_unless_cute_dsl_gpu():
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA GPU")
    import flashinfer.norm

    if not flashinfer.norm._cute_dsl_supports_arch(*torch.cuda.get_device_capability()):
        pytest.skip("CuTe DSL cannot target this compute capability")


def test_second_process_reloads_without_compiling(tmp_path):
    """A second process reloads every exported norm kernel without compiling."""
    _skip_unless_cute_dsl_gpu()
    env = {**os.environ, "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "ws")}
    env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)
    script = tmp_path / "norm.py"
    script.write_text(_NORM_SCRIPT)
    out = [tmp_path / "first.pt", tmp_path / "second.pt"]
    subprocess.run([sys.executable, script, out[0], "compile"], env=env, check=True)
    for module in ("cute_rmsnorm", "cute_fused_add_rmsnorm", "cute_layernorm"):
        assert list((tmp_path / "ws").rglob(f"{module}_*/*.o")), module
    subprocess.run(
        [sys.executable, script, out[1], "forbid_compile"], env=env, check=True
    )
    first, second = (torch.load(p) for p in out)
    assert first.keys() == second.keys()
    for name in first:
        assert torch.equal(first[name], second[name]), name


_PUBLIC_NORM_SCRIPT = textwrap.dedent(
    """
    import sys, torch
    import flashinfer

    torch.manual_seed(0)
    m, h = 37, 1024
    out = {}
    with torch.device("cuda"):
        x = torch.randn(m, h, dtype=torch.bfloat16)
        w = torch.randn(h, dtype=torch.bfloat16)
        out["rmsnorm"] = flashinfer.rmsnorm(x, w)
        out["gemma_rmsnorm"] = flashinfer.gemma_rmsnorm(x, w)
        xi, ri = x.clone(), torch.randn(m, h, dtype=torch.bfloat16)
        flashinfer.fused_add_rmsnorm(xi, ri, w)
        out["fused_add_rmsnorm"] = torch.cat([xi, ri])
        yq = torch.empty(m, h, dtype=torch.float8_e4m3fn)
        flashinfer.rmsnorm_quant(yq, x, w, torch.tensor([0.5], dtype=torch.float32))
        out["rmsnorm_quant"] = yq.view(torch.uint8)
        gamma = torch.randn(h, dtype=torch.float32)
        beta = torch.randn(h, dtype=torch.float32)
        out["layernorm"] = flashinfer.layernorm(x, gamma, beta)
    torch.cuda.synchronize()
    torch.save({k: v.cpu() for k, v in out.items()}, sys.argv[1])
    """
)


def test_disabled_jit_with_empty_cache_still_runs_norm_ops(tmp_path):
    """FLASHINFER_DISABLE_JIT=1 on an empty workspace compiles the norms in-process."""
    _skip_unless_cute_dsl_gpu()
    script = tmp_path / "public_norm.py"
    script.write_text(_PUBLIC_NORM_SCRIPT)
    out = {}
    for disable_jit in ("1", None):
        env = {**os.environ, "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "ws")}
        env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)
        env.pop("FLASHINFER_DISABLE_JIT", None)
        if disable_jit:
            env["FLASHINFER_DISABLE_JIT"] = disable_jit
            assert not (tmp_path / "ws").exists()
        out[disable_jit] = tmp_path / f"out_{disable_jit}.pt"
        subprocess.run([sys.executable, script, out[disable_jit]], env=env, check=True)
    disabled, enabled = (torch.load(out[k]) for k in ("1", None))
    assert disabled.keys() == enabled.keys()
    for name in disabled:
        assert torch.equal(disabled[name], enabled[name]), name
