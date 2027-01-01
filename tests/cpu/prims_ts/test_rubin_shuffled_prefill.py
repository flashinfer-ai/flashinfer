# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.cute_dsl import availability
from flashinfer.prims_ts import utils as prims_ts_utils
from tests.prims_ts import rubin_shuffled_prefill as prefill


@pytest.mark.cpu_only
@pytest.mark.parametrize("full", [False, True], ids=["environment", "full-option"])
def test_full_verification_skips_prefill(monkeypatch, full):
    from flashinfer.tllm_enums import WeightLayout

    monkeypatch.delenv(prefill.PREFILL_WORKER_ENV, raising=False)
    monkeypatch.setenv(prefill.PREFILL_WORKERS_ENV, "8")
    monkeypatch.delenv(prefill.EXHAUSTIVE_CHECKS_ENV, raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    item = Mock(spec=pytest.Function)
    item.path.name = "test_batched_gemm_rubin_shuffled.py"
    item.originalname = "test_shuffled_best_profile_gpu"
    item.config.getoption.return_value = False
    item.callspec = SimpleNamespace(
        params={
            "mode": "fc1",
            "group_size": 1,
            "cluster_shape": (4, 4),
            "layout": WeightLayout.MajorK,
        }
    )
    assert prefill.verification_mode(item) is False

    if full:
        item.config.getoption.side_effect = lambda name, default: (
            True if name == "full" else default
        )
    else:
        monkeypatch.setenv(prefill.EXHAUSTIVE_CHECKS_ENV, "1")
    assert prefill.verification_mode(item) is True
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: pytest.fail("prefill probed the GPU")
    )
    prefill.prefill_rubin_shuffled(
        SimpleNamespace(config=SimpleNamespace(), items=[item])
    )


@pytest.fixture
def eligible_worker(monkeypatch):
    monkeypatch.setenv(prefill.PREFILL_WORKERS_ENV, "1")
    monkeypatch.delenv(prefill.PREFILL_WORKER_ENV, raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.setattr(
        prims_ts_utils, "prims_ts_compile_dump_requested", lambda: False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setattr(
        availability, "is_cute_dsl_arch_supported", lambda *a, **kw: True
    )
    monkeypatch.setattr(prefill, "verification_mode", lambda item: False)
    monkeypatch.setattr(prefill, "_worker_count", lambda requested, cases: 1)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("eligible_worker")
@pytest.mark.parametrize(
    "failure", ["timed out", "exited with status 1", "could not read"]
)
def test_prefill_worker_failures_allow_normal_tests(
    monkeypatch, caplog, tmp_path, failure
):
    def run_worker(args, **kwargs):
        if failure == "timed out":
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        return subprocess.CompletedProcess(
            args, int(failure == "exited with status 1"), ""
        )

    monkeypatch.setattr(prefill.subprocess, "run", run_worker)
    options = {"importmode": "importlib", "plugins": []}
    config = SimpleNamespace(
        rootpath=tmp_path,
        inipath=None,
        pluginmanager=pytest.PytestPluginManager(),
        getoption=lambda name, default=None: options.get(name, default),
    )
    session = SimpleNamespace(
        config=config, items=[SimpleNamespace(nodeid="test_shuffled.py::test_gemm")]
    )
    prefill.prefill_rubin_shuffled(session)
    assert failure in caplog.text
    assert "cache misses will compile on demand" in caplog.text


@pytest.mark.cpu_only
@pytest.mark.usefixtures("eligible_worker")
def test_prefill_child_honors_parent_plugin_policy(monkeypatch, caplog, tmp_path):
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\naddopts = -p prefill_denied\n")
    (tmp_path / "conftest.py").write_text(
        'raise AssertionError("ancestor conftest loaded")\n'
    )
    (tmp_path / "prefill_denied.py").write_text(
        'raise AssertionError("plugin loaded")\n'
    )
    (tmp_path / "prefill_enabled.py").write_text("# explicitly enabled plugin\n")
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "test_worker.py").write_text(
        "import pytest\n"
        "def test_worker(pytestconfig):\n"
        "    plugins = pytestconfig.pluginmanager\n"
        "    assert plugins.is_blocked('prefill_denied')\n"
        "    assert plugins.is_blocked('terminal')\n"
        "    assert plugins.has_plugin('prefill_enabled')\n"
        f"    pytest.skip({prefill.PREFILL_COMPLETED!r})\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTEST_PLUGINS", "prefill_denied")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p no:prefill_denied -k test_worker")
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
    plugins = pytest.PytestPluginManager()
    plugins.set_blocked("terminal")
    plugins.set_blocked("prefill_denied")
    options = {
        "confcutdir": ".",
        "disable_plugin_autoload": True,
        "importmode": "importlib",
        "plugins": ["prefill_enabled", "no:prefill_denied", "no:terminal"],
    }
    config = SimpleNamespace(
        rootpath=tmp_path,
        inipath=ini,
        pluginmanager=plugins,
        invocation_params=SimpleNamespace(dir=cases),
        getoption=lambda name, default=None: options.get(name, default),
    )
    run = subprocess.run

    def run_worker(args, **kwargs):
        assert kwargs["env"]["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
        assert "PYTEST_ADDOPTS" not in kwargs["env"]
        result = run([sys.executable, "-m", "pytest", *args[4:]], **kwargs)
        assert result.returncode == 0, result.stdout
        return result

    monkeypatch.setattr(prefill.subprocess, "run", run_worker)
    session = SimpleNamespace(
        config=config,
        items=[SimpleNamespace(nodeid="cases/test_worker.py::test_worker")],
    )
    prefill.prefill_rubin_shuffled(session)
    assert "cache misses will compile on demand" not in caplog.text
