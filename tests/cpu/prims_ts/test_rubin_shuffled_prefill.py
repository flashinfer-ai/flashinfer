# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from types import SimpleNamespace

import pytest
import torch

from flashinfer.cute_dsl import availability
from tests.prims_ts import rubin_shuffled_prefill as prefill


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure", ["timed out", "exited with status 1", "could not read"]
)
def test_prefill_worker_failures_allow_normal_tests(
    monkeypatch, caplog, tmp_path, failure
):
    monkeypatch.setenv(prefill.PREFILL_WORKERS_ENV, "1")
    monkeypatch.delenv(prefill.PREFILL_WORKER_ENV, raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_COMPILE_OPTIONS", "--opt-level 2")
    for name in tuple(os.environ):
        if name.startswith("CUTE_DSL_KEEP"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setattr(
        availability, "is_cute_dsl_arch_supported", lambda *a, **kw: True
    )
    monkeypatch.setattr(prefill, "verification_mode", lambda item: False)
    monkeypatch.setattr(prefill, "_worker_count", lambda requested, cases: 1)

    def run_worker(args, **kwargs):
        if failure == "timed out":
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        return subprocess.CompletedProcess(
            args, int(failure == "exited with status 1"), ""
        )

    monkeypatch.setattr(prefill.subprocess, "run", run_worker)
    config = SimpleNamespace(
        rootpath=tmp_path, pluginmanager=SimpleNamespace(get_plugin=lambda name: None)
    )
    session = SimpleNamespace(
        config=config, items=[SimpleNamespace(nodeid="test_shuffled.py::test_gemm")]
    )
    prefill.prefill_rubin_shuffled(session)
    assert failure in caplog.text
    assert "cache misses will compile on demand" in caplog.text
