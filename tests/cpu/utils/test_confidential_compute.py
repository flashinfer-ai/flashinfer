"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
from types import SimpleNamespace

import pynvml
import pytest
import torch

import flashinfer.utils as flashinfer_utils

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def detect(monkeypatch, caplog):
    """Run is_confidential_compute against a mocked NVML whose Hopper-and-newer
    settings query is not supported, so it falls back to the simple state query.

    Returns the result and the log records at WARNING or above.
    """
    monkeypatch.delenv("FLASHINFER_CONFIDENTIAL_COMPUTE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)

    def settings_query(_settings):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)

    monkeypatch.setattr(pynvml, "nvmlSystemGetConfComputeSettings", settings_query)

    def run(state_query):
        monkeypatch.setattr(pynvml, "nvmlSystemGetConfComputeState", state_query)
        # The result is lru_cached; clear it before and after.
        flashinfer_utils.is_confidential_compute.cache_clear()
        try:
            with caplog.at_level(logging.DEBUG, logger=flashinfer_utils.logger.name):
                enabled = flashinfer_utils.is_confidential_compute()
        finally:
            flashinfer_utils.is_confidential_compute.cache_clear()
        return enabled, [r for r in caplog.records if r.levelno >= logging.WARNING]

    return run


def _raise(code):
    def state_query():
        # NVMLError(code) returns the matching subclass, e.g. NVMLError_NotSupported.
        raise pynvml.NVMLError(code)

    return state_query


def test_not_supported_means_off_without_a_warning(detect):
    # NVML answers Not Supported on GPUs without CC, e.g. consumer GPUs under WSL2.
    enabled, warnings = detect(_raise(pynvml.NVML_ERROR_NOT_SUPPORTED))
    assert enabled is False
    assert warnings == []


def test_other_nvml_error_still_warns(detect):
    enabled, warnings = detect(_raise(pynvml.NVML_ERROR_UNKNOWN))
    assert enabled is False
    assert len(warnings) == 1
    assert "Error querying CC state" in warnings[0].getMessage()


def test_simple_query_reports_cc_on(detect):
    enabled, warnings = detect(
        lambda: SimpleNamespace(ccFeature=pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED)
    )
    assert enabled is True
    assert warnings == []
