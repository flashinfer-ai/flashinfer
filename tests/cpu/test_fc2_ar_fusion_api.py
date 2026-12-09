# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for explicit opt-in, deferred imports and public argument forwarding."""

import importlib
import subprocess
import sys
from types import ModuleType

import pytest

from flashinfer.api_logging import ExperimentalWarning


API_CALLS = (
    (
        "create_fc2_ar_fusion_workspace",
        "create_workspace",
        (object(), 8, 4096),
        {"device": 1},
    ),
    (
        "prepare_fc2_ar_fusion",
        "prepare_worklist",
        (object(), 64, 8, object()),
        {"tile_m": 16, "worklist": object(), "workcount": object()},
    ),
    (
        "route_fc2_ar_fusion",
        "route_metadata",
        (object(), object(), 288, object()),
        {"tile_m": 16, "route_workspace": object()},
    ),
    (
        "select_fc2_ar_fusion_tactic",
        "select_tactic",
        (object(),),
        {
            "total_rows": 64,
            "intermediate_size": 512,
            "num_experts": 288,
            "num_tokens": 8,
            "enable_pdl": True,
        },
    ),
    (
        "fc2_ar_fusion",
        "run",
        tuple(object() for _ in range(12)),
        {
            "worklist": object(),
            "workcount": object(),
            "tactic": (16, 512),
            "enable_pdl": True,
            "out": object(),
        },
    ),
    (
        "tune_fc2_ar_fusion",
        "tune",
        tuple(object() for _ in range(12)),
        {
            "enable_pdl": True,
            "warmup": 2,
            "repeat": 3,
            "force": True,
            "tune_group": object(),
        },
    ),
)


def _check_explicit_api_forwards_and_warns_once(
    monkeypatch, name, target, args, kwargs
):
    monkeypatch.delenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", raising=False)
    backend = ModuleType("flashinfer.experimental.sm12x_fc2_ar_fusion.dispatch")
    calls, result = [], object()

    def invoke(*actual_args, **actual_kwargs):
        calls.append((actual_args, actual_kwargs))
        return result

    setattr(backend, target, invoke)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    module = importlib.import_module("flashinfer.experimental.sm12x_fc2_ar_fusion.api")
    public = getattr(module, name)
    assert public.is_experimental
    with pytest.warns(ExperimentalWarning):
        assert public(*args, **kwargs) is result
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        assert public(*args, **kwargs) is result
    assert calls == [(args, kwargs), (args, kwargs)]


def test_fc2_ar_explicit_api_forwards_and_warns_once():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import runpy
import sys
import pytest
scope = runpy.run_path(sys.argv[1])
for name, target, args, kwargs in scope["API_CALLS"]:
    with pytest.MonkeyPatch.context() as patch:
        scope["_check_explicit_api_forwards_and_warns_once"](patch, name, target, args, kwargs)
""",
            __file__,
        ],
        check=True,
    )


def test_fc2_ar_exports_do_not_load_experimental_backend():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys
from flashinfer import fused_moe
names = ("fc2_ar_fusion", "create_fc2_ar_fusion_workspace", "prepare_fc2_ar_fusion",
         "route_fc2_ar_fusion", "select_fc2_ar_fusion_tactic", "tune_fc2_ar_fusion")
for name in names:
    assert not hasattr(fused_moe, name), name
assert importlib.util.find_spec("flashinfer.fused_moe.fc2_ar_fusion") is None
prefix = "flashinfer.experimental.sm12x_fc2_ar_fusion"
assert not any(name.startswith(prefix) for name in sys.modules)
package = importlib.import_module(prefix)
module = importlib.import_module(prefix + ".api")
assert set(package.__all__) == set(names)
for name in names:
    assert callable(getattr(package, name)), name
    assert getattr(package, name).is_experimental
    assert getattr(package, name) is getattr(module, name)
assert not any(name.startswith(prefix + ".") and name != prefix + ".api" for name in sys.modules)
""",
        ],
        check=True,
    )
