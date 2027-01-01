# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regressions for isolating CUTLASS Task Scheduling import side effects."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


_REPO_ROOT = Path(__file__).parents[3]


def _run_isolated(code: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(_REPO_ROOT), env.get("PYTHONPATH")))
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


@pytest.mark.cpu_only
def test_flashinfer_import_and_availability_probe_do_not_import_task_scheduling():
    _run_isolated(
        """
import sys
import flashinfer

assert "cutlass.experimental.task_scheduling" not in sys.modules
assert "cutlass.experimental.task_scheduling.resources" not in sys.modules

from flashinfer.prims_ts import is_prims_ts_available
assert isinstance(is_prims_ts_available(), bool)
assert "cutlass.experimental.task_scheduling" not in sys.modules
assert "cutlass.experimental.task_scheduling.resources" not in sys.modules

assert callable(flashinfer.prims_ts_bf16_moe)
assert "cutlass.experimental.task_scheduling" not in sys.modules
assert "cutlass.experimental.task_scheduling.resources" not in sys.modules

from flashinfer.fused_moe import PrimsTsConfig, PrimsTsRunner
assert PrimsTsRunner.backend_key == "prims_ts"
assert PrimsTsConfig.supported(100)
assert "cutlass.experimental.task_scheduling" not in sys.modules
assert "cutlass.experimental.task_scheduling.resources" not in sys.modules

from flashinfer.prims_ts.batched_gemm.batched_gemm_config import DType
assert DType.BF16
assert "cutlass.experimental.task_scheduling" not in sys.modules
assert "cutlass.experimental.task_scheduling.resources" not in sys.modules
"""
    )


@pytest.mark.cpu_only
def test_sage_config_legacy_import_keeps_module_identity():
    _run_isolated(
        """
from importlib import import_module

legacy = import_module("flashinfer.attention.prims_ts.sage.config")
canonical = import_module("flashinfer.attention.prims_ts.variants.sage.config")
assert legacy is canonical
"""
    )


@pytest.mark.cpu_only
def test_vc_quantization_legacy_first_import_resolves_canonical_prepare():
    _run_isolated(
        """
import sys
from importlib import import_module

import torch

legacy = import_module("flashinfer.attention.prims_ts.vc_attention.quantization")
canonical = import_module("flashinfer.attention.prims_ts.variants.vc_attention.quantization")
assert legacy is canonical

x = torch.zeros((1, 128, 1, 128), dtype=torch.bfloat16)
try:
    legacy.vc_quantize_fp8(x, x, x)
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError on CPU tensor after canonical prepare import")

assert (
    "flashinfer.attention.prims_ts.variants.vc_attention.kernel.prepare"
    in sys.modules
)
"""
    )


@pytest.mark.cpu_only
def test_prims_ts_bootstrap_scopes_work_tile_info_customization():
    from flashinfer.prims_ts import is_prims_ts_available

    if not is_prims_ts_available():
        pytest.skip("CUTLASS DSL is not installed")

    _run_isolated(
        """
from cutlass import Boolean, Int32
from cutlass.utils.static_persistent_tile_scheduler import WorkTileInfo
from flashinfer.prims_ts import cutlass_dsl
from flashinfer.prims_ts.cutlass_dsl import (
    require_cutlass_dsl_experimental,
    task_scheduling_scope,
)

original_init = WorkTileInfo.__init__
require_cutlass_dsl_experimental()
assert WorkTileInfo.__init__ is original_init
# Only DSL 4.7 patches WorkTileInfo; 4.8 ships its own subclass.
dsl_patches_work_tile_info = (
    cutlass_dsl._TASK_SCHEDULING_WORK_TILE_INFO
    != cutlass_dsl._ORIGINAL_WORK_TILE_INFO
)

flat = WorkTileInfo((Int32(1), Int32(0), Int32(2)), Boolean(True))
nested = WorkTileInfo(
    (Int32(1), Int32(0), (Int32(2), Int32(3))), Boolean(True)
)
assert hasattr(flat, "_tile_idx")
assert hasattr(nested, "_tile_idx")
assert isinstance(nested.tile_idx[2], tuple)
assert len(nested.tile_idx[2]) == 2

with task_scheduling_scope():
    if dsl_patches_work_tile_info:
        assert WorkTileInfo.__init__ is not original_init
        task_tile = WorkTileInfo((Int32(1), Int32(0), Int32(2)), Boolean(True))
        assert not hasattr(task_tile, "_tile_idx")
    else:
        assert WorkTileInfo.__init__ is original_init

assert WorkTileInfo.__init__ is original_init

try:
    with task_scheduling_scope():
        raise RuntimeError("scope restoration probe")
except RuntimeError:
    pass
assert WorkTileInfo.__init__ is original_init

nested_after = WorkTileInfo(
    (Int32(1), Int32(0), (Int32(2), Int32(3))), Boolean(True)
)
assert isinstance(nested_after.tile_idx[2], tuple)

from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
    build_batched_gemm_task_manager,
)
assert WorkTileInfo.__init__ is original_init
build_batched_gemm_task_manager(verbose=False)
assert WorkTileInfo.__init__ is original_init
"""
    )


def test_flashinfer_schedulers_own_their_work_tile_type():
    """Nested / 4-axis FlashInfer schedulers must not use cutlass.utils.WorkTileInfo.

    Task Scheduling is imported before FlashInfer, as the Prims-TS attention
    tests and kernels do at module scope, so on CUTLASS DSL 4.7 the shared
    class carries the flat (m, n, l) representation for the rest of the
    process. The schedulers' own work-tile type must still accept their
    coordinates.
    """

    from flashinfer.prims_ts import is_prims_ts_available

    if not is_prims_ts_available():
        pytest.skip("CUTLASS DSL is not installed")

    _run_isolated(
        """
import importlib
import importlib.util

import cutlass.experimental.task_scheduling.enums  # noqa: F401
from cutlass import Boolean, Int32
from cutlass.utils.static_persistent_tile_scheduler import WorkTileInfo as Shared

from flashinfer.cute_dsl.attention.scheduler import persistent
from flashinfer.cute_dsl.work_tile_info import WorkTileInfo as Owned

assert persistent.WorkTileInfo is Owned
classes = [Owned]
for name in (
    "flashinfer.cute_dsl.sparse.sm100_blk64.tile_scheduler",
    "flashinfer.cute_dsl.sparse.sm100_blk128.tile_scheduler",
):
    # Only sm100_blk128 has an optional dependency (quack-kernels); any other
    # import failure must fail the test.
    if name.endswith(".sm100_blk128.tile_scheduler") and (
        importlib.util.find_spec("quack") is None
    ):
        continue
    module = importlib.import_module(name)
    assert issubclass(module.WorkTileInfo, Owned)
    assert not issubclass(module.WorkTileInfo, Shared)
    classes.append(module.WorkTileInfo)

for cls in classes:
    nested = cls((Int32(1), 0, (Int32(2), Int32(3))), Boolean(True))
    assert isinstance(nested.tile_idx[2], tuple)
    four = cls((Int32(1), Int32(2), Int32(3), Int32(0)), Boolean(True))
    assert len(four.tile_idx) == 4
"""
    )


# Emulates a CUTLASS DSL 4.6 wheel: `cutlass.experimental` resolves as an empty
# package so the eager chain inside `import cutlass` is satisfied, while every
# submodule Prims-TS needs (`.primitives`, `.task_scheduling`) stays missing. A
# finder that fails `cutlass.experimental` outright would not simulate 4.6 -- on
# the 4.7 wheel it breaks `import cutlass` itself, which is a different failure.
_DSL46_STUB = """
import importlib.abc
import importlib.machinery
import sys


class _EmptyLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__path__ = []


class _Stub(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cutlass.experimental":
            return importlib.machinery.ModuleSpec(
                fullname, _EmptyLoader(), is_package=True
            )
        return None


sys.meta_path.insert(0, _Stub())
"""


@pytest.mark.cpu_only
def test_prims_ts_directory_still_collects_without_cutlass_experimental(tmp_path):
    """``tests/prims_ts`` must COLLECT cleanly on a DSL that lacks 4.7.

    ``collect_ignore`` in ``tests/prims_ts/conftest.py`` is hand-maintained: a new
    test module that imports the vendored kernels at module scope cannot be marked
    during collection, only dropped before it, and forgetting to list it silently
    reintroduces #5213 (``ERROR tests/prims_ts``) on every pre-4.7 lane.

    Exit code 0 is the assertion that matters, and it is stricter than it looks:
    a missed module raises during collection (exit 2), and a module-level skip --
    the obvious alternative fix -- collects nothing and exits 5.
    """

    stub = tmp_path / "dsl46_stub.py"
    stub.write_text(_DSL46_STUB)

    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(tmp_path), str(_REPO_ROOT), env.get("PYTHONPATH")))
    )
    env["FLASHINFER_WORKSPACE_BASE"] = str(tmp_path / "workspace")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/prims_ts",
            "--collect-only",
            "-q",
            "--color=no",
            "-p",
            "dsl46_stub",
        ],
        cwd=_REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, (
        "tests/prims_ts failed to collect under a simulated CUTLASS DSL 4.6.\n"
        "If this is a newly added module that imports the Prims-TS kernels at "
        "module scope, add it to collect_ignore in tests/prims_ts/conftest.py.\n"
        f"exit={result.returncode}\n{result.stdout}\n{result.stderr}"
    )
