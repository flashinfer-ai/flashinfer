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

"""
Utilities for the FlashInfer Prims-TS integration.
"""

import importlib.util
import os
from functools import lru_cache
from pathlib import Path


def prims_ts_debug_checks_enabled() -> bool:
    """Enable schedule checks unless the flag is 0, false, no or off.

    Matching is case-insensitive; unset leaves production checks disabled.
    Any other value, including empty, enables the checks.
    """
    return os.environ.get("FLASHINFER_PRIMS_TS_DEBUG_CHECKS", "0").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def configure_cute_dsl_cache_dir() -> str:
    """Set a stable CuTe DSL file-cache directory if the user did not choose one."""
    cache_dir = os.environ.get("CUTE_DSL_CACHE_DIR")
    if cache_dir:
        return cache_dir

    workspace_base = Path(
        os.environ.get("FLASHINFER_WORKSPACE_BASE", Path.home().as_posix())
    ).expanduser()
    cache_dir = str(workspace_base / ".cache" / "flashinfer" / "cute_dsl")
    os.environ["CUTE_DSL_CACHE_DIR"] = cache_dir
    return cache_dir


def is_prims_ts_available() -> bool:
    try:
        return (
            importlib.util.find_spec("cutlass") is not None
            and importlib.util.find_spec("cutlass.cute") is not None
            and importlib.util.find_spec("cutlass.experimental.primitives") is not None
            and importlib.util.find_spec("cutlass.experimental.task_scheduling")
            is not None
        )
    except ModuleNotFoundError:
        return False


def is_prims_ts_arch_available(major: int, minor: int) -> bool:
    """Whether the installed CuTe DSL can natively target ``sm_{major}{minor}``."""
    from flashinfer.cute_dsl.availability import is_cute_dsl_arch_supported

    return is_cute_dsl_arch_supported(major, minor, native_only=True)


def get_prims_ts_compile_options() -> str:
    return os.environ.get("FLASHINFER_PRIMS_TS_COMPILE_OPTIONS", "--opt-level 2")


def prims_ts_compile_dump_requested(options: str | None = None) -> bool:
    """Whether the standard CuTe DSL compiler would dump artifacts on a build."""
    from cutlass.cutlass_dsl import CuTeDSL

    environment = CuTeDSL._get_dsl().envar
    if environment.keep_ir or environment.keep_ir_clean:
        return True
    return _compiler_options_request_dump(
        get_prims_ts_compile_options() if options is None else options,
        environment.compiler_opt,
        (environment.keep_ptx, environment.keep_cubin, environment.keep_sass),
    )


@lru_cache(maxsize=32)
def _compiler_options_request_dump(
    options: str, environment_options: str, keep_files: tuple[bool, bool, bool]
) -> bool:
    from cutlass.base_dsl.compiler import (
        KeepCUBIN,
        KeepPTX,
        KeepSASS,
        _parse_compile_options_from_str,
    )

    # Match CompileOptions.apply_envar_settings without resolving device info
    # or dump paths. Only the three artifact flags matter here.
    compile_options = _parse_compile_options_from_str(options)
    artifact_options = [
        compile_options.options[option] for option in (KeepPTX, KeepCUBIN, KeepSASS)
    ]
    for option, keep in zip(artifact_options, keep_files, strict=True):
        if keep:
            option.value = True
    if environment_options:
        compile_options._apply_opt_string(environment_options)
    return any(option.value for option in artifact_options)
