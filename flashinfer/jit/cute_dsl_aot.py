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

"""GPU-free export of registered CuTe-DSL kernels into a jit-cache provider.

Each operation names its on-disk module, the targets it ships for, its kernels
(name -> picklable config) and a module-level factory that turns a config into
the same :class:`JitSpecCuteDsl` the runtime builds. Exported objects land in
``<out_dir>/<module_dir>/`` with a ``meta.json`` holding the spec's
``provider_meta``, which is what the runtime loader matches.
"""

import json
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from . import env as jit_env
from ._cuda_architecture import provider_cute_dsl_targets
from .cute_dsl_core import JitSpecCuteDsl, sanitize_symbol_name

_META_FILENAME = "meta.json"


@dataclass(frozen=True)
class CuteDslAOTOperation:
    """A CuTe-DSL module shipped in jit-cache providers.

    ``configs(arch)`` maps kernel names to picklable configs; ``make_spec`` is a
    module-level function (spawned workers import it) building the spec for one
    config with the current ``CUTE_DSL_ARCH``.
    """

    module_name: str
    architectures: frozenset
    configs: Callable[[str], Mapping[str, Any]]
    make_spec: Callable[[Any], JitSpecCuteDsl]


def get_aot_operations() -> tuple:
    """Registered operations; imports must not initialize a GPU."""
    from ..attention.prims_ts_mla_decode_aot import SPARSE_MLA_DECODE_AOT_OPERATION
    from ..gemm.gemm_bf16_cute_dsl_aot import BF16_CUTE_DSL_AOT_OPERATIONS
    from ..cute_dsl.attention.monolithic.mla_decode_aot import MLA_MONO_AOT_OPERATIONS
    from ..cute_dsl.attention.wrappers.batch_hca_aot import HCA_DECODE_AOT_OPERATIONS
    from ..fused_moe.cute_dsl.sm90_moe_aot import SM90_MOE_AOT_OPERATIONS
    from ..gdn_kernels.gdn_delta_rule_dsl_aot import (
        GDN_DELTA_RULE_DSL_AOT_OPERATIONS,
    )
    from ..gdn_kernels.gdn_prefill_aot import GDN_PREFILL_AOT_OPERATIONS
    from ..gemm.gemm_mm_fp4_cute_dsl_aot import MM_FP4_CUTE_DSL_AOT_OPERATION
    from ..gemm.gemm_mm_mxfp8_cute_dsl_aot import MM_MXFP8_CUTE_DSL_AOT_OPERATION
    from ..gdn_kernels.gdn_decode_mtp_aot import GDN_MTP_AOT_OPERATIONS
    from ..kda_kernels.fused_kda_decode_aot import FUSED_KDA_DECODE_AOT_OPERATIONS
    from ..kda_kernels.kda_chunked_bt16_aot import KDA_CHUNKED_AOT_OPERATIONS

    return (
        *BF16_CUTE_DSL_AOT_OPERATIONS,
        MM_MXFP8_CUTE_DSL_AOT_OPERATION,
        MM_FP4_CUTE_DSL_AOT_OPERATION,
        *KDA_CHUNKED_AOT_OPERATIONS,
        SPARSE_MLA_DECODE_AOT_OPERATION,
        *MLA_MONO_AOT_OPERATIONS,
        *FUSED_KDA_DECODE_AOT_OPERATIONS,
        *HCA_DECODE_AOT_OPERATIONS,
        *SM90_MOE_AOT_OPERATIONS,
        *GDN_MTP_AOT_OPERATIONS,
        *GDN_PREFILL_AOT_OPERATIONS,
        *GDN_DELTA_RULE_DSL_AOT_OPERATIONS,
    )


def _cute_dsl_arch(arch: str) -> str:
    return arch.replace("sm", "sm_", 1)


_ARCH_VARIABLES = ("CUTE_DSL_ARCH", "CUTE_EXPERIMENTAL_DSL_ARCH")


def _set_target(arch: str) -> None:
    # Each CuTe DSL reads its own variable; without one it probes the driver.
    for variable in _ARCH_VARIABLES:
        os.environ[variable] = _cute_dsl_arch(arch)


@contextmanager
def _use_target(arch: str):
    previous = {variable: os.environ.get(variable) for variable in _ARCH_VARIABLES}
    _set_target(arch)
    try:
        yield
    finally:
        for variable, value in previous.items():
            if value is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = value


def verify_cute_dsl_wheel_objects(
    wheel_path: Path,
    package: str,
    arch: str,
    operations: Sequence[CuteDslAOTOperation],
) -> None:
    """Check the finished wheel against the registered kernel names."""
    packaged = set()
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.namelist():
            root, _, rest = member.partition("/")
            if root.endswith(".data"):
                # Platform wheels may install the provider from a wheel scheme.
                scheme, _, path = rest.partition("/")
                if scheme in ("purelib", "platlib"):
                    packaged.add(path)
            else:
                packaged.add(member)
    prefix = package.replace(".", "/") + "/jit_cache"
    missing = []
    for target in provider_cute_dsl_targets(arch):
        with _use_target(target):
            for operation in operations:
                if target not in operation.architectures:
                    continue
                module = f"{operation.module_name}_{target}_cute_dsl"
                expected = {
                    f"{prefix}/{module}/{name}.o" for name in operation.configs(target)
                }
                missing.extend(sorted(expected - packaged))
    if missing:
        examples = ", ".join(missing[:5])
        raise RuntimeError(
            f"{wheel_path.name} is missing {len(missing)} registered CuTe-DSL "
            f"objects: {examples}"
        )


def _export_kernel(operation, name, config, arch, jit_dir):
    """Compile and export one kernel into ``jit_dir``; never touches a GPU."""
    _set_target(arch)
    jit_env.FLASHINFER_JIT_DIR = Path(jit_dir)
    # An installed provider must not satisfy the build's own outputs.
    jit_env.FLASHINFER_AOT_PROVIDERS = ()
    spec = operation.make_spec(config)
    if (
        spec.module_name != operation.module_name
        or spec.kernel_name != name
        or spec.expected_meta["arch"] != arch
    ):
        raise RuntimeError(
            f"CuTe-DSL spec {spec.name} does not match registered kernel "
            f"{operation.module_name}/{arch}/{name}"
        )
    spec.compile_and_persist(force=False)
    if not spec.is_compiled:
        raise RuntimeError(f"CuTe-DSL kernel was not exported: {spec.object_path}")
    return str(spec.object_path), spec.provider_meta


def compile_and_package_cute_dsl(
    arch: str,
    out_dir: Optional[Path],
    operations: Optional[Sequence[CuteDslAOTOperation]] = None,
    workers: Optional[int] = None,
) -> dict:
    """Export every registered kernel for ``arch`` and copy them to ``out_dir``.

    Returns ``{module_dir_name: number of kernels}``.
    """
    if operations is None:
        operations = get_aot_operations()
    summary = {}
    for target in provider_cute_dsl_targets(arch):
        summary.update(
            _compile_and_package_target(target, out_dir, operations, workers)
        )
    return summary


def _compile_and_package_target(arch, out_dir, operations, workers):
    from ..gemm.gemm_bf16_cute_dsl_precompile import cap_cute_dsl_compile_workers

    selected = [op for op in operations if arch in op.architectures]
    if len({op.module_name for op in selected}) != len(selected):
        raise ValueError("Duplicate CuTe-DSL AOT module names")
    if workers is None:
        workers = int(os.environ.get("FLASHINFER_CUTE_DSL_AOT_WORKERS", "8"))
    workers = max(1, cap_cute_dsl_compile_workers(workers))
    summary = {}
    with _use_target(arch):
        for operation in selected:
            configs = operation.configs(arch)
            if not configs:
                continue
            if any(not name or sanitize_symbol_name(name) != name for name in configs):
                raise ValueError(
                    f"Unsafe CuTe-DSL kernel name in {operation.module_name}"
                )
            print(
                f"CuTe-DSL {arch}/{operation.module_name}: exporting "
                f"{len(configs)} kernels with {min(workers, len(configs))} workers",
                flush=True,
            )
            with ProcessPoolExecutor(
                max_workers=min(workers, len(configs)),
                mp_context=get_context("spawn"),
            ) as pool:
                results = list(
                    pool.map(
                        _export_kernel,
                        [operation] * len(configs),
                        list(configs),
                        list(configs.values()),
                        [arch] * len(configs),
                        [str(jit_env.FLASHINFER_JIT_DIR)] * len(configs),
                    )
                )
            metas = {json.dumps(meta, sort_keys=True) for _, meta in results}
            if len(metas) != 1:
                raise RuntimeError(
                    f"Kernels of {operation.module_name} disagree on provider metadata"
                )
            module_dir = Path(results[0][0]).parent
            summary[module_dir.name] = len(results)
            if out_dir is None:
                continue
            destination = Path(out_dir) / module_dir.name
            if destination.resolve() == module_dir.resolve():
                raise ValueError("out_dir must differ from the JIT build directory")
            if destination.exists():
                shutil.rmtree(destination)
            destination.mkdir(parents=True)
            for path, _ in results:
                shutil.copy2(path, destination)
            (destination / _META_FILENAME).write_text(
                json.dumps(results[0][1], indent=2, sort_keys=True) + "\n"
            )
    return summary


def main() -> None:
    import argparse

    operations = get_aot_operations()
    parser = argparse.ArgumentParser(
        description="Export registered CuTe-DSL kernels for a jit-cache provider."
    )
    parser.add_argument("--arch", required=True, help="e.g. sm103a")
    parser.add_argument("--module", action="append", help="limit to these modules")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--list", action="store_true", help="print kernel counts")
    args = parser.parse_args()
    if args.module:
        operations = tuple(op for op in operations if op.module_name in args.module)
    if args.list:
        for target in provider_cute_dsl_targets(args.arch):
            for op in operations:
                if target in op.architectures:
                    print(op.module_name, len(op.configs(target)))
        return
    if args.build_dir is not None:
        jit_env.FLASHINFER_JIT_DIR = args.build_dir
    print(
        json.dumps(
            compile_and_package_cute_dsl(
                args.arch, args.out_dir, operations, args.workers
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
