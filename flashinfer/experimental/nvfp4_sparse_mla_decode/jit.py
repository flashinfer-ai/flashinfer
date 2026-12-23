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

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

from packaging.version import Version

from ...jit import env as jit_env
from ...jit.core import JitSpec, gen_jit_spec, sm100a_nvcc_flags, sm103a_nvcc_flags
from ...jit.cpp_ext import get_cuda_version

_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = ("nvfp4_sparse_mla_decode.cu", "nvfp4_sparse_mla_decode_jit_binding.cu")
_HEADERS = ("nvfp4_sparse_mla_decode.cuh",)
_NATIVE_QK_SOURCES = ("native_qk.cu",)
_NATIVE_QK_HEADERS = ("native_qk.cuh",)
# Architecture-specific targets: the kernel uses e2m1 conversions that the family-portable targets lack.
_ARCH_NVCC_FLAGS = {"sm_100a": sm100a_nvcc_flags, "sm_103a": sm103a_nvcc_flags}


def _header_dirs() -> list[Path]:
    """Directories holding FlashInfer's binding headers, installed or in a source checkout."""
    installed = [jit_env.FLASHINFER_CSRC_DIR, jit_env.FLASHINFER_INCLUDE_DIR]
    if (installed[0] / "tvm_ffi_utils.h").is_file():
        return installed
    checkout = Path(__file__).resolve().parents[3]
    source = [checkout / "csrc", checkout / "include"]
    if (source[0] / "tvm_ffi_utils.h").is_file():
        return source
    raise FileNotFoundError(
        "FlashInfer binding headers (tvm_ffi_utils.h) were not found"
    )


def _source_digest(files: tuple[str, ...] = _SOURCES + _HEADERS) -> str:
    digest = hashlib.sha256()
    for name in files:
        digest.update((_CSRC / name).read_bytes())
    return digest.hexdigest()[:16]


@functools.cache
def gen_nvfp4_sparse_mla_decode_module(arch: str) -> JitSpec:
    """JIT spec of the NVFP4 sparse-MLA decode kernel for ``arch`` (``sm_100a`` or ``sm_103a``)."""
    if arch not in _ARCH_NVCC_FLAGS:
        raise ValueError(f"NVFP4 sparse MLA decode is not built for {arch}")
    return gen_jit_spec(
        name=f"nvfp4_sparse_mla_decode_{arch.replace('_', '')}_{_source_digest()}",
        sources=[_CSRC / name for name in _SOURCES],
        extra_cuda_cflags=list(_ARCH_NVCC_FLAGS[arch]),
        extra_include_paths=[_CSRC, *_header_dirs()],
        # The kernel was validated without fast math; keep exp2f and the f16 conversions exact.
        use_fast_math=False,
    )


def _native_qk_cuda_version() -> Version:
    if not os.environ.get("FLASHINFER_NVCC"):
        return get_cuda_version()
    # get_cuda_version probes CUDA_HOME, which can differ from the JIT compiler.
    from ...attn_scores.prefill_indexer import _jit_nvcc_release

    release = _jit_nvcc_release()
    if not release:
        raise RuntimeError("Could not determine the CUDA version of FLASHINFER_NVCC")
    return Version(release)


@functools.cache
def gen_native_qk_module(arch: str) -> JitSpec:
    """JIT spec of the SM103 native-QK NVFP4 sparse-MLA kernel."""
    if arch != "sm_103a":
        raise ValueError(f"native-QK requires SM103 (sm_103a), got {arch}")
    version = _native_qk_cuda_version()
    if version < Version("13.1"):
        raise RuntimeError(
            "native-QK requires CUDA 13.1+ for the PTX ISA 9.1 instruction "
            f"cvt.rn.satfinite.e2m1x2.f16x2, found CUDA {version}"
        )
    digest = _source_digest(_NATIVE_QK_SOURCES + _NATIVE_QK_HEADERS)
    return gen_jit_spec(
        name=f"nvfp4_sparse_mla_decode_native_qk_{arch.replace('_', '')}_{digest}",
        sources=[_CSRC / name for name in _NATIVE_QK_SOURCES],
        extra_cuda_cflags=list(_ARCH_NVCC_FLAGS[arch]),
        extra_include_paths=[_CSRC, *_header_dirs()],
        use_fast_math=False,
    )
