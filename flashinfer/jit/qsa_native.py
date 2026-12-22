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

from . import env as jit_env
from .core import (
    JitSpec,
    current_compilation_context,
    gen_jit_spec,
    refresh_current_compilation_context,
)
from .cpp_ext import is_cuda_version_at_least


def qsa_native_arch_supported(major: int, minor: int | str) -> bool:
    """Whether the QSA native module supports this compute capability.

    This is the single capability check shared by JIT target filtering, AOT
    detection and Python dispatch. The native kernels cover compute
    capabilities 7.5 through 9.x, complementing the capability-specific QSA
    implementations for newer targets (cuDNN, indexer and specialized
    backends), which remain the route there. Other targets are filtered out
    before nvcc sees them so a mixed target list does not emit an
    architecture for this module that no Python route selects.
    """
    if major in (8, 9):
        return True
    if major != 7:
        return False
    try:
        return int(str(minor)) >= 5
    except ValueError:
        return False


def gen_qsa_native_module() -> JitSpec:
    # The tensor-core path uses one K=16 code path on every supported target.
    # Native K=16 MMA is used where the target provides it, otherwise
    # FlashInfer's mma.cuh compatibility layer decomposes it into m16n8k8.
    # FP8 decode uses FlashInfer's shared vec_cast converter. Bfloat16 inputs,
    # outputs and gates require native bfloat16 support (compute capability
    # 8.0+); kernels for older targets trap rather than emulate BF16 in software.
    if not is_cuda_version_at_least("11.8"):
        # cuda_fp8.h requires CUDA >= 11.8.
        raise RuntimeError("QSA native compilation requires CUDA 11.8 or newer")
    compilation_context = current_compilation_context
    if not compilation_context.TARGET_CUDA_ARCHS:
        compilation_context = refresh_current_compilation_context()
    return gen_jit_spec(
        "qsa_native",
        [
            jit_env.FLASHINFER_CSRC_DIR / "qsa_native.cu",
            jit_env.FLASHINFER_CSRC_DIR / "qsa_native_jit_binding.cu",
        ],
        extra_cuda_cflags=compilation_context.get_nvcc_flags_list(
            arch_filter=qsa_native_arch_supported,
        ),
    )
