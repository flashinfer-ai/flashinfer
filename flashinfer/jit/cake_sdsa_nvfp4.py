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

JIT specs of the SDSA NVFP4 core-attention kernels of the Cake backend
(``flashinfer.cake_sdsa_nvfp4``): one module per target, each with the kernels
tuned on that GPU.
"""

import functools

from . import env as jit_env
from .core import (
    JitSpec,
    gen_jit_spec,
    sm100a_nvcc_flags,
    sm103a_nvcc_flags,
    sm107a_nvcc_flags,
)

# Compile units of each module, relative to csrc/cake_sdsa_nvfp4/<target>/.
_SOURCES = {
    "sm100": (
        "binding.cu",
        "mtp0/main.cu",
        "small/main.cu",
        "large/main.cu",
    ),
    "sm103": (
        "binding.cu",
        "mtp0/main.cu",
        "large/main.cu",
        "prefill/main.cu",
    ),
}
# sm107 (VR200) builds the sm103 kernel sources with the sm_107a flags.
_SOURCE_DIR = {"sm100": "sm100", "sm103": "sm103", "sm107": "sm103"}
_SOURCES["sm107"] = _SOURCES["sm103"]
_NVCC_FLAGS = {
    "sm100": sm100a_nvcc_flags,
    "sm103": sm103a_nvcc_flags,
    "sm107": sm107a_nvcc_flags,
}


@functools.cache
def gen_cake_sdsa_nvfp4_module(target: str) -> JitSpec:
    """Generate the JIT spec of one target's kernels (``"sm100"``, ``"sm103"`` or ``"sm107"``).

    The kernels use tcgen05 and are tuned for one GPU each, so a module is built
    for its own target whatever else the compilation context lists. They need
    the CUDA 13.4 assembler (common.cuh stops older ones with an error).
    """
    csrc_dir = jit_env.FLASHINFER_CSRC_DIR / "cake_sdsa_nvfp4" / _SOURCE_DIR[target]
    return gen_jit_spec(
        f"cake_sdsa_nvfp4_{target}a",
        [csrc_dir / source for source in _SOURCES[target]],
        extra_cuda_cflags=_NVCC_FLAGS[target],
        extra_ldflags=["-lcuda"],
    )


@functools.cache
def load_cake_sdsa_nvfp4_module(target: str):
    """Build or load one target's module."""
    return gen_cake_sdsa_nvfp4_module(target).build_and_load()


__all__ = ["gen_cake_sdsa_nvfp4_module", "load_cake_sdsa_nvfp4_module"]
