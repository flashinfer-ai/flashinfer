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

# JIT spec of the SM90 NVFP4 paged decode and append kernels. JIT-only: experimental modules are never registered
# in flashinfer/aot.py.

from __future__ import annotations

from pathlib import Path

from ...jit.core import JitSpec, gen_jit_spec, sm90a_nvcc_flags

_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = ("sm90_nvfp4_binding.cu",)


def gen_sm90_nvfp4_decode_module() -> JitSpec:
    """JIT spec of the paged decode and split-merge kernels (one library, ``sm_90a`` only).

    The kernels use ``wgmma``, ``cp.async.bulk`` and ``cvt.rn.f16x2.e4m3x2``, so they are built for ``sm_90a``
    alone. Fast math stays at the FlashInfer default (on).
    """
    return gen_jit_spec(
        "sm90_nvfp4_decode",
        [_CSRC / name for name in _SOURCES],
        extra_cuda_cflags=list(sm90a_nvcc_flags),
        extra_include_paths=[_CSRC],
    )
