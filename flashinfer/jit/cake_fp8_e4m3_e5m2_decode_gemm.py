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
"""Generated programs of the unscaled FP8 decode GEMM C = fp16(A B^T) on sm_107a (A the [M,
K] E4M3 tokens, B the [N, K] E5M2 weights, both K-major; FP32 accumulation; float16
output): one program per build of the single-CTA split-K, the CTA-pair and the CTA-pair
K=64 decode schedules. The host module
``flashinfer.gemm.cake_fp8_e4m3_e5m2_decode_gemm`` routes the cells of its table of
``mm_fp8(alpha=None, out_dtype=torch.float16)`` to a program, computes the grid and
launches it; every other call keeps the API's other backends.

Generated file: every value below is derived from the exported sources and checked
against them; do not edit.
"""

from __future__ import annotations

from . import cake_program
from .core import JitSpec

DECODE_T16_K8_S7 = cake_program.CakeProgram(
    name="cake_fp8_e4m3_e5m2_decode_gemm_791075c58b645e3107f6",
    operator_dir="cake_fp8_e4m3_e5m2_decode_gemm",
    kernel="kernel_cake_fp8_e4m3_e5m2_decode_gemm_791075c58b645e3107f6",
    sources=(
        "cake_fp8_e4m3_e5m2_decode_gemm_791075c58b645e3107f6_kernel.cu",
        "cake_fp8_e4m3_e5m2_decode_gemm_791075c58b645e3107f6_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "C"),
    block=(192, 1, 1),
    cluster=(8, 1, 1),
    dynamic_smem_bytes=137216,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

PAIR_T16_S28 = cake_program.CakeProgram(
    name="cake_fp8_e4m3_e5m2_decode_gemm_fdc4e5b011c468450b37",
    operator_dir="cake_fp8_e4m3_e5m2_decode_gemm",
    kernel="kernel_cake_fp8_e4m3_e5m2_decode_gemm_fdc4e5b011c468450b37",
    sources=(
        "cake_fp8_e4m3_e5m2_decode_gemm_fdc4e5b011c468450b37_kernel.cu",
        "cake_fp8_e4m3_e5m2_decode_gemm_fdc4e5b011c468450b37_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "C"),
    block=(192, 1, 1),
    cluster=(2, 1, 1),
    dynamic_smem_bytes=261120,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

PAIR_K64_T32_K3_S16 = cake_program.CakeProgram(
    name="cake_fp8_e4m3_e5m2_decode_gemm_b6d3e662f3cf5932e53e",
    operator_dir="cake_fp8_e4m3_e5m2_decode_gemm",
    kernel="kernel_cake_fp8_e4m3_e5m2_decode_gemm_b6d3e662f3cf5932e53e",
    sources=(
        "cake_fp8_e4m3_e5m2_decode_gemm_b6d3e662f3cf5932e53e_kernel.cu",
        "cake_fp8_e4m3_e5m2_decode_gemm_b6d3e662f3cf5932e53e_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "C"),
    block=(320, 1, 1),
    cluster=(6, 1, 1),
    dynamic_smem_bytes=308224,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

PROGRAMS: tuple[cake_program.CakeProgram, ...] = (
    DECODE_T16_K8_S7,
    PAIR_T16_S28,
    PAIR_K64_T32_K3_S16,
)


def aot_specs(target: str) -> tuple[JitSpec, ...]:
    """JIT specs of every program shipping ``target``, for the ahead-of-time build."""
    return cake_program.aot_specs(PROGRAMS, target)


__all__ = [
    "DECODE_T16_K8_S7",
    "PAIR_T16_S28",
    "PAIR_K64_T32_K3_S16",
    "PROGRAMS",
    "aot_specs",
]
