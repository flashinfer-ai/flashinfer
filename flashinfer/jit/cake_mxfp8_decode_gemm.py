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
"""Generated programs of the MXFP8 decode GEMM C = fp16((A SFA) (B SFB)^T) on sm_107a (A
the [M, K] E4M3 tokens, B the [N, K] E4M3 weights, both K-major; UE8M0 scales per 32 K
in the 128x4 swizzled layout; FP32 accumulation; float16 output): one program per build
of the token tile, the in-cluster K split and the ring depth, and the locality-domain
twins of two of them, which read a weight homed on the two dies of the device. The host
module ``flashinfer.gemm.cake_mxfp8_decode_gemm`` routes the cells of its table of
``mm_mxfp8(out_dtype=torch.float16)`` to a program, computes the grid and launches it;
every other call keeps the API's other backends.

Generated file: every value below is derived from the exported sources and checked
against them; do not edit.
"""

from __future__ import annotations

from . import cake_program
from .core import JitSpec

T16_K3_S17 = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_a0cd38ad9cdcf24b9cf8",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_a0cd38ad9cdcf24b9cf8",
    sources=(
        "cake_mxfp8_decode_gemm_a0cd38ad9cdcf24b9cf8_kernel.cu",
        "cake_mxfp8_decode_gemm_a0cd38ad9cdcf24b9cf8_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "SFA", "SFB", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "SFA", "SFB", "C"),
    block=(320, 1, 1),
    cluster=(6, 1, 1),
    dynamic_smem_bytes=322560,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

T16_K4_S17 = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_3102a2bb090d57e0adb2",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_3102a2bb090d57e0adb2",
    sources=(
        "cake_mxfp8_decode_gemm_3102a2bb090d57e0adb2_kernel.cu",
        "cake_mxfp8_decode_gemm_3102a2bb090d57e0adb2_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "SFA", "SFB", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "SFA", "SFB", "C"),
    block=(320, 1, 1),
    cluster=(8, 1, 1),
    dynamic_smem_bytes=320512,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

T64_K3_S14 = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_be1ffe35f0353666d288",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_be1ffe35f0353666d288",
    sources=(
        "cake_mxfp8_decode_gemm_be1ffe35f0353666d288_kernel.cu",
        "cake_mxfp8_decode_gemm_be1ffe35f0353666d288_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "SFA", "SFB", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "SFA", "SFB", "C"),
    block=(320, 1, 1),
    cluster=(6, 1, 1),
    dynamic_smem_bytes=326656,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

T64_K4_S14 = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_3ac8c9d83b35df84ec3d",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_3ac8c9d83b35df84ec3d",
    sources=(
        "cake_mxfp8_decode_gemm_3ac8c9d83b35df84ec3d_kernel.cu",
        "cake_mxfp8_decode_gemm_3ac8c9d83b35df84ec3d_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "SFA", "SFB", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "SFA", "SFB", "C"),
    block=(320, 1, 1),
    cluster=(8, 1, 1),
    dynamic_smem_bytes=326656,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

T128_K3_S11 = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_c0cbd28f585d84234ceb",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_c0cbd28f585d84234ceb",
    sources=(
        "cake_mxfp8_decode_gemm_c0cbd28f585d84234ceb_kernel.cu",
        "cake_mxfp8_decode_gemm_c0cbd28f585d84234ceb_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=("A", "B", "SFA", "SFB", "C", "M", "N", "K", "grid_x", "grid_y", "grid_z"),
    tensors=("A", "B", "SFA", "SFB", "C"),
    block=(320, 1, 1),
    cluster=(6, 1, 1),
    dynamic_smem_bytes=327680,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

T16_K3_S17_DOMAIN = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_528752fdc36f62415b66",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_528752fdc36f62415b66",
    sources=(
        "cake_mxfp8_decode_gemm_528752fdc36f62415b66_kernel.cu",
        "cake_mxfp8_decode_gemm_528752fdc36f62415b66_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=(
        "A",
        "SFA",
        "C",
        "M",
        "N",
        "K",
        "N0",
        "B0",
        "SFB0",
        "counters0",
        "B1",
        "SFB1",
        "counters1",
        "sm_table",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=("A", "SFA", "C", "B0", "SFB0", "counters0", "B1", "SFB1", "counters1"),
    block=(320, 1, 1),
    cluster=(6, 1, 1),
    dynamic_smem_bytes=322688,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

T64_K3_S14_DOMAIN = cake_program.CakeProgram(
    name="cake_mxfp8_decode_gemm_9a1df8eff08f5a3ad1a1",
    operator_dir="cake_mxfp8_decode_gemm",
    kernel="kernel_cake_mxfp8_decode_gemm_9a1df8eff08f5a3ad1a1",
    sources=(
        "cake_mxfp8_decode_gemm_9a1df8eff08f5a3ad1a1_kernel.cu",
        "cake_mxfp8_decode_gemm_9a1df8eff08f5a3ad1a1_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=(
        "A",
        "SFA",
        "C",
        "M",
        "N",
        "K",
        "N0",
        "B0",
        "SFB0",
        "counters0",
        "B1",
        "SFB1",
        "counters1",
        "sm_table",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=("A", "SFA", "C", "B0", "SFB0", "counters0", "B1", "SFB1", "counters1"),
    block=(320, 1, 1),
    cluster=(6, 1, 1),
    dynamic_smem_bytes=326784,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

PROGRAMS: tuple[cake_program.CakeProgram, ...] = (
    T16_K3_S17,
    T16_K4_S17,
    T64_K3_S14,
    T64_K4_S14,
    T128_K3_S11,
    T16_K3_S17_DOMAIN,
    T64_K3_S14_DOMAIN,
)


def aot_specs(target: str) -> tuple[JitSpec, ...]:
    """JIT specs of every program shipping ``target``, for the ahead-of-time build."""
    return cake_program.aot_specs(PROGRAMS, target)


__all__ = [
    "T16_K3_S17",
    "T16_K4_S17",
    "T64_K3_S14",
    "T64_K4_S14",
    "T128_K3_S11",
    "T16_K3_S17_DOMAIN",
    "T64_K3_S14_DOMAIN",
    "PROGRAMS",
    "aot_specs",
]
