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
"""Generated program of the BF16 lm_head GEMM logits = hidden @ W^T on sm_107a (hidden the
[tokens, K] BF16 activations, W the [T, K] BF16 vocabulary weights, both K-major; FP32
accumulation; bfloat16 output, tokens-major): one launch over both dies' shards of a W
homed on the two dies of the device, each cluster taking its tiles from its die's claim
counters first. The host module ``flashinfer.gemm.cake_bf16_lm_head_gemm`` routes the
cells of its table of ``mm_bf16`` on a homed W to the program, computes the grid and
launches it; every other call keeps the API's other backends.

Generated file: every value below is derived from the exported sources and checked
against them; do not edit.
"""

from __future__ import annotations

from . import cake_program
from .core import JitSpec

N16_P2_M128_DOMAIN = cake_program.CakeProgram(
    name="cake_bf16_lm_head_gemm_f4b16b87aae062777089",
    operator_dir="cake_bf16_lm_head_gemm",
    kernel="kernel_cake_bf16_lm_head_gemm_f4b16b87aae062777089",
    sources=(
        "cake_bf16_lm_head_gemm_f4b16b87aae062777089_kernel.cu",
        "cake_bf16_lm_head_gemm_f4b16b87aae062777089_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "B",
        "C",
        "M",
        "N",
        "K",
        "L",
        "M0",
        "A0",
        "counters0",
        "A1",
        "counters1",
        "sm_table",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=("B", "C", "A0", "counters0", "A1", "counters1"),
    block=(256, 1, 1),
    cluster=(4, 1, 1),
    dynamic_smem_bytes=283776,
    use_pdl=False,
    cooperative=False,
    needs_device_linking=False,
)

PROGRAMS: tuple[cake_program.CakeProgram, ...] = (N16_P2_M128_DOMAIN,)


def aot_specs(target: str) -> tuple[JitSpec, ...]:
    """JIT specs of every program shipping ``target``, for the ahead-of-time build."""
    return cake_program.aot_specs(PROGRAMS, target)


__all__ = ["N16_P2_M128_DOMAIN", "PROGRAMS", "aot_specs"]
