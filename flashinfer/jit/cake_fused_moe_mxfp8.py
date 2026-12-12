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
"""Generated programs of the Blackwell SM-capped MXFP8 routed MoE route (FC1 stateless
StaticPersistent SwiGLU / clamped SwiGLU, FC2 resident down-projection, and vectorized
BF16 finalize) on trtllm_gen_routing metadata for sm_100a and sm_103a. The host module
``flashinfer.fused_moe.cake_mxfp8`` selects the token tile (8, 16 or 32), caps the 1D
grid to ``min(num_sms, grid_m * max_tiles)`` CTAs and launches the chain with
programmatic dependent launch.

Generated file: every value below is derived from the exported sources and checked
against them; do not edit.
"""

from __future__ import annotations

from . import cake_program
from .core import JitSpec

FC1_N8 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_c0246a26b8db6b4a9d72",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_c0246a26b8db6b4a9d72",
    sources=(
        "cake_fused_moe_mxfp8_c0246a26b8db6b4a9d72_kernel.cu",
        "cake_fused_moe_mxfp8_c0246a26b8db6b4a9d72_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "SFC",
        "route_map",
        "tile_expert",
        "tile_mn_limit",
        "num_non_exiting_ctas",
        "clamp_limit",
        "act_alpha",
        "act_beta",
        "M_out",
        "K",
        "grid_m",
        "max_tiles",
        "K_tiles",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "SFC",
        "route_map",
        "tile_expert",
        "tile_mn_limit",
        "num_non_exiting_ctas",
        "clamp_limit",
        "act_alpha",
        "act_beta",
    ),
    block=(512, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=217472,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FC1_N16 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_857c121606d0136b3369",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_857c121606d0136b3369",
    sources=(
        "cake_fused_moe_mxfp8_857c121606d0136b3369_kernel.cu",
        "cake_fused_moe_mxfp8_857c121606d0136b3369_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "SFC",
        "route_map",
        "tile_expert",
        "tile_mn_limit",
        "num_non_exiting_ctas",
        "clamp_limit",
        "act_alpha",
        "act_beta",
        "M_out",
        "K",
        "grid_m",
        "max_tiles",
        "K_tiles",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "SFC",
        "route_map",
        "tile_expert",
        "tile_mn_limit",
        "num_non_exiting_ctas",
        "clamp_limit",
        "act_alpha",
        "act_beta",
    ),
    block=(640, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=192640,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FC1_N32 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_ad90c4780bffe66dbf35",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_ad90c4780bffe66dbf35",
    sources=(
        "cake_fused_moe_mxfp8_ad90c4780bffe66dbf35_kernel.cu",
        "cake_fused_moe_mxfp8_ad90c4780bffe66dbf35_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "SFC",
        "route_map",
        "tile_expert",
        "tile_mn_limit",
        "num_non_exiting_ctas",
        "clamp_limit",
        "act_alpha",
        "act_beta",
        "M_out",
        "K",
        "grid_m",
        "max_tiles",
        "K_tiles",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "SFC",
        "route_map",
        "tile_expert",
        "tile_mn_limit",
        "num_non_exiting_ctas",
        "clamp_limit",
        "act_alpha",
        "act_beta",
    ),
    block=(640, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=172544,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FC2_N8 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_08eb5fa8eccdb60a7304",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_08eb5fa8eccdb60a7304",
    sources=(
        "cake_fused_moe_mxfp8_08eb5fa8eccdb60a7304_kernel.cu",
        "cake_fused_moe_mxfp8_08eb5fa8eccdb60a7304_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "tile_expert",
        "tile_mn_limit",
        "num_tiles",
        "work_counter",
        "grid_m",
        "max_tiles",
        "K_tiles",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "tile_expert",
        "tile_mn_limit",
        "num_tiles",
        "work_counter",
    ),
    block=(512, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=147072,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FC2_N16 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_43cdb2e1277e8b495b8e",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_43cdb2e1277e8b495b8e",
    sources=(
        "cake_fused_moe_mxfp8_43cdb2e1277e8b495b8e_kernel.cu",
        "cake_fused_moe_mxfp8_43cdb2e1277e8b495b8e_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "tile_expert",
        "tile_mn_limit",
        "num_tiles",
        "work_counter",
        "grid_m",
        "max_tiles",
        "K_tiles",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "tile_expert",
        "tile_mn_limit",
        "num_tiles",
        "work_counter",
    ),
    block=(512, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=119296,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FC2_N32 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_a6bd03bf1be94d035424",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_a6bd03bf1be94d035424",
    sources=(
        "cake_fused_moe_mxfp8_a6bd03bf1be94d035424_kernel.cu",
        "cake_fused_moe_mxfp8_a6bd03bf1be94d035424_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "tile_expert",
        "tile_mn_limit",
        "num_tiles",
        "work_counter",
        "grid_m",
        "max_tiles",
        "K_tiles",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "A",
        "B",
        "SFA",
        "SFB",
        "C",
        "tile_expert",
        "tile_mn_limit",
        "num_tiles",
        "work_counter",
    ),
    block=(512, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=136064,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FINALIZE_VEC_BF16 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_1503bb231ca9ca5d7f5f",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_1503bb231ca9ca5d7f5f",
    sources=(
        "cake_fused_moe_mxfp8_1503bb231ca9ca5d7f5f_kernel.cu",
        "cake_fused_moe_mxfp8_1503bb231ca9ca5d7f5f_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "in_ptr",
        "expert_weights",
        "out_ptr",
        "expanded_idx_to_permuted_idx",
        "hidden_dim",
        "hidden_dim_padded",
        "num_tokens",
        "top_k",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=("in_ptr", "expert_weights", "out_ptr", "expanded_idx_to_permuted_idx"),
    block=(256, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=0,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

FINALIZE_VEC_F32 = cake_program.CakeProgram(
    name="cake_fused_moe_mxfp8_dd56e9f31d7e76182043",
    operator_dir="cake_fused_moe_mxfp8",
    kernel="kernel_cake_fused_moe_mxfp8_dd56e9f31d7e76182043",
    sources=(
        "cake_fused_moe_mxfp8_dd56e9f31d7e76182043_kernel.cu",
        "cake_fused_moe_mxfp8_dd56e9f31d7e76182043_binding.cu",
    ),
    targets=("sm_100a", "sm_103a"),
    compile_options=(("sm_100a", ("--fmad=true",)), ("sm_103a", ("--fmad=true",))),
    args=(
        "in_ptr",
        "expert_weights",
        "out_ptr",
        "expanded_idx_to_permuted_idx",
        "hidden_dim",
        "hidden_dim_padded",
        "num_tokens",
        "top_k",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=("in_ptr", "expert_weights", "out_ptr", "expanded_idx_to_permuted_idx"),
    block=(256, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=0,
    use_pdl=True,
    cooperative=False,
    needs_device_linking=False,
)

PROGRAMS: tuple[cake_program.CakeProgram, ...] = (
    FC1_N8,
    FC1_N16,
    FC1_N32,
    FC2_N8,
    FC2_N16,
    FC2_N32,
    FINALIZE_VEC_BF16,
    FINALIZE_VEC_F32,
)


def aot_specs(target: str) -> tuple[JitSpec, ...]:
    """JIT specs of every program shipping ``target``, for the ahead-of-time build."""
    return cake_program.aot_specs(PROGRAMS, target)


__all__ = [
    "FC1_N8",
    "FC1_N16",
    "FC1_N32",
    "FC2_N8",
    "FC2_N16",
    "FC2_N32",
    "FINALIZE_VEC_BF16",
    "FINALIZE_VEC_F32",
    "PROGRAMS",
    "aot_specs",
]
