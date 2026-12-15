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
"""Generated programs of the DeepSeek-V3.2 static sparse MLA decode on Rubin (SM107): 128
heads, an E4M3 or BF16 query and paged latent cache read through top-k row indices, BF16
output. Six decode programs (whole or split tokens, the cluster-merged split forms and
the persistent forms) and the split merge, each for sm_107a.

The host module
``flashinfer.experimental.cake_rubin_dsv32_sparse_mla_decode.cake_backend`` plans a
call, selects the programs and launches them; each decode binding also exports
``max_active_clusters``, its occupancy query.

Generated file: every value below is derived from the exported sources and checked
against them; do not edit.
"""

from __future__ import annotations

from . import cake_program
from .core import JitSpec

SPLIT_E4M3 = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_cd8f3c094ebe5b25c1b7_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
        "scale_log2",
        "topk",
        "index_stride",
        "seq_q",
        "num_splits",
        "num_whole",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
    ),
    block=(512, 1, 1),
    cluster=(2, 1, 1),
    dynamic_smem_bytes=212992,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

SPLIT_E4M3_DSM8 = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_8d4177bac6e7a73d84b5_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
        "scale_log2",
        "topk",
        "index_stride",
        "seq_q",
        "num_splits",
        "num_whole",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
    ),
    block=(512, 1, 1),
    cluster=(16, 1, 1),
    dynamic_smem_bytes=212992,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

SPLIT_E4M3_DSM2 = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
        "scale_log2",
        "topk",
        "index_stride",
        "seq_q",
        "num_splits",
        "num_whole",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
    ),
    block=(512, 1, 1),
    cluster=(4, 1, 1),
    dynamic_smem_bytes=212992,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

SPLIT_BF16_DSM8 = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_36b6532b68db0d2020e9_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
        "scale_log2",
        "topk",
        "index_stride",
        "seq_q",
        "num_splits",
        "num_whole",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "tmap_q",
        "tmap_kv",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
    ),
    block=(512, 1, 1),
    cluster=(16, 1, 1),
    dynamic_smem_bytes=327680,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

PERSISTENT_E4M3 = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_2a67b80339006154fdbc_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "tmap_q",
        "tmap_kv",
        "tmap_o",
        "tmap_po",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
        "scale_log2",
        "topk",
        "index_stride",
        "seq_q",
        "num_splits",
        "num_whole",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "tmap_q",
        "tmap_kv",
        "tmap_o",
        "tmap_po",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
    ),
    block=(512, 1, 1),
    cluster=(2, 1, 1),
    dynamic_smem_bytes=230400,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

PERSISTENT_BF16 = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_964879aa80a35ca9787d_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ("--use_fast_math", "--fmad=true")),),
    args=(
        "tmap_q",
        "tmap_kv",
        "tmap_o",
        "tmap_po",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
        "scale_log2",
        "topk",
        "index_stride",
        "seq_q",
        "num_splits",
        "num_whole",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=(
        "tmap_q",
        "tmap_kv",
        "tmap_o",
        "tmap_po",
        "O",
        "partial_O",
        "partial_lse",
        "indices",
        "seq_lens_kv",
    ),
    block=(512, 1, 1),
    cluster=(2, 1, 1),
    dynamic_smem_bytes=327808,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

MERGE = cake_program.CakeProgram(
    name="cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504",
    operator_dir="cake_rubin_dsv32_sparse_mla_decode",
    kernel="kernel_cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504",
    sources=(
        "cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504_kernel.cu",
        "cake_rubin_dsv32_sparse_mla_decode_287705c955a540550504_binding.cu",
    ),
    targets=("sm_107a",),
    compile_options=(("sm_107a", ()),),
    args=(
        "partial_O",
        "partial_lse",
        "O",
        "num_heads",
        "num_splits",
        "enable_pdl",
        "grid_x",
        "grid_y",
        "grid_z",
    ),
    tensors=("partial_O", "partial_lse", "O"),
    block=(64, 1, 1),
    cluster=(1, 1, 1),
    dynamic_smem_bytes=0,
    use_pdl="runtime",
    cooperative=False,
    needs_device_linking=False,
)

PROGRAMS: tuple[cake_program.CakeProgram, ...] = (
    SPLIT_E4M3,
    SPLIT_E4M3_DSM8,
    SPLIT_E4M3_DSM2,
    SPLIT_BF16_DSM8,
    PERSISTENT_E4M3,
    PERSISTENT_BF16,
    MERGE,
)


def aot_specs(target: str) -> tuple[JitSpec, ...]:
    """JIT specs of every program shipping ``target``, for the ahead-of-time build."""
    return cake_program.aot_specs(PROGRAMS, target)


__all__ = [
    "SPLIT_E4M3",
    "SPLIT_E4M3_DSM8",
    "SPLIT_E4M3_DSM2",
    "SPLIT_BF16_DSM8",
    "PERSISTENT_E4M3",
    "PERSISTENT_BF16",
    "MERGE",
    "PROGRAMS",
    "aot_specs",
]
