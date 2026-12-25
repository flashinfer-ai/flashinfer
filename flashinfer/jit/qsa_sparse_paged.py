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
from .core import JitSpec, current_compilation_context, gen_jit_spec


def gen_qsa_sparse_paged_module() -> JitSpec:
    # SM80 instructions only (cp.async, mma.sync), so one build serves SM80 through SM90 and
    # SM12x, which has the same ~100 KB of shared memory per SM as SM86 and SM89.
    # The "_v2" name separates this binding (optional gate, ``ctas_per_sm(kv_format, has_gate)``)
    # from the AOT artifacts of the earlier "qsa_sparse_paged_attention" ABI, which a loader
    # would otherwise pick first and call with the new signatures.
    return gen_jit_spec(
        "qsa_sparse_paged_attention_v2",
        [
            jit_env.FLASHINFER_CSRC_DIR / "qsa_sparse_paged.cu",
            jit_env.FLASHINFER_CSRC_DIR / "qsa_sparse_paged_jit_binding.cu",
        ],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[8, 9, 12]
        ),
    )


def gen_qsa_sparse_paged_sm90_nvfp4_module() -> JitSpec:
    # Uses SM90 stmatrix.trans; compiled only for SM90a.
    return gen_jit_spec(
        "qsa_sparse_paged_sm90_nvfp4",
        [
            jit_env.FLASHINFER_CSRC_DIR / "qsa_sparse_paged_sm90_nvfp4.cu",
            jit_env.FLASHINFER_CSRC_DIR / "qsa_sparse_paged_sm90_nvfp4_jit_binding.cu",
        ],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[9]
        ),
    )
