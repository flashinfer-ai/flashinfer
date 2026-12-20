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
from .core import JitSpec, gen_jit_spec, current_compilation_context

DSA_INDEXER_SM80_SUPPORTED_MAJOR_VERSIONS = (8,)


def gen_dsa_indexer_sm80_module() -> JitSpec:
    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=list(DSA_INDEXER_SM80_SUPPORTED_MAJOR_VERSIONS)
    )
    return gen_jit_spec(
        "dsa_indexer_sm80",
        [
            jit_env.FLASHINFER_CSRC_DIR / "dsa_indexer_sm80" / name
            for name in ("dsa_indexer_sm80_ragged.cu", "dsa_indexer_sm80_paged.cu")
        ],
        extra_cuda_cflags=nvcc_flags + ["-lineinfo"],
        use_fast_math=False,
    )
