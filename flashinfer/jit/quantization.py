"""
Copyright (c) 2025 by FlashInfer team.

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
from .core import JitSpec, gen_jit_spec


def gen_quantization_module() -> JitSpec:
    # Build without -use_fast_math so per_token_group_quant_8bit keeps IEEE
    # float32 subnormals when eps is small or zero; the other kernels in this
    # module (packbits, csf_scales) are integer-only.
    return gen_jit_spec(
        "quantization",
        [
            jit_env.FLASHINFER_CSRC_DIR / "quantization.cu",
            jit_env.FLASHINFER_CSRC_DIR / "csf_scales.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_quantization_binding.cu",
        ],
        use_fast_math=False,
    )
