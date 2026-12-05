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

import functools
from pathlib import Path

_CSRC = Path(__file__).resolve().parent / "csrc"


@functools.cache
def get_sm90_ssd_module():
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    nvcc_flags = current_compilation_context.get_nvcc_flags_list(
        supported_major_versions=[9]
    )
    return gen_jit_spec(
        "sm90_ssd_combined",
        [_CSRC / "binding.cu"],
        extra_cuda_cflags=[*nvcc_flags, "-O3"],
        extra_ldflags=["-lcuda"],
        extra_include_paths=[_CSRC],
        use_fast_math=False,  # Exact IEEE FP32 for log1pf/div/cumsum; hot decays use exp2f(x*log2e).
    ).build_and_load()
