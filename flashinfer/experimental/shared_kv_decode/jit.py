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

import functools
from pathlib import Path

from ...jit import env as jit_env
from ...jit.core import gen_jit_spec


@functools.cache
def get_shared_kv_decode_module():
    sources = Path(__file__).parent / "csrc"
    if not (sources / "plan.cu").is_file():
        raise RuntimeError(
            "Shared paged decode needs experimental CUDA sources. "
            "Install FlashInfer from source or use a nightly wheel with kernel sources."
        )
    return gen_jit_spec(
        "shared_kv_decode",
        [sources / "plan.cu", sources / "decode.cu"],
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
    ).build_and_load()
