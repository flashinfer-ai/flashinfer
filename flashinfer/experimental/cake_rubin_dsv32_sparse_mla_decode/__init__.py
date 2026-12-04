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

# Experimental Cake backend: the DeepSeek-V3.2 static sparse MLA decode on
# Rubin (SM107), 128 heads, E4M3 or BF16 query and paged latent cache, BF16
# output.  The public entry point is
# ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(...,
# sparse_mla_top_k=K, backend="cake")``, which routes here on compute
# capability 10.7; the host plan, launch sequence, registry and generated
# sources live here.

from .cake_backend import (
    Route,
    is_supported,
    plan,
    route,
    rubin_dsv32_sparse_mla_decode,
    unsupported_reason,
    workspace_bytes,
)
from .cake_jit import ARCH_BY_CAPABILITY, ARCHES

__all__ = [
    "ARCHES",
    "ARCH_BY_CAPABILITY",
    "Route",
    "is_supported",
    "plan",
    "route",
    "rubin_dsv32_sparse_mla_decode",
    "unsupported_reason",
    "workspace_bytes",
]
