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

# Experimental backend "sm120_bf16_prefill" of
# ``flashinfer.sparse.qsa_sparse_paged_attention``: BF16 prefill batches on SM120,
# written in CuTe DSL for one attention shape (16 query heads, 2 KV heads, head
# dimension 256, page size 1088).
#
# - ``support``: the shape limits and argument checks (no kernel imports).
# - ``primitives``: the inline PTX helpers. Reasons: HANDWRITTEN_PTX.md.
# - ``prep``: the two kernels that plan the reads.
# - ``attention``: the attention kernel.
# - ``backend``: scratch buffers, compilation and the call.
#
# Importing this package imports none of its modules.
