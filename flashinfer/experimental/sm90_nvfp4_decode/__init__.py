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

# Experimental SM90 (Hopper) paged decode over an NVFP4 KV cache in a write-time permuted page layout. The public
# entry point is ``flashinfer.decode.sm90_nvfp4_batch_decode_with_kv_cache``; kernels, the page layout (with a
# reference packer in ``layout.py``), validation and JIT registration live in this package. See README.md
# (tracking issue: TBD).
