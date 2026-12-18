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

Experimental vocabulary heads for SM100 that return the ordered top-k of
``hidden @ weight.T``: a selective head that does not score every token
(``flashinfer.gemm.selective_refinement_head``) and a dense head with a
grouped top-k (``flashinfer.gemm.dense_topk_head``). See README.md in this
directory.
"""

from .api import SelectiveRefinementHead, TopKHeadResult
from .dense import DenseTopKHead

__all__ = ["DenseTopKHead", "SelectiveRefinementHead", "TopKHeadResult"]
