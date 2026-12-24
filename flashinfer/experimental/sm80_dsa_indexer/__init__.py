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

"""SM8x backend of :func:`flashinfer.dsa_indexer.dsa_indexer_logits`: the FP8
(e4m3) eight-head indexer scores with head weights and per-key scales on
``mma.sync`` fp16 tensor cores (Ampere, Ada)."""

from ._api import (  # noqa: F401
    dsa_indexer_logits,
    dsa_indexer_logits_paged,
)
