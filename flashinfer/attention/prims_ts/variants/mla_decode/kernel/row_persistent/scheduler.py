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

"""Row scheduling: per-row lengths and the row-id ring of the dynamic scheduler."""

import cutlass
import cutlass.cute as cute

from .config import TOK_RING


@cute.jit
def row_length(lengths, t, num_rows):
    """Live length of query row t (0 past the end)."""
    v = cutlass.Int32(0)
    if t < num_rows:
        v = lengths[t]
    return v


@cute.jit
def active_length(length, top_k):
    return max(0, min(top_k, length))


@cute.jit
def next_row_id(k, cta, grid, tok_ring, tok_full):
    """Token id of this CTA's k-th token (k >= 1). Tokens 0 and 1 are static (cta, cta + grid);
    later ones come from the dynamic scheduler: ring entry e holds the id of token e + 2."""
    t = cta + grid
    if k >= 2:
        e = k - 2
        cute.arch.mbarrier_wait(tok_full + e % TOK_RING, (e // TOK_RING) % 2)
        t = tok_ring[e % TOK_RING]
    return t
