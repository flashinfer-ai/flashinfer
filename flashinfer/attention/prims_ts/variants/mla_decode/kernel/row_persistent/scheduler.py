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

"""Row scheduling: per-row lengths and the row-id ring fed by cluster launch control."""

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
def next_row_id(k, cta, tok_ring, tok_full):
    """Row id of this CTA's k-th row: row 0 is its own block index; ring entry e holds the
    id of row e + 1 (``num_rows`` once cluster launch control has no CTA left to cancel)."""
    t = cta
    if k >= 1:
        e = k - 1
        cute.arch.mbarrier_wait(tok_full + e % TOK_RING, (e // TOK_RING) % 2)
        t = tok_ring[e % TOK_RING]
    return t


@cute.jit
def publish_next_row(k, live, clc_bar, clc_resp, num_rows, tok_ring, tok_full):
    """Scheduler warp, during row k: publish the id of row k + 1 from the CLC query issued a
    row earlier and, if it cancelled a CTA, query for row k + 2. Returns whether queries remain
    live. After a failed query none is issued, so none is pending when the CTA exits.

    The whole warp waits and reads the response (a one-lane spin would demote the gather
    loop's uniform registers); one lane issues the query and publishes the row."""
    row = cutlass.Int32(num_rows)
    if live != 0:
        cute.arch.mbarrier_wait(clc_bar, k % 2)
        first_cta, _, _, cancelled = cute.arch.clc_response(clc_resp)
        # The generic-proxy read of the response precedes the next query's async write.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cancelled != 0:
            row = first_cta
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
                cute.arch.issue_clc_query(clc_bar, clc_resp)
        else:
            live = cutlass.Int32(0)
    with cute.arch.elect_one():
        tok_ring[k % TOK_RING] = row
        cute.arch.mbarrier_arrive(tok_full + k % TOK_RING)
    return live
