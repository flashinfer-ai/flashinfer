"""
Copyright (c) 2023-2026 by FlashInfer team.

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

"""Head-count contracts shared by the paged-decode entry points.

Batch decode maps query head ``h`` to KV head ``h // group_size`` and launches
one block per KV head with ``group_size`` query rows each.  A pair that is not
divisible therefore leaves ``num_qo_heads % num_kv_heads`` trailing query heads
unwritten in ``out`` and ``lse`` instead of failing.  Keep the check in one
place so ``plan()``, ``workspace_size()`` and ``run()`` reject the same shapes
before any backend is selected or any workspace is sized.
"""


def validate_gqa_head_counts(num_qo_heads: int, num_kv_heads: int) -> int:
    """Return the GQA group size for a paged-decode plan.

    Parameters
    ----------
    num_qo_heads : int
        Number of query/output heads.
    num_kv_heads : int
        Number of key/value heads.

    Returns
    -------
    int
        ``num_qo_heads // num_kv_heads``.

    Raises
    ------
    ValueError
        If either count is not positive or ``num_qo_heads`` is not a multiple
        of ``num_kv_heads``.  Those shapes cannot be mapped onto the decode
        grid and used to leave trailing query heads unwritten.
    """
    num_qo_heads = int(num_qo_heads)
    num_kv_heads = int(num_kv_heads)
    if num_kv_heads <= 0 or num_qo_heads <= 0 or num_qo_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_qo_heads ({num_qo_heads}) must be a positive multiple of "
            f"num_kv_heads ({num_kv_heads})."
        )
    return num_qo_heads // num_kv_heads
