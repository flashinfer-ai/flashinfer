# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for the paged-decode query/KV head mapping.

``BatchDecodeWithPagedKVCacheWrapper`` maps query head ``h`` to KV head
``h // group_size`` and launches one block per KV head.  A non-divisible pair
used to leave the trailing query heads unwritten in ``out`` and ``lse``.
These tests pin the rejection to the Python entry points, so they run without
a CUDA device and without compiling a kernel.
"""

import pytest
import torch

from flashinfer._decode_head_validation import validate_gqa_head_counts
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper


@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads,group_size",
    [(1, 1, 1), (8, 4, 2), (32, 8, 4), (33, 33, 1), (64, 2, 32)],
)
def test_divisible_heads_return_the_group_size(
    num_qo_heads, num_kv_heads, group_size
):
    assert validate_gqa_head_counts(num_qo_heads, num_kv_heads) == group_size


@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads",
    [(33, 16), (7, 4), (16, 0), (0, 4), (-8, 4), (8, -4)],
)
def test_non_divisible_or_non_positive_heads_are_rejected(
    num_qo_heads, num_kv_heads
):
    with pytest.raises(ValueError, match="positive multiple of num_kv_heads"):
        validate_gqa_head_counts(num_qo_heads, num_kv_heads)


def make_bare_wrapper(kv_layout="NHD"):
    """A wrapper with just enough state for the Python guards to run."""
    wrapper = object.__new__(BatchDecodeWithPagedKVCacheWrapper)
    wrapper._kv_layout = kv_layout
    wrapper._batch_invariant = None
    wrapper._float_workspace_buffer = torch.zeros(1024, dtype=torch.uint8)
    wrapper._int_workspace_buffer = torch.zeros(1024, dtype=torch.uint8)
    return wrapper


@pytest.mark.parametrize("num_qo_heads,num_kv_heads", [(33, 16), (16, 0)])
def test_plan_rejects_before_touching_the_page_table(
    num_qo_heads, num_kv_heads
):
    wrapper = make_bare_wrapper()
    indptr = torch.tensor([0, 1, 2], dtype=torch.int32)
    indices = torch.tensor([0, 1], dtype=torch.int32)
    last_page_len = torch.tensor([16, 16], dtype=torch.int32)

    with pytest.raises(ValueError, match="positive multiple of num_kv_heads"):
        wrapper._plan_impl(
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            256,
            16,
        )
    # The failed plan must not publish a head count for run() to trust.
    assert not hasattr(wrapper, "_num_qo_heads")


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_run_rejects_a_non_divisible_runtime_cache(kv_layout):
    wrapper = make_bare_wrapper(kv_layout)
    page_size = 16
    q = torch.zeros(1, 8, 64, dtype=torch.float16)
    if kv_layout == "NHD":
        cache = torch.zeros(4, page_size, 3, 64, dtype=torch.float16)
    else:
        cache = torch.zeros(4, 3, page_size, 64, dtype=torch.float16)

    with pytest.raises(ValueError, match="positive multiple of num_kv_heads"):
        wrapper.run(q, (cache, cache), enable_pdl=False)
