# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""`run()` must reject head counts that differ from the ones used by `plan()`.

The split-KV workspace offsets are sized from the planned head counts, so a
larger runtime head count would walk past the partial-output region.  These
tests exercise the Python guard with CPU tensors and a wrapper whose plan state
is populated directly; they do not execute a CUDA kernel.
"""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper, fast_decode_plan


def make_wrapper(planned_qo_heads=8, planned_kv_heads=4, kv_layout="NHD"):
    wrapper = object.__new__(BatchDecodeWithPagedKVCacheWrapper)
    wrapper._kv_layout = kv_layout
    wrapper._num_qo_heads = planned_qo_heads
    wrapper._num_kv_heads = planned_kv_heads
    wrapper._batch_invariant = None
    return wrapper


def test_run_rejects_more_qo_heads_than_planned():
    wrapper = make_wrapper()
    q = torch.zeros(1, 32, 256, dtype=torch.float16)
    kv = torch.zeros(16, 16, 4, 256, dtype=torch.float16)

    with pytest.raises(ValueError, match="planned num_qo_heads"):
        wrapper.run(q, (kv, kv), enable_pdl=False)


def test_run_rejects_more_kv_heads_than_planned():
    wrapper = make_wrapper()
    q = torch.zeros(1, 8, 256, dtype=torch.float16)
    kv = torch.zeros(16, 16, 16, 256, dtype=torch.float16)

    with pytest.raises(ValueError, match="planned num_kv_heads"):
        wrapper.run(q, (kv, kv), enable_pdl=False)


def test_run_rejects_kv_head_mismatch_in_hnd_layout():
    wrapper = make_wrapper(kv_layout="HND")
    q = torch.zeros(1, 8, 256, dtype=torch.float16)
    kv = torch.zeros(16, 16, 4, 256, dtype=torch.float16)

    with pytest.raises(ValueError, match="planned num_kv_heads"):
        wrapper.run(q, (kv, kv), enable_pdl=False)


def test_run_rejects_only_v_cache_head_mismatch():
    wrapper = make_wrapper()
    q = torch.zeros(1, 8, 256, dtype=torch.float16)
    k = torch.zeros(1, 16, 4, 256, dtype=torch.float16)
    v = torch.zeros(1, 16, 8, 256, dtype=torch.float16)

    with pytest.raises(ValueError, match="v_cache.*planned num_kv_heads"):
        wrapper.run(q, (k, v), enable_pdl=False)


def assert_heads_match(wrapper, qo_heads, kv_heads):
    q = torch.zeros(1, qo_heads, 256, dtype=torch.float16)
    kv = torch.zeros(1, 16, kv_heads, 256, dtype=torch.float16)

    # The deliberately incomplete wrapper must reach the downstream dtype check.
    with pytest.raises(AttributeError, match="_cached_q_data_type"):
        wrapper.run(q, (kv, kv), enable_pdl=False)
    assert (wrapper._num_qo_heads, wrapper._num_kv_heads) == (qo_heads, kv_heads)


def test_run_accepts_matching_head_counts():
    assert_heads_match(make_wrapper(), 8, 4)


@pytest.mark.parametrize("use_tensor_cores", [False, True])
def test_fast_decode_plan_updates_head_counts_only_on_success(
    monkeypatch, use_tensor_cores
):
    wrapper = make_wrapper()
    wrapper.device = torch.device("cpu")
    wrapper._requested_backend = wrapper._backend = "fa2"
    wrapper._cudnn_auto = wrapper._use_cuda_graph = False
    wrapper._use_tensor_cores = use_tensor_cores
    wrapper._float_workspace_buffer = None
    wrapper._int_workspace_buffer = None
    wrapper._pin_memory_int_workspace_buffer = None
    wrapper._cached_module = Mock()
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.tensor([0], dtype=torch.int32)
    last_page_len = torch.tensor([16], dtype=torch.int32)

    fast_decode_plan(wrapper, indptr, indices, last_page_len, 32, 8, 256, 16)
    assert_heads_match(wrapper, 32, 8)

    wrapper._cached_module.plan.side_effect = RuntimeError("planning failed")
    with pytest.raises(RuntimeError, match="planning failed"):
        fast_decode_plan(wrapper, indptr, indices, last_page_len, 8, 4, 256, 16)
    assert_heads_match(wrapper, 32, 8)
