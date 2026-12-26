# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""`run()` must reject head counts that differ from the ones used by `plan()`.

The split-KV workspace offsets are sized from the planned head counts, so a
larger runtime head count would walk past the partial-output region.  These
tests exercise the Python guard with CPU tensors and a wrapper whose plan state
is populated directly; they do not execute a CUDA kernel.
"""

import pytest
import torch

from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper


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
    kv = torch.zeros(16, 16, 16, 256, dtype=torch.float16)

    with pytest.raises(ValueError, match="planned num_kv_heads"):
        wrapper.run(q, (kv, kv), enable_pdl=False)


def test_run_does_not_report_a_head_mismatch_when_shapes_match():
    wrapper = make_wrapper()
    q = torch.zeros(1, 8, 256, dtype=torch.float16)
    kv = torch.zeros(16, 16, 4, 256, dtype=torch.float16)

    # A matching plan state must reach the existing validation beyond the new
    # guard; the deliberately incomplete wrapper then fails there.
    with pytest.raises(Exception) as excinfo:
        wrapper.run(q, (kv, kv), enable_pdl=False)
    assert "num_qo_heads" not in str(excinfo.value)
    assert "num_kv_heads" not in str(excinfo.value)
