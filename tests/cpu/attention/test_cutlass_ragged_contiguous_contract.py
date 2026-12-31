# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the dense output strides used by CUTLASS ragged prefill."""

from functools import partial
from unittest.mock import Mock

import pytest
import torch

import flashinfer.prefill as fp

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def cutlass(monkeypatch):
    module = Mock()
    workspace = Mock(return_value=torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(fp, "_get_cache_buf", workspace)
    monkeypatch.setattr(fp, "get_fmha_module", lambda *args: module)
    return module.run, workspace


@pytest.fixture(params=["direct", "wrapper"])
def run(request):
    q = torch.empty(4, 4, 16, dtype=torch.bfloat16)
    ptr = torch.tensor([0, len(q)], dtype=torch.int32)
    plan = [ptr] * 4
    if request.param == "direct":
        return partial(fp.fmha_varlen, q, q, q, ptr, ptr, plan_info=plan)

    # Supply planned metadata without constructing a CUDA workspace.
    cls = fp.BatchPrefillWithRaggedKVCacheWrapper
    wrapper = cls.__new__(cls)
    wrapper._backend = "cutlass"
    wrapper._batch_invariant = None
    wrapper._cached_q_data_type = wrapper._cached_kv_data_type = q.dtype
    wrapper._qo_indptr_last = wrapper._max_qo_len = len(q)
    wrapper._qo_indptr_buf = wrapper._kv_indptr_buf = ptr
    wrapper._plan_info = plan
    wrapper._causal = False
    wrapper._window_left = -1
    wrapper._logits_soft_cap = wrapper._sm_scale = None
    wrapper._rope_scale = wrapper._rope_theta = None
    return partial(wrapper.run, q, q, q, enable_pdl=False)


@pytest.mark.parametrize(
    "name,return_lse", [("out", False), ("lse", True), ("lse", False)]
)
def test_rejects_strided_buffer_before_dispatch(cutlass, run, name, return_lse):
    launch, workspace = cutlass
    buf = (
        torch.empty(4, 8, 16, dtype=torch.bfloat16)
        if name == "out"
        else torch.empty(4, 8)
    )
    view = buf[:, :4]
    assert not view.is_contiguous()

    with pytest.raises(
        ValueError, match=f"{name} must be contiguous for the cutlass backend"
    ):
        run(**{name: view}, return_lse=return_lse)
    launch.assert_not_called()
    workspace.assert_not_called()


def test_preserves_contiguous_buffers(cutlass, run):
    launch, _ = cutlass
    out = torch.empty(5, 4, 16, dtype=torch.bfloat16)[1:]
    lse = torch.empty(5, 4)[1:]
    result, stats = run(out=out, lse=lse, return_lse=True)

    launch.assert_called_once()
    assert launch.call_args.args[10] is result is out
    assert launch.call_args.args[11] is stats is lse


@pytest.mark.parametrize("n", [0, 4, 129])
def test_fmha_varlen_allocates_contiguous_buffers(cutlass, n):
    launch, _ = cutlass
    q = torch.empty(n, 4, 16, dtype=torch.bfloat16)
    ptr = torch.tensor([0, n], dtype=torch.int32)
    out, lse = fp.fmha_varlen(q, q, q, ptr, ptr, plan_info=[ptr] * 4, return_lse=True)

    launch.assert_called_once()
    assert launch.call_args.args[10] is out
    assert launch.call_args.args[11] is lse
    # Slicing off the leading padding preserves contiguity even when n == 0.
    assert out.shape == q.shape and out.is_contiguous()
    assert lse.shape == q.shape[:2] and lse.is_contiguous()
