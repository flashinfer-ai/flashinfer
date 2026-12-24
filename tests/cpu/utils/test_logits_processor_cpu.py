"""CPU unit tests for logits_processor TaggedTensor and Compiler fusion."""

from __future__ import annotations

import warnings

import pytest
import torch

from flashinfer.logits_processor import (
    Compiler,
    FusionRule,
    Op,
    TaggedTensor,
    TensorType,
)


@pytest.mark.cpu_only
def test_tagged_tensor_torch_function_unwraps_kwargs_and_containers():
    """TaggedTensor.__torch_function__ must unwrap kwargs and nested containers
    without recursing infinitely or emitting a classmethod deprecation warning."""
    raw1 = torch.randn(2, 5)
    raw2 = torch.randn(2, 5)
    tt1 = TaggedTensor.logits(raw1)
    tt2 = TaggedTensor.logits(raw2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Keyword tensor argument
        sm = torch.softmax(input=tt1, dim=-1)
        # List and tuple sequence arguments (positional and keyword)
        cat_list = torch.cat([tt1, tt2], dim=0)
        cat_kw = torch.cat(tensors=[tt1, tt2], dim=0)
        stacked = torch.stack((tt1, tt2), dim=0)
        # Mixed positional + keyword arguments
        added = torch.add(tt1, other=tt2)
        # Multi-output namedtuple return
        top = torch.topk(tt1, k=2, dim=-1)

    assert torch.allclose(sm, torch.softmax(raw1, dim=-1))
    assert torch.equal(cat_list, torch.cat([raw1, raw2], dim=0))
    assert torch.equal(cat_kw, torch.cat([raw1, raw2], dim=0))
    assert torch.equal(stacked, torch.stack((raw1, raw2), dim=0))
    assert torch.allclose(added, raw1 + raw2)
    assert torch.equal(top.values, torch.topk(raw1, k=2, dim=-1).values)
    assert not any("__torch_function__" in str(w.message) for w in caught)


class _DummyLogitsOp(Op):
    IN = TensorType.LOGITS
    OUT = TensorType.LOGITS

    def __call__(self, tensor: TaggedTensor, **kwargs) -> TaggedTensor:
        return tensor


class _OpA(_DummyLogitsOp):
    pass


class _OpB(_DummyLogitsOp):
    pass


class _OpC(_DummyLogitsOp):
    pass


class _OpD(_DummyLogitsOp):
    pass


class _OpE(_DummyLogitsOp):
    pass


class _OpX(_DummyLogitsOp):
    pass


class _OpF(_DummyLogitsOp):
    pass


@pytest.mark.cpu_only
def test_compiler_fuse_all_rewinds_for_multi_op_cascade_fusions():
    """After a downstream fusion produces an op completing a 3+ op pattern
    starting earlier in the pipeline, Compiler._fuse_all must rewind far enough
    to match the completed pattern."""
    # 3-op cascade: [A, B, D, E] -> (D, E) => C -> [A, B, C] -> (A, B, C) => F
    c3 = Compiler()
    c3.register_fusion_rule(
        FusionRule((_OpD, _OpE), lambda w: True, lambda w: _OpC(), prio=10)
    )
    c3.register_fusion_rule(
        FusionRule((_OpA, _OpB, _OpC), lambda w: True, lambda w: _OpF(), prio=20)
    )
    compiled_3 = c3.compile([_OpA(), _OpB(), _OpD(), _OpE()])
    assert [type(op) for op in compiled_3] == [_OpF]

    # 4-op cascade: [A, B, C, D, E] -> (D, E) => X -> [A, B, C, X] => F
    c4 = Compiler()
    c4.register_fusion_rule(
        FusionRule((_OpD, _OpE), lambda w: True, lambda w: _OpX(), prio=10)
    )
    c4.register_fusion_rule(
        FusionRule((_OpA, _OpB, _OpC, _OpX), lambda w: True, lambda w: _OpF(), prio=20)
    )
    compiled_4 = c4.compile([_OpA(), _OpB(), _OpC(), _OpD(), _OpE()])
    assert [type(op) for op in compiled_4] == [_OpF]
