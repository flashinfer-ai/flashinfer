# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tensor creation is part of the mutation surface `pygraph` freezes.

`_freeze()` documents that every mutation route the public API offers goes
through `_check_mutable`; the chained setters and the op builders do, but
`tensor()`, `tensor_like()` and `tensor_scalar()` used to skip it.  After
`validate()`, planning or lowering they still inserted members into a graph the
backend had already mirrored, and `tensor(uid=...)` renumbered an existing
tensor's uid in place, desynchronising the Python IR from the lowered plan
(#10128).

`validate()` and lowering need a device, so the tests set the validated state
and call `_freeze()` directly — the flag is what the guard reads.
"""

import pytest

pytestmark = pytest.mark.cpu_only

from flashinfer.experimental.qwen_3_5_block._cudnn_frost._pygraph import pygraph


def test_tensor_creation_invalidates_a_validated_graph():
    g = pygraph()
    g.tensor(dim=[2, 4], name="q")
    g._is_validated = True
    g._candidates = ["stale"]
    g.tensor(dim=[2, 4], name="k")
    assert g._is_validated is False
    assert g._candidates is None


def test_tensor_like_invalidates_a_validated_graph():
    g = pygraph()
    t = g.tensor(dim=[2, 4], name="q")
    g._is_validated = True
    g._candidates = ["stale"]
    g.tensor_like(t, name="clone")
    assert g._is_validated is False
    assert g._candidates is None


def test_tensor_scalar_invalidates_a_validated_graph():
    g = pygraph()
    g.tensor(dim=[2, 4], name="q")
    g._is_validated = True
    g._candidates = ["stale"]
    g.tensor_scalar(3.0, g._context.io_data_type, name="s")
    assert g._is_validated is False
    assert g._candidates is None


def test_tensor_creation_is_refused_once_frozen():
    g = pygraph()
    t = g.tensor(dim=[2, 4], name="q")
    uid = t.uid
    g._freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        g.tensor(dim=[2, 4], name="k", uid=uid)
    assert t.uid == uid, "a refused tensor() must not renumber an existing tensor"
    assert list(g.tensors) == ["q"]


def test_tensor_like_is_refused_once_frozen():
    g = pygraph()
    t = g.tensor(dim=[2, 4], name="q")
    g._freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        g.tensor_like(t, name="clone")
    assert list(g.tensors) == ["q"]


def test_tensor_scalar_is_refused_once_frozen():
    g = pygraph()
    g.tensor(dim=[2, 4], name="q")
    g._freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        g.tensor_scalar(3.0, g._context.io_data_type, name="s")
    assert list(g.tensors) == ["q"]
