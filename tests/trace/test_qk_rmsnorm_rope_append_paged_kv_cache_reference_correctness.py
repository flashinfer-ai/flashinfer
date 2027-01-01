"""Trace reference checks include both mutable KV caches."""

import pytest
import torch
from flashinfer.rope import qk_rmsnorm_rope_append_paged_kv_cache
from flashinfer.trace.templates.rope import (
    qk_rmsnorm_rope_append_paged_kv_cache_trace as template,
)


def test_qk_rmsnorm_rope_append_reference():
    inputs = template.init(nnz=7, num_q_heads=32, num_kv_heads=8)
    inputs["slot_mapping"][2] = -1
    ref_inputs = {
        k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
    }
    expected = template.reference(**ref_inputs)
    actual = qk_rmsnorm_rope_append_paged_kv_cache(**inputs)
    assert template.check(expected, actual, rtol=0.008, atol=0.03125, min_cos_sim=None)
    torch.testing.assert_close(
        inputs["key_cache"], ref_inputs["key_cache"], rtol=0.008, atol=0.03125
    )
    torch.testing.assert_close(
        inputs["value_cache"], ref_inputs["value_cache"], rtol=0, atol=0
    )


def test_exported_reference_is_self_contained():
    inputs = template.init(nnz=7, device="cpu")
    definition = qk_rmsnorm_rope_append_paged_kv_cache.fi_trace(**inputs)
    # The trace serializer includes only the reference and its explicit imports.
    namespace = {}
    exec(definition["reference"], namespace)
    fn = namespace["_qk_rmsnorm_rope_append_reference"]
    assert fn(**inputs).shape == (7, 32, 128)


@pytest.mark.parametrize("hq,hk,page_size", [(16, 4, 64), (8, 1, 1)])
def test_exported_init_preserves_const_axes(hq, hk, page_size):
    original_defaults = dict(template.init.__kwdefaults__)
    inputs = template.init(
        nnz=7, num_q_heads=hq, num_kv_heads=hk, page_size=page_size, device="cpu"
    )
    definition = qk_rmsnorm_rope_append_paged_kv_cache.fi_trace(**inputs)
    namespace = {}
    exec(definition["init"], namespace)
    replay = namespace[template.init.__name__](
        nnz=2, num_pages=12, max_position=1024, device="cpu"
    )
    assert replay["qkv"].shape == (2, (hq + 2 * hk) * 128)
    assert replay["key_cache"].shape == (12, page_size, hk, 128)
    assert replay["num_q_heads"] == hq
    regenerated = qk_rmsnorm_rope_append_paged_kv_cache.fi_trace(**replay)
    assert regenerated["axes"] == definition["axes"]
    assert template.init.__kwdefaults__ == original_defaults
