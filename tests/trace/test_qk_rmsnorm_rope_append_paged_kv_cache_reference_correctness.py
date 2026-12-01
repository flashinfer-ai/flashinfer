"""Trace reference checks include both mutable KV caches."""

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
