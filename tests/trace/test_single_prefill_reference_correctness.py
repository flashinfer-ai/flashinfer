"""Reference correctness test for the single_prefill trace API."""

import torch
import pytest

from tests.trace.reference_utils import (
    _assert_finite,
    _check,
)


@pytest.mark.parametrize(
    "shape_kwargs",
    [
        dict(qo_len=128, kv_len=256, num_qo_heads=32, num_kv_heads=8, head_dim=128),
        dict(qo_len=48, kv_len=96, num_qo_heads=16, num_kv_heads=4, head_dim=64),
    ],
)
def test_single_prefill_reference_correctness(shape_kwargs):
    import flashinfer
    from flashinfer.trace.templates.attention import (
        single_prefill_with_kv_cache_trace,
    )

    inputs = single_prefill_with_kv_cache_trace.init(**shape_kwargs)
    _assert_finite(inputs["q"], inputs["k"], inputs["v"])
    try:
        out_api = flashinfer.single_prefill_with_kv_cache(
            inputs["q"], inputs["k"], inputs["v"], causal=True
        )
    except Exception as exc:
        pytest.skip(f"single_prefill kernel unavailable: {exc}")
    out_ref = single_prefill_with_kv_cache_trace.reference(
        inputs["q"], inputs["k"], inputs["v"], causal=True
    )
    _assert_finite(out_api, out_ref)
    _check(single_prefill_with_kv_cache_trace, out_ref, out_api, atol=1e-2, rtol=1e-2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@pytest.mark.parametrize("mode", ["dense", "causal", "custom", "packed", "empty_row"])
def test_single_prefill_trace_mask(mode):
    import flashinfer

    # Two query heads share a KV head. The first row can attend to the
    # last key only with a custom mask. Row boundaries are not byte aligned.
    q = torch.zeros(2, 2, 64)
    k = torch.zeros(5, 1, 64)
    v = torch.arange(5.0)[:, None, None].expand_as(k)
    mask = torch.tensor([[False] * 4 + [True], [False, True, False, False, True]])
    kwargs = {"causal": mode != "dense"}
    if mode == "custom":
        kwargs["custom_mask"] = mask
    elif mode == "empty_row":
        mask[0] = False
        kwargs["custom_mask"] = mask
    elif mode == "packed":
        kwargs["custom_mask"] = ~mask
        # Set bits 4, 6 and 9 in little-endian order, plus ignored padding.
        kwargs["packed_custom_mask"] = torch.tensor([0x50, 0xFE], dtype=torch.uint8)

    definition = flashinfer.single_prefill_with_kv_cache.fi_trace(
        q=q, k=k, v=v, **kwargs
    )
    namespace = {}
    exec(definition["reference"], namespace)
    result = namespace["_single_prefill_reference"](q, k, v, **kwargs)
    expected = {"dense": [2.0, 2.0], "causal": [1.5, 2.0], "empty_row": [0.0, 2.5]}.get(
        mode, [4.0, 2.5]
    )
    torch.testing.assert_close(
        result, torch.tensor(expected)[:, None, None].expand_as(q)
    )
    if mode in ("dense", "causal"):
        assert list(definition["inputs"]) == ["q", "k", "v"]
    else:
        assert {"packed_custom_mask", "custom_mask"} <= definition["inputs"].keys()


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("mode", ["causal", "custom", "packed"])
@pytest.mark.parametrize("vo_dim", [64, 128])
def test_single_prefill_export(layout, mode, vo_dim):
    import flashinfer

    q = torch.zeros(2, 4, 64, dtype=torch.bfloat16)
    k = torch.zeros(5, 2, 64, dtype=q.dtype)
    v = torch.arange(10, dtype=q.dtype).reshape(5, 2, 1).expand(5, 2, vo_dim)
    mask = torch.tensor([[False] * 4 + [True], [True] + [False] * 4])
    inputs = {"q": q, "k": k, "v": v}
    if mode == "causal":
        inputs["causal"] = True
    elif mode == "custom":
        inputs["custom_mask"] = mask
    else:
        inputs["packed_custom_mask"] = torch.tensor([0x30, 0], dtype=torch.uint8)
    if layout == "HND":
        for key in ("k", "v"):
            inputs[key] = inputs[key].transpose(0, 1).contiguous()

    definition = flashinfer.single_prefill_with_kv_cache.fi_trace(
        **inputs, kv_layout=layout
    )
    assert definition["axes"]["num_kv_heads"]["value"] == 2
    assert definition["axes"]["head_dim"]["value"] == 64

    width = "head_dim" if vo_dim == 64 else "head_dim_vo"
    assert definition["axes"][width]["value"] == vo_dim
    assert definition["inputs"]["v"]["shape"][-1] == width
    assert definition["outputs"]["output"]["shape"][-1] == width

    # Replay a non-default GQA definition using only variable dimensions.
    namespace = {}
    exec(definition["init"], namespace)
    exec(definition["reference"], namespace)
    suffix = "_hnd" if layout == "HND" else ""
    variant = "" if mode == "causal" else "_custom_mask"
    init = namespace[f"_single_prefill{variant}{suffix}_init"]
    kwargs = {"packed_mask_len": 2} if mode == "packed" else {}
    sample = init(qo_len=2, kv_len=5, device="cpu", **kwargs)
    for key, tensor in inputs.items():
        if isinstance(tensor, torch.Tensor):
            assert sample[key].shape == tensor.shape
    assert sample.get("kv_layout", "NHD") == layout
    assert (
        flashinfer.single_prefill_with_kv_cache.fi_trace(**sample)["name"]
        == definition["name"]
    )

    # The exported reference needs to know the layout from the definition alone.
    reference = namespace[f"_single_prefill{suffix}_reference"]
    if mode == "causal":
        expected = [[3, 3, 4, 4], [4, 4, 5, 5]]
    else:
        expected = [[8, 8, 9, 9], [0, 0, 1, 1]]
    rows = torch.tensor(expected, dtype=q.dtype)
    torch.testing.assert_close(
        reference(**inputs), rows[..., None].expand(2, 4, vo_dim)
    )
