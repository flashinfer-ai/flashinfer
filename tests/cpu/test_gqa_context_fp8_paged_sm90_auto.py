"""CPU admission and fallback checks for the qualified H200 FP8 route."""

from types import SimpleNamespace
import pytest
import torch
import flashinfer.prefill as prefill


def pages(q, kv, dtype=torch.int32):
    bounds = [0]
    for length in q:
        bounds.append(bounds[-1] + length)
    return prefill._gqa_ctx_fp8q_sm90_auto_pages(
        torch.tensor(bounds, dtype=dtype), torch.tensor(kv, dtype=dtype)
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mixed_region_admits_original_and_boundary_shapes(dtype):
    original_q = [6] * 8 + [4586]
    original_kv = [127207, 247280, 37307, 36596, 101042, 36687, 44315, 85441, 21546]
    assert pages(original_q, original_kv, dtype) == sum(
        (k + 15) // 16 for k in original_kv
    )
    assert pages([1, 2048], [196608, 2048], dtype)
    # This causal-work edge previously defeated a different kernel. It must
    # remain in this candidate's qualification set rather than be trimmed away.
    q = [8] * 10 + [8192]
    kv = [196608] + [152918] * 3 + [152917] * 6 + [12735]
    assert pages(q, kv, dtype)


@pytest.mark.parametrize(
    "q,kv",
    [
        ([2048], [2048]),  # no mixed decode traffic
        ([1, 2047], [196608, 2048]),
        ([1, 8193], [262144, 8193]),
        ([9, 2048], [196608, 2048]),
        ([1, 2048], [196607, 2048]),
        ([1, 2048], [262145, 2048]),
        ([1, 2048, 2048], [196608, 2048, 2048]),
        ([1, 8192], [196608, 32768]),  # too much causal attention work
        ([8] * 9 + [8192], [196608] * 9 + [8192]),  # interaction-work limit
        ([0, 2048], [196608, 2048]),
    ],
)
def test_unqualified_shapes_stay_native(q, kv):
    assert pages(q, kv) == 0


def test_metadata_does_not_accept_lossy_or_offset_lengths():
    assert pages([1, 2048], [196608, 2048], torch.float32) == 0
    assert (
        prefill._gqa_ctx_fp8q_sm90_auto_pages(
            torch.tensor([1, 2, 2050]), torch.tensor([196608, 2048])
        )
        == 0
    )


@pytest.mark.parametrize("scale", [0.0, 2.0, True, torch.ones(2), torch.ones(2, 1)])
def test_auto_scale_misses_preserve_native_arguments(monkeypatch, scale):
    wrapper = SimpleNamespace(
        _requested_backend="auto",
        _gqa_ctx_fp8q_sm90_auto=True,
        _backend="fa3",
        _jit_module=None,
        _plan_info=object(),
        _cached_module=object(),
        _gqa_ctx_fp8q_sm90_state=SimpleNamespace(),
    )
    monkeypatch.setattr(prefill, "_gqa_ctx_fp8q_sm90_disabled", lambda: False)
    monkeypatch.setattr(prefill, "_gqa_ctx_fp8q_sm90_run_eligibility", lambda *a: None)
    # An eligibility miss must not reach the launcher or read device scale values.
    monkeypatch.setattr(prefill, "_gqa_ctx_fp8q_sm90_module", None)
    q = torch.empty((2, 8, 128))
    kv = torch.empty((2, 16, 1, 128))
    before = scale.clone() if isinstance(scale, torch.Tensor) else scale
    assert (
        prefill._gqa_ctx_fp8q_sm90_dispatch(
            wrapper,
            q,
            kv,
            kv,
            None,
            scale,
            None,
            None,
            False,
            None,
            None,
            None,
            None,
            (),
        )
        is None
    )
    if isinstance(scale, torch.Tensor):
        assert torch.equal(scale, before)
    else:
        assert scale == before


@pytest.mark.parametrize("field", ["qo", "pi", "lengths", "ids"])
def test_original_metadata_cannot_be_accepted_after_int32_wrap(field):
    args = dict(
        qo=torch.tensor([0, 8]),
        pi=torch.tensor([0, 1]),
        last=torch.tensor([16]),
        lengths=torch.tensor([16]),
        ids=torch.tensor([0]),
        page_size=16,
    )
    args[field] = args[field].clone()
    args[field][-1] += 2**32
    before = {
        name: value.clone() for name, value in args.items() if torch.is_tensor(value)
    }
    with pytest.raises((ValueError, NotImplementedError)):
        prefill._gqa_ctx_fp8q_sm90_raw_plan(**args)
    assert all(torch.equal(args[name], value) for name, value in before.items())


def test_raw_page_span_refusal_and_explicit_length_override():
    args = dict(
        qo=torch.tensor([0, 8]),
        pi=torch.tensor([0, 2]),
        last=torch.tensor([16]),
        lengths=torch.tensor([17]),
        ids=torch.tensor([0, 1, 2**32]),
        page_size=16,
    )
    # Explicit specialization preserves the existing seq_lens override and
    # ignores the reserved index suffix. Native auto needs native-equivalent
    # lengths, so it must decline the same override.
    assert prefill._gqa_ctx_fp8q_sm90_raw_plan(**args)["kv"] == [17]
    with pytest.raises(ValueError, match="native paged length mismatch"):
        prefill._gqa_ctx_fp8q_sm90_raw_plan(**args, native_equivalent=True)
    args["lengths"] = torch.tensor([33])
    with pytest.raises(NotImplementedError, match="page span"):
        prefill._gqa_ctx_fp8q_sm90_raw_plan(**args)
