"""Operand handling of the vendored top-k reducer.

``ready_flags`` and ``rms_weight`` are optional operands of the static reduce.
A caller may pass a view whose stride is larger than one element. The wait must
then poll the counters of the view, and RMSNorm must take the weights of the
view. Both tests fail when the reducer steps through the backing storage with
unit stride. The last two tests cover operand sets the launch refuses.
"""

from __future__ import annotations

import threading

import pytest
import torch

pytestmark = pytest.mark.gpu

_HIDDEN = 4096
_TOKENS = 4
_TOPK = 2


def _reducer_modules():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("requires SM100/SM103/SM107")
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.helpers.topk_reduce import (
        TopkReduce,
    )
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.quant_def import (
        CombineFormat,
    )

    return cuda, cute, from_dlpack, TopkReduce, CombineFormat


def test_ready_wait_polls_the_counters_of_a_strided_view():
    cuda, cute, from_dlpack, TopkReduce, CombineFormat = _reducer_modules()
    terms = torch.ones((_TOKENS, _TOPK, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    output = torch.zeros((_TOKENS, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    # The two rank counters are elements 0 and 2. Element 1 lies outside the
    # view and stays below the target.
    backing = torch.tensor([5, 0, 5], device="cuda", dtype=torch.int32)
    target = torch.tensor([5], device="cuda", dtype=torch.int32)
    reducer = TopkReduce(_HIDDEN, _TOPK, CombineFormat.parse("bf16"))
    kwargs = dict(
        combine_quant=from_dlpack(terms, assumed_align=16),
        combine_sf=None,
        reduced_output=from_dlpack(output, assumed_align=16),
        topk_score=None,
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        ready_flags=from_dlpack(backing[::2], assumed_align=4),
        ready_target=from_dlpack(target, assumed_align=4),
    )
    executable = cute.compile(reducer, **kwargs)
    released = threading.Event()

    def release() -> None:
        # A reducer that waits on element 1 would never return. This write ends
        # such a wait, so a failure ends the test.
        released.set()
        with torch.cuda.stream(torch.cuda.Stream()):
            backing[1:2].copy_(torch.tensor([5], dtype=torch.int32))

    timer = threading.Timer(10.0, release)
    timer.start()
    try:
        executable(**kwargs)
        torch.cuda.synchronize()
        waited_on_backing = released.is_set()
    finally:
        timer.cancel()
        timer.join()
    assert not waited_on_backing, "the reducer waited on a counter outside the view"
    assert torch.all(output == _TOPK)


@pytest.mark.parametrize("weight_dtype", (torch.bfloat16, torch.float32))
def test_rms_norm_takes_the_weights_of_a_strided_view(weight_dtype):
    cuda, cute, from_dlpack, TopkReduce, CombineFormat = _reducer_modules()
    from cutlass import Float32

    generator = torch.Generator(device="cuda").manual_seed(0)
    terms = torch.randn(
        (_TOKENS, _TOPK, _HIDDEN), device="cuda", generator=generator
    ).to(torch.bfloat16)
    # The weights are the even elements. The odd elements hold another value.
    backing = torch.full((2 * _HIDDEN,), 64.0, device="cuda", dtype=weight_dtype)
    backing[::2] = torch.linspace(0.5, 1.5, _HIDDEN, device="cuda").to(weight_dtype)
    reducer = TopkReduce(_HIDDEN, _TOPK, CombineFormat.parse("bf16"), rms_norm=True)

    def run(weight: torch.Tensor) -> torch.Tensor:
        output = torch.zeros((_TOKENS, _HIDDEN), device="cuda", dtype=torch.bfloat16)
        kwargs = dict(
            combine_quant=from_dlpack(terms, assumed_align=16),
            combine_sf=None,
            reduced_output=from_dlpack(output, assumed_align=16),
            topk_score=None,
            stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            rms_weight=from_dlpack(weight),
            rms_eps=Float32(1e-6),
        )
        cute.compile(reducer, **kwargs)(**kwargs)
        torch.cuda.synchronize()
        return output

    dense = run(backing[::2].clone())
    strided = run(backing[::2])
    unit_stride = run(backing[:_HIDDEN].clone())
    assert torch.equal(strided.view(torch.int16), dense.view(torch.int16))
    assert not torch.equal(unit_stride.view(torch.int16), dense.view(torch.int16))


def _dense_launch(from_dlpack, cuda):
    terms = torch.ones((_TOKENS, _TOPK, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    output = torch.zeros((_TOKENS, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    return dict(
        combine_quant=from_dlpack(terms, assumed_align=16),
        combine_sf=None,
        reduced_output=from_dlpack(output, assumed_align=16),
        topk_score=None,
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def test_ready_target_is_refused_without_ready_flags():
    cuda, cute, from_dlpack, TopkReduce, CombineFormat = _reducer_modules()
    target = torch.tensor([5], device="cuda", dtype=torch.int32)
    reducer = TopkReduce(_HIDDEN, _TOPK, CombineFormat.parse("bf16"))
    kwargs = _dense_launch(from_dlpack, cuda)
    kwargs["ready_target"] = from_dlpack(target, assumed_align=4)
    with pytest.raises(Exception, match="ready_flags / ready_target"):
        cute.compile(reducer, **kwargs)


def test_shared_term_is_refused_by_a_reduce_with_rms_norm():
    cuda, cute, from_dlpack, TopkReduce, CombineFormat = _reducer_modules()
    from cutlass import Float32

    shared = torch.zeros((_TOKENS, _HIDDEN), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((_HIDDEN,), device="cuda", dtype=torch.bfloat16)
    reducer = TopkReduce(_HIDDEN, _TOPK, CombineFormat.parse("bf16"), rms_norm=True)
    kwargs = _dense_launch(from_dlpack, cuda)
    kwargs.update(
        shared_term=from_dlpack(shared, assumed_align=16),
        rms_weight=from_dlpack(weight),
        rms_eps=Float32(1e-6),
    )
    with pytest.raises(Exception, match="shared_term is not supported by a reduce"):
        cute.compile(reducer, **kwargs)
