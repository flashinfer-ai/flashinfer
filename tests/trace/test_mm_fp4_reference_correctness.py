"""Reference correctness test for the mm_fp4 trace API."""

import pytest
import torch

from tests.trace.reference_utils import (
    _assert_finite,
    _check,
)


def _quantized_operands(m, n, k, fmt):
    """Quantize random A [m, k] and B [n, k] the way mm_fp4's callers do."""
    from flashinfer import SfLayout, mxfp4_quantize, nvfp4_quantize

    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    if fmt == "mxfp4":
        a_fp4, a_sf = mxfp4_quantize(a)
        b_fp4, b_sf = mxfp4_quantize(b)
        return a_fp4, b_fp4, a_sf, b_sf, None, 32
    g_a = (448 * 6) / a.float().abs().max()
    g_b = (448 * 6) / b.float().abs().max()
    a_fp4, a_sf = nvfp4_quantize(
        a, g_a, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    b_fp4, b_sf = nvfp4_quantize(
        b, g_b, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    return a_fp4, b_fp4, a_sf, b_sf, 1.0 / (g_a * g_b), 16


def _mm_fp4_or_skip(*args, **kwargs):
    """Run flashinfer.mm_fp4, skipping when no backend serves this call.

    mm_fp4's automatic selection checks each backend against this call
    (format, block size, shapes, GPU). It raises BackendSupportedError when
    none fits, e.g. for MXFP4 on a GPU whose FP4 backends take only NVFP4.
    Any other error fails the test.
    """
    import flashinfer
    from flashinfer.utils import BackendSupportedError

    try:
        return flashinfer.mm_fp4(*args, **kwargs)
    except BackendSupportedError:
        pytest.skip("no mm_fp4 backend supports this call on this GPU")


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("m,n,k", [(1, 256, 512), (130, 640, 2048), (130, 256, 544)])
def test_mm_fp4_reference_correctness(fmt, m, n, k):
    """flashinfer.mm_fp4 kernel vs reference (E2M1 decode, 128x4 unswizzle, matmul).

    The quantizers build the inputs, so the scale layout is theirs, not one
    built in the test. m = 130 pads the scale rows to 256. k = 544 pads the
    scale columns to 36 (nvfp4) or 20 (mxfp4).
    """
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    if not torch.cuda.is_available():
        pytest.skip("mm_fp4 needs a CUDA device")
    major, minor = torch.cuda.get_device_capability()
    if not flashinfer.mm_fp4.is_compute_capability_supported(major * 10 + minor):
        pytest.skip(f"mm_fp4 does not support SM{major}{minor}")
    torch.manual_seed(0)
    a_fp4, b_fp4, a_sf, b_sf, alpha, block_size = _quantized_operands(m, n, k, fmt)
    api = _mm_fp4_or_skip(
        a_fp4,
        b_fp4.T,
        a_sf,
        b_sf.T,
        alpha,
        torch.bfloat16,
        block_size=block_size,
        use_nvfp4=fmt == "nvfp4",
    )
    ref = mm_fp4_trace.reference(
        a_fp4, b_fp4.T, a_sf, b_sf.T, alpha=alpha, block_size=block_size
    ).float()
    _assert_finite(api, ref)
    assert api.dtype == torch.bfloat16
    # Every element must be within tolerance. With atol/rtol given, _check
    # drops the cosine test, and max_mismatch_pct=0.0 allows no element
    # outside them.
    _check(
        mm_fp4_trace,
        ref.to(torch.bfloat16),
        api,
        atol=2e-2,
        rtol=2e-2,
        max_mismatch_pct=0.0,
    )
    torch.cuda.synchronize()


def test_mm_fp4_init_inputs_run():
    """mm_fp4 accepts the inputs the trace init builds, and matches the reference."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    if not torch.cuda.is_available():
        pytest.skip("mm_fp4 needs a CUDA device")
    major, minor = torch.cuda.get_device_capability()
    if not flashinfer.mm_fp4.is_compute_capability_supported(major * 10 + minor):
        pytest.skip(f"mm_fp4 does not support SM{major}{minor}")
    inputs = mm_fp4_trace.init(M=130, N=256, K=512)
    api = _mm_fp4_or_skip(**inputs)
    ref = mm_fp4_trace.reference(
        inputs["a"],
        inputs["b"],
        inputs["a_descale"],
        inputs["b_descale"],
        alpha=inputs["alpha"],
        block_size=inputs["block_size"],
    )
    _assert_finite(api, ref)
    assert api.dtype == torch.bfloat16
    _check(mm_fp4_trace, ref, api, atol=2e-2, rtol=2e-2, max_mismatch_pct=0.0)


def test_mm_fp4_init_quantizes_on_the_requested_device(monkeypatch):
    """init runs nvfp4_quantize with the requested device current.

    nvfp4_quantize moves its inputs to the current device. Without the guard,
    a "cuda:1" request gets codes and scales on the current GPU and alpha on
    cuda:1.
    """
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    if not torch.cuda.is_available():
        pytest.skip("nvfp4_quantize needs a CUDA device")
    # Request a GPU mm_fp4 supports other than the current one when there is
    # one. Then an init that keeps the current GPU fails.
    supported = []
    for i in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(i)
        if flashinfer.mm_fp4.is_compute_capability_supported(major * 10 + minor):
            supported.append(i)
    if not supported:
        pytest.skip("mm_fp4 does not support any visible GPU")
    others = [i for i in supported if i != torch.cuda.current_device()]
    requested = torch.device("cuda", (others or supported)[-1])

    current = []
    real_device = torch.cuda.device

    class _RecordingDevice:
        def __init__(self, device):
            self._inner = real_device(device)
            self._device = torch.device(device)

        def __enter__(self):
            current.append(self._device)
            return self._inner.__enter__()

        def __exit__(self, *exc):
            current.pop()
            return self._inner.__exit__(*exc)

    seen = []
    real_quantize = flashinfer.nvfp4_quantize

    def _recording_quantize(*args, **kwargs):
        seen.append(current[-1] if current else None)
        return real_quantize(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "device", _RecordingDevice)
    monkeypatch.setattr(flashinfer, "nvfp4_quantize", _recording_quantize)

    inputs = mm_fp4_trace.init(M=130, N=256, K=512, device=str(requested))
    assert seen == [requested, requested]
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            assert value.device == requested, name
