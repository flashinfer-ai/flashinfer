"""Reference correctness test for the mm_fp4 trace API."""

import inspect
import typing

import pytest
import torch

import flashinfer

from tests.trace.reference_utils import (
    _assert_finite,
    _check,
)


def _skip_if_unavailable(exc, message):
    """Skip if mm_fp4 raised ``exc`` because it cannot run the case here.

    Three kinds of exception mean that. The first is the library's
    availability errors: LibraryError, BackendSupportedError and
    GPUArchitectureError. The second is an error raised by one of the
    library's availability checks, such as the RuntimeError of
    _check_cudnn_availability when cuDNN is not installed. The third is a
    ValueError from the backend's requirement check, which mm_fp4 runs before
    the kernel. It refuses a missing package, an old CUDA version or a shape
    the backend does not take (cute-dsl on SM12x needs K % 64 == 0).
    A check that returns False gives "Problem size is not supported".
    For any other exception this returns, and the caller re-raises it.
    So an error from the kernel itself fails the test.
    """
    from flashinfer.utils import (
        BackendSupportedError,
        GPUArchitectureError,
        LibraryError,
    )

    if isinstance(exc, (LibraryError, BackendSupportedError, GPUArchitectureError)):
        pytest.skip(f"{message}: {exc}")
    # An availability check is a function whose name ends with "_availability";
    # only an error raised in its own frame counts, not one from a callee.
    last = exc.__traceback__
    while last is not None and last.tb_next is not None:
        last = last.tb_next
    if last is not None and last.tb_frame.f_code.co_name.endswith("_availability"):
        pytest.skip(f"{message}: {exc}")
    # A requirement check is a frame whose function name ends with
    # "_requirement", so the test needs no list of backends. The common input
    # check (_check_mm_fp4_problem_size) is not one, so its errors fail. Only a
    # ValueError counts, so a check that fails another way (a TypeError) fails.
    tb = exc.__traceback__ if isinstance(exc, ValueError) else None
    while tb is not None:
        if tb.tb_frame.f_code.co_name.endswith("_requirement"):
            pytest.skip(f"{message}: {exc}")
        tb = tb.tb_next
    if str(exc).startswith("Problem size is not supported for mm_fp4"):
        pytest.skip(f"{message}: {exc}")


def _skip_unless_mm_fp4_runs_here():
    """Skip without a CUDA device, or unless mm_fp4 lists this GPU's compute
    capability as supported."""

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    major, minor = torch.cuda.get_device_capability()
    if not flashinfer.mm_fp4.is_compute_capability_supported(major * 10 + minor):
        pytest.skip(f"mm_fp4 does not support SM{major}{minor}")


def _quantized_operands(m, n, k, fmt):
    """Quantize random A [m, k] and B [n, k] the way mm_fp4's callers do.

    Returns the packed A and B, their 128x4 scale buffers (B's not transposed),
    alpha (None for MXFP4) and the block size.
    """
    from flashinfer import SfLayout, mxfp4_quantize, nvfp4_quantize

    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    if fmt == "mxfp4":
        a_fp4, a_sf = mxfp4_quantize(a, backend="cuda", sfLayout=SfLayout.layout_128x4)
        b_fp4, b_sf = mxfp4_quantize(b, backend="cuda", sfLayout=SfLayout.layout_128x4)
        return a_fp4, b_fp4, a_sf, b_sf, None, 32
    g_a = (448 * 6) / a.float().abs().max()
    g_b = (448 * 6) / b.float().abs().max()
    a_fp4, a_sf = nvfp4_quantize(
        a, g_a, sfLayout=SfLayout.layout_128x4, do_shuffle=False, backend="cuda"
    )
    b_fp4, b_sf = nvfp4_quantize(
        b, g_b, sfLayout=SfLayout.layout_128x4, do_shuffle=False, backend="cuda"
    )
    return a_fp4, b_fp4, a_sf, b_sf, 1.0 / (g_a * g_b), 16


# mm_fp4's backends, from its signature, less the two the dispatch never
# traces: trtllm (shuffled b) and cake (one alpha per row of a).
_TRACED_BACKENDS = [
    backend
    for backend in typing.get_args(
        inspect.signature(flashinfer.mm_fp4).parameters["backend"].annotation
    )
    if backend not in ("trtllm", "cake")
]


@pytest.mark.parametrize("backend", _TRACED_BACKENDS)
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("m,n,k", [(1, 256, 512), (130, 640, 2048), (130, 256, 544)])
def test_mm_fp4_reference_correctness(fmt, m, n, k, backend):
    """flashinfer.mm_fp4 kernel vs reference (E2M1 decode, 128x4 unswizzle, matmul).

    The inputs come from the quantizers, so the reference is checked against
    the scale layout they write, not a layout built in the test.
    m = 130 pads the scale rows to 256, and k = 544 pads the scale columns
    (to 36 for nvfp4, 20 for mxfp4).
    """
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    _skip_unless_mm_fp4_runs_here()
    major, minor = torch.cuda.get_device_capability()
    cc = major * 10 + minor
    if backend != "auto" and not flashinfer.mm_fp4.is_backend_supported(backend, cc):
        pytest.skip(f"mm_fp4 backend {backend} does not support SM{major}{minor}")
    torch.manual_seed(0)
    # The quantizer is a separate module: its availability errors skip too.
    try:
        a_fp4, b_fp4, a_sf, b_sf, alpha, block_size = _quantized_operands(m, n, k, fmt)
    except Exception as exc:
        _skip_if_unavailable(exc, f"the {fmt} quantizer cannot run here")
        raise
    # A call mm_fp4 cannot run here (missing backend, library or package, or a
    # backend's requirement check refusing the case) is a skip; any other
    # exception fails. The comparison below is strict whenever the kernel runs.
    try:
        api = flashinfer.mm_fp4(
            a_fp4,
            b_fp4.T,
            a_sf,
            b_sf.T,
            alpha,
            out_dtype=torch.bfloat16,
            block_size=block_size,
            use_nvfp4=fmt == "nvfp4",
            backend=backend,
        )
    except Exception as exc:
        _skip_if_unavailable(exc, f"mm_fp4 ({fmt}, {backend}) cannot run here")
        raise
    ref = mm_fp4_trace.reference(
        a_fp4, b_fp4.T, a_sf, b_sf.T, alpha=alpha, block_size=block_size
    ).float()
    _assert_finite(api, ref)
    # Elements within atol = rtol = 2e-2, at most 0.1% of them outside, and
    # cosine similarity above 0.999: the kernel may sum the products in
    # another order than the reference.
    _check(
        mm_fp4_trace,
        ref.to(api.dtype),
        api,
        atol=2e-2,
        rtol=2e-2,
        max_mismatch_pct=0.1,
        min_cos_sim=0.999,
    )
    torch.cuda.synchronize()


def test_mm_fp4_init_builds_inputs_mm_fp4_accepts():
    """The template's init gives mm_fp4 inputs in the layout mm_fp4 takes.

    b and b_descale are the transposed views mm_fp4 takes, and the scale
    dtype is the one the committed trace JSON records. The reference agrees
    with mm_fp4 on these inputs."""
    import json
    from pathlib import Path

    from flashinfer.trace.templates.gemm import mm_fp4_trace

    _skip_unless_mm_fp4_runs_here()
    # The init runs the quantizer, a separate module: its availability errors skip.
    try:
        x = flashinfer.mm_fp4.fi_init(M=130, N=256, K=512, block_size=16)
    except Exception as exc:
        _skip_if_unavailable(exc, "the init's nvfp4 quantizer cannot run here")
        raise
    committed = json.loads(
        (
            Path(__file__).resolve().parent
            / "fi_trace_out/gemm_fp4_N2048_K7168_block_size16.json"
        ).read_text()
    )["inputs"]
    for name in ("a_descale", "b_descale"):
        assert x[name].dtype == getattr(torch, committed[name]["dtype"]), name
    # The init output goes to mm_fp4 as it is. Only the kernel call may skip,
    # and only when mm_fp4 cannot run it here.
    try:
        api = flashinfer.mm_fp4(**x, out_dtype=torch.bfloat16)
    except Exception as exc:
        _skip_if_unavailable(exc, "mm_fp4 cannot run here")
        raise
    ref = mm_fp4_trace.reference(
        x["a"],
        x["b"],
        x["a_descale"],
        x["b_descale"],
        alpha=x["alpha"],
        block_size=16,
    )
    _assert_finite(api, ref)
    _check(
        mm_fp4_trace,
        ref,
        api,
        atol=2e-2,
        rtol=2e-2,
        max_mismatch_pct=0.1,
        min_cos_sim=0.999,
    )


def test_mm_fp4_fi_trace_axes_from_quantizer_buffers():
    """fi_trace on real quantizer output records the padded scale axes.

    nvfp4_quantize returns 2-D 128x4 scale buffers; M = 130 pads their rows.
    """
    from flashinfer import SfLayout, nvfp4_quantize

    _skip_unless_mm_fp4_runs_here()
    m, n, k = 130, 256, 512
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    # The quantizer is a separate module: its availability errors skip.
    try:
        a_fp4, a_sf = nvfp4_quantize(
            a,
            torch.tensor(1.0, device="cuda"),
            sfLayout=SfLayout.layout_128x4,
            do_shuffle=False,
        )
        b_fp4, b_sf = nvfp4_quantize(
            b,
            torch.tensor(1.0, device="cuda"),
            sfLayout=SfLayout.layout_128x4,
            do_shuffle=False,
        )
    except Exception as exc:
        _skip_if_unavailable(exc, "the nvfp4 quantizer cannot run here")
        raise
    # The axes must be read from the buffers the quantizer returned.
    assert a_sf.dim() == 2 and b_sf.dim() == 2
    rows_b, cols = b_sf.shape
    assert a_sf.shape[1] == cols and a_sf.shape[0] > m  # M = 130 is padded
    defn = flashinfer.mm_fp4.fi_trace(
        a=a_fp4, b=b_fp4.T, a_descale=a_sf, b_descale=b_sf.T, block_size=16
    )
    axes = defn["axes"]
    assert axes["N_padded"]["value"] == rows_b
    assert axes["K_div_block_size_padded"]["value"] == cols
    assert defn["axes"]["N"]["value"] == n and defn["axes"]["K"]["value"] == k
