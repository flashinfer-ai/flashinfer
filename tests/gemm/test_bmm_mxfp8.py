# NOTE for future contributors (incl. AI agents): keep this file a SMALL curated
# smoke set. New coverage (shapes, dtypes, backends, randomized breadth) belongs in
# tests/gemm/test_unified_gemm_fuzz.py -- extend an adapter/axis there. Add cases
# here only as deliberate regression anchors or for paths the fuzzer cannot express.

import warnings

import pytest
import torch
import torch.nn.functional as F

from flashinfer import autotune, autotune_v2, bmm_mxfp8
from flashinfer.autotuner import AutoTuner
from flashinfer.fp8_quantization import mxfp8_quantize
from flashinfer.gemm import gemm_base
from flashinfer.utils import get_compute_capability


# Curated smoke set. Randomized breadth over {b,m,n,k} x backend (swizzled scales,
# tight elementwise oracle, determinism, autotune-winner validation, and the tracked
# #3604 b>1/M%128 ledger) lives in tests/gemm/test_unified_gemm_fuzz.py's bmm_mxfp8
# adapter; keep autotune on/off per backend. Linear scale metadata cannot currently
# be represented by the public 3D BMM API, so every executable row uses swizzled scales.
_SMOKE_CASES = [
    # b, m, n, k, is_sf_swizzled_layout, backend, auto_tuning
    (16, 128, 256, 1024, True, "cudnn", True),
    (1, 512, 128, 256, True, "cudnn", False),
    (16, 256, 512, 128, True, "cudnn", True),
    (16, 128, 128, 512, True, "cutlass", False),
    (1, 256, 512, 1024, True, "cutlass", True),
    (8, 256, 1024, 512, True, "cute-dsl", False),
    (8, 512, 1024, 1024, True, "cute-dsl", True),
]


@pytest.mark.parametrize(
    "b,m,n,k,is_sf_swizzled_layout,backend,auto_tuning", _SMOKE_CASES
)
def test_bmm_mxfp8(b, m, n, k, is_sf_swizzled_layout, backend, auto_tuning):
    input_dtype = torch.bfloat16
    res_dtype = torch.bfloat16
    compute_capability = get_compute_capability(torch.device("cuda"))
    if backend == "cudnn" and compute_capability[0] not in (8, 10):
        pytest.skip("bmm_mxfp8 cudnn backend requires SM10x.")
    if backend == "cutlass" and compute_capability[0] != 12:
        pytest.skip("bmm_mxfp8 cutlass backend requires SM12x.")
    if backend == "cute-dsl" and tuple(compute_capability) != (10, 7):
        pytest.skip("bmm_mxfp8 cute-dsl backend requires SM107.")
    torch.manual_seed(42)

    # Create inputs and quantize them to MXFP8 format
    input_mat = torch.randn([b, m, k], device="cuda", dtype=input_dtype)

    # input_mxfp8 dtype will be float8_e4m3fn
    # input_scale dtype will be uint8
    input_mxfp8, input_scale = mxfp8_quantize(input_mat, is_sf_swizzled_layout)

    # Block size is 32 in MXFP8
    assert input_mxfp8.numel() == (input_scale.numel() * 32)

    # The cuDNN override-shape path requires B as a COLUMN-major [b, k, n] VIEW
    # (K contiguous): quantize the contiguous [b, n, k] weight and pass the
    # transpose of the quantized tensor. A .contiguous() on the transpose flips
    # it back to row-major and is rejected once cudnn-frontend >= 1.24 enables
    # the override path (CI's older frontend hid this).
    weight = torch.randn([b, n, k], device="cuda", dtype=input_dtype)
    weight_mxfp8, weight_scale = mxfp8_quantize(weight, is_sf_swizzled_layout)
    mat2_mxfp8 = weight_mxfp8.transpose(-2, -1)

    assert mat2_mxfp8.shape == (b, k, n)
    assert mat2_mxfp8.stride(-2) == 1

    assert weight_mxfp8.numel() == (weight_scale.numel() * 32)

    # Create output tensor
    res = torch.empty([b, m, n], device="cuda", dtype=res_dtype)

    if not is_sf_swizzled_layout:
        # mxfp8_quantize always returns 1D scales for 3D inputs regardless of
        # is_sf_swizzled_layout, so the API cannot distinguish swizzled from
        # non-swizzled layouts by shape alone. Passing the wrong layout produces
        # silently incorrect results; there is no way to enforce this at the API
        # level without out-of-band metadata.
        pytest.skip(
            "bmm_mxfp8 cannot detect non-swizzled 1D scales from shape alone; "
            "layout validation is not possible for 3D inputs."
        )

    # Compute reference result
    reference = torch.bmm(input_mat, weight.transpose(-2, -1))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with autotune(auto_tuning):
            bmm_mxfp8(
                input_mxfp8,
                mat2_mxfp8,
                input_scale,
                weight_scale,
                res_dtype,
                res,
                backend=backend,
            )

    fallback_warnings = [
        warning
        for warning in caught
        if "falling back to default tactic=-1" in str(warning.message)
    ]
    assert not fallback_warnings

    # Verify output properties
    assert res.shape == (b, m, n), f"Expected shape {(b, m, n)}, got {res.shape}"
    assert res.dtype == res_dtype, f"Expected dtype {res_dtype}, got {res.dtype}"
    assert not torch.isnan(res).any(), "Output contains NaN values"

    min_cos_sim = 0.99
    cos_sim = F.cosine_similarity(
        reference.float().reshape(-1), res.float().reshape(-1), dim=0
    )
    assert cos_sim > min_cos_sim, (
        f"Cosine similarity {cos_sim:.4f} is too low (expected > {min_cos_sim})"
    )


def test_bmm_mxfp8_raises_for_row_major_weight():
    a = torch.empty((1, 2, 32), dtype=torch.float8_e4m3fn)
    b = torch.empty((1, 32, 2), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="CUTLASS.*B to be column-major"):
        gemm_base._check_mxfp8_gemm_strides(  # pyright: ignore[reportPrivateUsage]
            a,
            b,
            "CUTLASS",
        )


def test_bmm_mxfp8_cudnn_raises_for_scale_length_mismatch():
    a = torch.empty((1, 200, 256), dtype=torch.float8_e4m3fn)
    b = torch.empty((1, 256, 200), dtype=torch.float8_e4m3fn)
    linear_a_scale = torch.empty((1600,), dtype=torch.uint8)
    linear_b_scale = torch.empty((1600,), dtype=torch.uint8)

    with pytest.raises(ValueError, match="A_scale to contain 2048 elements"):
        gemm_base._check_cudnn_bmm_mxfp8_scale_len(  # pyright: ignore[reportPrivateUsage]
            a,
            b,
            linear_a_scale,
            linear_b_scale,
        )


def test_bmm_mxfp8_cudnn_scale_length_check_has_aligned_size_blind_spot():
    a = torch.empty((1, 128, 256), dtype=torch.float8_e4m3fn)
    b = torch.empty((1, 256, 128), dtype=torch.float8_e4m3fn)
    indistinguishable_scale = torch.empty((1024,), dtype=torch.uint8)

    # Scale has the right element count for the expected swizzled layout,
    # so the check passes even if the data is not actually swizzled.
    gemm_base._check_cudnn_bmm_mxfp8_scale_len(  # pyright: ignore[reportPrivateUsage]
        a,
        b,
        indistinguishable_scale,
        indistinguishable_scale,
    )


@pytest.mark.parametrize("m", [130, 200, 257, 384, 1000])
def test_bmm_mxfp8_cudnn_dynamic_m(m: int):
    if get_compute_capability(torch.device("cuda"))[0] not in (8, 10):
        pytest.skip("bmm_mxfp8 cudnn backend requires SM10x.")
    override_shape_available = (
        gemm_base._is_cudnn_override_shape_available()  # pyright: ignore[reportPrivateUsage]
    )
    if not override_shape_available:
        pytest.skip("Dynamic-M regression requires cuDNN override-shape support.")

    torch.manual_seed(42)
    n = k = 256
    input_mat = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((1, n, k), device="cuda", dtype=torch.bfloat16)
    input_mxfp8, input_scale = mxfp8_quantize(input_mat, is_sf_swizzled_layout=True)
    weight_mxfp8, weight_scale = mxfp8_quantize(weight, is_sf_swizzled_layout=True)

    with autotune(False):
        result = bmm_mxfp8(
            input_mxfp8,
            weight_mxfp8.transpose(-2, -1),
            input_scale,
            weight_scale,
            torch.bfloat16,
            backend="cudnn",
        )

    reference = torch.bmm(input_mat, weight.transpose(-2, -1))
    cos_sim = F.cosine_similarity(
        reference.float().reshape(-1), result.float().reshape(-1), dim=0
    )
    assert torch.isfinite(result).all()
    assert cos_sim > 0.99


@pytest.mark.parametrize("layout", ["contiguous", "interleaved"])
@pytest.mark.parametrize("auto_tuning", [False, True])
@pytest.mark.parametrize(
    "b,m,n,k",
    [
        (8, 512, 1024, 1024),
        # 3 M-tiles and 3 N-tiles: clusters of 2 or 4 would round the grid up past m and n
        (2, 384, 384, 512),
    ],
)
def test_bmm_mxfp8_cute_dsl_mxfp8_output(layout, auto_tuning, b, m, n, k):
    """float8_e4m3fn output + out_scale equals the bf16 result passed through mxfp8_quantize,
    bit for bit, and stores nothing past out_scale; ``interleaved`` reads A from and writes
    out to [m, b, *] storage, with out_scale covering the [m, b * n] row (a grouped projection
    feeding one GEMM)."""
    if tuple(get_compute_capability(torch.device("cuda"))) != (10, 7):
        pytest.skip("bmm_mxfp8 cute-dsl backend requires SM107.")
    torch.manual_seed(0)
    x = torch.randn([b, m, k], device="cuda", dtype=torch.bfloat16)
    x = x * torch.exp(torch.randn([b, m, 1], device="cuda")).bfloat16()
    weight = torch.randn([b, n, k], device="cuda", dtype=torch.bfloat16) * 0.05
    a, a_scale = mxfp8_quantize(x, True)
    w, w_scale = mxfp8_quantize(weight, True)
    if layout == "interleaved":
        a = a.transpose(0, 1).contiguous().transpose(0, 1)  # [m, b, k] storage
    ref = torch.empty([b, m, n], device="cuda", dtype=torch.bfloat16)
    bmm_mxfp8(
        a,
        w.transpose(-2, -1),
        a_scale,
        w_scale,
        torch.bfloat16,
        ref,
        backend="cute-dsl",
    )
    if layout == "interleaved":
        storage = torch.empty([m, b * n], device="cuda", dtype=torch.float8_e4m3fn)
        out = storage.view(m, b, n).transpose(0, 1)
        ref_q, ref_s = mxfp8_quantize(ref.transpose(0, 1).reshape(m, b * n), True)
    else:
        storage = out = torch.empty([b, m, n], device="cuda", dtype=torch.float8_e4m3fn)
        ref_q, ref_s = mxfp8_quantize(ref.reshape(b * m, n), True)
    # Independent oracle: the strided A must reach the GEMM as the same values.
    expected = torch.bmm(x.float(), weight.float().transpose(-2, -1))
    cos_sim = F.cosine_similarity(expected.reshape(-1), ref.float().reshape(-1), dim=0)
    assert cos_sim > 0.99, f"cosine similarity {cos_sim:.4f}"
    guard = 4096
    scale_buf = torch.full(
        [ref_s.numel() + guard], 0xAB, device="cuda", dtype=torch.uint8
    )
    out_scale = scale_buf[: ref_s.numel()]
    if auto_tuning:
        gemm_base.AutoTuner.get().clear_cache()  # tune afresh, not from an earlier test's entry
    with warnings.catch_warnings(record=True) as caught, autotune(auto_tuning):
        warnings.simplefilter("always")
        bmm_mxfp8(
            a,
            w.transpose(-2, -1),
            a_scale,
            w_scale,
            torch.float8_e4m3fn,
            out,
            backend="cute-dsl",
            out_scale=out_scale,
        )
    assert not [
        w for w in caught if "falling back to default tactic=-1" in str(w.message)
    ]
    assert torch.equal(
        storage.view(torch.uint8).reshape(-1), ref_q.view(torch.uint8).reshape(-1)
    )
    assert torch.equal(out_scale, ref_s.view(torch.uint8).reshape(-1))
    assert (scale_buf[ref_s.numel() :] == 0xAB).all()


def test_bmm_mxfp8_fp8_output_needs_out_scale():
    a = torch.empty((1, 128, 128), dtype=torch.float8_e4m3fn)
    b = torch.empty((1, 128, 128), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="needs out_scale"):
        gemm_base._check_bmm_mxfp8_problem_size(  # pyright: ignore[reportPrivateUsage]
            a,
            b,
            torch.empty(512, dtype=torch.uint8),
            torch.empty(512, dtype=torch.uint8),
            torch.float8_e4m3fn,
        )


def test_bmm_mxfp8_sm107_out_scale_geometry():
    geometry = gemm_base._bmm_mxfp8_sm107_out_scale_geometry  # pyright: ignore[reportPrivateUsage]
    b, m, n = 8, 512, 1024
    # contiguous [b, m, n]: batches stacked along rows
    assert geometry((b, m, n), (m * n, n, 1)) == (
        n,
        (m // 128) * n * 4,
        b * m * n // 32,
    )
    # [m, b, n] storage: batches side by side in one [m, b * n] row
    assert geometry((b, m, n), (n, b * n, 1)) == (
        b * n,
        (n // 128) * 512,
        m * b * n // 32,
    )
    # a batch offset that carries into the next row cannot use one constant offset
    assert geometry((4, 128, 128), (49280, 384, 1)) is None
    # unaligned batch start / row pitch
    assert geometry((2, 128, 128), (128 * 128 + 64, 128, 1)) is None
    assert geometry((1, 128, 96), (96 * 128, 96, 1)) is None


def test_bmm_mxfp8_sm107_mxfp8_out_tactic_fits():
    fits = gemm_base._sm107_bmm_mxfp8_mxfp8_out_fits  # pyright: ignore[reportPrivateUsage]
    # clusters that round the CTA grid past m or n
    assert not fits(384, 1024, ((128, 256), (2, 1), False, 128))
    assert not fits(768, 1024, ((256, 128), (4, 1), False, 256))
    assert not fits(128, 384, ((128, 128), (1, 2), False, 128))
    # a 192-wide tile straddles 128-column scale groups
    assert not fits(512, 768, ((128, 192), (1, 1), False, 128))
    assert fits(768, 1024, ((256, 128), (2, 1), False, 256))
    assert fits(16384, 1024, ((256, 256), (2, 4), False, 256))


def test_bmm_mxfp8_cute_dsl_tuning_buckets_cover_kernel_reads():
    config = gemm_base._BMM_MXFP8_CUTE_DSL_TUNING_CONFIG  # pyright: ignore[reportPrivateUsage]
    (spec,) = config.dynamic_tensor_specs
    a_scale = next(c for c in config.constraint_specs if c.input_idx == 2)
    for b, m, k in [(2, 2432, 1024), (8, 512, 1024), (32, 256, 2688), (2, 128, 128)]:
        buckets = spec.gen_tuning_buckets(m)
        assert buckets and all(mb % 128 == 0 for mb in buckets)
        for mb in buckets:
            # the SM107 kernel reads each batch's scales as whole 128-row blocks
            assert a_scale.infer_shape(((b, mb, k),)) >= b * mb * ((k + 127) // 128 * 4)


def test_bmm_mxfp8_cudnn_tuning_buckets_cover_graph_reads(monkeypatch):
    configs = []

    def choose_one(self, custom_op, runners, tuning_config, inputs, *args, **kwargs):
        configs.append(tuning_config)
        return (lambda inputs, tactic: None), -1

    monkeypatch.setattr(AutoTuner, "choose_one", choose_one)
    t = torch.empty(0)
    gemm_base.mxfp8_gemm_sm100(t, t, t, t, t, t, ["cudnn"])
    (config,) = configs
    (spec,) = config.dynamic_tensor_specs
    specs = {c.input_idx: c for c in config.constraint_specs}
    assert 2 in specs  # A_scale grows with the profiled M
    for b, m, k in [(1, 1, 256), (1, 127, 256), (2, 129, 1024), (4, 1000, 160)]:
        # autotune(tuning_buckets=...) may profile an M above the caller's
        for mb in (*spec.gen_tuning_buckets(m), 128, 129, 2048):
            # the cuDNN graph reads A_scale as [b, pad128(M), pad4(k / 32)]
            reads = b * ((mb + 127) // 128 * 128) * ((k // 32 + 3) // 4 * 4)
            assert specs[2].infer_shape(((b, mb, k),)) >= reads


def test_bmm_mxfp8_cudnn_autotune_a_scale_covers_profiled_m(monkeypatch):
    # Autotuning profiles M buckets above the caller's M; each profiling launch
    # must get an A_scale as long as the cuDNN graph reads for the bucket's M.
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("bmm_mxfp8 cudnn backend requires SM10x.")
    if not gemm_base.CUDNN_AVAILABLE:
        pytest.skip("cuDNN is not available.")
    launches = []
    caller_calls = []
    make_runner = gemm_base._cudnn_gemm_mxfp8_runner  # pyright: ignore[reportPrivateUsage]

    def make_recording_runner():
        runner = make_runner()
        forward = runner.forward

        def record(inputs, *args, **kwargs):
            launches.append((tuple(inputs[0].shape), inputs[2].numel()))
            # On the call made with the caller's tensors, input 2 is the caller's A_scale.
            if inputs[0] is a:
                assert inputs[2] is a_scale
                caller_calls.append(inputs[0].shape)
            return forward(inputs, *args, **kwargs)

        runner.forward = record
        return runner

    monkeypatch.setattr(gemm_base, "_cudnn_gemm_mxfp8_runner", make_recording_runner)

    b, m, n, k = 1, 1, 256, 256
    a = torch.randn(b, m, k, device="cuda").to(torch.float8_e4m3fn)
    weight = torch.randn(b, n, k, device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.full((128 * k // 32,), 127, dtype=torch.uint8, device="cuda")
    b_scale = torch.full((b * n * k // 32,), 127, dtype=torch.uint8, device="cuda")
    gemm_base.AutoTuner.get().clear_cache()  # tune afresh, not from an earlier test's entry
    with autotune(True, tuning_buckets=(1, 1000)):
        bmm_mxfp8(
            a,
            weight.transpose(-2, -1),
            a_scale,
            b_scale,
            torch.bfloat16,
            backend="cudnn",
        )
    # With b == 1, mxfp8_quantize's swizzled scale for an A of the profiled shape
    # is as long as the A_scale the cuDNN graph reads for that M.
    needs = {
        shape: mxfp8_quantize(
            torch.zeros(shape, device="cuda", dtype=torch.bfloat16), True
        )[1].numel()
        for shape, _ in launches
    }
    assert caller_calls
    assert any(shape[1] == 1000 for shape, _ in launches)
    assert all(have >= needs[shape] for shape, have in launches), (launches, needs)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_bmm_mxfp8_cute_dsl_autotune_modes(out_dtype):
    """autotune(True) and autotune_v2(mode="tune"), which also races tactic -1 at every M
    bucket, run a batched call on their own profiling buffers and give the untuned result."""
    if tuple(get_compute_capability(torch.device("cuda"))) != (10, 7):
        pytest.skip("bmm_mxfp8 cute-dsl backend requires SM107.")
    b, m, n, k = 2, 384, 384, 512
    torch.manual_seed(0)
    x = torch.randn([b, m, k], device="cuda", dtype=torch.bfloat16)
    w = torch.randn([b, n, k], device="cuda", dtype=torch.bfloat16) * 0.05
    a, a_scale = mxfp8_quantize(x, True)
    q, q_scale = mxfp8_quantize(w, True)
    mxfp8_out = out_dtype == torch.float8_e4m3fn

    def run():
        out_scale = (
            torch.empty(b * m * n // 32, device="cuda", dtype=torch.uint8)
            if mxfp8_out
            else None
        )
        out = bmm_mxfp8(
            a,
            q.transpose(-2, -1),
            a_scale,
            q_scale,
            out_dtype,
            backend="cute-dsl",
            out_scale=out_scale,
        )
        torch.cuda.synchronize()
        return out.view(torch.uint8) if mxfp8_out else out, out_scale

    ref, ref_scale = run()
    for ctx in (autotune(True), autotune_v2(mode="tune", persistent_cache=False)):
        gemm_base.AutoTuner.get().clear_cache()
        with ctx:
            out, out_scale = run()
        if mxfp8_out:
            assert torch.equal(out, ref) and torch.equal(out_scale, ref_scale)
        else:
            cos = F.cosine_similarity(
                out.float().reshape(-1), ref.float().reshape(-1), dim=0
            )
            assert cos > 0.999


def _bmm_mxfp8_cudnn_gate():
    major, minor = get_compute_capability(torch.device("cuda"))
    if not bmm_mxfp8.is_backend_supported("cudnn", major * 10 + minor):
        pytest.skip("bmm_mxfp8 cudnn backend requires SM100+.")


# The fuzzer has no strided-out axis, so the cuDNN refusal is anchored here (#10789).
def test_bmm_mxfp8_cudnn_refuses_strided_out_without_override_shape(monkeypatch):
    """The cuDNN requirement refuses a strided out when the override-shape path
    is unavailable, instead of writing it packed past the view (#10789)."""
    _bmm_mxfp8_cudnn_gate()
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    A = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    Bq = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    # E8M0 127 is 1.0; 2048 is the 128x4 swizzled length for 256 rows, k=256.
    A_scale = torch.full((2048,), 127, dtype=torch.uint8)
    B_scale = torch.full((2048,), 127, dtype=torch.uint8)
    buf = torch.empty((2, 128, 320), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a contiguous out"):
        gemm_base._cudnn_bmm_mxfp8_requirement(  # pyright: ignore[reportPrivateUsage]
            A, B, A_scale, B_scale, torch.bfloat16, out=buf[..., :128], backend="cudnn"
        )


def test_bmm_mxfp8_cudnn_requirement_returns_false_for_auto(monkeypatch):
    """backend="auto" drops cuDNN for a strided out instead of raising (#10789)."""
    _bmm_mxfp8_cudnn_gate()
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    A = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    Bq = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    A_scale = torch.full((2048,), 127, dtype=torch.uint8)
    B_scale = torch.full((2048,), 127, dtype=torch.uint8)
    buf = torch.empty((2, 128, 320), dtype=torch.bfloat16)
    assert not gemm_base._cudnn_bmm_mxfp8_requirement(  # pyright: ignore[reportPrivateUsage]
        A, B, A_scale, B_scale, torch.bfloat16, out=buf[..., :128], backend="auto"
    )


def test_bmm_mxfp8_cudnn_requires_contiguous_out_in_fallback_without_override_shape(
    monkeypatch,
):
    """Without the override-shape path, the tactic-failure fallback's per-shape
    graph still refuses a strided out instead of writing it packed (#10789)."""
    _bmm_mxfp8_cudnn_gate()
    pytest.importorskip("cudnn")
    # _cudnn_gemm_mxfp8_runner is a plain function, not lru_cached: nothing to clear.
    runner = gemm_base._cudnn_gemm_mxfp8_runner()  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(runner, "_use_override_shape", False)
    A = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    Bq = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    A_scale = torch.full((2048,), 127, dtype=torch.uint8)
    B_scale = torch.full((2048,), 127, dtype=torch.uint8)
    buf = torch.empty((2, 128, 320), dtype=torch.bfloat16)
    workspace = torch.zeros(1024, dtype=torch.uint8)
    inputs = [A, B, A_scale, B_scale, buf[..., :128], workspace]
    with (
        pytest.warns(UserWarning, match="falling back to default tactic=-1"),
        pytest.raises(ValueError, match="requires a contiguous out"),
    ):
        runner.forward(inputs, tactic=0)


def test_bmm_mxfp8_cudnn_fallback_retries_override_graph_for_strided_out(monkeypatch):
    """With the override-shape path, the tactic-failure fallback retries the
    override graph with tactic=-1, which writes a strided out in place (#10789)."""
    _bmm_mxfp8_cudnn_gate()
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("SM8x runs no cuDNN MXFP8 kernel")
    pytest.importorskip("cudnn")
    if not gemm_base._is_cudnn_override_shape_available():  # pyright: ignore[reportPrivateUsage]
        pytest.skip("The cuDNN override-shape path requires cuDNN >= 9.23.1.")
    runner = gemm_base._cudnn_gemm_mxfp8_runner()  # pyright: ignore[reportPrivateUsage]
    get_override_graph = runner._get_override_graph

    def fail_tuned_tactic(a, b, out, tactic=-1, shared=False):
        if tactic != -1:
            raise RuntimeError("simulated tactic failure")
        return get_override_graph(a, b, out, tactic=tactic, shared=shared)

    monkeypatch.setattr(runner, "_get_override_graph", fail_tuned_tactic)
    A = torch.zeros((2, 128, 256), device="cuda").to(torch.float8_e4m3fn)
    Bq = torch.zeros((2, 128, 256), device="cuda").to(torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    A_scale = torch.full((2048,), 127, dtype=torch.uint8, device="cuda")
    B_scale = torch.full((2048,), 127, dtype=torch.uint8, device="cuda")
    # Zero inputs give a zero product: a packed write would leave view rows
    # at the sentinel and zero cells past the view.
    buf = torch.full((2, 128, 320), -123.0, dtype=torch.bfloat16, device="cuda")
    workspace = torch.empty(
        gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"
    )
    inputs = [A, B, A_scale, B_scale, buf[..., :128], workspace]
    with pytest.warns(
        UserWarning,
        match=r"falling back to default tactic=-1.*simulated tactic failure",
    ):
        runner.forward(inputs, tactic=0)
    assert torch.all(buf[..., :128] == 0)
    assert torch.all(buf[..., 128:] == -123.0)


def test_bmm_mxfp8_cudnn_allows_contiguous_out_without_override_shape(monkeypatch):
    """A contiguous out stays eligible on the strideless cuDNN path (#10789)."""
    _bmm_mxfp8_cudnn_gate()
    pytest.importorskip("cudnn")
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    A = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    Bq = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn)
    B = Bq.transpose(1, 2)
    A_scale = torch.full((2048,), 127, dtype=torch.uint8)
    B_scale = torch.full((2048,), 127, dtype=torch.uint8)
    out = torch.empty((2, 128, 128), dtype=torch.bfloat16)
    assert gemm_base._cudnn_bmm_mxfp8_requirement(  # pyright: ignore[reportPrivateUsage]
        A, B, A_scale, B_scale, torch.bfloat16, out=out, backend="cudnn"
    )


@pytest.mark.parametrize("cc", [(8, 0), (8, 9)])
def test_bmm_mxfp8_cudnn_sm8x_emulation_allows_strided_out_without_override_shape(
    monkeypatch, cc
):
    """SM8x dispatch goes to sm8x_mxfp8_runner for every backend, so a strided
    out stays eligible without the override-shape path (#10789)."""
    monkeypatch.setattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _dev: cc)
    A = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn, device="cuda")
    Bq = torch.empty((2, 128, 256), dtype=torch.float8_e4m3fn, device="cuda")
    B = Bq.transpose(1, 2)
    A_scale = torch.full((2048,), 127, dtype=torch.uint8, device="cuda")
    B_scale = torch.full((2048,), 127, dtype=torch.uint8, device="cuda")
    buf = torch.empty((2, 128, 320), dtype=torch.bfloat16, device="cuda")
    assert gemm_base._cudnn_bmm_mxfp8_requirement(  # pyright: ignore[reportPrivateUsage]
        A, B, A_scale, B_scale, torch.bfloat16, out=buf[..., :128], backend="cudnn"
    )
    assert gemm_base._cudnn_bmm_mxfp8_requirement(  # pyright: ignore[reportPrivateUsage]
        A, B, A_scale, B_scale, torch.bfloat16, out=buf[..., :128], backend="auto"
    )


if __name__ == "__main__":
    pytest.main([__file__])
