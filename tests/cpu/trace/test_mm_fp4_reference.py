"""CPU tests for the ``mm_fp4`` trace reference and its declared shapes.

The reference must read the inputs the way ``mm_fp4`` reads them. E2M1 codes
are packed two per byte along K. Block scales are in the 128x4-swizzled
buffer layout, and B's scales are the transposed view of that buffer. These
tests build such inputs on CPU and compare the reference with a plain
decode-then-matmul.
"""

import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

FP4_JSON = (
    Path(__file__).resolve().parents[2]
    / "trace/fi_trace_out/gemm_fp4_v2_N2048_K7168_block_size16.json"
)


@pytest.fixture(autouse=True)
def _no_trace_dump_dir(monkeypatch):
    """fi_trace() without save_dir writes to FLASHINFER_TRACE_DUMP_DIR. Clear
    it so these tests write only to their own tmp_path."""
    monkeypatch.delenv("FLASHINFER_TRACE_DUMP_DIR", raising=False)


# E2M1 magnitudes for codes 0..7; bit 3 is the sign.
_E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    mag = torch.tensor(_E2M1_MAGNITUDES)[codes & 7]
    return torch.where((codes & 8) != 0, -mag, mag)


def _pack_along_k(codes: torch.Tensor) -> torch.Tensor:
    """[rows, K] codes -> [rows, K // 2] uint8, low nibble = even column."""
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)


def _scale_buffer(grid: torch.Tensor, block_size: int) -> torch.Tensor:
    """The 2-D 128x4 buffer mm_fp4 takes for a [rows, K // block_size] grid of
    scale bytes (uint8, or float8_e4m3fn), laid out by the library's swizzle."""
    from flashinfer.batch_invariant.quantization.layout import swizzle_sf_128x4

    rows, cols = grid.shape
    buf = swizzle_sf_128x4(grid.view(torch.uint8), rows, cols * block_size, block_size)
    return buf.reshape((rows + 127) // 128 * 128, (cols + 3) // 4 * 4).view(grid.dtype)


def _make_case(m: int, n: int, k: int, block_size: int, seed: int = 0):
    """Return (mm_fp4 inputs, expected fp32 product)."""
    gen = torch.Generator().manual_seed(seed)
    a_codes = torch.randint(0, 16, (m, k), generator=gen)
    w_codes = torch.randint(0, 16, (n, k), generator=gen)  # weight [N, K]
    if block_size == 16:
        # NVFP4: E4M3 scales. These values are exact in E4M3.
        choices = torch.tensor([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
        a_sf = choices[torch.randint(0, 8, (m, k // 16), generator=gen)]
        w_sf = choices[torch.randint(0, 8, (n, k // 16), generator=gen)]
        a_buf = _scale_buffer(a_sf.to(torch.float8_e4m3fn), 16)
        w_buf = _scale_buffer(w_sf.to(torch.float8_e4m3fn), 16)
    else:
        # MXFP4: UE8M0 scale bytes, value = 2 ** (byte - 127).
        a_exp = torch.randint(124, 131, (m, k // 32), generator=gen)
        w_exp = torch.randint(124, 131, (n, k // 32), generator=gen)
        a_sf = torch.pow(2.0, a_exp.float() - 127)
        w_sf = torch.pow(2.0, w_exp.float() - 127)
        a_buf = _scale_buffer(a_exp.to(torch.uint8), 32)
        w_buf = _scale_buffer(w_exp.to(torch.uint8), 32)
    a = _decode_e2m1(a_codes) * a_sf.repeat_interleave(block_size, dim=1)
    w = _decode_e2m1(w_codes) * w_sf.repeat_interleave(block_size, dim=1)
    inputs = dict(
        A=_pack_along_k(a_codes),  # [M, K // 2]
        B=_pack_along_k(w_codes).T,  # [K // 2, N], the view mm_fp4 takes
        a_descale=a_buf,
        b_descale=w_buf.T,  # transposed view of B's scale buffer
        block_size=block_size,
    )
    return inputs, a @ w.T


@pytest.mark.cpu_only
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize(
    "m,n,k", [(128, 128, 64), (3, 256, 96), (130, 64, 128), (0, 64, 128)]
)
def test_mm_fp4_reference_matches_dequantized_matmul(m, n, k, block_size):
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(m, n, k, block_size)
    out = mm_fp4_trace.reference(**inputs)
    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
def test_mm_fp4_reference_reads_the_sign_bit():
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 1, 2, 16
    ones = torch.ones(n, 1, dtype=torch.float8_e4m3fn)
    inputs = dict(
        A=_pack_along_k(torch.full((m, k), 0xC)),  # -2.0
        B=_pack_along_k(torch.full((n, k), 0x6)).T,  # 4.0
        a_descale=_scale_buffer(ones[:m], 16),
        b_descale=_scale_buffer(ones, 16).T,
    )
    out = mm_fp4_trace.reference(**inputs)
    assert torch.equal(out.float(), torch.full((m, n), -2.0 * 4.0 * k))


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"), reason="torch has no float4_e2m1fn_x2"
)
def test_mm_fp4_reference_accepts_float4_dtype():
    """mm_fp4 also takes A and B as float4_e2m1fn_x2; the reference reads them
    as the same bytes."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(130, 64, 128, 16, seed=3)
    as_fp4 = dict(
        inputs,
        A=inputs["A"].view(torch.float4_e2m1fn_x2),
        B=inputs["B"].view(torch.float4_e2m1fn_x2),
    )
    out = mm_fp4_trace.reference(**as_fp4).float()
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


# Byte offset at which nvfp4_quantize(..., SfLayout.layout_128x4) writes the
# scale of block (row, column), as recorded from the library. The input is
# 130 x 128: 8 scale columns, and rows padded to 256. The rows and columns
# cross every boundary of the 128x4 layout (32 rows, 128 rows, 4 columns).
_QUANTIZER_SCALE_OFFSETS = {
    (0, 0): 0,
    (0, 3): 3,
    (0, 4): 512,
    (0, 7): 515,
    (1, 0): 16,
    (1, 3): 19,
    (1, 4): 528,
    (1, 7): 531,
    (31, 0): 496,
    (31, 3): 499,
    (31, 4): 1008,
    (31, 7): 1011,
    (32, 0): 4,
    (32, 3): 7,
    (32, 4): 516,
    (32, 7): 519,
    (33, 0): 20,
    (33, 3): 23,
    (33, 4): 532,
    (33, 7): 535,
    (63, 0): 500,
    (63, 3): 503,
    (63, 4): 1012,
    (63, 7): 1015,
    (64, 0): 8,
    (64, 3): 11,
    (64, 4): 520,
    (64, 7): 523,
    (127, 0): 508,
    (127, 3): 511,
    (127, 4): 1020,
    (127, 7): 1023,
    (128, 0): 1024,
    (128, 3): 1027,
    (128, 4): 1536,
    (128, 7): 1539,
    (129, 0): 1040,
    (129, 3): 1043,
    (129, 4): 1552,
    (129, 7): 1555,
}


@pytest.mark.cpu_only
def test_unswizzle_matches_quantizer_placement():
    """_unswizzle_sf_128x4 (used by the reference) finds each scale where the
    quantizer writes it. The offsets are recorded, not computed by a swizzle,
    so this does not compare one swizzle implementation with another."""
    from flashinfer.trace.templates.gemm import _unswizzle_sf_128x4

    buf = torch.zeros(256 * 8, dtype=torch.uint8)
    expected = torch.zeros(130, 8, dtype=torch.uint8)
    for i, ((r, c), offset) in enumerate(sorted(_QUANTIZER_SCALE_OFFSETS.items())):
        buf[offset] = i + 1
        expected[r, c] = i + 1
    assert torch.equal(_unswizzle_sf_128x4(buf, 130, 8), expected)


@pytest.mark.cpu_only
def test_unpack_e2m1_matches_library_cpu_decoder():
    """The reference's E2M1 decode agrees with fp4_quantization's own CPU decoder,
    which the reference does not share code with."""
    from flashinfer.quantization.fp4_quantization import (
        _e2m1_and_ufp8sf_scale_to_float_cpu,
    )
    from flashinfer.trace.templates.gemm import _unpack_e2m1

    codes = torch.arange(64).remainder(16).reshape(2, 32)
    packed = _pack_along_k(codes)
    unit_scales = torch.full((2, 1), 127, dtype=torch.uint8)  # UE8M0 2**0
    expected = _e2m1_and_ufp8sf_scale_to_float_cpu(
        packed, unit_scales, None, 32, 0, is_sf_swizzled_layout=False
    )
    torch.testing.assert_close(_unpack_e2m1(packed), expected.float(), atol=0, rtol=0)


@pytest.mark.cpu_only
def test_mm_fp4_reference_reads_float8_typed_mxfp4_scales():
    """mm_fp4 accepts MXFP4 scales typed float8_e4m3fn as well as uint8. It reads
    the same UE8M0 bytes, so the reference gives the same result for both."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(130, 64, 128, 32, seed=7)
    as_float8 = dict(
        inputs,
        a_descale=inputs["a_descale"].view(torch.float8_e4m3fn),
        b_descale=inputs["b_descale"].view(torch.float8_e4m3fn),
    )
    out = mm_fp4_trace.reference(**as_float8).float()
    torch.testing.assert_close(out, mm_fp4_trace.reference(**inputs).float())
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
def test_mm_fp4_reference_applies_alpha():
    """alpha (NVFP4's global scale) multiplies the output, as in mm_fp4.

    Also checks that a per-token alpha and scales of another dtype are
    refused.
    """
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(130, 64, 128, 16, seed=5)
    alpha = torch.tensor([0.25])
    out = mm_fp4_trace.reference(**inputs, alpha=alpha).float()
    torch.testing.assert_close(out, expected * 0.25, rtol=1e-2, atol=1e-2)
    # A Python float alpha gives the same output.
    torch.testing.assert_close(
        mm_fp4_trace.reference(**inputs, alpha=0.25).float(), out, rtol=0, atol=0
    )
    # A one-value alpha of another shape leaves the output [M, N].
    out = mm_fp4_trace.reference(**inputs, alpha=alpha.reshape(1, 1, 1))
    assert out.shape == (130, 64)

    # The template declares one global alpha, so a per-token alpha is refused.
    with pytest.raises(ValueError):
        mm_fp4_trace.reference(**inputs, alpha=torch.ones(130))
    # Scales of another dtype are refused, not reinterpreted.
    bad = dict(inputs, a_descale=inputs["a_descale"].float())
    with pytest.raises(ValueError):
        mm_fp4_trace.reference(**bad)


@pytest.mark.cpu_only
def test_mm_fp4_json_reference_matches_source(tmp_path):
    """The committed JSON must be the definition the template renders now.

    The whole definition is compared (reference, init, axes, inputs and the
    rest), so a template change cannot leave a stale copy behind. The trace
    is written to tmp_path, so a dump directory set to the fixture's cannot
    overwrite the committed file first.
    """
    import flashinfer

    committed = json.loads(FP4_JSON.read_text())
    m, k, n, bs = 128, 7168, 2048, 16
    definition = flashinfer.gemm.mm_fp4.fi_trace(
        save_dir=tmp_path,
        a=torch.zeros(m, k // 2, dtype=torch.uint8),
        b=torch.zeros(n, k // 2, dtype=torch.uint8).T,
        a_descale=torch.ones(m, k // bs, dtype=torch.float8_e4m3fn),
        b_descale=torch.ones(n, k // bs, dtype=torch.float8_e4m3fn).T,
        block_size=bs,
    )
    assert committed == json.loads(json.dumps(definition))
    # The constraints admit the traced call and refuse an empty batch,
    # which mm_fp4 does not run.
    axes = {k: v["value"] for k, v in committed["axes"].items() if "value" in v}
    for rows, ok in ((128, True), (1, True), (0, False)):
        env = dict(axes, M=rows, M_padded=(rows + 127) // 128 * 128)
        assert all(eval(c, {}, env) for c in committed["constraints"]) is ok  # noqa: S307


def _json_check():
    doc = json.loads(FP4_JSON.read_text())
    namespace: dict = {}
    exec(doc["check"], namespace)  # noqa: S102
    (check,) = [v for k, v in namespace.items() if not k.startswith("__")]
    return check


@pytest.mark.cpu_only
def test_mm_fp4_json_check_fails_nan_output():
    """The committed JSON's check fails an all-NaN output. A check that allows
    every element to mismatch and compares cosine similarity over finite
    pairs only passes it."""
    check = _json_check()
    ref = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    assert check(ref, ref.clone())
    # One output may come in a list on one side, as default_check accepts.
    assert check(ref, [ref.clone()])
    assert not check(ref, torch.full_like(ref, float("nan")))
    # Also when every element may mismatch: with no finite pair, the
    # cosine check fails instead of comparing two empty vectors.
    nan = torch.full_like(ref, float("nan"))
    assert not check(ref, nan, max_mismatch_pct=100.0, min_cos_sim=0.9)
    assert not check(nan, ref, max_mismatch_pct=100.0, min_cos_sim=0.9)
    # One NaN element fails too, though the budget would allow one mismatch
    # and the finite pair alone is parallel.
    one_nan = torch.tensor([[1.0, float("nan")]], dtype=torch.bfloat16)
    assert not check(ref, one_nan, max_mismatch_pct=50.0, min_cos_sim=0.9)
    assert not check(ref, one_nan, max_mismatch_pct=50.0)
    # Non-finite values must agree exactly too: NaN against +inf and +inf
    # against -inf fail; the same infinity passes.
    inf = torch.tensor([[1.0, float("inf")]], dtype=torch.bfloat16)
    assert not check(inf, one_nan, max_mismatch_pct=50.0)
    assert not check(inf, -inf, max_mismatch_pct=100.0)
    assert check(inf, inf.clone())
    assert check(nan, nan.clone(), max_mismatch_pct=100.0, min_cos_sim=0.9)


@pytest.mark.cpu_only
def test_mm_fp4_json_check_matches_nan_where_the_reference_has_nan():
    """A NaN in the reference (from a NaN scale byte) matches a NaN in the
    output at the same element. A NaN anywhere else still fails."""
    check = _json_check()
    ref = torch.tensor([[float("nan"), 2.0]], dtype=torch.bfloat16)
    assert check(ref, ref.clone())
    assert not check(ref, torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16))
    assert not check(ref, torch.full_like(ref, float("nan")))


@pytest.mark.cpu_only
def test_mm_fp4_json_check_fails_uniform_scale_error():
    """The committed JSON's check fails an output off by a uniform scale (a
    missing alpha of 0.5), which cosine similarity cannot see."""
    check = _json_check()
    ref = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    assert check(ref, ref.clone())
    assert not check(ref, ref * 2)


@pytest.mark.cpu_only
def test_mm_fp4_json_check_finds_one_mismatch_in_a_large_output():
    """One wrong element among 2**25 fails the check. A float32 mean of the
    closeness mask rounds that share of mismatches to zero."""
    check = _json_check()
    ref = torch.ones(4096, 8192, dtype=torch.bfloat16)
    actual = ref.clone()
    actual[0, 0] = 2.0
    assert check(ref, ref.clone())
    assert not check(ref, actual)
    # With a budget the mismatches are counted too: about 2.98e-6 percent.
    assert not check(ref, actual, max_mismatch_pct=1e-6)
    assert check(ref, actual, max_mismatch_pct=1e-5)


@pytest.mark.cpu_only
def test_mm_fp4_json_reference_runs_standalone(monkeypatch):
    """The committed JSON's reference runs with flashinfer unimportable, and
    agrees with the plain decode-then-matmul."""
    inputs, expected = _make_case(3, 256, 96, 16)
    doc = json.loads(FP4_JSON.read_text())
    for name in [m for m in sys.modules if m.split(".")[0] == "flashinfer"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "flashinfer", None)  # import raises
    namespace: dict = {}
    exec(doc["reference"], namespace)  # noqa: S102
    out = namespace["_mm_fp4_reference"](**inputs)
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
def test_mm_fp4_trace_reads_k_and_n_from_packed_inputs():
    """Without block_size, the trace records mm_fp4's default of 16."""
    import flashinfer

    m, n, k = 3, 256, 512
    inputs, _ = _make_case(m, n, k, 16)
    defn = flashinfer.gemm.mm_fp4.fi_trace(
        a=inputs["A"],
        b=inputs["B"],
        a_descale=inputs["a_descale"],
        b_descale=inputs["b_descale"],
    )
    assert defn["axes"]["K"]["value"] == k
    assert defn["axes"]["N"]["value"] == n
    assert defn["name"].endswith(f"_N{n}_K{k}_block_size16")
    # fi_trace gets the call's keywords unbound, so the template assumes
    # mm_fp4's defaults for the ones left out; they must stay mm_fp4's.
    params = inspect.signature(inspect.unwrap(flashinfer.gemm.mm_fp4)).parameters
    assumed = {
        "block_size": 16,
        "out_dtype": torch.bfloat16,
        "use_nvfp4": True,
        "use_8x4_sf_layout": False,
        "backend": "auto",
        "enable_pdl": True,
    }
    assert {key: params[key].default for key in assumed} == assumed


def _trace_case(m, n, k, **kwargs):
    import flashinfer

    inputs, _ = _make_case(m, n, k, 16)
    kwargs = {"block_size": 16, **kwargs}
    return flashinfer.gemm.mm_fp4.fi_trace(
        a=inputs["A"],
        b=inputs["B"],
        a_descale=inputs["a_descale"],
        b_descale=inputs["b_descale"],
        **kwargs,
    )


@pytest.mark.cpu_only
def test_mm_fp4_recorded_init_builds_the_traced_n_and_k():
    """The recorded init is replayed with the Var axes only, so its N and K
    defaults must be this definition's, not 2048 and 7168."""
    n, k = 256, 512
    namespace = {}
    exec(_trace_case(3, n, k)["init"], namespace)
    defaults = namespace["_mm_fp4_init"].__kwdefaults__
    assert (defaults["N"], defaults["K"]) == (n, k)


@pytest.mark.cpu_only
def test_mm_fp4_trace_refuses_mxfp4():
    """The definition describes NVFP4 only, so tracing an MXFP4 call raises
    instead of writing a block_size 32 definition. NVFP4 is still traced."""
    import flashinfer

    inputs, _ = _make_case(3, 256, 512, 32)
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(
            a=inputs["A"],
            b=inputs["B"],
            a_descale=inputs["a_descale"],
            b_descale=inputs["b_descale"],
            block_size=32,
        )
    assert _trace_case(3, 256, 512)["name"].endswith("_block_size16")


@pytest.mark.cpu_only
def test_mm_fp4_trace_refuses_k_not_a_multiple_of_block_size():
    """K = 510 has the scale buffers of K = 512 but no whole last block, so
    tracing it raises instead of writing a definition its reference refuses."""
    import flashinfer

    inputs, _ = _make_case(3, 256, 512, 16)
    # Dense operands, so that only the K check can refuse the call.
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(
            a=inputs["A"][:, :255].contiguous(),
            b=inputs["B"][:255].T.contiguous().T,
            a_descale=inputs["a_descale"],
            b_descale=inputs["b_descale"],
            block_size=16,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", ["a_descale", "b_descale"])
def test_mm_fp4_trace_refuses_flat_scales(key):
    """The definition declares 2-D scale buffers, so tracing a call with a
    flattened one raises instead of writing a definition without its axes."""
    import flashinfer

    inputs, _ = _make_case(3, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
    }
    call[key] = call[key].reshape(-1)
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(block_size=16, **call)


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", ["a_descale", "b_descale"])
def test_mm_fp4_trace_refuses_a_call_without_a_scale(key):
    """fi_trace without a scale tensor raises. Otherwise it would write a
    definition with an unknown scale dtype under the full call's name."""
    import flashinfer

    inputs, _ = _make_case(128, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
    }
    del call[key]
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(block_size=16, **call)


@pytest.mark.cpu_only
def test_mm_fp4_trace_and_apply_refuse_an_out_not_shaped_m_n():
    """Tracing and Trace Apply refuse a bfloat16 out that is not [M, N]: a
    solution's [M, N] result would be broadcast into it."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    out = torch.empty(2, 128, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        _trace_case(128, 256, 512, out=out)
    inputs, _ = _make_case(128, 256, 512, 16)
    namespace = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
        "out": out,
    }
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(namespace)


@pytest.mark.cpu_only
def test_mm_fp4_trace_refuses_an_empty_m():
    """An empty M writes no definition: mm_fp4 does not run it, and the init
    could not replay it."""
    with pytest.raises(ValueError):
        _trace_case(0, 256, 512)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "form",
    [
        "a_column_major",
        "b_row_major",
        "b_padded",
        "a_descale_column_major",
        "b_descale_row_major",
        "out_column_major",
    ],
)
def test_mm_fp4_trace_and_apply_refuse_other_layouts(form):
    """mm_fp4's callers pass dense operands. Each other layout below has the
    same shape and the values in another byte order. Tracing and Trace Apply
    refuse each one; the dense call is traced."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 128, 256, 512
    inputs, _ = _make_case(m, n, k, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
    }
    flashinfer.gemm.mm_fp4.fi_trace(**call)
    if form == "a_column_major":
        call["a"] = call["a"].T.contiguous().T
    elif form == "b_row_major":
        call["b"] = call["b"].contiguous()
    elif form == "b_padded":
        wide = torch.zeros(n, k // 2 + 16, dtype=torch.uint8)
        wide[:, : k // 2] = call["b"].T
        call["b"] = wide[:, : k // 2].T
    elif form == "a_descale_column_major":
        call["a_descale"] = call["a_descale"].T.contiguous().T
    elif form == "b_descale_row_major":
        call["b_descale"] = call["b_descale"].contiguous()
    else:
        call["out"] = torch.empty(n, m, dtype=torch.bfloat16).T
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(**call)
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(call)


@pytest.mark.cpu_only
def test_mm_fp4_json_check_budget_is_exact():
    """A mismatch budget is decided from the exact count: 1 wrong element of
    10 passes at 10% and 2 of 10 fail."""
    check = _json_check()
    ref = torch.ones(1, 10, dtype=torch.bfloat16)
    one, two = ref.clone(), ref.clone()
    one[0, 0] = 2.0
    two[0, :2] = 2.0
    assert check(ref, one, max_mismatch_pct=10.0)
    assert not check(ref, two, max_mismatch_pct=10.0)


@pytest.mark.cpu_only
def test_mm_fp4_json_check_cosine_holds_for_large_values():
    """With min_cos_sim, an output of opposite sign near 1e20 fails and an
    identical one passes. A float32 cosine overflows there: to a NaN, which
    passes any threshold, or to an infinite norm, which fails a parallel
    output."""
    check = _json_check()
    ref = torch.tensor([[1e20, 1e20]], dtype=torch.bfloat16)
    flipped = torch.tensor([[1e20, -1e20]], dtype=torch.bfloat16)
    assert check(ref, ref.clone(), max_mismatch_pct=50.0, min_cos_sim=0.9)
    assert not check(ref, flipped, max_mismatch_pct=50.0, min_cos_sim=0.9)
    big = torch.full((1, 4), 1e20, dtype=torch.bfloat16)
    assert check(big, torch.ones_like(big), max_mismatch_pct=100.0, min_cos_sim=0.9)


@pytest.mark.cpu_only
def test_mm_fp4_json_check_cosine_at_the_threshold_bounds():
    """An output equal or parallel to the reference has cosine 1, though
    the float64 quotient rounds below 1 for [1, 1] against [1, 1] or [2, 2].
    A zero reference against another output has cosine 0, which a threshold
    of 0 accepts."""
    check = _json_check()
    ones = torch.ones(1, 2, dtype=torch.bfloat16)
    assert check(ones, ones.clone(), min_cos_sim=1.0)
    assert check(ones, ones * 2, max_mismatch_pct=100.0, min_cos_sim=1.0)
    assert not check(ones, -ones, max_mismatch_pct=100.0, min_cos_sim=1.0)
    zero = torch.zeros(1, 2, dtype=torch.bfloat16)
    other = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16)
    assert check(zero, other, max_mismatch_pct=50.0, min_cos_sim=0.0)
    assert not check(zero, other, max_mismatch_pct=50.0, min_cos_sim=0.1)


@pytest.mark.cpu_only
def test_mm_fp4_json_check_fails_another_output_dtype():
    """The committed JSON's check fails a float16 output with the bfloat16
    reference's values: the definition outputs bfloat16."""
    check = _json_check()
    ref = torch.ones(4, 8, dtype=torch.bfloat16)
    assert check(ref, ref.clone())
    assert not check(ref, ref.to(torch.float16))


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", ["a", "b", "a_descale", "b_descale"])
def test_mm_fp4_apply_refuses_a_none_operand_or_scale(key):
    """Trace Apply refuses a call that passes None for A, B or a scale, or
    omits one, as fi_trace does. So mm_fp4 rejects it, not a solution."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(128, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
    }
    mm_fp4_trace.canonical_inputs(dict(call))
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs({k: v for k, v in call.items() if k != key})
    call[key] = None
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(call)


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", ["b", "a_descale", "b_descale", "out", "alpha"])
def test_mm_fp4_trace_and_apply_refuse_mixed_devices(key):
    """Tracing and Trace Apply refuse an operand, scale, alpha or out on another
    device than A (here the meta device)."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(128, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "out": torch.empty(128, 256, dtype=torch.bfloat16),
        "alpha": torch.ones(1, dtype=torch.float32),
        "block_size": 16,
    }
    mm_fp4_trace.canonical_inputs(dict(call))
    if key in ("b", "b_descale"):
        call[key] = call[key].T.to("meta").T
    else:
        call[key] = call[key].to("meta")
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(**call)
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(call)


@pytest.mark.cpu_only
def test_mm_fp4_apply_writes_the_callers_out():
    """Trace Apply writes a solution's C into the caller's ``out`` and returns
    that buffer, as mm_fp4 does. Without ``out`` it returns the result."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace
    from flashinfer.trace_apply import adapt

    inputs, _ = _make_case(128, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
    }
    result = torch.full((128, 256), 3.0, dtype=torch.bfloat16)

    def solution(**kwargs):
        return result.clone()

    for out in [torch.zeros(128, 256, dtype=torch.bfloat16), None]:
        namespace = mm_fp4_trace.canonical_inputs(dict(call, out=out))
        ret = adapt.adapt_and_call(
            template=mm_fp4_trace,
            fn=solution,
            namespace=namespace,
            dps=False,
            is_inplace=False,
            dests=adapt.output_dests(mm_fp4_trace),
        )
        assert torch.equal(ret, result)
        if out is not None:
            assert ret is out


@pytest.mark.cpu_only
def test_mm_fp4_trace_records_alpha_length():
    """No alpha and a one-value alpha are recorded as ``alpha_len`` 1."""
    for alpha in [None, torch.ones(1, dtype=torch.float32)]:
        defn = _trace_case(3, 256, 512, alpha=alpha)
        assert defn["axes"]["alpha_len"]["value"] == 1
        assert defn["inputs"]["alpha"]["shape"] == ["alpha_len"]
    assert "alpha_len == 1" in defn["constraints"]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "call",
    [
        {"alpha": torch.ones(128, dtype=torch.float32)},
        {"alpha": 0.5},
        {"use_8x4_sf_layout": True},
        {"backend": "trtllm"},
        {"backend": "cake"},
        {"out_dtype": torch.float16},
        {"out": torch.empty(128, 256, dtype=torch.float16)},
        {"block_size": torch.tensor([16, 32])},
    ],
)
def test_mm_fp4_trace_refuses_calls_the_definition_does_not_describe(call):
    """Tracing refuses the calls Trace Apply refuses: a per-token or Python
    float alpha, 8x4 scales, trtllm's shuffled weight and a float16 output.
    So does the cake backend, which runs only a per-token alpha.
    A float alpha has no length to record as alpha_len. A tensor block_size
    is refused as a block_size that is not an int. None of them writes
    a definition under the name a supported call traces to. At M=128 an 8x4
    scale buffer has the 128x4 shape, so only the layout argument tells them
    apart."""
    with pytest.raises(ValueError):
        _trace_case(128, 256, 512, **call)


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", ["a_descale", "b_descale"])
def test_mm_fp4_trace_and_apply_refuse_reshaped_scales(key):
    """Tracing and Trace Apply refuse a 2-D view of a scale buffer's bytes with
    another shape. It would otherwise be recorded with other axes."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(130, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
    }
    # Reshape the dense buffer (B's is b_descale.T) and keep its orientation,
    # so that only the shape check can refuse the call.
    buf = call[key].T if key == "b_descale" else call[key]
    rows, cols = buf.shape
    buf = buf.contiguous().reshape(rows // 2, cols * 2)
    call[key] = buf.T if key == "b_descale" else buf
    with pytest.raises(ValueError):
        flashinfer.gemm.mm_fp4.fi_trace(**call)
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(call)


@pytest.mark.cpu_only
def test_mm_fp4_uint8_scales_trace_and_apply_as_float8():
    """uint8 NVFP4 scales trace like their float8_e4m3fn view.

    A solution gets them as float8_e4m3fn, with the same bytes."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(3, 256, 512, 16)
    a_sf = inputs["a_descale"].view(torch.uint8)
    b_sf = inputs["b_descale"].view(torch.uint8)
    call = dict(a=inputs["A"], b=inputs["B"], a_descale=a_sf, b_descale=b_sf)
    as_float8 = dict(call, a_descale=inputs["a_descale"], b_descale=inputs["b_descale"])
    trace = flashinfer.gemm.mm_fp4.fi_trace
    assert trace(**call, block_size=16) == trace(**as_float8, block_size=16)
    namespace = mm_fp4_trace.canonical_inputs(dict(call, block_size=16))
    assert namespace["a_descale"].dtype == inputs["a_descale"].dtype
    assert torch.equal(namespace["b_descale"].view(torch.uint8), b_sf)


@pytest.mark.cpu_only
def test_mm_fp4_apply_inputs_take_one_alpha_as_shape_1():
    """Trace Apply hands a solution a one-value alpha as shape (1,), the
    definition's shape. It refuses a per-token alpha, so the mm_fp4 call
    stands for it."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(128, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
    }
    scalar = torch.tensor(0.5, dtype=torch.float32)
    namespace = mm_fp4_trace.canonical_inputs(dict(call, alpha=scalar))
    assert namespace["alpha"].shape == (1,)
    assert namespace["block_size"] == 16
    assert mm_fp4_trace.canonical_inputs(dict(call, alpha=None))["alpha"] is None
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(
            dict(call, alpha=torch.ones(3, dtype=torch.float32))
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "call",
    [
        {"use_8x4_sf_layout": True},
        {"backend": "trtllm"},
        {"out_dtype": torch.float16},
        {"out": torch.empty(2, 2, dtype=torch.float16)},
        {"out": []},
        {"a_descale": torch.ones(8, dtype=torch.float8_e4m3fn)},
        {"b_descale": torch.ones(8, dtype=torch.float8_e4m3fn)},
        {"block_size": 32, "use_nvfp4": False},
        {"block_size": 16.0},
        {"block_size": torch.tensor([16, 32])},
        {"use_nvfp4": False},
        {"alpha": torch.ones(1, dtype=torch.float16)},
        {"a_descale": torch.ones(128, 32, dtype=torch.float32)},
        {
            "a": torch.zeros(3, 256, dtype=torch.uint8),
            "b": torch.zeros(256, 248, dtype=torch.uint8).T,
        },
        {
            "a": torch.zeros(3, 256, dtype=torch.float32),
            "b": torch.zeros(256, 256, dtype=torch.uint8).T,
        },
    ],
)
def test_mm_fp4_apply_keeps_calls_the_definition_does_not_describe(call):
    """These calls share the definition name. They are 8x4 scales, trtllm's
    shuffled weight and a float16 output (out_dtype or out). So are flat or
    float32 scale buffers, float32 A, and A and B with different packed K.
    An MXFP4
    call would route to a block_size 32 name. A float block_size of 16.0,
    which mm_fp4 runs, would reach a solution as a float; a tensor block_size
    is refused the same way. use_nvfp4=False, which
    mm_fp4 refuses with block_size 16, and a float16 alpha would be
    recorded as this definition. Trace Apply refuses them, so the mm_fp4
    call stands."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(128, 256, 512, 16)
    default = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "use_8x4_sf_layout": False,
        "backend": "auto",
        "out_dtype": torch.bfloat16,
    }
    mm_fp4_trace.canonical_inputs(dict(default))
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(dict(default, **call))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backend", ["cudnn", "cutlass", "cute-dsl", "cutedsl_low_latency", "b12x"]
)
def test_mm_fp4_apply_keeps_calls_that_name_a_backend(backend):
    """Trace Apply substitutes only backend="auto" calls. A call that names a
    backend keeps mm_fp4's own checks for it. Tracing still records it."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(128, 256, 512, 16)
    call = {
        "a": inputs["A"],
        "b": inputs["B"],
        "a_descale": inputs["a_descale"],
        "b_descale": inputs["b_descale"],
        "block_size": 16,
        "backend": "auto",
    }
    mm_fp4_trace.canonical_inputs(dict(call))
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(dict(call, backend=backend))
    # A solution does not get enable_pdl, so a call that turns PDL off stays.
    mm_fp4_trace.canonical_inputs(dict(call, enable_pdl=True))
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(dict(call, enable_pdl=False))
    with pytest.raises(ValueError):
        mm_fp4_trace.canonical_inputs(dict(call, enable_pdl=0))
    assert _trace_case(128, 256, 512, backend=backend)["name"].startswith(
        "gemm_fp4_v2_"
    )


@pytest.mark.cpu_only
def test_mm_fp4_apply_binds_calls_with_skip_check():
    """skip_check, which @backend_requirement adds, is not in mm_fp4's
    signature. A call with it still binds, positional operands and defaults
    included, so it gets the definition name with _block_size16. An API
    without the decorator keeps skip_check, which it does not take. A call
    that does not bind (a misspelled keyword, or A passed twice) raises, so
    Apply hands it to mm_fp4, which reports it."""
    import flashinfer.gemm
    from flashinfer.trace.templates.gemm import mm_fp4_trace
    from flashinfer.trace_apply.apply import _decorator_keywords, bind_namespace

    # Apply binds against the undecorated function, as the trace registry
    # holds it, with the keywords of the live API's decorators.
    original = inspect.unwrap(flashinfer.gemm.mm_fp4)
    drop = _decorator_keywords(flashinfer.gemm.mm_fp4)
    assert drop == ("skip_check",)
    inputs, _ = _make_case(128, 256, 512, 16)
    operands = (inputs["A"], inputs["B"], inputs["a_descale"], inputs["b_descale"])
    keywords = dict(zip(("a", "b", "a_descale", "b_descale"), operands, strict=True))
    for args, kwargs in [((), keywords), (operands, {})]:
        namespace = bind_namespace(original, args, dict(kwargs, skip_check=False), drop)
        assert "skip_check" not in namespace
        assert namespace["a"] is inputs["A"]
        assert mm_fp4_trace.canonical_inputs(namespace)["block_size"] == 16

    # An API without @backend_requirement does not take skip_check.
    def plain(a, b=1):
        return a

    assert _decorator_keywords(plain) == ()
    assert "skip_check" in bind_namespace(plain, (0,), {"skip_check": False})
    for args, kwargs in [
        ((), dict(keywords, out_dytpe=torch.float16)),
        (operands[:1], keywords),
    ]:
        with pytest.raises(TypeError):
            bind_namespace(original, args, dict(kwargs, skip_check=False), drop)


@pytest.mark.cpu_only
def test_apply_binds_skip_check_only_for_a_template_that_opts_in(monkeypatch, tmp_path):
    """mm_bf16 also has @backend_requirement, but its template does not opt
    in, so Apply does not drop skip_check before binding its calls.
    mm_bf16(A, B, bias=bias, skip_check=False) does not bind and runs in
    mm_bf16, which refuses these CPU tensors. mm_bf16(a=A, b=B,
    skip_check=False) reaches the gemm_bf16 solution, as the same call
    without skip_check does."""
    import flashinfer.gemm
    import flashinfer.trace_apply as ta
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    assert mm_fp4_trace.binds_decorator_keywords
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    a = torch.randn(8, 64, dtype=torch.bfloat16)
    b = torch.randn(32, 64, dtype=torch.bfloat16).T
    bias = torch.ones(32, dtype=torch.bfloat16)
    name = flashinfer.gemm.mm_bf16.fi_trace(save_dir=tmp_path, a=a, b=b)["name"]
    ran = []

    def solution(**kwargs):
        ran.append(kwargs)
        return torch.zeros(8, 32, dtype=torch.bfloat16)

    ta.enable_apply({name: solution})
    try:
        with pytest.raises(ValueError, match="cuda"):
            flashinfer.gemm.mm_bf16(a, b, bias=bias, skip_check=False)
        assert ran == []
        # mm_bf16 itself would refuse the CPU tensors; the solution's result
        # comes back instead.
        out = flashinfer.gemm.mm_bf16(a=a, b=b, skip_check=False)
        assert len(ran) == 1
        assert torch.equal(out, torch.zeros(8, 32, dtype=torch.bfloat16))
    finally:
        ta.disable_apply()


@pytest.mark.cpu_only
def test_mm_fp4_reference_ignores_autocast():
    """The matmul stays in float32 under autocast.

    Each output is 257 * alpha = 385.5, which bfloat16 rounds to 386. With the
    matmul in bfloat16, 257 is first rounded to 256, and 256 * 1.5 gives 384.
    """
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 1, 8, 272
    a_codes = torch.zeros(m, k, dtype=torch.int64)
    a_codes[:, :256] = 2  # +1.0
    a_codes[:, 256:258] = 1  # +0.5, so each row of A sums to 257
    w_codes = torch.full((n, k), 2, dtype=torch.int64)  # +1.0
    ones = torch.ones(max(m, n), k // 16, dtype=torch.float8_e4m3fn)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = mm_fp4_trace.reference(
            _pack_along_k(a_codes),
            _pack_along_k(w_codes).T,
            _scale_buffer(ones[:m], 16),
            _scale_buffer(ones[:n], 16).T,
            alpha=torch.tensor([1.5]),
            block_size=16,
        )
    assert torch.equal(out.float(), torch.full((m, n), 386.0))


@pytest.mark.cpu_only
def test_mm_fp4_reference_reads_ue8m0_0xff_as_nan():
    """The reference decodes a UE8M0 scale byte 0xFF as NaN (OCP MX spec), not
    2**128. With every code +1.0, the row it scales is NaN (2**128 would give
    inf) and every element of the other row is K."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 2, 128, 128
    a = torch.full((m, k // 2), 0x22, dtype=torch.uint8)  # two codes of +1.0
    b = torch.full((n, k // 2), 0x22, dtype=torch.uint8).T
    a_grid = torch.full((m, k // 32), 127, dtype=torch.uint8)  # UE8M0 127 is 1.0
    a_grid[0, 0] = 255  # row 0, first block of K
    a_sf = _scale_buffer(a_grid, 32)
    b_sf = _scale_buffer(torch.full((n, k // 32), 127, dtype=torch.uint8), 32).T
    out = mm_fp4_trace.reference(a, b, a_sf, b_sf, block_size=32).float()
    assert torch.isnan(out[0]).all()
    assert torch.equal(out[1], torch.full((n,), float(k)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("flush_denormal", [False, True])
def test_mm_fp4_reference_keeps_mxfp4_scales_that_cancel_finite(flush_denormal):
    """UE8M0 scales of 2**127 on A and 2**-127 on B cancel. Every A code is
    +6.0 and every B code is +1.0, so each output is 6 * K. 6 * 2**127 is past
    float32's range. 2**-127 is a float32 denormal. The result must hold with
    denormal flushing on as well."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 2, 128, 128
    a = torch.full((m, k // 2), 0x77, dtype=torch.uint8)  # two codes of +6.0
    b = torch.full((n, k // 2), 0x22, dtype=torch.uint8).T  # two codes of +1.0
    # UE8M0 254 is 2**127 and UE8M0 0 is 2**-127.
    a_sf = _scale_buffer(torch.full((m, k // 32), 254, dtype=torch.uint8), 32)
    b_sf = _scale_buffer(torch.full((n, k // 32), 0, dtype=torch.uint8), 32).T
    # set_flush_denormal returns success, not the previous mode: read the mode
    # from a denormal product so the finally block restores it.
    was_flushing = bool((torch.tensor([2.0**-140]) * 1.0).item() == 0.0)
    if not torch.set_flush_denormal(flush_denormal):
        pytest.skip(f"this CPU cannot set flush_denormal={flush_denormal}")
    try:
        out = mm_fp4_trace.reference(a, b, a_sf, b_sf, block_size=32).float()
    finally:
        torch.set_flush_denormal(was_flushing)
    assert torch.equal(out, torch.full((m, n), 6.0 * k))


@pytest.mark.cpu_only
def test_mm_fp4_init_refuses_mxfp4_block_size():
    """The init builds NVFP4 inputs. With block_size 32 it would give E4M3
    scales that the reference reads as UE8M0, so it refuses 32 first."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    with pytest.raises(ValueError):
        mm_fp4_trace.init(M=128, N=256, K=512, block_size=32, device="cpu")


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"), reason="torch has no float4_e2m1fn_x2"
)
def test_mm_fp4_float4_operands_trace_and_apply_as_uint8():
    """float4_e2m1fn_x2 A and B trace like their uint8 view, and a solution
    gets them as uint8, with the same bytes."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(3, 256, 512, 16)
    call = dict(
        a=inputs["A"],
        b=inputs["B"],
        a_descale=inputs["a_descale"],
        b_descale=inputs["b_descale"],
        block_size=16,
    )
    as_fp4 = dict(
        call,
        a=inputs["A"].view(torch.float4_e2m1fn_x2),
        b=inputs["B"].view(torch.float4_e2m1fn_x2),
    )
    trace = flashinfer.gemm.mm_fp4.fi_trace
    assert trace(**as_fp4) == trace(**call)
    namespace = mm_fp4_trace.canonical_inputs(as_fp4)
    assert namespace["a"].dtype == namespace["b"].dtype == torch.uint8
    assert torch.equal(namespace["b"], inputs["B"])


@pytest.mark.cpu_only
def test_mm_fp4_init_alpha_is_float32_under_a_float64_default(monkeypatch):
    """mm_fp4 takes a float32 alpha; the init builds it in float32 even when
    the default dtype is float64. The quantizer is stubbed (it needs CUDA)."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    def quantize(x, global_sf, sfLayout=None, do_shuffle=False):
        rows, k = x.shape
        return (
            torch.zeros(rows, k // 2, dtype=torch.uint8),
            torch.zeros(rows, k // 16, dtype=torch.uint8),
        )

    monkeypatch.setattr(flashinfer, "nvfp4_quantize", quantize)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        inputs = mm_fp4_trace.init(M=128, N=256, K=512, device="cpu")
    finally:
        torch.set_default_dtype(default)
    assert inputs["alpha"].dtype == torch.float32
