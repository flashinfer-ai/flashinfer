"""CPU tests for the ``mm_fp4`` trace reference and its declared shapes.

The reference must read the inputs the way ``mm_fp4`` reads them. E2M1 codes
are packed two per byte along K. Block scales are in the 128x4-swizzled
buffer layout, and B's scales are the transposed view of that buffer. These
tests build such inputs on CPU and compare the reference with a plain
decode-then-matmul.
"""

import json
from pathlib import Path

import pytest
import torch

FP4_JSON = (
    Path(__file__).resolve().parents[2]
    / "trace/fi_trace_out/gemm_fp4_N2048_K7168_block_size16.json"
)

# E2M1 magnitudes for codes 0..7; bit 3 is the sign.
_E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    mag = torch.tensor(_E2M1_MAGNITUDES)[codes & 7]
    return torch.where((codes & 8) != 0, -mag, mag)


def _pack_along_k(codes: torch.Tensor) -> torch.Tensor:
    """[rows, K] codes -> [rows, K // 2] uint8, low nibble = even column."""
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)


def _swizzle_128x4(grid: torch.Tensor, fill) -> torch.Tensor:
    """Lay out a [rows, cols] scale grid as the 128x4-swizzled 2D buffer.

    Rows are padded to a multiple of 128 and columns to a multiple of 4. The
    padding cells hold ``fill``, so a reference that reads padding instead of
    trimming it gives a wrong product.
    """
    rows, cols = grid.shape
    padded_rows = (rows + 127) // 128 * 128
    padded_cols = (cols + 3) // 4 * 4
    padded = torch.full((padded_rows, padded_cols), fill, dtype=grid.dtype)
    padded[:rows, :cols] = grid
    r = torch.arange(padded_rows).unsqueeze(1)
    c = torch.arange(padded_cols).unsqueeze(0)
    offset = (
        ((r // 128) * (padded_cols // 4) + c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + c % 4
    )
    buf = torch.empty(padded_rows * padded_cols, dtype=grid.dtype)
    buf[offset.reshape(-1)] = padded.reshape(-1)
    return buf.reshape(padded_rows, padded_cols)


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
        a_buf = _swizzle_128x4(a_sf, 448.0).to(torch.float8_e4m3fn)
        w_buf = _swizzle_128x4(w_sf, 448.0).to(torch.float8_e4m3fn)
    else:
        # MXFP4: UE8M0 scale bytes, value = 2 ** (byte - 127).
        a_exp = torch.randint(124, 131, (m, k // 32), generator=gen)
        w_exp = torch.randint(124, 131, (n, k // 32), generator=gen)
        a_sf = torch.pow(2.0, a_exp.float() - 127)
        w_sf = torch.pow(2.0, w_exp.float() - 127)
        a_buf = _swizzle_128x4(a_exp.to(torch.uint8), 200)
        w_buf = _swizzle_128x4(w_exp.to(torch.uint8), 200)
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
@pytest.mark.parametrize("m,n,k", [(128, 128, 64), (3, 256, 96), (130, 64, 128)])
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
    ones = torch.ones(1, 1)
    inputs = dict(
        A=_pack_along_k(torch.full((m, k), 0xC)),  # -2.0
        B=_pack_along_k(torch.full((n, k), 0x6)).T,  # 4.0
        a_descale=_swizzle_128x4(ones, 1.0).to(torch.float8_e4m3fn),
        b_descale=_swizzle_128x4(ones.expand(n, 1), 1.0).to(torch.float8_e4m3fn).T,
    )
    out = mm_fp4_trace.reference(**inputs)
    assert torch.equal(out.float(), torch.full((m, n), -2.0 * 4.0 * k))


def _float4_byte_view_works() -> bool:
    """True if this torch has float4_e2m1fn_x2 and can view it as bytes on CPU."""
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return False
    try:
        torch.zeros(2, 4, dtype=torch.uint8).view(torch.float4_e2m1fn_x2).view(
            torch.uint8
        )
    except (RuntimeError, TypeError):
        return False
    return True


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not _float4_byte_view_works(),
    reason="torch cannot view float4_e2m1fn_x2 as bytes on CPU",
)
def test_mm_fp4_reference_accepts_float4_dtype():
    """The cudnn backend of mm_fp4 also takes A and B as float4_e2m1fn_x2;
    the reference decodes them as the same bytes and gives the same output."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(130, 64, 128, 16, seed=3)
    as_fp4 = dict(
        inputs,
        A=inputs["A"].view(torch.float4_e2m1fn_x2),
        B=inputs["B"].view(torch.float4_e2m1fn_x2),
    )
    out = mm_fp4_trace.reference(**as_fp4).float()
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
    # A 1-D float4 A is refused with the reference's ValueError, as a uint8 one is.
    with pytest.raises(ValueError, match="are not"):
        mm_fp4_trace.reference(**dict(as_fp4, A=as_fp4["A"].flatten()))


@pytest.mark.cpu_only
def test_unswizzle_matches_library_swizzle():
    """_unswizzle_sf_128x4 (used by the reference) finds each scale where the
    library's 128x4 swizzle puts it. The swizzle is
    flashinfer.batch_invariant.quantization.layout.swizzle_sf_128x4, the CPU
    form of the quantizer's offset formula, so this checks more than agreement
    with _swizzle_128x4 here. The 130 x 8 grid crosses every boundary of the
    layout (32 rows, 128 rows, 4 columns)."""
    from flashinfer.batch_invariant.quantization.layout import swizzle_sf_128x4
    from flashinfer.trace.templates.gemm import _unswizzle_sf_128x4

    rows, cols, block_size = 130, 8, 16
    gen = torch.Generator().manual_seed(0)
    # Nonzero bytes, so a scale read from the zero padding does not match.
    grid = torch.randint(1, 256, (rows, cols), generator=gen, dtype=torch.uint8)
    buf = swizzle_sf_128x4(grid, rows, cols * block_size, block_size)
    assert torch.equal(_unswizzle_sf_128x4(buf, rows, cols), grid)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows,cols", [(1, 1), (33, 5), (130, 8), (257, 13)])
def test_unswizzle_matches_library_unswizzle(rows, cols):
    """_unswizzle_sf_128x4, which the trace JSON inlines, reads a padded 128x4
    buffer as the library's unswizzle_sf_128x4 does. The shapes pad rows to a
    multiple of 128 and columns to a multiple of 4."""
    from flashinfer.batch_invariant.quantization.layout import (
        sf_numel,
        unswizzle_sf_128x4,
    )
    from flashinfer.trace.templates.gemm import _unswizzle_sf_128x4

    block_size = 16
    k = cols * block_size
    gen = torch.Generator().manual_seed(rows * 1000 + cols)
    buf = torch.randint(
        0, 256, (sf_numel(rows, k, block_size),), generator=gen, dtype=torch.uint8
    )
    expected = unswizzle_sf_128x4(buf, rows, k, block_size)
    assert torch.equal(_unswizzle_sf_128x4(buf, rows, cols), expected)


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
    """The reference reads MXFP4 scales typed float8_e4m3fn as the same UE8M0
    bytes as uint8 ones (mm_fp4 takes either dtype), so both give one result."""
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
def test_mm_fp4_reference_writes_into_out():
    """With out given, the reference writes C into it and returns it, as
    mm_fp4 does with its out= buffer (the output C is bound to out)."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(130, 64, 128, 16, seed=7)
    out = torch.full((130, 64), float("nan"), dtype=torch.bfloat16)
    got = mm_fp4_trace.reference(**inputs, out=out)
    assert got is out
    torch.testing.assert_close(out, mm_fp4_trace.reference(**inputs))


@pytest.mark.cpu_only
def test_mm_fp4_reference_reads_ue8m0_0xff_as_nan():
    """The reference decodes a UE8M0 scale byte 0xFF as NaN (OCP MX spec), not
    2**128. With every code +1.0, the row it scales is NaN (2**128 would give
    inf) and every element of the other row is K."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 2, 128, 128
    a = torch.full((m, k // 2), 0x22, dtype=torch.uint8)  # two codes of +1.0
    b = torch.full((n, k // 2), 0x22, dtype=torch.uint8).T
    a_sf = torch.full((128, 4), 127, dtype=torch.uint8)  # UE8M0 127 is 1.0
    b_sf = torch.full((n, 4), 127, dtype=torch.uint8).T
    a_sf[0, 0] = 255  # row 0, first block of K
    out = mm_fp4_trace.reference(a, b, a_sf, b_sf, block_size=32).float()
    assert torch.isnan(out[0]).all()
    assert torch.equal(out[1], torch.full((n,), float(k)))


@pytest.mark.cpu_only
def test_mm_fp4_reference_keeps_mxfp4_scales_that_cancel_finite():
    """UE8M0 scales of 2**127 on A and 2**-127 on B cancel. With every A code
    +6.0 and every B code +1.0, each output is 6 * K, although 6 * 2**127 is
    past float32's range."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    m, n, k = 2, 128, 128
    a = torch.full((m, k // 2), 0x77, dtype=torch.uint8)  # two codes of +6.0
    b = torch.full((n, k // 2), 0x22, dtype=torch.uint8).T  # two codes of +1.0
    a_sf = torch.full((128, 4), 254, dtype=torch.uint8)  # UE8M0 254 is 2**127
    b_sf = torch.full((n, 4), 0, dtype=torch.uint8).T  # UE8M0 0 is 2**-127
    out = mm_fp4_trace.reference(a, b, a_sf, b_sf, block_size=32).float()
    assert torch.equal(out, torch.full((m, n), 6.0 * k))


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
    ones = torch.ones(max(m, n), k // 16)
    a_buf = _swizzle_128x4(ones[:m], 448.0).to(torch.float8_e4m3fn)
    w_buf = _swizzle_128x4(ones[:n], 448.0).to(torch.float8_e4m3fn)
    inputs = dict(
        A=_pack_along_k(a_codes),
        B=_pack_along_k(w_codes).T,
        a_descale=a_buf,
        b_descale=w_buf.T,
        alpha=torch.tensor([1.5]),
        block_size=16,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = mm_fp4_trace.reference(**inputs)
    assert torch.equal(out.float(), torch.full((m, n), 386.0))


@pytest.mark.cpu_only
def test_mm_fp4_reference_applies_alpha():
    """alpha (NVFP4's global scale) multiplies the output, as in mm_fp4.

    Also checks that the reference refuses inputs it cannot read:

    - An alpha that is not float32 or holds more values.
    - A bad block size or K.
    - Scale buffers of the wrong size, shape or dtype.
    - A B or b_descale that is not the transposed view.
    - Operands that are not FP4 bytes.
    """
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, expected = _make_case(130, 64, 128, 16, seed=5)
    alpha = torch.tensor([0.25])
    out = mm_fp4_trace.reference(**inputs, alpha=alpha).float()
    torch.testing.assert_close(out, expected * 0.25, rtol=1e-2, atol=1e-2)
    # A one-value alpha of another shape gives the same [M, N] output.
    for shape in ((), (1, 1, 1)):
        out_s = mm_fp4_trace.reference(**inputs, alpha=alpha.reshape(shape)).float()
        torch.testing.assert_close(out_s, out, rtol=0, atol=0)

    # The template declares one global alpha, so a per-token alpha is refused.
    with pytest.raises(ValueError, match="one global alpha"):
        mm_fp4_trace.reference(**inputs, alpha=torch.ones(130))
    # The template declares alpha float32 (mm_fp4 refuses other dtypes).
    for dtype in (torch.float64, torch.bfloat16):
        with pytest.raises(ValueError, match="alpha must be float32"):
            mm_fp4_trace.reference(**inputs, alpha=alpha.to(dtype))
    # A block size other than 16 or 32, or one that does not divide K, is
    # refused.
    with pytest.raises(ValueError, match="block_size must be 16 or 32"):
        mm_fp4_trace.reference(**dict(inputs, block_size=8))
    inputs48, _ = _make_case(130, 64, 48, 16)  # K = 48 is not a multiple of 32
    with pytest.raises(ValueError, match="not a multiple"):
        mm_fp4_trace.reference(**dict(inputs48, block_size=32))
    # An a_descale with the right count in the other orientation is refused.
    a_sf = inputs["a_descale"]
    with pytest.raises(ValueError, match=r"a_descale has shape \(\d+, \d+\); expected"):
        mm_fp4_trace.reference(
            **dict(inputs, a_descale=a_sf.reshape(a_sf.shape[1], -1))
        )
    # A scale buffer that is not the padded 128x4 size is refused.
    with pytest.raises(ValueError, match="a_descale holds"):
        mm_fp4_trace.reference(**dict(inputs, a_descale=inputs["a_descale"][:-1]))
    # B with a K/2 that does not match A, or not the transposed view, is refused.
    with pytest.raises(ValueError, match="are not"):
        mm_fp4_trace.reference(**dict(inputs, B=inputs["B"][:-1]))
    with pytest.raises(ValueError, match="B must be the transposed view"):
        mm_fp4_trace.reference(**dict(inputs, B=inputs["B"].contiguous()))
    # A 1-D scale buffer and a non-contiguous a_descale are refused.
    with pytest.raises(ValueError, match="scale buffers must be 2-D"):
        mm_fp4_trace.reference(**dict(inputs, a_descale=inputs["a_descale"].flatten()))
    a_sf = inputs["a_descale"]
    a_sf_strided = a_sf.T.contiguous().T  # same shape, column-major storage
    with pytest.raises(ValueError, match="a_descale must be contiguous"):
        mm_fp4_trace.reference(**dict(inputs, a_descale=a_sf_strided))
    # b_descale not passed as the transposed view is refused.
    with pytest.raises(ValueError, match="transposed view"):
        mm_fp4_trace.reference(
            **dict(inputs, b_descale=inputs["b_descale"].contiguous())
        )
    # The same number of scales in the other orientation is refused too.
    with pytest.raises(ValueError, match="b_descale has shape"):
        mm_fp4_trace.reference(
            # a transposed view of a buffer in the other orientation
            **dict(inputs, b_descale=inputs["b_descale"].contiguous().T)
        )
    with pytest.raises(ValueError, match="FP4 operands must be uint8"):
        mm_fp4_trace.reference(**dict(inputs, A=inputs["A"].float()))
    longer = torch.cat([inputs["a_descale"], inputs["a_descale"][:1]])
    with pytest.raises(ValueError, match="a_descale holds"):
        mm_fp4_trace.reference(**dict(inputs, a_descale=longer))
    # Scales of another dtype are refused, not reinterpreted.
    bad = dict(inputs, a_descale=inputs["a_descale"].float())
    with pytest.raises(ValueError, match="scales must be uint8 or float8_e4m3fn"):
        mm_fp4_trace.reference(**bad)


@pytest.mark.cpu_only
def test_mm_fp4_json_reference_matches_source():
    """The committed JSON must be the definition the template renders now.

    The whole definition is compared (reference, init, axes, inputs and the
    rest), so a template change cannot leave a stale copy behind.
    """
    import flashinfer

    m, k, n, bs = 128, 7168, 2048, 16
    # uint8 scale bytes, the dtype nvfp4_quantize and the init return.
    ones = torch.ones(max(m, n), k // bs, dtype=torch.float8_e4m3fn).view(torch.uint8)
    definition = flashinfer.gemm.mm_fp4.fi_trace(
        a=torch.zeros(m, k // 2, dtype=torch.uint8),
        b=torch.zeros(n, k // 2, dtype=torch.uint8).T,
        a_descale=ones[:m].contiguous(),
        b_descale=ones[:n].contiguous().T,
        block_size=bs,
    )
    committed = json.loads(FP4_JSON.read_text())
    assert committed == json.loads(json.dumps(definition))


@pytest.mark.cpu_only
def test_mm_fp4_json_reference_runs_standalone():
    """The committed JSON's reference must exec without flashinfer and agree.

    Its functions' annotations must resolve too (typing.get_type_hints). The
    source starts with ``from __future__ import annotations``, so exec alone
    never evaluates them and would miss a name such as Optional left unimported.
    """
    import inspect
    import typing

    doc = json.loads(FP4_JSON.read_text())
    for part in ("reference", "init"):
        ns: dict = {}
        exec(doc[part], ns)
        for obj in ns.values():
            if inspect.isfunction(obj) and obj.__module__ == ns.get("__name__"):
                typing.get_type_hints(obj)
    namespace: dict = {}
    exec(doc["reference"], namespace)
    inputs, expected = _make_case(3, 256, 96, 16)
    out = namespace["_mm_fp4_reference"](**inputs)
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
def test_mm_fp4_trace_reads_k_and_n_from_packed_inputs():
    import flashinfer

    m, n, k = 3, 256, 512
    inputs, _ = _make_case(m, n, k, 16)
    defn = flashinfer.gemm.mm_fp4.fi_trace(
        a=inputs["A"],
        b=inputs["B"],
        a_descale=inputs["a_descale"],
        b_descale=inputs["b_descale"],
        block_size=16,
    )
    assert defn["axes"]["K"]["value"] == k
    assert defn["axes"]["N"]["value"] == n


@pytest.mark.cpu_only
def test_mm_fp4_exported_init_defaults_to_the_traced_n_and_k():
    """The init in a definition traced at N = 256, K = 512 builds those
    shapes when given only M; the committed definition keeps 2048 and 7168."""
    import flashinfer

    inputs, _ = _make_case(3, 256, 512, 16)
    defn = flashinfer.gemm.mm_fp4.fi_trace(
        a=inputs["A"],
        b=inputs["B"],
        a_descale=inputs["a_descale"],
        b_descale=inputs["b_descale"],
        block_size=16,
    )
    for doc, (n, k) in (
        (defn, (256, 512)),
        (json.loads(FP4_JSON.read_text()), (2048, 7168)),
    ):
        namespace: dict = {}
        exec(doc["init"], namespace)
        defaults = namespace["_mm_fp4_init"].__kwdefaults__
        assert (defaults["N"], defaults["K"]) == (n, k)


@pytest.mark.cpu_only
def test_mm_fp4_omitted_block_size_traces_and_applies_as_16(monkeypatch):
    """A call that omits block_size records the same definition as one that
    passes 16 (mm_fp4's default), and Trace Apply routes it to that
    definition's solution."""
    import functools

    import flashinfer.trace_apply as ta
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    operands = {
        "a": torch.zeros(128, 64, dtype=torch.uint8),
        "b": torch.zeros(256, 64, dtype=torch.uint8).T,
        "a_descale": torch.ones(128, 8, dtype=torch.float8_e4m3fn),
        "b_descale": torch.ones(256, 8, dtype=torch.float8_e4m3fn).T,
    }
    omitted = gemm_base.mm_fp4.fi_trace(**operands)
    assert omitted == gemm_base.mm_fp4.fi_trace(**operands, block_size=16)
    calls = []

    def solution(**inputs):
        calls.append(inputs)
        return torch.zeros(128, 256, dtype=torch.bfloat16)

    @functools.wraps(gemm_base.mm_fp4)
    def cpu_original(*args, **kwargs):
        raise AssertionError("the call should reach the solution")

    monkeypatch.setattr(gemm_base, "mm_fp4", cpu_original)
    ta.disable_apply()
    try:
        assert ta.enable_apply({omitted["name"]: solution})
        gemm_base.mm_fp4(**operands)
        assert len(calls) == 1
    finally:
        ta.disable_apply()


@pytest.mark.parametrize(
    "kwargs, traced",
    [
        ({"backend": "auto", "use_8x4_sf_layout": False}, True),
        ({"backend": "cutlass", "use_8x4_sf_layout": False}, True),
        ({"backend": "cutlass", "use_8x4_sf_layout": True}, False),
        ({"backend": "trtllm", "use_8x4_sf_layout": False}, False),
        ({"backend": "cute-dsl", "alpha": torch.tensor([1.0, 2.0])}, False),
        ({"backend": "cute-dsl", "alpha": torch.tensor([2.0])}, True),
        ({"backend": "cute-dsl", "alpha": torch.tensor(2.0)}, True),
        ({"backend": "cute-dsl", "alpha": torch.ones(1, 1, 1)}, True),
        # alpha is declared float32, and mm_fp4 refuses other dtypes.
        (
            {"backend": "cute-dsl", "alpha": torch.tensor([2.0], dtype=torch.float64)},
            False,
        ),
        (
            {"backend": "cute-dsl", "alpha": torch.tensor([2.0], dtype=torch.bfloat16)},
            False,
        ),
        ({"backend": "cudnn", "block_size": 32, "use_nvfp4": False}, False),
        ({"backend": "b12x"}, True),
        # cake takes one alpha per row of a; it is not traced, even for M = 1.
        ({"backend": "cake", "alpha": torch.ones(4)}, False),
        (
            {
                "backend": "cake",
                "a": torch.zeros(1, 64, dtype=torch.uint8),
                "alpha": torch.tensor([2.0]),
            },
            False,
        ),
        # MXFP4 codes with block_size 16 is a call mm_fp4 refuses.
        ({"backend": "cudnn", "use_nvfp4": False}, False),
        # K = 8 is not a multiple of the block size 16.
        (
            {
                "backend": "cutlass",
                "a": torch.zeros(128, 4, dtype=torch.uint8),
                "b": torch.zeros(256, 4, dtype=torch.uint8).T,
            },
            False,
        ),
        ({"backend": "cutedsl_low_latency"}, True),
        ({"backend": "auto", "batch_invariant": True}, False),
        ({"backend": "cutlass", "a": torch.zeros(128, 5, dtype=torch.uint8)}, False),
        ({"backend": "cutlass", "a": None}, False),
        ({"backend": "cute-dsl", "alpha": 2.0}, False),
        ({"backend": "cutlass", "out_dtype": torch.float16}, False),
        ({"backend": "cutlass", "out_dtype": torch.bfloat16}, True),
        (
            {"backend": "cutlass", "out": torch.empty(128, 256, dtype=torch.float16)},
            False,
        ),
        # out and out_dtype must agree.
        (
            {
                "backend": "cutlass",
                "out": torch.empty(128, 256, dtype=torch.bfloat16),
                "out_dtype": torch.float16,
            },
            False,
        ),
        (
            {
                "backend": "cutlass",
                "out": torch.empty(128, 256, dtype=torch.bfloat16),
                "out_dtype": torch.bfloat16,
            },
            True,
        ),
        ({"backend": "cutlass", "alpha": None}, True),
        ({"backend": "cutlass", "out": torch.empty(1, 1, dtype=torch.bfloat16)}, False),
        (
            {
                "backend": "cutlass",
                "a": torch.zeros(128, 128, dtype=torch.uint8)[:, :64],
            },
            False,
        ),
    ],
)
@pytest.mark.cpu_only
def test_mm_fp4_trace_dispatch_skips_layouts_the_reference_cannot_read(kwargs, traced):
    # 8x4 scales and trtllm's shuffled b would be misread by the reference.
    # The template takes one alpha value and a bfloat16 output, and its init
    # builds NVFP4; other calls get no template.
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace, mm_fp4_trace_dispatch

    # Valid operands for M = 128, N = 256, K = 128; each case changes one thing.
    operands = {
        "a": torch.zeros(128, 64, dtype=torch.uint8),
        "b": torch.zeros(256, 64, dtype=torch.uint8).T,
        "a_descale": torch.ones(128, 8, dtype=torch.float8_e4m3fn),
        "b_descale": torch.ones(256, 8, dtype=torch.float8_e4m3fn).T,
    }
    call = {**operands, **kwargs}
    assert mm_fp4_trace_dispatch(**call) is (mm_fp4_trace if traced else None)
    assert mm_fp4_trace_dispatch.templates == [mm_fp4_trace]
    # Through the public API: mm_fp4 is decorated with this dispatch, so a call
    # it skips records nothing and a traced call records a definition.
    assert bool(flashinfer.mm_fp4.fi_trace(**call)) is traced


@pytest.mark.cpu_only
def test_mm_fp4_apply_gives_solutions_alpha_as_declared(monkeypatch):
    """The template declares alpha as [1], and the dispatch also traces a
    one-value alpha of another shape, such as torch.tensor(2.0). Trace Apply
    hands the solution alpha as [1]; without a solution, the original call
    gets the caller's tensor."""
    import functools

    import flashinfer.trace_apply as ta
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    operands = {
        "a": torch.zeros(128, 64, dtype=torch.uint8),
        "b": torch.zeros(256, 64, dtype=torch.uint8).T,
        "a_descale": torch.ones(128, 8, dtype=torch.float8_e4m3fn),
        "b_descale": torch.ones(256, 8, dtype=torch.float8_e4m3fn).T,
        "block_size": 16,
    }
    name = gemm_base.mm_fp4.fi_trace(**operands, alpha=torch.tensor([2.0]))["name"]
    to_solution, to_original = [], []

    def solution(**inputs):
        to_solution.append(inputs["alpha"])
        return torch.zeros(128, 256, dtype=torch.bfloat16)

    @functools.wraps(gemm_base.mm_fp4)
    def cpu_original(*args, **kwargs):
        to_original.append(kwargs["alpha"])
        return torch.zeros(128, 256, dtype=torch.bfloat16)

    monkeypatch.setattr(gemm_base, "mm_fp4", cpu_original)
    alphas = [torch.tensor(2.0), torch.full((1, 1, 1), 2.0), torch.tensor([2.0])]
    ta.disable_apply()
    try:
        assert ta.enable_apply({name: solution})
        for alpha in alphas:
            gemm_base.mm_fp4(**operands, alpha=alpha)
        assert not to_original
        assert [tuple(x.shape) for x in to_solution] == [(1,)] * len(alphas)
        assert [x.item() for x in to_solution] == [a.item() for a in alphas]
        assert to_solution[2] is alphas[2]  # already [1]: passed unchanged

        # No solution for this name: the original call keeps the caller's alpha.
        to_solution.clear()
        ta.enable_apply({"gemm_fp4_unrelated": solution})
        gemm_base.mm_fp4(**operands, alpha=alphas[0])
        assert not to_solution
        assert len(to_original) == 1 and to_original[0] is alphas[0]
    finally:
        ta.disable_apply()


@pytest.mark.cpu_only
def test_mm_fp4_records_and_applies_operands_and_scales_as_uint8(monkeypatch):
    """mm_fp4 takes uint8 or float4_e2m1fn_x2 operands and uint8 or
    float8_e4m3fn scales under one definition name. The definition records
    uint8 either way. Trace Apply hands the solution uint8 views of the
    caller's bytes, and b and b_descale stay transposed views. The original
    call keeps the caller's tensors."""
    import functools

    import flashinfer.trace_apply as ta
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("this torch has no float4_e2m1fn_x2")
    keys = ("a", "b", "a_descale", "b_descale")
    codes = torch.zeros(256, 64, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scales = torch.ones(256, 8, dtype=torch.float8_e4m3fn)
    native = {
        "a": codes[:128].contiguous(),
        "b": codes.T,
        "a_descale": scales[:128].contiguous(),
        "b_descale": scales.T,
        "block_size": 16,
    }
    as_bytes = dict(native, **{k: native[k].view(torch.uint8) for k in keys})
    traced = [gemm_base.mm_fp4.fi_trace(**ops) for ops in (native, as_bytes)]
    assert traced[0] == traced[1]
    names = ("A", "B", "a_descale", "b_descale")  # the definition's names
    for name in names:
        assert traced[0]["inputs"][name]["dtype"] == "uint8"
    to_solution, to_original = [], []

    def solution(**inputs):
        to_solution.append([inputs[name] for name in names])
        return torch.zeros(128, 256, dtype=torch.bfloat16)

    @functools.wraps(gemm_base.mm_fp4)
    def cpu_original(*args, **kwargs):
        to_original.append([kwargs[k] for k in keys])
        return torch.zeros(128, 256, dtype=torch.bfloat16)

    monkeypatch.setattr(gemm_base, "mm_fp4", cpu_original)
    ta.disable_apply()
    try:
        assert ta.enable_apply({traced[0]["name"]: solution})
        gemm_base.mm_fp4(**native)
        gemm_base.mm_fp4(**as_bytes)
        assert not to_original
        for got, ops in zip(to_solution, (native, as_bytes), strict=True):
            for t, k in zip(got, keys, strict=True):
                assert t.dtype == torch.uint8
                assert t.data_ptr() == ops[k].data_ptr()
                assert t.stride() == ops[k].stride()
        for t, k in zip(to_solution[1], keys, strict=True):
            assert t is as_bytes[k]  # already uint8

        # No solution for this name: the original call keeps the caller's
        # float4 operands and float8 scales.
        to_solution.clear()
        ta.enable_apply({"gemm_fp4_unrelated": solution})
        gemm_base.mm_fp4(**native)
        assert not to_solution
        for t, k in zip(to_original[0], keys, strict=True):
            assert t is native[k]
    finally:
        ta.disable_apply()


@pytest.mark.cpu_only
def test_mm_fp4_fi_init_reaches_the_template_init():
    """mm_fp4.fi_init passes axis values only. The dispatch gives it the
    template, so the init's own checks answer (not "No init function")."""
    import flashinfer
    from flashinfer.trace.templates.gemm import mm_fp4_trace, mm_fp4_trace_dispatch

    assert mm_fp4_trace_dispatch(M=128, N=256, K=512, block_size=16) is mm_fp4_trace
    with pytest.raises(ValueError, match="NVFP4 inputs only"):
        flashinfer.mm_fp4.fi_init(M=128, N=256, K=512, block_size=32)
    with pytest.raises(NotImplementedError, match="requires a CUDA device"):
        flashinfer.mm_fp4.fi_init(M=128, N=256, K=512, device="cpu")


@pytest.mark.cpu_only
@pytest.mark.parametrize("m,n,k,block_size", [(130, 640, 544, 16), (1, 256, 512, 32)])
def test_mm_fp4_constraints_hold_on_real_buffer_shapes(m, n, k, block_size):
    """Evaluate the template's constraint formulas on real buffer shapes.

    The shapes are those of the padded 128x4 scale buffers this file builds."""
    from flashinfer.trace.templates.gemm import mm_fp4_trace

    inputs, _ = _make_case(m, n, k, block_size)
    a_rows, cols = inputs["a_descale"].shape
    b_rows = inputs["b_descale"].shape[1]
    values = {
        "M": m,
        "N": n,
        "K": k,
        "K_div_2": k // 2,
        "block_size": block_size,
        "M_padded": a_rows,
        "N_padded": b_rows,
        "K_div_block_size_padded": cols,
    }
    for constraint in mm_fp4_trace.constraints:
        assert eval(constraint, {}, dict(values)), constraint
    # A buffer one column short of the padding breaks the column constraint.
    short = dict(values, K_div_block_size_padded=cols - 1)
    assert not all(eval(c, {}, dict(short)) for c in mm_fp4_trace.constraints)


@pytest.mark.cpu_only
def test_mm_fp4_init_refuses_mxfp4():
    """The init builds NVFP4 inputs; block_size 32 is refused, not built as NVFP4."""
    from flashinfer.trace.templates.gemm import _mm_fp4_init

    with pytest.raises(ValueError, match="NVFP4 inputs only"):
        _mm_fp4_init(M=128, block_size=32)


@pytest.mark.cpu_only
def test_mm_fp4_init_needs_cuda(monkeypatch):
    """Without a CUDA device the init raises instead of building inputs."""
    from flashinfer.trace.templates.gemm import _mm_fp4_init

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(NotImplementedError, match="requires a CUDA device"):
        _mm_fp4_init(M=128)


@pytest.mark.cpu_only
def test_mm_fp4_init_refuses_a_gpu_mm_fp4_does_not_support(monkeypatch):
    """When mm_fp4's compute-capability check refuses the device, the init
    raises NotImplementedError before quantizing. The check is patched, so the
    test does not depend on which compute capabilities mm_fp4 lists."""
    import flashinfer
    from flashinfer.trace.templates.gemm import _mm_fp4_init

    asked = []

    def unsupported(cc):
        asked.append(cc)
        return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    monkeypatch.setattr(
        flashinfer.mm_fp4, "is_compute_capability_supported", unsupported
    )
    with pytest.raises(NotImplementedError, match="mm_fp4 is not supported on SM120"):
        _mm_fp4_init(M=128)
    assert asked == [120]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "extra",
    [
        {"use_8x4_sf_layout": True},
        {"backend": "trtllm"},
        {"out_dtype": torch.float16},
        {"block_size": 32},
        {"alpha": torch.ones(128)},
        {"alpha": 2.0},
        {"alpha": torch.ones(1, dtype=torch.float64)},
        {"b_descale": torch.ones(256, 8, dtype=torch.float8_e4m3fn)},
    ],
)
def test_mm_fp4_fi_trace_records_nothing_for_skipped_calls(extra):
    """A call the dispatch leaves out gets no trace definition."""
    import flashinfer

    kwargs = {
        "a": torch.zeros(128, 64, dtype=torch.uint8),
        "b": torch.zeros(256, 64, dtype=torch.uint8).T,
        "a_descale": torch.ones(128, 8, dtype=torch.float8_e4m3fn),
        "b_descale": torch.ones(256, 8, dtype=torch.float8_e4m3fn).T,
    }
    assert flashinfer.gemm.mm_fp4.fi_trace(**kwargs)
    assert not flashinfer.gemm.mm_fp4.fi_trace(**dict(kwargs, **extra))


@pytest.mark.cpu_only
def test_unpack_e2m1_table_matches_the_module_table():
    """The decode table copied into _unpack_e2m1 equals _E2M1_VALUES."""
    from flashinfer.trace.templates.gemm import _E2M1_VALUES, _unpack_e2m1

    codes = torch.arange(256, dtype=torch.uint8).reshape(1, 256)
    low_nibbles = _unpack_e2m1(codes)[0, 0:32:2]
    assert low_nibbles.tolist() == [float(v) for v in _E2M1_VALUES]


@pytest.mark.cpu_only
def test_unpack_e2m1_reads_strided_inputs():
    """A packed operand sliced from a wider buffer decodes like its copy."""
    from flashinfer.trace.templates.gemm import _unpack_e2m1

    base = torch.randint(0, 256, (6, 16), dtype=torch.uint8)
    # Older torch has no FP4 dtype, or cannot view it as bytes on CPU.
    fp4 = torch.float4_e2m1fn_x2 if _float4_byte_view_works() else None
    for view in (base[:, ::2], base[:, 3:11], base.T):
        for x in (view, view.view(fp4)) if fp4 is not None else (view,):
            assert torch.equal(_unpack_e2m1(x), _unpack_e2m1(x.contiguous()))
