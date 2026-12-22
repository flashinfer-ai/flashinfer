"""CPU-only tests for cutedsl_low_latency 16-byte block-scale alignment guards."""

from packaging.version import Version
import pytest
import torch

from flashinfer.gemm import gemm_base


def _at_byte_offset(x: torch.Tensor, offset: int) -> torch.Tensor:
    """Place ``x``'s bytes ``offset`` bytes past a 256-byte boundary inside a
    larger buffer, preserving contiguity, shape, dtype, and values."""
    raw = x.contiguous().view(torch.uint8).reshape(-1)
    buf = torch.zeros(raw.numel() + 512, dtype=torch.uint8, device=x.device)
    start = -buf.data_ptr() % 256 + offset
    placed = buf[start : start + raw.numel()]
    placed.copy_(raw)
    return placed.view(x.dtype).view(x.shape)


def _shift(a_sf, b_sf, which: str, offset: int):
    if which == "a_descale":
        return _at_byte_offset(a_sf, offset), b_sf
    return a_sf, _at_byte_offset(b_sf, offset)


def _fp4_inputs(use_nvfp4: bool):
    sf_vec, sf_dtype = (16, torch.float8_e4m3fn) if use_nvfp4 else (32, torch.uint8)
    a = torch.zeros((4, 256), dtype=torch.uint8)
    b = torch.zeros((256, 256), dtype=torch.uint8).t()
    return (
        a,
        b,
        torch.zeros((128 * (512 // sf_vec),), dtype=sf_dtype),
        torch.zeros((256 * (512 // sf_vec),), dtype=sf_dtype),
    )


def _mxfp8_inputs():
    a = torch.zeros((4, 512), dtype=torch.float8_e4m3fn)
    b = torch.zeros((256, 512), dtype=torch.float8_e4m3fn).t()
    return (
        a,
        b,
        torch.zeros((128 * 16,), dtype=torch.uint8),
        torch.zeros((256 * 16,), dtype=torch.uint8),
    )


def _tgv_inputs(is_nvfp4: bool):
    if is_nvfp4:
        fp4 = gemm_base.get_native_fp4_dtype()
        a = torch.zeros((4, 256), dtype=torch.uint8).view(fp4)
        b = torch.zeros((256, 256), dtype=torch.uint8).view(fp4).t()
        sf_dtype, sf_vec = torch.float8_e4m3fn, 16
    else:
        a = torch.zeros((4, 512), dtype=torch.float8_e4m3fn)
        b = torch.zeros((256, 512), dtype=torch.float8_e4m3fn).t()
        sf_dtype, sf_vec = torch.float8_e8m0fnu, 32
    bias = torch.zeros((256,), dtype=torch.bfloat16)
    return (
        a,
        b,
        bias,
        torch.zeros((128 * (512 // sf_vec),), dtype=sf_dtype),
        torch.zeros((256 * (512 // sf_vec),), dtype=sf_dtype),
    )


@pytest.mark.parametrize("use_nvfp4", [True, False], ids=["nvfp4", "mxfp4"])
@pytest.mark.parametrize("which", ["a_descale", "b_descale"])
@pytest.mark.parametrize("offset", [0, 1, 4, 8, 16])
def test_mm_fp4_requirement_scale_alignment(use_nvfp4, which, offset):
    a, b, a_sf, b_sf = _fp4_inputs(use_nvfp4)
    a_sf, b_sf = _shift(a_sf, b_sf, which, offset)
    block_size = 16 if use_nvfp4 else 32
    req = gemm_base._cutedsl_low_latency_gemm_fp4_requirement
    if offset % 16 == 0:
        assert (
            req(
                a,
                b,
                a_sf,
                b_sf,
                block_size=block_size,
                backend="cutedsl_low_latency",
                use_nvfp4=use_nvfp4,
            )
            is True
        )
        assert (
            req(
                a,
                b,
                a_sf,
                b_sf,
                block_size=block_size,
                backend="auto",
                use_nvfp4=use_nvfp4,
            )
            is True
        )
    else:
        with pytest.raises(ValueError, match="16-byte aligned"):
            req(
                a,
                b,
                a_sf,
                b_sf,
                block_size=block_size,
                backend="cutedsl_low_latency",
                use_nvfp4=use_nvfp4,
            )
        assert (
            req(
                a,
                b,
                a_sf,
                b_sf,
                block_size=block_size,
                backend="auto",
                use_nvfp4=use_nvfp4,
            )
            is False
        )


@pytest.mark.parametrize("which", ["a_descale", "b_descale"])
@pytest.mark.parametrize("offset", [0, 1, 4, 8, 16])
def test_mm_mxfp8_requirement_scale_alignment(which, offset):
    a, b, a_sf, b_sf = _mxfp8_inputs()
    a_sf, b_sf = _shift(a_sf, b_sf, which, offset)
    req = gemm_base._cutedsl_low_latency_gemm_mxfp8_requirement
    if offset % 16 == 0:
        assert req(a, b, a_sf, b_sf, backend="cutedsl_low_latency") is True
        assert req(a, b, a_sf, b_sf, backend="auto") is True
    else:
        with pytest.raises(ValueError, match="16-byte aligned"):
            req(a, b, a_sf, b_sf, backend="cutedsl_low_latency")
        assert req(a, b, a_sf, b_sf, backend="auto") is False


@pytest.mark.parametrize("is_nvfp4", [True, False], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("which", ["a_descale", "b_descale"])
@pytest.mark.parametrize("offset", [0, 1, 4, 8, 16])
def test_tgv_blockscaled_requirement_scale_alignment(is_nvfp4, which, offset):
    a, b, bias, a_sf, b_sf = _tgv_inputs(is_nvfp4)
    a_sf, b_sf = _shift(a_sf, b_sf, which, offset)
    req = gemm_base._cutedsl_low_latency_blockscaled_tgv_requirement
    if offset % 16 == 0:
        pytest.importorskip("cutlass")
        assert req(a, b, bias, a_sf, b_sf) is True
    else:
        with pytest.raises(ValueError, match="16-byte aligned"):
            req(a, b, bias, a_sf, b_sf)


@pytest.mark.parametrize("offset", [0, 1, 4, 8, 16])
def test_auto_heuristic_excludes_cutedsl_low_latency_when_misaligned(
    monkeypatch, offset
):
    """Under backend='auto', misaligned scales drop cutedsl_low_latency from
    heuristic candidates while 0- and 16-byte offsets retain it."""
    monkeypatch.setattr(gemm_base, "CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", False)
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(gemm_base, "get_cuda_version", lambda: Version("13.0"))
    expected = ["cutedsl_low_latency"] if offset % 16 == 0 else []

    a, b, a_sf, b_sf = _fp4_inputs(use_nvfp4=True)
    b_sf = _at_byte_offset(b_sf, offset)
    fp4_suitable = (
        ["cutedsl_low_latency"]
        if gemm_base._cutedsl_low_latency_gemm_fp4_requirement(
            a, b, a_sf, b_sf, backend="auto", use_nvfp4=True
        )
        else []
    )
    assert (
        gemm_base._heuristic_func_mm_fp4(
            fp4_suitable, a, b, a_sf, b_sf, backend="auto", use_nvfp4=True
        )
        == expected
    )

    a8, b8, a8_sf, b8_sf = _mxfp8_inputs()
    a8_sf = _at_byte_offset(a8_sf, offset)
    mxfp8_suitable = (
        ["cutedsl_low_latency"]
        if gemm_base._cutedsl_low_latency_gemm_mxfp8_requirement(
            a8, b8, a8_sf, b8_sf, backend="auto"
        )
        else []
    )
    assert (
        gemm_base._heuristic_func_mm_mxfp8(
            mxfp8_suitable, a8, b8, a8_sf, b8_sf, backend="auto"
        )
        == expected
    )
