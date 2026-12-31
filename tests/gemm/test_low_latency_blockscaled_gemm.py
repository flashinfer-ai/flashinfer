"""Kernel-level tests for the low-latency block-scaled GEMM."""

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from flashinfer import mm_fp4, mm_mxfp8, tgv_gemm_sm100
from flashinfer.gemm.gemm_base import _cutedsl_low_latency_blockscaled_gemm_runner
from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import (
    LowLatencyBlockscaledGemmKernel,
    _decode_ab_to_f32,
    make_blockscaled_tensors,
)


_SUPPORTED_FORMATS = [
    (
        cutlass.Float4E2M1FN,
        cutlass.Float4E2M1FN,
        cutlass.Float8E4M3FN,
        16,
    ),
    *[
        (a_dtype, b_dtype, cutlass.Float8E8M0FNU, 32)
        for a_dtype in (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        )
        for b_dtype in (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        )
    ],
]

_GPT_OSS_120B_KERNEL_SHAPES = [
    (1280, tokens, 2880, 1)  # qkv_proj, TP=4
    for tokens in (1, 4, 8)
] + [
    (2880, tokens, 1024, 1)  # o_proj, TP=4
    for tokens in (1, 4, 8)
]

_DEEPSEEK_V3_KERNEL_SHAPES = [
    (7168, tokens, 2048, 1)  # o_proj, TP=8
    for tokens in (1, 4, 8)
] + [
    (3072, tokens, 1536, 1)  # q_b_proj, TP=8
    for tokens in (1, 4, 8)
]

_EDGE_KERNEL_SHAPES = [
    (1, 1, 128, 1),
    (127, 7, 128, 2),
    (128, 8, 256, 1),
    (129, 3, 384, 2),
]


def _require_supported_gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("low-latency block-scaled GEMM requires SM100, SM103 or SM107")


def _reference_scales(scales, sf_vec_size, k):
    return torch.repeat_interleave(scales.cpu().to(torch.float32), sf_vec_size, dim=1)[
        :, :k
    ]


def _reference_output(a, b, sfa, sfb, sf_vec_size, mnkl, alpha, bias):
    return (
        torch.einsum(
            "mkl,nkl->mnl",
            _decode_ab_to_f32(a) * _reference_scales(sfa, sf_vec_size, mnkl[2]),
            _decode_ab_to_f32(b) * _reference_scales(sfb, sf_vec_size, mnkl[2]),
        )
        * alpha.cpu()
        + bias.cpu().to(torch.float32)[:, None, None]
    ).to(torch.bfloat16)


def _make_runner():
    return _cutedsl_low_latency_blockscaled_gemm_runner(100, False)


def _run_all_tactics_and_check(runner, mnkl, fmt, workspace, alpha):
    a_dtype, b_dtype, sf_dtype, sf_vec_size = fmt
    a, b, sfa, sfb, out, sfa_simple, sfb_simple = make_blockscaled_tensors(
        mnkl,
        a_dtype,
        b_dtype,
        sf_dtype,
        sf_vec_size,
        cutlass.BFloat16,
    )
    bias = torch.linspace(-0.5, 0.5, mnkl[0], dtype=torch.bfloat16, device="cuda")
    inputs = [a, b, sfa, sfb, out, workspace, mnkl, alpha, bias]
    tactics = runner.get_valid_tactics(inputs, None)
    assert tactics, f"expected at least one tactic for {mnkl} and {fmt}"
    reference = _reference_output(
        a, b, sfa_simple, sfb_simple, sf_vec_size, mnkl, alpha, bias
    )
    for tactic in tactics:
        out.zero_()
        runner.forward(inputs, tactic=tactic)
        torch.testing.assert_close(out.cpu(), reference, atol=1e-1, rtol=1e-3)
    return tactics


@pytest.mark.parametrize(
    "mnkl,a_dtype,b_dtype,sf_dtype,sf_vec_size,c_dtype,cta_k,ab_stages,split_k,expected",
    [
        (
            (129, 7, 256, 2),
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.BFloat16,
            64,
            12,
            8,
            True,
        ),
        (
            (3072, 8, 4096, 6),
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float16,
            512,
            2,
            4,
            True,
        ),
        (
            (128, 8, 128, 1),
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float32,
            128,
            8,
            2,
            True,
        ),
        # MX layouts require CTA-K to contain complete four-MMA-K atoms.
        (
            (128, 8, 128, 1),
            cutlass.Float4E2M1FN,
            cutlass.Float8E5M2,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float32,
            64,
            8,
            2,
            False,
        ),
        # NVFP4 scale factors are only valid with two FP4 operands and vec16.
        (
            (128, 8, 128, 1),
            cutlass.Float4E2M1FN,
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
            16,
            cutlass.BFloat16,
            128,
            8,
            1,
            False,
        ),
        (
            (128, 8, 256, 1),
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.BFloat16,
            256,
            13,
            1,
            False,
        ),
        (
            (128, 8, 256, 1),
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.BFloat16,
            256,
            8,
            16,
            False,
        ),
    ],
)
def test_low_latency_blockscaled_gemm_can_implement(
    mnkl,
    a_dtype,
    b_dtype,
    sf_dtype,
    sf_vec_size,
    c_dtype,
    cta_k,
    ab_stages,
    split_k,
    expected,
):
    assert (
        LowLatencyBlockscaledGemmKernel.can_implement(
            mnkl,
            a_dtype,
            b_dtype,
            sf_dtype,
            sf_vec_size,
            c_dtype,
            mma_tiler_mnk=(128, 8, cta_k),
            num_ab_stage=ab_stages,
            num_sfb_tmem_stage=1,
            split_k=split_k,
        )
        is expected
    )


@pytest.mark.parametrize("fmt", _SUPPORTED_FORMATS)
def test_low_latency_blockscaled_gemm_all_tactics_correctness(fmt, monkeypatch):
    """Every generated tactic is correct, then exercise model and edge shapes."""
    _require_supported_gpu()
    # Full search: the autotune shortlist would hide most tactics from this sweep.
    monkeypatch.setenv("FLASHINFER_CUTEDSL_LOW_LATENCY_MAX_TACTICS", "0")
    a_dtype, b_dtype, sf_dtype, sf_vec_size = fmt
    runner = _make_runner()
    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    # K=256 exposes three NVFP4 CTA-K divisors and two MX CTA-K divisors while
    # keeping this exhaustive compile-and-run sweep reasonably sized.
    mnkl = (129, 7, 256, 2)
    a, b, sfa, sfb, out, sfa_simple, sfb_simple = make_blockscaled_tensors(
        mnkl,
        a_dtype,
        b_dtype,
        sf_dtype,
        sf_vec_size,
        cutlass.BFloat16,
    )
    alpha = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    bias = torch.linspace(-0.5, 0.5, mnkl[0], dtype=torch.bfloat16, device="cuda")
    inputs = [a, b, sfa, sfb, out, workspace, mnkl, alpha, bias]
    tactics = runner.get_valid_tactics(inputs, None)

    assert len(tactics) == len(set(tactics))
    assert {tactic[3] for tactic in tactics} == {1, 2, 4, 8}
    assert {tactic[2] for tactic in tactics} == {1}
    assert {tactic[1] for tactic in tactics}.issuperset({1, 4, 8})
    assert len({tactic[0] for tactic in tactics}) > 1
    assert all(
        LowLatencyBlockscaledGemmKernel.can_implement(
            mnkl,
            a_dtype,
            b_dtype,
            sf_dtype,
            sf_vec_size,
            cutlass.BFloat16,
            mma_tiler_mnk=(128, 8, tactic[0]),
            num_ab_stage=tactic[1],
            num_sfb_tmem_stage=tactic[2],
            split_k=tactic[3],
        )
        for tactic in tactics
    )

    reference = _reference_output(
        a, b, sfa_simple, sfb_simple, sf_vec_size, mnkl, alpha, bias
    )
    gemm_only = _reference_output(
        a, b, sfa_simple, sfb_simple, sf_vec_size, mnkl, alpha, torch.zeros_like(bias)
    )
    assert gemm_only.abs().max() > 1.0
    for tactic in tactics:
        out.zero_()
        runner.forward(inputs, tactic=tactic)
        torch.testing.assert_close(out.cpu(), reference, atol=1e-1, rtol=1e-3)

    # Standard 128x4 scales only match the direct SFB layout for one narrow
    # kernel-N tile. Public dispatchers reach this layout by swapping A/B.
    wide_inputs = [
        a,
        b,
        sfa,
        sfb,
        out,
        workspace,
        (129, 9, 256, 2),
        alpha,
        bias,
    ]
    assert runner.get_valid_tactics(wide_inputs, None) == []

    model_shapes = []
    if sf_dtype is cutlass.Float8E4M3FN:
        model_shapes = _GPT_OSS_120B_KERNEL_SHAPES + _DEEPSEEK_V3_KERNEL_SHAPES
    elif a_dtype is cutlass.Float4E2M1FN and b_dtype is cutlass.Float8E4M3FN:
        # MX block scales require K divisible by 128.
        model_shapes = [
            (m, n, 2944 if k == 2880 else k, l)
            for m, n, k, l in (_GPT_OSS_120B_KERNEL_SHAPES + _DEEPSEEK_V3_KERNEL_SHAPES)
        ]
    elif a_dtype is b_dtype is cutlass.Float8E4M3FN:
        model_shapes = [
            shape
            for shape in _GPT_OSS_120B_KERNEL_SHAPES + _DEEPSEEK_V3_KERNEL_SHAPES
            if shape[2] % 128 == 0
        ]

    edge_shapes = [
        (m, n, k if sf_vec_size == 16 else ((k + 127) // 128 * 128), l)
        for m, n, k, l in _EDGE_KERNEL_SHAPES
    ]
    for shape in model_shapes[:1] + model_shapes[-1:] + edge_shapes[:1]:
        _run_all_tactics_and_check(runner, shape, fmt, workspace, alpha)


def _at_byte_offset(x: torch.Tensor, offset: int) -> torch.Tensor:
    """Place ``x``'s bytes ``offset`` bytes past a 256-byte boundary inside a
    larger buffer: contiguous, with ``x``'s shape, dtype, and values."""
    raw = x.contiguous().view(torch.uint8).reshape(-1)
    buf = torch.zeros(raw.numel() + 512, dtype=torch.uint8, device=x.device)
    start = -buf.data_ptr() % 256 + offset
    placed = buf[start : start + raw.numel()]
    placed.copy_(raw)
    return placed.view(x.dtype).view(x.shape)


def _public_blockscaled_inputs(m, n, k, a_dtype, b_dtype, sf_dtype, sf_vec_size):
    torch.manual_seed(0)
    kernel_a, kernel_b, sfa, sfb, _, _, _ = make_blockscaled_tensors(
        (n, m, k, 1),
        b_dtype,
        a_dtype,
        sf_dtype,
        sf_vec_size,
        cutlass.BFloat16,
    )
    return kernel_b[:, :, 0], kernel_a[:, :, 0].T, sfb.contiguous(), sfa.contiguous()


def _assert_misaligned_refused_and_16b_exact(run, a_sf, b_sf, scale):
    def placed(off):
        if scale == "a_descale":
            return _at_byte_offset(a_sf, off), b_sf
        return a_sf, _at_byte_offset(b_sf, off)

    expected = run(a_sf, b_sf)
    for off in (1, 4, 8):
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(*placed(off))
    torch.testing.assert_close(run(*placed(16)), expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_nvfp4", [True, False], ids=["nvfp4", "mxfp4"])
@pytest.mark.parametrize("scale", ["a_descale", "b_descale"])
def test_mm_fp4_cutedsl_low_latency_rejects_misaligned_block_scales(use_nvfp4, scale):
    """mm_fp4(backend='cutedsl_low_latency') refuses scales off a 16-byte boundary
    and produces bit-identical output at a 16-byte offset."""
    _require_supported_gpu()
    sf_dtype = cutlass.Float8E4M3FN if use_nvfp4 else cutlass.Float8E8M0FNU
    block_size = 16 if use_nvfp4 else 32
    a, b, a_sf, b_sf = _public_blockscaled_inputs(
        4, 256, 512, cutlass.Float4E2M1FN, cutlass.Float4E2M1FN, sf_dtype, block_size
    )
    a_sf = a_sf.reshape(-1)
    b_sf = b_sf.reshape(-1)
    if not use_nvfp4:
        a_sf = a_sf.view(torch.uint8)
        b_sf = b_sf.view(torch.uint8)
    alpha = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    def run(a_scale, b_scale):
        return mm_fp4(
            a,
            b,
            a_scale,
            b_scale,
            alpha,
            torch.bfloat16,
            block_size=block_size,
            use_nvfp4=use_nvfp4,
            backend="cutedsl_low_latency",
        )

    _assert_misaligned_refused_and_16b_exact(run, a_sf, b_sf, scale)


@pytest.mark.parametrize("scale", ["a_descale", "b_descale"])
def test_mm_mxfp8_cutedsl_low_latency_rejects_misaligned_block_scales(scale):
    """mm_mxfp8(backend='cutedsl_low_latency') refuses scales off a 16-byte boundary
    and produces bit-identical output at a 16-byte offset."""
    _require_supported_gpu()
    a, b, a_sf, b_sf = _public_blockscaled_inputs(
        4,
        256,
        512,
        cutlass.Float8E4M3FN,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        32,
    )
    a_sf = a_sf.view(torch.uint8).reshape(-1)
    b_sf = b_sf.view(torch.uint8).reshape(-1)

    def run(a_scale, b_scale):
        return mm_mxfp8(
            a,
            b,
            a_scale,
            b_scale,
            out_dtype=torch.bfloat16,
            backend="cutedsl_low_latency",
        )

    _assert_misaligned_refused_and_16b_exact(run, a_sf, b_sf, scale)


@pytest.mark.parametrize(
    "a_dtype,b_dtype,sf_dtype,sf_vec_size",
    [
        (cutlass.Float4E2M1FN, cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
        (cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
    ],
    ids=["nvfp4", "mxfp8"],
)
@pytest.mark.parametrize("scale", ["a_descale", "b_descale"])
def test_tgv_gemm_sm100_blockscaled_rejects_misaligned_block_scales(
    a_dtype, b_dtype, sf_dtype, sf_vec_size, scale
):
    """Block-scaled tgv_gemm_sm100 refuses scales off a 16-byte boundary and
    produces bit-identical output at a 16-byte offset."""
    _require_supported_gpu()
    a, b, a_sf, b_sf = _public_blockscaled_inputs(
        4, 256, 512, a_dtype, b_dtype, sf_dtype, sf_vec_size
    )
    bias = torch.linspace(-0.5, 0.5, 256, dtype=torch.bfloat16, device="cuda")

    def run(a_scale, b_scale):
        return tgv_gemm_sm100(a, b, bias, a_descale=a_scale, b_descale=b_scale)

    _assert_misaligned_refused_and_16b_exact(run, a_sf, b_sf, scale)


@pytest.mark.parametrize(
    "a_dtype,b_dtype,sf_dtype,sf_vec_size",
    [
        (cutlass.Float4E2M1FN, cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
        (cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
    ],
    ids=["nvfp4", "mxfp8"],
)
def test_runner_ragged_split_k_16b_offset_scales(
    monkeypatch, a_dtype, b_dtype, sf_dtype, sf_vec_size
):
    """Ragged N=129 across split_k tactics (1, 2, 4, 8) matches the aligned
    reference bit-for-bit when both sfa and sfb start at a 16-byte offset."""
    _require_supported_gpu()
    monkeypatch.setenv("FLASHINFER_CUTEDSL_LOW_LATENCY_MAX_TACTICS", "0")
    runner = _make_runner()
    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    mnkl = (129, 7, 256, 1)
    torch.manual_seed(0)
    a, b, sfa, sfb, out, _, _ = make_blockscaled_tensors(
        mnkl, a_dtype, b_dtype, sf_dtype, sf_vec_size, cutlass.BFloat16
    )
    alpha = torch.tensor(0.25, dtype=torch.float32, device="cuda")
    bias = torch.linspace(-0.5, 0.5, mnkl[0], dtype=torch.bfloat16, device="cuda")
    aligned_inputs = [a, b, sfa, sfb, out, workspace, mnkl, alpha, bias]

    tactics = runner.get_valid_tactics(aligned_inputs, None)
    by_split_k = {}
    for tactic in tactics:
        by_split_k.setdefault(tactic[3], tactic)
    assert {1, 2, 4, 8}.issubset(by_split_k)

    sfa_16 = _at_byte_offset(sfa, 16)
    sfb_16 = _at_byte_offset(sfb, 16)
    assert sfa_16.data_ptr() % 32 == 16 and sfb_16.data_ptr() % 32 == 16
    out_16 = torch.empty_like(out)
    offset_inputs = [a, b, sfa_16, sfb_16, out_16, workspace, mnkl, alpha, bias]

    for split_k in (1, 2, 4, 8):
        tactic = by_split_k[split_k]
        out.zero_()
        out_16.zero_()
        runner.forward(aligned_inputs, tactic=tactic)
        runner.forward(offset_inputs, tactic=tactic)
        torch.testing.assert_close(out_16, out, rtol=0, atol=0)
