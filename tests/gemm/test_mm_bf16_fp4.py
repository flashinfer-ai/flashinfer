# SPDX-FileCopyrightText: Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the BF16 x FP4 GEMM API ``mm_bf16_fp4``."""

import pytest
import torch

import flashinfer
from flashinfer import mm_bf16_fp4, prepare_bf16_fp4_weights
from flashinfer.autotuner import autotune
from flashinfer.gemm.gemm_bf16_fp4 import (
    _CUDNN_BF16_FP4_MIN_BACKEND_VERSION,
    _unswizzle_sf_128x4,
)
from flashinfer.utils import get_compute_capability
from tests.utils.test_helpers.pdl import late_store
from tests.moe_ep.test_helpers.w4a16_reference import (
    assert_w4a16_bits,
    dense_w4a16_reference,
)


# E2M1 (FP4) value table, signed (codes 0-7 positive, 8-15 negative), matching
# ``flashinfer.nvfp4_quantize``.
_E2M1_VALUES_FP32 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # fmt: skip


def _dequantize_bf16_fp4_torch(b, b_descale, alpha, n, k, block_size):
    """PyTorch implementation of swizzled nvfp4 dequantization to fp32."""
    device = b.device
    k_sf = k // block_size
    lut = torch.tensor(_E2M1_VALUES_FP32, dtype=torch.float32, device=device)
    b_int = b.to(torch.int64)
    codes = torch.stack([b_int & 0xF, (b_int >> 4) & 0xF], dim=-1).reshape(n, k)
    values = lut[codes]
    sf = _unswizzle_sf_128x4(b_descale, n, k_sf).view(torch.float8_e4m3fn)
    sf_expanded = sf.to(torch.float32).repeat_interleave(block_size, dim=1)
    weight = values * sf_expanded
    if alpha is not None:
        weight = weight * alpha.to(torch.float32)
    return weight


# =============================================================================
# Backend + shape grids
# =============================================================================


# Backends covered by the cross-backend contract tests.  New backends get
# appended here as they land.
ALL_BACKENDS = ["cudnn", "cute-dsl", "cute-dsl-native"]


def _skip_if_backend_unavailable(backend: str) -> None:
    """Skip the current test if ``backend`` can't run on this device."""
    device = torch.device("cuda")
    cc = get_compute_capability(device)
    cc_number = cc[0] * 10 + cc[1]
    if not mm_bf16_fp4.is_backend_supported(backend, cc_number):
        pytest.skip(f"{backend} not supported on compute capability {cc_number}")
    if backend == "cudnn":
        try:
            import cudnn
        except ImportError:
            pytest.skip("cuDNN not available")
        if cudnn.backend_version() < _CUDNN_BF16_FP4_MIN_BACKEND_VERSION:
            pytest.skip(
                f"cuDNN bf16 x fp4 needs backend >= {_CUDNN_BF16_FP4_MIN_BACKEND_VERSION}, "
                f"found {cudnn.backend_version()}"
            )


def _skip_if_compute_capability_unsupported() -> None:
    """Skip the current test if no bf16 x fp4 backend supports this device."""
    cc = get_compute_capability(torch.device("cuda"))
    cc_number = cc[0] * 10 + cc[1]
    if not mm_bf16_fp4.is_backend_supported("cudnn", cc_number):
        pytest.skip(f"mm_bf16_fp4 not supported on compute capability {cc_number}")


PROBLEM_SIZES = [
    # tiny: smoke / minimum valid shapes
    (1, 128, 128),
    (1, 256, 512),
    (4, 256, 512),
    (16, 256, 256),
    # mid: typical decode at a few model widths
    (1, 512, 2048),  # small-n decode: the fallback's static split-K region
    (1, 1024, 1024),
    (4, 1024, 1024),
    (16, 1024, 1024),
    (64, 1024, 1024),
    # large: realistic model-layer N/K, sweep of M
    (1, 4096, 4096),
    (4, 4096, 4096),
    (16, 4096, 4096),
    (64, 4096, 4096),
    (128, 4096, 4096),
    (256, 4096, 4096),
    (512, 4096, 4096),
    # ---- non-power-of-2 shapes (N, K multiples of 64; mixed tile_K=64/128) ----
    # small M (decode), odd M and odd N/K
    (1, 192, 192),
    (2, 320, 256),
    (3, 448, 320),
    (5, 576, 192),
    (7, 704, 256),
    (11, 832, 384),
    (13, 960, 512),
    (17, 1088, 576),
    (6, 1216, 640),
    (9, 1344, 768),
    (1, 2112, 1024),
    (4, 2688, 1344),
    (15, 1600, 896),
    # mid M
    (48, 192, 1024),
    (96, 320, 768),
    (100, 576, 1152),
    (127, 704, 960),
    (192, 832, 1024),
    (200, 1088, 1280),
    (250, 1216, 1024),
    (160, 2560, 2112),
    (96, 3072, 1344),
    (48, 1856, 1536),
    # large M (prefill)
    (384, 1088, 1024),
    (500, 1344, 1152),
    (768, 2112, 2048),
    (1000, 1600, 1536),
    (1500, 2560, 1024),
    (2048, 2688, 2688),
    (3000, 1088, 768),
    (1024, 4160, 2048),
    (640, 6144, 1024),
    (2000, 3200, 1024),
    # skinny / wide extremes
    (1, 5120, 256),
    (7, 4160, 192),
    (13, 11008, 128),
    (64, 2112, 2112),
    (256, 832, 1344),
    (333, 1600, 640),
    (17, 3072, 3072),
]

# Default shape for API sanity tests.
# (alpha=None, out_dtype override, preallocated out, K-mismatch).
SMOKE_MNK = (16, 1024, 1024)

ATOL = 1.5e-2
RTOL = 1.5e-2


def _assert_close_to_reference(out: torch.Tensor, ref: torch.Tensor, backend: str):
    """Compare a backend's output against the fp32-accurate reference."""
    out_f = out.float().reshape(-1)
    ref_f = ref.float().reshape(-1)
    ref_norm = torch.linalg.vector_norm(ref_f).clamp_min(1e-6)
    rel_l2 = (torch.linalg.vector_norm(out_f - ref_f) / ref_norm).item()
    cos = torch.nn.functional.cosine_similarity(out_f, ref_f, dim=0).item()
    assert rel_l2 < 2e-2, f"{backend}: relative L2 error {rel_l2:.4f} exceeds 2e-2"
    assert cos > 0.999, f"{backend}: cosine similarity {cos:.6f} below 0.999"


def _uses_exact_w4a16_reference(backend, device):
    if backend == "cute-dsl":
        capability = get_compute_capability(device)
        if capability in ((10, 0), (10, 3), (10, 7)):
            # Every SM100-family tactic reduces the full K in one accumulator.
            return True
        elif capability in ((11, 0), (12, 0), (12, 1)) or capability[0] == 8:
            # These kernels can select split-K/GEMV and have separate layouts.
            return False
        else:
            raise ValueError(f"Unsupported cute-dsl compute capability {capability}")
    elif backend in ("cudnn", "cute-dsl-native"):
        return False
    else:
        raise ValueError(f"Unsupported test backend {backend!r}")


# =============================================================================
# Helpers
# =============================================================================


def _make_random_fp4_weights(
    n: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a random matrix to NVFP4 + return (b_fp4, b_sf, alpha).

    Mirrors the canonical caller pattern: a user does
    ``b_fp4, b_sf = flashinfer.nvfp4_quantize(mat2, g_b, ...)`` and pairs
    that with ``alpha = 1 / g_b``.
    """
    mat2 = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    g_b = (448 * 6) / mat2.float().abs().nan_to_num().max()
    b_fp4, b_sf = flashinfer.nvfp4_quantize(
        mat2,
        g_b,
        sfLayout=flashinfer.SfLayout.layout_128x4,
        do_shuffle=False,
        backend="cute-dsl",
    )
    alpha = torch.tensor([1.0 / g_b.item()], device=device, dtype=torch.float32)
    return b_fp4, b_sf, alpha


# =============================================================================
# Cross-backend numerical / behaviour contract
# =============================================================================


@pytest.mark.parametrize("backend", ALL_BACKENDS)
@pytest.mark.parametrize("auto_tuning", [False, True])
@pytest.mark.parametrize("m,n,k", PROBLEM_SIZES)
def test_backend_matches_handwritten_dequant_matmul(auto_tuning, backend, m, n, k):
    """Backend output must match the reference for its arithmetic contract.

    SM100-family CuTe DSL uses the shared bit-exact BF16/FP32 W4A16 oracle;
    other backends retain their FP32 dequant/matmul accuracy contract. Run
    with autotuning off and on to cover fallback and selected tactics.
    """
    _skip_if_backend_unavailable(backend)
    device = torch.device("cuda")
    torch.manual_seed(0)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)

    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend=backend)
    with autotune(auto_tuning):
        out = mm_bf16_fp4(a, b_p, sf_p, alpha_p, backend=backend)

    if _uses_exact_w4a16_reference(backend, device):
        ref = dense_w4a16_reference(a, b_p, sf_p, alpha_p)
        assert_w4a16_bits(out, ref)
    else:
        weight_fp32 = _dequantize_bf16_fp4_torch(b_fp4, b_sf, alpha, n, k, 16)
        ref = (a.float() @ weight_fp32.T).to(torch.bfloat16)
        _assert_close_to_reference(out, ref, backend)
    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16


@pytest.mark.parametrize("backend", ALL_BACKENDS)
@pytest.mark.parametrize("auto_tuning", [False, True])
def test_backend_alpha_none_equals_alpha_one(auto_tuning, backend):
    """alpha=None must produce identical output to alpha=tensor([1.0])."""
    _skip_if_backend_unavailable(backend)
    device = torch.device("cuda")
    m, n, k = SMOKE_MNK
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, _ = _make_random_fp4_weights(n, k, device)

    b1, sf1, a1 = prepare_bf16_fp4_weights(
        b_fp4,
        b_sf,
        torch.ones(1, device=device, dtype=torch.float32),
        backend=backend,
    )
    b0, sf0, a0 = prepare_bf16_fp4_weights(b_fp4, b_sf, None, backend=backend)
    with autotune(auto_tuning):
        out_one = mm_bf16_fp4(a, b1, sf1, a1, backend=backend)
        out_none = mm_bf16_fp4(a, b0, sf0, a0, backend=backend)

    if _uses_exact_w4a16_reference(backend, device):
        ref = dense_w4a16_reference(a, b0, sf0, a0)
        assert_w4a16_bits(out_none, ref)
        assert_w4a16_bits(out_one, ref)
    else:
        torch.testing.assert_close(out_none, out_one, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_backend_out_dtype_override(backend):
    """out_dtype kwarg controls return dtype independently of a.dtype."""
    _skip_if_backend_unavailable(backend)
    if backend == "cute-dsl":
        # The cute-dsl kernel's MMA path requires out_dtype == a.dtype, so
        # it cannot emit fp16 from a bf16 activation (see _compute_cute_dsl).
        pytest.skip("cute-dsl requires out_dtype == a.dtype")
    device = torch.device("cuda")
    m, n, k = SMOKE_MNK
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend=backend)
    out = mm_bf16_fp4(
        a,
        b_p,
        sf_p,
        alpha_p,
        backend=backend,
        out_dtype=torch.float16,
    )
    assert out.dtype == torch.float16


@pytest.mark.parametrize(
    "m,n,k", [(256, 8192, 8192), (512, 4096, 4096), (1, 4096, 4096)]
)
def test_cudnn_bf16_fp4_sm120_untuned_avoids_sm80_at_prefill(m, n, k):
    """Check the default prefill kernel and preserve decode accuracy on SM120."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device("cuda")
    if get_compute_capability(device) != (12, 0):
        pytest.skip("requires SM120")

    from flashinfer.gemm.gemm_base import CUDNN_AVAILABLE, clear_cudnn_graph_cache

    if not CUDNN_AVAILABLE:
        pytest.skip("cuDNN not available")
    import cudnn
    from torch.profiler import ProfilerActivity, profile

    backend_version = cudnn.backend_version()
    if backend_version < 92400:
        pytest.skip(f"requires cuDNN backend >= 92400, found {backend_version}")

    clear_cudnn_graph_cache()
    torch.manual_seed(0)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend="cudnn")

    with autotune(False):
        if m == 1:
            out = mm_bf16_fp4(a, b_p, sf_p, alpha_p, backend="cudnn")
        else:
            torch.cuda.synchronize(device)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                out = mm_bf16_fp4(a, b_p, sf_p, alpha_p, backend="cudnn")
                torch.cuda.synchronize(device)
            kernel_names = [
                event.name.lower()
                for event in prof.events()
                if event.device_type == torch.autograd.DeviceType.CUDA
            ]
            gemm_kernels = [
                name for name in kernel_names if "blockscaledequantize" in name
            ]
            assert gemm_kernels, kernel_names
            assert any("sm120" in name for name in gemm_kernels), gemm_kernels
            assert not any("sm80" in name for name in gemm_kernels), gemm_kernels

    weight_fp32 = _dequantize_bf16_fp4_torch(b_fp4, b_sf, alpha, n, k, 16)
    ref = (a.float() @ weight_fp32.T).to(torch.bfloat16)
    _assert_close_to_reference(out, ref, "cudnn")


@pytest.mark.parametrize("m,n,k", [(1, 2048, 7168), (16, 10304, 2688)])
def test_cute_dsl_every_tactic_matches_reference(m, n, k):
    """Every enumerated cute-dsl tactic matches the reference and is
    run-to-run deterministic (the autotuner only exercises the winner).
    SM100-family full-K tactics use zero tolerance; SM12x retains its
    existing split-K/GEMV accuracy checks. Shapes include K and M tails."""
    _skip_if_backend_unavailable("cute-dsl")
    if get_compute_capability(torch.device("cuda"))[0] == 8:
        pytest.skip("SM100 / SM12x CuTe DSL tactic runners")
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import (
        _SM100_BF16_FP4_TACTICS,
        _bf16_fp4_cute_dsl_tactic_configs,
        _cute_dsl_bf16_fp4_runner,
        _cute_dsl_sm100_bf16_fp4_runner,
        _prepare_bf16_fp4_alpha,
    )
    from flashinfer.utils import get_device_sm_count

    device = torch.device("cuda")
    torch.manual_seed(0)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(
        b_fp4, b_sf, alpha, backend="cute-dsl"
    )

    use_exact_reference = _uses_exact_w4a16_reference("cute-dsl", device)
    if use_exact_reference:
        ref = dense_w4a16_reference(a, b_p, sf_p, alpha_p)
    else:
        weight_fp32 = _dequantize_bf16_fp4_torch(b_fp4, b_sf, alpha, n, k, 16)
        ref = (a.float() @ weight_fp32.T).to(torch.bfloat16)

    cc_major = get_compute_capability(device)[0]
    if cc_major == 10:
        runner = _cute_dsl_sm100_bf16_fp4_runner(enable_pdl=True)
        tactics = tuple(enumerate(_SM100_BF16_FP4_TACTICS))
        sf_for_launch = sf_p
    else:
        runner = _cute_dsl_bf16_fp4_runner(enable_pdl=True)
        tactics = tuple(
            enumerate(
                _bf16_fp4_cute_dsl_tactic_configs(n, k, get_device_sm_count(device))
            )
        )
        sf_for_launch = sf_p.view(torch.uint8).contiguous()

    alpha_l = _prepare_bf16_fp4_alpha(alpha_p, device)
    for tactic_index, cfg in tactics:
        if cc_major == 12 and cfg[7] == "gemv" and m != 1:
            continue
        tactic = cfg if cc_major == 10 else tactic_index
        outs = []
        for _ in range(2):
            out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
            runner.forward(
                [a, b_p, sf_for_launch, alpha_l, torch.bfloat16, out, 16],
                tactic=tactic,
            )
            outs.append(out)
        torch.cuda.synchronize()
        if use_exact_reference:
            assert_w4a16_bits(outs[0], ref)
            assert_w4a16_bits(outs[1], ref)
        else:
            _assert_close_to_reference(
                outs[0], ref, f"cute-dsl tactic {tactic_index} {cfg}"
            )
        assert torch.equal(outs[0], outs[1]), (
            f"tactic {tactic_index} {cfg} is not deterministic across runs"
        )


def test_cute_dsl_gemv_fp16_out():
    """The m=1 stream GEMV honors fp16 output (compiled per c_dtype, so the
    bf16-only every-tactic test doesn't cover it)."""
    _skip_if_backend_unavailable("cute-dsl")
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import (
        _bf16_fp4_cute_dsl_tactic_configs,
        _cute_dsl_bf16_fp4_runner,
        _prepare_bf16_fp4_alpha,
    )
    from flashinfer.utils import get_device_sm_count

    device = torch.device("cuda")
    m, n, k = 1, 2048, 7168
    torch.manual_seed(0)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(
        b_fp4, b_sf, alpha, backend="cute-dsl"
    )
    ref = (a.float() @ _dequantize_bf16_fp4_torch(b_fp4, b_sf, alpha, n, k, 16).T).to(
        torch.float16
    )

    if get_compute_capability(device)[0] != 12:
        pytest.skip("the stream GEMV is offered on SM12x only")
    runner = _cute_dsl_bf16_fp4_runner(enable_pdl=True)
    sf_u8 = sf_p.view(torch.uint8).contiguous()
    alpha_l = _prepare_bf16_fp4_alpha(alpha_p, device)
    gemv = [
        i
        for i, c in enumerate(
            _bf16_fp4_cute_dsl_tactic_configs(n, k, get_device_sm_count(device))
        )
        if c[7] == "gemv"
    ]
    assert gemv, "expected gemv tactics for this shape"
    for tactic in gemv:
        out = torch.empty((m, n), device=device, dtype=torch.float16)
        runner.forward([a, b_p, sf_u8, alpha_l, torch.float16, out, 16], tactic=tactic)
        torch.cuda.synchronize()
        assert out.dtype == torch.float16
        _assert_close_to_reference(out, ref, f"cute-dsl gemv fp16 tactic {tactic}")


def test_cute_dsl_fallback_gemv_selector():
    """Pin the m=1 gemv fallback: expected picks are the measured-best
    splits on 84/188-SM parts for the Qwen decode shapes."""
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import _select_bf16_fp4_gemv_split

    assert _select_bf16_fp4_gemv_split(34816, 5120, 12, 84) == 4
    assert _select_bf16_fp4_gemv_split(34816, 5120, 12, 188) == 7
    assert _select_bf16_fp4_gemv_split(5120, 17408, 12, 84) == 21
    assert _select_bf16_fp4_gemv_split(5120, 17408, 12, 188) == 47
    # lm_head is wide enough to hit the target unsplit (the vLLM case).
    assert _select_bf16_fp4_gemv_split(248320, 5120, 12, 84) == 1
    assert _select_bf16_fp4_gemv_split(248320, 5120, 12, 188) == 1
    # Non-SM12x, unpadded n, and starved grids stay on the MMA heuristic.
    assert _select_bf16_fp4_gemv_split(34816, 5120, 10, 148) is None
    assert _select_bf16_fp4_gemv_split(34800, 5120, 12, 84) is None
    assert _select_bf16_fp4_gemv_split(64, 2048, 12, 84) is None


def test_cute_dsl_fallback_gemv_matches_reference():
    """tactic=-1 at m=1 routes through the gemv fallback; check its output."""
    _skip_if_backend_unavailable("cute-dsl")
    import flashinfer.gemm.gemm_bf16_fp4_cute_dsl as mod
    from flashinfer.utils import get_device_sm_count

    device = torch.device("cuda")
    m, n, k = 1, 2048, 7168
    cc_major = get_compute_capability(device)[0]
    sm_count = get_device_sm_count(device)
    if mod._select_bf16_fp4_gemv_split(n, k, cc_major, sm_count) is None:
        pytest.skip("gemv fallback not offered on this device")

    torch.manual_seed(0)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(
        b_fp4, b_sf, alpha, backend="cute-dsl"
    )
    ref = (a.float() @ _dequantize_bf16_fp4_torch(b_fp4, b_sf, alpha, n, k, 16).T).to(
        torch.bfloat16
    )
    runner = mod._cute_dsl_bf16_fp4_runner(enable_pdl=True)
    sf_u8 = sf_p.view(torch.uint8).contiguous()
    alpha_l = mod._prepare_bf16_fp4_alpha(alpha_p, device)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    runner.forward([a, b_p, sf_u8, alpha_l, torch.bfloat16, out, 16], tactic=-1)
    torch.cuda.synchronize()
    _assert_close_to_reference(out, ref, "cute-dsl gemv fallback")


def test_cute_dsl_fallback_k_splits_selector():
    """Pin the no-autotune fallback's static split-K rule.

    The single-row (M=1) picks mirror the autotuner's choices on 48/84/188-SM parts.
    The multi-row (M>1) long-K pins are the measured fallback rule rather than
    autotuner picks.
    """
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import (
        _select_bf16_fp4_k_splits,
        _select_bf16_fp4_tile_shape,
    )

    def pick(m, n, k, sm_count):
        tile, _ = _select_bf16_fp4_tile_shape(m, n, k)
        return _select_bf16_fp4_k_splits(m, n, k, tile, sm_count)

    # Strong underfill: the chosen split scales with the SM count.
    assert pick(1, 512, 2048, 48) == 4
    assert pick(1, 512, 2048, 84) == 8
    assert pick(1, 512, 4096, 188) == 8
    assert pick(1, 1024, 4096, 48) == 2
    assert pick(1, 1024, 4096, 84) == 4
    # The pick never exceeds the K-tile count.
    assert pick(1, 512, 512, 188) == 4
    assert pick(1, 128, 128, 188) == 1
    # Multi-row, long-K decode can use two splits up to half a wave.
    assert pick(8, 4096, 4096, 188) == 2
    assert pick(8, 6016, 2048, 188) == 2  # 94 tiles on 188 SMs
    assert pick(8, 6080, 2048, 188) == 1  # 95 tiles
    assert pick(8, 4096, 1920, 188) == 1  # short K
    # Single-row MMA keeps its conservative grid limit.
    assert pick(1, 2048, 2048, 48) == 1
    assert pick(1, 2048, 4096, 84) == 1
    assert pick(1, 4096, 512, 48) == 1
    assert pick(1, 14336, 4096, 188) == 1
    # tile_k=64 shapes split on their (32, 64, 64) base tile.
    assert pick(1, 512, 2112, 84) == 8
    # m > 16 picks larger tiles, which the tactic space never pairs with splits.
    assert pick(64, 512, 2048, 84) == 1
    assert pick(512, 512, 2048, 84) == 1


def test_cute_dsl_autotune_split_k_makespan_gate(monkeypatch):
    """Pin the autotuner's split-K makespan gate across occupancy levels.

    Underfilled decode grids offer both occ=1 and occ=2 split-K tactics, while
    multi-wave prefill buckets reject split-K so the 32*M*N partial buffer is
    not allocated at large M.
    """
    import flashinfer.gemm.gemm_bf16_fp4_cute_dsl as mod
    from flashinfer.autotuner import OptimizationProfile, StaticDim

    runner = mod._cute_dsl_bf16_fp4_runner(enable_pdl=True)
    monkeypatch.setattr(mod, "get_compute_capability", lambda _: (12, 0))

    def valid_split_k_configs(m_opt: int, n: int, k: int, sm_count: int):
        monkeypatch.setattr(mod, "get_device_sm_count", lambda _: sm_count)
        a = torch.empty((m_opt, k), dtype=torch.bfloat16, device="meta")
        b = torch.empty((k // 16, n * 2), dtype=torch.int32, device="meta")
        inputs = [a, b, None, None, torch.bfloat16, None, 16]
        profile = OptimizationProfile([[StaticDim(m_opt), StaticDim(k)]], [None])
        tactic_ids = runner.get_valid_tactics(inputs, profile)
        configs = mod._bf16_fp4_cute_dsl_tactic_configs(n, k, sm_count)
        return [
            configs[i]
            for i in tactic_ids
            if configs[i][7] == "mma" and configs[i][5] > 1
        ]

    # Small decode shape (m=1, n=2048, k=7168 -> 32 tiles on 84 SMs):
    # both occ=1 and occ=2 split-K tactics shrink the single wave and are offered.
    decode_splits = valid_split_k_configs(1, 2048, 7168, 84)
    assert any(cfg[6] == 1 for cfg in decode_splits)
    assert any(cfg[6] == 2 for cfg in decode_splits)

    # Narrow-n grid where 64 tiles spill a second wave at occ=1 on 84 SMs on
    # splits=2 (128 > 84) but fit in one wave at occ=2 (128 <= 168 slots).
    occ2_only_splits2 = [
        cfg[6] for cfg in valid_split_k_configs(1, 4096, 4096, 84) if cfg[5] == 2
    ]
    assert occ2_only_splits2 == [2]

    # One-to-two-wave grid (90 tiles on 48 SMs): the old gate admitted every occ=2 split here.
    assert valid_split_k_configs(16, 5760, 4096, 48) == []

    # Once a grid spans >= 4 waves (tiles > 3 * slots), splitting cannot reduce
    # makespan by >= 25%, so prefill buckets never admit split-K tactics.
    for sm_count in (48, 84, 170, 188):
        for m_opt in (256, 2048, 8192):
            assert valid_split_k_configs(m_opt, 12288, 4096, sm_count) == []


def test_cute_dsl_sm100_fallback_tactic_selector():
    """Pin the SM100/103 no-autotune tactic pick on a 148-SM part."""
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import (
        _SM100_BF16_FP4_TACTICS,
        _select_sm100_bf16_fp4_default_tactic,
    )

    tactics = list(_SM100_BF16_FP4_TACTICS)

    def pick(m, n, sm_count=148):
        return _select_sm100_bf16_fp4_default_tactic(tactics, m, n, sm_count)

    # The row tile widens with m.
    assert pick(1, 4096)[0][:2] == (128, 8)
    assert pick(128, 4096)[0][:2] == (128, 32)
    assert pick(512, 4096)[0][:2] == (128, 128)
    assert pick(2048, 4096)[0][:2] == (128, 128)
    # ...and is monotonically non-decreasing in m, for each projection.
    for n in (4096, 6656, 19968):
        widths = [pick(m, n)[0][1] for m in (1, 8, 32, 128, 512, 2048, 4096)]
        assert widths == sorted(widths), f"n={n} row tiles not monotonic: {widths}"

    # A smaller part fills with fewer tiles and affords a wider one.  Not
    # monotonic in sm_count though: wave quantization breaks it, e.g. m=512,
    # n=6656 picks 128 / 64 / 192 rows on 132 / 148 / 188 SMs.
    assert pick(128, 4096, 78)[0][1] > pick(128, 4096, 264)[0][1]

    # Ties resolve to raster-along-N.
    assert all(
        p[2] is False for p in (pick(1, 4096), pick(512, 4096), pick(2048, 6656))
    )

    # Deterministic, and only ever returns a tactic from the candidate list.
    assert pick(512, 4096) == pick(512, 4096)
    assert pick(512, 4096) in tactics


def test_cute_dsl_sm100_dense_kernel_uses_opt_level_2():
    """Pin ``--opt-level 2`` on the SM100/103 dense W4A16 compile.

    The CuTe-DSL default is 3, which is slower for this kernel (nvbug 6661624).
    Opt levels are numerically identical, so no other test catches a change.
    """
    import inspect

    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import _get_sm100_bf16_fp4_kernel

    src = inspect.getsource(_get_sm100_bf16_fp4_kernel)
    assert "--opt-level 2" in src, "SM100 dense W4A16 must compile at opt-level 2"
    assert "--opt-level 3" not in src


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_backend_preallocated_out(backend):
    """Caller-provided out tensor is written in place."""
    _skip_if_backend_unavailable(backend)
    device = torch.device("cuda")
    m, n, k = SMOKE_MNK
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend=backend)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    out_ptr_before = out.data_ptr()
    returned = mm_bf16_fp4(
        a,
        b_p,
        sf_p,
        alpha_p,
        backend=backend,
        out=out,
    )
    assert returned.data_ptr() == out_ptr_before
    ref = mm_bf16_fp4(a, b_p, sf_p, alpha_p, backend=backend)
    if _uses_exact_w4a16_reference(backend, device):
        expected = dense_w4a16_reference(a, b_p, sf_p, alpha_p)
        assert_w4a16_bits(returned, expected)
        assert_w4a16_bits(ref, expected)
    else:
        torch.testing.assert_close(returned, ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_backend_shape_mismatch_raises(backend):
    """K of a must match K inferred from prepared b."""
    _skip_if_backend_unavailable(backend)
    device = torch.device("cuda")
    m, n, k = SMOKE_MNK
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend=backend)
    a_wrong_k = torch.randn((m, k * 2), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        mm_bf16_fp4(
            a_wrong_k,
            b_p,
            sf_p,
            alpha_p,
            backend=backend,
        )


@pytest.mark.parametrize(
    "backend,skip_check,operand",
    [(backend, False, op) for backend in ALL_BACKENDS for op in ("a", "b", "out")]
    + [
        (backend, True, op)
        for backend in ("cudnn", "cute-dsl")
        for op in ("a", "b", "out")
    ]
    + [("cudnn", skip_check, "b_descale") for skip_check in (False, True)],
)
def test_backend_non_contiguous_operand_raises(backend, skip_check, operand):
    """A row-strided a, b or cuDNN b_descale, or a column-window out, is rejected."""
    _skip_if_backend_unavailable(backend)
    device = torch.device("cuda")
    if (
        get_compute_capability(device)[0] == 8
        and backend in ("cudnn", "cute-dsl")
        and operand in ("b_descale", "out")
    ):
        pytest.skip("SM8x writes a strided out and packs b_descale into b")
    m, n, k = SMOKE_MNK
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend=backend)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    buf = torch.zeros((m, 2 * n), device=device, dtype=torch.bfloat16)
    out = None
    if operand == "a":
        a = torch.randn((m, 2 * k), device=device, dtype=torch.bfloat16)[:, :k]
    elif operand == "b":
        rows, cols = b_p.shape
        b_p = torch.zeros((rows, 2 * cols), device=device, dtype=b_p.dtype)[:, :cols]
    elif operand == "b_descale":
        rows, cols = sf_p.shape
        sf_p = torch.zeros((rows, 2 * cols), device=device, dtype=sf_p.dtype)[:, :cols]
    else:
        out = buf[:, :n]
    with pytest.raises(ValueError):
        mm_bf16_fp4(
            a, b_p, sf_p, alpha_p, backend=backend, out=out, skip_check=skip_check
        )
    torch.cuda.synchronize()
    assert not buf.any()


def test_cute_dsl_prepare_uses_architecture_specific_layout():
    """SM100 keeps 128x4 SF storage; SM12x uses the legacy linear repack."""
    _skip_if_backend_unavailable("cute-dsl")
    device = torch.device("cuda")
    if get_compute_capability(device)[0] == 8:
        pytest.skip("SM100 / SM12x CuTe DSL layouts")
    n, k = 192, 192
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)

    b_p, sf_p, _ = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend="cute-dsl")
    major, minor = get_compute_capability(device)
    if major * 10 + minor in (100, 103, 107):
        assert b_p.dtype == torch.uint8
        assert b_p.shape == b_fp4.shape
        assert sf_p.data_ptr() == b_sf.data_ptr()
        assert sf_p.dim() == 6
    else:
        assert b_p.dtype == torch.int32
        assert sf_p.shape == (k // 16, n)


# =============================================================================
# Dispatcher-level input validation
# =============================================================================
#
# These checks fire before any backend-specific code runs, so they're
# not parametrized over backend.


@pytest.mark.parametrize("bad_dtype", [torch.float32, torch.float16])
def test_a_dtype_must_be_bfloat16(bad_dtype):
    """Only bfloat16 activations are supported (fp16 deferred)."""
    _skip_if_compute_capability_unsupported()
    device = torch.device("cuda")
    b_fp4, b_sf, alpha = _make_random_fp4_weights(64, 128, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(
        b_fp4, b_sf, alpha, backend="cute-dsl"
    )
    a_bad = torch.randn((4, 128), device=device, dtype=bad_dtype)
    with pytest.raises(TypeError):
        mm_bf16_fp4(a_bad, b_p, sf_p, alpha_p, backend="cute-dsl")


def test_b_dtype_must_be_uint8_in_prepare():
    """Prepare rejects non-uint8 B."""
    _skip_if_compute_capability_unsupported()
    device = torch.device("cuda")
    b_bad = torch.zeros((64, 64), device=device, dtype=torch.int32)
    b_descale = torch.zeros((4096,), device=device, dtype=torch.uint8)
    with pytest.raises(TypeError):
        prepare_bf16_fp4_weights(b_bad, b_descale, None, backend="cute-dsl")


def test_alpha_dtype_must_be_float32():
    """Prepare rejects non-fp32 alpha."""
    _skip_if_compute_capability_unsupported()
    device = torch.device("cuda")
    b_fp4, b_sf, _ = _make_random_fp4_weights(64, 128, device)
    alpha_bad = torch.ones(1, device=device, dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        prepare_bf16_fp4_weights(b_fp4, b_sf, alpha_bad, backend="cute-dsl")


@pytest.mark.parametrize("backend", ["cute-dsl", "cute-dsl-native"])
def test_mm_bf16_fp4_pdl_waits_for_alpha(backend):
    _skip_if_backend_unavailable(backend)
    device = torch.device("cuda")
    if get_compute_capability(device)[0] < 9:
        pytest.skip("PDL needs SM90+")
    m, n, k = SMOKE_MNK
    torch.manual_seed(0)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, alpha = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, alpha_p = prepare_bf16_fp4_weights(b_fp4, b_sf, alpha, backend=backend)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)

    def run():
        mm_bf16_fp4(a, b_p, sf_p, alpha_p, out=out, backend=backend, enable_pdl=True)
        return out.clone()

    expected = run()

    # alpha is what the previous kernel is still producing.
    # No other kernel may run between that producer and the GEMM.
    alpha_value = alpha_p.item()
    alpha_p.fill_(alpha_value * 4)
    late_store(alpha_p, alpha_value)
    actual = run()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sm100_cute_dsl_epilogue_pdl_wait_in_ptx(tmp_path):
    """Epilogue warps must emit griddepcontrol.wait before alpha loads and C stores under PDL."""
    import re
    import shlex

    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_ptr

    from flashinfer.gemm.kernels.cute_dsl.dense_gemm_bf16_fp4_sm100 import (
        Sm100DenseGemmBf16Fp4Kernel,
    )

    def compile_ptx(enable_pdl: bool) -> str:
        dump_dir = tmp_path / f"pdl_{int(enable_pdl)}"
        dump_dir.mkdir()
        kernel = Sm100DenseGemmBf16Fp4Kernel(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=False,
            mma_tiler_mnk=(128, 64, 128),
            cluster_shape_mn=(1, 1),
            enable_pdl=enable_pdl,
            raster_along_m=True,
            transform_fragment_size=32,
        )
        cute.compile(
            kernel.wrapper,
            make_ptr(cutlass.Float4E2M1FN, 0, cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(cutlass.Float8E4M3FN, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, 0, cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, 0, cute.AddressSpace.gmem, assumed_align=32),
            128,
            16,
            512,
            max_active_clusters=148,
            stream=make_fake_stream(),
            options=(
                "--gpu-arch sm_100a --opt-level 2 --keep-ptx "
                f"--dump-dir {shlex.quote(str(dump_dir))}"
            ),
        )
        ptx_files = list(dump_dir.glob("*.ptx"))
        assert len(ptx_files) == 1
        return ptx_files[0].read_text()

    ptx_pdl = compile_ptx(enable_pdl=True)
    epilog_entry = ptx_pdl.index("setmaxnreg.inc")
    first_epilog_gmem = re.search(
        r"\b(?:ld\.global|st\.global|cp\.async\.bulk\.tensor\.[1-5]d\.global\.shared)",
        ptx_pdl[epilog_entry:],
    )
    assert first_epilog_gmem is not None
    assert (
        "griddepcontrol.wait;"
        in ptx_pdl[epilog_entry : epilog_entry + first_epilog_gmem.start()]
    )

    ptx_no_pdl = compile_ptx(enable_pdl=False)
    assert "griddepcontrol.wait" not in ptx_no_pdl
