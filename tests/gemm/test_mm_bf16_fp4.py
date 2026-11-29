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
from tests.utils.test_helpers.alpha_cache import fill_alpha_one_late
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
        elif capability in ((11, 0), (12, 0), (12, 1)):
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


def _cute_dsl_operands_without_alpha():
    """Operands for the cute-dsl backend; skips where it is unavailable."""
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    _skip_if_backend_unavailable("cute-dsl")
    if not is_cute_dsl_available():
        pytest.skip("the cute-dsl backend requires nvidia-cutlass-dsl")
    device = torch.device("cuda")
    torch.manual_seed(0)
    m, n, k = SMOKE_MNK
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    b_fp4, b_sf, _ = _make_random_fp4_weights(n, k, device)
    b_p, sf_p, _ = prepare_bf16_fp4_weights(b_fp4, b_sf, None, backend="cute-dsl")
    return a, b_p, sf_p, (m, n)


def test_cute_dsl_without_alpha_in_cuda_graph(monkeypatch):
    # alpha=None under CUDA graphs, captured before the cached 1.0 exists. The
    # captures must leave the cache empty. Replayed in reverse order, each
    # graph must match the eager reference, so neither reads a 1.0 that only
    # the other fills.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl

    a, b_p, sf_p, shape = _cute_dsl_operands_without_alpha()
    one = torch.ones(1, device="cuda", dtype=torch.float32)

    def run(alpha, out):
        mm_bf16_fp4(a, b_p, sf_p, alpha, backend="cute-dsl", out=out)

    # Running the reference eagerly also compiles the kernel, which cannot
    # happen during capture. mm_bf16_fp4 turns alpha=None into a (1,) tensor
    # before tuning, so the reference's 1.0 and the captured calls' None pick
    # the same tactic.
    ref = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    run(one, ref)
    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    outs, graphs = [], []
    for _ in range(2):
        out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(None, out)
        outs.append(out)
        graphs.append(graph)
    assert not gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE
    graphs[1].replay()
    graphs[0].replay()
    torch.cuda.synchronize()
    assert torch.equal(outs[1], ref) and torch.equal(outs[0], ref)
    # Positive control: an eager call does use the cache, so the empty cache
    # above means the captures skipped it.
    run(None, torch.empty(shape, device="cuda", dtype=torch.bfloat16))
    assert len(gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE) == 1


def test_cute_dsl_without_alpha_on_two_streams(monkeypatch):
    # The cached 1.0 is filled on a private stream and read on the caller's.
    # The test delays that fill, so a call that does not wait for it reads 0.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl

    a, b_p, sf_p, shape = _cute_dsl_operands_without_alpha()

    def run(out):
        mm_bf16_fp4(a, b_p, sf_p, None, backend="cute-dsl", out=out)

    ref = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    run(ref)
    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    torch.cuda.synchronize()
    # A non-default caller stream: the legacy default stream would wait for
    # the private stream by itself.
    caller = torch.cuda.Stream()
    fills = fill_alpha_one_late(monkeypatch)
    out = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    with torch.cuda.stream(caller):
        run(out)
    torch.cuda.synchronize()
    assert len(fills) == 1
    assert fills.synced >= 1  # the fill finished before the tensor was cached
    assert torch.equal(out, ref)


def test_default_alpha_on_cpu_device(monkeypatch):
    # A CPU device gets a cached CPU 1.0; CUDA streams are not used for it.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import _prepare_bf16_fp4_alpha

    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})

    device = torch.device("cpu")
    one = _prepare_bf16_fp4_alpha(None, device)
    assert one.device == device and one.item() == 1.0
    assert _prepare_bf16_fp4_alpha(None, device) is one


def test_given_alpha_becomes_float32_on_the_device():
    # A given alpha is returned as a float32 tensor of shape (1,) on the
    # device.
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda", torch.cuda.current_device()))
    for device in devices:
        for alpha in (
            torch.tensor(2.0, dtype=torch.float16),
            torch.tensor([2.0]),
            torch.tensor([2.0], dtype=torch.bfloat16, device=devices[-1]),
        ):
            got = _prepare_alpha_for_launch(alpha, device)
            assert got.shape == (1,) and got.dtype == torch.float32
            assert got.device == device and got.item() == 2.0
    # A float32 alpha of shape (1,) already on the device is not copied.
    one = torch.ones(1, device=devices[-1])
    assert _prepare_alpha_for_launch(one, one.device).data_ptr() == one.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_default_alpha_concurrent_first_calls_share_one(monkeypatch):
    # Concurrent first calls on an empty cache all return the same tensor.
    import threading

    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    device = torch.device("cuda", torch.cuda.current_device())
    start = threading.Barrier(4, timeout=60)
    got = []

    def first_call():
        start.wait()
        got.append(_prepare_alpha_for_launch(None, device))

    threads = [threading.Thread(target=first_call, daemon=True) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(got) == 4 and all(one is got[0] for one in got)
    assert got[0].item() == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_default_alpha_first_call_does_not_wait_for_the_caller_stream(monkeypatch):
    # The caller runs on a side stream. The first call then synchronizes only
    # its own private stream. It does not synchronize the device, the
    # caller's stream or the default stream. The test records synchronize
    # calls, so it does not depend on timing. Waits inside the allocator are
    # not synchronize calls and are not checked.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    device = torch.device("cuda", torch.cuda.current_device())
    waited = []
    real_stream_sync = torch.cuda.Stream.synchronize
    real_device_sync = torch.cuda.synchronize

    def stream_sync(stream):
        waited.append(stream)
        return real_stream_sync(stream)

    def device_sync(*args, **kwargs):
        waited.append("device")
        return real_device_sync(*args, **kwargs)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", stream_sync)
    monkeypatch.setattr(torch.cuda, "synchronize", device_sync)
    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller):
        one = _prepare_alpha_for_launch(None, device)
    assert waited, "the fill was not waited for"
    for stream in waited:
        assert isinstance(stream, torch.cuda.Stream)
        assert stream != caller and stream != torch.cuda.default_stream(device)
    real_device_sync()
    assert one.item() == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_default_alpha_capture_on_a_caller_stream(monkeypatch):
    # A capture on a stream the caller picks is seen as a capture: nothing is
    # cached, and the 1.0 the graph records holds 1.0 when it replays.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    # A device without an index means the current device.
    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    out = torch.zeros(1, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out.copy_(_prepare_alpha_for_launch(None, device))
    assert gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE == {}
    graph.replay()
    torch.cuda.synchronize()
    assert out.item() == 1.0
    # The first call outside capture caches the 1.0 under the indexed device.
    one = _prepare_alpha_for_launch(None, device)
    indexed = torch.device("cuda", torch.cuda.current_device())
    cache = gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE
    assert list(cache) == [indexed] and cache[indexed] is one


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_default_alpha_capture_on_a_non_current_device(monkeypatch):
    # Capture on a device 1 stream while device 0 is current: the helper
    # switches to device 1 before it checks for a capture, so it caches
    # nothing there.
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

    monkeypatch.setattr(gemm_mm_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", {})
    device = torch.device("cuda", 1)
    stream = torch.cuda.Stream(device=device)
    out = torch.zeros(1, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        # The graph context makes device 1 current. Make device 0 current
        # for the call, as a caller on device 0 has it.
        with torch.cuda.device(0):
            assert torch.cuda.current_device() == 0
            one = _prepare_alpha_for_launch(None, device)
        out.copy_(one)
    assert gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE == {}
    graph.replay()
    torch.cuda.synchronize(device)
    assert out.item() == 1.0
    # Eager with device 0 current: the 1.0 is filled on device 1 and cached.
    with torch.cuda.device(0):
        eager = _prepare_alpha_for_launch(None, device)
    assert eager.device == device and eager.item() == 1.0
    assert gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE[device] is eager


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


@pytest.mark.parametrize("m,n,k", [(1, 2048, 7168), (16, 10304, 2688)])
def test_cute_dsl_every_tactic_matches_reference(m, n, k):
    """Every enumerated cute-dsl tactic matches the reference and is
    run-to-run deterministic (the autotuner only exercises the winner).
    SM100-family full-K tactics use zero tolerance; SM12x retains its
    existing split-K/GEMV accuracy checks. Shapes include K and M tails."""
    _skip_if_backend_unavailable("cute-dsl")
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

    Expected picks mirror the autotuner's choices on 48/84/188-SM parts.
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
    # Grids that already fill the GPU do not split.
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


def test_cute_dsl_prepare_uses_architecture_specific_layout():
    """SM100 keeps 128x4 SF storage; SM12x uses the legacy linear repack."""
    _skip_if_backend_unavailable("cute-dsl")
    device = torch.device("cuda")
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
