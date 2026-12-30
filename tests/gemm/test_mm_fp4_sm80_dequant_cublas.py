# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tests for SM8x NVFP4 BF16 ``mm_fp4`` dequant + cuBLAS candidate."""

import pytest
import torch

import flashinfer
from flashinfer.autotuner import AutoTuner
from flashinfer.gemm.fp4_dense_sm8x import (
    Sm8xMmFp4DequantCublasRunner,
    Sm8xMmFp4Runner,
    _dequant_chunk_tactics,
    _dequant_cublas_module,
    _dequant_cublas_runner,
    _runner,
    _zeros,
    sm8x_mm_fp4_runners,
)
from flashinfer.utils import get_compute_capability


def _is_sm8x() -> bool:
    return (
        torch.cuda.is_available()
        and get_compute_capability(torch.device("cuda"))[0] == 8
    )


def _force_winner_timing(monkeypatch, runner_name: str) -> list:
    """Force AutoTuner to pick ``runner_name`` deterministically by returning 1.0 for it
    and 2.0 for every other candidate runner (same idiom as test_cake_autotune_candidates_gemm)."""
    timed = []

    def timing(self, runner, inputs, tactic, tuning_config, *args, **kwargs):
        timed.append(type(runner).__name__)
        return 1.0 if type(runner).__name__ == runner_name else 2.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", timing)
    return timed


pytestmark = pytest.mark.skipif(not _is_sm8x(), reason="SM8x-only test")


def _make_nvfp4(rows: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    gs = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    x_fp4, x_sf = flashinfer.fp4_quantize(
        x, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True
    )
    return x_fp4.contiguous(), x_sf.contiguous()


def _run_pair(m: int, k: int, n: int, alpha_val, chunk_rows: int, seed: int = 42):
    a_fp4, a_sf = _make_nvfp4(m, k, seed)
    w_fp4, b_sf = _make_nvfp4(n, k, seed + 1)
    b_fp4 = w_fp4.t()
    alpha = (
        None
        if alpha_val is None
        else torch.tensor([alpha_val], device="cuda", dtype=torch.float32)
    )
    ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    inputs_ref = [a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16, ref, 16, True, None]
    inputs_cand = [a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16, out, 16, True, None]
    _runner(False, False, False)(inputs=inputs_ref, tactic=64)
    _dequant_cublas_runner(True)(inputs=inputs_cand, tactic=chunk_rows)
    torch.cuda.synchronize()
    return ref, out


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise BF16 ULP distance between finite tensors (treats +0.0 == -0.0)."""
    au = a.view(torch.int16).to(torch.int32) & 0xFFFF
    bu = b.view(torch.int16).to(torch.int32) & 0xFFFF
    ao = torch.where((au & 0x8000) != 0, 0x10000 - au, au + 0x8000)
    bo = torch.where((bu & 0x8000) != 0, 0x10000 - bu, bu + 0x8000)
    return (ao - bo).abs()


def _assert_non_unit_alpha_close(
    ref: torch.Tensor, out: torch.Tensor, alpha_val: float, ctx: str
) -> None:
    assert torch.isfinite(ref).all() and torch.isfinite(out).all(), (
        f"Non-finite output for {ctx} alpha={alpha_val}"
    )
    neq = ref != out
    cnt = int(neq.sum().item())
    if cnt:
        frac = cnt / ref.numel()
        ulp = _bf16_ulp_diff(ref, out)
        abs_diff = (ref.float() - out.float()).abs()
        cancel_tol = 1e-6 * max(abs(alpha_val), 1.0)
        bad = neq & (ulp > 1) & (abs_diff > cancel_tol)
        if bad.any() or frac > 1e-3:
            pytest.fail(
                f"Non-unit alpha check failed for {ctx} "
                f"alpha={alpha_val}: mismatch={cnt}/{ref.numel()} ({frac:.4%}), "
                f"bad={int(bad.sum().item())}, max_ulp={int(ulp.max().item())}, "
                f"max_abs={abs_diff.max().item():.6e}, cancel_tol={cancel_tol:.6e}"
            )
        print(
            f"non-unit alpha diff {ctx} alpha={alpha_val}: "
            f"mismatch={cnt}/{ref.numel()} ({frac:.4%}), max_ulp={int(ulp.max().item())}, "
            f"max_abs={abs_diff.max().item():.6e}"
        )


@pytest.mark.parametrize(
    "m,k,n,chunk_rows",
    [
        (1, 4096, 1000, 1024),
        (16, 4096, 4608, 1280),
        (137, 4096, 1000, 1024),
        (137, 6656, 4608, 1280),
        (137, 19968, 6656, 1664),
        (1024, 4096, 4608, 1280),
        (2048, 6656, 4608, 2048),
        (4096, 6656, 4608, 1280),
        (4096, 19968, 6656, 1664),
        (8192, 4096, 1000, 1024),
    ],
)
@pytest.mark.parametrize("alpha_val", [None, 0.037125, 13.75, -0.75])
def test_bit_exact_vs_sm8x_mm_fp4_runner(m, k, n, chunk_rows, alpha_val):
    ref, out = _run_pair(m, k, n, alpha_val, chunk_rows, seed=100 + m + n)
    if alpha_val is None or alpha_val == 1.0:
        if not torch.equal(ref, out):
            diff = (ref.float() - out.float()).abs()
            pytest.fail(
                f"Not bit-exact for M={m} K={k} N={n} cr={chunk_rows} alpha={alpha_val}: "
                f"mismatch={(ref != out).float().mean().item():.4%}, max_abs={diff.max().item():.6e}"
            )
    else:
        _assert_non_unit_alpha_close(
            ref, out, alpha_val, f"M={m} K={k} N={n} cr={chunk_rows}"
        )


def test_unaligned_and_noncontiguous_fallback():
    m, k, n = 137, 4096, 1000
    a_fp4, a_sf = _make_nvfp4(m, k, 201)
    w_fp4, b_sf = _make_nvfp4(n, k, 202)
    alpha = torch.tensor([0.5], device="cuda", dtype=torch.float32)

    # Shift pointers by 1..3 bytes to force the normalization fallback path
    a_pad = torch.empty((a_fp4.numel() + 3,), device="cuda", dtype=torch.uint8)
    a_pad[1 : 1 + a_fp4.numel()].copy_(a_fp4.reshape(-1))
    a_unaligned = a_pad[1 : 1 + a_fp4.numel()].view(a_fp4.shape)

    w_pad = torch.empty((w_fp4.numel() + 3,), device="cuda", dtype=torch.uint8)
    w_pad[3 : 3 + w_fp4.numel()].copy_(w_fp4.reshape(-1))
    b_unaligned = w_pad[3 : 3 + w_fp4.numel()].view(w_fp4.shape).t()

    ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    _runner(False, False, False)(
        inputs=[
            a_fp4,
            w_fp4.t(),
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            ref,
            16,
            True,
            None,
        ],
        tactic=64,
    )
    _dequant_cublas_runner(True)(
        inputs=[
            a_unaligned,
            b_unaligned,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out,
            16,
            True,
            None,
        ],
        tactic=512,
    )
    torch.cuda.synchronize()
    assert torch.equal(ref, out)


@pytest.mark.parametrize(
    "m,k,n,chunk_rows",
    [
        (4096, 6656, 4608, 1280),
        (4096, 19968, 6656, 1664),
    ],
)
def test_multichunk_cuda_graph_replay(m, k, n, chunk_rows):
    a_fp4, a_sf = _make_nvfp4(m, k, 301)
    w_fp4, b_sf = _make_nvfp4(n, k, 302)
    b_fp4 = w_fp4.t()
    alpha = torch.tensor([0.037125], device="cuda", dtype=torch.float32)
    out_graph = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_eager = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    runner = _dequant_cublas_runner(True)
    ref_runner = _runner(False, False, False)
    _zeros(a_fp4.device)

    inputs_g = [
        a_fp4,
        b_fp4,
        a_sf,
        b_sf,
        alpha,
        torch.bfloat16,
        out_graph,
        16,
        True,
        None,
    ]
    # Warmup outside capture
    runner(inputs=inputs_g, tactic=chunk_rows)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(inputs=inputs_g, tactic=chunk_rows)

    # Mutate inputs and alpha in place before replay
    a_fp4_2, a_sf_2 = _make_nvfp4(m, k, 401)
    a_fp4.copy_(a_fp4_2)
    a_sf.copy_(a_sf_2)
    alpha.fill_(7.25)

    g.replay()
    runner(
        inputs=[
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out_eager,
            16,
            True,
            None,
        ],
        tactic=chunk_rows,
    )
    ref_runner(
        inputs=[
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out_ref,
            16,
            True,
            None,
        ],
        tactic=64,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager), "CUDA graph replay != eager"
    _assert_non_unit_alpha_close(
        out_ref, out_graph, 7.25, f"graph replay M={m} K={k} N={n} cr={chunk_rows}"
    )


def test_runner_eligibility_and_default_order():
    a, a_sf = _make_nvfp4(64, 4096, 501)
    w, b_sf = _make_nvfp4(4096, 4096, 502)
    b = w.t()
    alpha = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    out_bf16 = torch.empty((64, 4096), device="cuda", dtype=torch.bfloat16)

    # Eligible: default runner stays first, dequant+cuBLAS second
    runners = sm8x_mm_fp4_runners(
        a, b, a_sf, b_sf, alpha, torch.bfloat16, out_bf16, False, False, True
    )
    assert len(runners) == 2
    assert isinstance(runners[0], Sm8xMmFp4Runner)
    assert isinstance(runners[1], Sm8xMmFp4DequantCublasRunner)

    # Ineligible: fp16 out
    out_fp16 = torch.empty((64, 4096), device="cuda", dtype=torch.float16)
    r_fp16 = sm8x_mm_fp4_runners(
        a, b, a_sf, b_sf, alpha, torch.float16, out_fp16, False, False, True
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_fp16)

    # Ineligible: MXFP4 (use_nvfp4=False)
    r_mx = sm8x_mm_fp4_runners(
        a, b, a_sf, b_sf, alpha, torch.bfloat16, out_bf16, False, False, False
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_mx)

    # Ineligible: 8x4 sf layout
    r_8x4 = sm8x_mm_fp4_runners(
        a, b, a_sf, b_sf, alpha, torch.bfloat16, out_bf16, True, False, True
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_8x4)

    # Ineligible: shuffled weight
    r_shuf = sm8x_mm_fp4_runners(
        a, b, a_sf, b_sf, alpha, torch.bfloat16, out_bf16, False, True, True
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_shuf)

    # Ineligible: per-token alpha
    alpha_pt = torch.ones((64,), device="cuda", dtype=torch.float32)
    r_pt = sm8x_mm_fp4_runners(
        a, b, a_sf, b_sf, alpha_pt, torch.bfloat16, out_bf16, False, False, True
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_pt)

    # Ineligible: N % 8 != 0
    w_odd, bsf_odd = _make_nvfp4(1004, 4096, 503)
    out_odd = torch.empty((64, 1004), device="cuda", dtype=torch.bfloat16)
    r_odd = sm8x_mm_fp4_runners(
        a, w_odd.t(), a_sf, bsf_odd, alpha, torch.bfloat16, out_odd, False, False, True
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_odd)

    # Ineligible: K exceeds the 128 MiB single 128-row weight chunk budget
    k_big, n_big = 524320, 128
    nka_big = (k_big + 63) // 64
    a_big = torch.zeros((1, k_big // 2), device="cuda", dtype=torch.uint8)
    b_big = torch.zeros((n_big, k_big // 2), device="cuda", dtype=torch.uint8).t()
    sf_big = torch.zeros((nka_big * 512,), device="cuda", dtype=torch.uint8)
    out_big = torch.empty((1, n_big), device="cuda", dtype=torch.bfloat16)
    r_big = sm8x_mm_fp4_runners(
        a_big, b_big, sf_big, sf_big, alpha, torch.bfloat16, out_big, False, False, True
    )
    assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in r_big)
    with pytest.raises(ValueError, match="budget"):
        _dequant_cublas_runner(True)(
            inputs=[
                a_big,
                b_big,
                sf_big,
                sf_big,
                alpha,
                torch.bfloat16,
                out_big,
                16,
                True,
                None,
            ],
            tactic=-1,
        )


@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (8, 9), (9, 0)])
def test_sm8x_runner_eligibility_by_capability(monkeypatch, cc):
    import flashinfer.gemm.fp4_dense_sm8x as fp4_sm8x

    monkeypatch.setattr(fp4_sm8x, "get_compute_capability", lambda device: cc)
    a, a_sf = _make_nvfp4(64, 4096, 511)
    w, b_sf = _make_nvfp4(4096, 4096, 512)
    alpha = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    out = torch.empty((64, 4096), device="cuda", dtype=torch.bfloat16)
    runners = sm8x_mm_fp4_runners(
        a, w.t(), a_sf, b_sf, alpha, torch.bfloat16, out, False, False, True
    )
    assert isinstance(runners[0], Sm8xMmFp4Runner)
    if cc[0] == 8:
        assert len(runners) == 2
        assert isinstance(runners[1], Sm8xMmFp4DequantCublasRunner)
    else:
        assert len(runners) == 1
        assert all(not isinstance(r, Sm8xMmFp4DequantCublasRunner) for r in runners)


@pytest.mark.parametrize("operand", ["a_sf", "b_sf"])
@pytest.mark.parametrize("nan_byte", [0x7F, 0xFF])
def test_nan_scale_preserved_both_operands(operand, nan_byte):
    m, k, n = 16, 128, 128
    a_fp4, a_sf = _make_nvfp4(m, k, 521)
    w_fp4, b_sf = _make_nvfp4(n, k, 522)
    alpha = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    if operand == "a_sf":
        a_sf.view(-1)[0] = nan_byte
    else:
        b_sf.view(-1)[0] = nan_byte
    ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    _runner(False, False, False)(
        inputs=[
            a_fp4,
            w_fp4.t(),
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            ref,
            16,
            True,
            None,
        ],
        tactic=64,
    )
    _dequant_cublas_runner(True)(
        inputs=[
            a_fp4,
            w_fp4.t(),
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out,
            16,
            True,
            None,
        ],
        tactic=128,
    )
    torch.cuda.synchronize()
    if operand == "a_sf":
        assert torch.isnan(out[0, :]).all(), (
            f"Expected NaN row for {operand}={nan_byte:#x}"
        )
        assert torch.equal(out[1:, :], ref[1:, :])
    else:
        assert torch.isnan(out[:, 0]).all(), (
            f"Expected NaN col for {operand}={nan_byte:#x}"
        )
        assert torch.equal(out[:, 1:], ref[:, 1:])


def test_capture_check_uses_input_device(monkeypatch):
    import flashinfer.gemm.fp4_dense_sm8x as fp4_sm8x
    from flashinfer.gemm.fp4_dense_sm8x import _zeros_cache

    monkeypatch.setattr(fp4_sm8x, "get_compute_capability", lambda device: (8, 0))
    a, a_sf = _make_nvfp4(16, 4096, 531)
    w, b_sf = _make_nvfp4(4096, 4096, 532)
    alpha = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    out = torch.empty((16, 4096), device="cuda", dtype=torch.bfloat16)

    events = []
    orig_device_ctx = torch.cuda.device

    class _SpyDevice:
        def __init__(self, dev):
            self._dev = dev
            self._inner = orig_device_ctx(dev)

        def __enter__(self):
            events.append(("enter", self._dev))
            return self._inner.__enter__()

        def __exit__(self, *exc):
            events.append(("exit", self._dev))
            return self._inner.__exit__(*exc)

    monkeypatch.setattr(torch.cuda, "device", _SpyDevice)
    monkeypatch.setattr(
        fp4_sm8x,
        "_is_current_stream_capturing",
        lambda: events.append(("capture", None)) or True,
    )

    # Single-GPU hosts can only verify the enter -> capture -> exit call order here.
    saved_zeros = dict(_zeros_cache)
    try:
        _zeros_cache.clear()
        runners = sm8x_mm_fp4_runners(
            a, w.t(), a_sf, b_sf, alpha, torch.bfloat16, out, False, False, True
        )
        assert len(runners) == 2
        assert events == [("enter", a.device), ("capture", None), ("exit", a.device)]
    finally:
        AutoTuner.get().clear_cache()
        _zeros_cache.clear()
        _zeros_cache.update(saved_zeros)


def test_autotuner_selection_and_kernel_launch(tmp_path, monkeypatch):
    cache_file_lg = str(tmp_path / "autotune_cache_lg.json")
    cache_file_sm = str(tmp_path / "autotune_cache_sm.json")
    AutoTuner.get().clear_cache()

    try:
        k, n = 6656, 39936
        w_fp4, b_sf = _make_nvfp4(n, k, 601)
        b_fp4 = w_fp4.t()
        alpha = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        w_sf_2d = b_sf.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()

        # Deterministic selection: Sm8xMmFp4DequantCublasRunner wins at M=4096
        timed_lg = _force_winner_timing(monkeypatch, "Sm8xMmFp4DequantCublasRunner")
        a_lg, asf_lg = _make_nvfp4(4096, k, 602)
        asf_lg_2d = asf_lg.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()
        with flashinfer.autotune(True, cache=cache_file_lg, tuning_buckets=(4096,)):
            out_lg = flashinfer.mm_fp4(
                a_lg,
                b_fp4,
                asf_lg_2d,
                w_sf_2d,
                alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )
        torch.cuda.synchronize()
        assert out_lg.shape == (4096, n)
        assert "Sm8xMmFp4Runner" in timed_lg
        assert "Sm8xMmFp4DequantCublasRunner" in timed_lg

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            out_lg_replay = flashinfer.mm_fp4(
                a_lg,
                b_fp4,
                asf_lg_2d,
                w_sf_2d,
                alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )
            torch.cuda.synchronize()
        names_lg = [e.key for e in prof.key_averages()]
        assert any("dequant_nvfp4_128x4_bf16_kernel" in name for name in names_lg), (
            f"Expected dequant kernel at M=4096, got {names_lg[:10]}"
        )
        ref_lg = torch.empty((4096, n), device="cuda", dtype=torch.bfloat16)
        _runner(False, False, False)(
            inputs=[
                a_lg,
                b_fp4,
                asf_lg,
                b_sf,
                alpha,
                torch.bfloat16,
                ref_lg,
                16,
                True,
                None,
            ],
            tactic=64,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_lg_replay, ref_lg)

        # Deterministic selection: Sm8xMmFp4Runner wins at M=16 (no dequant kernel)
        AutoTuner.get().clear_cache()
        timed_sm = _force_winner_timing(monkeypatch, "Sm8xMmFp4Runner")
        a_sm, asf_sm = _make_nvfp4(16, k, 603)
        asf_sm_2d = asf_sm.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()
        with flashinfer.autotune(True, cache=cache_file_sm, tuning_buckets=(16,)):
            out_sm = flashinfer.mm_fp4(
                a_sm,
                b_fp4,
                asf_sm_2d,
                w_sf_2d,
                alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )
        torch.cuda.synchronize()
        assert out_sm.shape == (16, n)
        assert "Sm8xMmFp4Runner" in timed_sm
        assert "Sm8xMmFp4DequantCublasRunner" in timed_sm

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof_sm:
            flashinfer.mm_fp4(
                a_sm,
                b_fp4,
                asf_sm_2d,
                w_sf_2d,
                alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )
            torch.cuda.synchronize()
        names_sm = [e.key for e in prof_sm.key_averages()]
        assert not any(
            "dequant_nvfp4_128x4_bf16_kernel" in name for name in names_sm
        ), f"Expected Sm8xMmFp4Runner at M=16, got {names_sm[:10]}"
    finally:
        AutoTuner.get().clear_cache()


def test_chunk_tactics_helper():
    assert _dequant_chunk_tactics(6656, 39936) == [9984]
    assert _dequant_chunk_tactics(19968, 6656) == [3328]
    assert _dequant_chunk_tactics(4096, 4096) == [16384]
    assert _dequant_chunk_tactics(28672, 6656) == [2304]
    # 128 MiB per-operand budget boundary: 128 * 2 * 524288 == 128 MiB fits; larger K returns []
    assert _dequant_chunk_tactics(524288, 128) == [128]
    assert _dequant_chunk_tactics(524320, 128) == []
    assert _dequant_chunk_tactics(1048576, 128) == []
    # Module builds and loads cleanly
    mod = _dequant_cublas_module()
    assert hasattr(mod, "mm_fp4_dequant_cublas_sm8x")


def test_aot_registers_dequant_cublas_sm8x():
    from flashinfer import aot

    specs = aot.gen_all_modules(
        f16_dtype_=[],
        f8_dtype_=[],
        fa2_head_dim_=[],
        fa3_head_dim_=[],
        use_sliding_window_=[],
        use_logits_soft_cap_=[],
        sm_capabilities={"sm80": True},
        add_comm=False,
        add_gemma=False,
        add_oai_oss=False,
        add_moe=True,
        add_act=False,
        add_misc=False,
        add_xqa=False,
    )
    names = {s.name for s in specs}
    assert "mm_fp4_dequant_cublas_sm8x" in names


def test_disable_jit_cached_replay(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from flashinfer.jit.fused_moe import gen_w4a16_moe_sm80_module
    from flashinfer.jit.gemm import gen_mm_fp4_dequant_cublas_sm8x_module

    # Ensure both modules are built and place them in a temporary AOT dir
    # to verify FLASHINFER_DISABLE_JIT=1 loads the packaged artifacts without JIT.
    _dequant_cublas_module()
    gen_w4a16_moe_sm80_module().build_and_load()
    _zeros(torch.device("cuda"))

    aot_dir = tmp_path / "aot"
    for spec in (gen_mm_fp4_dequant_cublas_sm8x_module(), gen_w4a16_moe_sm80_module()):
        src_so = spec.get_library_path()
        assert src_so.exists(), f"Missing built library: {src_so}"
        dst_dir = aot_dir / spec.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / src_so.name).symlink_to(src_so)

    cache_file = str(tmp_path / "autotune_cache.json")
    k, n, m = 4096, 4096, 4096
    w_fp4, b_sf = _make_nvfp4(n, k, 801)
    a_fp4, a_sf = _make_nvfp4(m, k, 802)
    alpha = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    w_sf_2d = b_sf.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()
    a_sf_2d = a_sf.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()
    AutoTuner.get().clear_cache()
    _force_winner_timing(monkeypatch, "Sm8xMmFp4DequantCublasRunner")
    with flashinfer.autotune(True, cache=cache_file):
        ref_out = flashinfer.mm_fp4(
            a_fp4,
            w_fp4.t(),
            a_sf_2d,
            w_sf_2d,
            alpha,
            torch.bfloat16,
            backend="cute-dsl",
        )
    torch.cuda.synchronize()
    assert ref_out.shape == (m, n)

    import json

    with open(cache_file) as f:
        cache_data = json.load(f)
    configs = cache_data.get("configs", cache_data)
    assert any(
        isinstance(v, list) and v and v[0] == "Sm8xMmFp4DequantCublasRunner"
        for v in configs.values()
    ), f"Expected parent autotune winner Sm8xMmFp4DequantCublasRunner, got {configs}"

    inputs_pt = str(tmp_path / "inputs.pt")
    torch.save(
        {
            "a_fp4": a_fp4.cpu(),
            "a_sf": a_sf.cpu(),
            "a_sf_2d": a_sf_2d.cpu(),
            "w_fp4": w_fp4.cpu(),
            "b_sf": b_sf.cpu(),
            "w_sf_2d": w_sf_2d.cpu(),
            "alpha": alpha.cpu(),
        },
        inputs_pt,
    )

    script = f"""
import io
import logging
import os
from pathlib import Path
import torch
import flashinfer
import flashinfer.jit.env as jit_env
from flashinfer.gemm.fp4_dense_sm8x import _runner

assert os.environ.get("FLASHINFER_DISABLE_JIT") == "1"
aot_dir = Path({str(aot_dir)!r})
orig_get_aot = jit_env.get_aot_artifacts
def _test_get_aot(name):
    cand = aot_dir / name / f"{{name}}.so"
    if cand.exists():
        return (jit_env.AOTArtifact(provider_id="test", path=cand, cuda_architectures=None),)
    return orig_get_aot(name)
jit_env.get_aot_artifacts = _test_get_aot

log_buf = io.StringIO()
handler = logging.StreamHandler(log_buf)
fi_logger = logging.getLogger("flashinfer")
fi_logger.addHandler(handler)
prev_level = fi_logger.level
fi_logger.setLevel(logging.INFO)

d = torch.load({inputs_pt!r}, weights_only=True)
a_fp4 = d["a_fp4"].cuda()
a_sf = d["a_sf"].cuda()
a_sf_2d = d["a_sf_2d"].cuda()
w_fp4 = d["w_fp4"].cuda()
b_sf = d["b_sf"].cuda()
w_sf_2d = d["w_sf_2d"].cuda()
alpha = d["alpha"].cuda()
tuner = flashinfer.autotuner.AutoTuner.get()
tuner.load_configs({cache_file!r})
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CUDA]
) as prof:
    out_cand = flashinfer.mm_fp4(
        a_fp4, w_fp4.t(), a_sf_2d, w_sf_2d, alpha, torch.bfloat16, backend="cute-dsl"
    )
    torch.cuda.synchronize()
fi_logger.removeHandler(handler)
fi_logger.setLevel(prev_level)
log_text = log_buf.getvalue()
assert ("fp4_gemm", "Sm8xMmFp4DequantCublasRunner") in tuner._logged_file_hits, (
    f"Expected config file hit for Sm8xMmFp4DequantCublasRunner, "
    f"hits={{tuner._logged_file_hits}}, log={{log_text}}"
)
aut_lines = [ln for ln in log_text.splitlines() if "[Autotuner]" in ln]
if aut_lines:
    assert any(
        "source=config file" in ln and "Sm8xMmFp4DequantCublasRunner" in ln
        for ln in aut_lines
    ), f"Unexpected autotuner log: {{aut_lines}}"
kern_names = [e.key for e in prof.key_averages()]
assert any("dequant_nvfp4_128x4_bf16_kernel" in name for name in kern_names), (
    f"Expected dequant_nvfp4_128x4_bf16_kernel during DISABLE_JIT replay, got {{kern_names[:10]}}"
)
out_ref = torch.empty(({m}, {n}), device="cuda", dtype=torch.bfloat16)
_runner(False, False, False)(
    inputs=[a_fp4, w_fp4.t(), a_sf, b_sf, alpha, torch.bfloat16, out_ref, 16, True, None],
    tactic=64,
)
torch.cuda.synchronize()
assert torch.equal(out_cand, out_ref), "FLASHINFER_DISABLE_JIT replay mismatch"
print("DISABLE_JIT_REPLAY_OK")
"""
    env = os.environ.copy()
    env["FLASHINFER_DISABLE_JIT"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"FLASHINFER_DISABLE_JIT=1 child failed rc={proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "DISABLE_JIT_REPLAY_OK" in proc.stdout


@pytest.mark.parametrize("init_ptr_mode", [0, 1])  # 0=HOST, 1=DEVICE
def test_cublas_handle_guards_restore_nondefault_state(init_ptr_mode):
    import ctypes

    lib = None
    for name in ("libcublas.so.13", "libcublas.so.12", "libcublas.so"):
        try:
            cand = ctypes.CDLL(name)
            if hasattr(cand, "cublasGetStream_v2"):
                lib = cand
                break
        except OSError:
            continue
    assert lib is not None, "Could not load libcublas"

    lib.cublasGetStream_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cublasGetPointerMode_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.cublasSetPointerMode_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.cublasGetMathMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.cublasSetMathMode.argtypes = [ctypes.c_void_p, ctypes.c_int]

    # Non-default stream, pointer mode, and math mode (CUBLAS_TF32_TENSOR_OP_MATH = 3,
    # with CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION bit cleared).
    other_stream = torch.cuda.Stream()
    m, k, n = 137, 4096, 1000
    a_fp4, a_sf = _make_nvfp4(m, k, 901)
    w_fp4, b_sf = _make_nvfp4(n, k, 902)
    alpha = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    _zeros(a_fp4.device)

    handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
    orig_stream = ctypes.c_void_p()
    orig_pm = ctypes.c_int()
    orig_mm = ctypes.c_int()
    assert lib.cublasGetStream_v2(handle, ctypes.byref(orig_stream)) == 0
    assert lib.cublasGetPointerMode_v2(handle, ctypes.byref(orig_pm)) == 0
    assert lib.cublasGetMathMode(handle, ctypes.byref(orig_mm)) == 0

    # Call the C++ entry directly with a non-default stream, pointer mode, and
    # math mode on the handle (since torch.cuda.current_blas_handle() itself resets
    # the handle's stream to PyTorch's current stream before returning it).
    mod = _dequant_cublas_module()
    beta_zero = _zeros(a_fp4.device)
    nondefault_mm = 3  # CUBLAS_TF32_TENSOR_OP_MATH
    try:
        assert (
            lib.cublasSetStream_v2(handle, ctypes.c_void_p(other_stream.cuda_stream))
            == 0
        )
        assert lib.cublasSetPointerMode_v2(handle, ctypes.c_int(init_ptr_mode)) == 0
        assert lib.cublasSetMathMode(handle, ctypes.c_int(nondefault_mm)) == 0

        ok = mod.mm_fp4_dequant_cublas_sm8x(
            a_fp4,
            w_fp4.t(),
            a_sf,
            b_sf,
            alpha,
            beta_zero,
            out,
            int(handle.value),
            1024,
            True,
            None,
        )
        assert ok is True
        torch.cuda.synchronize()

        after_stream = ctypes.c_void_p()
        after_pm = ctypes.c_int()
        after_mm = ctypes.c_int()
        assert lib.cublasGetStream_v2(handle, ctypes.byref(after_stream)) == 0
        assert lib.cublasGetPointerMode_v2(handle, ctypes.byref(after_pm)) == 0
        assert lib.cublasGetMathMode(handle, ctypes.byref(after_mm)) == 0

        assert (after_stream.value or 0) == (other_stream.cuda_stream or 0), (
            f"Stream not restored: expected {other_stream.cuda_stream}, got {after_stream.value}"
        )
        assert after_pm.value == init_ptr_mode, (
            f"PointerMode not restored: expected {init_ptr_mode}, got {after_pm.value}"
        )
        assert after_mm.value == nondefault_mm, (
            f"MathMode not restored: expected {nondefault_mm}, got {after_mm.value}"
        )
    finally:
        lib.cublasSetStream_v2(handle, orig_stream)
        lib.cublasSetPointerMode_v2(handle, orig_pm)
        lib.cublasSetMathMode(handle, orig_mm)


@pytest.mark.parametrize(
    "m,k,n,chunk_rows",
    [
        (4096, 6656, 39936, 9984),
        (4096, 19968, 6656, 3328),
    ],
)
def test_large_mlp_shapes_bit_exact(m, k, n, chunk_rows):
    ref, out = _run_pair(m, k, n, 0.037125, chunk_rows, seed=700 + n)
    _assert_non_unit_alpha_close(
        ref, out, 0.037125, f"large MLP M={m} K={k} N={n} cr={chunk_rows}"
    )


@pytest.mark.parametrize(
    "m,k,n,chunk_rows,alpha_val",
    [
        # M-chunked only with non-128 tail (outer N, inner M)
        (300, 4096, 128, 128, None),
        # 2D M+N chunked: outer N, inner M ((3-1)*640 > (5-1)*300)
        (300, 4096, 640, 128, None),
        (300, 4096, 640, 128, 0.375),
        # 2D M+N chunked: outer M, inner N ((2-1)*640 <= (5-1)*200)
        (200, 4096, 640, 128, None),
        (200, 4096, 640, 128, 0.375),
    ],
)
def test_2d_m_and_n_chunking_both_loop_orders(m, k, n, chunk_rows, alpha_val):
    ref, out = _run_pair(m, k, n, alpha_val, chunk_rows, seed=940 + m + n)
    if alpha_val is None:
        assert torch.equal(ref, out), (
            f"2D chunk mismatch M={m} K={k} N={n} cr={chunk_rows}"
        )
    else:
        _assert_non_unit_alpha_close(
            ref, out, alpha_val, f"2D chunk M={m} K={k} N={n} cr={chunk_rows}"
        )


def test_2d_multichunk_cuda_graph_replay_and_bounded_scratch():
    # Exercises BOTH m_chunk_rows < M (tail 300 = 128+128+44) and n_chunk_rows < N (640 = 5*128)
    m, k, n, chunk_rows = 300, 4096, 640, 128
    a_fp4, a_sf = _make_nvfp4(m, k, 951)
    w_fp4, b_sf = _make_nvfp4(n, k, 952)
    b_fp4 = w_fp4.t()
    alpha = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    out_graph = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_eager = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    runner = _dequant_cublas_runner(True)
    ref_runner = _runner(False, False, False)

    # Eager call reuses a bounded 2D workspace sized to 2 * chunk_rows * K * 2 (<< (M+N)*K*2)
    def _align256(x: int) -> int:
        return (x + 255) & ~255

    ws_bytes = _align256(min(m, chunk_rows) * k * 2) + _align256(
        min(n, chunk_rows) * k * 2
    )
    assert ws_bytes < (m + n) * k * 2
    ws = torch.empty((ws_bytes,), device="cuda", dtype=torch.uint8)
    runner(
        inputs=[
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out_eager,
            16,
            True,
            ws,
        ],
        tactic=chunk_rows,
    )
    ref_runner(
        inputs=[
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out_ref,
            16,
            True,
            None,
        ],
        tactic=64,
    )
    torch.cuda.synchronize()
    _assert_non_unit_alpha_close(
        out_ref, out_eager, 0.5, "2D bounded workspace eager check"
    )

    inputs_g = [
        a_fp4,
        b_fp4,
        a_sf,
        b_sf,
        alpha,
        torch.bfloat16,
        out_graph,
        16,
        True,
        None,
    ]
    runner(inputs=inputs_g, tactic=chunk_rows)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(inputs=inputs_g, tactic=chunk_rows)

    a_fp4_2, a_sf_2 = _make_nvfp4(m, k, 953)
    a_fp4.copy_(a_fp4_2)
    a_sf.copy_(a_sf_2)
    alpha.fill_(3.25)

    g.replay()
    runner(
        inputs=[
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out_eager,
            16,
            True,
            None,
        ],
        tactic=chunk_rows,
    )
    ref_runner(
        inputs=[
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            out_ref,
            16,
            True,
            None,
        ],
        tactic=64,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_eager), "2D CUDA graph replay != eager"
    _assert_non_unit_alpha_close(
        out_ref, out_graph, 3.25, "2D graph replay M=300 K=4096 N=640 cr=128"
    )


def test_unwarmed_zeros_capture_keeps_baseline_and_rejects_deq(tmp_path, monkeypatch):
    from flashinfer.gemm.fp4_dense_sm8x import _zeros_cache

    m, k, n = 64, 4096, 4096
    a_fp4, a_sf = _make_nvfp4(m, k, 961)
    w_fp4, b_sf = _make_nvfp4(n, k, 962)
    alpha = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    a_sf_2d = a_sf.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()
    w_sf_2d = b_sf.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()

    # Warm baseline runner and capture untuned/cache-miss explicit-alpha mm_fp4
    # with _zeros_cache cleared: must keep baseline and NOT fail before AutoTuner.
    ref_out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    _runner(False, False, False)(
        inputs=[
            a_fp4,
            w_fp4.t(),
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            ref_out,
            16,
            True,
            None,
        ],
        tactic=64,
    )
    torch.cuda.synchronize()
    # Single-GPU hosts can only verify the enter -> capture -> exit call order here.
    saved_zeros = dict(_zeros_cache)
    try:
        _zeros_cache.clear()
        AutoTuner.get().clear_cache()
        cap_out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g):
            flashinfer.mm_fp4(
                a_fp4,
                w_fp4.t(),
                a_sf_2d,
                w_sf_2d,
                alpha,
                torch.bfloat16,
                out=cap_out,
                backend="cute-dsl",
            )
        torch.cuda.current_stream().wait_stream(s)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_out, ref_out)

        # If a tuned cache selects Sm8xMmFp4DequantCublasRunner while _zeros is uninitialized,
        # capture must raise RuntimeError explicitly (no silent omission/fallback).
        cache_file = str(tmp_path / "deq_capture_cache.json")
        m_lg = 4096
        a_lg, asf_lg = _make_nvfp4(m_lg, k, 963)
        asf_lg_2d = asf_lg.view(-1, ((k // 16 + 3) // 4) * 4).contiguous()
        AutoTuner.get().clear_cache()
        _force_winner_timing(monkeypatch, "Sm8xMmFp4DequantCublasRunner")
        with flashinfer.autotune(True, cache=cache_file, tuning_buckets=(m_lg,)):
            flashinfer.mm_fp4(
                a_lg,
                w_fp4.t(),
                asf_lg_2d,
                w_sf_2d,
                alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )
        torch.cuda.synchronize()
        _zeros_cache.clear()
        cap_lg = torch.empty((m_lg, n), device="cuda", dtype=torch.bfloat16)
        g2 = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="zero constant"):
            s2 = torch.cuda.Stream()
            s2.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s2), torch.cuda.graph(g2):
                flashinfer.mm_fp4(
                    a_lg,
                    w_fp4.t(),
                    asf_lg_2d,
                    w_sf_2d,
                    alpha,
                    torch.bfloat16,
                    out=cap_lg,
                    backend="cute-dsl",
                )
    finally:
        AutoTuner.get().clear_cache()
        _zeros_cache.clear()
        _zeros_cache.update(saved_zeros)
