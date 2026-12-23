# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for paged benchmark routing and reference comparisons."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def paged_benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks"))
    from flashinfer_benchmark import parse_args
    from routines import attention, flashinfer_benchmark_utils as utils

    real_empty = torch.empty
    block_scales = torch.ones(1, dtype=torch.float32)

    def small_empty(*size, **kwargs):
        if size == (512 * 1024 * 1024,):
            size = (1,)
        return real_empty(*size, **kwargs)

    class PagedWrapper:
        def __init__(self, *args, backend, use_tensor_cores=False, **kwargs):
            if backend == "cute-dsl":
                raise ImportError("CuTe DSL is unavailable")
            self._backend = backend
            self.resolved_backend = backend
            self.use_tensor_cores = use_tensor_cores

        def plan(self, *args, **kwargs):
            pass

        def run(self, q, kv_cache, *args, out, kv_cache_sf=None, **kwargs):
            if kv_cache.dtype == torch.uint8 and kv_cache_sf is not block_scales:
                raise ValueError("NVFP4 requires the fixture's block scales")
            return out.zero_()

    class BatchAttention:
        def __init__(self, **kwargs):
            pass

        def plan(self, *args, **kwargs):
            pass

        def run(self, q, kv_cache, *, out, **kwargs):
            return out.fill_(1), None

    def time_once(fn, *, input_args, **kwargs):
        fn(*input_args)
        return [1.0]

    monkeypatch.setattr(torch, "empty", small_empty)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(attention, "get_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(attention, "bench_gpu_time", time_once)
    monkeypatch.setattr(attention.flashinfer, "BatchAttention", BatchAttention)
    monkeypatch.setattr(
        attention.flashinfer.prefill,
        "BatchPrefillWithPagedKVCacheWrapper",
        PagedWrapper,
    )
    monkeypatch.setattr(
        attention.flashinfer, "BatchAttentionWithAttentionSinkWrapper", PagedWrapper
    )
    monkeypatch.setattr(
        attention.flashinfer, "BatchDecodeWithPagedKVCacheWrapper", PagedWrapper
    )
    monkeypatch.setattr(
        attention,
        "nvfp4_quantize_paged_kv_cache",
        lambda k, v: (
            torch.stack((k, v), dim=1).to(torch.uint8),
            block_scales,
            1.0,
            1.0,
        ),
    )
    monkeypatch.setattr(
        attention, "trtllm_fmha_v2_prefill", lambda **kwargs: kwargs["out"].zero_()
    )

    def run(
        *flags,
        cc=(10, 0),
        routine="BatchPrefillWithPagedKVCacheWrapper",
        return_rows=False,
    ):
        monkeypatch.setattr(utils, "get_compute_capability", lambda _: cc)
        monkeypatch.setattr(attention, "get_compute_capability", lambda _: cc)
        args = parse_args(
            [
                "--routine",
                routine,
                "--batch_size",
                "1",
                "--s_qo",
                "1",
                "--s_kv",
                "16",
                "--page_size",
                "16",
                "--num_qo_heads",
                "8",
                "--num_kv_heads",
                "2",
                "--head_dim_qk",
                "64",
                "--output_path",
                "unused.csv",
                "--no_cuda_graph",
                *flags,
            ]
        )
        rows = attention.run_attention_test(args)
        return rows if return_rows else [row["backend"] for row in rows]

    return run


@pytest.mark.parametrize(
    "window_left, pairs, distinct_kv",
    [
        (-1, 6 + 7 + 8, 8),
        (7, 6 + 7 + 8, 8),
        (6, 6 + 7 + 7, 8),
        (1, 2 + 2 + 2, 4),
        (0, 3, 3),
        (2**31 - 1, 6 + 7 + 8, 8),
    ],
)
def test_speculative_decode_metrics(paged_benchmark, window_left, pairs, distinct_kv):
    (row,) = paged_benchmark(
        "--backends",
        "trtllm-gen",
        "--s_qo",
        "3",
        "--s_kv",
        "8",
        "--window_left",
        str(window_left),
        routine="BatchDecodeWithPagedKVCacheWrapper",
        return_rows=True,
    )
    # The fixture times one BF16 request with 8 query heads and 2 KV heads at 1 ms.
    assert row["causal"]
    assert row["tflops"] == 2 * pairs * 8 * (64 + 64) / 1e9
    assert row["tb_per_sec"] == pytest.approx(
        2 * (3 * 8 + distinct_kv * 2) * (64 + 64) / 1e9
    )


@pytest.mark.parametrize(
    "length, causal, window_left, pairs",
    [
        (4, True, -1, 8),  # Preserve the unwindowed prefill estimate.
        (4, True, 1, 1 + 2 + 2 + 2),
        (4, False, 1, 4 + 4 + 3 + 2),
        (8193, True, 4096, sum(min(i, 4097) for i in range(1, 8194))),
    ],
)
def test_prefill_tflops(paged_benchmark, length, causal, window_left, pairs):
    (row,) = paged_benchmark(
        "--backends",
        "fa2",
        "--s_qo",
        str(length),
        "--s_kv",
        str(length),
        "--window_left",
        str(window_left),
        *(["--causal"] if causal else []),
        return_rows=True,
    )
    # An FP32 average length loses one pair in the long windowed case.
    assert row["tflops"] == 2 * pairs * 8 * (64 + 64) / 1e9


@pytest.mark.parametrize("backend_count", [1, 2])
def test_packed_batch_attention_skips_unequal_value_width(
    paged_benchmark, backend_count
):
    assert paged_benchmark(
        "--backends",
        *(["batch-attention"] * backend_count),
        "fa2",
        "--head_dim_vo",
        "128",
    ) == ["fa2"]


def test_nvfp4_sink_wrapper_receives_block_scales(paged_benchmark):
    assert paged_benchmark(
        "--backends", "fa2", "trtllm-gen", "--sinks", "--kv_dtype", "nvfp4", "--causal"
    ) == ["fa2", "trtllm-gen"]


def test_fmha_v2_drops_zero_window_but_keeps_positive_window(paged_benchmark):
    for width, expected in (("0", ["fa2"]), ("1", ["trtllm-fmha-v2", "fa2"])):
        assert (
            paged_benchmark(
                "--backends",
                "trtllm-fmha-v2",
                "fa2",
                "--causal",
                "--window_left",
                width,
                cc=(9, 0),
            )
            == expected
        )


def test_reference_check_compares_fa3_and_batch_attention(paged_benchmark):
    with pytest.raises(AssertionError, match="output mismatch"):
        paged_benchmark("--backends", "fa3", "batch-attention", "--refcheck", cc=(9, 0))


@pytest.mark.parametrize(
    "routine",
    ["BatchPrefillWithPagedKVCacheWrapper", "BatchDecodeWithPagedKVCacheWrapper"],
)
def test_optional_cute_dsl_constructor_does_not_abort_fa2(paged_benchmark, routine):
    assert paged_benchmark("--backends", "cute-dsl", "fa2", routine=routine) == ["fa2"]


@pytest.mark.parametrize("width", [0, 1])
def test_full_mask_window_skips_prims_ts_but_runs_xqa(
    paged_benchmark, monkeypatch, width
):
    from flashinfer import decode

    calls = []

    def run_xqa(*, backend, window_left, mask, out, **kwargs):
        calls.append((backend, window_left, mask.view(torch.int32).flatten().tolist()))
        return out.zero_()

    monkeypatch.setattr(decode, "trtllm_batch_decode_with_kv_cache", run_xqa)
    assert paged_benchmark(
        "--backends",
        "prims-ts",
        "xqa",
        "prims_ts",
        "--s_qo",
        "3",
        "--spec_dec_mask",
        "full",
        "--window_left",
        str(width),
        routine="BatchDecodeWithPagedKVCacheWrapper",
    ) == ["xqa"]
    # Both the probe and timed call see all three draft tokens in every row.
    assert calls == [("xqa", width, [7, 7, 7])] * 2


@pytest.mark.parametrize("s_qo,others", [(3, []), (1, ["fa2"])])
def test_prims_ts_decode_skips_oversized_window(paged_benchmark, s_qo, others):
    rows = paged_benchmark(
        "--backends",
        "prims-ts",
        *others,
        "--s_qo",
        str(s_qo),
        "--window_left",
        str(2**31 - 1),
        routine="BatchDecodeWithPagedKVCacheWrapper",
    )
    assert rows == others


@pytest.mark.parametrize(
    "s_qo,mask,width",
    [(1, "full", 1), (3, "full", -1), (3, "causal", 0), (3, "causal", 2**31 - 2)],
)
def test_prims_ts_decode_keeps_supported_windows(
    paged_benchmark, monkeypatch, s_qo, mask, width
):
    from flashinfer.attention.prims_ts import decode

    # Let plan validate the mask and window. Unrelated plan errors must propagate.
    class DeviceCheckReached(ValueError):
        pass

    def stop_at_device_check(device):
        raise DeviceCheckReached

    monkeypatch.setattr(decode, "validate_runtime_device", stop_at_device_check)
    with pytest.raises(DeviceCheckReached):
        paged_benchmark(
            "--backends",
            "prims-ts",
            "--s_qo",
            str(s_qo),
            "--spec_dec_mask",
            mask,
            "--window_left",
            str(width),
            routine="BatchDecodeWithPagedKVCacheWrapper",
        )
