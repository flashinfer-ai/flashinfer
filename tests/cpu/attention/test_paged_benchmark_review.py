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
        return [row["backend"] for row in attention.run_attention_test(args)]

    return run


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
