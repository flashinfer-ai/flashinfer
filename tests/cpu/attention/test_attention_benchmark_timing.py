# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that benchmark callbacks consume the timer's rotated inputs."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def _load_runners(namespace):
    path = Path(__file__).resolve().parents[3] / "benchmarks/routines/attention.py"
    tree = ast.parse(path.read_text(), str(path))
    runner_names = {
        "testAppendPagedKVCache",
        "testMergeStates",
        "_select_reference_output",
        "_has_ignored_mode_flags",
    }
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in runner_names
    ]
    exec(compile(ast.Module(functions, []), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in runner_names})


def _tensors(items):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from _tensors(item)
        elif isinstance(item, torch.Tensor):
            yield item


def _rotate(item):
    if isinstance(item, tuple):
        return tuple(_rotate(part) for part in item)
    if isinstance(item, torch.Tensor):
        return item.clone()
    return item


@pytest.fixture
def benchmark():
    kernel_calls = []
    device = torch.device("cpu")

    def kernel(name):
        def call(*args, **kwargs):
            kernel_calls.append((name, list(_tensors((*args, *kwargs.values())))))

        return call

    def bench_gpu_time(*, fn, input_args=(), input_kwargs=None, **timing_options):
        assert timing_options["cold_l2_cache"]
        rotated_args = _rotate(input_args)
        rotated_kwargs = {
            key: _rotate(value) for key, value in (input_kwargs or {}).items()
        }
        expected = list(_tensors((*rotated_args, *rotated_kwargs.values())))
        assert expected, "cold-L2 timing needs the runner's tensors"
        fn(*rotated_args, **rotated_kwargs)
        _, observed = kernel_calls[-1]
        assert {id(value) for value in observed} == {id(value) for value in expected}
        return [1.0]

    flashinfer = SimpleNamespace(
        get_seq_lens=lambda *_: torch.tensor([4]),
        get_batch_indices_positions=lambda _, seq_lens, count: (
            torch.zeros(count, dtype=torch.int32),
            (torch.arange(count) + seq_lens[0] - count).int(),
        ),
        **{
            name: kernel(name)
            for name in (
                "append_paged_kv_cache",
                "append_paged_mla_kv_cache",
                "nvfp4_quantize_append_paged_kv_cache",
                "nvfp4_quantize_append_paged_kv_cache_with_slot_mapping",
                "nvfp4_quantize_append_paged_mla_kv_cache",
                "merge_state",
                "merge_states",
            )
        },
    )
    runners = _load_runners(
        dict(
            flashinfer=flashinfer,
            torch=torch,
            np=np,
            get_device=lambda _: device,
            filter_backends_by_compute_capability=lambda backends, *_: backends,
            sample_actual_seq_lens=lambda length, batch, *_: torch.full(
                (batch,), length
            ),
            dtype_str_to_torch_dtype=lambda name: getattr(torch, name),
            bench_gpu_time=bench_gpu_time,
            print_perf_metrics=lambda *_: None,
        )
    )
    args = SimpleNamespace(
        verbose=0,
        generate_repro_command=False,
        backends=["cuda"],
        page_size=2,
        s_qo=2,
        s_kv=4,
        batch_size=1,
        num_qo_heads=2,
        num_kv_heads=1,
        head_dim_qk=32,
        head_dim_vo=32,
        head_dim_ckv=32,
        head_dim_kpe=32,
        kv_layout="HND",
        q_dtype="bfloat16",
        random_actual_seq_len=False,
        refcheck=False,
        window_left=-1,
        logits_soft_cap=0,
        sinks=False,
        use_token_head_sf=False,
        use_fp16_softmax=False,
        uses_spcompress=False,
        skip_softmax_threshold_scale_factor=None,
        sparse_mla_top_k=0,
        dry_run_iters=1,
        num_iters=1,
        use_cupti=False,
        no_cuda_graph=False,
        output_path=None,
    )
    return runners, args, kernel_calls


@pytest.mark.parametrize(
    "kind,dtype,slot_mapping,kernel,tensor_count",
    [
        ("mha", "bfloat16", False, "append_paged_kv_cache", 9),
        ("mla", "bfloat16", False, "append_paged_mla_kv_cache", 9),
        ("mha", "nvfp4", False, "nvfp4_quantize_append_paged_kv_cache", 11),
        ("mla", "nvfp4", False, "nvfp4_quantize_append_paged_mla_kv_cache", 10),
        (
            "mha",
            "nvfp4",
            True,
            "nvfp4_quantize_append_paged_kv_cache_with_slot_mapping",
            9,
        ),
    ],
)
def test_append_rotates_inputs_and_cache(
    benchmark, kind, dtype, slot_mapping, kernel, tensor_count
):
    runners, args, calls = benchmark
    args.routine = "append_paged_kv_cache"
    args.kv_cache_kind = kind
    args.kv_dtype = dtype
    args.slot_mapping = slot_mapping
    runners.testAppendPagedKVCache(args)
    assert calls[0][0] == kernel
    assert len(calls[0][1]) == tensor_count


@pytest.mark.parametrize(
    "num_states,kernel,tensor_count", [(2, "merge_state", 4), (3, "merge_states", 2)]
)
def test_merge_rotates_only_tensors_passed_to_the_kernel(
    benchmark, num_states, kernel, tensor_count
):
    runners, args, calls = benchmark
    args.routine = "merge_states"
    args.num_states = num_states
    runners.testMergeStates(args)
    assert calls[0][0] == kernel
    assert len(calls[0][1]) == tensor_count


def test_reference_falls_back_after_trying_preferred_backends(benchmark):
    runners, _, _ = benchmark
    first, second = object(), object()
    outputs = {"fa3": first, "batch-attention": second}
    assert runners._select_reference_output(outputs, ("missing",)) == ("fa3", first)
    assert runners._select_reference_output(outputs, ("batch-attention",)) == (
        "batch-attention",
        second,
    )
    assert runners._select_reference_output({}, ("missing",)) == (None, None)


def test_dense_attention_rejects_sparse_mla_flag(benchmark, capsys):
    runners, args, _ = benchmark
    args.routine = "BatchPrefillWithRaggedKVCacheWrapper"
    args.sparse_mla_top_k = 64
    assert runners._has_ignored_mode_flags(args)
    assert "--sparse_mla_top_k" in capsys.readouterr().out
    assert not runners._has_ignored_mode_flags(args, consumed=("sparse_mla_top_k",))
