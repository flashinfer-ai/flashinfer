# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Contract and exactness checks for the selective backend."""

import importlib.util
import math
import os
import subprocess
import sys
import textwrap
from itertools import product

import pytest
import torch

from flashinfer.attn_scores import FP8MQATopKWrapper
from flashinfer.utils import is_sm100a_supported
from tests.infra.test_helpers.parametrize import parametrize_product


def _selective_available():
    return (
        torch.cuda.is_available()
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    )


def _blackwell():
    if not _selective_available():
        pytest.skip("requires SM100 or SM103 and CuTe DSL")


def _rows(q, weights, keys, scales, q_lengths, kv_lengths, ratio):
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        result, qb, kb = [], 0, 0
        for qn, kn in zip(q_lengths, kv_lengths, strict=True):
            for row in range(qn):
                end = (kn - qn + row + 1) // ratio
                dots = q[qb + row].float() @ keys[kb : kb + end].float().T
                result.append(
                    (dots.relu() * weights[qb + row, :, None]).sum(0)
                    * scales[kb : kb + end]
                )
            qb += qn
            kb += kn // ratio
        return result
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _check_selection(selected, expected_rows, top_k):
    for row, scores in enumerate(expected_rows):
        count = min(top_k, scores.numel())
        indices = selected[row, :count].long()
        assert ((indices >= 0) & (indices < scores.numel())).all()
        assert indices.unique().numel() == count
        torch.testing.assert_close(
            scores[indices].sort().values,
            scores.topk(count).values.sort().values,
            atol=5e-5,
            rtol=1e-5,
        )
        assert (selected[row, count:] == -1).all()


_requires_selective_sm100 = pytest.mark.skipif(
    not _selective_available(), reason="requires SM100 or SM103 and CuTe DSL"
)


def test_selective_import_keeps_shared_cutlass_methods():
    # A fresh process catches import-time mutation even after other selective tests.
    program = """
import cutlass.cute as cute
import cutlass.pipeline as pipeline
release = pipeline.PipelineTmaAsync.consumer_release
fma = cute.arch.fma_packed_f32x2
add = cute.arch.add_packed_f32x2
import flashinfer.experimental.attn_scores.kernels.selective_topk
assert pipeline.PipelineTmaAsync.consumer_release is release, 'shared TMA release changed'
assert cute.arch.fma_packed_f32x2 is fma, 'shared packed FMA changed'
assert cute.arch.add_packed_f32x2 is add, 'shared packed add changed'
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("invalid", ["scale", "score_ends"])
def test_selective_raw_rejects_invalid_scale_or_score_end_storage(invalid):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.api import (
        ThrowawayTopK,
    )

    q = torch.empty((2, 4, 128), device="cuda", dtype=torch.float8_e4m3fn)
    k = torch.empty((128, 128), device="cuda", dtype=torch.float8_e4m3fn)
    weights = torch.ones((2, 4), device="cuda")
    bounds = torch.zeros(2, device="cuda", dtype=torch.int32)
    scales = torch.ones(127 if invalid == "scale" else 128, device="cuda")
    score_ends = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="key scales|score ends"):
        ThrowawayTopK(
            q,
            k,
            weights,
            bounds,
            bounds,
            k_scale=scales,
            _score_ends=score_ends if invalid == "score_ends" else None,
        )


def test_dsv4_flash_fixed_sample_covers_both_halves():
    _blackwell()
    rows, keys, heads = 64, 32768, 64
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        max_context_length=keys * 4,
        max_chunk_size=rows,
        max_batch_size=1,
        num_heads=heads,
        top_k=512,
        compression_ratio=4,
        qkv_dtype="mxfp4",
        model_config="DS-V4-Flash",
        device="cuda",
    )
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys * 4], device="cuda", dtype=torch.int32),
        num_query_rows=rows,
    )
    q = torch.full((rows, heads, 64), 0x22, device="cuda", dtype=torch.uint8)
    k = torch.zeros((keys, 64), device="cuda", dtype=torch.uint8)
    k[keys // 2 :].fill_(0x22)
    q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
    k_scale = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
    weights = torch.ones((rows, heads), device="cuda")
    op.run(q, weights, k, q_scale=q_scale, k_scale=k_scale)
    engine = op._capacity_plan._engine
    name, sampler = engine.stages[0]
    assert name == "K1"
    sampler.run()
    # Only the second half has a positive score, and it spans 64 of the 128 strata.
    assert (engine.upper_samples[-1, :128] > 0).sum().item() == 64


# relu_strict publishes step-only bounds, so a short K needs the layer guard.
@pytest.mark.parametrize("math_mode", ["relu_fast", "relu_strict"])
def test_selective_aligned_extent_invalid_prefix_fails_closed_on_replay(math_mode):
    _blackwell()
    rows, keys, heads = 64, 128, 4
    q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.rand((rows, heads), device="cuda")
    scales = torch.ones(keys, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        strategy="selective",
        backend="cutedsl",
        num_heads=heads,
        top_k=512,
        max_context_length=256,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        math_mode=math_mode,
    )
    op.repair_error.fill_(32)
    op.plan(qo, kv, num_query_rows=rows)
    assert op.repair_error.item() == 0
    op.run(q, weights, k, k_scale=scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv, num_query_rows=rows)
        result = op.run(q, weights, k, k_scale=scales)
    graph.replay()
    torch.cuda.synchronize()
    assert op.error.item() == 0
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        scores = (
            torch.einsum("rhd,kd->rhk", q.float(), k.float()).relu()
            * weights[:, :, None]
        ).sum(1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    for row in range(rows):
        end = keys - rows + row + 1
        selected = result[row, :end].long()
        assert selected.unique().numel() == end
        assert torch.all((selected >= 0) & (selected < end))
        assert torch.all(result[row, end:] == -1)
        torch.testing.assert_close(
            scores[row, selected].sort().values, scores[row, :end].sort().values
        )
    kv[-1] = 256
    op.repair_error.fill_(32)
    graph.replay()
    torch.cuda.synchronize()
    assert op.error.item() & 4
    assert op.repair_error.item() == 0
    assert torch.all(result == -1)


_CACHED_RUN = """
    import sys

    import cutlass.cute as cute
    import torch

    rows, keys, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    compile_kernel, compiles = cute.compile, []


    def counted(*args, **kwargs):
        compiles.append(1)
        return compile_kernel(*args, **kwargs)


    cute.compile = counted
    from flashinfer.attn_scores import FP8MQATopKWrapper

    heads, generator = 64, torch.Generator().manual_seed(rows + keys)
    q = torch.randn((rows, heads, 128), generator=generator).to(torch.float8_e4m3fn)
    k = torch.randn((keys, 128), generator=generator).to(torch.float8_e4m3fn)
    weights = torch.rand((rows, heads), generator=generator)
    scales = torch.rand(keys, generator=generator) + 0.5
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        top_k=512,
        max_context_length=12288,
        max_chunk_size=256,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(
        torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        torch.tensor([0, keys], dtype=torch.int32, device="cuda"),
        num_query_rows=rows,
    )
    selected = op.run(q.cuda(), weights.cuda(), k.cuda(), k_scale=scales.cuda())
    torch.cuda.synchronize()
    assert op.error.item() == op.repair_error.item() == 0
    torch.save(
        dict(q=q, k=k, weights=weights, scales=scales, selected=selected.cpu(),
             compiles=len(compiles)),
        path,
    )
"""


@_requires_selective_sm100
def test_wrapper_kernels_load_from_disk_in_new_processes(tmp_path):
    """A fresh process loads every kernel from disk, also for new Q and K extents.

    Q and K rows are dynamic kernel dimensions. The selection policy and the
    candidate arena width still follow the K extent in steps; the extents below
    stay in one step, so they must reuse the cold process's kernels.
    """
    env = dict(os.environ, FLASHINFER_WORKSPACE_BASE=str(tmp_path / "workspace"))
    for name in ("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "FLASHINFER_DISABLE_JIT"):
        env.pop(name, None)

    def run(label, rows, keys):
        path = tmp_path / f"{label}.pt"
        subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent(_CACHED_RUN),
                str(rows),
                str(keys),
                str(path),
            ],
            env=env,
            check=True,
            timeout=1800,
        )
        result = torch.load(path)
        expected = _rows(
            result["q"].cuda(),
            result["weights"].cuda(),
            result["k"].cuda(),
            result["scales"].cuda(),
            [rows],
            [keys],
            1,
        )
        _check_selection(result["selected"].cuda(), expected, 512)
        return result["compiles"]

    assert run("cold", 256, 8192) > 0
    assert run("hit", 256, 8192) == 0
    assert run("new_extents", 192, 10240) == 0


@pytest.mark.parametrize("encoding", ["fp8", "mxfp4"])
def test_selective_caller_graph_ownership_and_host_hints(encoding, monkeypatch):
    """Hints, prepared K/scale bindings and replans share caller-owned graphs."""
    _blackwell()
    torch.manual_seed(47)
    rows, keys, heads = 64, 1024, 64
    weights = torch.randn((rows, heads), device="cuda")
    if encoding == "fp8":
        q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
        scales = torch.ones(keys, device="cuda")
        q_scale = None
    else:
        q = torch.randint(0, 256, (rows, heads, 64), device="cuda", dtype=torch.uint8)
        k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8)
        scales = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
    pool = k
    other_pool = pool.clone()
    other_scales = scales.clone()
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    hints = (torch.tensor([0, rows]), torch.tensor([keys]))
    graph = torch.cuda.CUDAGraph()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        qf = q.float() if encoding == "fp8" else _decode_fp4(q)
        kf = k.float() if encoding == "fp8" else _decode_fp4(k)
        scores = (torch.einsum("rhd,kd->rhk", qf, kf).relu() * weights[:, :, None]).sum(
            1
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    scores.masked_fill_(
        torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
    )

    def assert_exact(value):
        assert torch.all(value >= 0) and torch.all(value < ends[:, None])
        ordered = value.sort(1).values
        assert not torch.any(ordered[:, 1:] == ordered[:, :-1])
        selected = scores.gather(1, value.long()).sort(1, descending=True).values
        torch.testing.assert_close(
            selected, scores.topk(512, dim=1).values, rtol=1e-4, atol=1e-3
        )

    def unexpected_graph(*args, **kwargs):
        raise AssertionError("wrapper must not own a CUDA graph")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "CUDAGraph", unexpected_graph)
        op = FP8MQATopKWrapper(
            backend="cutedsl",
            qkv_dtype=encoding,
            num_heads=heads,
            top_k=512,
            max_context_length=keys,
            max_chunk_size=rows,
            max_batch_size=1,
            device="cuda",
        )
        op.plan(qo, kv, num_query_rows=rows, next_n=None, host_length_hints=hints)
        expected = op.run(q, weights, pool, k_scale=scales, q_scale=q_scale)
        torch.cuda.synchronize()
        assert op.error.item() == op.repair_error.item() == 0
        assert_exact(expected)
        plan = op._capacity_plan
        original_engine, plan_type = plan._engine, type(plan)
        original_execute = plan_type._prepare_layer_inputs

        def fail_second_pool(self, value, **kwargs):
            if self is plan and value.data_ptr() == other_pool.data_ptr():
                raise RuntimeError("injected pool warmup failure")
            return original_execute(self, value, **kwargs)

        with monkeypatch.context() as failure_patch:
            failure_patch.setattr(plan_type, "_prepare_layer_inputs", fail_second_pool)
            with pytest.raises(RuntimeError, match="injected pool warmup failure"):
                op.run(q, weights, other_pool, k_scale=other_scales, q_scale=q_scale)
        assert plan._engine is original_engine and len(plan._pool_bindings) == 1
        assert_exact(op.run(q, weights, pool, k_scale=scales, q_scale=q_scale))
        assert_exact(
            op.run(q, weights, other_pool, k_scale=other_scales, q_scale=q_scale)
        )
        with torch.cuda.graph(graph):
            op.plan(qo, kv, num_query_rows=rows)
            result = op.run(
                q, weights, other_pool, k_scale=other_scales, q_scale=q_scale
            )
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(result)
        assert {binding[0].data_ptr() for binding in plan._pool_bindings.values()} == {
            pool.data_ptr(),
            other_pool.data_ptr(),
        }
        addresses = {
            name: value.data_ptr() for name, value in op.input_buffers().items()
        }
        op.plan(
            qo,
            kv,
            num_query_rows=rows,
            host_length_hints=(hints[0], torch.tensor([keys - 128])),
        )
        invalid = op.run(q, weights, pool, k_scale=scales, q_scale=q_scale)
        torch.cuda.synchronize()
        assert op.error.item() & 2
        assert torch.all(invalid == -1)
        op.plan(qo, kv, num_query_rows=rows, host_length_hints=hints)
        recovered = op.run(q, weights, pool, k_scale=scales, q_scale=q_scale)
        torch.cuda.synchronize()
        assert op.error.item() == op.repair_error.item() == 0
        assert_exact(recovered)
        assert addresses == {
            name: value.data_ptr() for name, value in op.input_buffers().items()
        }
        del graph
        op.clear_pools()
        assert not plan._pool_bindings


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"backend": "bad"}, "backend"),
        (
            {"backend": "cutedsl", "num_heads": 8},
            "backend='cutedsl' does not support num_heads=8.*backend='primsts'",
        ),
        ({"backend": "cutedsl", "num_heads": 64, "max_batch_size": 0}, "positive"),
        ({"backend": "v1"}, "backend"),
        ({"backend": "v2"}, "backend"),
        (
            {
                "backend": "cutedsl",
                "qkv_dtype": "mxfp8",
                "math_mode": "relu_fast",
                "num_heads": 64,
            },
            "MXFP8.*relu_fast",
        ),
    ],
)
def test_selective_unsupported_contract(kwargs, match):
    settings = dict(
        device="cuda",
        max_context_length=8192,
        max_chunk_size=64,
        max_batch_size=1,
        num_heads=64,
    )
    settings.update(kwargs)
    with pytest.raises(ValueError, match=match):
        FP8MQATopKWrapper(**settings)


@pytest.mark.parametrize(
    "name,config",
    [
        ("DS-V3.2", (64, 128, 2048, 1)),
        ("DS-V4.1-Flash", (32, 128, 512, 2)),
        ("DS-V4.1-Flash", (32, 128, 512, 1)),
        ("Kimi-K3.1-Pro", (32, 128, 2048, 1)),
        ("DS-V4-Flash", (64, 128, 512, 4)),
        ("DS-V4-Pro", (64, 128, 1024, 4)),
        ("GLM-5.3-Flash", (32, 128, 512, 4)),
        ("GLM-5.3", (32, 128, 2048, 1)),
        ("Qwen3.8-Flash-Next", (4, 128, 512, 4)),
        (None, (4, 128, 512, 1)),
    ],
)
def test_selective_automatic_model_config(name, config):
    from flashinfer.experimental.attn_scores.indexer_config import resolve_model_config

    inferred = {"Qwen3.8-Flash-Next": None, "Kimi-K3.1-Pro": "GLM-5.3"}.get(name, name)
    if name == "DS-V4.1-Flash" and config[-1] == 1:
        inferred = None
    assert resolve_model_config(*config) == inferred
    if name is None:
        return
    assert resolve_model_config(*config, model_config=name) == name
    with pytest.raises(ValueError, match="compression_ratio"):
        resolve_model_config(*config[:3], 3, model_config=name)


def _decode_fp4(packed):
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    return torch.stack(
        (table[(packed & 15).long()], table[(packed >> 4).long()]), -1
    ).flatten(-2)


@pytest.mark.parametrize("math_mode", ["relu_strict", "relu_fast"])
@pytest.mark.parametrize("encoding", ["fp8", "mxfp4"])
@pytest.mark.parametrize(
    "heads,top_k,keys,score_dtype",
    [
        (4, 512, 8192, torch.float32),
        (32, 512, 8192, torch.float32),
        (32, 2048, 8192, torch.float32),
        (64, 512, 8192, torch.float32),
        (64, 1024, 8192, torch.float32),
        (64, 2048, 8192, torch.float32),
        (32, 512, 16384, torch.float32),
        (32, 512, 16384, torch.float16),
        (4, 512, 8192, torch.float16),
        (32, 2048, 8192, torch.float16),
        (64, 512, 8192, torch.float16),
        (64, 1024, 8192, torch.float16),
        (64, 2048, 8192, torch.float16),
        (4, 512, 8192, torch.bfloat16),
        (32, 512, 8192, torch.bfloat16),
        (32, 512, 16384, torch.bfloat16),
        (32, 2048, 8192, torch.bfloat16),
        (64, 512, 8192, torch.bfloat16),
        (64, 1024, 8192, torch.bfloat16),
        (64, 2048, 8192, torch.bfloat16),
    ],
)
def test_selective_layer_updates_and_capture(
    encoding, heads, top_k, keys, score_dtype, math_mode
):
    _blackwell()
    torch.manual_seed(13)
    rows = 64
    weights = torch.randn((rows, heads), device="cuda")
    if encoding == "fp8":
        q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
        scales = torch.ones(keys, device="cuda")
        q_scale = None
    else:
        q = torch.randint(0, 256, (rows, heads, 64), device="cuda", dtype=torch.uint8)
        k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8)
        scales = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        qkv_dtype=encoding,
        logits_dtype=score_dtype,
        math_mode=math_mode,
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv)
    result = op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    eager_result = result.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    for step in range(3):
        if step == 2:
            weights.neg_()
            if encoding == "fp8":
                q.copy_(torch.randn(q.shape, device="cuda").to(q.dtype))
            else:
                q.bitwise_xor_(0x88)
                q_scale.fill_(128)
        if step:
            graph.replay()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        current = eager_result if step == 0 else result
        qf = (
            q.float() if encoding == "fp8" else _decode_fp4(q) * (2 if step == 2 else 1)
        )
        kf = k.float() if encoding == "fp8" else _decode_fp4(k)
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            scores = torch.einsum("rhd,kd->rhk", qf, kf).relu()
            scores = (scores * weights[:, :, None]).sum(1).to(score_dtype).float()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
        scores.masked_fill_(
            torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
        )
        selected = scores.gather(1, current.long()).sort(1, descending=True).values
        expected = scores.topk(top_k, dim=1).values
        torch.testing.assert_close(selected, expected, rtol=1e-4, atol=1e-3)
        assert not torch.any(
            current.sort(1).values[:, 1:] == current.sort(1).values[:, :-1]
        )


@pytest.mark.parametrize("encoding", ["fp8", "mxfp4"])
@pytest.mark.parametrize("top_k", [512, 1024])
@pytest.mark.parametrize("preset", [False, True], ids=["generic", "preset"])
def test_selective_empty_initial_tile_and_causal_topk_boundary(encoding, top_k, preset):
    _blackwell()
    rows, heads, keys, ratio = 8192, 64, 2048, 4
    generator = torch.Generator(device="cuda").manual_seed(1)

    def quantize(count):
        values = torch.randn(
            (count, 128), device="cuda", dtype=torch.float32, generator=generator
        )
        if encoding == "fp8":
            return values.to(torch.float8_e4m3fn), None
        from flashinfer.quantization.fp4_quantization import mxfp4_quantize
        from flashinfer.tllm_enums import SfLayout

        packed, scales = mxfp4_quantize(
            values.to(torch.bfloat16), backend="cuda", sfLayout=SfLayout.layout_linear
        )
        return packed.view(count, 64), scales.view(count, 4)

    q, q_scales = quantize(rows * heads)
    q = q.view(rows, heads, -1)
    k, scales = quantize(keys)
    if encoding == "fp8":
        scales = torch.rand(keys, device="cuda", generator=generator) * 0.1 + 0.01
        q_scale, qf, kf = None, q.float(), k.float()
    else:
        q_scales = q_scales.view(rows, heads, 4)
        qf = _decode_fp4(q) * torch.exp2(q_scales.float() - 127).repeat_interleave(
            32, -1
        )
        kf = _decode_fp4(k) * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
        q_scale = q_scales.contiguous().view(torch.int32).squeeze(-1)
    weights = (
        torch.rand(
            (rows, heads), device="cuda", dtype=torch.float32, generator=generator
        )
        * 0.01
    )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32)
    model = ("DS-V4-Flash" if top_k == 512 else "DS-V4-Pro") if preset else None
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        qkv_dtype=encoding,
        logits_dtype=torch.float32,
        model_config=model,
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv, num_query_rows=rows)
    op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    graph.replay()
    torch.cuda.synchronize()
    assert op.error.item() == 0 and op.repair_error.item() == 0
    # The first persistent H64 tile is wholly empty. Later tiles cross K;
    # selecting every key in the early rows alone cannot expose stale scores.
    assert bool((selected[: ratio - 1] == -1).all())
    assert bool((op._capacity_plan._engine.counts[: ratio - 1] == 0).all())
    ends = torch.arange(1, rows + 1, device="cuda") // ratio
    assert bool((ends == top_k + 1).any()) and bool((ends > 1.05 * top_k).any())
    stride = 2 * torch.cuda.get_device_properties(q.device).multi_processor_count
    first_persistent_after_k = (
        (ratio * top_k + ratio - 1 + stride - 1) // stride * stride
    )
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        positions = torch.arange(keys, device="cuda")
        for first in range(0, rows, 32):
            stop = min(first + 32, rows)
            scores = torch.einsum("rhd,kd->rhk", qf[first:stop], kf).relu()
            scores = (scores * weights[first:stop, :, None]).sum(1)
            if encoding == "fp8":
                scores.mul_(scales[None])
            scores.masked_fill_(positions[None] >= ends[first:stop, None], -torch.inf)
            indices = selected[first:stop].long()
            valid = indices >= 0
            assert torch.equal(valid.sum(1), ends[first:stop].clamp(max=top_k))
            assert bool(((indices < ends[first:stop, None]) | ~valid).all())
            ordered = indices.sort(1).values
            assert not bool(
                ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
            )
            actual = scores.gather(1, indices.clamp(min=0)).masked_fill(
                ~valid, -torch.inf
            )
            expected = scores.topk(top_k, dim=1).values
            query_rows = torch.arange(first, stop, device="cuda")
            exact_rows = (ends[first:stop] == top_k + 1) | (
                (query_rows >= first_persistent_after_k)
                & (query_rows < first_persistent_after_k + 2)
            )
            if bool(exact_rows.any()):
                torch.testing.assert_close(
                    actual[exact_rows].sort(1).values,
                    expected[exact_rows].sort(1).values,
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                actual.sort(1, descending=True).values, expected, rtol=1e-4, atol=1e-4
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


@pytest.mark.parametrize("encoding", ["fp8", "mxfp4"])
def test_selective_fast_contract_changes_fail_closed(encoding):
    _blackwell()
    rows, capacity_rows, keys, heads = 48, 64, 1024, 32
    weights = torch.full((rows, heads), 0.125, device="cuda")
    if encoding == "fp8":
        q = torch.ones((rows, heads, 128), device="cuda", dtype=torch.float8_e4m3fn)
        k = torch.ones((keys, 128), device="cuda", dtype=q.dtype)
        scales = torch.ones(keys, device="cuda")
        q_scale = None
    else:
        q = torch.full((rows, heads, 64), 0x22, device="cuda", dtype=torch.uint8)
        k = torch.full((keys, 64), 0x22, device="cuda", dtype=torch.uint8)
        scales = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        qkv_dtype=encoding,
        math_mode="relu_fast",
        num_heads=heads,
        max_context_length=keys,
        max_chunk_size=capacity_rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv, num_query_rows=rows)
    op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op.run(q, weights, k, k_scale=scales, q_scale=q_scale)

    # Bounds apply only to active rows; unused capacity may contain old data.
    buffers = op.input_buffers()
    buffers["weights"][rows:].fill_(float("nan"))
    if q_scale is not None:
        buffers["q_scale"][rows:].fill_(-1)

    for value in (0.0, 2**-125, 0.125):
        op.plan(qo, kv, num_query_rows=rows)
        weights.fill_(value)
        graph.replay()
        torch.cuda.synchronize()
        assert op.repair_error.item() == 0
        assert torch.all(result >= 0)
        ordered = result.sort(1).values
        assert not torch.any(ordered[:, 1:] == ordered[:, :-1])

    for value in (2**-130, float("nan"), float("inf"), -float("inf")):
        op.plan(qo, kv, num_query_rows=rows)
        weights.fill_(0.125)
        weights[0, 0] = value
        graph.replay()
        torch.cuda.synchronize()
        assert op.repair_error.item() == 16
        assert torch.all(result == -1)

    if q_scale is not None:
        weights.fill_(0.125)
        for change_q in (True, False):
            op.plan(qo, kv, num_query_rows=rows)
            if change_q:
                q_scale[0, 0, 0] = 160
            else:
                q_scale.fill_(127)
                scales[0, 0] = 160
            graph.replay()
            torch.cuda.synchronize()
            assert op.repair_error.item() == 16
            assert torch.all(result == -1)
        op.plan(qo, kv, num_query_rows=rows)
        q_scale.fill_(159)
        scales.fill_(159)
        graph.replay()
        torch.cuda.synchronize()
        assert op.repair_error.item() == 0
        assert torch.all(result >= 0)


@pytest.mark.parametrize("named", [False, True])
def test_selective_qwen_contract_changes_fail_closed(named):
    _blackwell()
    rows, keys, heads = 64, 8192, 4
    q = torch.ones((rows, heads, 128), device="cuda", dtype=torch.float8_e4m3fn)
    k = torch.ones((keys, 128), device="cuda", dtype=torch.float8_e4m3fn)
    weights = torch.full((rows, heads), 128**-0.5, device="cuda")
    scales = torch.ones(keys, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * 4], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        max_context_length=keys * 4,
        compression_ratio=4,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        model_config="Qwen3.8-Flash-Next" if named else None,
    )
    op.plan(qo, kv)

    def check_valid(output):
        ends = (keys * 4 - rows + torch.arange(1, rows + 1, device="cuda")) // 4
        indices = output.long()
        assert bool(((indices >= 0) & (indices < ends[:, None])).all())
        ordered = indices.sort(1).values
        assert not bool((ordered[:, 1:] == ordered[:, :-1]).any())
        # All keys are identical, so every selected score equals the row maximum.
        selected_k = k[indices].float()
        selected_scores = (q.float().sum(-1) * weights.float()).sum(-1)[:, None]
        selected_scores = selected_scores * selected_k[:, :, 0] * scales[indices]
        oracle = 128 * weights.float().sum(1) * scales[0]
        torch.testing.assert_close(selected_scores, oracle[:, None].expand(rows, 512))
        assert op.error.item() == op.repair_error.item() == 0

    initial = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    check_valid(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op.run(q, weights, k, k_scale=scales)
    weights[0, 0] = 0
    graph.replay()
    torch.cuda.synchronize()
    if named:
        assert op.repair_error.item() == 16
        assert torch.all(result == -1)
    else:
        check_valid(result)
    weights.fill_(128**-0.5)
    op.plan(qo, kv)
    scales.fill_(2)
    graph.replay()
    torch.cuda.synchronize()
    if named:
        assert op.repair_error.item() == 16
        assert torch.all(result == -1)
    else:
        check_valid(result)


@pytest.mark.parametrize(
    "ratio,encoding,score_dtype",
    [
        (1, "fp8", torch.float32),
        (4, "fp8", torch.bfloat16),
        (4, "fp8", torch.float32),
        (4, "mxfp4", torch.float16),
        (1, "mxfp4", torch.bfloat16),
        (4, "mxfp4", torch.float32),
    ],
)
def test_selective_partial_storage_updates_and_short_rows(ratio, encoding, score_dtype):
    _blackwell()
    torch.manual_seed(19)
    rows, keys, heads = 64, 600, 64
    weights = torch.randn((rows, heads), device="cuda")
    if encoding == "fp8":
        q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
        scales = torch.ones(keys, device="cuda")
        q_scale = None
    else:
        q = torch.randint(0, 256, (rows, heads, 64), device="cuda", dtype=torch.uint8)
        k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8)
        scales = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
    if encoding == "mxfp4":
        k = torch.cat((k, torch.zeros((168, 64), device="cuda", dtype=k.dtype)))
        scales = torch.cat(
            (scales, torch.full((168, 4), 127, device="cuda", dtype=scales.dtype))
        )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        qkv_dtype=encoding,
        logits_dtype=score_dtype,
        compression_ratio=ratio,
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv)
    op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv)
        result = op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    for step in range(3):
        if step == 1:
            if encoding == "fp8":
                k.copy_(torch.randn(k.shape, device="cuda").to(k.dtype))
            else:
                k.bitwise_xor_(0x88)
        raw_context = keys * ratio if step < 2 else 128
        kv[1] = raw_context
        graph.replay()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        qf = q.float() if encoding == "fp8" else _decode_fp4(q)
        kf = k[:keys].float() if encoding == "fp8" else _decode_fp4(k[:keys])
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            scores = torch.einsum("rhd,kd->rhk", qf, kf).relu()
            scores = (scores * weights[:, :, None]).sum(1).to(score_dtype).float()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        ends = (raw_context - rows + torch.arange(1, rows + 1, device="cuda")) // ratio
        scores.masked_fill_(
            torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
        )
        valid = torch.arange(512, device="cuda")[None, :] < ends.clamp(max=512)[:, None]
        assert torch.equal(result >= 0, valid)
        assert torch.all(torch.where(valid, result < ends[:, None], result == -1))
        selected = scores.gather(1, result.clamp_min(0).long()).masked_fill(
            ~valid, -torch.inf
        )
        torch.testing.assert_close(
            selected.sort(1, descending=True).values,
            scores.topk(512, dim=1).values,
            rtol=1e-4,
            atol=1e-3,
        )
        ordered = result.sort(1).values
        assert not torch.any(
            (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, :-1] >= 0)
        )


@pytest.mark.parametrize(
    ("backend", "logits_dtype"),
    [
        ("cutedsl", torch.float16),
        ("cutedsl", torch.bfloat16),
        ("cutedsl", torch.float32),
        ("primsts", torch.float32),
    ],
)
@pytest.mark.parametrize("math_mode", ["relu_strict", "relu_fast"])
def test_selective_nan_scores_rank_as_negative_infinity(
    backend, logits_dtype, math_mode
):
    _blackwell()
    torch.manual_seed(17)
    rows, keys, heads = 64, 8192, 64
    q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
    k[0, 0] = float("nan")
    q[0, 0, 0] = float("nan")
    weights = torch.ones((rows, heads), device="cuda")
    scales = torch.ones(keys, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        backend=backend,
        logits_dtype=logits_dtype,
        math_mode=math_mode,
        num_heads=heads,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv)
    result = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert op.error.item() == 0 and op.repair_error.item() == 0
    assert torch.all(result >= 0)
    assert torch.all(result < keys)
    assert not torch.any(result[1:] == 0)
    ordered = result.sort(1).values
    assert not torch.any(ordered[:, 1:] == ordered[:, :-1])


@pytest.mark.parametrize("value", [0.0, 1.0, -1.0, -float("inf"), float("nan")])
@pytest.mark.parametrize("warp", [False, True])
def test_selective_sample_proposal_constant_range_with_padding(value, warp):
    _blackwell()
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.proposal_parallel import (
        propose_cached,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.proposal_warp import (
        propose_warp,
    )
    from flashinfer.experimental.attn_scores._topk_runtime import (
        _compile_for_device,
        _current_stream,
    )

    class Proposal:
        def __init__(self, warp):
            self.warp = warp

        @cute.jit
        def __call__(
            self,
            scores: cute.Tensor,
            thresholds: cute.Tensor,
            info: cute.Tensor,
            stream: cuda.CUstream,
        ):
            self.kernel(scores, thresholds, info).launch(
                grid=(1, 1, 1), block=(32 if self.warp else 128, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(
            self, scores: cute.Tensor, thresholds: cute.Tensor, info: cute.Tensor
        ):
            allocator = cutlass.memory.SmemAllocator()
            hist = allocator.allocate_tensor(
                cutlass.Int32, cute.make_layout(264), byte_alignment=16
            )
            scalars = allocator.allocate_tensor(
                cutlass.Int32, cute.make_layout(2), byte_alignment=16
            )
            tid = cute.arch.thread_idx()[0]
            if cutlass.const_expr(self.warp):
                propose_warp(
                    cutlass.Int32(0),
                    tid,
                    scores,
                    hist,
                    thresholds,
                    cutlass.Int32(512),
                    cutlass.Int32(64),
                    cutlass.Int32(1),
                    info,
                )
            else:
                propose_cached(
                    cutlass.Int32(0),
                    tid,
                    scores,
                    hist,
                    scalars,
                    thresholds,
                    cutlass.Int32(512),
                    cutlass.Int32(64),
                    4,
                    0,
                    cutlass.Int32(1),
                    info,
                )

    scores = torch.full((1, 512), -torch.inf, device="cuda")
    scores[:, :128] = value
    thresholds = torch.empty(1, device="cuda")
    info = torch.empty((1, 288), device="cuda")
    tensors = tuple(from_dlpack(x, assumed_align=4) for x in (scores, thresholds, info))
    stream = _current_stream(scores.device)
    compiled = _compile_for_device(scores.device, Proposal(warp), *tensors, stream)
    compiled(*tensors, stream)
    torch.cuda.synchronize()
    assert thresholds.item() == (-float("inf") if math.isnan(value) else value)


@pytest.mark.parametrize("encoding", ["fp8", "mxfp4"])
@pytest.mark.parametrize("top_k", [512, 1024])
@pytest.mark.parametrize("preset", [False, True], ids=["generic", "preset"])
def test_selective_persistent_capacity_padding_exact_keys(encoding, top_k, preset):
    _check_selective_capacity_padding(encoding, top_k, preset)


def test_selective_h32_persistent_capacity_padding_exact_keys():
    _check_selective_capacity_padding(
        "fp8", 512, False, heads=32, ratio=1, rows=2372, capacity=2376
    )


@pytest.mark.parametrize(
    "heads,top_k,keys,rows,ratio,logits_dtype",
    [
        (4, 512, 4096, 4096, 4, torch.float16),
        (32, 512, 24576, 4096, 4, torch.float16),
        (32, 2048, 4096, 2048, 1, torch.float32),
    ],
)
def test_selective_fp8_filter_variants_retire_capacity_padding(
    heads, top_k, keys, rows, ratio, logits_dtype
):
    # Exercise packed H4, mid-context H32 and full-tile H32 filters. Empty
    # capacity tiles precede live tiles in the persistent reverse traversal.
    _check_selective_capacity_padding(
        "fp8",
        top_k,
        False,
        heads=heads,
        ratio=ratio,
        rows=rows,
        capacity=8192,
        keys=keys,
        logits_dtype=logits_dtype,
    )


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "heads,top_k,keys,rows,ratio",
    [
        (4, 512, 4096, 4096, 4),
        (32, 2048, 4096, 2048, 1),
        (32, 512, 4096, 4096, 4),
        (32, 512, 32768, 4096, 4),
    ],
)
def test_selective_fp4_filter_variants_retire_capacity_padding(
    heads, top_k, keys, rows, ratio, logits_dtype
):
    _check_selective_capacity_padding(
        "mxfp4",
        top_k,
        False,
        heads=heads,
        ratio=ratio,
        rows=rows,
        capacity=8192,
        keys=keys,
        logits_dtype=logits_dtype,
    )


def _check_selective_capacity_padding(
    encoding,
    top_k,
    preset,
    *,
    heads=64,
    ratio=4,
    rows=4096,
    capacity=8192,
    keys=4096,
    logits_dtype=torch.float32,
):
    _blackwell()
    positions = torch.arange(keys, device="cuda", dtype=torch.int64)
    rotations = torch.arange(rows, device="cuda", dtype=torch.int64) % 3
    # Twelve independent key bits give unique scores. Rotate the query weights
    # across persistent iterations so stale scores cannot preserve key order.
    bits = torch.zeros((keys, 128), device="cuda", dtype=torch.float32)
    query = torch.zeros((rows, 128), device="cuda", dtype=torch.float32)
    for block in range(4):
        for bit in range(3):
            bits[:, block * 32 + bit] = (positions >> (block * 3 + bit)) & 1
            query[:, block * 32 + bit] = torch.exp2(
                (3 * ((block + rotations) % 4) + bit - 3).float()
            )
    if encoding == "fp8":
        q = query[:, None].expand(-1, heads, -1).contiguous().to(torch.float8_e4m3fn)
        k = bits.to(torch.float8_e4m3fn)
        scales, q_scale = torch.ones(keys, device="cuda"), None
        reference_q = query
    else:
        query_nibbles = torch.zeros((rows, 128), device="cuda", dtype=torch.uint8)
        query_scales = torch.empty((rows, 4), device="cuda", dtype=torch.uint8)
        for block in range(4):
            query_nibbles[:, block * 32 : block * 32 + 3] = torch.tensor(
                [2, 4, 6], device="cuda", dtype=torch.uint8
            )
            query_scales[:, block] = 127 + 3 * ((block + rotations) % 4)
        packed_q = query_nibbles[:, 0::2] | (query_nibbles[:, 1::2] << 4)
        q = packed_q[:, None].expand(-1, heads, -1).contiguous()
        key_nibbles = bits.to(torch.uint8) * 2
        k = key_nibbles[:, 0::2] | (key_nibbles[:, 1::2] << 4)
        scales = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        q_scale = (
            query_scales[:, None]
            .expand(-1, heads, -1)
            .contiguous()
            .view(torch.int32)
            .squeeze(-1)
        )
        reference_q = query * 8
    weight = 128**-0.5 if (heads, top_k, ratio) == (4, 512, 4) else 1 / heads
    weights = torch.full((rows, heads), weight, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32)
    model = ("DS-V4-Flash" if top_k == 512 else "DS-V4-Pro") if preset else None
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        qkv_dtype=encoding,
        logits_dtype=logits_dtype,
        model_config=model,
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        max_context_length=keys * ratio,
        max_chunk_size=capacity,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv, num_query_rows=rows)
    # Nonzero padding must still publish no candidates. The empty range is at
    # the physical KV end, so a consumed dummy also exercises scale bounds.
    buffers = op.input_buffers()
    buffers["q"][rows:].fill_(1)
    buffers["weights"][rows:].fill_(1 / heads)
    if encoding == "mxfp4":
        buffers["q_scale"][rows:].fill_(0x7F7F7F7F)
    op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = op.run(q, weights, k, k_scale=scales, q_scale=q_scale)
    graph.replay()
    torch.cuda.synchronize()
    engine = op._capacity_plan._engine
    assert bool((engine.output[rows:] == -1).all())
    assert bool((engine.counts[rows:] == 0).all())
    assert bool((op._capacity_plan._selected[rows:] == -1).all())
    ends = (keys * ratio - rows + torch.arange(1, rows + 1, device="cuda")) // ratio
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # Every head has identical Q and a common weight, so the independent
        # FP32 reference is the one-head dot product times heads * weight.
        for first in range(0, rows, 32):
            stop = min(first + 32, rows)
            scores = (reference_q[first:stop] @ bits.T) * (heads * weight)
            scores.masked_fill_(positions[None] >= ends[first:stop, None], -torch.inf)
            indices = selected[first:stop].long()
            assert bool(((indices >= 0) & (indices < ends[first:stop, None])).all())
            ordered = indices.sort(1).values
            assert bool((ordered[:, 1:] != ordered[:, :-1]).all())
            # Ranking precision and repeated key patterns can introduce ties.
            scores = scores.to(logits_dtype)
            expected = scores.topk(top_k, dim=1).values.sort(1).values
            actual = scores.gather(1, indices).sort(1).values
            assert torch.equal(actual, expected), (encoding, top_k, preset, first)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    assert op.error.item() == 0 and op.repair_error.item() == 0


@pytest.mark.parametrize(
    "encoding,math_mode,logits_dtype,weights_dtype,heads,top_k",
    [
        ("mxfp8", "relu_strict", torch.float32, torch.float32, 64, 512),
        ("mxfp8", "relu_strict", torch.bfloat16, torch.bfloat16, 64, 512),
        ("fp8", "relu_strict", torch.float16, torch.bfloat16, 64, 512),
        ("fp8", "native_bf16", torch.bfloat16, torch.bfloat16, 64, 512),
        ("fp8", "native_fp16", torch.float16, torch.bfloat16, 64, 512),
        ("mxfp8", "native_fp16", torch.float16, torch.bfloat16, 4, 1024),
        ("mxfp8", "native_bf16", torch.bfloat16, torch.bfloat16, 32, 2048),
        # Short rows take the exhaustive short-domain path for MXFP8 too.
        ("mxfp8", "relu_strict", torch.float32, torch.float32, 32, 2048),
        ("mxfp4", "native_fp16", torch.float16, torch.bfloat16, 4, 1024),
        ("mxfp4", "native_bf16", torch.bfloat16, torch.bfloat16, 32, 2048),
        ("fp8", "relu_strict", torch.float32, torch.bfloat16, 4, 1024),
    ],
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_cutedsl_precision_modes_against_oracle(
    encoding,
    math_mode,
    logits_dtype,
    weights_dtype,
    heads,
    top_k,
    deterministic,
):
    _check_cutedsl_precision_case(
        encoding, math_mode, logits_dtype, weights_dtype, heads, top_k, 1, deterministic
    )


def _check_cutedsl_precision_case(
    encoding,
    math_mode,
    logits_dtype,
    weights_dtype,
    heads,
    top_k,
    ratio,
    deterministic,
    *,
    rows=64,
):
    """Exactly representable operands expose block scaling and lowp accumulation."""
    _blackwell()
    keys = 4096
    torch.manual_seed(613)
    q = torch.zeros((rows, heads, 128), device="cuda", dtype=torch.float32)
    q[:, :, 0] = 1
    if encoding == "mxfp8":
        q[:, :, (32, 64, 96)] = 1
    q = q.to(torch.float8_e4m3fn)
    k_float = torch.zeros((keys, 128), device="cuda", dtype=torch.float32)
    k_float[:, 0] = (torch.arange(keys, device="cuda") % 16 + 1) / 16
    if encoding == "mxfp8":
        k_float[:, (32, 64, 96)] = k_float[:, 0:1]
    k = k_float.to(torch.float8_e4m3fn)
    key_values = k[:, 0].float()
    if encoding == "mxfp4":
        q = torch.zeros((rows, heads, 64), device="cuda", dtype=torch.uint8)
        q[:, :, (0, 16, 32, 48)] = 2  # E2M1 value 1.0 in each scale block.
        k = torch.zeros((keys, 64), device="cuda", dtype=torch.uint8)
        codes = (torch.arange(keys, device="cuda") % 6 + 1).to(torch.uint8)
        k[:, (0, 16, 32, 48)] = codes[:, None]
        values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4], device="cuda")
        key_values = values[codes.long()]
    if math_mode == "relu_strict" and weights_dtype == torch.bfloat16:
        storage = torch.empty(
            (rows, 8 if heads == 4 else heads + 8), device="cuda", dtype=weights_dtype
        )
        weights = storage[:, :heads]
        weights.copy_(torch.randint(1, 9, (rows, heads), device="cuda").float() / 8)
    else:
        weights = torch.ones((rows, heads), device="cuda", dtype=weights_dtype)
    q_factor = torch.ones(rows, device="cuda")
    if encoding in ("mxfp8", "mxfp4"):
        scale_bytes = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        scale_bytes[::2, :] = 128
        q_exponents = torch.randint(126, 129, (rows,), device="cuda", dtype=torch.uint8)
        q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
        q_scale[:, :, :] = q_exponents[:, None, None]
        q_factor = torch.exp2(q_exponents.float() - 127)
        q_scale = q_scale.contiguous().view(torch.int32).squeeze(-1)
        k_scale = scale_bytes
        scales = torch.exp2(scale_bytes[:, 0].float() - 127)
    else:
        k_scale = torch.ones(keys, device="cuda")
        q_scale = None
        scales = k_scale
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys * ratio], dtype=torch.int32, device="cuda")
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys * ratio,
        compression_ratio=ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        qkv_dtype=encoding,
        math_mode=math_mode,
        logits_dtype=logits_dtype,
        weights_dtype=weights_dtype,
        deterministic=deterministic,
    )
    op.plan(qo, kv)
    eager = op.run(q, weights, k, k_scale=k_scale, q_scale=q_scale).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)

    def check(indices):
        row_factor = weights.float().sum(1) * q_factor
        if encoding in ("mxfp4", "mxfp8"):
            row_factor = row_factor * 4
        scores = row_factor[:, None] * (key_values * scales)[None, :]
        expected = scores.to(logits_dtype).float()
        ends = (keys * ratio - rows + torch.arange(1, rows + 1, device="cuda")) // ratio
        expected.masked_fill_(
            torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
        )
        idx = indices.long()
        assert bool(((idx >= 0) & (idx < ends[:, None])).all())
        ordered = idx.sort(1).values
        if deterministic:
            winners = expected.argsort(dim=1, descending=True, stable=True)[:, :top_k]
            assert torch.equal(ordered, winners.sort(dim=1).values)
        assert not bool((ordered[:, 1:] == ordered[:, :-1]).any())
        actual = expected.gather(1, idx).sort(1, descending=True).values
        torch.testing.assert_close(
            actual, expected.topk(top_k, dim=1).values, rtol=0, atol=0
        )
        assert op.error.item() == op.repair_error.item() == 0

    check(eager)
    graph.replay()
    torch.cuda.synchronize()
    check(replay)
    return op


@pytest.mark.parametrize(
    "heads,mode,weights_dtype",
    [
        (32, "native_bf16", torch.bfloat16),
        (32, "native_fp16", torch.bfloat16),
        (64, "relu_strict", torch.bfloat16),
        (64, "native_bf16", torch.float32),
        (64, "native_fp16", torch.float32),
    ],
)
def test_mxfp8_shared_query_filter(heads, mode, weights_dtype):
    _blackwell()
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("shared block-scaled filtering requires SM100")
    rows = 8 * (
        (
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            + 1
        )
        // 2
    )
    op = _check_cutedsl_precision_case(
        "mxfp8", mode, torch.float32, weights_dtype, heads, 512, 4, False, rows=rows
    )
    assert op._capacity_plan._engine.shared_kv_queries


@pytest.mark.parametrize("keys", [2048, 8192])
def test_strict_fp8_bf16_subnormal_weight_order(keys):
    _blackwell()
    rows, heads, k = 64, 32, 512
    q = torch.zeros((rows, heads, 128), device="cuda")
    q[:, 0, 0] = q[:, 1, 1] = 128
    q = q.to(torch.float8_e4m3fn)
    key = torch.zeros((keys, 128), device="cuda")
    key[::2, 0], key[1::2, 1] = 3, 1
    key = key.to(q.dtype)
    bits = torch.zeros((rows, heads), device="cuda", dtype=torch.int16)
    bits[:, 0], bits[:, 1] = 1, 2
    weights = bits.view(torch.bfloat16)
    scales = torch.ones(keys, device="cuda")
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        device="cuda",
        max_chunk_size=rows,
        max_batch_size=1,
        max_context_length=keys * 4,
        num_heads=heads,
        top_k=k,
        compression_ratio=4,
        weights_dtype=weights.dtype,
        math_mode="relu_strict",
    )
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys * 4], device="cuda", dtype=torch.int32),
    )
    op.run(q, weights, key, k_scale=scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = op.run(q, weights, key, k_scale=scales)
    for first_weight, parity in ((1, 0), (0, 1)):
        bits[:, 0] = first_weight
        graph.replay()
        ends = (keys * 4 - rows + torch.arange(1, rows + 1, device="cuda")) // 4
        assert (
            (indices >= 0) & (indices < ends[:, None]) & (indices % 2 == parity)
        ).all()
        ordered = indices.sort(dim=1).values
        assert (ordered[:, 1:] != ordered[:, :-1]).all()
        assert op.error.item() == op.repair_error.item() == 0


@pytest.mark.parametrize("logits_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_shared_fp8_filter_against_oracle(logits_dtype):
    """Check the H64 native FP16 filter and its logits-dependent dispatch."""
    _blackwell()
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("shared-KV query tiles require SM100")
    rows = (
        4
        * torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    )
    keys, heads, top_k = 65536, 64, 512
    torch.manual_seed(622)
    q = torch.zeros((rows, heads, 128), device="cuda")
    q[:, :, 0] = torch.randint(8, 13, (rows, heads), device="cuda") / 8
    q = q.to(torch.float8_e4m3fn)
    k = torch.zeros((keys, 128), device="cuda")
    k[:top_k, 0] = torch.randint(8, 13, (top_k,), device="cuda") / 8
    k = k.to(torch.float8_e4m3fn)
    weights = torch.ones((rows, heads), device="cuda")
    scale = torch.ones(keys, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    options = dict(
        backend="cutedsl",
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        math_mode="native_fp16",
        logits_dtype=logits_dtype,
    )

    def build():
        op = FP8MQATopKWrapper(**options)
        op.plan(qo, kv)
        output = op.run(q, weights, k, k_scale=scale).clone()
        ordered = output.long().sort(1).values
        expected = torch.arange(top_k, device="cuda").expand(rows, -1)
        assert torch.equal(ordered, expected)
        assert op.error.item() == op.repair_error.item() == 0
        return op

    shared = build()
    assert shared._capacity_plan._engine.shared_fp8_queries == (
        logits_dtype == torch.float16
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = shared.run(q, weights, k, k_scale=scale)
    graph.replay()
    torch.cuda.synchronize()
    reference = q.float()[:, :, 0].sum(1)[:, None] * k.float()[:, 0][None, :]
    selected_scores = reference.gather(1, replay.long()).sort(1).values
    expected_scores = reference.topk(top_k, dim=1).values.sort(1).values
    torch.testing.assert_close(selected_scores, expected_scores, rtol=0, atol=0)


@pytest.mark.parametrize(
    "math_mode,dtype", [("native_bf16", torch.bfloat16), ("native_fp16", torch.float16)]
)
def test_native_head_accumulation_matches_rounded_fma_oracle(math_mode, dtype):
    """Exercise rounding at every low-precision FMA and at the final tree."""
    _blackwell()
    torch.manual_seed(79)
    rows, heads, keys, top_k = 64, 64, 1024, 512
    q = (torch.randn((rows, heads, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    k = (torch.randn((keys, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    weights = (torch.randn((rows, heads), device="cuda") * 0.2).to(torch.bfloat16)
    scale = torch.where(torch.arange(keys, device="cuda") % 2 == 0, 0.5, 1.0)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        math_mode=math_mode,
        logits_dtype=dtype,
        weights_dtype=torch.bfloat16,
    )
    op.plan(qo, kv)
    eager = op.run(q, weights, k, k_scale=scale).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op.run(q, weights, k, k_scale=scale)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dots = torch.einsum("rhd,kd->rhk", q.float(), k.float()).relu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    fp32_scores = (dots * weights.float()[:, :, None]).sum(1) * scale
    factor = 512 if math_mode == "native_fp16" else 1
    dots = (dots / factor).to(dtype).double()
    rounded_weights = (weights.float() * factor).to(dtype).double()
    chains = [
        torch.zeros((rows, keys), device="cuda", dtype=torch.float64) for _ in range(4)
    ]
    for h in range(heads):
        i = h % 4
        chains[i] = (
            (dots[:, h, :] * rounded_weights[:, h, None] + chains[i]).to(dtype).double()
        )
    left = (chains[0] + chains[2]).to(dtype).double()
    right = (chains[1] + chains[3]).to(dtype).double()
    scores = (left + right).to(dtype).float() * scale
    scores = scores.to(dtype).float()
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    scores.masked_fill_(
        torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
    )
    fp32_scores.masked_fill_(
        torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
    )
    native_set = scores.topk(top_k, dim=1).indices.sort(1).values
    fp32_set = fp32_scores.topk(top_k, dim=1).indices.sort(1).values
    assert bool((native_set != fp32_set).any()), "fixture must distinguish native math"

    def check(indices):
        idx = indices.long()
        assert bool(((idx >= 0) & (idx < ends[:, None])).all())
        ordered = idx.sort(1).values
        assert not bool((ordered[:, 1:] == ordered[:, :-1]).any())
        actual = scores.gather(1, idx)
        kth = scores.topk(top_k, dim=1).values[:, -1:]
        # The reference does not model the MMA dot-product accumulation order.
        tolerance = 2e-3 + kth.abs() * 2e-3
        assert bool((actual >= kth - tolerance).all())
        assert op.error.item() == op.repair_error.item() == 0

    check(eager)
    graph.replay()
    torch.cuda.synchronize()
    check(replay)


def test_module_retirement_is_deferred_during_caller_capture(monkeypatch):
    """GC of a cyclic wrapper cannot unload its CUDA library during capture."""
    import gc
    import weakref
    from cutlass.cutlass_dsl.cuda_jit_executor import CudaDialectJitModule
    from flashinfer.experimental.attn_scores import _topk_capacity as selective_capacity

    _blackwell()
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    calls = []
    original = CudaDialectJitModule.unload

    def observe(module):
        if module.cuda_library:
            calls.append((id(module), torch.cuda.is_current_stream_capturing()))
        return original(module)

    monkeypatch.setattr(CudaDialectJitModule, "unload", observe)
    try:
        rows, heads, keys = 64, 64, 1024
        q = torch.ones((rows, heads, 128), device="cuda", dtype=torch.float8_e4m3fn)
        k = torch.ones((keys, 128), device="cuda", dtype=torch.float8_e4m3fn)
        weights = torch.ones((rows, heads), device="cuda")
        scale = torch.ones(keys, device="cuda")
        qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
        kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)

        def build():
            op = FP8MQATopKWrapper(
                strategy="selective",
                backend="cutedsl",
                num_heads=heads,
                max_context_length=keys,
                max_chunk_size=rows,
                max_batch_size=1,
                device="cuda",
            )
            op.plan(qo, kv)
            selected = op.run(q, weights, k, k_scale=scale)
            ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
            ids = selected.long()
            assert bool(((ids >= 0) & (ids < ends[:, None])).all())
            ordered = ids.sort(1).values
            assert not bool((ordered[:, 1:] == ordered[:, :-1]).any())
            selected_scores = k[ids, 0].float() * weights.sum(1)[:, None] * 128
            torch.testing.assert_close(
                selected_scores, torch.full_like(selected_scores, 8192)
            )
            assert op.error.item() == op.repair_error.item() == 0
            return op

        op, successor = build(), build()
        compiled = op._capacity_plan._state._compiled
        module_id, module_ref = (
            id(compiled.jit_module),
            weakref.ref(compiled.jit_module),
        )
        owner_ref = weakref.ref(op)
        gc.collect()  # Collect unrelated predecessors while the owner remains live.
        cycle = [op]
        cycle.append(cycle)
        del op, compiled
        sentinel = torch.zeros(1, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            del cycle
            gc.collect()
            sentinel.fill_(1)
        assert owner_ref() is None
        assert module_id in {
            id(module) for module in selective_capacity._deferred_metadata_modules
        }
        assert not any(mid == module_id for mid, _ in calls)
        graph.replay()
        torch.cuda.synchronize()
        assert sentinel.item() == 1
        # A normal eager boundary drains deferred modules without changing scores.
        successor.plan(qo, kv)
        output = successor.run(q, weights, k, k_scale=scale)
        ids = output.long()
        assert bool(
            (
                (ids >= 0)
                & (
                    ids
                    < keys - rows + torch.arange(1, rows + 1, device="cuda")[:, None]
                )
            ).all()
        )
        assert not bool((ids.sort(1).values[:, 1:] == ids.sort(1).values[:, :-1]).any())
        selected_scores = k[ids, 0].float() * weights.sum(1)[:, None] * 128
        torch.testing.assert_close(
            selected_scores, torch.full_like(selected_scores, 8192)
        )
        assert (module_id, False) in calls
        assert module_ref() is None or module_ref().is_unloaded()
        assert not any(capturing for _, capturing in calls)
    finally:
        if enabled:
            gc.enable()


def test_cross_thread_gc_defers_unload_until_plan(monkeypatch):
    """Another thread may collect a wrapper while the caller captures."""
    import gc
    import threading
    import weakref
    from cutlass.cutlass_dsl.cuda_jit_executor import CudaDialectJitModule
    from flashinfer.experimental.attn_scores._topk_capacity import (
        _drain_deferred_metadata_modules,
    )

    _blackwell()
    rows, heads, keys = 64, 64, 1024
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    options = dict(
        strategy="selective",
        num_heads=heads,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    owner = FP8MQATopKWrapper(**options)
    successor = FP8MQATopKWrapper(**options)
    owner.plan(qo, kv)
    successor.plan(qo, kv)
    q = torch.ones((rows, heads, 128), dtype=torch.float8_e4m3fn, device="cuda")
    k = torch.ones((keys, 128), dtype=torch.float8_e4m3fn, device="cuda")
    weights = torch.ones((rows, heads), device="cuda")
    scale = torch.ones(keys, device="cuda")
    result = owner.run(q, weights, k, k_scale=scale)
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    assert bool(((result >= 0) & (result < ends[:, None])).all())
    assert not bool(
        (result.sort(1).values[:, 1:] == result.sort(1).values[:, :-1]).any()
    )
    selected_scores = k[result.long(), 0].float() * weights.sum(1)[:, None] * 128
    torch.testing.assert_close(selected_scores, torch.full_like(selected_scores, 8192))
    torch.cuda.synchronize()
    module = owner._capacity_plan._state._compiled.jit_module
    module_id = id(module)
    owner_ref = weakref.ref(owner)
    original = CudaDialectJitModule.unload
    calls = []

    def observe(module):
        if id(module) == module_id and module.cuda_library:
            calls.append(torch.cuda.is_current_stream_capturing())
        return original(module)

    monkeypatch.setattr(CudaDialectJitModule, "unload", observe)
    gc.collect()
    _drain_deferred_metadata_modules()
    enabled = gc.isenabled()
    gc.disable()
    cycle = [owner]
    cycle.append(cycle)
    holder = [cycle]
    del owner, cycle, module
    ready, start, done = threading.Event(), threading.Event(), threading.Event()

    def worker():
        torch.cuda.set_device(0)
        ready.set()
        start.wait()
        try:
            holder.clear()
            gc.collect()
        finally:
            done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    assert ready.wait(30)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    sentinel = torch.zeros(1, device="cuda")
    try:
        with torch.cuda.stream(stream):
            graph.capture_begin()
            start.set()
            assert done.wait(30)
            assert owner_ref() is None
            assert calls == []
            sentinel.fill_(1)
            graph.capture_end()
        successor.plan(qo, kv)
        assert calls == [False]
        graph.replay()
        torch.cuda.synchronize()
        assert sentinel.item() == 1
    finally:
        start.set()
        thread.join(timeout=30)
        if enabled:
            gc.enable()


def test_shared_mxfp4_filter_graph_matches_oracle():
    """Exercise the shared-KV route with independent eager and replay checks."""
    _blackwell()
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("shared-KV query tiles require SM100")
    rows = (
        4
        * torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    )
    heads, keys, top_k = 64, 65536, 512
    torch.manual_seed(623)
    q = torch.zeros((rows, heads, 64), device="cuda", dtype=torch.uint8)
    q[:, :, 0] = 2
    k = torch.zeros((keys, 64), device="cuda", dtype=torch.uint8)
    codes = torch.randint(2, 5, (top_k,), device="cuda", dtype=torch.uint8)
    k[:top_k, 0] = codes
    q_scale = torch.full((rows, heads, 4), 127, device="cuda", dtype=torch.uint8)
    q_scale = q_scale.view(torch.int32).squeeze(-1)
    k_scale = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
    weights = torch.ones((rows, heads), device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * 4], device="cuda", dtype=torch.int32)
    op = FP8MQATopKWrapper(
        num_heads=heads,
        top_k=top_k,
        compression_ratio=4,
        qkv_dtype="mxfp4",
        logits_dtype=torch.float16,
        math_mode="native_fp16",
        model_config="DS-V4-Flash",
        max_context_length=keys * 4,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(qo, kv)
    eager = op.run(q, weights, k, k_scale=k_scale, q_scale=q_scale).clone()
    assert op._capacity_plan._engine.shared_kv_queries
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    graph.replay()
    torch.cuda.synchronize()
    values = torch.tensor([0, 0.5, 1, 1.5, 2], device="cuda")
    reference = values[k[:, 0].long()] * heads
    for result in (eager, replay):
        ids = result.long()
        assert bool(((ids >= 0) & (ids < keys)).all())
        ordered = ids.sort(1).values
        assert not bool((ordered[:, 1:] == ordered[:, :-1]).any())
        actual = reference[ids].sort(1).values
        expected = reference.topk(top_k).values.sort().values.expand(rows, -1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert op.error.item() == op.repair_error.item() == 0


def test_selective_strict_and_fast_instances_alternate_against_oracle():
    _blackwell()
    torch.manual_seed(642)
    rows, heads, keys, top_k = 64, 64, 1024, 512
    q = (torch.randn((rows, heads, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    k = (torch.randn((keys, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    weights = torch.rand((rows, heads), device="cuda")
    scales = torch.ones(keys, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    options = dict(
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    wrappers = [
        FP8MQATopKWrapper(math_mode=mode, **options)
        for mode in ("relu_strict", "relu_fast")
    ]
    for op in wrappers:
        op.plan(qo, kv)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        scores = (
            torch.einsum("rhd,kd->rhk", q.float(), k.float()).relu()
            * weights[:, :, None]
        ).sum(1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    scores.masked_fill_(
        torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
    )
    for index in (0, 1, 0, 1):
        result = wrappers[index].run(q, weights, k, k_scale=scales).long()
        assert bool(((result >= 0) & (result < ends[:, None])).all())
        ordered = result.sort(1).values
        assert not bool((ordered[:, 1:] == ordered[:, :-1]).any())
        actual = scores.gather(1, result).sort(1, descending=True).values
        torch.testing.assert_close(
            actual, scores.topk(top_k, dim=1).values, atol=1e-3, rtol=1e-4
        )


@_requires_selective_sm100
def test_continuous_all_partial_request_tails_against_oracle():
    torch.manual_seed(641)
    lengths = list(range(1, 16))
    heads, keys_per_request = 64, 640
    rows = 16
    q = (torch.randn((rows, heads, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), device="cuda")
    requests = 1
    keys = (torch.randn((requests * keys_per_request, 128), device="cuda") * 0.1).to(
        torch.float8_e4m3fn
    )
    scales = torch.rand((requests * keys_per_request,), device="cuda") + 0.5
    op = FP8MQATopKWrapper(
        strategy="selective",
        num_heads=heads,
        top_k=512,
        max_context_length=keys_per_request,
        max_chunk_size=rows,
        max_batch_size=requests,
        device="cuda",
    )

    def run(length_group, q_live, weights_live):
        qp = [0]
        kp = [0]
        for length in length_group:
            qp.append(qp[-1] + length)
            kp.append(kp[-1] + keys_per_request)
        qo = torch.tensor(qp, device="cuda", dtype=torch.int32)
        kv = torch.tensor(kp, device="cuda", dtype=torch.int32)
        op.plan(qo, kv, num_query_rows=q_live.shape[0])
        selected = op.run(q_live, weights_live, keys, k_scale=scales)
        reference = _rows(
            q_live,
            weights_live,
            keys,
            scales,
            length_group,
            [keys_per_request] * len(length_group),
            1,
        )
        _check_selection(selected, reference, 512)
        return qo, kv, reference

    for length in lengths:
        q_live, w_live = q[:length], weights[:length]
        qo, kv, reference = run([length], q_live, w_live)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv, num_query_rows=q_live.shape[0])
        result = op.run(q_live, w_live, keys, k_scale=scales)
    graph.replay()
    _check_selection(result, reference, 512)


def test_continuous_full_rejected_before_initialization():
    with pytest.raises(ValueError, match="selective only"):
        FP8MQATopKWrapper(
            strategy="full",
            num_heads=64,
            max_context_length=1024,
            max_chunk_size=4,
            max_batch_size=1,
            device="cuda",
        )


@_requires_selective_sm100
@pytest.mark.parametrize(
    "encoding,expected",
    [("fp8", "relu_fast"), ("mxfp4", "relu_fast"), ("mxfp8", "relu_strict")],
)
@pytest.mark.parametrize("explicit_none", [False, True])
def test_continuous_selective_default_math_mode(encoding, expected, explicit_none):
    options = {"math_mode": None} if explicit_none else {}
    wrapper = FP8MQATopKWrapper(
        num_heads=64,
        qkv_dtype=encoding,
        max_context_length=1024,
        max_chunk_size=4,
        max_batch_size=1,
        device="cuda",
        **options,
    )
    assert wrapper.math_mode == expected


def test_continuous_selective_acc_dtype():
    """The wrapper validates acc_dtype with the resolved math mode and reports it."""
    _blackwell()
    options = dict(
        num_heads=64,
        top_k=2048,
        max_context_length=1024,
        max_chunk_size=4,
        max_batch_size=1,
        device="cuda",
        logits_dtype=torch.float16,
    )
    assert FP8MQATopKWrapper(**options).acc_dtype == torch.float32
    wrapper = FP8MQATopKWrapper(
        **options, math_mode="native_fp16", acc_dtype=torch.float16
    )
    # The requested type: the H64 filter of a K buffer this small accumulates in FP32.
    assert wrapper.acc_dtype == torch.float16
    with pytest.raises(ValueError, match="acc_dtype=torch.float16 requires"):
        FP8MQATopKWrapper(**options, acc_dtype=torch.float16)  # default math mode


@pytest.mark.parametrize(
    "key_rows,valid", [(1024 * 1024, True), (1024 * 1024 + 1, False)]
)
def test_selective_key_capacity_boundary(key_rows, valid):
    _blackwell()
    options = dict(
        num_heads=64,
        max_context_length=1024,
        max_chunk_size=4,
        max_batch_size=1,
        device="cuda",
    )
    wrapper = FP8MQATopKWrapper(**options)
    keys = torch.empty((key_rows, 128), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.ones(key_rows, device="cuda")
    q = torch.zeros((4, 64, 128), device="cuda", dtype=torch.float8_e4m3fn)
    weights = torch.ones((4, 64), device="cuda")
    prefix = torch.arange(2, device="cuda", dtype=torch.int32)
    wrapper.plan(prefix * 4, prefix * 16)
    if valid:
        wrapper.run(q, weights, keys, k_scale=scales)
    else:
        with pytest.raises(ValueError, match="1048576"):
            wrapper.run(q, weights, keys, k_scale=scales)


@pytest.mark.parametrize("encoding", ["mxfp4", "mxfp8"])
def test_block_scaled_key_extent_requires_full_scale_rows(encoding):
    _blackwell()
    wrapper = FP8MQATopKWrapper(
        num_heads=64,
        max_context_length=1024,
        max_chunk_size=4,
        max_batch_size=1,
        device="cuda",
        qkv_dtype=encoding,
    )
    keys = torch.empty(
        (255, 64 if encoding == "mxfp4" else 128),
        device="cuda",
        dtype=torch.uint8 if encoding == "mxfp4" else torch.float8_e4m3fn,
    )
    scales = torch.full((255, 4), 127, device="cuda", dtype=torch.uint8)
    q = torch.zeros((4, 64, keys.shape[1]), device="cuda", dtype=keys.dtype)
    weights = torch.ones((4, 64), device="cuda")
    q_scale = torch.full((4, 64, 4), 127, device="cuda", dtype=torch.uint8)
    prefix = torch.arange(2, device="cuda", dtype=torch.int32)
    wrapper.plan(prefix * 4, prefix * 16)
    with pytest.raises(ValueError, match="multiple of 256"):
        wrapper.run(q, weights, keys, q_scale=q_scale, k_scale=scales)


@pytest.mark.parametrize("backend", ["cutedsl", "primsts"])
def test_padded_key_storage_extent_matches_live_oracle(backend):
    _blackwell()
    rows, heads, storage, live = 4, 64, 1024, 768
    q = torch.ones((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    keys = torch.zeros((storage, 128), device="cuda")
    keys[:, 0] = 1
    keys = keys.to(torch.float8_e4m3fn)
    scales = (torch.arange(storage, device="cuda") + 1).float() / storage
    weights = torch.full((rows, heads), 1 / heads, device="cuda")
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, live], device="cuda", dtype=torch.int32)
    wrapper = FP8MQATopKWrapper(
        num_heads=heads,
        max_context_length=storage,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        backend=backend,
    )
    wrapper.plan(qo, kv, num_query_rows=rows)
    wrapper.run(q, weights, keys, k_scale=scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(qo, kv, num_query_rows=rows)
        result = wrapper.run(q, weights, keys, k_scale=scales)
    for length in (live, 512):
        kv[-1] = length
        graph.replay()
        torch.cuda.synchronize()
        assert wrapper.error.item() == 0
        _check_selection(
            result, _rows(q, weights, keys, scales, [rows], [length], 1), 512
        )


def _typed_model_scores(q, k, weights, mode, dtype, fp8, key_scale=None):
    if len(q) > 64:
        return torch.cat(
            [
                _typed_model_scores(
                    q[i : i + 64], k, weights[i : i + 64], mode, dtype, fp8, key_scale
                )
                for i in range(0, len(q), 64)
            ]
        )
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dots = torch.einsum("rhd,kd->rhk", q.float(), k.float()).relu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    native = {"native_bf16": torch.bfloat16, "native_fp16": torch.float16}.get(mode)
    factor = 512 if fp8 and mode == "native_fp16" else 1
    if native is not None:
        dots = (dots / factor).to(native).double()
        weights = (weights.float() * factor).to(native).double()
    else:
        dots, weights = dots.double(), weights.double()
    chains = [torch.zeros_like(dots[:, 0]) for _ in range(4)]
    for h in range(q.shape[1]):
        chains[h % 4] = (
            (dots[:, h] * weights[:, h, None] + chains[h % 4])
            .to(native or torch.float32)
            .double()
        )
    if native is not None:
        scores = (
            (
                (chains[0] + chains[2]).to(native).double()
                + (chains[1] + chains[3]).to(native).double()
            )
            .to(native)
            .float()
        )
    else:
        scores = ((chains[0].float() + chains[1].float()) + chains[2].float()) + chains[
            3
        ].float()
    if key_scale is not None:
        scores = scores * key_scale
    return scores.to(dtype).float()


@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("path", ["kimi", "ds_full", "ds_publish", "ds_consume"])
@pytest.mark.parametrize("math_mode", ["relu_strict", "native_bf16", "native_fp16"])
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_model_logits_and_reduction_matrix(
    path,
    math_mode,
    logits_dtype,
    weights_dtype,
    weight_scale=1.0,
    default_weights=False,
    ties=False,
    keys_override=None,
    rows_override=None,
):
    _blackwell()
    torch.manual_seed(341)
    rows, heads = rows_override or 16, 32
    keys = 20736 if path == "ds_publish" else 32768 if path == "ds_consume" else 4096
    if keys_override is not None:
        keys = keys_override
    fp8 = path in ("kimi", "glm")
    top_k = 2048 if fp8 else 512
    ratio = 2 if path == "ds_full" else 1
    if fp8:
        q = (torch.randn(rows, heads, 128, device="cuda") * 0.125).to(
            torch.float8_e4m3fn
        )
        k = (torch.randn(keys, 128, device="cuda") * 0.125).to(torch.float8_e4m3fn)
        qr, kr = q.float(), k.float()
        qs, ks = None, torch.ones(keys, device="cuda")
        if math_mode in ("native_fp16", "native_bf16"):
            ks = torch.exp2(torch.randint(-2, 2, (keys,), device="cuda").float())
            ks[::2] *= 1.375
    else:
        q = torch.randint(0, 256, (rows, heads, 64), device="cuda", dtype=torch.uint8)
        k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8)
        qs = torch.full((rows, heads, 4), 124, device="cuda", dtype=torch.uint8)
        ks = torch.full((keys, 4), 124, device="cuda", dtype=torch.uint8)
        table = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device="cuda",
        )
        qr = (
            table[torch.stack((q & 15, q >> 4), -1).long()].reshape(rows, heads, 128)
            * 0.125
        )
        kr = table[torch.stack((k & 15, k >> 4), -1).long()].reshape(keys, 128) * 0.125
    weights = (
        (torch.rand(rows, heads, device="cuda") * 0.25 - 0.0625) * weight_scale
    ).to(weights_dtype)
    if ties:
        weights.zero_()
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32)
    blocks = None
    if path == "ds_consume":
        blocks = torch.full((rows, 2048), 2147483647, device="cuda", dtype=torch.int32)
        blocks[:, :2047] = torch.arange(2047, device="cuda", dtype=torch.int32) * 2
        blocks[:, -1] = (
            keys - rows + torch.arange(rows, device="cuda", dtype=torch.int32)
        ) // 8
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        qkv_dtype="fp8" if fp8 else "mxfp4",
        math_mode=math_mode,
        logits_dtype=logits_dtype,
        **({} if default_weights else {"weights_dtype": weights.dtype}),
        model_config=("GLM-5.3" if path == "glm" else "Kimi-K3.1-Pro")
        if fp8
        else "DS-V4.1-Flash",
        publish_candidate_blocks=path == "ds_publish",
        candidate_capacity=2048 if blocks is not None else 0,
    )
    op.plan(qo, kv)
    kwargs = dict(k_scale=ks, q_scale=qs, candidate_blocks=blocks)
    eager = op.run(q, weights, k, **kwargs).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op.run(q, weights, k, **kwargs)
    scores = _typed_model_scores(
        qr, kr, weights, math_mode, logits_dtype, fp8, ks if fp8 else None
    )
    ends = (keys * ratio - rows + torch.arange(1, rows + 1, device="cuda")) // ratio
    scores.masked_fill_(
        torch.arange(keys, device="cuda")[None] >= ends[:, None], -torch.inf
    )
    if blocks is not None:
        allowed = torch.zeros_like(scores, dtype=torch.bool)
        positions = (
            blocks[:, :, None].long() * 8 + torch.arange(8, device="cuda")
        ).flatten(1)
        allowed.scatter_(1, positions, True)
        scores.masked_fill_(~allowed, -torch.inf)

    def check(output):
        idx = output.long()
        assert ((idx >= 0) & (idx < ends[:, None])).all()
        ordered = idx.sort(1).values
        assert (ordered[:, 1:] != ordered[:, :-1]).all()
        actual = scores.gather(1, idx).sort(1).values
        expected = scores.topk(top_k, dim=1).values.sort(1).values
        torch.testing.assert_close(
            actual,
            expected,
            rtol=(
                2e-5
                if math_mode == "relu_strict" and logits_dtype == torch.float32
                else 0
            ),
            atol=(
                1e-6
                if math_mode == "relu_strict" and logits_dtype == torch.float32
                else 0
            ),
        )
        assert op.error.item() == op.repair_error.item() == 0

    check(eager)
    engine = op._capacity_plan._engine
    effective = logits_dtype
    if (
        path in ("kimi", "glm")
        and math_mode == "relu_strict"
        and weights.dtype == torch.float32
    ):
        effective = torch.float32
    if path in ("ds_full", "ds_publish") and math_mode == "native_bf16":
        effective = torch.bfloat16
    if (
        path == "ds_consume"
        and math_mode == "native_bf16"
        and weights_dtype == torch.bfloat16
    ):
        effective = torch.bfloat16
    assert engine.requested_logits_dtype == logits_dtype
    assert engine.effective_logits_dtype == effective
    if path == "ds_consume" and not (
        math_mode == "native_bf16" and weights_dtype == torch.bfloat16
    ):
        assert engine.scores.dtype == logits_dtype
        assert engine.samples.dtype == logits_dtype
    if path != "ds_consume":
        engine.stages[0][1].run()
        engine.thresholds.fill_(float("inf"))
        for _, stage in engine.stages[1:]:
            stage.run()
            if stage is engine.stages[1][1]:
                assert (engine.counts == 0).all()
        assert engine.recovery_queue[0].item() > 0
        check(engine.output)
    else:
        from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
            ThrowawayTopK,
        )

        assert isinstance(engine, ThrowawayTopK)
        for name, stage in engine.stages:
            if name.startswith("K1"):
                stage.run()
        engine.thresholds.fill_(float("inf"))
        for name, stage in engine.stages:
            if name in ("K2", "K3"):
                stage.run()
        assert (engine.counts == 0).all()
        if hasattr(engine, "queue"):
            assert engine.queue[0].item() > 0
        for name, stage in engine.stages:
            if name.startswith("K4"):
                stage.run()
        check(engine.output)
        # Overflow must also enter exact recovery without consuming truncated candidates.
        engine.output.fill_(-2)
        if engine._packed_consumer:
            engine.queue.zero_()
            engine.candidates[:, :32].zero_()
            engine.candidates[:, 0] = (engine.candidates.shape[1] - 32) // 32 + 1
            dict(engine.stages)["K3"].run()
            assert engine.queue[0].item() == rows
            assert torch.equal(
                engine.queue[1 : rows + 1].sort().values,
                torch.arange(rows, device="cuda", dtype=torch.int32),
            )
        else:
            engine.counts.fill_(4097)
        for name, stage in engine.stages:
            if name.startswith("K4"):
                stage.run()
        check(engine.output)
    graph.replay()
    torch.cuda.synchronize()
    check(replay)
    q.view(torch.uint8).bitwise_xor_(0x80 if fp8 else 0x88)
    if blocks is not None:
        blocks[:, :2047] += 1
    scores = _typed_model_scores(
        -qr, kr, weights, math_mode, logits_dtype, fp8, ks if fp8 else None
    )
    scores.masked_fill_(
        torch.arange(keys, device="cuda")[None] >= ends[:, None], -torch.inf
    )
    if blocks is not None:
        allowed.zero_()
        positions = (
            blocks[:, :, None].long() * 8 + torch.arange(8, device="cuda")
        ).flatten(1)
        allowed.scatter_(1, positions, True)
        scores.masked_fill_(~allowed, -torch.inf)
    graph.replay()
    torch.cuda.synchronize()
    check(replay)
    if path == "ds_publish":
        published = op.candidate_blocks.long()
        assert (published[:, 1:] > published[:, :-1]).all()
        latest = (ends - 1) // 8
        assert (published == latest[:, None]).any(1).all()
        block_scores = scores.reshape(rows, -1, 8).amax(-1)
        block_scores.scatter_(1, latest[:, None], torch.inf)
        torch.testing.assert_close(
            block_scores.gather(1, published).sort(1).values,
            block_scores.topk(2048, dim=1).values.sort(1).values,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_typed_block_publication_keeps_latest_on_infinite_ties(dtype):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import DTYPES
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.candidate_blocks import (
        compile_block_selector,
    )

    rows, columns = 8, 4096
    scores = torch.full((rows, columns), torch.inf, device="cuda", dtype=dtype)
    ends = columns * 8 - torch.arange(rows, device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(ends)
    blocks = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)
    lengths = torch.empty_like(ends)
    kernel = compile_block_selector(DTYPES[dtype], columns)
    kernel(scores, ends, blocks, lengths, starts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(scores, ends, blocks, lengths, starts)
    for shrink in (False, True):
        if shrink:
            ends.copy_(torch.arange(rows, device="cuda", dtype=torch.int32) * 137)
        graph.replay()
        latest = (ends - 1) // 8
        count = ((ends + 7) // 8).clamp(max=2048)
        valid = torch.arange(2048, device="cuda")[None] < count[:, None]
        assert ((blocks >= 0) & (blocks <= latest[:, None]) | ~valid).all()
        assert ((blocks == latest[:, None]).any(1) | (count == 0)).all()
        assert (blocks[~valid] == 2147483647).all()
        assert ((blocks[:, 1:] > blocks[:, :-1]) | ~valid[:, 1:]).all()
        torch.testing.assert_close(lengths, count * 8 - ((8 - ends % 8) % 8))


@pytest.mark.parametrize("path", ["ds_full", "ds_consume", "ds_publish"])
@pytest.mark.parametrize("weight_scale", [2.0**18, 2.0**-24])
@pytest.mark.parametrize("logits_dtype", [torch.float16, torch.float32])
def test_native_bf16_monotone_output_conversion(path, weight_scale, logits_dtype):
    test_model_logits_and_reduction_matrix(
        path, "native_bf16", logits_dtype, torch.bfloat16, weight_scale
    )


@pytest.mark.parametrize("weight_scale", [2.0**18, 2.0**-24])
@pytest.mark.parametrize("logits_dtype", [torch.float16, torch.bfloat16])
def test_fp32_monotone_output_conversion(weight_scale, logits_dtype):
    # FP32 weights select the shared H32/K2048 FP32-ranking policy.
    test_model_logits_and_reduction_matrix(
        "kimi", "relu_strict", logits_dtype, torch.float32, weight_scale
    )


def test_ds41_shared_bf16_prefill_replay(keys_override=None, publish=False):
    """Check native head arithmetic across persistent query tiles and replay."""
    _blackwell()
    torch.manual_seed(817)
    rows, heads, keys, top_k = 8192, 32, keys_override or 65536, 512
    ratio = 1 if publish else 2
    q = torch.randint(0, 256, (rows, heads, 64), device="cuda", dtype=torch.uint8)
    k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8)
    qs = torch.full((rows, heads, 4), 124, device="cuda", dtype=torch.uint8)
    ks = torch.full((keys, 4), 124, device="cuda", dtype=torch.uint8)
    weights = (torch.rand(rows, heads, device="cuda") * 0.25 - 0.0625).to(
        torch.bfloat16
    )
    op = FP8MQATopKWrapper(
        model_config="DS-V4.1-Flash",
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        publish_candidate_blocks=publish,
        qkv_dtype="mxfp4",
        math_mode="native_bf16",
        logits_dtype=torch.bfloat16,
        weights_dtype=torch.bfloat16,
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32),
    )
    kwargs = dict(q_scale=qs.view(torch.int32).squeeze(-1), k_scale=ks)
    eager = op.run(q, weights, k, **kwargs).clone()
    if not publish:
        assert op._capacity_plan._engine.shared_kv_queries
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run(q, weights, k, **kwargs)
    check_rows = torch.tensor([0, 1, 7, 8, 63, 4096, 8190, 8191], device="cuda")
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    kr = table[torch.stack((k & 15, k >> 4), -1).long()].reshape(keys, 128) * 0.125
    ends = (keys * ratio - rows + check_rows + 1) // ratio

    def check(actual):
        selected_q = q[check_rows]
        qr = (
            table[torch.stack((selected_q & 15, selected_q >> 4), -1).long()].reshape(
                len(check_rows), heads, 128
            )
            * 0.125
        )
        scores = _typed_model_scores(
            qr, kr, weights[check_rows], "native_bf16", torch.bfloat16, False
        )
        scores.masked_fill_(
            torch.arange(keys, device="cuda")[None] >= ends[:, None], -torch.inf
        )
        indices = actual[check_rows].long()
        assert ((indices >= 0) & (indices < ends[:, None])).all()
        ordered = indices.sort(1).values
        assert (ordered[:, 1:] != ordered[:, :-1]).all()
        torch.testing.assert_close(
            scores.gather(1, indices).sort(1).values,
            scores.topk(top_k, dim=1).values.sort(1).values,
            rtol=0,
            atol=0,
        )
        if publish:
            block_scores = scores.reshape(len(check_rows), -1, 8).amax(2)
            block_scores.scatter_(1, ((ends - 1) // 8)[:, None], torch.inf)
            blocks = op.candidate_blocks[check_rows].long()
            torch.testing.assert_close(
                block_scores.gather(1, blocks).sort(1).values,
                block_scores.topk(2048, dim=1).values.sort(1).values,
                rtol=0,
                atol=0,
            )
        assert op.error.item() == op.repair_error.item() == 0

    check(eager)
    graph.replay()
    check(output)
    q.bitwise_xor_(0x88)
    graph.replay()
    check(output)


@pytest.mark.parametrize("logits_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sparse_candidate_binding_replay(logits_dtype):
    """Read live candidate tables in eager, graph and recovery paths."""
    _blackwell()
    torch.manual_seed(428)
    rows, heads, keys = 512, 32, 32768
    q = torch.randint(0, 256, (rows, heads, 64), device="cuda", dtype=torch.uint8)
    k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8)
    qs = torch.full((rows, heads, 4), 124, device="cuda", dtype=torch.uint8)
    ks = torch.full((keys, 4), 124, device="cuda", dtype=torch.uint8)
    weights = (torch.rand(rows, heads, device="cuda") * 0.25).to(torch.bfloat16)
    blocks = torch.arange(2048, device="cuda", dtype=torch.int32).repeat(rows, 1)
    latest = (keys - rows + torch.arange(rows, device="cuda", dtype=torch.int32)) // 8
    blocks[:, -1] = latest
    op = FP8MQATopKWrapper(
        model_config="DS-V4.1-Flash",
        num_heads=heads,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        math_mode="native_bf16",
        logits_dtype=logits_dtype,
        weights_dtype=torch.bfloat16,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        candidate_capacity=2048,
        device="cuda",
    )

    def plan(count):
        op.plan(
            torch.tensor([0, count], device="cuda", dtype=torch.int32),
            torch.tensor([0, keys], device="cuda", dtype=torch.int32),
            num_query_rows=count,
        )

    def run(table, count=rows):
        return op.run(
            q[:count],
            weights[:count],
            k,
            q_scale=qs[:count].view(torch.int32).squeeze(-1),
            k_scale=ks,
            candidate_blocks=table,
        )

    plan(rows)
    eager = run(blocks).clone()
    engine = op._capacity_plan._engine
    assert engine.direct_candidates
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run(blocks)
    check_rows = torch.tensor([0, 1, 7, 31, 127], device="cuda")
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    kr = table[torch.stack((k & 15, k >> 4), -1).long()].reshape(keys, 128) * 0.125

    def check(actual, candidates, count=rows):
        selected_q = q[check_rows]
        qr = table[torch.stack((selected_q & 15, selected_q >> 4), -1).long()]
        qr = qr.reshape(len(check_rows), heads, 128) * 0.125
        scores = _typed_model_scores(
            qr, kr, weights[check_rows], "native_bf16", logits_dtype, False
        )
        allowed = torch.zeros_like(scores, dtype=torch.bool)
        positions = (
            candidates[check_rows, :, None].long() * 8 + torch.arange(8, device="cuda")
        ).flatten(1)
        allowed.scatter_(1, positions, True)
        ends = keys - count + check_rows + 1
        allowed &= torch.arange(keys, device="cuda")[None] < ends[:, None]
        scores.masked_fill_(~allowed, -torch.inf)
        indices = actual[check_rows].long()
        ordered = indices.sort(1).values
        assert (ordered[:, 1:] != ordered[:, :-1]).all()
        torch.testing.assert_close(
            scores.gather(1, indices).sort(1).values,
            scores.topk(512, dim=1).values.sort(1).values,
            rtol=0,
            atol=0,
        )
        assert op.error.item() == op.repair_error.item() == 0

    check(eager, blocks)
    blocks[:, :-1].add_(256)
    q.bitwise_xor_(0x88)
    graph.replay()
    check(output, blocks)
    other = blocks.clone()
    other[:, :-1].add_(512)
    check(run(other), other)
    unaligned = torch.empty(blocks.numel() + 1, device="cuda", dtype=torch.int32)[1:]
    unaligned = unaligned.view_as(blocks)
    unaligned.copy_(other)
    unaligned[:, :-1].add_(32)
    check(run(unaligned), unaligned)
    torch.testing.assert_close(op._capacity_plan._candidate_input, unaligned)
    graph.replay()
    check(output, blocks)
    engine.stages[0][1].run(other)
    engine.thresholds.fill_(float("inf"))
    for _, stage in engine.stages[1:]:
        stage.run(other)
    check(engine.output, other)
    plan(128)
    other[:128, -1] = (
        keys - 128 + torch.arange(128, device="cuda", dtype=torch.int32)
    ) // 8
    check(run(other[:128], 128), other, 128)
    plan(rows)
    graph.replay()
    check(output, blocks)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("interior", [False, True])
def test_paired_block_maxima_graph_replay(dtype, interior):
    _blackwell()
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack
    from flashinfer.experimental.attn_scores._topk_runtime import (
        _compile_for_device,
        _current_stream,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.candidate_blocks import (
        write_block_pair,
        write_block_pair_interior,
    )

    class Maxima:
        @cute.jit
        def __call__(
            self,
            values: cute.Tensor,
            ends: cute.Tensor,
            out: cute.Tensor,
            stream: cuda.CUstream,
        ):
            self.kernel(values, ends, out).launch(
                grid=(values.shape[0] // 2, values.shape[1] // 128, 1),
                block=(128, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(self, values: cute.Tensor, ends: cute.Tensor, out: cute.Tensor):
            row = cute.arch.block_idx()[0] * 2
            key = cute.arch.block_idx()[1] * 128 + cute.arch.thread_idx()[0]
            first, second = values[row, key], values[row + 1, key]
            if cutlass.const_expr(interior):
                write_block_pair_interior(
                    out,
                    row,
                    key,
                    first,
                    second,
                    paired_fp32=out.element_type == cutlass.Float32,
                )
            else:
                write_block_pair(
                    out,
                    row,
                    key,
                    ends[row],
                    ends[row + 1],
                    first,
                    second,
                    paired_fp32=out.element_type == cutlass.Float32,
                )

    torch.manual_seed(4103)
    values = torch.randn((8, 384), device="cuda") * 10
    values[:, 9] = 1e10
    values[:, 21] = -float("inf")
    ends = torch.tensor(
        [0, 1, 7, 8, 129, 257, 383, 384], dtype=torch.int32, device="cuda"
    )
    out = torch.full((8, 48), 42.0, device="cuda", dtype=dtype)
    tensors = tuple(from_dlpack(t, assumed_align=4) for t in (values, ends, out))
    stream = _current_stream(values.device)
    compiled = _compile_for_device(values.device, Maxima(), *tensors, stream)
    compiled(*tensors, stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(*tensors, _current_stream(values.device))
    for replay in (False, True):
        if replay:
            values.neg_()
            ends.copy_(
                torch.tensor(
                    [9, 47, 128, 261, 320, 384, 1, 127],
                    dtype=torch.int32,
                    device="cuda",
                )
            )
            out.fill_(42.0)
            graph.replay()
        reference = values.to(dtype).float()
        if not interior:
            reference.masked_fill_(
                torch.arange(384, device="cuda")[None] >= ends[:, None], -torch.inf
            )
        reference = reference.reshape(8, 48, 8).amax(-1)
        if not interior:
            rows = (ends > 0).nonzero().flatten()
            reference[rows, (ends[rows] - 1) // 8] = torch.inf
            reference.masked_fill_(
                torch.arange(48, device="cuda") * 8 >= ends[:, None], 42.0
            )
        torch.testing.assert_close(out.float(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("path", ["ds_publish", "ds_consume"])
@pytest.mark.parametrize("math_mode", ["relu_strict", "native_bf16", "native_fp16"])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_publisher_consumer_default_weights_gpu_oracle(
    path, math_mode, ties, weights_dtype
):
    """Exercise default FP32 weights, partial blocks, recovery and live graph inputs."""
    test_model_logits_and_reduction_matrix(
        path,
        math_mode,
        torch.bfloat16,
        weights_dtype,
        default_weights=weights_dtype == torch.float32,
        ties=ties,
    )


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize(
    "math_mode,weights_dtype",
    [
        ("native_bf16", torch.bfloat16),
        ("native_bf16", torch.float32),
        ("relu_strict", torch.float32),
        ("native_fp16", torch.bfloat16),
    ],
)
def test_throwaway_candidate_input_contract(pdl, math_mode, weights_dtype):
    """The shared entry point selects logical IDs and handles partial or empty rows."""
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    rows, keys = 8, 4096
    q = torch.zeros((rows, 32, 64), dtype=torch.uint8, device="cuda")
    k = torch.zeros((keys, 64), dtype=torch.uint8, device="cuda")
    weights = torch.ones((rows, 32), dtype=weights_dtype, device="cuda")
    qs = torch.full((rows, 32, 4), 127, dtype=torch.uint8, device="cuda")
    ks = torch.full((keys, 4), 127, dtype=torch.uint8, device="cuda")
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.tensor(
        [0, 1, 7, 8, 511, 512, 513, 2051], dtype=torch.int32, device="cuda"
    )
    blocks = torch.arange(2048, dtype=torch.int32, device="cuda").repeat(rows, 1)
    blocks.masked_fill_(blocks * 8 >= ends[:, None], torch.iinfo(torch.int32).max)
    kwargs = dict(
        q_scale=qs,
        k_scale=ks,
        top_k=512,
        compression_ratio=1,
        math_mode=math_mode,
        pdl=pdl,
        logits_dtype=torch.bfloat16,
        candidate_k_block_ids=blocks,
        candidate_valid_lens=ends,
    )
    for bad in (
        dict(candidate_valid_lens=None),
        dict(candidate_k_block_ids=blocks[:, :1024]),
        dict(compression_ratio=2),
        dict(top_k=2048),
    ):
        with pytest.raises(ValueError):
            ThrowawayTopK(q, k, weights, starts, ends, **(kwargs | bad))
    engine = ThrowawayTopK(q, k, weights, starts, ends, **kwargs)
    assert [name.split(".")[0] for name, _ in engine.stages][0] == "K1"
    assert {name.split(".")[0] for name, _ in engine.stages} == {"K1", "K2", "K3", "K4"}
    engine.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = engine.run(blocks)
    graph.replay()
    torch.cuda.synchronize()
    for row, end in enumerate(ends.tolist()):
        count = min(end, 512)
        valid = out[row, :count]
        assert ((valid >= 0) & (valid < end)).all()
        assert valid.unique().numel() == count
        assert (out[row, count:] == -1).all()


@pytest.mark.parametrize("publish", [False, True])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_candidate_default_mode(publish, explicit_none):
    _blackwell()
    options = dict(
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        max_context_length=4096,
        max_chunk_size=16,
        max_batch_size=1,
        device="cuda",
        publish_candidate_blocks=publish,
        candidate_capacity=0 if publish else 2048,
    )
    op = FP8MQATopKWrapper(**options, **({"math_mode": None} if explicit_none else {}))
    assert op._capacity_plan.math_mode == "relu_strict"
    with pytest.raises(ValueError, match="require"):
        FP8MQATopKWrapper(**options, math_mode="relu_fast")


@pytest.mark.parametrize(
    "invalid",
    [
        {"publish_candidate_blocks": True},
        {"candidate_capacity": 128},
        {"compression_ratio": 2},
        {"qkv_dtype": "fp8"},
        {"model_config": "Kimi-K3.1-Pro"},
        {"max_batch_size": -1},
    ],
)
def test_candidate_configuration_rejected(invalid):
    _blackwell()
    options = dict(
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        max_context_length=4096,
        max_chunk_size=16,
        max_batch_size=1,
        candidate_capacity=2048,
        device="cuda",
    )
    with pytest.raises((ValueError, TypeError)):
        FP8MQATopKWrapper(**(options | invalid))


def _short_candidate_input(
    math_mode,
    weights_dtype,
    *,
    publish=False,
    keys=4096,
    logits_dtype=torch.float32,
    rows=16,
):
    torch.manual_seed(7325)
    q = torch.randint(0, 256, (rows, 32, 64), dtype=torch.uint8, device="cuda")
    k = torch.randint(0, 256, (keys, 64), dtype=torch.uint8, device="cuda")
    qs = torch.full((rows, 32, 4), 124, dtype=torch.uint8, device="cuda")
    ks = torch.full((keys, 4), 124, dtype=torch.uint8, device="cuda")
    w = torch.rand((rows, 32), dtype=weights_dtype, device="cuda")
    blocks = torch.full((rows, 2048), 2147483647, dtype=torch.int32, device="cuda")
    block_count = min(2048, keys // 8)
    blocks[:, :block_count] = torch.arange(
        block_count, device="cuda", dtype=torch.int32
    )
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    blocks.masked_fill_(blocks.long() * 8 >= ends[:, None], 2147483647)
    op = FP8MQATopKWrapper(
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        math_mode=math_mode,
        weights_dtype=weights_dtype,
        logits_dtype=logits_dtype,
        publish_candidate_blocks=publish,
        candidate_capacity=0 if publish else 2048,
    )
    op.plan(
        torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        torch.tensor([0, keys], dtype=torch.int32, device="cuda"),
    )
    return op, q, k, w, qs, ks, blocks, ends


def _check_short_candidate(
    output, q, k, w, mode, ends, blocks=None, logits_dtype=torch.float32
):
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    qr = (
        table[torch.stack((q & 15, q >> 4), -1).long()].reshape(len(q), 32, 128) * 0.125
    )
    kr = table[torch.stack((k & 15, k >> 4), -1).long()].reshape(len(k), 128) * 0.125
    scores = _typed_model_scores(qr, kr, w, mode, logits_dtype, False)
    scores.masked_fill_(
        torch.arange(len(k), device="cuda")[None] >= ends[:, None], -torch.inf
    )
    if blocks is not None:
        allowed = torch.zeros_like(scores, dtype=torch.bool)
        positions = (
            blocks[:, :, None].long() * 8 + torch.arange(8, device="cuda")
        ).flatten(1)
        allowed.scatter_(1, positions, True)
        scores.masked_fill_(~allowed, -torch.inf)
    actual = scores.gather(1, output.long()).sort(1).values
    expected = scores.topk(512, dim=1).values.sort(1).values
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-5 if mode == "relu_strict" else 0,
        atol=1e-6 if mode == "relu_strict" else 0,
    )
    assert (output.sort(1).values[:, 1:] != output.sort(1).values[:, :-1]).all()


@pytest.mark.parametrize(
    "mode,weight,logit",
    [
        ("native_bf16", torch.bfloat16, torch.bfloat16),
        ("native_bf16", torch.float32, torch.float16),
        ("native_fp16", torch.bfloat16, torch.float32),
        ("native_fp16", torch.float32, torch.float16),
        ("relu_strict", torch.float32, torch.float32),
        ("relu_strict", torch.bfloat16, torch.bfloat16),
    ],
)
def test_complete_candidate_prefix_graph_replay(mode, weight, logit):
    _blackwell()
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("complete candidate scoring requires SM100")
    rows = 8 * (
        (
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            + 1
        )
        // 2
    )
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(
        mode, weight, logits_dtype=logit, rows=rows
    )
    assert op._capacity_plan._complete_candidates
    args = dict(q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    op.run(q, w, k, **args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run(q, w, k, **args)
    sample = torch.tensor([0, 1, 7, rows - 1], device="cuda")

    def check():
        _check_short_candidate(
            output[sample],
            q[sample],
            k,
            w[sample],
            mode,
            ends[sample],
            logits_dtype=logit,
        )

    graph.replay()
    check()
    blocks[3, 1] = 0
    blocks[8, -1] = 0
    output.fill_(-2)
    graph.replay()
    assert (output[[3, 8]] == -1).all() and op.repair_error.item() & 32
    check()
    blocks[3, 1] = 1
    blocks[8, -1] = 2147483647
    op.repair_error.zero_()
    graph.replay()
    assert (output[[3, 8]] >= 0).all() and op.repair_error.item() == 0
    q.zero_()
    ks[:1024].fill_(255)
    graph.replay()
    assert ((output >= 1024) & (output < ends[:, None])).all()


def test_complete_candidate_packed_ragged_graph():
    _blackwell()
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("complete candidate scoring requires SM100")
    rows = 8 * (
        (
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            + 1
        )
        // 2
    )
    mode = "native_bf16"
    _, q, key, weights, qs, _, blocks, _ = _short_candidate_input(
        mode, torch.bfloat16, logits_dtype=torch.bfloat16, rows=rows
    )
    k = torch.cat((key, key.flip(0)))
    ks = torch.full((len(k), 4), 124, device="cuda", dtype=torch.uint8)
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        max_context_length=len(key),
        max_chunk_size=rows,
        max_batch_size=2,
        qkv_dtype="mxfp4",
        logits_dtype=torch.bfloat16,
        weights_dtype=torch.bfloat16,
        math_mode=mode,
        candidate_capacity=2048,
    )
    columns = torch.arange(2048, dtype=torch.int32, device="cuda")[None, :]

    def plan(split, n0, n1):
        ends = torch.cat(
            (
                torch.arange(n0 - split + 1, n0 + 1, device="cuda"),
                torch.arange(n1 - rows + split + 1, n1 + 1, device="cuda"),
            )
        )
        blocks.copy_(torch.where(columns * 8 < ends[:, None], columns, 2147483647))
        op.plan(
            torch.tensor([0, split, rows], device="cuda", dtype=torch.int32),
            torch.tensor([0, n0, n0 + n1], device="cuda", dtype=torch.int32),
        )
        return ends

    split, n0, n1 = rows // 3, len(key) - 5, len(key) - 11
    ends = plan(split, n0, n1)
    args = dict(k_scale=ks, q_scale=qs, candidate_blocks=blocks)
    op.run(q, weights, k, **args)
    assert op._capacity_plan._complete_candidates
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op.run(q, weights, k, **args)

    def check():
        for indices, pool in (
            ([0, split - 1], k[:n0]),
            ([split, rows - 1], k[n0 : n0 + n1]),
        ):
            _check_short_candidate(
                out[indices],
                q[indices],
                pool,
                weights[indices],
                mode,
                ends[indices],
                logits_dtype=torch.bfloat16,
            )

    graph.replay()
    check()
    split, n0, n1 = rows // 2 + 1, len(key) - 3, len(key) - 19
    ends = plan(split, n0, n1)
    blocks[split + 2, 1] = 0
    graph.replay()
    assert op.repair_error.item() & 32 and (out[split + 2] == -1).all()
    check()


@pytest.mark.parametrize(
    "mode,weight",
    [
        ("native_bf16", torch.bfloat16),
        ("relu_strict", torch.float32),
        ("native_fp16", torch.float32),
    ],
)
def test_candidate_pools_share_scratch_and_replay(mode, weight):
    _blackwell()
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(mode, weight)
    pools = [k, k.bitwise_xor(0x88)]

    def run(pool):
        return op.run(q, w, pool, q_scale=qs, k_scale=ks, candidate_blocks=blocks)

    for pool in pools:
        _check_short_candidate(run(pool), q, pool, w, mode, ends)
    engines = list(op._capacity_plan._engines.values())
    assert len(engines) == 2
    for name in ("samples", "thresholds", "candidates", "counts", "scores", "output"):
        assert (
            getattr(engines[0], name).data_ptr() == getattr(engines[1], name).data_ptr()
        )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a = run(pools[0]).clone()
        b = run(pools[1]).clone()
    graph.replay()
    _check_short_candidate(a, q, pools[0], w, mode, ends)
    _check_short_candidate(b, q, pools[1], w, mode, ends)
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sparse.compile import (
        _compile_score,
    )

    del graph
    op.clear_pools()
    prior = _compile_score.cache_info()
    _check_short_candidate(run(pools[1]), q, pools[1], w, mode, ends)
    assert _compile_score.cache_info().hits >= prior.hits + 3
    assert _compile_score.cache_info().misses == prior.misses


@pytest.mark.parametrize(
    "mode,weight",
    [
        ("native_bf16", torch.bfloat16),
        ("relu_strict", torch.float32),
        ("native_fp16", torch.float32),
    ],
)
def test_publisher_to_short_consumer(mode, weight):
    _blackwell()
    publisher, q, k, w, qs, ks, _, ends = _short_candidate_input(
        mode, weight, publish=True
    )
    consumer, *_ = _short_candidate_input(mode, weight)
    publisher.run(q, w, k, q_scale=qs, k_scale=ks)
    consumer.run(
        q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=publisher.candidate_blocks
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publisher.run(q, w, k, q_scale=qs, k_scale=ks)
        out = consumer.run(
            q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=publisher.candidate_blocks
        )
    graph.replay()
    torch.testing.assert_close(publisher.candidate_valid_lens, ends.to(torch.int32))
    torch.testing.assert_close(
        consumer._capacity_plan._candidate_lens, ends.to(torch.int32)
    )
    _check_short_candidate(out, q, k, w, mode, ends)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_publisher_consumer_full_blocks_replan(dtype):
    _blackwell()
    mode, weight = "relu_strict", torch.float32
    publisher, q, k, w, qs, ks, _, _ = _short_candidate_input(
        mode, weight, publish=True, keys=32768, logits_dtype=dtype
    )
    consumer, *_ = _short_candidate_input(mode, weight, keys=len(k), logits_dtype=dtype)
    # The last block has the lowest scores and must still be published.
    k[-8:].zero_()
    publisher.run(q, w, k, q_scale=qs, k_scale=ks)
    consumer.run(
        q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=publisher.candidate_blocks
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publisher.run(q, w, k, q_scale=qs, k_scale=ks)
        ids = consumer.run(
            q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=publisher.candidate_blocks
        )
    for live, end in ((len(q), len(k)), (9, len(k) - 3)):
        qo = torch.tensor([0, live], device="cuda", dtype=torch.int32)
        kv = torch.tensor([0, end], device="cuda", dtype=torch.int32)
        for op in (publisher, consumer):
            op.plan(qo, kv, num_query_rows=len(q))
        graph.replay()
        ends = torch.arange(end - live + 1, end + 1, device="cuda")
        blocks = publisher.candidate_blocks[:live]
        assert (blocks[:, 1:] > blocks[:, :-1]).all()
        torch.testing.assert_close(blocks[:, -1].long(), (ends - 1) // 8)
        torch.testing.assert_close(
            publisher.candidate_valid_lens[:live].long(), 16384 - (-ends % 8)
        )
        assert (publisher.candidate_valid_lens[live:] == 0).all()
        assert (publisher.candidate_blocks[live:] == 2147483647).all()
        assert (ids[live:] == -1).all()
        assert publisher.repair_error.item() == consumer.repair_error.item() == 0
        _check_short_candidate(
            ids[:live], q[:live], k, w[:live], mode, ends, blocks, dtype
        )

    # A partial supplied table takes the staging path on the same prepared pools.
    supplied = live + 1
    for op in (publisher, consumer):
        op.plan(qo, kv, num_query_rows=supplied)
    args = (q[:supplied], w[:supplied], k)
    kwargs = dict(q_scale=qs[:supplied], k_scale=ks)
    publisher.run(*args, **kwargs)
    ids = consumer.run(*args, **kwargs, candidate_blocks=publisher.candidate_blocks)
    assert publisher._capacity_plan._rows_bindable is False
    assert consumer._capacity_plan._rows_bindable is False
    assert (publisher.candidate_blocks[live:] == 2147483647).all()
    assert (publisher.candidate_valid_lens[live:] == 0).all()
    assert (ids[live:] == -1).all()
    _check_short_candidate(
        ids[:live],
        q[:live],
        k,
        w[:live],
        mode,
        ends,
        publisher.candidate_blocks[:live],
        dtype,
    )


@pytest.mark.parametrize("mode", ["native_bf16", "native_fp16", "relu_strict"])
@pytest.mark.parametrize("weight", [torch.bfloat16, torch.float32])
def test_candidate_value_validation_on_graph_replay(mode, weight):
    _blackwell()
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(mode, weight)
    valid = blocks.clone()
    op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    graph.replay()
    _check_short_candidate(out, q, k, w, mode, ends)
    for value in (-1, 2147483647, len(k) // 8, 0):
        blocks.copy_(valid)
        blocks[:, 1] = value
        out.fill_(37)
        op.repair_error.zero_()
        graph.replay()
        assert (out == -1).all()
        assert op.repair_error.item() & 32
    blocks.copy_(valid)
    blocks[:, -1] = 0
    out.fill_(37)
    op.repair_error.zero_()
    graph.replay()
    assert (out == -1).all()
    assert op.repair_error.item() & 32
    blocks.copy_(valid)
    graph.replay()
    _check_short_candidate(out, q, k, w, mode, ends)


@pytest.mark.parametrize("mode", ["native_bf16", "native_fp16", "relu_strict"])
@pytest.mark.parametrize("weight", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("pdl", [False, True])
def test_candidate_k1_validation_full_table(mode, weight, pdl):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    _, q, _, w, qs, _, _, _ = _short_candidate_input(mode, weight)
    rows, keys = len(q), 32768
    k = torch.randint(0, 256, (keys, 64), dtype=torch.uint8, device="cuda")
    ks = torch.full((keys, 4), 124, dtype=torch.uint8, device="cuda")
    ends = torch.full((rows,), keys, device="cuda", dtype=torch.int32)
    lengths = torch.full_like(ends, 16384)
    blocks = torch.arange(2048, device="cuda", dtype=torch.int32).repeat(rows, 1)
    blocks[:, -1] = keys // 8 - 1
    valid = blocks.clone()
    op = ThrowawayTopK(
        q.view(torch.int8) if pdl else q,
        k.view(torch.int8) if pdl else k,
        w,
        torch.zeros_like(ends),
        ends,
        q_scale=qs,
        k_scale=ks,
        top_k=512,
        compression_ratio=1,
        model_config="DS-V4.1-Flash",
        math_mode=mode,
        pdl=pdl,
        candidate_k_block_ids=blocks,
        candidate_valid_lens=lengths,
    )
    _check_short_candidate(op.run(), q, k, w, mode, ends, valid)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run()
    for column, value in (
        (1301, -1),
        (1301, keys // 8),
        (1301, 1300),
        (1301, 2147483647),
        (2047, 2048),
    ):
        blocks.copy_(valid)
        blocks[0, column] = value
        output.fill_(-2)
        op.candidate_error.zero_()
        graph.replay()
        assert (output[0] == -1).all()
        assert op.candidate_error.item() & 32
        _check_short_candidate(output[1:], q[1:], k, w[1:], mode, ends[1:], valid[1:])
    blocks.copy_(valid)
    graph.replay()
    _check_short_candidate(output, q, k, w, mode, ends, valid)
    assert (lengths == 16384).all()


@pytest.mark.parametrize(
    "invalid",
    ["shape", "dtype", "device", "strides", "overlap", "out_type", "no_capacity"],
)
def test_candidate_tensor_contract_rejected(invalid):
    _blackwell()
    op, q, k, w, qs, ks, blocks, _ = _short_candidate_input(
        "relu_strict", torch.float32, publish=invalid == "no_capacity"
    )
    kwargs = {}
    if invalid == "shape":
        blocks = blocks[:, :1024].contiguous()
    elif invalid == "dtype":
        blocks = blocks.long()
    elif invalid == "device":
        blocks = blocks.cpu()
    elif invalid == "strides":
        blocks = blocks.T.contiguous().T
    elif invalid == "out_type":
        kwargs["out"] = object()
    elif invalid == "overlap":
        kwargs["out"] = blocks.flatten()[: len(q) * 512].view(len(q), 512)
    with pytest.raises((ValueError, TypeError)):
        op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=blocks, **kwargs)


@pytest.mark.parametrize("mode", ["relu_strict", "native_bf16", "native_fp16"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_kimi_long_context_oracle(mode, dtype):
    test_model_logits_and_reduction_matrix(
        "kimi", mode, dtype, torch.float32, keys_override=65536
    )


@pytest.mark.parametrize("mode", ["relu_strict", "native_bf16", "native_fp16"])
@pytest.mark.parametrize("weight", [torch.float32, torch.bfloat16])
def test_candidate_without_triton(monkeypatch, mode, weight):
    import builtins

    _blackwell()
    original = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "triton" or name.startswith("triton."):
            raise ModuleNotFoundError("Triton is unavailable", name=name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(mode, weight)
    output = op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    torch.cuda.synchronize()
    _check_short_candidate(output, q, k, w, mode, ends)


def test_kimi_default_math_and_explicit_policy():
    _blackwell()
    rows, keys = 16, 65536
    torch.manual_seed(7326)
    q = (torch.randn(rows, 32, 128, device="cuda") * 0.125).to(torch.float8_e4m3fn)
    k = (torch.randn(keys, 128, device="cuda") * 0.125).to(torch.float8_e4m3fn)
    w = torch.rand(rows, 32, device="cuda") * 0.125
    scales = torch.ones(keys, device="cuda")
    op = FP8MQATopKWrapper(
        model_config="Kimi-K3.1-Pro",
        num_heads=32,
        top_k=2048,
        compression_ratio=1,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        qkv_dtype="fp8",
    )
    assert op._capacity_plan.math_mode == "relu_fast"
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys], device="cuda", dtype=torch.int32),
    )
    actual = op.run(q, w, k, k_scale=scales)
    expected = _rows(q, w, k, scales, [rows], [keys], 1)
    _check_selection(actual, expected, 2048)
    from flashinfer.experimental.attn_scores.indexer_config import resolve_model_config

    assert resolve_model_config(32, 128, 2048, 1) == "GLM-5.3"
    assert resolve_model_config(32, 128, 2048, 1, "Kimi-K3.1-Pro") == "Kimi-K3.1-Pro"


def test_raw_candidate_model_contracts():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    _, q, k, w, qs, ks, blocks, ends = _short_candidate_input(
        "relu_strict", torch.float32
    )
    args = (q, k, w, torch.zeros_like(ends, dtype=torch.int32), ends.int())
    kwargs = dict(top_k=512, q_scale=qs, k_scale=ks)
    with pytest.raises(ValueError, match="Kimi.*H32/K2048"):
        ThrowawayTopK(*args, **kwargs, model_config="Kimi-K3.1-Pro")
    for role in (
        dict(_filter_config={"publish_blocks": True}),
        dict(candidate_k_block_ids=blocks, candidate_valid_lens=ends.int()),
    ):
        with pytest.raises(ValueError, match="compression_ratio=1"):
            ThrowawayTopK(
                *args,
                **kwargs,
                **role,
                model_config="DS-V4.1-Flash",
                compression_ratio=2,
            )
        engine = ThrowawayTopK(*args, **kwargs, **role, model_config="DS-V4.1-Flash")
        engine.run()


def test_candidate_staging_rejected_before_copy():
    _blackwell()
    op, q, k, w, qs, ks, blocks, _ = _short_candidate_input(
        "relu_strict", torch.float32
    )
    op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    owned = op.input_buffers()["candidate_blocks"]
    owned.fill_(17)
    # A shifted external view forces staging, while the invalid output aliases Q.
    storage = torch.empty(blocks.numel() + 1, device="cuda", dtype=torch.int32)
    source = storage[1:].view_as(blocks)
    source.copy_(blocks)
    with pytest.raises(ValueError, match="overlap"):
        op.run(
            q,
            w,
            k,
            q_scale=qs,
            k_scale=ks,
            candidate_blocks=source,
            out=q.view(torch.int32).reshape(len(q), 512),
        )
    assert (owned == 17).all()
    scores = op._capacity_plan._engine.scores
    for tensor in (scores, k):
        direct = tensor.view(torch.int32).flatten()[: blocks.numel()].view_as(blocks)
        with pytest.raises(
            ValueError, match="candidate_blocks.*plan storage or bound inputs"
        ):
            op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=direct)


def test_raw_publisher_rejects_nonzero_start():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    _, q, k, w, qs, ks, _, ends = _short_candidate_input("relu_strict", torch.float32)
    starts = torch.ones(len(q), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="zero-based"):
        ThrowawayTopK(
            q,
            k,
            w,
            starts,
            ends.to(torch.int32),
            q_scale=qs,
            k_scale=ks,
            top_k=512,
            model_config="DS-V4.1-Flash",
            compression_ratio=1,
            _filter_config=dict(publish_blocks=True),
        )


@pytest.mark.parametrize("model", ["Kimi-K3.1-Pro", "GLM-5.3"])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("keys", [16384, 24576, 32768, 65536])
def test_strict_fp8_compact_domain_rank_dtype(model, deterministic, keys):
    _blackwell()
    rows, capacity, heads, k = 64, 8192, 32, 2048
    op = FP8MQATopKWrapper(
        max_context_length=keys,
        max_chunk_size=capacity,
        max_batch_size=1,
        device="cuda",
        num_heads=heads,
        top_k=k,
        model_config=model,
        weights_dtype=torch.bfloat16,
        logits_dtype=torch.float16,
        math_mode="relu_strict",
        deterministic=deterministic,
    )
    q = torch.ones((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    key = torch.ones((keys, 128), device="cuda").to(q.dtype)
    weights = torch.ones((rows, heads), device="cuda", dtype=torch.bfloat16)
    scales = torch.ones(keys, device="cuda")
    scales[keys // 2 :] = 1.0001  # The two FP32 scores round to the same FP16 value.
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys], device="cuda", dtype=torch.int32),
        num_query_rows=rows,
    )
    op.run(q, weights, key, k_scale=scales)
    engine = op._capacity_plan._engine
    wide = keys == 32768 and not deterministic
    assert engine.effective_logits_dtype == (torch.float32 if wide else torch.float16)
    if wide:
        assert engine.candidates.shape[1] - 8 == keys // 4
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = op.run(q, weights, key, k_scale=scales)
    graph.replay()
    if deterministic:
        expected = torch.arange(k, device="cuda", dtype=torch.int32).expand(rows, k)
        assert torch.equal(indices.sort(dim=-1).values, expected)
    elif wide:
        ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
        assert ((indices >= keys // 2) & (indices < ends[:, None])).all()
    else:
        assert ((indices >= 0) & (indices < keys)).all()
    assert op.error.item() == op.repair_error.item() == 0


@pytest.mark.parametrize("path", ["kimi", "glm"])
def test_strict_fp8_long_context_bf16_weights(path):
    test_model_logits_and_reduction_matrix(
        path, "relu_strict", torch.float32, torch.bfloat16, keys_override=65536
    )


@parametrize_product(
    {
        "encoding": ["fp8", "mxfp4", "mxfp8"],
        "heads": [4, 64],
        "mode": ["native_bf16", "native_fp16"],
        "dtype": [torch.float32, torch.float16, torch.bfloat16],
        "ratio": [1, 2],
    },
    regular=[
        ("fp8", 4, "native_bf16", torch.float32, 1),
        ("fp8", 64, "native_fp16", torch.float16, 2),
        ("mxfp4", 4, "native_fp16", torch.bfloat16, 1),
        ("mxfp4", 64, "native_bf16", torch.float16, 2),
        ("mxfp8", 4, "native_bf16", torch.bfloat16, 2),
        ("mxfp8", 64, "native_fp16", torch.float32, 1),
    ],
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_general_native_cross_dtype_and_ratio(
    encoding, heads, mode, dtype, ratio, deterministic
):
    _check_cutedsl_precision_case(
        encoding, mode, dtype, torch.bfloat16, heads, 512, ratio, deterministic
    )


@pytest.mark.parametrize(
    "mode,weight", [("native_bf16", torch.bfloat16), ("relu_strict", torch.float32)]
)
def test_candidate_prepare_ignores_stale_table(mode, weight):
    _blackwell()
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(mode, weight)
    kwargs = dict(q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    result = op.run(q, w, k, **kwargs)
    _check_short_candidate(result, q, k, w, mode, ends)
    assert op.repair_error.item() == 0
    # Live bounds change before the caller supplies the next layer's table.
    ends = ends - 256
    op.plan(
        torch.tensor([0, len(q)], device="cuda", dtype=torch.int32),
        torch.tensor([0, len(k) - 256], device="cuda", dtype=torch.int32),
    )
    k2 = k.bitwise_xor(0x88)
    blocks.masked_fill_(blocks.long() * 8 >= ends[:, None], 2147483647)
    result = op.run(q, w, k2, **kwargs)
    _check_short_candidate(result, q, k2, w, mode, ends)
    assert op.repair_error.item() == 0


@pytest.mark.parametrize("columns", [8192, 131072])
def test_publisher_fp16_adjacent_scores(columns):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.candidate_blocks import (
        compile_block_selector,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import DTYPES

    torch.manual_seed(6137)
    scores = torch.zeros((8, columns), device="cuda", dtype=torch.float16)
    # Adjacent scores form a crossing bucket with more than 288 entries.
    # Their FP32 sortable keys differ only below bit 16.
    scores[:, :1800] = 64
    scores[:, 1800:2120] = 1 + torch.arange(320, device="cuda") % 2 / 1024
    for row in range(len(scores)):
        scores[row] = scores[row, torch.randperm(columns, device="cuda")]
    ends = torch.full((8,), columns * 8, device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(ends)
    out = torch.empty((8, 2048), device="cuda", dtype=torch.int32)
    lengths = torch.empty_like(ends)
    fn = compile_block_selector(DTYPES[torch.float16], columns)
    scores[:, -1] = torch.inf
    fn(scores, ends, out, lengths, starts)
    torch.testing.assert_close(
        scores.gather(1, out.long()).sort(1).values,
        scores.topk(2048, dim=1).values.sort(1).values,
        rtol=0,
        atol=0,
    )
    # Invalid raw replay bounds must not overflow the publication bitmap.
    ends.fill_(columns * 8 + 8192)
    out.fill_(-1)
    fn(scores, ends, out, lengths, starts)
    assert ((out >= 0) & (out < columns)).all()
    assert (out[:, 1:] > out[:, :-1]).all()
    # Empty and malformed negative raw bounds must not write before the output.
    starts.fill_(-24)
    ends.fill_(-16)
    guarded = torch.full((8 * 2048 + 8,), -7, device="cuda", dtype=torch.int32)
    fn(scores, ends, guarded[4:-4].view(8, 2048), lengths, starts)
    assert (guarded[:4] == -7).all() and (guarded[-4:] == -7).all()
    assert (guarded[4:-4] == 2147483647).all()
    assert (lengths == 0).all()


def test_publisher_rejects_grid_y_overflow():
    _blackwell()
    with pytest.raises(ValueError, match="65528"):
        FP8MQATopKWrapper(
            model_config="DS-V4.1-Flash",
            num_heads=32,
            top_k=512,
            compression_ratio=1,
            qkv_dtype="mxfp4",
            max_context_length=131072,
            max_chunk_size=65536,
            max_batch_size=1,
            device="cuda",
            publish_candidate_blocks=True,
        )


@parametrize_product(
    {
        "keys,publish": [
            (131072, True),
            (262144, True),
            (524288, False),
            (1048576, False),
        ]
    },
    regular=[((131072, True),), ((524288, False),)],
)
def test_ds41_large_query_specializations(keys, publish):
    test_ds41_shared_bf16_prefill_replay(keys_override=keys, publish=publish)


def test_kimi_large_query_specialization():
    test_model_logits_and_reduction_matrix(
        "kimi",
        "relu_strict",
        torch.float32,
        torch.float32,
        keys_override=65536,
        rows_override=8192,
    )


@pytest.mark.parametrize(
    "model,qkv,top_k,ratio",
    [
        ("Kimi-K3.1-Pro", "fp8", 2048, 1),
        ("DS-V4.1-Flash", "mxfp4", 512, 2),
    ],
)
def test_production_all_rows_known_winners(model, qkv, top_k, ratio):
    _blackwell()
    rows, keys = 8192, 98304
    fp4 = qkv == "mxfp4"
    width = 64 if fp4 else 128
    q = torch.full(
        (rows, 32, width),
        0x22 if fp4 else 1,
        device="cuda",
        dtype=torch.uint8 if fp4 else torch.float8_e4m3fn,
    )
    k = torch.zeros((keys, width), device="cuda", dtype=q.dtype)
    weights = torch.ones((rows, 32), device="cuda")
    ks = (
        torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
        if fp4
        else torch.ones(keys, device="cuda")
    )
    qs = (
        torch.full((rows, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
        if fp4
        else None
    )
    op = FP8MQATopKWrapper(
        model_config=model,
        num_heads=32,
        top_k=top_k,
        compression_ratio=ratio,
        qkv_dtype=qkv,
        math_mode="relu_strict" if not fp4 else None,
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32),
    )
    op.run(q, weights, k, q_scale=qs, k_scale=ks)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = op.run(q, weights, k, q_scale=qs, k_scale=ks)
    # Every row sees every winner. Moving that interval tests all rows on replay.
    for start in (0, keys // 2):
        k.zero_()
        k[start : start + top_k].fill_(0x22 if fp4 else 1)
        graph.replay()
        expected = torch.arange(start, start + top_k, device="cuda", dtype=torch.int32)
        assert (selected.sort(dim=1).values == expected).all()
        assert op.error.item() == op.repair_error.item() == 0


def test_row_cache_rebind_and_eviction():
    _blackwell()
    rows, keys = 64, 8192
    q = torch.ones((rows, 32, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.ones((rows, 32), device="cuda")
    scales = torch.ones(keys, device="cuda")
    pools = [torch.zeros((keys, 128), device="cuda", dtype=q.dtype) for _ in range(2)]
    for i, pool in enumerate(pools):
        pool[i * 512 : (i + 1) * 512].fill_(1)
    op = FP8MQATopKWrapper(
        num_heads=32,
        top_k=512,
        max_context_length=keys,
        max_batch_size=1,
        max_chunk_size=rows,
        device="cuda",
    )
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    for count in (8, *range(9, 20), rows, 8):
        qo = torch.tensor([0, count], device="cuda", dtype=torch.int32)
        op.plan(qo, kv, num_query_rows=count)
        i = int(count >= 9)
        result = op.run(q[:count], weights[:count], pools[i], k_scale=scales)
        expected = torch.arange(
            i * 512, (i + 1) * 512, device="cuda", dtype=torch.int32
        )
        assert (result.sort(dim=1).values == expected).all()
    assert op.error.item() == op.repair_error.item() == 0


def test_ds41_short_query_long_kv_all_rows():
    test_model_logits_and_reduction_matrix(
        "ds_full",
        "native_bf16",
        torch.bfloat16,
        torch.bfloat16,
        rows_override=16,
        keys_override=262144,
    )


def test_consumer_nonfinite_scores_use_negative_infinity():
    _blackwell()
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(
        "native_bf16", torch.bfloat16
    )
    # UE8M0 255 supplies NaN scales; finite keys remain selectable.
    q.zero_()
    k[:1024].zero_()
    ks[:1024].fill_(255)
    w.fill_(1)
    kwargs = dict(q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    output = op.run(q, w, k, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run(q, w, k, **kwargs)
    graph.replay()
    # Zero dot products with finite scales must outrank any NaN scores.
    assert ((output >= 1024) & (output < ends[:, None])).all()
    assert op.repair_error.item() == 0
    engine = op._capacity_plan._engine
    engine.stages[0][1].run()
    engine.thresholds.fill_(float("inf"))
    for _, stage in engine.stages[1:]:
        stage.run()
    assert engine.queue[0].item() > 0
    assert ((engine.output >= 1024) & (engine.output < ends[:, None])).all()
    assert op.repair_error.item() == 0


@pytest.mark.parametrize("banks", [0, 4, 20, 32, 64])
def test_sparse_selector_rejects_unsupported_banks(banks):
    pytest.importorskip("cutlass")
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sparse.selection import (
        SparseSelector,
    )

    with pytest.raises(ValueError, match="16 banks"):
        SparseSelector(banks=banks)


def test_recovery_rejects_unsupported_splits_with_optimized_python():
    pytest.importorskip("cutlass")
    program = """
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp4_queue_recovery import FP4PrefillMQALogitsKernel
if FP4PrefillMQALogitsKernel.__doc__ is None:
    raise RuntimeError("missing recovery class docstring")
for splits in (0, 2, 16):
    try:
        FP4PrefillMQALogitsKernel(mode="recover", splits=splits)
    except ValueError as error:
        if "splits" not in str(error):
            raise
    else:
        raise RuntimeError("invalid split count accepted")
"""
    subprocess.run([sys.executable, "-O", "-c", program], check=True)


Q = 8192
SAMPLED_ROWS = 48

# name: (heads, top_k, compression ratio)
PRESETS = {
    "Kimi-K3.1-Pro": (32, 2048, 1),
    "DS-V4.1-Flash": (32, 512, 2),
    "DS-V3.2": (64, 2048, 1),
    "DS-V4-Flash": (64, 512, 4),
    "DS-V4-Pro": (64, 1024, 4),
    "GLM-5.3": (32, 2048, 1),
    "GLM-5.3-Flash": (32, 512, 4),
    "Qwen3.8-Flash-Next": (4, 512, 4),
}

# Physical K at Q8192. Kimi and DS-V4.1 cover SM100 dispatch boundaries and sampling windows.
# The other presets include SM100 and SM103 dispatch boundaries.
REGIME_KEYS = {
    "Kimi-K3.1-Pro": [
        8192,
        10240,
        16384,
        18432,
        32768,
        34816,
        65536,
        98304,
        131072,
        133120,
        262144,
        264192,
        524288,
        1048576,
    ],
    "DS-V4.1-Flash": [
        4096,
        16384,
        32768,
        33792,
        65536,
        98304,
        131072,
        196608,
        262144,
        524288,
    ],
    "DS-V3.2": [8192, 10240, 65536, 67584, 1048576],
    "DS-V4-Flash": [
        2048,
        2560,
        4608,
        8704,
        16384,
        32768,
        33280,
        65536,
        66048,
        131072,
        262144,
    ],
    "DS-V4-Pro": [2048, 3072, 9216, 16384, 32768, 65536, 66560, 131072, 132096, 262144],
    "GLM-5.3": [
        8192,
        10240,
        16384,
        18432,
        32768,
        34816,
        65536,
        67584,
        131072,
        133120,
        262144,
        264192,
        524288,
        1048576,
    ],
    "GLM-5.3-Flash": [2048, 2560, 16384, 32768, 33280, 65536, 66048, 131072, 262144],
    "Qwen3.8-Flash-Next": [2048, 2560, 16896, 32768, 65536, 131072, 262144],
}

# Non-tile-aligned FP8 keys exercise clamped scale loads and partial tiles.
# Block-scaled inputs require 256-row alignment.
UNALIGNED_KEYS = {
    "Kimi-K3.1-Pro": [65613],
    "DS-V3.2": [12365, 65613, 1048499],
    "DS-V4-Flash": [16461, 65613],
    "DS-V4-Pro": [16461, 65613],
    "GLM-5.3": [12365, 65613, 393293, 1048499],
    "GLM-5.3-Flash": [33357, 65613],
    "Qwen3.8-Flash-Next": [16973, 65613],
}

# (qkv_dtype, math_mode, logits_dtype, weights_dtype[, acc_dtype]); acc_dtype defaults to FP32.
FP8_DEFAULT = ("fp8", None, torch.float32, torch.float32)
FP8_STRICT = ("fp8", "relu_strict", torch.float32, torch.float32)
MXFP4_NATIVE_BF16 = ("mxfp4", "native_bf16", torch.bfloat16, torch.bfloat16)
FP16_ACC = ("fp8", "native_fp16", torch.float16, torch.bfloat16, torch.float16)
# The wrapper's default weights type with FP16 accumulation.
FP16_ACC_W32 = ("fp8", "native_fp16", torch.float16, torch.float32, torch.float16)
PRECISIONS = [
    FP8_DEFAULT,
    FP8_STRICT,
    ("fp8", None, torch.float16, torch.float32),
    ("fp8", "native_bf16", torch.bfloat16, torch.bfloat16),
    ("fp8", "native_fp16", torch.float16, torch.bfloat16),
    ("mxfp8", None, torch.float32, torch.float32),
    ("mxfp8", "native_bf16", torch.bfloat16, torch.bfloat16),
    ("mxfp4", None, torch.float32, torch.float32),
    MXFP4_NATIVE_BF16,
    FP16_ACC,
]


# acc_dtype=torch.float16 exists for H4 (top_k = 512, 1024 or 2048), H32 (top_k = 2048 or 512), and H64 (top_k = 2048).
# Regular-run key count: one where the filter accumulates in FP16 (an H64 K buffer of at most 32 * top_k keys keeps FP32).
# Kimi-K3.1-Pro is not listed: with native_fp16 it runs the GLM-5.3 kernels.
FP16_ACC_KEYS = {
    "DS-V3.2": 67584,
    "GLM-5.3": 67584,
    "GLM-5.3-Flash": 67584,
    "DS-V4.1-Flash": 65536,
    "Qwen3.8-Flash-Next": 65536,
}
# Where the filter accumulates in FP16, stated per case and not derived from the rule the kernels use.
FP16_ACC_FILTER = {
    ("DS-V3.2", 65536): False,
    ("DS-V3.2", 67584): True,
    ("GLM-5.3", 8192): True,
    ("GLM-5.3", 67584): True,
    ("GLM-5.3-Flash", 2048): True,
    ("DS-V4.1-Flash", 65536): True,
    ("Qwen3.8-Flash-Next", 16896): True,
    ("Qwen3.8-Flash-Next", 65536): True,
}


def _supported(model, precision):
    return precision[4:] != (torch.float16,) or model in FP16_ACC_KEYS


def _precision_id(p):
    qkv, math, logits, weights, *acc = p
    acc = f"-acc{str(acc[0])[6:]}" if acc else ""
    return f"{qkv}-{math or 'default'}-{str(logits)[6:]}-w{str(weights)[6:]}{acc}"


def _regular_fp8(model):
    return FP8_STRICT if model == "Kimi-K3.1-Pro" else FP8_DEFAULT


def _cases(full):
    cases = []

    def add(model, n, p, tag=""):
        suffix = "fp8" if p == FP8_DEFAULT else _precision_id(p)
        cases.append(pytest.param(model, n, p, id=f"{model}-N{n}{tag}-{suffix}"))

    for model, keys in REGIME_KEYS.items():
        if full:
            for p in PRECISIONS:
                if not _supported(model, p):
                    continue
                for n in keys:
                    add(model, n, p)
        else:
            start = 98304 if model == "Kimi-K3.1-Pro" else keys[0]
            for n in (start, keys[-1]):
                add(model, n, _regular_fp8(model))
            if model == "DS-V4.1-Flash":
                add(model, 33792, MXFP4_NATIVE_BF16)
            if model in FP16_ACC_KEYS:
                add(model, FP16_ACC_KEYS[model], FP16_ACC)
    for model, n in FP16_ACC_KEYS.items():
        if full or model in ("DS-V3.2", "GLM-5.3"):
            add(model, n, FP16_ACC_W32)
    if not full:
        # FP16 accumulation requested where the H64 filter keeps FP32.
        add("DS-V3.2", 65536, FP16_ACC)
    for model, keys in UNALIGNED_KEYS.items():
        precisions = (
            [p for p in PRECISIONS if p[0] == "fp8"] if full else [_regular_fp8(model)]
        )
        for p in precisions:
            if not _supported(model, p):
                continue
            for n in keys if full else keys[:1]:
                add(model, n, p, "-unaligned")
    return cases


_DISTRIBUTIONS = ["ramp", "ties", "constant", "negative", "hot"]


def _distribution_cases(full):
    def fp16(model, dist):
        n = FP16_ACC_KEYS[model]
        return pytest.param(
            model,
            n,
            FP16_ACC,
            dist,
            id=f"{model}-N{n}-{_precision_id(FP16_ACC)}-{dist}",
        )

    if not full:
        return [
            pytest.param(
                "DS-V3.2", 65536, FP8_DEFAULT, "ramp", id="DS-V3.2-N65536-ramp"
            ),
            fp16("DS-V3.2", "hot"),
            fp16("GLM-5.3-Flash", "ties"),
        ]
    cases = []
    for model, keys in REGIME_KEYS.items():
        n = keys[len(keys) // 2]
        for dist in _DISTRIBUTIONS:
            if model == "Qwen3.8-Flash-Next" and dist in ("ramp", "negative"):
                continue  # Qwen fixes unit key scales and constant positive weights
            cases.append(
                pytest.param(model, n, FP8_DEFAULT, dist, id=f"{model}-N{n}-{dist}")
            )
    for model in FP16_ACC_KEYS:
        for dist in _DISTRIBUTIONS:
            if model == "Qwen3.8-Flash-Next" and dist in ("ramp", "negative"):
                continue  # Qwen fixes unit key scales and constant positive weights
            cases.append(fp16(model, dist))
    return cases


def _live_extent_cases(full):
    def fp16(model):
        # The serving call shape: a K buffer planned for the longest context, a step
        # with a short context and fewer query rows than the chunk.
        n = REGIME_KEYS[model][-1]
        live_kv = min(n * PRESETS[model][2], 65536)
        return pytest.param(
            model,
            n,
            FP16_ACC,
            3001,
            live_kv,
            id=f"{model}-N{n}-{_precision_id(FP16_ACC)}-liveQ3001-liveKV{live_kv}",
        )

    if not full:
        return [
            pytest.param(
                "DS-V3.2",
                1048576,
                FP8_DEFAULT,
                5000,
                65536,
                id="DS-V3.2-N1048576-liveQ5000-liveKV65536",
            ),
            fp16("DS-V3.2"),
            fp16("GLM-5.3"),
        ]
    cases = [fp16(model) for model in FP16_ACC_KEYS]
    for model, keys in REGIME_KEYS.items():
        ratio = PRESETS[model][2]
        for n, live_q, live_kv in (
            (keys[-1], Q, max(Q, 65536)),
            (keys[len(keys) // 2], 3001, max(3001, keys[len(keys) // 2] * ratio // 2)),
        ):
            cases.append(
                pytest.param(
                    model,
                    n,
                    FP8_DEFAULT,
                    live_q,
                    live_kv,
                    id=f"{model}-N{n}-liveQ{live_q}-liveKV{live_kv}",
                )
            )
    return cases


# Precisions of the supplied-rows test: the FP8, MXFP8 and MXFP4 kernel families, FP32 and native head math.
SUPPLIED_PRECISIONS = [
    PRECISIONS[0],
    PRECISIONS[4],
    PRECISIONS[5],
    PRECISIONS[7],
    PRECISIONS[8],
]


def _supplied_rows_cases(full):
    cases = []

    def add(model, n, p, live_q, tag=""):
        suffix = "fp8" if p == FP8_DEFAULT else _precision_id(p)
        cases.append(
            pytest.param(
                model, n, p, live_q, id=f"{model}-N{n}{tag}-{suffix}-liveQ{live_q}"
            )
        )

    for model, keys in REGIME_KEYS.items():
        if model == "Kimi-K3.1-Pro":
            add(model, 98304, FP8_STRICT, 1000)
        elif not full:
            add(model, keys[-1], FP8_DEFAULT, 1000)
        if not full:
            add(model, keys[len(keys) // 2], PRECISIONS[7], 4096)
            continue
        for p in SUPPLIED_PRECISIONS:
            for n in keys:
                add(model, n, p, 1000)
        add(model, keys[len(keys) // 2], FP8_DEFAULT, 4096)
        add(model, keys[len(keys) // 2], PRECISIONS[7], 4096)
    # FP16 accumulation: one TP rank's share of a chunk, and a short last chunk.
    for model, n in FP16_ACC_KEYS.items():
        add(model, n, FP16_ACC, 4096)
        if full:
            add(model, n, FP16_ACC, 1000)
    if full:
        for model, keys in UNALIGNED_KEYS.items():
            for n in keys:
                add(model, n, _regular_fp8(model), 1000, "-unaligned")
    return cases


def pytest_generate_tests(metafunc):
    full = bool(metafunc.config.getoption("--full", default=False))
    if metafunc.function.__name__ == "test_return_topk_scores":
        metafunc.parametrize(
            "model,encoding,mode,dtype,role,weight,batch,long_context",
            _score_graph_cases(full),
            ids=_score_graph_param_id,
        )
    elif metafunc.function.__name__ == "test_selective_production_supplied_rows":
        metafunc.parametrize("model,n,precision,live_q", _supplied_rows_cases(full))
    elif metafunc.function.__name__ == "test_selective_production_geometry":
        metafunc.parametrize("model,n,precision", _cases(full))
    elif metafunc.function.__name__ == "test_selective_production_score_distributions":
        metafunc.parametrize(
            "model,n,precision,distribution", _distribution_cases(full)
        )
    elif metafunc.function.__name__ == "test_selective_production_live_extent":
        metafunc.parametrize(
            "model,n,precision,live_q,live_kv", _live_extent_cases(full)
        )
    elif (
        metafunc.function.__name__
        == "test_selective_production_fp16_acc_extreme_inputs"
    ):
        # Qwen3.8-Flash-Next uses unit-scale FP8 inputs (no 2**-9 Q rescale), so +-448 extreme inputs apply to the
        # 448 / amax presets only (generic H4 +-448 is covered by test_selective_production_fp16_acc_generic_h4).
        models = [m for m in sorted(FP16_ACC_KEYS) if m != "Qwen3.8-Flash-Next"]
        metafunc.parametrize("model", models if full else ["DS-V3.2", "GLM-5.3-Flash"])
    elif metafunc.function.__name__ == "test_selective_production_fp16_acc_recall":
        metafunc.parametrize(
            "model",
            sorted(FP16_ACC_KEYS)
            if full
            else ["DS-V3.2", "GLM-5.3-Flash", "Qwen3.8-Flash-Next"],
        )


def _block_scale(values, scale_bytes):
    """values [..., 128] float, scale_bytes [..., 4] UE8M0 -> values * 2**(s-127) per 32."""
    factor = torch.exp2(scale_bytes.float() - 127).repeat_interleave(32, dim=-1)
    return values * factor


class _Problem:
    """Inputs, decoded FP32 operands and an independent per-row oracle."""

    def __init__(
        self, model, n, precision, distribution="signed", seed=0, live_q=Q, live_kv=None
    ):
        heads, top_k, ratio = PRESETS[model]
        qkv, math, logits, wdtype, *acc = precision
        self.acc = acc[0] if acc else torch.float32
        # An H64 K buffer of at most 32 * top_k keys keeps FP32 accumulation.
        self.fp16_filter = self.acc == torch.float16 and (
            heads in (4, 32) or n > 32 * top_k
        )
        self.model, self.heads, self.top_k, self.ratio = model, heads, top_k, ratio
        # Capacity is n physical keys (n * ratio original tokens) and Q query rows; the plan
        # may describe a shorter live context and fewer live query rows.
        self.n, self.kv = n, n * ratio
        self.live_q = live_q
        self.live_kv = self.kv if live_kv is None else live_kv
        self.distribution = distribution
        assert self.live_q <= self.live_kv <= self.kv and 0 < self.live_q <= Q
        self.qkv, self.math, self.logits, self.wdtype = qkv, math, logits, wdtype
        self.qwen = model == "Qwen3.8-Flash-Next"
        g = torch.Generator(device="cuda").manual_seed(seed + 7919 * n + heads)
        dev = "cuda"
        self.q_scale = None
        if qkv == "mxfp4":
            self.q = torch.randint(
                0, 256, (Q, heads, 64), device=dev, dtype=torch.uint8, generator=g
            )
            self.k = torch.randint(
                0, 256, (n, 64), device=dev, dtype=torch.uint8, generator=g
            )
            qsb = torch.randint(
                125, 130, (Q, heads, 4), device=dev, dtype=torch.uint8, generator=g
            )
            self.k_scale = torch.randint(
                125, 130, (n, 4), device=dev, dtype=torch.uint8, generator=g
            )
            self.q_scale = qsb
            self.qf = _block_scale(_decode_fp4(self.q), qsb)
            self.kf = _block_scale(_decode_fp4(self.k), self.k_scale)
            self.kscale_f = torch.ones(n, device=dev)
        else:
            # Model-like magnitudes: E4M3 values ~N(0, 1), so native FP16 head sums stay finite.
            q = torch.randn((Q, heads, 128), device=dev, generator=g)
            k = torch.randn((n, 128), device=dev, generator=g)
            if distribution == "ties":
                k = k[torch.arange(n, device=dev) % 97]  # 97 distinct keys repeated
            elif distribution == "constant":
                k = k[:1].expand(n, 128).contiguous()  # every score in a row is equal
            elif distribution == "hot":
                k = k * 0.125
                hot = torch.randint(0, n, (max(1, n // 4096),), device=dev, generator=g)
                k[hot] *= 16.0  # a few keys dominate
            if self.acc == torch.float16 and not self.qwen:
                # Q of order 64, towards the range a 448 / amax producer fills: the filter multiplies its Q tiles by
                # 2**-9, which would leave values of order 1 with almost no precision. Qwen skips the Q rescale.
                q = q * 64.0
            self.q = q.to(torch.float8_e4m3fn)
            self.k = k.to(torch.float8_e4m3fn)
            if qkv == "mxfp8":
                qsb = torch.randint(
                    125, 130, (Q, heads, 4), device=dev, dtype=torch.uint8, generator=g
                )
                self.k_scale = torch.randint(
                    125, 130, (n, 4), device=dev, dtype=torch.uint8, generator=g
                )
                if distribution in ("ties", "constant"):
                    self.k_scale[:] = 127
                self.q_scale = qsb
                self.qf = _block_scale(self.q.float(), qsb)
                self.kf = _block_scale(self.k.float(), self.k_scale)
                self.kscale_f = torch.ones(n, device=dev)
            else:
                if distribution == "ramp":
                    scale = torch.linspace(
                        1e-3, 1.0, n, device=dev
                    )  # late keys dominate
                elif distribution in ("ties", "constant"):
                    scale = torch.full((n,), 0.5, device=dev)
                else:
                    scale = torch.exp2(
                        torch.randint(-3, 2, (n,), device=dev, generator=g).float()
                    )
                if self.qwen:
                    scale = torch.ones(n, device=dev)
                self.k_scale = scale
                self.kscale_f = scale
                self.qf, self.kf = self.q.float(), self.k.float()
        if self.qwen:
            w = torch.full((Q, heads), 128**-0.5, device=dev)
        elif distribution == "negative":
            w = -(torch.rand((Q, heads), device=dev, generator=g) + 0.01) * 0.1
        else:
            w = torch.randn((Q, heads), device=dev, generator=g) * 0.1
        self.weights = w.to(wdtype)
        rows = torch.arange(1, Q + 1, device=dev)
        self.ends = torch.where(
            rows <= self.live_q, (self.live_kv - self.live_q + rows) // ratio, 0
        )
        self.rows = self._sample_rows()
        self.oracle_cache = {}

    def _sample_rows(self):
        g = torch.Generator().manual_seed(self.n)
        live = self.live_q
        picks = {0, 1, live // 2, live - 1} | set(
            torch.randint(0, live, (SAMPLED_ROWS,), generator=g).tolist()
        )
        return sorted(picks)

    def wrapper(self):
        return FP8MQATopKWrapper(
            backend="cutedsl",
            num_heads=self.heads,
            top_k=self.top_k,
            compression_ratio=self.ratio,
            max_context_length=self.kv,
            max_chunk_size=Q,
            max_batch_size=1,
            device="cuda",
            qkv_dtype=self.qkv,
            math_mode=self.math,
            acc_dtype=self.acc,
            logits_dtype=self.logits,
            weights_dtype=self.wdtype,
            model_config=self.model
            if self.qwen or self.model == "Kimi-K3.1-Pro"
            else None,
        )

    def run_kwargs(self):
        return dict(k_scale=self.k_scale, q_scale=self.q_scale)

    def oracle(self, row):
        """Scores of one row in the comparison domain of the selected mode (cached)."""
        if row not in self.oracle_cache:
            self.oracle_cache[row] = self._oracle(row)
        return self.oracle_cache[row]

    def _oracle(self, row):
        end = int(self.ends[row])
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            qrow = self.qf[row]
            if self.fp16_filter and not self.qwen:
                # The FP16-accumulating filter reads Q times 2**-9, re-rounded to E4M3 (skipped for unit-scale Qwen).
                qrow = (qrow * 2.0**-9).to(torch.float8_e4m3fn).float() * 512.0
            dots = (qrow @ self.kf[:end].T).relu_()  # [H, end]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        w = self.weights[row].float()
        scale = self.kscale_f[:end]
        fp32 = (dots * w[:, None]).sum(0) * scale
        # Magnitude of the summed terms bounds the rounding error of reordered sums.
        mag = (dots * w.abs()[:, None]).sum(0) * scale.abs()
        math = self.math
        if math in ("native_bf16", "native_fp16"):
            dt = self.logits
            # FP8 dots reach the FP16 head math divided by 512 (FP32 accumulators: when they are packed;
            # FP16 accumulators: through the rescaled Q); unit-scale Qwen FP16 accumulation skips that rebalance.
            factor = (
                512
                if (
                    math == "native_fp16"
                    and self.qkv == "fp8"
                    and not (self.fp16_filter and self.qwen)
                )
                else 1
            )
            rd = (dots / factor).to(dt).double()
            rw = (w * factor).to(dt).double()
            chains = [
                torch.zeros(end, device="cuda", dtype=torch.float64) for _ in range(4)
            ]
            for h in range(self.heads):
                i = h % 4
                chains[i] = (rd[h] * rw[h] + chains[i]).to(dt).double()
            left = (chains[0] + chains[2]).to(dt).double()
            right = (chains[1] + chains[3]).to(dt).double()
            return ((left + right).to(dt).float() * scale).to(dt).float(), mag
        if self.logits != torch.float32:
            return fp32.to(self.logits).float(), mag
        return fp32, mag


def _check_structure(selected, problem):
    ends = problem.ends.long()
    count = ends.clamp(max=problem.top_k)
    live = torch.arange(problem.top_k, device="cuda")[None, :] < count[:, None]
    idx = selected.long()
    assert bool((((idx >= 0) & (idx < ends[:, None])) | ~live).all()), (
        "index out of range"
    )
    assert bool((idx[~live] == -1).all()), "rows must be padded with -1"
    ordered = torch.where(live, idx, torch.full_like(idx, -1)).sort(1).values
    assert not bool(
        ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
    ), "duplicate"


def _check_rows(selected, problem):
    """Sampled rows: the selected set is a TopK of the oracle (ties may swap)."""
    for row in problem.rows:
        scores, mag = problem.oracle(row)
        count = min(problem.top_k, scores.numel())
        if count == 0:
            continue  # no visible keys; the structural check covers the -1 row
        idx = selected[row, :count].long()
        picked = scores[idx].sort(descending=True).values
        top = scores.topk(count)
        best = top.values
        if problem.logits == torch.float32:
            torch.testing.assert_close(
                picked, best, atol=1e-4, rtol=1e-4, msg=lambda m: f"row {row}: {m}"
            )
            continue
        # Allow MMA rounding error at the cutoff. Every clearly higher score must be selected.
        eps = {torch.float16: 2.0**-10, torch.bfloat16: 2.0**-7}[problem.logits]
        native = problem.math in ("native_bf16", "native_fp16")
        kth = best[-1]
        tol = (4 if native else 2) * eps * float(
            mag[top.indices].max() if native else kth.abs()
        ) + 1e-6
        assert bool((picked >= kth - tol).all()), (
            f"row {row}: selection below the k-th score"
        )
        clearly = (scores > kth + tol).nonzero().flatten()
        missing = ~torch.isin(clearly, idx)
        assert not bool(missing.any()), (
            f"row {row}: {int(missing.sum())} clearly larger keys missing"
        )


def _check_fp16_acc(op, problem):
    """A valid TopK does not show that the filter accumulated in FP16: the native_fp16
    kernels return one too, and so does the exact recovery behind a filter that let too
    many keys through."""
    if problem.acc != torch.float16:
        return
    engine = op._capacity_plan._engine
    assert engine.fp16_acc == problem.fp16_filter
    expected = FP16_ACC_FILTER.get((problem.model, problem.n))
    assert expected is None or engine.fp16_acc == expected
    # FP16 accumulation runs on B200 and B300. On SM103 (B300), the H64 filter is
    # compiled with --gpu-arch sm_100f to avoid a ptxas sm_103a epilogue scheduling
    # regression while keeping identical 4-chain FP16 summation order across SM100/SM103.
    sm103 = torch.cuda.get_device_capability() == (10, 3)
    assert engine.filter_gpu_arch == (
        "sm_100f" if problem.fp16_filter and problem.heads == 64 and sm103 else None
    )
    # The exact recovery is for the few rows the filter cannot settle; it would also hide
    # a filter whose scores are wrong, so its share of the live rows is bounded (not for
    # the distributions built to force recovery). One task is a block of 128 / heads rows.
    if problem.distribution == "signed":
        recovered_rows = int(engine.recovery_queue[0]) * (128 // problem.heads)
        assert recovered_rows * 16 <= problem.live_q, (recovered_rows, problem.live_q)


def _run_and_check(problem, *, replay_change=True, repeats=3):
    op = problem.wrapper()
    qo = torch.tensor([0, problem.live_q], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, problem.live_kv], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    eager = op.run(
        problem.q, problem.weights, problem.k, **problem.run_kwargs()
    ).clone()
    torch.cuda.synchronize()
    assert op.error.item() == 0 and op.repair_error.item() == 0
    _check_structure(eager, problem)
    _check_rows(eager, problem)
    _check_fp16_acc(op, problem)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = op.run(problem.q, problem.weights, problem.k, **problem.run_kwargs())
    # Every replay is again a valid TopK; ties at the boundary may swap between replays.
    for _ in range(repeats):
        replayed.fill_(-7)  # poison: a replay that skips any row is caught
        graph.replay()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        _check_structure(replayed, problem)
        _check_rows(replayed, problem)
    if replay_change and not problem.qwen:
        # New query payload and weights through the captured graph.
        if problem.qkv == "mxfp4":
            problem.q.bitwise_xor_(0x11)
            problem.qf = _block_scale(_decode_fp4(problem.q), problem.q_scale)
        else:
            flipped = (-problem.q.float()).to(problem.q.dtype)
            problem.q.copy_(flipped)
            problem.qf = (
                problem.q.float()
                if problem.q_scale is None
                else _block_scale(problem.q.float(), problem.q_scale)
            )
        problem.weights.mul_(-1)
        problem.oracle_cache.clear()
        graph.replay()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        _check_structure(replayed, problem)
        _check_rows(replayed, problem)
    return op


def test_selective_production_geometry(model, n, precision):
    _blackwell()
    _run_and_check(_Problem(model, n, precision))


def test_selective_production_score_distributions(model, n, precision, distribution):
    """Skewed, tied, constant, all-negative and heavy-hitter scores force exact recovery paths."""
    _blackwell()
    _run_and_check(
        _Problem(model, n, precision, distribution=distribution),
        replay_change=False,
        repeats=2,
    )


def test_selective_production_live_extent(model, n, precision, live_q, live_kv):
    """Capacity-planned kernels (chosen for n keys and Q rows) on a shorter live step.

    Serving plans capacity for the longest context and the full chunk; a step may carry
    fewer query rows (the last chunk) and a much shorter context. Rows beyond the live
    query prefix must be -1; keys beyond the live context must never be selected.
    """
    _blackwell()
    _run_and_check(_Problem(model, n, precision, live_q=live_q, live_kv=live_kv))


def test_selective_production_supplied_rows(model, n, precision, live_q):
    """Alternate full and partial Q storage on one plan, including graph replay."""
    import copy

    _blackwell()
    problem = _Problem(model, n, precision, live_q=live_q)
    op = problem.wrapper()
    qo = torch.tensor([0, problem.live_q], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, problem.live_kv], device="cuda", dtype=torch.int32)
    q_scale = problem.q_scale

    def step(supplied, capture=False):
        op.plan(qo, kv, num_query_rows=supplied)
        view = copy.copy(problem)
        view.ends = problem.ends[:supplied]
        kwargs = dict(
            k_scale=problem.k_scale,
            q_scale=None if q_scale is None else q_scale[:supplied],
        )
        args = (problem.q[:supplied], problem.weights[:supplied], problem.k)
        selected = op.run(*args, **kwargs).clone()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        assert selected.shape == (supplied, problem.top_k)
        engine = getattr(op._capacity_plan, "_engine", None)
        if engine is not None and getattr(engine, "block_scores", None) is None:
            # The launch follows the step: K3 has one CTA per row of its output argument.
            k3_rows = {
                arg.shape[0]
                for arg in dict(engine.stages)["K3"].arguments.args
                if isinstance(arg, torch.Tensor)
                and arg.data_ptr() == engine.output.data_ptr()
            }
            assert k3_rows == {supplied}, (k3_rows, supplied)
        _check_structure(selected, view)
        _check_rows(selected, view)
        _check_fp16_acc(op, problem)
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed = op.run(*args, **kwargs)
            for _ in range(2):
                replayed.fill_(
                    -7
                )  # poison: a replay that skips any supplied row is caught
                graph.replay()
                torch.cuda.synchronize()
                assert op.error.item() == 0 and op.repair_error.item() == 0
                _check_structure(replayed, view)
                _check_rows(replayed, view)

    # live_q + 24: the supplied rows end inside a query block and leave inactive rows after the live prefix.
    plan = getattr(op, "_capacity_plan", None)

    def check_rows_past():
        # Rows past the live prefix, launched or not: -1 and no candidates.
        if plan is None or not plan._rows_bindable:
            return
        torch.cuda.synchronize()
        assert bool((plan._selected[live_q:] == -1).all())
        counts = getattr(plan._engine, "counts", None)
        assert counts is None or bool((counts[live_q:] == 0).all())

    for supplied, capture in (
        (Q, False),
        (live_q, True),
        (min(Q, live_q + 24), False),
        (Q, False),
        (live_q, False),
    ):
        step(supplied, capture)
        if supplied == Q:
            check_rows_past()

    if plan is None or not plan._rows_bindable:
        return
    # Replaying the full graph must preserve rows outside the shorter step.
    qo_full = torch.tensor([0, Q], device="cuda", dtype=torch.int32)
    full_args = (problem.q, problem.weights, problem.k)
    full_kwargs = dict(k_scale=problem.k_scale, q_scale=q_scale)
    op.plan(qo_full, kv, num_query_rows=Q)
    op.run(*full_args, **full_kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo_full, kv, num_query_rows=Q)
        op.run(*full_args, **full_kwargs)

    step(live_q)
    check_rows_past()
    graph.replay()
    torch.cuda.synchronize()
    assert bool((plan._selected[live_q:] != -1).any())
    step(live_q)
    check_rows_past()


def test_raw_h4_replay_with_nonmonotone_starts():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    rows, keys, top_k = 64, 8192, 512
    q = torch.ones(rows, 4, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.ones(keys, 128, device="cuda").to(q.dtype)
    scale = torch.ones(keys, device="cuda")
    scale[:top_k] = 2
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    op = ThrowawayTopK(
        q,
        k,
        torch.ones(rows, 4, device="cuda"),
        starts,
        torch.full_like(starts, keys),
        k_scale=scale,
        top_k=top_k,
        math_mode="native_fp16",
    )
    op.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run()
    expected = torch.arange(top_k, device="cuda", dtype=torch.int32)
    for offset in (256, 0):
        starts[0] = offset
        output.fill_(-2)
        graph.replay()
        assert torch.equal(output[1:].sort(dim=1).values, expected.expand(rows - 1, -1))
        assert ((output[0] >= offset) & (output[0] < keys)).all()


@pytest.mark.parametrize("rows,keys", [(16, 32768), (2048, 2048), (8192, 65536)])
def test_raw_publisher_visible_scores_and_scale_replay(rows, keys):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    q = torch.full((rows, 32, 64), 0x22, dtype=torch.uint8, device="cuda")
    k = torch.full_like(q[0, 0].expand(keys, -1), 0x22)
    qs = torch.full((rows, 32, 4), 124, dtype=torch.uint8, device="cuda")
    ks = torch.full((keys, 4), 124, dtype=torch.uint8, device="cuda")
    ends = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    native = keys == 65536
    dtype = torch.bfloat16 if native else torch.float32
    w = torch.ones(rows, 32, device="cuda", dtype=dtype)
    op = ThrowawayTopK(
        q,
        k,
        w,
        torch.zeros_like(ends),
        ends,
        q_scale=qs,
        k_scale=ks,
        top_k=512,
        logits_dtype=dtype,
        math_mode="native_bf16" if native else "relu_strict",
        compression_ratio=1,
        model_config="DS-V4.1-Flash",
        _filter_config={"publish_blocks": True},
        _score_ends=torch.full_like(ends, 512),
    )
    if native:
        order = [name for name, _ in op.stages]
        assert order.index("K3.blocks") < order.index("K3")
    op.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op.run()
    for start in (keys // 2, 0):
        ks.fill_(124)
        ks[start : start + keys // 2] = 126
        graph.replay()
        assert ((out >= start) & (out < start + keys // 2)).all()
        if keys > 16384:
            # The last visible block is mandatory, even if it has a low score.
            assert (op.candidate_blocks[:, -1] == keys // 8 - 1).all()
            ids = op.candidate_blocks[:, :-1]
            assert ((ids >= start // 8) & (ids < (start + keys // 2) // 8)).all()
        else:
            expected = torch.arange(keys // 8, device="cuda", dtype=torch.int32)
            assert (op.candidate_blocks[:, : len(expected)] == expected).all()
            assert (op.candidate_blocks[:, len(expected) :] == 2147483647).all()


def test_raw_candidate_rejects_misaligned_k():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    _, q, k, w, qs, ks, blocks, ends = _short_candidate_input(
        "relu_strict", torch.float32
    )
    shifted = torch.empty(k.numel() + 1, dtype=k.dtype, device=k.device)[1:].view_as(k)
    with pytest.raises(ValueError, match="16-byte aligned K"):
        ThrowawayTopK(
            q,
            shifted,
            w,
            torch.zeros_like(ends.int()),
            ends.int(),
            q_scale=qs,
            k_scale=ks,
            top_k=512,
            candidate_k_block_ids=blocks,
            candidate_valid_lens=ends.int(),
        )


def test_raw_publisher_rejects_mxfp8():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    _, q, k, w, qs, ks, _, ends = _short_candidate_input("relu_strict", torch.float32)
    q8 = torch.zeros((*q.shape[:2], 128), device="cuda", dtype=torch.float8_e4m3fn)
    k8 = torch.zeros((len(k), 128), device="cuda", dtype=q8.dtype)
    with pytest.raises(ValueError, match="publication does not support MXFP8"):
        ThrowawayTopK(
            q8,
            k8,
            w,
            torch.zeros_like(ends.int()),
            ends.int(),
            q_scale=qs,
            k_scale=ks,
            top_k=512,
            model_config="DS-V4.1-Flash",
            _filter_config={"publish_blocks": True},
        )


def test_candidate_reuses_previous_q_scale_storage():
    _blackwell()
    op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(
        "relu_strict", torch.float32
    )
    source = torch.empty_like(blocks)
    previous = source.view(torch.uint8).flatten()[: qs.numel()].view_as(qs)
    previous.copy_(qs)
    op.run(q, w, k, q_scale=previous, k_scale=ks, candidate_blocks=blocks)
    source.copy_(blocks)
    out = op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=source)
    _check_short_candidate(out, q, k, w, "relu_strict", ends)


@pytest.mark.parametrize("sort", [False, True])
def test_selective_native_fp16_nan_candidates_force_recovery(sort):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    rows, keys = 16, 16384
    q = torch.ones(rows, 64, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.ones(keys, 128, device="cuda").to(q.dtype)
    scales = torch.ones(keys, device="cuda")
    scales[::32] = torch.nan
    ends = torch.full((rows,), keys, device="cuda", dtype=torch.int32)
    op = ThrowawayTopK(
        q,
        k,
        torch.ones(rows, 64, device="cuda"),
        torch.zeros_like(ends),
        ends,
        k_scale=scales,
        top_k=512,
        model_config="DS-V4-Flash",
        math_mode="native_fp16",
        logits_dtype=torch.float16,
        sort=sort,
    )
    op.stages[0][1].run()
    op.thresholds.fill_(65504)
    for _, stage in op.stages[1:]:
        stage.run()
    assert (op.output >= 0).all() and (op.output < keys).all()
    assert (op.output % 32 != 0).all()
    assert op.recovery_queue[0].item() > 0
    ordered = op.output if sort else op.output.sort(1).values
    assert (ordered[:, 1:] != ordered[:, :-1]).all()


def test_deterministic_recovery_pads_short_row():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    rows, keys, top_k = 16, 16384, 512
    q = torch.ones(rows, 64, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.ones(keys, 128, device="cuda").to(q.dtype)
    scales = torch.ones(keys, device="cuda")
    scales[35] = torch.nan
    ends = torch.full((rows,), keys, device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(ends)
    starts[0], ends[0] = 32, 32 + top_k - 1
    op = ThrowawayTopK(
        q,
        k,
        torch.ones(rows, 64, device="cuda"),
        starts,
        ends,
        k_scale=scales,
        top_k=top_k,
        model_config="DS-V4-Flash",
        math_mode="native_fp16",
        logits_dtype=torch.float16,
        deterministic=True,
    )
    op.run()
    op.recovery_queue.zero_()
    op.recovery_queue[0] = 1
    op.recovery_counters.zero_()
    op.counts[0] = 0
    op.output[0].fill_(-2)
    dict(op.stages)["K4"].run()
    expected = torch.arange(32, 32 + top_k, device="cuda", dtype=torch.int32)
    expected[-1] = -1
    assert torch.equal(op.output[0], expected)


@pytest.mark.parametrize(
    "model,heads,k,ratio",
    [
        ("Kimi-K3.1-Pro", 32, 2048, 1),
        ("DS-V4.1-Flash", 32, 512, 2),
        ("DS-V3.2", 64, 2048, 1),
        ("GLM-5.3", 32, 2048, 1),
        ("GLM-5.3-Flash", 32, 512, 4),
        ("DS-V4-Flash", 64, 512, 4),
        ("DS-V4-Pro", 64, 1024, 4),
        ("Qwen3.8-Flash-Next", 4, 512, 4),
    ],
)
@pytest.mark.parametrize("logits_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("keys", [8192, 16384])
@pytest.mark.parametrize("sort", [False, True])
def test_deterministic_token_selection(
    model, heads, k, ratio, logits_dtype, keys, sort
):
    _blackwell()
    rows = 64
    q = torch.ones(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.full((rows, heads), 128**-0.5, device="cuda")
    key = torch.zeros(keys, 128, device="cuda")
    # K+1 equal cutoff keys and one larger key, spanning multiple producer banks.
    ties = torch.arange(k + 1, device="cuda") * 3
    key[ties] = 1
    key[-128] = 2
    key = key.to(q.dtype)
    scales = torch.ones(keys, device="cuda")
    op = FP8MQATopKWrapper(
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        num_heads=heads,
        top_k=k,
        compression_ratio=ratio,
        model_config=model,
        math_mode="relu_strict",
        logits_dtype=logits_dtype,
        deterministic=True,
        sort=sort,
    )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    expected = (
        torch.cat((ties[: k - 1], ties.new_tensor([keys - 128])))
        .to(torch.int32)
        .expand(rows, -1)
    )

    def selected():
        return output if sort else output.sort(dim=-1).values

    output = op.run(q, weights, key, k_scale=scales)
    assert torch.equal(selected(), expected)
    engine = op._capacity_plan._engine
    for threshold in (1.0, float("inf")):
        engine.stages[0][1].run()
        engine.thresholds[:rows].fill_(threshold)
        for _, stage in engine.stages[1:]:
            stage.run()
        assert torch.equal(selected(), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run(q, weights, key, k_scale=scales)
    for _ in range(4):
        graph.replay()
        assert torch.equal(selected(), expected)
    key.view(torch.uint8).zero_()
    graph.replay()
    assert torch.equal(
        selected(), torch.arange(k, device="cuda", dtype=torch.int32).expand(rows, -1)
    )
    higher = 3 * torch.arange(k - 1, device="cuda") + 1
    cutoff_ties = higher.new_tensor([2, 17, 3 * k + 7])
    values = torch.zeros(keys, device="cuda")
    values[higher] = 2
    values[cutoff_ties] = 1
    key.copy_(values[:, None].expand_as(key).to(key.dtype))
    expected = torch.cat((higher, cutoff_ties[:1])).sort().values.int().expand(rows, -1)
    for _ in range(2):
        graph.replay()
        assert torch.equal(selected(), expected)
    if model == "Kimi-K3.1-Pro":
        scales[17] = 1.0001
        winner = 17 if logits_dtype == torch.float32 else 2
        expected = torch.cat((higher, higher.new_tensor([winner]))).sort().values.int()
        graph.replay()
        assert torch.equal(selected(), expected.expand(rows, -1))


@pytest.mark.parametrize("role", ["publisher", "consumer"])
@pytest.mark.parametrize(
    "math_mode,logits",
    [
        ("relu_strict", torch.float32),
        ("native_bf16", torch.bfloat16),
        ("native_bf16", torch.float16),
    ],
)
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_deterministic_candidate_layers(role, math_mode, logits, sort, deterministic):
    _blackwell()
    rows, keys = 16, 32768
    q = torch.zeros(rows, 32, 64, dtype=torch.uint8, device="cuda")
    key = torch.zeros(keys, 64, dtype=torch.uint8, device="cuda")
    qs = torch.full((rows, 32, 4), 127, dtype=torch.uint8, device="cuda")
    ks = torch.full((keys, 4), 127, dtype=torch.uint8, device="cuda")
    weights = torch.ones(rows, 32, device="cuda", dtype=torch.bfloat16)
    consumer = role == "consumer"
    op = FP8MQATopKWrapper(
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        logits_dtype=logits,
        weights_dtype=weights.dtype,
        math_mode=math_mode,
        model_config="DS-V4.1-Flash",
        publish_candidate_blocks=not consumer,
        candidate_capacity=2048 if consumer else 0,
        deterministic=deterministic,
        sort=sort,
    )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    latest = (keys - rows + torch.arange(rows, device="cuda", dtype=torch.int32)) // 8
    kwargs = dict(q_scale=qs, k_scale=ks)
    slots = torch.arange(512, device="cuda", dtype=torch.int32)
    if consumer:
        blocks = (2 * torch.arange(2048, device="cuda", dtype=torch.int32)).repeat(
            rows, 1
        )
        blocks[:, -1] = latest
        kwargs["candidate_blocks"] = blocks
        slots = slots // 8 * 16 + slots % 8
    op.run(q, weights, key, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.run(q, weights, key, **kwargs)
    for _ in range(4):
        graph.replay()
        tokens = output if sort else output.sort(dim=-1).values
        assert (tokens[:, 1:] > tokens[:, :-1]).all()
        if deterministic:
            assert torch.equal(tokens, slots.expand(rows, -1))
        else:
            assert (tokens >= 0).all()
            assert (
                tokens <= (keys - rows + torch.arange(rows, device="cuda"))[:, None]
            ).all()
            if consumer:
                block_ids = tokens // 8
                pos = torch.searchsorted(blocks, block_ids).clamp_max(
                    blocks.size(1) - 1
                )
                assert torch.equal(blocks.gather(1, pos), block_ids)
        if not consumer:
            expected = torch.arange(2048, device="cuda", dtype=torch.int32).repeat(
                rows, 1
            )
            expected[:, -1] = latest
            published = op.candidate_blocks
            assert (published[:, 1:] > published[:, :-1]).all()
            assert torch.equal(published[:, -1], latest)
            if deterministic:
                assert torch.equal(published, expected)
            assert torch.equal(
                op.candidate_valid_lens,
                16384
                - (
                    7
                    - (
                        keys
                        - rows
                        + torch.arange(rows, device="cuda", dtype=torch.int32)
                    )
                    % 8
                ),
            )
        assert op.repair_error.item() == 0


@pytest.mark.parametrize("logits", [torch.float32, torch.bfloat16])
def test_deterministic_consumer_nan_ties_at_negative_infinity(logits):
    """NaN-scaled keys rank with -inf, as in full-domain scoring; ties go by index."""
    _blackwell()
    rows, keys = 16, 32768
    one, six = 2, 7  # E2M1 codes for 1.0 and 6.0
    q = torch.zeros(rows, 32, 64, dtype=torch.uint8, device="cuda")
    q[:, :, (0, 16, 32, 48)] = one
    qs = torch.full((rows, 32, 4), 127, dtype=torch.uint8, device="cuda")
    weights = -torch.ones(rows, 32, device="cuda", dtype=torch.bfloat16)
    block = torch.arange(keys, device="cuda") // 8
    finite = block % 128 == 0
    nan = ~finite & (block < 3584)
    key = torch.zeros(keys, 64, dtype=torch.uint8, device="cuda")
    key[:, (0, 16, 32, 48)] = torch.where(finite, one, six).to(torch.uint8)[:, None]
    ks = torch.full((keys, 4), 127, dtype=torch.uint8, device="cuda")
    ks[nan] = 255  # E8M0 NaN scale: NaN score.
    ks[~finite & ~nan] = 254  # Overflowing dot, negative weights: -inf score.
    op = FP8MQATopKWrapper(
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        logits_dtype=logits,
        weights_dtype=weights.dtype,
        math_mode="relu_strict",
        model_config="DS-V4.1-Flash",
        candidate_capacity=2048,
        deterministic=True,
        sort=True,
    )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    latest = (keys - rows + torch.arange(rows, device="cuda", dtype=torch.int32)) // 8
    blocks = (2 * torch.arange(2048, device="cuda", dtype=torch.int32)).repeat(rows, 1)
    blocks[:, -1] = latest
    out = op.run(q, weights, key, q_scale=qs, k_scale=ks, candidate_blocks=blocks)
    # 256 finite slots (blocks 0, 128, ...) win; the remaining 256 are the
    # lowest-index NaN slots, which tie with every -inf slot.
    tokens = (blocks[0, :, None] * 8 + torch.arange(8, device="cuda")).flatten()
    winners = torch.cat((tokens[finite[tokens]], tokens[nan[tokens]][:256]))
    expected = winners.sort().values.int().expand(rows, -1)
    assert torch.equal(out, expected)
    # A forced -inf cutoff publishes every live slot and must agree.
    engine = op._capacity_plan._engine
    split = [name for name, _ in engine.stages].index("K2")
    for _, stage in engine.stages[:split]:
        stage.run()
    engine.thresholds[:rows].fill_(float("-inf"))
    for _, stage in engine.stages[split:]:
        stage.run()
    assert torch.equal(out, expected)
    assert op.repair_error.item() == 0


@pytest.mark.parametrize(
    "dtype,blocks",
    [
        (torch.float32, 8192),
        (torch.float32, 3057),
        (torch.float16, 3057),
        (torch.bfloat16, 3057),
    ],
)
def test_deterministic_block_publication_mixed_scores(dtype, blocks):
    _blackwell()
    import cutlass
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.candidate_publication import (
        compile_block_selector,
    )

    rows = 12
    rng = torch.Generator(device="cuda").manual_seed(8173)
    scores = torch.randn(rows, blocks, generator=rng, dtype=dtype, device="cuda")
    scores[:, ::3] = torch.nan
    scores[:, 1::5] = -torch.inf
    starts = torch.arange(rows, dtype=torch.int32, device="cuda") % 2 * 32
    ends = torch.arange(rows, dtype=torch.int32, device="cuda") * 4017 + 16387
    ends.clamp_max_(blocks * 8)
    output = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)
    lengths = torch.empty_like(ends)
    score_type = {
        torch.float32: cutlass.Float32,
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
    }[dtype]
    select = compile_block_selector(score_type, blocks, deterministic=True)
    select(scores, ends, output, lengths, starts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(scores, ends, output, lengths, starts)
    for i in range(2):
        if i:
            scores.round_()
        expected = []
        for row, (start, end) in enumerate(
            zip(starts.tolist(), ends.tolist(), strict=True)
        ):
            first, last = start // 8, (end - 1) // 8
            ordinary = scores[row, first:last].nan_to_num(
                nan=-torch.inf, neginf=-torch.inf
            )
            winners = ordinary.argsort(descending=True, stable=True)[:2047] + first
            expected.append(
                torch.cat((winners.sort().values, winners.new_tensor([last])))
            )
        reference = torch.stack(expected).int()
        for _ in range(4):
            graph.replay()
            assert torch.equal(output, reference)


def test_deterministic_sparse_recovery_partial_vectors():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sparse.compile import (
        compile_call,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sparse.deterministic import (
        QueuedSelector,
    )

    sizes = [0, 511, 512, 513, 1026, 4095, 16384]
    rng = torch.Generator(device="cuda").manual_seed(913)
    scores = torch.randn(len(sizes), 16384, generator=rng, device="cuda").bfloat16()
    scores.round_()
    scores[:, ::7] = torch.nan
    scores[:, 1::11] = -torch.inf
    ends = torch.tensor(sizes, dtype=torch.int32, device="cuda")
    block_ids = (2 * torch.arange(2048, device="cuda", dtype=torch.int32)).repeat(
        len(sizes), 1
    )
    output = torch.empty(len(sizes), 512, device="cuda", dtype=torch.int32)
    queue = ends.new_tensor([len(sizes), *range(len(sizes))])
    hints = torch.zeros_like(ends, dtype=torch.float32)
    args = scores, ends, torch.empty_like(ends), block_ids, output, output, hints, queue
    sms = torch.cuda.get_device_properties(scores.device).multi_processor_count
    run = compile_call(QueuedSelector, args, pdl=False, sms=sms)
    run(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(*args)
    reference = torch.full_like(output, -1)
    for row, size in enumerate(sizes):
        values = scores[row, :size].float()
        values = torch.where(values.isnan(), -torch.inf, values)
        slots = values.argsort(descending=True, stable=True)[:512].sort().values
        reference[row, : len(slots)] = (slots // 8 * 16 + slots % 8).int()
    for hint in (1.0, -1.0e30, torch.inf):
        hints.fill_(hint)
        graph.replay()
        assert torch.equal(output, reference)


@pytest.mark.parametrize(
    "model,heads,k,ratio",
    [("DS-V3.2", 64, 2048, 1), ("GLM-5.3-Flash", 32, 512, 4)],
)
@pytest.mark.parametrize("logits", [torch.float32, torch.float16])
@pytest.mark.parametrize("sort", [False, True])
def test_deterministic_nan_and_negative_infinity_cutoff(
    model, heads, k, ratio, logits, sort
):
    _blackwell()
    rows, keys = 64, 8192
    q = torch.ones((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    key = torch.ones((keys, 128), device="cuda").to(q.dtype)
    weights = torch.ones((rows, heads), device="cuda")
    scales = torch.full((keys,), torch.nan, device="cuda")
    scales[1 : 3 * (k + 1) : 3] = -torch.inf
    scales[-256:-248] = 1.0

    op = FP8MQATopKWrapper(
        device="cuda",
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        num_heads=heads,
        top_k=k,
        compression_ratio=ratio,
        model_config=model,
        logits_dtype=logits,
        math_mode="relu_strict",
        deterministic=True,
        sort=sort,
    )
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, keys * ratio], device="cuda", dtype=torch.int32),
    )
    expected = torch.cat(
        (torch.arange(k - 8), torch.arange(keys - 256, keys - 248))
    ).to(device="cuda", dtype=torch.int32)
    out = op.run(q, weights, key, k_scale=scales)
    assert torch.equal(
        out if sort else out.sort(dim=-1).values, expected.expand(rows, -1)
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op.run(q, weights, key, k_scale=scales)
    scales[::3] = -torch.inf
    scales[-256:-248] = 1.0
    for _ in range(3):
        graph.replay()
        assert torch.equal(
            out if sort else out.sort(dim=-1).values, expected.expand(rows, -1)
        )


@pytest.mark.parametrize("k", [512, 1024, 2048])
@pytest.mark.parametrize("words_per_thread", [0, 1, 3, 8])
def test_output_sort_preserves_padding(k, words_per_thread):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.deterministic import (
        compile_output_sort,
    )

    capacity = words_per_thread * 8192 if words_per_thread else 1048576
    keys = torch.randperm(capacity - 1, device="cuda", dtype=torch.int32)[:k].clone()
    keys[0] = capacity - 1
    inputs = keys.repeat(4, 1)
    inputs[1, ::3] = -1
    inputs[2].fill_(-1)
    inputs[3, 1:] = -1
    ids = inputs.clone()
    fn = compile_output_sort(k, words_per_thread)
    fn(ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(ids)
    for data in (inputs, inputs.flip((1,))):
        ids.copy_(data)
        graph.replay()
        expected = data.masked_fill(data < 0, 0x7FFFFFFF).sort(dim=-1).values
        expected.masked_fill_(expected == 0x7FFFFFFF, -1)
        assert torch.equal(ids, expected)


@pytest.mark.parametrize("sort", [False, True])
def test_output_sort_with_unrestricted_ties(sort):
    _blackwell()
    rows, keys, k = 64, 8192, 2048
    q = torch.ones(rows, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.ones(rows, 32, device="cuda")
    scales = torch.ones(keys, device="cuda")
    vec = torch.zeros(keys, 128, device="cuda")
    vec[: 3 * k : 3] = 1
    vec[1] = 2
    key = vec.to(q.dtype)
    op = FP8MQATopKWrapper(
        device="cuda",
        max_context_length=keys,
        max_chunk_size=2 * rows,
        max_batch_size=1,
        num_heads=32,
        top_k=k,
        model_config="Kimi-K3.1-Pro",
        logits_dtype=torch.float32,
        math_mode="relu_strict",
        sort=sort,
    )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op.plan(qo, kv, num_query_rows=rows)
    op.run(q, weights, key, k_scale=scales)
    assert op._capacity_plan._rows_bindable
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = op.run(q, weights, key, k_scale=scales)
    for _ in range(3):
        graph.replay()
        ids = selected if sort else selected.sort(dim=-1).values
        assert (ids[:, 1:] > ids[:, :-1]).all()
        assert ((ids == 1).sum(dim=-1) == 1).all()
        assert ((ids == 1) | ((ids >= 0) & (ids < 3 * k) & (ids % 3 == 0))).all()


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize(
    "model,role",
    [
        ("DS-V3.2", "ordinary"),
        ("Kimi-K3.1-Pro", "ordinary"),
        ("GLM-5.3", "ordinary"),
        ("Qwen3.8-Flash-Next", "ordinary"),
        ("GLM-5.3-Flash", "ordinary"),
        ("DS-V4-Flash", "ordinary"),
        ("DS-V4-Pro", "ordinary"),
        ("DS-V4.1-Flash", "ordinary"),
        ("DS-V4.1-Flash", "publisher"),
        ("DS-V4.1-Flash", "consumer"),
    ],
)
def test_packed_prefill_independent_requests(model, role, batch):
    """Check all rows against a closed-form score order for each request."""
    _blackwell()
    from flashinfer.experimental.attn_scores.indexer_config import MODEL_CONFIGS

    heads, dim, k, ratio = MODEL_CONFIGS[model]
    block_scaled = model == "DS-V4.1-Flash"
    if role != "ordinary":
        ratio = 1
    rows = 8192
    q_lens = [2049, 3070, 3073] if batch == 3 else [rows // batch] * batch
    kv_lens = [49152, 45056, 40960] if batch == 3 else [49152] * batch
    if batch == 3 and role in ("publisher", "consumer"):
        kv_lens[0] -= 3
        kv_lens[2] += 3
    device = "cuda"
    # Distinct query and key combinations select a different high-scoring
    # residue class in each request. Within each class indices break ties.
    qs = ks = None
    q_parts, key_parts = [], []
    ends_parts = []
    for r, (m, length) in enumerate(zip(q_lens, kv_lens, strict=True)):
        n = length // ratio
        ends_parts.append((length - m + torch.arange(1, m + 1, device=device)) // ratio)
        if block_scaled:
            query = torch.zeros((m, heads, dim // 2), dtype=torch.uint8, device=device)
            key = torch.zeros((n, dim // 2), dtype=torch.uint8, device=device)
            query[:, :, r] = 2  # MXFP4 low nibble 1.0.
        else:
            query = torch.zeros((m, heads, dim), device=device, dtype=torch.float16)
            key = torch.zeros((n, dim), device=device, dtype=torch.float16)
            query[:, :, r] = 1
        values = (torch.arange(n, device=device) + r) % 4
        key[:, r] = (2 * values if block_scaled else values).to(key.dtype)
        q_parts.append(query if block_scaled else query.to(torch.float8_e4m3fn))
        key_parts.append(key if block_scaled else key.to(torch.float8_e4m3fn))
    q, keys = torch.cat(q_parts), torch.cat(key_parts)
    w = torch.full((rows, heads), 128**-0.5, device=device)
    if block_scaled:
        qs = torch.full((rows, heads), 0x7F7F7F7F, device=device, dtype=torch.int32)
        ks = torch.full((len(keys), 4), 127, device=device, dtype=torch.uint8)
    else:
        ks = torch.ones(len(keys), device=device)
    op = FP8MQATopKWrapper(
        device=device,
        num_heads=heads,
        top_k=k,
        compression_ratio=ratio,
        max_context_length=max(kv_lens),
        max_chunk_size=rows,
        max_batch_size=batch,
        model_config=model,
        qkv_dtype="mxfp4" if block_scaled else "fp8",
        math_mode="relu_strict",
        deterministic=True,
        sort=True,
        publish_candidate_blocks=role == "publisher",
        candidate_capacity=2048 if role == "consumer" else 0,
    )

    def prefix(lengths):
        return torch.tensor([0, *lengths], device=device).cumsum(0, dtype=torch.int32)

    op.plan(prefix(q_lens), prefix(kv_lens))
    opts = dict(k_scale=ks, q_scale=qs)
    ends = torch.cat(ends_parts)
    if role == "consumer":
        latest = (ends - 1) // 8
        first = (latest + 1 - 2048).clamp_min(0)
        ids = first[:, None] + torch.arange(2048, device=device)
        opts["candidate_blocks"] = ids.masked_fill(
            ids > latest[:, None], 2147483647
        ).int()
    op.run(q, w, keys, **opts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op.run(q, w, keys, **opts)
    graph.replay()
    # Every visible domain here has at least K keys of the best class.
    for r, (part, local_ends) in enumerate(
        zip(result.split(q_lens), ends_parts, strict=True)
    ):
        base = (
            ((local_ends + 7) // 8 - 2048).clamp_min(0) * 8
            if role == "consumer"
            else torch.zeros_like(local_ends)
        )
        expected = base[:, None] + (3 - r) % 4 + 4 * torch.arange(k, device=device)
        assert (expected[:, -1] < local_ends).all()
        assert torch.equal(part, expected.int())
    if role == "publisher":
        # Every block has the same maximum. A partial last block is mandatory.
        latest = (ends - 1) // 8
        prefix_count = ((ends + 7) // 8).clamp(max=2048)
        expected = torch.arange(2048, device=device).expand(rows, -1).clone()
        expected.scatter_(1, (prefix_count - 1)[:, None], latest[:, None])
        expected.masked_fill_(
            torch.arange(2048, device=device) >= prefix_count[:, None], 2147483647
        )
        assert torch.equal(op.candidate_blocks, expected.int())
        lens = 8 * (prefix_count - 1) + (ends - 1) % 8 + 1
        assert torch.equal(op.candidate_valid_lens, lens.int())
    assert op.error.item() == op.repair_error.item() == 0


@pytest.mark.parametrize(
    "model,heads,context,weights_dtype",
    [
        ("GLM-5.3-Flash", 32, 4096, torch.float32),
        ("GLM-5.3-Flash", 32, 65536, torch.float32),
        ("GLM-5.3-Flash", 32, 262144, torch.float32),
        ("Qwen3.8-Flash-Next", 4, 65536, torch.float32),
        ("Qwen3.8-Flash-Next", 4, 65536, torch.bfloat16),
    ],
)
def test_packed_prefill_ragged_replay(model, heads, context, weights_dtype):
    _blackwell()
    torch.manual_seed(12)
    ratio = 4
    rows, storage, top_k = 8, context // 2, 512
    k = torch.randn((storage, 128), device="cuda").to(torch.float8_e4m3fn)
    q = torch.randn((rows, heads, 128), device="cuda").to(k.dtype)
    w = torch.rand((rows, heads), device="cuda", dtype=weights_dtype)
    scale = torch.rand(storage, device="cuda")
    if heads == 4:
        w.fill_(128**-0.5)
        scale.fill_(1)
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config=model,
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        max_context_length=context,
        max_chunk_size=max(256 // heads, rows),
        max_batch_size=3,
        math_mode="relu_strict",
        deterministic=heads == 4,
        weights_dtype=weights_dtype,
    )
    qo = torch.tensor([0, 3, 3, 8], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, 2387, 2454, 5285], device="cuda", dtype=torch.int32)
    op.plan(qo, kv, num_query_rows=rows)
    op.run(q, w, k, k_scale=scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv, num_query_rows=rows)
        indices = op.run(q, w, k, k_scale=scale)
    for ql, kl in (([3, 0, 5], [2387, 67, 2831]), ([0, 2, 4], [0, 2855, 2449])):
        kl = [n * (context // 4096) for n in kl]
        qo[1:].copy_(torch.tensor(ql, device="cuda").cumsum(0))
        kv[1:].copy_(torch.tensor(kl, device="cuda").cumsum(0))
        graph.replay()
        _check_selection(
            indices[: sum(ql)], _rows(q, w, k, scale, ql, kl, ratio), top_k
        )
        assert (indices[sum(ql) :] == -1).all()
        assert op.error.item() == op.repair_error.item() == 0
    kv[1] = -1
    graph.replay()
    assert op.error.item() & 2
    assert (indices == -1).all()
    kv[1] = 0
    graph.replay()
    assert op.error.item() == 0
    _check_selection(indices[: sum(ql)], _rows(q, w, k, scale, ql, kl, ratio), top_k)

    if heads == 4:
        good = indices.clone()
        # The first request is empty. Only the request owning the bad input fails.
        for tensor, offset, invalid in ((w, 2, 0.0), (scale, 0, 2.0)):
            saved = tensor[offset].clone()
            tensor[offset] = invalid
            graph.replay()
            assert op.repair_error.item() & 16
            first, last = (2, 6) if tensor is w else (0, 2)
            assert (indices[first:last] == -1).all()
            for result, reference in (
                (indices[:first], good[:first]),
                (indices[last:], good[last:]),
            ):
                assert torch.equal(result.sort().values, reference.sort().values)
            tensor[offset] = saved
            graph.replay()
            assert op.repair_error.item() == 0
            assert torch.equal(indices.sort().values, good.sort().values)


def test_packed_prefill_pool_rebinding():
    _blackwell()
    torch.manual_seed(18)
    rows, heads, n = 16, 32, 16384
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config="GLM-5.3-Flash",
        num_heads=heads,
        top_k=512,
        compression_ratio=4,
        max_context_length=n * 4,
        max_chunk_size=rows,
        max_batch_size=4,
        math_mode="relu_strict",
        logits_dtype=torch.float32,
    )
    q = torch.randn(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.rand(rows, heads, device="cuda")
    keys = [torch.randn(n * 4, 128, device="cuda").to(q.dtype) for _ in range(2)]
    scales = [torch.rand(n * 4, device="cuda") for _ in keys]
    outputs = [torch.empty(rows, 512, device="cuda", dtype=torch.int32) for _ in keys]
    qo = torch.zeros(5, dtype=torch.int32, device="cuda")
    kv = torch.zeros_like(qo)
    op.plan(qo, kv, num_query_rows=rows)
    for k, scale, out in zip(keys, scales, outputs, strict=True):
        op.run_scaled(q, (k, scale), weights, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv, num_query_rows=rows)
        for k, scale, out in zip(keys, scales, outputs, strict=True):
            op.run_scaled(q, (k, scale), weights, out=out)
    for ql, kl in (
        ([4, 4, 4, 4], [7000, 10000, 9000, 8000]),
        ([0, 8, 3, 5], [0, 12000, 8000, 11000]),
    ):
        qo[1:].copy_(torch.tensor(ql, device="cuda").cumsum(0))
        kv[1:].copy_(torch.tensor(kl, device="cuda").cumsum(0))
        graph.replay()
        for k, scale, out in zip(keys, scales, outputs, strict=True):
            reference = _rows(q, weights, k, scale, ql, kl, 4)
            _check_selection(out, reference, 512)
            _check_selection(op.run(q, weights, k, k_scale=scale), reference, 512)
        assert op.error.item() == op.repair_error.item() == 0
    graph.replay()
    assert op.repair_error.item() == 0


@pytest.mark.parametrize("pool_capacity", [2304, 65536])
def test_packed_candidate_pipeline_replay(pool_capacity):
    _blackwell()
    torch.manual_seed(14)
    rows, n = 32, 2304
    options = dict(
        device="cuda",
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        max_context_length=pool_capacity,
        max_chunk_size=rows,
        max_batch_size=2,
        qkv_dtype="mxfp4",
        logits_dtype=torch.bfloat16,
        weights_dtype=torch.bfloat16,
        math_mode="native_bf16",
        deterministic=True,
        sort=True,
    )
    publisher = FP8MQATopKWrapper(**options, publish_candidate_blocks=True)
    consumer = FP8MQATopKWrapper(**options, candidate_capacity=2048)
    q = torch.randint(256, (rows, 32, 64), device="cuda", dtype=torch.uint8)
    keys = torch.randint(256, (2 * pool_capacity, 64), device="cuda", dtype=torch.uint8)
    qs = torch.full((rows, 32), 0x7C7C7C7C, device="cuda", dtype=torch.int32)
    ks = torch.full((2 * pool_capacity, 4), 124, device="cuda", dtype=torch.uint8)
    w = torch.rand((rows, 32), device="cuda", dtype=torch.bfloat16)
    qo = torch.tensor([0, 16, 32], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, n - 5, 2 * n - 8], device="cuda", dtype=torch.int32)
    publisher.plan(qo, kv)
    consumer.plan(qo, kv)
    publisher.run(q, w, keys, k_scale=ks, q_scale=qs)
    consumer.run(
        q, w, keys, k_scale=ks, q_scale=qs, candidate_blocks=publisher.candidate_blocks
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publisher.plan(qo, kv)
        consumer.plan(qo, kv)
        dense = publisher.run(q, w, keys, k_scale=ks, q_scale=qs)
        sparse = consumer.run(
            q,
            w,
            keys,
            k_scale=ks,
            q_scale=qs,
            candidate_blocks=publisher.candidate_blocks,
        )
    single = FP8MQATopKWrapper(
        **(options | dict(max_batch_size=1)), candidate_capacity=2048
    )
    local_k = torch.empty_like(keys[:pool_capacity])
    local_s = torch.empty_like(ks[:pool_capacity])
    prefix = torch.arange(2, device="cuda", dtype=torch.int32)
    block_ids = torch.arange(2048, device="cuda", dtype=torch.int32)
    for split, first_kv in ((0, n - 5), (5, n), (16, n - 5)):
        qo[1] = split
        kv[1] = first_kv
        graph.replay()
        pointers = consumer._capacity_plan._packed_kv_addresses
        assert int(pointers[0]) == (keys.data_ptr() if first_kv % 8 == 0 else 0)
        assert torch.equal(dense, sparse)
        assert (sparse >= 0).all()
        for op in (publisher, consumer):
            assert op.error.item() == op.repair_error.item() == 0
        for qb, qe, kb, ke in (
            (0, split, 0, first_kv),
            (split, rows, first_kv, 2 * n - 8),
        ):
            count, length = qe - qb, ke - kb
            if count == 0:
                continue
            local_k[:length].copy_(keys[kb:ke])
            local_s[:length].copy_(ks[kb:ke])
            ends = length - count + torch.arange(1, count + 1, device="cuda")
            blocks = torch.where(block_ids * 8 < ends[:, None], block_ids, 2147483647)
            single.plan(prefix * count, prefix * length, num_query_rows=count)
            ref = single.run(
                q[qb:qe],
                w[qb:qe],
                local_k,
                k_scale=local_s,
                q_scale=qs[qb:qe],
                candidate_blocks=blocks,
            )
            assert torch.equal(ref, sparse[qb:qe])
    for affected in ([0], [17], [0, 17]):
        bad = publisher.candidate_blocks.clone()
        bad[affected, 0] = -1
        invalid = consumer.run(q, w, keys, k_scale=ks, q_scale=qs, candidate_blocks=bad)
        expected = dense.clone()
        expected[affected] = -1
        assert torch.equal(invalid, expected)
        consumer.run(
            q,
            w,
            keys,
            k_scale=ks,
            q_scale=qs,
            candidate_blocks=publisher.candidate_blocks,
        )
        assert consumer.repair_error.item() & 0x20
        sparse.fill_(-2)
        graph.replay()
        assert consumer.repair_error.item() == 0 and torch.equal(dense, sparse)
    consumer.plan(qo[:2], kv[:2], num_query_rows=16)
    consumer.run(
        q[:16],
        w[:16],
        keys,
        k_scale=ks,
        q_scale=qs[:16],
        candidate_blocks=publisher.candidate_blocks[:16],
    )
    assert int(consumer._capacity_plan._packed_kv_addresses[0]) == keys.data_ptr()


def test_k_pools_of_distinct_row_counts_reuse_their_layout():
    """K pools of different row counts select alike; a known layout reuses its scratch."""
    import gc

    _blackwell()
    torch.manual_seed(15)
    rows, heads, live, storage = 64, 32, 6144, 8192
    q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.rand((rows, heads), device="cuda")
    full = torch.randn((storage, 128), device="cuda").to(torch.float8_e4m3fn)
    full_scale = torch.rand(storage, device="cuda") + 0.5
    # A and A2 share a layout; B stores fewer rows. All hold the same live keys.
    pools = [
        (full, full_scale),
        (full[:live].clone(), full_scale[:live].clone()),
        (full.clone(), full_scale.clone()),
    ]
    op = FP8MQATopKWrapper(
        num_heads=heads,
        top_k=512,
        max_context_length=storage,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
    )
    op.plan(
        torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        torch.tensor([0, live], device="cuda", dtype=torch.int32),
    )
    expected = _rows(q, weights, full[:live], full_scale[:live], [rows], [live], 1)
    for index, (keys, scales) in enumerate(pools):
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        # The first run of each K binding prepares it.
        selected = op.run(q, weights, keys, k_scale=scales)
        torch.cuda.synchronize()
        assert op.error.item() == op.repair_error.item() == 0
        _check_selection(selected, expected, 512)
        if index == 2:
            # Returning to A's layout rebinds its scratch instead of building another.
            assert torch.cuda.memory_allocated() - before < 1 << 20


def test_packed_mxfp8_scale_offsets_and_pool_rebinding():
    _blackwell()
    rows, storage, heads = 16, 1536, 32
    op = FP8MQATopKWrapper(
        device="cuda",
        max_chunk_size=rows,
        max_batch_size=2,
        max_context_length=4096,
        num_heads=heads,
        top_k=512,
        model_config="GLM-5.3-Flash",
        compression_ratio=4,
        qkv_dtype="mxfp8",
        math_mode="relu_strict",
        deterministic=True,
        sort=True,
    )
    q = torch.ones((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.ones((storage, 128), device="cuda").to(q.dtype)
    w = torch.ones((rows, heads), device="cuda", dtype=torch.float32)
    qs = torch.full((rows, heads), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    # The second request starts at physical row 601, inside a 256-row tile.
    first = 601
    scales = torch.full((storage, 4), 127, device="cuda", dtype=torch.uint8)
    shifted = scales.clone()
    scales[first + 32 : first + 544] = 128
    shifted[64:576] = 128
    shifted[first + 64 : first + 576] = 128
    qo = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
    kv = torch.tensor(
        [0, 4 * first + 3, 4 * first + 3 + 4 * 631 + 1],
        device="cuda",
        dtype=torch.int32,
    )
    op.plan(qo, kv)
    for scale in (scales, shifted):
        op.run(q, w, k, q_scale=qs, k_scale=scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op.run(q, w, k, q_scale=qs, k_scale=scales)
    expected = torch.arange(512, device="cuda", dtype=torch.int32)
    for scale, offset in ((shifted, 64), (scales, 32)):
        if scale is scales:
            graph.replay()
        else:
            op.run(q, w, k, q_scale=qs, k_scale=scale)
        first_offset = 64 if scale is shifted else 0
        assert torch.equal(out[:8], (expected + first_offset).expand(8, -1))
        assert torch.equal(out[8:], (expected + offset).expand(8, -1))
    # Replay with a different live batch size.
    op.plan(torch.tensor([0, 16], device="cuda", dtype=torch.int32), kv[:2])
    graph.replay()
    assert torch.equal(out, expected.expand(rows, -1))
    assert op.error.item() == op.repair_error.item() == 0
    del graph
    op.clear_pools()
    assert torch.equal(
        op.run(q, w, k, q_scale=qs, k_scale=scales), expected.expand(rows, -1)
    )


@pytest.mark.parametrize(
    "mode,context",
    [
        ("relu_strict", 65536),
        ("relu_fast", 8192),
        ("native_fp16", 8192),
        ("native_bf16", 8192),
        ("native_bf16", 65536),
        ("native_fp16", 65536),
        ("relu_fast", 65536),
    ],
)
def test_packed_matches_single_requests(mode, context):
    _blackwell()
    torch.manual_seed(314)
    m, h, n = 16, 32, context // 4
    options = dict(
        device="cuda",
        max_context_length=context,
        num_heads=h,
        compression_ratio=4,
        top_k=512,
        math_mode=mode,
        deterministic=True,
        sort=True,
    )
    packed = FP8MQATopKWrapper(
        **options,
        max_batch_size=4,
        max_chunk_size=2 * m,
    )
    single = FP8MQATopKWrapper(**options, max_batch_size=1, max_chunk_size=m)
    q = torch.randn(2 * m, h, 128, device="cuda").to(torch.float8_e4m3fn)
    w = torch.rand(2 * m, h, device="cuda")
    key = torch.randn(2 * n, 128, device="cuda").to(q.dtype)
    scale = torch.rand(2 * n, device="cuda")
    if mode == "relu_strict":
        scale[:3] = torch.tensor(
            [float("nan"), float("inf"), -float("inf")], device="cuda"
        )
    p = torch.arange(3, device="cuda", dtype=torch.int32)
    refs = []
    for i in range(2):
        single.plan(p[:2] * m, p[:2] * context)
        ks = slice(i * n, (i + 1) * n)
        qs = slice(i * m, (i + 1) * m)
        refs.append(single.run(q[qs], w[qs], key[ks], k_scale=scale[ks]).clone())
    out = torch.empty((2 * m, 512), device="cuda", dtype=torch.int32)
    side = torch.cuda.Stream()
    caller = torch.cuda.current_stream()
    side.wait_stream(caller)
    with torch.cuda.stream(side):
        for batch in (2, 1):
            packed.plan(
                p[: batch + 1] * m, p[: batch + 1] * context, num_query_rows=2 * m
            )
            assert packed.run(q, w, key, k_scale=scale, out=out) is out
            assert torch.equal(out[: batch * m], torch.cat(refs[:batch]))
            assert (out[batch * m :] == -1).all()
            assert packed.error.item() == packed.repair_error.item() == 0
        packed.plan(
            p * m, torch.tensor([0, -1, context], device="cuda", dtype=torch.int32)
        )
        packed.run(q, w, key, k_scale=scale, out=out)
        assert packed.error.item() & 2
        assert (out == -1).all()
        if mode == "relu_fast":
            packed.plan(p * m, p * context)
            w[m, 0] = float("nan")
            packed.run(q, w, key, k_scale=scale, out=out)
            assert packed.repair_error.item() & 16
            assert torch.equal(out[:m], refs[0])
            assert (out[m:] == -1).all()
    caller.wait_stream(side)


def test_packed_prefill_one_row_per_request():
    _blackwell()
    batch, rows, n = 17, 64, 512
    options = dict(
        device="cuda",
        num_heads=32,
        max_batch_size=batch,
        max_chunk_size=rows,
        max_context_length=n,
    )
    from flashinfer.experimental.attn_scores.selective_prefill import (
        _CapacitySelectiveTopKPlan,
    )

    with pytest.raises(ValueError, match="packed prefill"):
        _CapacitySelectiveTopKPlan(**options)
    op = FP8MQATopKWrapper(**options, sort=True)
    p = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    op.plan(p, n * p, next_n=1)
    q = torch.zeros((rows, 32, 128), device="cuda", dtype=torch.float8_e4m3fn)
    k = torch.zeros((n * batch, 128), device="cuda", dtype=q.dtype)
    w = torch.ones(rows, 32, device="cuda")
    scale = torch.ones(len(k), device="cuda")
    out = op.run(q, w, k, k_scale=scale)
    assert torch.equal(
        out[:batch], torch.arange(n, device="cuda", dtype=torch.int32).expand(batch, -1)
    )
    assert (out[batch:] == -1).all()
    assert op.error.item() == op.repair_error.item() == 0


def test_pool_rebinding_preserves_stage_subviews():
    from dataclasses import make_dataclass
    from types import SimpleNamespace
    from cutlass import testing
    from flashinfer.experimental.attn_scores.selective_prefill import (
        _CapacitySelectiveTopKPlan,
    )

    src = torch.arange(24, dtype=torch.float32).view(6, 4)
    dst = (100 + torch.arange(32, dtype=torch.float32)).view(8, 4)[1:7]
    scale = torch.ones(6)
    view = src[1:5:2, 2:]
    stage = make_dataclass("Stage", ["arguments"])(testing.JitArguments(view))
    op = SimpleNamespace(
        _capacity=SimpleNamespace(max_chunk_size=4), _sparse_candidates=False
    )
    template = (SimpleNamespace(output=view, stages=[("K2", stage)]), src, scale)
    engine = _CapacitySelectiveTopKPlan._bind_engine(op, dst, scale, template=template)
    for result in (engine.output, engine.stages[0][1].arguments.args[0]):
        assert result.data_ptr() == dst[1, 2].data_ptr()
        assert result.stride() == view.stride()
        assert torch.equal(result, dst[1:5:2, 2:])


@pytest.mark.parametrize(
    "model,heads",
    [
        ("DS-V4-Flash", 64),
        ("Qwen3.8-Flash-Next", 4),
    ],
)
def test_packed_ragged_matches_single_on_replay(model, heads):
    _blackwell()
    torch.manual_seed(64)
    n, batch, m = 16384, 5, 64
    options = dict(
        device="cuda",
        model_config=model,
        num_heads=heads,
        compression_ratio=4,
        top_k=512,
        max_context_length=n * 4,
        math_mode="relu_strict",
        deterministic=True,
        sort=True,
    )
    lens = [5, 17, 9, 31, 2]
    tokens = [4 * n - delta for delta in (11, 6, 25, 17, 3)]

    def prefix(values):
        return torch.tensor([0, *values], device="cuda").cumsum(0, dtype=torch.int32)

    packed = FP8MQATopKWrapper(
        **options,
        max_batch_size=batch,
        max_chunk_size=m,
    )
    single = FP8MQATopKWrapper(**options, max_batch_size=1, max_chunk_size=m)
    q = torch.randn(m, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    w = torch.rand(m, heads, device="cuda")
    k = torch.randn(batch * n, 128, device="cuda").to(q.dtype)
    scale = torch.rand(batch * n, device="cuda")
    if heads == 4:
        w.fill_(128**-0.5)
        scale.fill_(1)
    single_q = torch.zeros_like(q)
    single_w = torch.zeros_like(w)
    single_k = torch.empty_like(k[:n])
    single_s = torch.empty_like(scale[:n])
    packed.plan(prefix(lens), prefix(tokens))
    packed.run(q, w, k, k_scale=scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids = packed.run(q, w, k, k_scale=scale)
    # Replay changes both the KV offsets and the query tiles that cross requests.
    for qlens, klens in (
        (lens, tokens),
        (lens[::-1], tokens[::-1]),
        (lens, [*tokens[:1], 4 * 256, *tokens[2:]]),
    ):
        packed.plan(prefix(qlens), prefix(klens))
        graph.replay()
        qbase = kbase = 0
        for live_q, live_k in zip(qlens, klens, strict=True):
            ks = live_k // 4
            single_q[:live_q].copy_(q[qbase : qbase + live_q])
            single_w[:live_q].copy_(w[qbase : qbase + live_q])
            single_k[:ks].copy_(k[kbase : kbase + ks])
            single_s[:ks].copy_(scale[kbase : kbase + ks])
            single.plan(prefix([live_q]), prefix([live_k]))
            expected = single.run(single_q, single_w, single_k, k_scale=single_s)
            assert torch.equal(ids[qbase : qbase + live_q], expected[:live_q])
            assert single.error.item() == single.repair_error.item() == 0
            qbase += live_q
            kbase += ks
        assert packed.error.item() == packed.repair_error.item() == 0


@pytest.mark.parametrize("deterministic", [False, True])
def test_packed_window_over_one_million(deterministic):
    _blackwell()
    rows, heads, top_k = 12, 64, 2048
    lengths = [524305, 524298, 524289]
    q = torch.zeros(rows, heads, 128, dtype=torch.float8_e4m3fn, device="cuda")
    keys = torch.zeros(sum(lengths), 128, device="cuda", dtype=torch.float8_e4m3fn)
    q.view(torch.uint8)[:, :, 0] = 0x38
    begin = 0
    for i, length in enumerate(lengths):
        keys.view(torch.uint8)[begin + i : begin + length : 128, 0] = 0x38
        begin += length
    weights = torch.ones((rows, heads), device="cuda")
    scales = torch.ones(len(keys), device="cuda")
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config="DS-V3.2",
        num_heads=heads,
        top_k=top_k,
        max_chunk_size=rows,
        max_context_length=max(lengths),
        max_batch_size=3,
        math_mode="relu_strict",
        deterministic=deterministic,
        sort=deterministic,
    )
    qo = torch.arange(4, dtype=torch.int32, device="cuda") * 4
    kv = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    op.plan(qo, kv)
    ids = op.run(q, weights, keys, k_scale=scales)
    for i, part in enumerate(ids.view(3, 4, top_k)):
        ends = lengths[i] - 3 + torch.arange(4, device="cuda")[:, None]
        assert ((part >= 0) & (part < ends) & (part % 128 == i)).all()
        assert (part.sort().values.diff() > 0).all()
        if deterministic:
            assert torch.equal(
                part, (128 * torch.arange(top_k, device="cuda") + i).expand_as(part)
            )
    assert op.error.item() == op.repair_error.item() == 0


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("window", [65536, 131072, 524288, 1048576])
def test_publisher_sampling_uses_request_window(window, native):
    pytest.importorskip("cutlass")
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.api import (
        _ds41_sampling,
    )

    count, sigma = _ds41_sampling(window, True, native)
    assert count == (
        512 if window <= 65536 else 4096 if native and window > 131072 else 2048
    )
    assert sigma == (5.0 if window >= 1048576 else 4.5)


def test_packed_publisher_crosses_grid_y_limit():
    _blackwell()
    rows, requests, length = 65536, 256, 256
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config="DS-V4.1-Flash",
        qkv_dtype="mxfp4",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        max_batch_size=requests,
        max_chunk_size=rows,
        max_context_length=rows,
        math_mode="relu_strict",
        publish_candidate_blocks=True,
    )
    prefix = torch.arange(requests + 1, device="cuda", dtype=torch.int32) * length
    keys = torch.zeros((rows, 64), dtype=torch.uint8, device="cuda")
    ks = torch.full((rows, 4), 127, dtype=torch.uint8, device="cuda")
    qs = torch.full((rows, 32), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
    q = torch.zeros((rows, 32, 64), dtype=torch.uint8, device="cuda")
    w = torch.ones((rows, 32), device="cuda")
    op.plan(prefix, prefix)
    op.run(q, w, keys, k_scale=ks, q_scale=qs)
    assert op.error.item() == op.repair_error.item() == 0
    local_ends = torch.arange(rows, device="cuda") % length + 1
    assert torch.equal(op.candidate_valid_lens, local_ends.int())
    probe = [0, 65526, 65527, 65528, 65529, rows - 1]
    cols = torch.arange(2048, device="cuda")
    expected = torch.where(cols < (local_ends[probe, None] + 7) // 8, cols, 2147483647)
    assert torch.equal(op.candidate_blocks[probe], expected.int())
    # The total fits both buffers, but one request exceeds the per-request limit.
    over = torch.tensor([0, 65529, rows], dtype=torch.int32, device="cuda")
    op.plan(over, over)
    assert op.error.item() == 4
    op.plan(prefix, prefix)
    assert op.error.item() == 0


@pytest.mark.parametrize(
    "model,window,batches,expected",
    [
        ("DS-V4.1-Flash", 524288, (1, 2), (0, False, 2048, 4.5)),
        ("GLM-5.3-Flash", 16384, (1, 4, 8), (128, True, 0, 0.0)),
        ("GLM-5.3-Flash", 32768, (1, 4, 8), (128, True, 0, 0.0)),
    ],
)
def test_sampling_and_selection_use_request_window(
    monkeypatch, model, window, batches, expected
):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import api

    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (
        crossing_glmflash_mid,
    )

    policies = {}

    def watch(module, name, stage, keys):
        compile_kernel = getattr(module, name)

        def record(*args, **kwargs):
            policies[stage] = tuple(kwargs.get(key) for key in keys)
            return compile_kernel(*args, **kwargs)

        monkeypatch.setattr(module, name, record)

    watch(
        api,
        "compile_sampler",
        "K1",
        ("fixed_samples", "short_domain", "count_override", "rank_sigma"),
    )
    watch(api, "compile_filter", "K2", ("dense_candidates",))
    watch(crossing_glmflash_mid, "compile_selector", "K3.mid", ("pro_short",))
    watch(api, "_compile_gemm", "K4", ("glm_mid_idle",))
    publish = model == "DS-V4.1-Flash"
    ratio = 1 if publish else 4
    for batch in batches:
        op = FP8MQATopKWrapper(
            device="cuda",
            model_config=model,
            num_heads=32,
            top_k=512,
            qkv_dtype="mxfp4" if publish else "fp8",
            compression_ratio=ratio,
            max_batch_size=batch,
            max_chunk_size=8,
            max_context_length=window * ratio,
            publish_candidate_blocks=publish,
            logits_dtype=torch.float32,
            math_mode="relu_strict",
        )
        n = batch * window
        if publish:
            keys = torch.zeros((n, 64), device="cuda", dtype=torch.uint8)
            scale = torch.full((n, 4), 127, device="cuda", dtype=torch.uint8)
        else:
            keys = torch.zeros((n, 128), device="cuda", dtype=torch.float8_e4m3fn)
            scale = torch.ones(n, device="cuda")
        q = torch.zeros((8, 32, keys.shape[1]), device="cuda", dtype=keys.dtype)
        weights = torch.ones((8, 32), device="cuda")
        q_scale = (
            torch.full((8, 32, 4), 127, device="cuda", dtype=torch.uint8)
            if publish
            else None
        )
        prefix = torch.arange(2, device="cuda", dtype=torch.int32)
        op.plan(prefix * 8, prefix * (window * ratio))
        policies.clear()
        op.run(q, weights, keys, k_scale=scale, q_scale=q_scale)
        assert policies["K1"] == expected
        if not publish:
            mid_window = 32 * 512 <= window < 64 * 512
            assert policies["K2"] == (True,)
            assert ("K3.mid" in policies) == mid_window
            assert policies["K4"] == (mid_window,)


def test_ds41_fixed_samples_cover_all_strata():
    _blackwell()
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack
    from flashinfer.experimental.attn_scores._topk_runtime import (
        _compile_for_device,
        _current_stream,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_count_policy import (
        stratified_sample_key,
    )

    class Positions:
        @cute.jit
        def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
            self.kernel(out).launch(grid=(6, 1, 1), block=(128, 1, 1), stream=stream)

        @cute.kernel
        def kernel(self, out: cute.Tensor):
            i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
            out[i] = stratified_sample_key(i, 0, 8192, 139264, 768, 768)

    keys = torch.empty(768, device="cuda", dtype=torch.int32)
    tensor = from_dlpack(keys, assumed_align=4)
    stream = _current_stream(keys.device)
    _compile_for_device(keys.device, Positions(), tensor, stream)(tensor, stream)
    bounds = 8192 + torch.arange(769, device="cuda") * 131072 // 768
    assert ((bounds[:-1] <= keys) & (keys < bounds[1:])).all()


@pytest.mark.parametrize(
    "batch,pool,expected",
    [(1, 65536, (False, True)), (2, 98304, (False, False)), (2, 131072, (True, False))],
)
def test_ds41_native_ordinary_selector_cache(monkeypatch, batch, pool, expected):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import api

    selector = api.compile_precounted_selector
    observed = []

    def record(*args, **kwargs):
        observed.append((kwargs["wide_cache"], kwargs.get("copy_full_cache", False)))
        return selector(*args, **kwargs)

    monkeypatch.setattr(api, "compile_precounted_selector", record)
    window = 65536
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        qkv_dtype="mxfp4",
        compression_ratio=2,
        max_batch_size=batch,
        max_chunk_size=8192,
        max_context_length=window * 2,
        logits_dtype=torch.bfloat16,
        weights_dtype=torch.bfloat16,
        math_mode="native_bf16",
    )
    keys = torch.zeros((pool, 64), device="cuda", dtype=torch.uint8)
    scale = torch.full((pool, 4), 127, device="cuda", dtype=torch.uint8)
    q = torch.zeros((1, 32, 64), device="cuda", dtype=torch.uint8)
    q_scale = torch.full((1, 32, 4), 127, device="cuda", dtype=torch.uint8)
    weights = torch.ones((1, 32), device="cuda", dtype=torch.bfloat16)
    prefix = torch.arange(2, device="cuda", dtype=torch.int32)
    op.plan(prefix, prefix * 16, num_query_rows=1)
    op.run(q, weights, keys, k_scale=scale, q_scale=q_scale)
    assert observed == [expected]


@pytest.mark.parametrize(
    "model,keys_per_request,mode,encoding",
    [
        ("GLM-5.3-Flash", 8192, "relu_strict", "mxfp4"),
        ("GLM-5.3-Flash", 16384, "relu_strict", "fp8"),
        ("DS-V4-Pro", 16384, "relu_strict", "fp8"),
        ("Kimi-K3.1-Pro", 65536, "native_bf16", "fp8"),
        ("Qwen3.8-Flash-Next", 32768, "relu_strict", "fp8"),
        ("DS-V4-Flash", 65536, "relu_strict", "fp8"),
        ("DS-V4-Flash", 65536, "relu_strict", "mxfp4"),
    ],
)
def test_k1_samples_are_independent_of_request_offset(
    model, keys_per_request, mode, encoding
):
    _blackwell()
    torch.manual_seed(12)
    from flashinfer.experimental.attn_scores.indexer_config import MODEL_CONFIGS

    heads, _, top_k, ratio = MODEL_CONFIGS[model]
    rows = 64 if heads == 4 else 8
    q = torch.randn((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn((keys_per_request, 128), device="cuda").to(q.dtype).repeat(4, 1)
    weights = torch.full((rows, heads), 128**-0.5, device="cuda")
    scale = torch.ones(len(k), device="cuda")
    q_scale = None
    if encoding == "mxfp4":
        q = torch.randint(256, (rows, heads, 64), dtype=torch.uint8, device="cuda")
        k = torch.randint(
            256, (keys_per_request, 64), dtype=torch.uint8, device="cuda"
        ).repeat(4, 1)
        scale = torch.full((len(k), 4), 127, dtype=torch.uint8, device="cuda")
        q_scale = torch.full(
            (rows, heads), 0x7F7F7F7F, dtype=torch.int32, device="cuda"
        )
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config=model,
        qkv_dtype=encoding,
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        max_batch_size=4,
        max_chunk_size=rows,
        max_context_length=keys_per_request * ratio,
        math_mode=mode,
        logits_dtype=torch.float32,
    )
    qptr = torch.tensor([0, 0, 0, 0, rows], dtype=torch.int32, device="cuda")
    samples = []
    for prefix in ([0, 0, 0, 0, 1], [0, 0, 1, 2, 3]):
        kptr = torch.tensor(prefix, dtype=torch.int32, device="cuda") * (
            keys_per_request * ratio
        )
        op.plan(qptr, kptr, num_query_rows=rows)
        op.run(q, weights, k, k_scale=scale, q_scale=q_scale)
        engine = op._capacity_plan._engine
        dict(engine.stages)["K1"].run()
        samples.append(engine.upper_samples[:rows, :128].clone())
        assert op.error.item() == op.repair_error.item() == 0
    assert samples[0][samples[0].isfinite()].unique().numel() > 1
    torch.testing.assert_close(samples[0], samples[1], rtol=0, atol=0)


@pytest.mark.parametrize("query_rows", [2048, 4096, 8191, 8192])
def test_row_sampling_query_threshold(query_rows):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.api import (
        _row_sampling_policy,
    )

    for window, k, count, sigma in (
        (32768, 512, 256, 0.0),
        (131072, 512, 512, 6.0),
        (131072, 2048, 1024, 0.0),
        (16384, 2048, 0, 5.0),
    ):
        policy = _row_sampling_policy(
            window, query_rows, k, 32, "fp8", torch.float32, True, False
        )
        assert (policy["count_override"], policy["rank_sigma"]) == (
            (count, sigma) if query_rows >= 8192 else (0, 0.0)
        )


@pytest.mark.parametrize(
    "encoding,heads", [("fp8", 4), ("fp8", 32), ("mxfp8", 32), ("mxfp4", 32)]
)
def test_deepgemm_scaled_causal_ranges(encoding, heads):
    _blackwell()
    rows, keys, ratio = (64 if heads == 4 else 16), 768, 4
    op = FP8MQATopKWrapper(
        device="cuda",
        max_chunk_size=rows,
        max_batch_size=3,
        max_context_length=3072,
        num_heads=heads,
        top_k=512,
        compression_ratio=ratio,
        qkv_dtype=encoding,
        math_mode="relu_strict",
        deterministic=True,
        sort=True,
    )

    def ints(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    q, w = (op.input_buffers()[name] for name in ("q", "weights"))
    w.fill_(1)
    if encoding == "mxfp4":
        q.random_(256)
        k = torch.randint(256, (keys, 64), device="cuda", dtype=torch.uint8)
    else:
        q.copy_(torch.randn(q.shape, device="cuda"))
        k = torch.randn(keys, 128, device="cuda").to(q.dtype)
    qs = None
    if encoding == "fp8":
        scale = torch.linspace(0.75, 1.25, keys, device="cuda")
        scaled_q, kv = q, (k, scale)
    else:
        scale = torch.randint(125, 129, (keys, 4), device="cuda", dtype=torch.uint8)
        qs = op.input_buffers()["q_scale"]
        qs.view(torch.uint8).random_(125, 129)
        scaled_q = (q.view(torch.int8) if encoding == "mxfp4" else q, qs)
        kv = (
            k.view(torch.int8) if encoding == "mxfp4" else k,
            scale.view(torch.int32).flatten(),
        )
    bound_k, bound_scale = op._unpack_kv(kv)
    assert bound_k.data_ptr() == k.data_ptr()
    assert bound_scale.data_ptr() == scale.data_ptr()
    assert torch.equal(bound_scale, scale)
    assert "starts" not in op.input_buffers() and "ends" not in op.input_buffers()
    starts = ints([0] * rows)
    ends = starts.clone()
    qo, raw, phys = (ints([0] * 4) for _ in range(3))

    def step(qlens, klens):
        from itertools import accumulate

        qo.copy_(ints(list(accumulate(qlens, initial=0))))
        raw.copy_(ints(list(accumulate(klens, initial=0))))
        offsets = list(accumulate((v // ratio for v in klens), initial=0))
        phys.copy_(ints(offsets))
        s, e = [], []
        for base, qn, kn in zip(offsets[:-1], qlens, klens, strict=True):
            for i in range(qn):
                s.append(base)
                e.append(base + (kn - qn + i + 1) // ratio)
        starts[: len(s)].copy_(ints(s))
        ends[: len(e)].copy_(ints(e))
        op.plan(qo, raw)
        return op.run(q, w, k, k_scale=scale, q_scale=qs).clone()

    first = step([3, 0, 8], [3, 29, 2503])
    actual = torch.empty_like(first)
    op.plan_ranges(starts, ends, qo_indptr=qo, physical_kv_indptr=phys)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan_ranges(starts, ends, qo_indptr=qo, physical_kv_indptr=phys)
        op.run_scaled(scaled_q, kv, w, out=actual)
    actual.fill_(-2)
    graph.replay()
    assert torch.equal(actual, first)
    assert (actual[:3] == -1).all()
    expected = step([2, 6, 3], [7, 2051, 37])
    actual.fill_(-2)
    graph.replay()
    assert op.error.item() == 0
    assert torch.equal(actual, expected)
    assert (actual[8:11] < 37 // ratio).all()
    saved_ends = ends.clone()
    ends[8:11] -= 1
    phys[-1] -= 1
    actual.fill_(-2)
    graph.replay()
    assert op.error.item() == 0
    cols = torch.arange(op.top_k, device="cuda", dtype=torch.int32)
    short_ends = (37 - ratio - 3 + ints([1, 2, 3])) // ratio
    assert torch.equal(actual[8:11], torch.where(cols < short_ends[:, None], cols, -1))
    after_replay = actual.clone()
    assert torch.equal(op.run_scaled(scaled_q, kv, w), after_replay)
    ends.copy_(saved_ends)
    phys[-1] += 1
    starts[8] += 1
    graph.replay()
    assert op.error.item() & 2
    assert (actual == -1).all()
    starts[8] -= 1
    actual.fill_(-2)
    graph.replay()
    assert op.error.item() == 0 and torch.equal(actual, expected)
    ends[4] += 1
    graph.replay()
    assert op.error.item() & 2
    assert (actual == -1).all()
    if encoding == "fp8":
        op.plan_ranges(ints([0, 0]), ints([2, 2]))
        short = op.run_scaled(q[:2], kv, w[:2])
        assert torch.equal(short[:, :2], ints([0, 1]).expand(2, -1))
        assert (short[:, 2:] == -1).all()
        previous = short.clone()
        for bad in (None, [0, 2], ints([0, 0, 0, 0, 2])):
            with pytest.raises(ValueError, match="tensor|indptr"):
                op.plan(bad, bad, host_length_hints=(torch.zeros(5), torch.zeros(4)))
        assert torch.equal(op.run_scaled(q[:2], kv, w[:2]), previous)

        for count in (1, 2):
            op.plan_ranges(ints([0, 0]), ints([count, count]))
            output = op.run_scaled(q[:2], kv, w[:2])
            assert op.error.item() == 0
            assert torch.equal(output[:, :count], ints(range(count)).expand(2, -1))
            assert (output[:, count:] == -1).all()

        buffers = op.input_buffers()
        s, e = buffers["starts"][:2], buffers["ends"][:2]
        s.zero_()
        e.fill_(2)
        with pytest.raises(ValueError, match="cross-alias"):
            op.plan_ranges(e, e)
        implicit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(implicit):
            op.plan_ranges(s, e)
            live = op.run_scaled(q[:2], kv, w[:2])
        for count in (1, 2):
            e.fill_(count)
            op.repair_error.fill_(32)
            implicit.replay()
            assert op.repair_error.item() == op.error.item() == 0
            assert torch.equal(live[:, :count], ints(range(count)).expand(2, -1))
            assert (live[:, count:] == -1).all()
        for prefixes in ({}, {"qo_indptr": ints([0]), "physical_kv_indptr": ints([0])}):
            op.plan_ranges(s[:0], e[:0], **prefixes)
            assert op.error.item() == 0
            assert op.active_shape.tolist() == [0, int(not prefixes)]


def test_plan_ranges_validates_every_query_tile():
    _blackwell()
    rows = 8192
    op = FP8MQATopKWrapper(
        device="cuda",
        max_chunk_size=rows,
        max_batch_size=2,
        max_context_length=65536,
        num_heads=32,
        top_k=512,
        compression_ratio=4,
        qkv_dtype="mxfp4",
        math_mode="relu_strict",
    )
    qo = torch.tensor([0, 5, rows], device="cuda", dtype=torch.int32)
    physical = torch.tensor([0, 16384, 32768], device="cuda", dtype=torch.int32)
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    starts[5:] = physical[1]
    index = torch.arange(rows, device="cuda", dtype=torch.int32)
    ends = torch.where(
        index < 5, (65536 - 5 + index + 1) // 4, 16384 + (65536 - rows + index + 1) // 4
    )

    def plan():
        op.plan_ranges(starts, ends, qo_indptr=qo, physical_kv_indptr=physical)

    for row in (0, 517, 1029, 1541, rows - 1):
        starts[row] += 1
        plan()
        assert op.error.item() & 2 and op.active_shape[0].item() == 0
        starts[row] -= 1
        plan()
        assert op.error.item() == 0 and op.active_shape[0].item() == rows


def test_failed_candidate_pool_releases_alignment(monkeypatch):
    _blackwell()
    wrapper = FP8MQATopKWrapper(
        device="cuda",
        model_config="DS-V4.1-Flash",
        num_heads=32,
        top_k=512,
        max_context_length=256,
        max_chunk_size=16,
        max_batch_size=2,
        compression_ratio=1,
        candidate_capacity=2048,
        qkv_dtype="mxfp4",
        deterministic=True,
    )
    plan = wrapper._capacity_plan
    keys = torch.zeros((512, 64), device="cuda", dtype=torch.uint8)
    scale = torch.full((512, 4), 127, device="cuda", dtype=torch.uint8)
    q = torch.zeros((16, 32, 64), device="cuda", dtype=torch.uint8)
    q_scale = torch.full((16, 32, 4), 127, device="cuda", dtype=torch.uint8)
    weights = torch.ones((16, 32), device="cuda")
    blocks = torch.full((16, 2048), 2147483647, device="cuda", dtype=torch.int32)
    ptr = torch.arange(3, device="cuda", dtype=torch.int32)
    wrapper.plan(ptr * 8, ptr * 256)

    def run():
        return wrapper.run_scaled(
            (q, q_scale), (keys, scale), weights, candidate_blocks=blocks
        )

    def fail_after_alignment(keys):
        plan._prepare_alignment(keys)
        raise RuntimeError("pool preparation failed")

    with monkeypatch.context() as patch:
        patch.setattr(plan, "_prepare_metadata", fail_after_alignment)
        with pytest.raises(RuntimeError, match="pool preparation failed"):
            run()
    assert plan._aligned_keys is None and plan._aligned_scales is None
    assert not plan._align_args
    run()
    assert plan._aligned_keys is not None and plan._aligned_scales is not None


def test_in_place_prefix_replay_across_warps():
    _blackwell()
    batch = 35
    op = FP8MQATopKWrapper(
        device="cuda",
        num_heads=32,
        top_k=512,
        compression_ratio=4,
        max_context_length=64,
        max_chunk_size=64,
        max_batch_size=batch,
        math_mode="relu_strict",
    )
    buf = op.input_buffers()
    device = buf["qo_indptr"].device
    k = torch.zeros(batch * 16, 128, device=device, dtype=torch.float8_e4m3fn)
    scale = torch.ones(len(k), device=device)
    q = torch.zeros((batch, 32, 128), device=device, dtype=k.dtype)
    weights = torch.ones((batch, 32), device=device)
    qo = torch.arange(batch + 1, device=device, dtype=torch.int32)
    kv = buf["kv_indptr"]
    kv.copy_(qo * 7)
    op.plan(qo, kv, num_query_rows=batch)
    op.run(q, weights, k, k_scale=scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv, num_query_rows=batch)
        out = op.run(q, weights, k, k_scale=scale)
    for stride in (7, 9):
        kv.copy_(qo * stride)
        graph.replay()
        assert op.error.item() == 0
        live = stride // op.compression_ratio
        expected = torch.arange(live, device=device, dtype=torch.int32)
        torch.testing.assert_close(
            out[:, :live].sort().values, expected.expand(batch, -1)
        )
        assert (out[:, live:] == -1).all()
    qo[-1] = batch + 1
    graph.replay()
    assert op.error.item() & 4
    assert op.active_shape.tolist() == [0, 0]


def test_single_request_score_windows_follow_replan():
    _blackwell()
    rows = 8
    op = FP8MQATopKWrapper(
        device="cuda",
        num_heads=64,
        top_k=512,
        compression_ratio=4,
        max_context_length=4096,
        max_chunk_size=rows,
        max_batch_size=1,
        math_mode="relu_strict",
    )
    k = torch.zeros(1024, 128, device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(len(k), device="cuda")
    q = torch.zeros((rows, 64, 128), device="cuda", dtype=k.dtype)
    weights = torch.ones((rows, 64), device="cuda")
    plan = op._capacity_plan
    qo = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, 2053], device="cuda", dtype=torch.int32)
    op.plan(qo, kv, num_query_rows=rows)
    op.run(q, weights, k, k_scale=scale)
    bounds = (plan._starts, plan._ends, plan._score_ends)

    def check(starts, ends):
        selected = [
            end if end - start > 512 else start
            for start, end in zip(starts, ends, strict=True)
        ]
        assert [value.tolist() for value in bounds] == [starts, ends, selected]

    live = [512, 512, 513, 513]
    check([0] * 4 + [513] * 4, live + [513] * 4)
    starts = torch.zeros(4, device="cuda", dtype=torch.int32)
    ends = torch.tensor(live, device="cuda", dtype=torch.int32)
    op.plan_ranges(starts, ends)
    check([0] * 4 + [513] * 4, live + [513] * 4)
    op.plan(
        qo, kv, num_query_rows=rows, host_length_hints=(qo.cpu(), torch.tensor([2000]))
    )
    assert op.error.item() & 2
    check([0] * rows, [0] * rows)
    qo.zero_()
    op.plan(qo, kv, num_query_rows=rows)
    assert op.error.item() == 0
    check([0] * rows, [0] * rows)


@pytest.mark.parametrize(
    "mode,weight,next_rows",
    [("relu_strict", torch.float32, 32), ("native_bf16", torch.bfloat16, 16)],
)
def test_candidate_score_cache_across_capacities(mode, weight, next_rows):
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sparse.compile import (
        _compile_score,
    )

    for rows, keys in ((16, 32768), (next_rows, 65536)):
        op, q, k, w, qs, ks, blocks, ends = _short_candidate_input(
            mode, weight, rows=rows, keys=keys
        )
        blocks[:, -1] = (ends - 1) // 8
        prior = _compile_score.cache_info()
        out = op.run(q, w, k, q_scale=qs, k_scale=ks, candidate_blocks=blocks)
        assert op.error.item() == op.repair_error.item() == 0
        if keys == 65536:
            current = _compile_score.cache_info()
            assert current.misses == prior.misses and current.hits >= prior.hits + 3
        _check_short_candidate(out, q, k, w, mode, ends, blocks)


def test_selective_production_fp16_acc_extreme_inputs(model):
    """Every Q and K value at +-448, the E4M3 maximum: each dot is the largest any input
    can produce, 128 * 448 * 448 in either direction, and so is every partial sum on the
    way. FP16 accumulation still returns the TopK of the oracle."""
    _blackwell()
    n = FP16_ACC_KEYS[model]
    problem = _Problem(model, n, FP16_ACC)
    heads = problem.heads
    g = torch.Generator(device="cuda").manual_seed(n)

    def sign(*shape):
        return torch.randint(0, 2, shape, device="cuda", generator=g).float() * 2 - 1

    q = (448.0 * sign(Q, heads, 1)).expand(Q, heads, 128).contiguous()
    k = (448.0 * sign(n, 1)).expand(n, 128).contiguous()
    problem.q, problem.k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
    problem.qf, problem.kf = problem.q.float(), problem.k.float()
    # Small weights keep the FP16 head sums finite (that part is the head math of
    # native_fp16, whatever the accumulators); distinct key scales order the keys.
    w = (torch.rand((Q, heads), device="cuda", generator=g) + 1.0) * 1e-5
    problem.weights = w.to(problem.wdtype)
    scale = torch.linspace(0.5, 1.0, n, device="cuda")
    scale = scale[torch.randperm(n, device="cuda", generator=g)].contiguous()
    problem.k_scale = problem.kscale_f = scale
    problem.oracle_cache.clear()
    _run_and_check(problem)


def test_selective_production_fp16_acc_recall(model):
    """Q that fills the E4M3 range, as 448 / amax quantization leaves it (or unit-range Q
    for Qwen3.8-Flash-Next): FP16 accumulation returns at least 99.5% of the exact TopK
    of the sampled rows. The oracle of the other tests follows the rescaled Q, so it
    cannot show what the rescale loses."""
    _blackwell()
    problem = _Problem(model, FP16_ACC_KEYS[model], FP16_ACC)
    if not problem.qwen:
        q = problem.qf
        problem.q = (q * (448.0 / q.abs().amax(dim=-1, keepdim=True))).to(
            torch.float8_e4m3fn
        )
        problem.qf = problem.q.float()
    op = problem.wrapper()
    qo = torch.tensor([0, problem.live_q], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, problem.live_kv], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    selected = op.run(problem.q, problem.weights, problem.k, **problem.run_kwargs())
    torch.cuda.synchronize()
    assert op.error.item() == 0 and op.repair_error.item() == 0
    _check_structure(selected, problem)
    _check_fp16_acc(op, problem)
    recall = []
    for row in problem.rows:
        end = int(problem.ends[row])
        dots = (problem.qf[row].double() @ problem.kf[:end].double().T).relu_()
        exact = (dots * problem.weights[row].double()[:, None]).sum(0)
        exact = exact * problem.kscale_f[:end].double()
        top = exact.topk(problem.top_k).indices
        recall.append(torch.isin(selected[row].long(), top).float().mean().item())
    assert sum(recall) / len(recall) >= 0.995, recall


@pytest.mark.parametrize(
    "top_k,n,wdtype",
    [
        (512, 16384, torch.bfloat16),
        (512, 65536, torch.float32),
        (1024, 32768, torch.bfloat16),
        (2048, 65536, torch.bfloat16),
    ],
    ids=["k512-N128", "k512-N64-wfp32", "k1024-N128", "k2048-N128"],
)
def test_selective_production_fp16_acc_generic_h4(top_k, n, wdtype):
    """Generic H4 (model_config=None, per-key k_scale, learnable weights) with FP16
    accumulation across top_k=512/1024/2048 and both N=128 and N=64 paths: rescales Q
    by 2**-9, handles +-448 extreme inputs, and achieves >= 99.5% exact TopK recall."""
    _blackwell()
    dev = "cuda"
    q_rows = 1024
    g = torch.Generator(device=dev).manual_seed(1337 + top_k + n)
    q = torch.randn((q_rows, 4, 128), device=dev, generator=g)
    q = (q * (448.0 / q.abs().amax(dim=-1, keepdim=True))).to(torch.float8_e4m3fn)
    k = torch.randn((n, 128), device=dev, generator=g).to(torch.float8_e4m3fn)
    ks = torch.exp2(torch.randint(-3, 2, (n,), device=dev, generator=g).float())
    w = (torch.rand((q_rows, 4), device=dev, generator=g) * 0.05 + 0.01).to(wdtype)

    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=4,
        head_dim=128,
        top_k=top_k,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        weights_dtype=wdtype,
        compression_ratio=1,
        max_context_length=n,
        max_chunk_size=q_rows,
        max_batch_size=1,
        device=dev,
        qkv_dtype="fp8",
        logits_dtype=torch.float16,
    )
    qo = torch.tensor([0, q_rows], device=dev, dtype=torch.int32)
    kv = torch.tensor([0, n], device=dev, dtype=torch.int32)
    op.plan(qo, kv)
    selected = op.run(q, w, k, k_scale=ks).clone()
    torch.cuda.synchronize()
    assert op.error.item() == 0 and op.repair_error.item() == 0
    engine = op._capacity_plan._engine
    assert engine.fp16_acc and engine.filter_gpu_arch is None
    assert int(engine.recovery_queue[0]) * 32 * 16 <= q_rows

    qf, kf, wf, ksf = q.float(), k.float(), w.float(), ks.float()
    recall = []
    for row in range(0, q_rows, q_rows // 16):
        end = n - q_rows + row + 1
        dots = (qf[row].double() @ kf[:end].double().T).relu_()
        exact = (dots * wf[row].double()[:, None]).sum(0) * ksf[:end].double()
        top = exact.topk(top_k).indices
        sel = selected[row].long()
        assert (sel >= 0).all() and (sel < end).all() and sel.unique().numel() == top_k
        recall.append(torch.isin(sel, top).float().mean().item())
    assert sum(recall) / len(recall) >= 0.995, recall

    # Extreme +-448 inputs on generic H4 (verifies 2**-9 Q rescale prevents FP16 overflow).
    if top_k == 512 and n == 16384:

        def _sign(*shape):
            return torch.randint(0, 2, shape, device=dev, generator=g).float() * 2 - 1

        qx = (
            (448.0 * _sign(q_rows, 4, 1))
            .expand(q_rows, 4, 128)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        kx = (448.0 * _sign(n, 1)).expand(n, 128).to(torch.float8_e4m3fn).contiguous()
        wx = ((torch.rand((q_rows, 4), device=dev, generator=g) + 1.0) * 1e-5).to(
            wdtype
        )
        ksx = torch.linspace(0.5, 1.0, n, device=dev)[
            torch.randperm(n, device=dev, generator=g)
        ].contiguous()
        op.plan(qo, kv)
        selx = op.run(qx, wx, kx, k_scale=ksx).clone()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        qxf, kxf, wxf, ksxf = qx.float(), kx.float(), wx.float(), ksx.float()
        xrecall = []
        for row in (0, q_rows // 2, q_rows - 1):
            end = n - q_rows + row + 1
            s = selx[row].long()
            assert (s >= 0).all() and (s < end).all() and s.unique().numel() == top_k
            dots = (qxf[row].double() @ kxf[:end].double().T).relu_()
            exact = (dots * wxf[row].double()[:, None]).sum(0) * ksxf[:end].double()
            kth = exact.topk(top_k).values[-1]
            # Exact-score tie-aware recall: scores reaching at least the k-th exact score.
            xrecall.append((exact[s] >= kth - 1e-3 * kth.abs()).float().mean().item())
        assert sum(xrecall) / len(xrecall) >= 0.995, xrecall


def _score_graph_param_id(value):
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, bool):
        return "long-context" if value else "small"
    return None


def _score_graph_cases(full):
    if full:
        from flashinfer.experimental.attn_scores.indexer_config import MODEL_CONFIGS

        for model in MODEL_CONFIGS:
            roles = ("ordinary",)
            if model == "DS-V4.1-Flash":
                roles += ("publisher", "consumer")
            for role in roles:
                encodings = (
                    ("fp8", "mxfp8", "mxfp4") if role == "ordinary" else ("mxfp4",)
                )
                for encoding in encodings:
                    modes = ["relu_strict", "native_bf16", "native_fp16"]
                    if role == "ordinary" and encoding != "mxfp8":
                        modes.append("relu_fast")
                    for mode, dtype, weight, batch in product(
                        modes,
                        (torch.float16, torch.bfloat16, torch.float32),
                        (torch.float32, torch.bfloat16),
                        (1, 2),
                    ):
                        yield model, encoding, mode, dtype, role, weight, batch, False
                yield (
                    model,
                    "mxfp4",
                    "native_bf16",
                    torch.float32,
                    role,
                    torch.bfloat16,
                    2,
                    True,
                )
    for model, encoding, mode, dtype, role in (
        ("DS-V3.2", "fp8", "relu_strict", torch.float32, "ordinary"),
        ("DS-V4-Flash", "mxfp4", "relu_fast", torch.float16, "ordinary"),
        ("DS-V4-Pro", "mxfp4", "relu_strict", torch.bfloat16, "ordinary"),
        ("GLM-5.3-Flash", "fp8", "native_bf16", torch.bfloat16, "ordinary"),
        ("GLM-5.3", "fp8", "native_fp16", torch.float32, "ordinary"),
        ("Qwen3.8-Flash-Next", "fp8", "relu_strict", torch.float16, "ordinary"),
        ("Qwen3.8-Flash-Next", "mxfp8", "relu_strict", torch.float32, "ordinary"),
        ("Qwen3.8-Flash-Next", "mxfp4", "relu_strict", torch.float32, "ordinary"),
        ("Kimi-K3.1-Pro", "fp8", "relu_strict", torch.float32, "ordinary"),
        ("DS-V4.1-Flash", "mxfp8", "native_fp16", torch.float32, "ordinary"),
        ("DS-V4.1-Flash", "mxfp4", "native_bf16", torch.float32, "publisher"),
        ("DS-V4.1-Flash", "mxfp4", "relu_strict", torch.float16, "consumer"),
        ("DS-V4.1-Flash", "mxfp4", "native_bf16", torch.bfloat16, "packed_consumer"),
        ("DS-V4.1-Flash", "mxfp4", "relu_strict", torch.float32, "det_consumer"),
    ):
        if full and role != "det_consumer":
            continue
        weight = (
            torch.bfloat16
            if role == "packed_consumer" or model == "GLM-5.3-Flash"
            else torch.float32
        )
        for batch in (1, 2):
            yield model, encoding, mode, dtype, role, weight, batch, False


def test_return_topk_scores(
    model, encoding, mode, dtype, role, weight, batch, long_context
):
    _check_score_graph(model, encoding, mode, dtype, role, weight, batch, long_context)


@pytest.mark.parametrize("model", ["Qwen3.8-Flash-Next", "GLM-5.3-Flash", "DS-V3.2"])
def test_return_scores_with_fp16_accumulation(model):
    _check_score_graph(
        model,
        "fp8",
        "native_fp16",
        torch.float16,
        "ordinary",
        torch.float32,
        batch=2,
        long_context=True,
        acc_dtype=torch.float16,
    )


@pytest.mark.parametrize("model", ["GLM-5.3-Flash", "DS-V4-Flash"])
@pytest.mark.parametrize("mode", ["relu_fast", "relu_strict"])
def test_primsts_return_topk_scores(model, mode):
    _check_score_graph(
        model,
        "fp8",
        mode,
        torch.float32,
        "ordinary",
        torch.float32,
        1,
        False,
        backend="primsts",
    )


@pytest.mark.parametrize("mode", ["relu_fast", "relu_strict"])
def test_primsts_return_scores_mixed_recovery(mode):
    _check_score_graph(
        "DS-V4-Flash",
        "fp8",
        mode,
        torch.float32,
        "ordinary",
        torch.float32,
        1,
        True,
        backend="primsts",
        tied_row=True,
    )


def test_primsts_return_scores_after_banked_overflow():
    from dataclasses import replace

    _blackwell()
    rows, keys, heads, top_k, ratio = 32, 65536, 64, 512, 4
    q = torch.ones(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    keys_fp32 = torch.ones(keys, 128, device="cuda")
    # The large plateau passes K2's threshold and fills the banks. Include
    # a few higher scores that must appear in any valid set of winners.
    keys_fp32[::8192] = 2
    k = keys_fp32.to(q.dtype)
    scale = torch.ones(keys, device="cuda")
    weights = torch.ones(rows, heads, device="cuda")
    op = FP8MQATopKWrapper(
        backend="primsts",
        model_config="DS-V4-Flash",
        max_batch_size=1,
        max_chunk_size=rows,
        max_context_length=keys * ratio,
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        math_mode="relu_fast",
        device="cuda",
        return_topk_scores=True,
    )
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys * ratio], dtype=torch.int32, device="cuda")
    op.plan(qo, kv)
    # Bind the K pool with one eager run.
    op.run(q, weights, k, k_scale=scale)
    try:
        plan = op._capacity_plan
        engine = plan._engine
        assert engine.emits_scores and engine._candidate_plan.publication == "banked"
        recovery_position = next(
            i for i, (name, _) in enumerate(engine.stages) if name == "K4"
        )
        name, recovery = engine.stages[recovery_position]
        observed = False

        def check_pending(*args, **kwargs):
            nonlocal observed
            # K2 encodes a bank overflow as a negative count. Observe the
            # untouched K3 result at the entry to the real K4 launch.
            assert engine.counts[-1].item() < 0
            assert engine.recovery_queue[0].item() > 0
            assert plan._score_ready[-1].item() == 0
            observed = True
            recovery.compiled_fn(*args, **kwargs)

        engine.stages[recovery_position] = (
            name,
            replace(recovery, compiled_fn=check_pending),
        )
        try:
            indices, scores = op.run(q, weights, k, k_scale=scale)
        finally:
            engine.stages[recovery_position] = name, recovery
        assert observed and plan._score_ready[-1].item() == 0
        assert op.error.item() == 0 and op.repair_error.item() == 0

        winners = indices[-1].long()
        assert (winners >= 0).all() and (winners < keys).all()
        assert winners.unique().numel() == top_k
        ref = keys_fp32.sum(-1) * heads
        torch.testing.assert_close(scores[-1], ref[winners], atol=0, rtol=0)
        torch.testing.assert_close(
            scores[-1].sort(descending=True).values,
            ref.topk(top_k).values,
            atol=0,
            rtol=0,
        )
    finally:
        op.clear_pools()


def _check_score_graph(
    model,
    encoding,
    mode,
    dtype,
    role,
    weight,
    batch,
    long_context,
    acc_dtype=torch.float32,
    *,
    backend="cutedsl",
    tied_row=False,
):
    _blackwell()
    from flashinfer.experimental.attn_scores.indexer_config import MODEL_CONFIGS

    torch.manual_seed(51)
    deterministic = model in ("DS-V3.2", "GLM-5.3") or role == "det_consumer"
    sort = model in ("DS-V3.2", "Qwen3.8-Flash-Next")
    if role in ("packed_consumer", "det_consumer"):
        role = "consumer"
    heads, _, top_k, ratio = MODEL_CONFIGS[model]
    sort = sort or (batch == 2 and role == "consumer" and not deterministic)
    ratio = ratio if role == "ordinary" else 1
    rows = 256 if long_context else max(16, 256 // heads)
    keys = batch * 32768 if role == "consumer" else 4096
    if long_context:
        keys = batch * 65536

    def integer(shape, lo, hi):
        return torch.randint(lo, hi, shape, device="cuda")

    def payload(shape):
        if encoding == "mxfp4":
            data = integer((*shape, 64), 0, 256).byte()
            values = _decode_fp4(data)
        else:
            data = integer((*shape, 128), -3, 4).to(torch.float8_e4m3fn)
            values = data.float()
        if encoding == "fp8":
            return data, None, values
        scales = integer((*shape, 4), 124, 128).byte()
        return data, scales, _block_scale(values, scales)

    q, qs, qr = payload((rows, heads))
    k, ks, kr = payload((keys,))
    if tied_row:
        q[0].zero_()
        qr[0].zero_()
    if ks is None:
        ks = torch.ones(keys, device="cuda")
        if model != "Qwen3.8-Flash-Next":
            ks[::2] = 0.5
    weights = torch.full((rows, heads), 0.125, device="cuda")
    if model == "Qwen3.8-Flash-Next":
        weights.fill_(128**-0.5)
    elif mode != "relu_fast":
        weights[:, ::3] = -0.25
    weights = weights.to(weight)

    def prefix(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    lengths = [keys // batch] * batch
    if batch == 2 and role == "ordinary":
        short = rows // batch if long_context else 31
        lengths = [short, keys - short]
    q_prefix = [r * (rows // batch) for r in range(batch + 1)]
    op = FP8MQATopKWrapper(
        backend=backend,
        num_heads=heads,
        top_k=top_k,
        compression_ratio=ratio,
        max_context_length=keys * ratio,
        max_chunk_size=rows,
        max_batch_size=batch,
        device="cuda",
        model_config=model,
        qkv_dtype=encoding,
        math_mode=mode,
        logits_dtype=dtype,
        acc_dtype=acc_dtype,
        return_topk_scores=True,
        deterministic=deterministic,
        sort=sort,
        weights_dtype=weights.dtype,
        publish_candidate_blocks=role == "publisher",
        candidate_capacity=2048 if role == "consumer" else 0,
    )
    assert op.resolved_backend == backend
    qo = prefix(q_prefix)
    kv = prefix([0] + [sum(lengths[: i + 1]) * ratio for i in range(batch)])
    blocks = None
    if role == "consumer":
        blocks = (
            torch.arange(2048, device="cuda", dtype=torch.int32)
            .expand(rows, -1)
            .contiguous()
        )
        blocks[:, -1] = (
            keys // batch
            - rows // batch
            + torch.arange(rows, device="cuda") % (rows // batch)
        ) // 8
    # Bind the K pool with one eager run before capture.
    op.plan(qo, kv, num_query_rows=rows)
    op.run_scaled(
        q if qs is None else (q, qs), (k, ks), weights, candidate_blocks=blocks
    )
    if acc_dtype == torch.float16:
        assert op._capacity_plan._engine.fp16_acc
    dest = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv, num_query_rows=rows)
        ids, scores = op.run_scaled(
            q if qs is None else (q, qs),
            (k, ks),
            weights,
            out=dest,
            candidate_blocks=blocks,
        )
    for replay in range(3 if backend == "primsts" else 2):
        if replay and role != "consumer":
            lengths[-1] = top_k // 2 if replay == 2 else lengths[-1] // 2
            kv[-1] = sum(lengths) * ratio
        graph.replay()
        assert ids is dest and scores.shape == ids.shape and scores.dtype == dtype
        assert op.error.item() == 0 and op.repair_error.item() == 0
        for r in (0, rows // 2, rows - 1):
            request = int(batch == 2 and r >= q_prefix[1])
            base = sum(lengths[:request])
            visible = (
                lengths[request] * ratio - q_prefix[request + 1] + r + 1
            ) // ratio
            live = ids[r] >= 0
            assert torch.isneginf(scores[r, ~live]).all()
            expected_keys = torch.arange(visible, device="cuda")
            if blocks is not None:
                allowed = (
                    blocks[r, :, None].long() * 8 + torch.arange(8, device="cuda")
                ).flatten()
                expected_keys = allowed[allowed < visible]
            winner = ids[r, live].long()
            assert len(winner) == min(top_k, len(expected_keys))
            assert len(winner.unique()) == len(winner)
            if sort:
                assert (winner[1:] > winner[:-1]).all()
            ref = _typed_model_scores(
                qr[r : r + 1],
                kr[base : base + visible],
                weights[r : r + 1],
                mode,
                dtype,
                encoding == "fp8",
                ks[base : base + visible] if encoding == "fp8" else None,
            )[0]
            torch.testing.assert_close(
                scores[r, live].float(), ref[winner], atol=0, rtol=0
            )
            torch.testing.assert_close(
                scores[r, live].float().sort(descending=True).values,
                ref[expected_keys].topk(len(winner)).values,
                atol=0,
                rtol=0,
            )
        k.zero_()
        kr.zero_()
    if blocks is not None:
        blocks[1, 0] = blocks[1, 1]
        graph.replay()
        assert op.repair_error.item() & 0x20
        assert (ids[1] == -1).all() and torch.isneginf(scores[1]).all()


def test_return_scores_for_short_mxfp4_rows(monkeypatch):
    _blackwell()
    rows, heads, keys = 16, 32, 256
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        max_context_length=keys * 2,
        max_chunk_size=rows,
        max_batch_size=1,
        num_heads=heads,
        device="cuda",
        top_k=512,
        compression_ratio=2,
        qkv_dtype="mxfp4",
        math_mode="relu_strict",
        logits_dtype=torch.float32,
        return_topk_scores=True,
    )

    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype, device="cuda")

    q = full((rows, heads, 64), 0x77, torch.uint8)
    k = full((keys, 64), 0x77, torch.uint8)
    qs = full((rows, heads, 4), 51, torch.uint8)
    ks = full((keys, 4), 51, torch.uint8)
    ks[0].fill_(255)
    w = full((rows, heads), 1, torch.float32)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    short_qo = qo // 2
    op.plan(short_qo, short_qo, num_query_rows=rows // 2)
    plan = op._capacity_plan
    assert not plan._score_ready.any()
    plan._scores.fill_(42)
    normal = full((keys, 4), 127, torch.uint8)
    half = rows // 2
    op.run(q[:half], w[:half], k, k_scale=ks, q_scale=qs[:half])
    assert (plan._scores[rows // 2 :] == 42).all()
    op.plan(qo, qo)
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (
        selected_scores,
    )

    def fail_warmup(*args):
        raise RuntimeError("score warmup failed")

    with monkeypatch.context() as patch:
        patch.setattr(selected_scores, "bind_scores", lambda *args: (fail_warmup, ()))
        with pytest.raises(RuntimeError, match="score warmup failed"):
            op.run(q, w, k, k_scale=normal, q_scale=qs)
    assert len(plan._score_bindings) == len(plan._engines) == 1
    assert plan._k_scale is ks
    op.run(q, w, k, k_scale=normal, q_scale=qs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, scores = op.run(q, w, k, k_scale=ks, q_scale=qs)
        first_ids, first_scores = ids.clone(), scores.clone()
        ids, scores = op.run(q, w, k, k_scale=normal, q_scale=qs)
    graph.replay()
    live = first_ids > 0
    assert live.any()
    assert (first_scores[live] == math.ldexp(128 * 36 * heads, -152)).all()
    assert torch.isneginf(first_scores[~live]).all()
    assert (scores[ids >= 0] == math.ldexp(128 * 36 * heads, -76)).all()
    assert torch.isneginf(scores[ids < 0]).all()

    ends = torch.arange(1, 9, dtype=torch.int32, device="cuda") // 2
    starts = torch.zeros_like(ends)
    op.plan_ranges(starts, ends)
    ids, scores = op.run(q[:8], w[:8], k, k_scale=normal, q_scale=qs[:8])
    assert ids.shape == scores.shape == (8, 512)
    assert op.error.item() == 0
    assert (scores[ids >= 0] == math.ldexp(128 * 36 * heads, -76)).all()
    assert torch.isneginf(scores[ids < 0]).all()
    op.plan(qo, qo - 1)
    ids, scores = op.run(q, w, k, k_scale=normal, q_scale=qs)
    assert op.error.item() != 0
    assert (ids == -1).all() and torch.isneginf(scores).all()
    empty = torch.zeros_like(qo)
    op.plan(empty, empty, num_query_rows=0)
    ids, scores = op.run(q[:0], w[:0], k, k_scale=normal, q_scale=qs[:0])
    assert ids.shape == scores.shape == (0, 512)


def test_return_scores_mixed_recovery():
    from dataclasses import replace

    _blackwell()
    rows, keys, heads = 32, 16384, 64
    gen = torch.Generator(device="cuda").manual_seed(17)
    q = torch.ones(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.randint(-3, 4, (keys, 128), generator=gen, device="cuda").to(q.dtype)
    scale = torch.ones(keys, device="cuda")
    weights = torch.ones(rows, heads, device="cuda")
    op = FP8MQATopKWrapper(
        device="cuda",
        model_config="DS-V4-Flash",
        max_batch_size=1,
        max_chunk_size=rows,
        max_context_length=4 * keys,
        num_heads=heads,
        top_k=512,
        compression_ratio=4,
        return_topk_scores=True,
    )
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    op.plan(qo, torch.tensor([0, keys * 4], device="cuda", dtype=torch.int32))
    op.run(q, weights, k, k_scale=scale)
    plan = op._capacity_plan
    engine = plan._engine
    name, sampling = engine.stages[0]

    def force_miss(*args, **kwargs):
        sampling.compiled_fn(*args, **kwargs)
        engine.thresholds[0].fill_(1e20)

    engine.stages[0] = name, replace(sampling, compiled_fn=force_miss)
    ids, scores = op.run(q, weights, k, k_scale=scale)
    assert engine.recovery_queue[0].item() > 0
    assert plan._score_ready[0].item() == 0 and plan._score_ready[1:].any()
    ref = k.float().sum(-1).relu() * heads
    assert (ids >= 0).all()
    torch.testing.assert_close(scores, ref[ids.long()], rtol=0, atol=0)


@pytest.mark.parametrize("words", [0, 8])
def test_sorted_score_permutation(words):
    _blackwell()
    import cutlass
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.deterministic import (
        compile_output_sort,
    )

    k = 2048
    ids = torch.randperm(k, device="cuda", dtype=torch.int32).repeat(3, 1)
    ids *= 19 if words else 100003
    ids[1, ::3] = -1
    ids[2] = -1
    scores = torch.randn(ids.shape, dtype=torch.bfloat16, device="cuda")
    order = torch.where(ids < 0, torch.iinfo(ids.dtype).max, ids).argsort(1)
    expected_ids = ids.gather(1, order)
    expected_scores = scores.gather(1, order).masked_fill(expected_ids < 0, -torch.inf)
    compile_output_sort(k, words, cutlass.BFloat16)(ids, scores)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(scores, expected_scores)


def test_return_scores_select_stream_matches_k2_fp16_ranking():
    """Streaming K3 fallback must emit K2 ranking scores directly."""
    _blackwell()
    rows, heads, top_k, n = 64, 4, 512, 16384
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        max_context_length=n,
        max_chunk_size=rows,
        max_batch_size=1,
        num_keys=n,
        device="cuda",
        num_heads=heads,
        head_dim=128,
        top_k=top_k,
        compression_ratio=1,
        qkv_dtype="fp8",
        math_mode="native_fp16",
        logits_dtype=torch.float16,
        weights_dtype=torch.float32,
        acc_dtype=torch.float16,
        return_topk_scores=True,
    )
    # K2 rescales Q by 2**-9 in E4M3FN: 2.5 -> 2.0, 3.5 -> 4.0.
    q = torch.zeros((rows, heads, 128), device="cuda", dtype=torch.float32)
    q[:, 0, 0] = 2.5
    q[:, 0, 1] = 3.5
    q[:, 0, 2] = 64.0
    q[:, 1, 3] = 16.0
    q = q.to(torch.float8_e4m3fn)
    k = torch.zeros((n, 128), device="cuda", dtype=torch.float32)
    # High max widens histogram bins so >128 candidates share the cutoff bin,
    # forcing crossing_precounted into select_stream.
    k[:350, 2] = 64.0
    k[350:450, 1] = 16.0  # K2=64.0, unrescaled FP32=56.0
    k[450:650, 0] = 30.0  # K2=60.0, unrescaled FP32=75.0
    k[650:, 3] = 16.0
    k = k.to(torch.float8_e4m3fn)
    ks = torch.ones(n, device="cuda", dtype=torch.float32)
    ks[650:] = torch.linspace(1.0, 20.0, n - 650, device="cuda")
    w = torch.zeros((rows, heads), device="cuda", dtype=torch.float32)
    w[:, 0] = 1.0
    w[:, 1] = -1.0
    op.prepare_pool(k, k_scale=ks)
    assert op._capacity_plan._engine.fp16_acc
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    op.plan(qo, kv, num_query_rows=rows)
    ids, scores = op.run(q, w, k, k_scale=ks)
    r = rows - 1
    assert op._capacity_plan._engine.counts[r].item() >= top_k
    assert op._capacity_plan._score_ready[r].item() == 1
    row_ids, row_sc = ids[r], scores[r].float()
    mask_a = (row_ids >= 350) & (row_ids < 450)
    mask_b = (row_ids >= 450) & (row_ids < 650)
    assert int(mask_a.sum().item()) == 100 and int(mask_b.sum().item()) == 62
    assert torch.equal(row_sc[mask_a], torch.full((100,), 64.0, device="cuda"))
    assert torch.equal(row_sc[mask_b], torch.full((62,), 60.0, device="cuda"))


def test_primsts_contiguous_rejects_unsupported_heads():
    from flashinfer import FP8MQATopKWrapper

    with pytest.raises(ValueError, match="No selective prefill backend.*num_heads=16"):
        FP8MQATopKWrapper(
            num_heads=16,
            max_context_length=32768,
            max_chunk_size=8192,
            max_batch_size=1,
            device="cuda",
            top_k=512,
            math_mode="relu_fast",
            backend="primsts",
        )


def test_selective_warning_and_lazy_import_in_fresh_process():
    program = r"""
        import sys
        import warnings
        import flashinfer
        from flashinfer.api_logging import ExperimentalWarning
        assert "flashinfer.experimental.attn_scores.selective_prefill" not in sys.modules
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ExperimentalWarning)
            for _ in range(2):
                try:
                    flashinfer.FP8MQATopKWrapper(
                        num_heads=64, strategy="full", max_context_length=1024,
                        max_chunk_size=4, max_batch_size=1, device="cuda"
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError("full must be rejected")
        assert len([w for w in caught if issubclass(w.category, ExperimentalWarning)]) == 1
    """
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)], check=True, timeout=120
    )


def test_retirement_failure_does_not_block_remaining_modules(monkeypatch, caplog):
    from flashinfer.experimental.attn_scores import _topk_capacity as capacity

    events = []

    class Module:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def unload(self):
            events.append(self.name)
            if self.fail:
                raise RuntimeError("unload failed")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(capacity, "_deferred_metadata_modules", [])
    capacity._retire_metadata_module(Module("bad", fail=True))
    capacity._retire_metadata_module(Module("good"))
    capacity._drain_deferred_metadata_modules()
    assert events == ["bad", "good"]
    assert capacity._deferred_metadata_modules == []
    assert "Failed to unload a retired CUDA metadata module" in caplog.text


def _check_primsts_public_boundary(
    heads,
    math_mode,
    keys,
    top_k,
    rows,
    ratio,
    *,
    weights_dtype=torch.float32,
    resolved_backend="primsts",
):
    if not torch.cuda.is_available() or not is_sm100a_supported(torch.device("cuda")):
        pytest.skip("PrimsTS requires an SM100-class GPU")
    pytest.importorskip("cutlass")
    from flashinfer import FP8MQATopKWrapper

    q = torch.ones((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.zeros((keys, 128), device="cuda")
    k[:, 0] = 1
    k = k.to(torch.float8_e4m3fn)
    weights = torch.full((rows, heads), 1 / heads, device="cuda", dtype=weights_dtype)
    scales = (torch.arange(keys, device="cuda") + 1).float() / keys
    wrapper = FP8MQATopKWrapper(
        num_heads=heads,
        max_context_length=keys * ratio,
        max_chunk_size=((rows + 63) // 64) * 64,
        max_batch_size=1,
        device="cuda",
        top_k=top_k,
        math_mode=math_mode,
        compression_ratio=ratio,
        backend="primsts",
        weights_dtype=weights_dtype,
    )
    cuq = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    cuk = torch.tensor([0, keys * ratio], dtype=torch.int32, device="cuda")
    # Causal rows see a growing prefix of the compressed keys.
    ends = (keys * ratio - rows + torch.arange(1, rows + 1, device="cuda")).clamp_min(
        0
    ) // ratio
    # The dense score is exactly scales[key]: every head's dot is one and
    # its weight is 1/heads. Strictly increasing scales give a unique TopK.
    expected = ends[:, None] - top_k + torch.arange(top_k, device="cuda")[None, :]
    expected = torch.where(expected >= 0, expected, -1)

    def check(output):
        torch.cuda.synchronize()
        assert wrapper.resolved_backend == resolved_backend
        assert not wrapper.error.any().item()
        assert not wrapper.repair_error.any().item()
        assert torch.equal(output.sort(dim=1).values.long(), expected)

    wrapper.plan(cuq, cuk, num_query_rows=rows)
    check(wrapper.run(q, weights, k, k_scale=scales))
    check(wrapper.run(q, weights, k, k_scale=scales))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = wrapper.run(q, weights, k, k_scale=scales)
    for _ in range(2):
        graph.replay()
        check(output)
    del graph


@pytest.mark.parametrize("heads", (4, 64))
@pytest.mark.parametrize("math_mode", ("relu_fast", "relu_strict"))
@pytest.mark.parametrize(
    "keys,top_k,rows,ratio",
    (
        (4096, 1024, 4096, 1),
        (32768, 1024, 256, 4),
        (8192, 2048, 8192, 1),
        (65536, 2048, 256, 4),
    ),
)
def test_primsts_public_topk_boundaries(heads, math_mode, keys, top_k, rows, ratio):
    _check_primsts_public_boundary(heads, math_mode, keys, top_k, rows, ratio)


@pytest.mark.parametrize("heads", (4, 32, 64))
@pytest.mark.parametrize("math_mode", ("relu_fast", "relu_strict"))
def test_primsts_contract_fallback_public_replay(heads, math_mode):
    _blackwell()
    _check_primsts_public_boundary(
        heads,
        math_mode,
        32768,
        512,
        256,
        4,
        weights_dtype=torch.bfloat16,
        resolved_backend="cutedsl",
    )


@pytest.mark.parametrize("heads,top_k", ((8, 1024), (8, 2048), (64, 1024), (64, 2048)))
@pytest.mark.parametrize("math_mode", ("relu_fast", "relu_strict"))
def test_primsts_public_extended_head_topk_contract(heads, top_k, math_mode):
    _check_primsts_public_boundary(heads, math_mode, 32768, top_k, 257, 4)
