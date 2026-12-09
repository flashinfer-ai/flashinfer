# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Behavioral coverage of the selective selector and recovery entry points."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
        and importlib.util.find_spec("cutlass") is not None
    ),
    reason="requires Blackwell and CuTe DSL",
)


def _assert_topk(output, scores, starts=None):
    starts = [0] * len(scores) if starts is None else starts
    for row, (dense, start) in enumerate(zip(scores, starts, strict=True)):
        count = min(output.shape[1], dense.numel())
        indices = output[row, :count].long() - start
        assert indices.unique().numel() == count, f"duplicate indices in row {row}"
        assert ((indices >= 0) & (indices < dense.numel())).all(), f"row {row}"
        torch.testing.assert_close(
            dense[indices].sort().values,
            dense.topk(count).values.sort().values,
            rtol=0,
            atol=0,
            msg=lambda message: f"row {row}: {message}",
        )
        assert (output[row, count:] == -1).all(), f"padding in row {row}"


def _queue_ids(queue):
    stored = queue.tolist()
    return sorted(stored[1 : 1 + stored[0]])


def _pooled_select(scores, starts, thresholds, k, segments, qblock, request_queue=None):
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.pooled_selection import (
        compile_pooled_selector,
    )

    rows = len(scores)
    capacity = 4 * k
    span = capacity // segments
    arena = torch.zeros((rows, 8 + capacity), dtype=torch.int64, device="cuda")
    cursors = torch.zeros((rows, 1 + segments), dtype=torch.int32, device="cuda")
    lower = torch.tensor(starts, dtype=torch.int32, device="cuda")
    upper = lower + torch.tensor(
        [score.numel() for score in scores], dtype=torch.int32, device="cuda"
    )
    proposal = torch.full((rows, 288), -torch.inf, device="cuda")
    for row, (score, start) in enumerate(zip(scores, starts, strict=True)):
        proposal[row, -30] = score.max()
        admitted = torch.where(score >= thresholds[row])[0]
        cursors[row, 0] = admitted.numel()
        for bank in range(segments):
            indices = admitted[admitted % segments == bank]
            cursors[row, bank + 1] = indices.numel()
            # The reservation cursor includes entries dropped by a full bank.
            kept = indices[:span]
            bits = score[kept].view(torch.int32).to(torch.int64)
            first = 8 + bank * span
            arena[row, first : first + kept.numel()] = (bits << 32) | (start + kept)
    counts = torch.zeros_like(lower)
    output = torch.full((rows, k), -17, dtype=torch.int32, device="cuda")
    queue = torch.zeros(rows + 2, dtype=torch.int32, device="cuda")
    select = compile_pooled_selector(
        k,
        qblock,
        segments,
        candidate_cols=capacity + 8,
        request_recovery=request_queue is not None,
    )
    ingress = queue if request_queue is None else (queue, *request_queue)
    select(arena, cursors, counts, lower, upper, output, thresholds, proposal, ingress)
    return output, queue, counts, lower, upper, proposal


def _check_pooled_selection(segments, qblock, k):
    rng = torch.Generator(device="cuda").manual_seed(921)
    scores = torch.randint(
        -32, 64, (3 * qblock, 5 * k + 64), generator=rng, device="cuda"
    ).float()
    starts = [3 * row for row in range(len(scores))]
    thresholds = scores.topk(k + 128).values[:, -1].contiguous()
    scores[qblock, : k // 2] = 65
    thresholds[qblock] = 65
    thresholds[2 * qblock] = -torch.inf
    out, queue, *_ = _pooled_select(scores, starts, thresholds, k, segments, qblock)
    assert _queue_ids(queue) == [1, 2]
    good = [row for row in range(len(scores)) if row not in (qblock, 2 * qblock)]
    _assert_topk(out[good], scores[good], [starts[row] for row in good])


def test_selector_compile_cache_across_processes(tmp_path):
    env = os.environ.copy()
    env["FLASHINFER_CACHE_DIR"] = str(tmp_path / "flashinfer")
    env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)
    env.pop("FLASHINFER_DISABLE_JIT", None)
    command = [sys.executable, str(Path(__file__).resolve())]
    subprocess.run(command, env=env, check=True, timeout=300)
    subprocess.run(
        command, env={**env, "FLASHINFER_DISABLE_JIT": "1"}, check=True, timeout=120
    )


@pytest.mark.parametrize(
    ("segments", "qblock", "k"), [(1, 1, 512), (2, 4, 512), (4, 1, 2048), (8, 4, 2048)]
)
def test_pooled_selection_and_recovery_flags(segments, qblock, k):
    _check_pooled_selection(segments, qblock, k)


def _quantized_inputs(rows, heads, key_shape):
    rng = torch.Generator(device="cuda").manual_seed(751)

    def fp8(shape):
        return torch.randint(-2, 3, shape, device="cuda", generator=rng).to(
            torch.float8_e4m3fn
        )

    def scales(shape):
        return torch.randint(1, 9, shape, device="cuda", generator=rng).float() / 8

    return (
        fp8((rows, heads, 128)),
        scales((rows, heads)),
        fp8((*key_shape, 128)),
        scales(key_shape),
    )


def _dense_scores(q, weights, keys, scales):
    return ((q.float() @ keys.float().T).relu() * weights[..., None]).sum(-2) * scales


@pytest.mark.parametrize("launch", ["one", "sms", "more_than_queue"])
def test_request_queued_recovery_runtime(launch):
    import cutlass

    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.queue_recovery_compile import (
        _compile_gemm,
    )

    batch, queries, heads, keys, k = 4, 4, 32, 1152, 512
    rows = batch * queries
    q, weights, kv, scales = _quantized_inputs(rows, heads, (batch * keys,))
    references = []
    for request in range(batch):
        qrows = slice(request * queries, (request + 1) * queries)
        krows = slice(request * keys, (request + 1) * keys)
        references.extend(
            _dense_scores(q[qrows], weights[qrows], kv[krows], scales[krows])
        )
    starts = [row // queries * keys for row in range(rows)]
    thresholds = torch.full((rows,), -torch.inf, device="cuda")
    failed = [1, 2, 3, 8, 9, 10, 11]
    thresholds[failed] = torch.inf
    marks = torch.zeros(batch, dtype=torch.int32, device="cuda")
    requests = torch.zeros(batch + 2, dtype=torch.int32, device="cuda")
    out, rows_queue, counts, lower, upper, proposal = _pooled_select(
        references, starts, thresholds, k, 1, 1, (marks, requests, queries)
    )
    assert _queue_ids(rows_queue) == failed
    assert _queue_ids(requests) == [0, 2]
    props = torch.cuda.get_device_properties(q.device)
    launch_ctas = {"one": 1, "sms": props.multi_processor_count, "more_than_queue": 3}[
        launch
    ]
    dense = torch.empty((rows, batch * keys), device="cuda")
    candidates = torch.empty((rows, 8 + 4 * k), dtype=torch.int64, device="cuda")
    counters = torch.zeros_like(marks)
    operands = (
        kv.view(torch.uint8),
        scales,
        q.view(torch.uint8).flatten(0, 1),
        weights.flatten(),
        dense,
        lower,
        upper,
        thresholds,
        counts,
        candidates,
        out,
        counters,
        requests,
        proposal,
    )
    signature = tuple((tensor.dtype, (-1, *tensor.shape[1:])) for tensor in operands)
    recover = _compile_gemm(
        "fp8",
        "recover",
        k,
        4 * k,
        False,
        cutlass.Float32,
        1,
        1,
        512,
        signature,
        False,
        (
            ("max_w_in_reg", heads),
            ("math_registers", 208),
            ("store_registers", 88),
            ("max_umma_pipeline", True),
        ),
        heads=heads,
        runtime_grid=True,
    )
    recover((*operands, rows, batch * keys), launch_ctas)
    _assert_topk(out, references, starts)


def _paged_recovery(page_size, next_n, capture=False, queues=None):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_queue_recovery import (
        FP8PrefillMQALogitsKernel,
    )

    batch, heads, k = 3, 64, 512
    rows, max_keys = batch * next_n, 4096
    pages_per_request = max_keys // page_size
    num_pages = 2 * batch * pages_per_request
    q, weights, pages, scales = _quantized_inputs(rows, heads, (num_pages, page_size))
    rng = torch.Generator(device="cuda").manual_seed(349)
    table = (
        (2 * torch.randperm(num_pages // 2, generator=rng, device="cuda"))
        .to(torch.int32)
        .reshape(batch, pages_per_request)
    )
    lengths = torch.empty(batch, dtype=torch.int32, device="cuda")
    lower = torch.zeros(rows, dtype=torch.int32, device="cuda")
    upper = torch.empty_like(lower)
    marks = torch.zeros(batch, dtype=torch.int32, device="cuda")
    request_recovery = next_n == 4
    queued_ids = [r if request_recovery else r * next_n for r in range(batch)]
    queues = queues or [queued_ids]
    # Each entry queues one row; the trailing word is the cleanup ticket.
    sources = [
        torch.tensor([len(ids), *ids, 0], dtype=torch.int32, device="cuda")
        for ids in queues
    ]
    queue = sources[0].clone()
    source = sources[0].clone()
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    counts = torch.zeros_like(lower)
    kernel = FP8PrefillMQALogitsKernel(
        num_heads=heads,
        mode="recover",
        top_k=k,
        capacity=4 * k,
        splits=1,
        paged_kv=True,
        page_size=page_size,
        next_n=next_n,
        request_recovery=request_recovery,
        math_registers=208,
        store_registers=88,
        max_umma_pipeline=True,
    )
    operands = (
        pages.view(torch.uint8).permute(1, 2, 0),
        scales.T,
        q.view(torch.uint8).flatten(0, 1),
        weights.flatten(),
        torch.empty((rows, max_keys), device="cuda"),
        lower,
        upper,
        torch.empty(rows, device="cuda"),
        counts,
        torch.empty((rows, 8 + 4 * k), dtype=torch.int64, device="cuda"),
        out,
        torch.zeros_like(marks),
        queue,
        torch.empty((rows, 288), device="cuda"),
    )
    metadata = (table, lengths, marks)
    if len(queues) > 1:
        # The chained form retires the queue and its row-slot claims in the kernel.
        row_queue = torch.zeros(batch + 2, dtype=torch.int32, device="cuda")
        metadata = (*metadata, (row_queue, counts))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    specs = tuple(from_dlpack(x, assumed_align=16) for x in operands)
    meta_specs = tuple(
        tuple(from_dlpack(t, assumed_align=16) for t in x)
        if isinstance(x, tuple)
        else from_dlpack(x, assumed_align=16)
        for x in metadata
    )
    recover = cute.compile(
        kernel.paged,
        *specs,
        cutlass.Int32(rows),
        cutlass.Int32(max_keys),
        stream,
        meta_specs,
        options="--enable-tvm-ffi",
    )

    def set_extents(values):
        lengths.copy_(torch.tensor(values, dtype=torch.int32, device="cuda"))
        offsets = torch.arange(1 - next_n, 1, dtype=torch.int32, device="cuda")
        upper.copy_((lengths[:, None] + offsets).flatten())

    def run():
        queue.copy_(source)
        if len(queues) == 1:
            marks.zero_()
        counts.zero_()
        out.fill_(-17)
        recover(*operands, rows, max_keys, metadata)

    def verify():
        expected = []
        logical_kv = pages.float()[table.long()].reshape(batch, max_keys, 128)
        logical_scales = scales[table.long()].reshape(batch, max_keys)
        for request in range(batch):
            query = slice(request * next_n, (request + 1) * next_n)
            scores = _dense_scores(
                q[query], weights[query], logical_kv[request], logical_scales[request]
            )
            expected.extend(
                s[:end] for s, end in zip(scores, upper[query].tolist(), strict=True)
            )
        _assert_topk(out, expected)
        if len(queues) > 1:
            assert queue[0].item() == 0
            assert queue[-1].item() == 0
            assert marks.count_nonzero().item() == 0
            assert counts.count_nonzero().item() == 0

    set_extents((k - 19, k, 3 * k + 37))
    run()
    verify()
    if capture:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        extents = ((3 * k + 71, k - 43, k), (k, 4 * k + 15, k - 65))
        for replay, values in enumerate(extents):
            set_extents(values)
            source.copy_(sources[(replay + 1) % len(sources)])
            graph.replay()
            verify()


@pytest.mark.parametrize(("page_size", "next_n"), [(32, 1), (64, 2), (128, 4)])
def test_paged_recovery_against_dense_topk(page_size, next_n):
    _paged_recovery(page_size, next_n)


def test_paged_recovery_graph_replays_changed_extents():
    _paged_recovery(64, 2, capture=True)


def test_paged_recovery_replays_duplicate_rows_at_shifted_slots():
    """Each request is recovered once per replay, wherever its rows are queued."""
    # Rows 2r and 2r+1 belong to request r; request 0 or 1 is queued twice.
    _paged_recovery(
        64, 2, capture=True, queues=[[0, 1, 2, 4], [4, 2, 1, 0], [3, 5, 0, 2]]
    )


def test_paged_recovery_clamps_incomplete_final_request():
    """Paged recovery stays in bounds when num_q_tokens is not a multiple of next_n."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_queue_recovery import (
        FP8PrefillMQALogitsKernel,
    )

    page_size, next_n, rows, heads, k = 64, 2, 3, 64, 512
    batch = (rows + next_n - 1) // next_n
    max_keys = 1024
    pages_per_request = max_keys // page_size
    num_pages = 2 * batch * pages_per_request
    q, weights, pages, scales = _quantized_inputs(rows, heads, (num_pages, page_size))
    table = torch.arange(
        batch * pages_per_request, dtype=torch.int32, device="cuda"
    ).reshape(batch, pages_per_request)
    lengths = torch.full((batch,), max_keys, dtype=torch.int32, device="cuda")
    lower = torch.zeros(rows, dtype=torch.int32, device="cuda")
    upper = torch.full((rows,), max_keys, dtype=torch.int32, device="cuda")
    marks = torch.zeros(batch, dtype=torch.int32, device="cuda")
    counts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    out = torch.full((rows, k), -17, dtype=torch.int32, device="cuda")
    queue = torch.tensor([1, 2, 0], dtype=torch.int32, device="cuda")
    kernel = FP8PrefillMQALogitsKernel(
        num_heads=heads,
        mode="recover",
        top_k=k,
        capacity=4 * k,
        splits=1,
        paged_kv=True,
        page_size=page_size,
        next_n=next_n,
        request_recovery=False,
        math_registers=208,
        store_registers=88,
        max_umma_pipeline=True,
    )
    operands = (
        pages.view(torch.uint8).permute(1, 2, 0),
        scales.T,
        q.view(torch.uint8).flatten(0, 1),
        weights.flatten(),
        torch.empty((rows, max_keys), device="cuda"),
        lower,
        upper,
        torch.zeros(rows, device="cuda"),
        counts,
        torch.empty((rows, 8 + 4 * k), dtype=torch.int64, device="cuda"),
        out,
        torch.zeros_like(marks),
        queue,
        torch.empty((rows, 288), device="cuda"),
    )
    metadata = (table, lengths, marks)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    specs = tuple(from_dlpack(x, assumed_align=16) for x in operands)
    meta_specs = tuple(from_dlpack(x, assumed_align=16) for x in metadata)
    recover = cute.compile(
        kernel.paged,
        *specs,
        cutlass.Int32(rows),
        cutlass.Int32(max_keys),
        stream,
        meta_specs,
        options="--enable-tvm-ffi",
    )
    recover(*operands, rows, max_keys, metadata)
    torch.cuda.synchronize()
    paged_k = pages[table[1]].reshape(-1, 128)
    paged_s = scales[table[1]].reshape(-1)
    ref = _dense_scores(q[2:3], weights[2:3], paged_k, paged_s)
    _assert_topk(out[2:3], ref, lower[2:3])


if __name__ == "__main__":
    _check_pooled_selection(1, 1, 512)
