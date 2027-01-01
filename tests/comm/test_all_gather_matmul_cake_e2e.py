"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Multi-GPU numerical test of the Cake all-gather matmul backend on an NCCL
subgroup of two, four or eight SM100 / SM103 devices: both weight layouts,
tail row counts, scratch growth (including the stale rendezvous-handle guard),
the capacity-bound prepared launcher, both torch symmetric-memory backends
(the default CUDA backend and NVSHMEM) and CUDA-graph capture of the prepared
launcher with replays interleaved with eager calls.
"""

import gc
import warnings
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.multiprocessing as mp

from flashinfer.comm import all_gather_matmul, prepare_all_gather_matmul
from flashinfer.comm.all_gather_matmul import cake_all_gather_matmul as backend
from flashinfer.utils import get_compute_capability
from tests.comm.test_helpers.distributed import file_rendezvous, gpu_cases

K = 8192
# Llama-3.1-70B column-parallel widths per tensor-parallel degree (qkv, gate_up).
ENGINE_WIDTHS = {2: (2048,), 4: (2560, 14336), 8: (1280, 7168)}


def _expected(inp, weight, group, world_size):
    gathered = torch.empty(
        world_size * inp.shape[0], inp.shape[1], dtype=inp.dtype, device=inp.device
    )
    dist.all_gather_into_tensor(gathered, inp, group=group)
    return (gathered.float() @ weight.float()).to(inp.dtype)


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def _replayed_launcher(launcher, static, device, expected_of, eager_sample, check):
    """Capture two launcher calls into one graph, replay with fresh data, interleave eager calls."""

    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        warm = launcher(static)
    torch.cuda.current_stream(device).wait_stream(capture_stream)
    check(warm, expected_of(static))
    del warm
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        captured_first = launcher(static)
        captured_second = launcher(static)
    for _replay in range(3):
        static.copy_(torch.randn_like(static))
        graph.replay()
        expected = expected_of(static)
        check(captured_first, expected)
        check(captured_second, expected)
        check(launcher(eager_sample), expected_of(eager_sample))
        del expected
    del graph, captured_first, captured_second


def _run_cake_subgroup(
    rank: int,
    world_size: int,
    init_method: str,
    dtype: torch.dtype,
    symm_backend: str,
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    if symm_backend == "NVSHMEM":
        symm_mem.set_backend("NVSHMEM")
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    symm_mem.enable_symm_mem_for_group(group.group_name)
    torch.manual_seed(41 + rank)
    rows = 384
    inp = torch.randn(rows, K, dtype=dtype, device=device)
    weight = torch.randn(K, 2048, dtype=dtype, device=device)
    expected = _expected(inp, weight, group, world_size)

    # Two consecutive calls return fresh outputs and the first is not overwritten.
    first = all_gather_matmul(inp, weight, group, backend="cake")
    _check(first, expected)
    assert backend.symmetric_memory_backend(device) == symm_backend
    first_snapshot = first.clone()
    second = all_gather_matmul(inp, weight, group, backend="cake")
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, first_snapshot, atol=0, rtol=0)
    _check(second, expected)

    # The backend callable writes a caller-provided output in place; a strided
    # input is rejected, not copied.
    from flashinfer.comm.all_gather_matmul.cake_all_gather_matmul import (
        all_gather_matmul_cake,
    )

    out = torch.full(
        (world_size * rows, 2048), float("nan"), dtype=dtype, device=device
    )
    assert all_gather_matmul_cake(inp, weight, group, backend="cake", out=out) is out
    _check(out, expected)
    with pytest.raises(ValueError, match="contiguous"):
        all_gather_matmul(inp.t().contiguous().t(), weight, group, backend="cake")

    # The engine's [N, K] parameter is consumed through its transposed view
    # (no copy); a weight with other strides is rejected.
    param = torch.randn(2048, K, dtype=dtype, device=device)
    expected_k_major = _expected(inp, param.t(), group, world_size)
    _check(all_gather_matmul(inp, param.t(), group, backend="cake"), expected_k_major)
    with pytest.raises(ValueError, match="strides"):
        all_gather_matmul(
            inp,
            torch.randn(K, 4096, dtype=dtype, device=device)[:, :2048],
            group,
            backend="cake",
        )

    # A foreign symmetric buffer freed right before a growth: torch's
    # NVSHMEM allocator before pytorch#192579 hands the next allocation at that
    # address the freed buffer's cached rendezvous handle, and the backend
    # re-allocates past the undersized handle. The buffer is sized between the
    # current scratch (512 rows per peer) and the next one (1152 rows), the
    # issue's pattern; whether the heap reuses the address depends on its
    # state, so the detections are reported, not asserted.

    foreign = symm_mem.empty(world_size, 640, K, dtype=dtype, device=device)
    symm_mem.rendezvous(foreign, group=group.group_name)
    del foreign
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    retries_before_tail = backend._RENDEZVOUS_STATS["stale_retries"]

    # Tail row counts: the output has exactly world_size * M rows and the
    # scratch grows once when a larger M arrives.
    for tail_rows in (125, 1025):
        tail_inp = torch.randn(tail_rows, K, dtype=dtype, device=device)
        tail_out = all_gather_matmul(tail_inp, param.t(), group, backend="cake")
        assert tail_out.shape == (world_size * tail_rows, 2048)
        _check(tail_out, _expected(tail_inp, param.t(), group, world_size))
        del tail_inp, tail_out
    if rank == 0:
        print(
            "[cake all-gather matmul e2e] stale rendezvous handles re-allocated after "
            f"the foreign free: {backend._RENDEZVOUS_STATS['stale_retries'] - retries_before_tail}",
            flush=True,
        )

    # Deterministic stale-handle injection on a real growth (1152 -> 2048 rows
    # per peer through the prepared path): the first rendezvous of the new
    # scratch is reported with half its buffer size, the backend parks that
    # allocation and re-allocates, the parked allocation is released and the
    # process-wide warning fires on the first detection only.
    real_rendezvous = symm_mem.rendezvous
    injected = {}

    class _Undersized:
        def __init__(self, handle):
            self._handle = handle

        def __getattr__(self, name):
            return getattr(self._handle, name)

        @property
        def buffer_size(self):
            return int(self._handle.buffer_size) // 2

    def undersized_rendezvous(tensor, group=None):
        handle = real_rendezvous(tensor, group=group)
        if "parked" not in injected and tensor.numel() == world_size * 2048 * K:
            injected["parked"] = weakref.ref(tensor)
            return _Undersized(handle)
        return handle

    retries_before = backend._RENDEZVOUS_STATS["stale_retries"]
    grown_inp = torch.randn(2048, K, dtype=dtype, device=device)
    symm_mem.rendezvous = undersized_rendezvous
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            grown = prepare_all_gather_matmul(
                grown_inp, param.t(), group, backend="cake", max_rows=2048
            )
    finally:
        symm_mem.rendezvous = real_rendezvous
    assert "parked" in injected
    assert backend._RENDEZVOUS_STATS["stale_retries"] == retries_before + 1
    warned = any("pytorch#192579" in str(w.message) for w in caught)
    assert warned == (retries_before == 0)
    grown_out = grown(grown_inp)
    _check(grown_out, _expected(grown_inp, param.t(), group, world_size))
    torch.cuda.synchronize(device)
    gc.collect()
    assert injected["parked"]() is None
    del grown, grown_inp, grown_out

    # The backend keeps no reference to the caller's tensors.
    inp_ref = weakref.ref(inp)
    weight_ref = weakref.ref(weight)
    torch.cuda.synchronize(device)
    del first, first_snapshot, second, expected, expected_k_major, out, inp, weight
    gc.collect()
    assert inp_ref() is None
    assert weight_ref() is None

    # A different input on another stream reuses the same symmetric scratch.
    producer_stream = torch.cuda.Stream(device=device)
    torch.manual_seed(141 + rank)
    with torch.cuda.stream(producer_stream):
        inp = torch.randn(rows, K, dtype=dtype, device=device)
        weight = torch.randn(K, 2048, dtype=dtype, device=device)
        expected = _expected(inp, weight, group, world_size)
        result = all_gather_matmul(inp, weight, group, backend="cake")
    torch.cuda.current_stream(device).wait_stream(producer_stream)
    _check(result, expected)
    del inp, weight, expected, result, param

    # Capacity-bound prepared launcher on the engine widths of this
    # tensor-parallel degree with the engine's [N, K] parameters: one
    # collective at preparation, then any row count up to max_rows.
    if dtype == torch.bfloat16:
        for n in ENGINE_WIDTHS[world_size]:
            engine_param = torch.randn(n, K, dtype=dtype, device=device)
            sample = torch.randn(512, K, dtype=dtype, device=device)
            launcher = prepare_all_gather_matmul(
                sample, engine_param.t(), group, backend="cake", max_rows=2048
            )
            prepared_stream = torch.cuda.Stream(device=device)
            prepared_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(prepared_stream):
                prepared_first = launcher(sample)
                prepared_first_snapshot = prepared_first.clone()
                sample.neg_()
                prepared_second = launcher(sample)
            torch.cuda.current_stream(device).wait_stream(prepared_stream)
            sample.neg_()
            prepared_expected = _expected(sample, engine_param.t(), group, world_size)
            assert prepared_first.data_ptr() != prepared_second.data_ptr()
            torch.testing.assert_close(
                prepared_first, prepared_first_snapshot, atol=0, rtol=0
            )
            _check(prepared_first, prepared_expected)
            _check(prepared_second, -prepared_expected)
            # The 125-row call pads to one 128-row tile; at the four-rank
            # N = 14336 width, on an architecture whose tile-order point table
            # lists that call, it runs the one-CTA main's tile-order twin (the
            # same launch and grid; only the tile walk differs).
            for served_rows in (125, 1025, 2048):
                served = torch.randn(served_rows, K, dtype=dtype, device=device)
                served_out = launcher(served)
                assert served_out.shape == (world_size * served_rows, n)
                _check(
                    served_out, _expected(served, engine_param.t(), group, world_size)
                )
                del served, served_out
            with pytest.raises(ValueError, match=r"\[1, 2048\]"):
                launcher(torch.randn(2049, K, dtype=dtype, device=device))
            with pytest.raises(ValueError, match="contiguous"):
                launcher(torch.randn(512, 2 * K, dtype=dtype, device=device)[:, :K])
            # The prepared launcher is CUDA-graph capturable: two calls in one
            # graph, three replays with fresh static input, an eager call
            # between replays. 512 rows at world sizes 4 and 8 take the
            # PDL-chained SM push route (N within the route's width ceiling),
            # 1024 rows the copy-engine route -- except the eight-rank N = 1280
            # call on an architecture whose SM push band lists it, which takes
            # the SM push route at its launch row; both are captured.
            for static_rows in (512, 1024):
                static = torch.randn(static_rows, K, dtype=dtype, device=device)
                _replayed_launcher(
                    launcher,
                    static,
                    device,
                    lambda x: _expected(x, engine_param.t(), group, world_size),
                    sample,
                    _check,
                )
                del static
            # Growth after capture is refused: a graph captured from the
            # launcher bakes the addresses of the current scratch generation
            # on every rank, so a later eager call beyond the prepared
            # capacity raises a named error before any collective (prepare
            # with max_rows covering every call before capturing). The
            # captured graph keeps replaying correctly and the launcher still
            # serves both routes.
            if n == ENGINE_WIDTHS[world_size][0]:
                graph_static = torch.randn(512, K, dtype=dtype, device=device)
                growth_stream = torch.cuda.Stream(device=device)
                growth_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(growth_stream):
                    warm = launcher(graph_static)
                torch.cuda.current_stream(device).wait_stream(growth_stream)
                del warm
                growth_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(growth_graph, stream=growth_stream):
                    captured_out = launcher(graph_static)
                grown = torch.randn(8192, K, dtype=dtype, device=device)
                with pytest.raises(RuntimeError, match="captured into a CUDA graph"):
                    all_gather_matmul(grown, engine_param.t(), group, backend="cake")
                for _replay in range(2):
                    graph_static.copy_(torch.randn_like(graph_static))
                    growth_graph.replay()
                    replay_expected = _expected(
                        graph_static, engine_param.t(), group, world_size
                    )
                    _check(captured_out, replay_expected)
                    del replay_expected
                for served_rows in (512, 1024):
                    served = torch.randn(served_rows, K, dtype=dtype, device=device)
                    served_expected = _expected(
                        served, engine_param.t(), group, world_size
                    )
                    _check(launcher(served), served_expected)
                    del served, served_expected
                del growth_graph, captured_out, graph_static, grown
            # Capture refuses to grow the scratch: a larger call must be prepared eagerly.
            oversized = torch.randn(4096, K, dtype=dtype, device=device)
            refusal_stream = torch.cuda.Stream(device=device)
            refusal_graph = torch.cuda.CUDAGraph()
            with (
                pytest.raises(RuntimeError, match="inside CUDA-graph capture"),
                torch.cuda.graph(refusal_graph, stream=refusal_stream),
            ):
                all_gather_matmul(oversized, engine_param.t(), group, backend="cake")
            del refusal_graph, oversized
            del launcher, engine_param, sample, prepared_first, prepared_second
            del prepared_first_snapshot, prepared_expected
    # The 512-row calls of tensor-parallel degree 8 at every width class the SM
    # push route resolves to there -- bf16: the 128-wide main at N = 256 / 512
    # ([N, K] parameter) and at an N-major [K, N] weight of N = 512, the 256-wide
    # main at an N-major weight of N = 1280 (the [N, K] N = 1280 call is above);
    # fp16: the 256-wide main at N = 256 and N = 1280 ([N, K]) and at an N-major
    # N = 1280 weight. A launcher prepared with max_rows=512 serves each eagerly,
    # serves a shorter call through the same workspace, and captures it into a
    # graph (two calls, three replays with fresh static input, an eager call
    # between replays), so every width class a device's readiness slice table
    # can list at these rows is exercised on both paths. The group's workspace
    # already holds the 2048-row pitch of the growth above (a prepared launcher
    # never shrinks it), so these calls run on that generation; at this
    # tensor-parallel degree its readiness pad view and ticket counters are
    # sized by the 512-row slice row either way (four words per rank row at
    # both pitches), and the 512-row pad view itself is pinned by the unit
    # tests of the backend.
    if world_size == 8:
        if dtype == torch.bfloat16:
            widths = ((256, True), (512, True), (512, False), (1280, False))
        else:
            widths = ((256, True), (1280, True), (1280, False))
        for n, k_major in widths:
            engine_param = torch.randn(
                (n, K) if k_major else (K, n), dtype=dtype, device=device
            )
            weight = engine_param.t() if k_major else engine_param
            sample = torch.randn(512, K, dtype=dtype, device=device)
            launcher = prepare_all_gather_matmul(
                sample, weight, group, backend="cake", max_rows=512
            )
            served = launcher(sample)
            assert served.shape == (world_size * 512, n)
            _check(served, _expected(sample, weight, group, world_size))
            shorter = torch.randn(125, K, dtype=dtype, device=device)
            _check(launcher(shorter), _expected(shorter, weight, group, world_size))
            static = torch.randn(512, K, dtype=dtype, device=device)
            _replayed_launcher(
                launcher,
                static,
                device,
                lambda x: _expected(x, weight, group, world_size),
                sample,
                _check,
            )
            with pytest.raises(ValueError, match=r"\[1, 512\]"):
                launcher(torch.randn(513, K, dtype=dtype, device=device))
            del launcher, engine_param, weight, sample, served, shorter, static

    torch.cuda.synchronize(device)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", gpu_cases([2, 4, 8]))
@pytest.mark.skipif(
    torch.cuda.device_count() == 0
    or get_compute_capability(torch.device("cuda:0")) not in ((10, 0), (10, 3)),
    reason="Cake all-gather matmul e2e requires SM100 or SM103",
)
@pytest.mark.parametrize(
    "dtype, symm_backend",
    [
        (torch.bfloat16, "CUDA"),
        (torch.float16, "CUDA"),
        pytest.param(
            torch.bfloat16,
            "NVSHMEM",
            marks=pytest.mark.skipif(
                not symm_mem.is_nvshmem_available(),
                reason="torch symmetric memory has no NVSHMEM backend here",
            ),
        ),
    ],
)
def test_all_gather_matmul_cake_arbitrary_subgroup(world_size, dtype, symm_backend):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} GPUs")
    with file_rendezvous() as init_method:
        mp.spawn(
            _run_cake_subgroup,
            args=(world_size, init_method, dtype, symm_backend),
            nprocs=world_size,
            join=True,
        )
