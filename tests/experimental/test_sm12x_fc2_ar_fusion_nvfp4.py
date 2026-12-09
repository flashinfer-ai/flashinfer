# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 FC2 finalize all-reduce correctness and workspace contracts under TP2/TP4."""

from datetime import timedelta
import os

import pytest
import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda

from types import SimpleNamespace

from flashinfer.experimental.sm12x_fc2_ar_fusion import (
    moe_fp4_fc2_ar_fusion as allreduce,
)
from flashinfer.experimental.sm12x_fc2_ar_fusion import moe_fp4_route_prepare as prepare
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
    moe_fp4_q0_route_triton as core_route,
)
from flashinfer.experimental.sm12x_fc2_ar_fusion import (
    create_fc2_ar_fusion_workspace,
    fc2_ar_fusion,
    prepare_fc2_ar_fusion,
)
from tests.experimental.test_helpers.sm12x_fc2_ar_reference import (
    _build,
    _reference,
    _dequant,
    _logical_sf,
    calc_diff,
    ceil_div,
)

route = SimpleNamespace(
    **{
        name: getattr(core_route, name)
        for name in (
            "prepare_nvfp4_worklist",
            "make_nvfp4_worklist_workspace",
            "make_nvfp4_route_meta_workspace",
        )
    },
    build_nvfp4_worklist=prepare.build_nvfp4_worklist,
    nvfp4_route_meta_triton=prepare.nvfp4_route_meta_triton,
)


@pytest.fixture(scope="module")
def tp_group():
    if int(os.environ.get("WORLD_SIZE", "1")) not in (2, 4):
        pytest.skip("requires torchrun --nproc_per_node=2 or 4 and SM120 GPUs")
    rank = int(os.environ["LOCAL_RANK"])
    if not torch.cuda.is_available() or torch.cuda.device_count() < int(
        os.environ["WORLD_SIZE"]
    ):
        pytest.skip("requires the requested CUDA GPU count")
    if torch.cuda.get_device_capability(rank) != (12, 0):
        pytest.skip("requires SM120")
    torch.cuda.set_device(rank)
    initialized = not dist.is_initialized()
    if initialized:
        dist.init_process_group("gloo", timeout=timedelta(seconds=300))
    yield dist.group.WORLD
    if initialized:
        dist.destroy_process_group()


def _case(tokens, hidden, counts, rank, *, k=128, empty=False, bm=8):
    inputs, down, _ = _build(counts, hidden, k, seed=31)
    a_q, a_scale, b_q, b_scale, offsets, weight_scale, input_scale = inputs
    weight_scale.mul_(1 + rank / 8)
    src_token = (
        rank - torch.arange(a_q.shape[0], device="cuda", dtype=torch.int32)
    ) % tokens
    pair_scales = (
        torch.arange(a_q.shape[0], device="cuda", dtype=torch.float32) % 8 + 1
    ) / 36
    if empty:
        offsets.zero_()
        pair_scales.zero_()
    worklist, workcount = route.prepare_nvfp4_worklist(offsets, a_q.shape[0], bm)
    shared = (
        (
            torch.arange(tokens * hidden, device="cuda", dtype=torch.float32).reshape(
                tokens, hidden
            )
            % 13
            - 6
        )
        / 32
        + rank / 8
    ).to(torch.bfloat16)
    expected = (
        torch.zeros_like(shared)
        if empty
        else _reference(
            down,
            src_token,
            pair_scales,
            weight_scale,
            input_scale,
            tokens,
            offsets=offsets,
        )
    )
    args = (
        a_q,
        a_scale,
        b_q,
        b_scale,
        offsets,
        src_token,
        pair_scales,
        weight_scale,
        input_scale,
        tokens,
        shared,
    )
    return args, expected, dict(worklist=worklist, workcount=workcount)


def _check(workspace, output, shared, expected, *, routed=None):
    torch.cuda.synchronize(workspace.device)
    if routed is None:
        routed = workspace.routed[: shared.shape[0]]
    partials = [None] * workspace.world_size
    dist.all_gather_object(partials, (routed + shared).cpu(), group=workspace.group)
    reduced = partials[0]
    for partial in partials[1:]:
        reduced = reduced + partial
    local = dict(
        diff=float(calc_diff(routed.float(), expected.float())),
        exact=torch.equal(output.cpu(), reduced),
        cleared=bool((workspace._local_ipc == 0).all().item()),
    )
    outcomes = [None] * workspace.world_size
    dist.all_gather_object(outcomes, local, group=workspace.group)
    assert all(
        item["diff"] < 2e-3 and item["exact"] and item["cleared"] for item in outcomes
    ), outcomes


def _prepare(args, workspace, work, bm=8):
    prepare_fc2_ar_fusion(
        args[4], int(args[0].shape[0]), args[9], workspace, tile_m=bm, **work
    )


def _invoke(args, workspace, work, **kwargs):
    _prepare(args, workspace, work, kwargs.get("tile", (8, 128, 128))[0])
    tile = kwargs.pop("tile", None)
    width = kwargs.pop("release_columns", None)
    tactic = (8 if tile is None else tile[0], 1024 if width is None else width)
    return fc2_ar_fusion(*args, workspace, **work, tactic=tactic, **kwargs)


def test_fc2_ar_fusion_unit_worklist_cache(tp_group, monkeypatch):
    rank = dist.get_rank(tp_group)
    original, compiled = allreduce._COMPILED, {}
    with monkeypatch.context() as patch:
        patch.setattr(allreduce, "_COMPILED", compiled)
        assert not compiled
        first_kernel = None
        for tokens, hidden, counts in ((1, 128, [1]), (8, 1024, [0, 1, 0, 9])):
            workspace = create_fc2_ar_fusion_workspace(
                tp_group, tokens, hidden, device=rank
            )
            args, expected, work = _case(tokens, hidden, counts, rank)
            try:
                output = _invoke(
                    args, workspace, work, release_columns=1024, enable_pdl=True
                )
                _check(workspace, output, args[-1], expected)
                assert len(compiled) == 1
                kernel = next(iter(compiled.values()))
                if first_kernel is None:
                    first_kernel = kernel
                else:
                    assert kernel is first_kernel
            finally:
                workspace.destroy()
    for key, function in compiled.items():
        original.setdefault(key, function)


@pytest.mark.parametrize("bm", (8, 16))
@pytest.mark.parametrize("release_columns", (512, 1024, 2048))
@pytest.mark.parametrize("enable_pdl", (False, True))
@pytest.mark.parametrize("tokens,hidden", ((8, 1024), (5, 1152)))
def test_fc2_ar_fusion_tactics(
    tp_group, bm, release_columns, enable_pdl, tokens, hidden
):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, tokens, hidden, device=rank)
    args, expected, work = _case(tokens, hidden, [0, 1, 0, 33], rank, bm=bm)
    try:
        output = _invoke(
            args,
            workspace,
            work,
            tile=(bm, 128, 128),
            release_columns=release_columns,
            enable_pdl=enable_pdl,
        )
        _check(workspace, output, args[-1], expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(3):
                _invoke(
                    args,
                    workspace,
                    work,
                    tile=(bm, 128, 128),
                    release_columns=release_columns,
                    enable_pdl=enable_pdl,
                )
        workspace.epoch[0].fill_(2147483646)
        graph.replay()
        _check(workspace, output, args[-1], expected)
        assert int(workspace.epoch[0].item()) == -2147483647
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_workspace_reuse(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 17, 1152, device=rank)
    cases = [_case(tokens, 1152, [tokens], rank) for tokens in (17, 1, 17)]
    cases[-1][0][-1].add_(rank + 1)
    widths = (1024, 512, 1024)
    outputs = [torch.empty_like(args[-1]) for args, _, _ in cases]
    skew = torch.zeros(4096, device=workspace.device)
    try:
        for (args, _, work), width, output in zip(cases, widths, outputs, strict=True):
            _invoke(args, workspace, work, release_columns=width, out=output)
        torch.cuda.synchronize(workspace.device)
        dist.barrier(group=tp_group)
        partials = []
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for index, ((args, _, work), width, output) in enumerate(
                zip(cases, widths, outputs, strict=True)
            ):
                if rank == index:
                    for _ in range(8):
                        skew.add_(1)
                _invoke(args, workspace, work, release_columns=width, out=output)
                partials.append(workspace.routed[: args[9]].clone())
        dist.barrier(group=tp_group)
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize(workspace.device)
            for (args, expected, _), output, partial in zip(
                cases, outputs, partials, strict=True
            ):
                _check(workspace, output, args[-1], expected, routed=partial)
    finally:
        workspace.destroy()
    workspace.destroy()
    with pytest.raises(RuntimeError, match="not available"):
        workspace._check_stream()


@pytest.mark.parametrize("bm", (8, 16))
def test_fc2_ar_fusion_pipeline_reuse(tp_group, bm):
    rank = dist.get_rank(tp_group)
    hidden = 4096
    config = allreduce.CuteDslSm120GroupedNvfp4Fc2ArFusionOp(
        hidden, 640, (bm, 128, 128)
    ).cfg
    sms = torch.cuda.get_device_properties(rank).multi_processor_count
    column_tiles = ceil_div(hidden, 128)
    groups = ceil_div((config.sched_stages + 1) * sms, column_tiles) + 1
    tokens = groups * bm
    workspace = create_fc2_ar_fusion_workspace(tp_group, tokens, hidden, device=rank)
    args, expected, work = _case(tokens, hidden, [tokens], rank, k=640, bm=bm)
    try:
        assert groups * column_tiles > (config.sched_stages + 1) * sms
        assert ceil_div(640, 128) > config.ab_stage
        output = _invoke(args, workspace, work, tile=(bm, 128, 128))
        _check(workspace, output, args[-1], expected)
        for column in range(0, hidden, 128):
            assert (
                calc_diff(
                    workspace.routed[:, column : column + 128].float(),
                    expected[:, column : column + 128].float(),
                )
                < 2e-3
            )
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_empty_worklist_with_capacity(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 1024, device=rank)
    args, expected, work = _case(8, 1024, [8], rank, empty=True)
    try:
        assert args[0].shape[0] > 0 and int(work["workcount"].item()) == 0
        workspace.routed.fill_(float("nan"))
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_rejects_zero_packed_rows(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, _, work = _case(8, 128, [0], rank, empty=True)
    try:
        assert args[0].shape[0] == 0 and int(work["workcount"].item()) == 0
        epoch = workspace.epoch.clone()
        compiled = len(allreduce._COMPILED)
        torch.cuda.synchronize(workspace.device)
        with pytest.raises(ValueError, match="at least one packed routed row"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(graph),
            pytest.raises(ValueError, match="at least one packed routed row"),
        ):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        graph.replay()
        torch.cuda.synchronize(workspace.device)
        assert torch.equal(workspace.epoch, epoch)
        assert len(allreduce._COMPILED) == compiled
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_ready_epoch_wrap(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 4096, device=rank)
    args, expected, work = _case(8, 4096, [1, 0, 9], rank)
    try:
        for width, previous in ((2048, 0), (512, -1), (1024, 2147483647), (512, -1)):
            workspace.ready.zero_()
            workspace.epoch[0].fill_(previous)
            output = _invoke(
                args, workspace, work, release_columns=width, enable_pdl=True
            )
            _check(workspace, output, args[-1], expected)
            epoch = (previous + 1 + 2147483648) % 4294967296 - 2147483648
            assert int(workspace.epoch[0].item()) == epoch
            assert bool(
                (workspace.ready[: ceil_div(4096, width)] == epoch).all().item()
            )
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_work_capacity():
    allreduce._validate_work_capacity(134217727, 1, 128, 2048)
    with pytest.raises(ValueError, match="scheduler"):
        allreduce._validate_work_capacity(134217728, 1, 128, 2048)
    with pytest.raises(ValueError, match="scheduler"):
        allreduce._validate_work_capacity(1080000000, 1, 128, 2048)
    with pytest.raises(ValueError, match="communication"):
        allreduce._validate_work_capacity(1, 8388608, 128, 2048)


def test_fc2_ar_fusion_constructor_device_nccl(tp_group):
    rank = dist.get_rank(tp_group)
    group = dist.new_group(backend="nccl", timeout=timedelta(seconds=120))
    try:
        torch.cuda.set_device((rank + 1) % dist.get_world_size(tp_group))
        with pytest.raises(ValueError, match="max_num_tokens"):
            create_fc2_ar_fusion_workspace(
                group, 0 if rank == 1 else 8, 128, device=rank
            )
    finally:
        torch.cuda.set_device(rank)
        dist.destroy_process_group(group)


def test_fc2_ar_fusion_more_than_32_bands(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 16512, device=rank)
    args, expected, work = _case(8, 16512, [8], rank)
    try:
        output = _invoke(args, workspace, work, release_columns=512, enable_pdl=True)
        _check(workspace, output, args[-1], expected)
        assert bool((workspace.ready[:33] == workspace.epoch[0]).all().item())
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_input_device_stream(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 1024, device=rank)
    args, expected, work = _case(8, 1024, [0, 1, 0, 9], rank)
    try:
        torch.cuda.set_device((rank + 1) % dist.get_world_size(tp_group))
        output = _invoke(args, workspace, work)
        assert torch.cuda.current_device() == (rank + 1) % dist.get_world_size(tp_group)
        _check(workspace, output, args[-1], expected)
        with (
            torch.cuda.device(rank),
            torch.cuda.stream(torch.cuda.Stream(device=rank)),
            pytest.raises(RuntimeError, match="already bound"),
        ):
            _invoke(args, workspace, work)
    finally:
        torch.cuda.set_device(rank)
        workspace.destroy()


def test_fc2_ar_fusion_custom_out_and_rebind(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, expected, work = _case(8, 128, [8], rank)
    output = torch.empty_like(args[-1])
    stream = torch.cuda.Stream(device=rank)
    try:
        initial = _invoke(args, workspace, work)
        _check(workspace, initial, args[-1], expected)
        workspace.output.fill_(float("nan"))
        output.fill_(float("nan"))
        torch.cuda.synchronize(workspace.device)
        workspace.rebind_stream()
        with torch.cuda.stream(stream):
            result = _invoke(args, workspace, work, out=output)
        assert result is output
        _check(workspace, output, args[-1], expected)
        assert bool(torch.isnan(workspace.output).all().item())
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_cold_capture_rejects(tp_group, monkeypatch):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, expected, work = _case(8, 128, [8], rank)
    try:
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
        epoch = workspace.epoch.clone()
        output.fill_(float("nan"))
        torch.cuda.synchronize(workspace.device)
        with monkeypatch.context() as patch:
            patch.setattr(allreduce, "_COMPILED", {})
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _prepare(args, workspace, work)
                with pytest.raises(RuntimeError, match="tactic"):
                    allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                        *args, workspace, **work
                    )
            graph.replay()
            torch.cuda.synchronize(workspace.device)
            assert int(workspace.epoch[0].item()) == int(epoch[0].item()) + 1
            assert bool(torch.isnan(output).all().item())
            assert not allreduce._COMPILED
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


@pytest.mark.parametrize(
    "tokens,top_k,experts,active",
    ((8, 1, 3, True), (33, 8, 3, True), (8, 1, 1025, True), (8, 1, 3, False)),
)
def test_fc2_ar_fusion_route_meta_prepare(tp_group, tokens, top_k, experts, active):
    rank = dist.get_rank(tp_group)
    pairs, hidden = tokens * top_k, 128
    inputs, down, _ = _build([pairs, *([0] * (experts - 1))], hidden, 128, seed=37)
    a_q, a_scale, b_q, b_scale, _, weight_scale, input_scale = inputs
    ids = torch.full(
        (tokens, top_k), 0 if active else -1, dtype=torch.int32, device=rank
    )
    weights = (torch.arange(pairs, device=rank).reshape_as(ids) % 8 + 1).float() / 36
    metadata = route.make_nvfp4_route_meta_workspace(ids, experts, tile_m=8)
    workspace = create_fc2_ar_fusion_workspace(tp_group, tokens, hidden, device=rank)
    shared = torch.full(
        (tokens, hidden), (rank + 1) / 8, dtype=torch.bfloat16, device=rank
    )
    args = (
        a_q,
        a_scale,
        b_q,
        b_scale,
        metadata.offsets,
        metadata.token_map,
        metadata.token_weights,
        weight_scale,
        input_scale,
        tokens,
        shared,
    )
    work = dict(worklist=metadata.worklist, workcount=metadata.workcount)

    def prepare(enabled=True):
        return route.nvfp4_route_meta_triton(
            ids,
            weights,
            experts,
            metadata,
            tile_m=8,
            prepare_fc2_ar=enabled,
            fc2_ar_workspace=workspace if enabled else None,
        )

    def expected():
        return (
            _reference(
                down,
                args[5],
                args[6],
                weight_scale,
                input_scale,
                tokens,
                offsets=metadata.offsets,
            )
            if active
            else torch.zeros_like(shared)
        )

    try:
        if tokens == 8 and experts == 3 and active:
            workspace.routed.fill_(7)
            workspace.completed.fill_(9)
            workspace.ready.fill_(11)
            workspace.epoch[0].fill_(17)
            prepare(False)
            torch.cuda.synchronize(rank)
            assert bool((workspace.routed == 7).all().item())
            assert bool((workspace.completed == 9).all().item())
            assert bool((workspace.ready == 11).all().item())
            assert int(workspace.epoch[0].item()) == 17 and workspace._prepared is None
        previous_values = (
            (2147483647, -1) if tokens == 8 and experts == 3 and active else (0,)
        )
        for previous in previous_values:
            workspace.routed.fill_(float("nan"))
            workspace.completed.fill_(9)
            workspace.epoch[0].fill_(previous)
            prepare()
            torch.cuda.synchronize(rank)
            epoch = (previous + 1 + 2147483648) % 4294967296 - 2147483648
            assert int(workspace.epoch[0].item()) == epoch
            assert bool((workspace.ready == previous).all().item())
            assert bool((workspace.completed == 0).all().item())
            assert bool((workspace.routed == 0).all().item())
            assert int(metadata.workcount.item()) == (
                ceil_div(pairs, 8) if active else 0
            )
            output = allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, **work
            )
            _check(workspace, output, shared, expected())
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            prepare()
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        for _ in range(3):
            graph.replay()
            _check(workspace, output, shared, expected())
        handle = cuda.CUgraph(graph.raw_cuda_graph())
        error, _, count = cuda.cuGraphGetNodes(handle, 0)
        assert error == cuda.CUresult.CUDA_SUCCESS
        error, nodes, _ = cuda.cuGraphGetNodes(handle, count)
        assert error == cuda.CUresult.CUDA_SUCCESS
        names = []
        for node in nodes:
            error, kind = cuda.cuGraphNodeGetType(node)
            assert error == cuda.CUresult.CUDA_SUCCESS
            if kind == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                error, params = cuda.cuGraphKernelNodeGetParams(node)
                assert error == cuda.CUresult.CUDA_SUCCESS
                error, name = cuda.cuFuncGetName(params.func)
                assert error == cuda.CUresult.CUDA_SUCCESS
                names.append(name.decode() if isinstance(name, bytes) else name)
        assert sum("CuteDslSm120MoeNvfp4Fc2ArFusion" in name for name in names) == 1
        assert not any("PrepareFc2ArFusion" in name for name in names)
        assert sum("fc2_ar_kernel" in name for name in names) == 1
        if tokens == 8 and experts == 3:
            assert len(names) == 2
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_requires_current_preparation(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, expected, work = _case(8, 128, [8], rank)
    try:
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
        epoch = workspace.epoch.clone()
        torch.cuda.synchronize(rank)
        with pytest.raises(RuntimeError, match="prepare FC2 AR in route metadata"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        assert torch.equal(workspace.epoch, epoch)
        _prepare(args, workspace, work)
        torch.cuda.synchronize(rank)
        epoch = workspace.epoch.clone()
        torch.cuda.synchronize(rank)
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(graph),
            pytest.raises(RuntimeError, match="same stream and CUDA Graph capture"),
        ):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        graph.replay()
        torch.cuda.synchronize(rank)
        assert torch.equal(workspace.epoch, epoch)
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_prepare_model_geometry(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 4096, device=rank)
    ids = torch.arange(64, device=rank, dtype=torch.int32).reshape(8, 8)
    weights = torch.full((8, 8), 0.125, device=rank)
    metadata = route.make_nvfp4_route_meta_workspace(ids, 288, tile_m=8)
    try:
        workspace.routed.fill_(float("nan"))
        workspace.completed.fill_(7)
        route.nvfp4_route_meta_triton(
            ids,
            weights,
            288,
            metadata,
            tile_m=8,
            prepare_fc2_ar=True,
            fc2_ar_workspace=workspace,
        )
        torch.cuda.synchronize(rank)
        assert int(metadata.workcount.item()) == 64
        assert int(metadata.offsets[-1].item()) == 64
        assert int(workspace.epoch[0].item()) == 1
        assert bool((workspace.ready == 0).all().item())
        assert bool((workspace.completed == 0).all().item())
        assert bool((workspace.routed == 0).all().item())
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_preparation_capture_stream(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, expected, work = _case(8, 128, [8], rank)
    stream = torch.cuda.Stream(device=rank)
    try:
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
        first = torch.cuda.CUDAGraph()
        with torch.cuda.graph(first):
            _prepare(args, workspace, work)
        second = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(second),
            pytest.raises(RuntimeError, match="same stream and CUDA Graph capture"),
        ):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _prepare(args, workspace, work)
            current = torch.cuda.current_stream(rank)
            stream.wait_stream(current)
            with (
                torch.cuda.stream(stream),
                pytest.raises(RuntimeError, match="same stream and CUDA Graph capture"),
            ):
                allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
            current.wait_stream(stream)
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


@pytest.mark.parametrize("bm", (8, 32, 64))
def test_fc2_ar_fusion_fc1_route_preparation(tp_group, bm):
    from flashinfer import fp4_quantize
    from flashinfer.experimental.sm12x_fc2_ar_fusion import route_fc2_ar_fusion
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc1_act_q1 import (
        cute_dsl_sm12x_fc1_act_q1_nvfp4,
        cute_dsl_sm12x_route_fc1_act_q1_nvfp4,
    )

    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    inputs, _, _ = _build([8], 256, 128)
    _, _, weight, scale, _, weight_global, input_global = inputs
    weight_global.fill_(1e-3)
    x = torch.randn((8, 128), dtype=torch.bfloat16, device=rank)
    ids = torch.zeros((8, 1), dtype=torch.int32, device=rank)
    weights = torch.ones((8, 1), dtype=torch.float32, device=rank)
    output_global = torch.full((1,), 1e6, dtype=torch.float32, device=rank)
    metadata = route.make_nvfp4_route_meta_workspace(ids, 1, tile_m=8)
    try:
        plain = cute_dsl_sm12x_route_fc1_act_q1_nvfp4(
            x,
            ids,
            weights,
            weight,
            scale,
            input_global,
            weight_global,
            output_global,
            tile=(bm, 128, 128),
        )
        result = route_fc2_ar_fusion(
            ids, weights, 1, workspace, tile_m=8, route_workspace=metadata
        )
        assert result is metadata
        a_q, a_sf = fp4_quantize(
            x,
            input_global,
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
            is_sf_8x4_layout=False,
            is_global_scale_inversed=False,
            backend="cuda",
            nvfp4_4over6=None,
        )
        q, sf = cute_dsl_sm12x_fc1_act_q1_nvfp4(
            a_q,
            a_sf,
            weight,
            scale,
            metadata.offsets,
            weight_global,
            input_global,
            output_global,
            tile=(bm, 128, 128),
            tune=False,
            token_map=metadata.token_map,
            worklist=metadata.worklist if bm == 8 else None,
            workcount=metadata.workcount if bm == 8 else None,
        )
        prepared = metadata.offsets, metadata.token_map, metadata.token_weights, q, sf
        torch.cuda.synchronize(rank)
        assert all(torch.equal(a, b) for a, b in zip(plain, prepared, strict=True))
        assert workspace._prepared is not None and int(workspace.epoch[0].item()) == 1
        offsets, token_map, route_weights = prepared[:3]
        down_inputs, _, down_weight = _build([8], 128, 128, seed=43)
        _, _, w2, s2, _, weight2_global, _ = down_inputs
        a = _dequant(q, _logical_sf(sf, offsets, 128), torch.ones_like(output_global))
        assert bool((a != 0).any().item())
        down = a @ down_weight[0].t()
        expected = _reference(
            down,
            token_map,
            route_weights,
            weight2_global,
            output_global,
            8,
            offsets=offsets,
        )
        shared = torch.full((8, 128), (rank + 1) / 8, dtype=torch.bfloat16, device=rank)
        output = fc2_ar_fusion(
            q,
            sf,
            w2,
            s2,
            offsets,
            token_map,
            route_weights,
            weight2_global,
            output_global,
            8,
            shared,
            workspace,
            worklist=metadata.worklist,
            workcount=metadata.workcount,
        )
        _check(workspace, output, shared, expected)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_route_meta_validation(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    ids = torch.zeros((8, 1), dtype=torch.int32, device=rank)
    weights = torch.ones((8, 1), dtype=torch.float32, device=rank)
    metadata = route.make_nvfp4_route_meta_workspace(ids, 1, tile_m=8)
    epoch = workspace.epoch.clone()
    try:
        for kwargs, error, message in (
            (dict(prepare_fc2_ar=1), TypeError, "must be bool"),
            (dict(prepare_fc2_ar=True), TypeError, "Nvfp4Fc2ArFusionWorkspace"),
            (dict(fc2_ar_workspace=workspace), ValueError, "requires prepare_fc2_ar"),
            (
                dict(prepare_fc2_ar=True, fc2_ar_workspace=workspace, tile_m=32),
                ValueError,
                "tile_m=8 or 16",
            ),
        ):
            with pytest.raises(error, match=message):
                route.nvfp4_route_meta_triton(ids, weights, 1, metadata, **kwargs)
        larger = torch.zeros((9, 1), dtype=torch.int32, device=rank)
        larger_weights = torch.ones((9, 1), device=rank)
        larger_metadata = route.make_nvfp4_route_meta_workspace(larger, 1, tile_m=8)
        with pytest.raises(ValueError, match="workspace capacity"):
            route.nvfp4_route_meta_triton(
                larger,
                larger_weights,
                1,
                larger_metadata,
                tile_m=8,
                prepare_fc2_ar=True,
                fc2_ar_workspace=workspace,
            )
        alias = workspace.routed.view(torch.float32).flatten()[:8].view_as(weights)
        with pytest.raises(ValueError, match="must not alias FC2 AR"):
            route.nvfp4_route_meta_triton(
                ids,
                alias,
                1,
                metadata,
                tile_m=8,
                prepare_fc2_ar=True,
                fc2_ar_workspace=workspace,
            )
        with (
            torch.cuda.stream(torch.cuda.Stream(device=rank)),
            pytest.raises(RuntimeError, match="already bound"),
        ):
            route.nvfp4_route_meta_triton(
                ids,
                weights,
                1,
                metadata,
                tile_m=8,
                prepare_fc2_ar=True,
                fc2_ar_workspace=workspace,
            )
        torch.cuda.synchronize(rank)
        assert torch.equal(workspace.epoch, epoch)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_rejects(tp_group):
    rank = dist.get_rank(tp_group)
    with pytest.raises(ValueError, match="identical collective arguments"):
        create_fc2_ar_fusion_workspace(tp_group, 8 + rank, 1024, device=rank)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 1024, device=rank)
    args, _, work = _case(8, 1024, [0, 1, 0, 9], rank)
    try:
        with pytest.raises(ValueError, match="GPU worklist"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace)
        with pytest.raises(ValueError, match="must not alias"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, out=args[-1], **work
            )
        with pytest.raises(TypeError, match="unsupported"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, release_columns=256, **work
            )
        for index in (0, 1, 2, 3, 5, 6, 10):
            value = args[index]
            unaligned = torch.empty(
                value.numel() + 1, dtype=value.dtype, device=value.device
            )[1:].view_as(value)
            unaligned.copy_(value)
            changed = (*args[:index], unaligned, *args[index + 1 :])
            with pytest.raises(ValueError, match="16-byte base alignment"):
                allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                    *changed, workspace, **work
                )
        unaligned = torch.empty(
            args[-1].numel() + 1, dtype=torch.bfloat16, device=workspace.device
        )[1:].view_as(args[-1])
        with pytest.raises(ValueError, match="16-byte base alignment"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, out=unaligned, **work
            )
        from flashinfer.comm import pack_strided_memory

        size = args[-1].numel() * args[-1].element_size()
        peer_view = (
            pack_strided_memory(
                workspace._ipc_ptrs[(rank + 1) % dist.get_world_size(tp_group)],
                size,
                size,
                1,
                torch.int32,
                rank,
                owner=workspace,
            )
            .view(torch.bfloat16)
            .view_as(args[-1])
        )
        metadata = dict(
            dtype=str(peer_view.dtype),
            device=str(peer_view.device),
            shape=list(peer_view.shape),
            strides=list(peer_view.stride()),
            contiguous=peer_view.is_contiguous(),
            pointer=peer_view.data_ptr(),
        )
        assert (
            peer_view.dtype == torch.bfloat16 and peer_view.device == workspace.device
        ), metadata
        assert peer_view.is_contiguous() and peer_view.shape == args[-1].shape, metadata
        torch.cuda.synchronize(workspace.device)
        with pytest.raises(ValueError, match="IPC allocations"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args[:-1], peer_view, workspace, **work
            )
        with pytest.raises(ValueError, match="IPC allocations"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, out=peer_view, **work
            )
        torch.cuda.synchronize(workspace.device)
        del peer_view
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_argument_validation(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, expected, work = _case(8, 128, [1, 0, 9], rank)
    scalar = torch.tensor(8, device=workspace.device)
    wrong_args = []
    for index, value, error, message in (
        (10, None, TypeError, "shared_out"),
        (0, None, TypeError, "a_q"),
        (4, None, TypeError, "m_indptr"),
        (9, scalar, ValueError, "positive integer"),
        (9, True, ValueError, "positive integer"),
        (9, 0, ValueError, "positive integer"),
        (9, 9, ValueError, "capacity"),
        (10, args[-1].float(), ValueError, "shared_out"),
        (10, args[-1].cpu(), ValueError, "shared_out"),
        (10, args[-1].flatten(), ValueError, "shared_out"),
    ):
        wrong_args.append(((*args[:index], value, *args[index + 1 :]), error, message))
    wrong_kwargs = (
        (dict(out=[]), TypeError, "out"),
        (
            dict(out=torch.empty_like(args[-1], dtype=torch.float32)),
            ValueError,
            "out must be contiguous",
        ),
        (
            dict(out=torch.empty_like(args[-1])[:-1]),
            ValueError,
            "out must be contiguous",
        ),
        (
            dict(
                out=torch.empty(
                    (8, 256), dtype=torch.bfloat16, device=workspace.device
                )[:, ::2]
            ),
            ValueError,
            "out must be contiguous",
        ),
        (dict(release_columns=scalar), TypeError, "release_columns"),
        (dict(enable_pdl=scalar), TypeError, "enable_pdl"),
        (dict(tile=(8, 128, scalar)), TypeError, "three integers"),
        (dict(epi=scalar), TypeError, "epilogue"),
        (dict(worklist=[]), TypeError, "worklist"),
        (dict(workcount={}), TypeError, "workcount"),
    )
    try:
        with pytest.raises(TypeError, match="workspace"):
            allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, None, **work)
        epoch = workspace.epoch.clone()
        torch.cuda.synchronize(workspace.device)
        for changed, error, message in wrong_args:
            with pytest.raises(error, match=message):
                allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                    *changed, workspace, **work
                )
        for changed, error, message in wrong_kwargs:
            with pytest.raises(error, match=message):
                allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                    *args, workspace, **{**work, **changed}
                )
        torch.cuda.synchronize(workspace.device)
        assert torch.equal(workspace.epoch, epoch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for changed, error, message in wrong_args:
                with pytest.raises(error, match=message):
                    allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                        *changed, workspace, **work
                    )
            for changed, error, message in wrong_kwargs:
                with pytest.raises(error, match=message):
                    allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                        *args, workspace, **{**work, **changed}
                    )
        graph.replay()
        torch.cuda.synchronize(workspace.device)
        assert torch.equal(workspace.epoch, epoch)
        output = _invoke(args, workspace, work)
        _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_worklist_tile_receipt(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 17, 1152, device=rank)
    args, expected, work8 = _case(17, 1152, [1, 0, 33], rank)
    worklist, workcount = route.make_nvfp4_worklist_workspace(
        args[0].shape[0], args[4].numel() - 1, 8, args[0].device
    )
    route.build_nvfp4_worklist(
        args[4], worklist, workcount, 16, total_rows=args[0].shape[0]
    )
    work16 = dict(worklist=worklist, workcount=workcount)
    try:
        for bm, work in ((8, work8), (16, work16), (8, work8)):
            output = _invoke(args, workspace, work, tile=(bm, 128, 128))
            _check(workspace, output, args[-1], expected)
        for source_bm, target_bm, work in ((8, 16, work8), (16, 8, work16)):
            _prepare(args, workspace, work, source_bm)
            epoch = workspace.epoch.clone()
            with pytest.raises(RuntimeError, match="selected tile_m"):
                allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                    *args, workspace, tile=(target_bm, 128, 128), **work
                )
            assert torch.equal(workspace.epoch, epoch)
            output = allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, tile=(source_bm, 128, 128), **work
            )
            _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_selector(tp_group):
    from types import SimpleNamespace

    shapes = dict(
        total_rows=512, n=4096, k=512, num_experts=288, num_tokens=64, num_sms=110
    )
    fallback = allreduce.select_tactic(**shapes)
    assert fallback in allreduce.TACTICS
    assert fallback[0] == 8 and fallback[3] == 512
    dense = dict(shapes, total_rows=32 * 288)
    assert allreduce.select_tactic(**dense)[0] == 16
    assert allreduce.select_tactic(**dict(shapes, k=4096))[3] == 512
    assert allreduce.select_tactic(**dict(shapes, k=128, num_tokens=8))[3] == 2048
    assert allreduce.select_tactic(**dict(shapes, num_tokens=32))[3] == 1024
    assert allreduce.select_tactic(**dict(shapes, num_sms=188))[3] == 1024
    key = (*shapes.values(), False)
    chosen = (16, 128, allreduce.DEFAULT_EPI, 512)
    assert (
        allreduce.select_tactic(
            **shapes, workspace=SimpleNamespace(_tuned={key: chosen})
        )
        == chosen
    )
    for changed in (dict(num_sms=0), dict(n=129), dict(total_rows=True)):
        with pytest.raises(ValueError, match="aligned shapes"):
            allreduce.select_tactic(**{**shapes, **changed})


def test_fc2_ar_fusion_collective_tuning(tp_group, monkeypatch):
    """Exercise rank-MAX with synthetic timings while replaying real kernels."""
    from flashinfer.autotuner import AutoTuner

    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 1024, device=rank)
    args, expected, work = _case(8, 1024, [1, 0, 33], rank, bm=16)
    capture, events = allreduce._Fc2ArFusionRunner._capture, []
    original_allocate = allreduce._Fc2ArFusionRunner._allocate

    def allocate_on_cpu(self):
        original_allocate(self)
        assert self.latency.device.type == "cpu"

    class SyntheticStart:
        def __init__(self, original, milliseconds):
            self.original, self.milliseconds = original, milliseconds

        def elapsed_time(self, end):
            return self.milliseconds

    def synthetic_capture(self, tactic, calls):
        graph, start, end = capture(self, tactic, calls)
        if tactic[0] == 8 and tactic[3] == 512:
            latency = (
                3 * workspace.world_size + 3 if rank == workspace.world_size - 1 else 1
            )
        else:
            latency = 6 if tactic[0] == 16 and tactic[3] == 1024 else 20
        events.append(start)
        return graph, SyntheticStart(start, latency * calls / 1000), end

    monkeypatch.setattr(allreduce._Fc2ArFusionRunner, "_capture", synthetic_capture)
    monkeypatch.setattr(allreduce._Fc2ArFusionRunner, "_allocate", allocate_on_cpu)
    try:
        with torch.device(workspace.device):
            winner = allreduce.tune_tactic(
                *args, workspace, enable_pdl=True, warmup=1, repeat=2, force=True
            )
        assert winner == (16, 128, allreduce.DEFAULT_EPI, 1024)
        assert len(events) == 6
        assert (
            allreduce.tune_tactic(*args, workspace, enable_pdl=True, warmup=1, repeat=2)
            == winner
        )
        assert len(events) == 6
        tuner, original = AutoTuner.get(), AutoTuner.get().get_protocol_record

        def miss_on_one_rank(namespace, key):
            return None if rank == 0 else original(namespace, key)

        with monkeypatch.context() as patch:
            patch.setattr(tuner, "get_protocol_record", miss_on_one_rank)
            assert (
                allreduce.tune_tactic(
                    *args, workspace, enable_pdl=True, warmup=1, repeat=2
                )
                == winner
            )
        assert len(events) == 12
        selected = allreduce.select_tactic(
            total_rows=int(args[0].shape[0]),
            n=1024,
            k=128,
            num_experts=3,
            num_tokens=8,
            num_sms=workspace.num_sms,
            workspace=workspace,
            enable_pdl=True,
        )
        assert selected == winner
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _prepare(args, workspace, work, 16)
            output = allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
                *args, workspace, enable_pdl=True, **work
            )
        graph.replay()
        _check(workspace, output, args[-1], expected)
        with (
            torch.cuda.graph(torch.cuda.CUDAGraph()),
            pytest.raises(RuntimeError, match="before CUDA Graph capture"),
        ):
            allreduce.tune_tactic(*args, workspace)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_tuning_rejects_rank_disagreement(tp_group):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, _, _ = _case(8, 128, [1, 0, 9], rank)
    try:
        epoch = workspace.epoch.clone()
        with pytest.raises(ValueError, match="differ"):
            allreduce.tune_tactic(*args, workspace, warmup=1, repeat=rank + 1)
        wrong = (*args[:-1], args[-1].float()) if rank == 0 else args
        with pytest.raises(ValueError, match="shared_out"):
            allreduce.tune_tactic(*wrong, workspace)
        for index, dtype in ((4, torch.int64), (5, torch.int64), (6, torch.bfloat16)):
            wrong = (
                (*args[:index], args[index].to(dtype), *args[index + 1 :])
                if rank == 0
                else args
            )
            with pytest.raises(ValueError, match="routing inputs"):
                allreduce.tune_tactic(*wrong, workspace)
        with pytest.raises(ValueError, match="force must be bool"):
            allreduce.tune_tactic(*args, workspace, force=1 if rank == 0 else False)
        assert torch.equal(workspace.epoch, epoch)
    finally:
        workspace.destroy()


@pytest.mark.parametrize("stage", ("allocation", "warmup", "event"))
def test_fc2_ar_fusion_tuning_propagates_local_failure(tp_group, monkeypatch, stage):
    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, _, _ = _case(8, 128, [1, 0, 9], rank)

    class FaultGraph:
        def replay(self):
            if rank == 0:
                raise RuntimeError("injected warmup failure")

        def synchronize(self):
            pass

    original = allreduce._Fc2ArFusionRunner._allocate

    def allocate(self):
        if rank == 0:
            raise MemoryError("injected allocation failure")
        return original(self)

    def elapsed(self, graph, calls):
        graph[2].synchronize()
        if rank == 0:
            raise RuntimeError("injected event failure")
        return 1.0

    if stage == "allocation":
        monkeypatch.setattr(allreduce._Fc2ArFusionRunner, "_allocate", allocate)
    elif stage == "warmup":
        monkeypatch.setattr(
            allreduce._Fc2ArFusionRunner,
            "_capture",
            lambda self, tactic, calls: (FaultGraph(), None, FaultGraph()),
        )
    else:
        monkeypatch.setattr(allreduce._Fc2ArFusionRunner, "_elapsed", elapsed)
    try:
        with pytest.raises(ValueError, match="injected"):
            allreduce.tune_tactic(*args, workspace, warmup=1, repeat=1, force=True)
        assert not workspace._tuned
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_tuning_rejects_replay_override(tp_group):
    from flashinfer.autotuner import autotune

    rank = dist.get_rank(tp_group)
    workspace = create_fc2_ar_fusion_workspace(tp_group, 8, 128, device=rank)
    args, _, _ = _case(8, 128, [1, 0, 9], rank)
    try:
        epoch = workspace.epoch.clone()
        with (
            autotune(cuda_graph_profile_replays=2),
            pytest.raises(ValueError, match="replay override"),
        ):
            allreduce.tune_tactic(*args, workspace)
        assert torch.equal(workspace.epoch, epoch) and not workspace._tuned
    finally:
        workspace.destroy()


@pytest.mark.parametrize("bm", (8, 16))
def test_fc2_ar_fusion_default_consumes_prepared_tile(tp_group, bm):
    rank = dist.get_rank(tp_group)
    sms = torch.cuda.get_device_properties(rank).multi_processor_count
    tokens = 16 * ceil_div(sms, 32) if bm == 8 else 8
    hidden, counts = (4096, [tokens]) if bm == 8 else (128, [1, 0, 33])
    workspace = create_fc2_ar_fusion_workspace(tp_group, tokens, hidden, device=rank)
    args, expected, work = _case(tokens, hidden, counts, rank, bm=bm)
    try:
        selected = allreduce.select_tactic(
            total_rows=int(args[0].shape[0]),
            n=hidden,
            k=128,
            num_experts=len(counts),
            num_tokens=tokens,
            num_sms=workspace.num_sms,
        )
        assert selected[0] != bm
        _prepare(args, workspace, work, bm)
        output = allreduce.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(*args, workspace, **work)
        _check(workspace, output, args[-1], expected)
    finally:
        workspace.destroy()


def test_fc2_ar_fusion_compiled_cache_separates_tp(tp_group, monkeypatch):
    from types import SimpleNamespace
    import cutlass.cute as cute

    calls = []
    grid_x = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count

    def compile_kernel(subject):
        calls.append(subject)
        return object()

    with monkeypatch.context() as patch:
        patch.setattr(allreduce, "_COMPILED", {})
        patch.setattr(cute, "compile", compile_kernel)
        selected = {}
        for world_size in (2, 4, 2, 4):
            op = SimpleNamespace(
                tactic=allreduce.TACTICS[0],
                power_two_layout=True,
                enable_pdl=False,
                world_size=world_size,
                build=lambda grid, world_size=world_size: (world_size, grid),
            )
            kernel = allreduce.compiled_kernel(
                (), op=op, grid_x=grid_x, sm_version="sm_120"
            )
            if world_size in selected:
                assert kernel is selected[world_size]
            selected[world_size] = kernel
        assert selected[2] is not selected[4]
        assert calls == [(2, grid_x), (4, grid_x)]
