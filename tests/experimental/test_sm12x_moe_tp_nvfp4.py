# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Distributed numerical, Graph, and lifetime checks for SM120 TP MoE."""

from datetime import timedelta
import itertools
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from benchmarks.bench_sm12x_nvfp4_ops import Fixture, calc_diff, fake_quant, pack_sf
from flashinfer.experimental.sm12x_moe_tp import Sm12xMoETpConfig, Sm12xMoETpLayer
from flashinfer.fused_moe import ReLU2, SiTU, SwiGLU
from flashinfer.tllm_enums import ActivationType


@pytest.fixture(scope="module")
def group():
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) not in (
        2,
        4,
        8,
    ):
        pytest.skip("requires torchrun with two, four, or eight SM120 GPUs")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    yield dist.group.WORLD
    if owned:
        dist.destroy_process_group()


def _fixture(tokens, activation, hidden=4096):
    enum = {
        SwiGLU: ActivationType.Swiglu,
        SiTU: ActivationType.Situ,
        ReLU2: ActivationType.Relu2,
    }[type(activation)]
    data = Fixture(
        "dsv4" if isinstance(activation, SwiGLU) else "qwen30b",
        tokens,
        shape_override=(hidden, 256, 4, 2),
        activation=enum,
        per_expert_scales=True,
    )
    weights = dict(
        w1=data.main_w1,
        w1_scale=data.main_sf1,
        w1_global_scale=data.weight_dequant_scale,
        w2=data.w2,
        w2_scale=data.sf2,
        w2_global_scale=data.weight_dequant_scale,
        w1_input_global_scale=data.g0,
        w2_input_global_scale=data.g1,
    )
    return data, weights


def _check(layer, data, output, shared, *, factor=1.0):
    workspace = layer._workspace
    local = workspace.routed[: data.x.shape[0]].clone()
    assert calc_diff(local, data.reference * factor) < 2e-3
    partial = local if shared is None else (local + shared).bfloat16()
    parts = [torch.empty_like(partial) for _ in range(layer.world_size)]
    dist.all_gather(parts, partial, group=layer.group)
    if workspace.hier_order is not None:
        if layer.world_size == 4:
            a0, a1, b0, b1 = workspace.hier_order
            expected = (
                (parts[a0] + parts[a1]).bfloat16() + (parts[b0] + parts[b1]).bfloat16()
            ).bfloat16()
        else:
            order = workspace.hier_order
            isl0 = parts[order[0]]
            for r in order[1:4]:
                isl0 = (isl0 + parts[r]).bfloat16()
            isl1 = parts[order[4]]
            for r in order[5:8]:
                isl1 = (isl1 + parts[r]).bfloat16()
            expected = (isl0 + isl1).bfloat16()
    else:
        expected = parts[0]
        for value in parts[1:]:
            expected = (expected + value).bfloat16()
    if layer.config.output_layout == "sharded":
        rows = output.shape[0]
        padded = torch.zeros(
            (rows * layer.world_size, expected.shape[1]),
            dtype=expected.dtype,
            device=expected.device,
        )
        padded[: expected.shape[0]] = expected
        expected = padded[layer.rank * rows : (layer.rank + 1) * rows]
        valid_rows = max(0, min(rows, data.x.shape[0] - layer.rank * rows))
        assert torch.count_nonzero(output[valid_rows:].view(torch.int16)).item() == 0
    assert torch.equal(output, expected), (
        (output.float() - expected.float()).abs().max().item()
    )
    if layer.world_size in (2, 4):
        assert torch.count_nonzero(workspace._local_ipc).item() == 0
    dist.barrier(group=layer.group)


def _fixed_plan(data, bm=8, width=512):
    return {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": list(data.fc1_tile[:2]), "gather": data.gather},
        "fc2": {"bm": bm, "release_columns": width},
    }


_TACTICS = list(
    itertools.product(("replicated", "sharded"), (8, 16), (512, 1024, 2048))
)


@pytest.mark.parametrize("layout,bm,width", _TACTICS)
def test_tactics_eager_graph(group, layout, bm, width):
    activation = {512: SwiGLU(limit=10.0), 1024: SiTU(), 2048: ReLU2()}[width]
    tokens = 3 if bm == 16 else 8
    data, weights = _fixture(tokens, activation)
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": list(data.fc1_tile[:2]), "gather": data.gather},
        "fc2": {"bm": bm, "release_columns": width},
    }
    cfg = Sm12xMoETpConfig(
        4, data.h, 256, 2, 16, activation=activation, output_layout=layout, plan=plan
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(tokens, with_shared=False)
        shared = torch.full_like(data.x, (layer.rank + 1) / 32)
        out = torch.empty(
            (layer._workspace.output_rows(tokens), data.h),
            dtype=torch.bfloat16,
            device=data.x.device,
        )
        actual = layer.forward(data.x, data.ids, data.router_weights, shared, out=out)
        assert actual.data_ptr() == out.data_ptr()
        _check(layer, data, actual, shared)
        original_weights = data.router_weights.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer.forward(data.x, data.ids, data.router_weights)
        for factor in (1.0, 0.5, 1.0):
            data.router_weights.copy_(original_weights * factor)
            graph.replay()
            torch.cuda.synchronize()
            _check(layer, data, actual, None, factor=factor)


@pytest.mark.parametrize(
    "layout,tokens,hidden",
    [
        ("replicated", 1, 2176),
        ("sharded", 1, 2176),
        ("replicated", 5, 512),
        ("sharded", 5, 512),
    ],
)
def test_zero_routes_and_rebind(group, layout, tokens, hidden):
    data, weights = _fixture(tokens, ReLU2(), hidden)
    cfg = Sm12xMoETpConfig(
        4, hidden, 256, 2, 16, activation=ReLU2(), output_layout=layout
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(tokens, with_shared=False)
        actual = layer.forward(data.x, data.ids, data.router_weights)
        _check(layer, data, actual, None)
        data.ids.fill_(-1)
        data.reference.zero_()
        actual = layer.forward(data.x, data.ids, data.router_weights)
        _check(layer, data, actual, None)
        with pytest.raises(ValueError):
            layer.forward(
                data.x,
                data.ids,
                data.router_weights,
                out=layer._workspace.routed[: actual.shape[0]],
            )
        layer.rebind_stream()
        actual = layer.forward(data.x, data.ids, data.router_weights)
        _check(layer, data, actual, None)


def test_post_moe_all_gather(group):
    from flashinfer.comm import PcieIpcAllGatherWorkspace

    data, weights = _fixture(5, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(
        4, 512, 256, 2, 8, activation=ReLU2(), output_layout="sharded"
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(5, with_shared=False)
        rows = layer._workspace.output_rows(5)
        ag = PcieIpcAllGatherWorkspace(group, rows * 512)
        try:
            shard = layer.forward(data.x, data.ids, data.router_weights)
            gathered = ag.all_gather(shard * 0.5)
            pieces = [torch.empty_like(shard) for _ in range(layer.world_size)]
            dist.all_gather(pieces, shard * 0.5, group=group)
            assert torch.equal(gathered, torch.cat(pieces))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                shard = layer.forward(data.x, data.ids, data.router_weights)
                gathered = ag.all_gather(shard * 0.5)
            for _iteration in range(3):
                graph.replay()
                torch.cuda.synchronize()
                _check(layer, data, shard, None)
                dist.all_gather(pieces, shard * 0.5, group=group)
                assert torch.equal(gathered, torch.cat(pieces))
        finally:
            ag.destroy()


@pytest.mark.parametrize("layout", ["replicated", "sharded"])
def test_tuner_managed_cache(group, tmp_path, monkeypatch, layout):
    from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
    from flashinfer.experimental.sm12x_moe_tp import tuner

    data, weights = _fixture(3, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2(), output_layout=layout)
    policy = MeasurementPolicy(execution_mode="cuda_graph", cold_l2=False)
    cache = tmp_path / "managed"
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        with autotune_v2(mode="tune", cache_root=cache, measurement_policy=policy):
            winner = layer.tune(
                data.x, data.ids, data.router_weights, warmup=1, repeat=2
            )
        assert winner == layer.get_selected_plan(3)
        actual = layer.forward(data.x, data.ids, data.router_weights)
        _check(layer, data, actual, None)
    assert list(cache.rglob("*"))

    def no_sweep(*args, **kwargs):
        raise AssertionError("serving warmup must not invoke the tuning protocol")

    monkeypatch.setattr(tuner._TpTuningProtocol, "run", no_sweep)
    with Sm12xMoETpLayer(group, cfg, weights) as serving:

        def missing_cache(*args, **kwargs):
            raise AssertionError("serving must load the managed protocol record")

        monkeypatch.setattr(serving, "_default_plan", missing_cache)
        with autotune_v2(mode="replay", cache_root=cache, measurement_policy=policy):
            serving.warmup(3, with_shared=False)
        assert serving.get_selected_plan(3) == winner
        actual = serving.forward(data.x, data.ids, data.router_weights)
        _check(serving, data, actual, None)


def test_tuner_explicit_group_and_subgroups(group):
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    partitions = (
        [list(range(world))]
        if world == 2
        else [list(range(i, i + 2)) for i in range(0, world, 2)]
    )
    groups = [
        (
            ranks,
            dist.new_group(ranks=ranks, backend="nccl"),
            dist.new_group(ranks=ranks, backend="gloo"),
        )
        for ranks in partitions
    ]
    try:
        ranks, tp_group, tune_group = next(
            entry for entry in groups if rank in entry[0]
        )
        data, weights = _fixture(3, ReLU2(), 512)
        cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())
        with Sm12xMoETpLayer(tp_group, cfg, weights) as layer:
            with pytest.raises(ValueError, match="Gloo"):
                layer.tune(
                    data.x,
                    data.ids,
                    data.router_weights,
                    tune_group=tp_group,
                    warmup=0,
                    repeat=1,
                    force=True,
                )
            if len(ranks) < world:
                with pytest.raises(ValueError, match="explicit Gloo"):
                    layer.tune(
                        data.x,
                        data.ids,
                        data.router_weights,
                        warmup=0,
                        repeat=1,
                        force=True,
                    )
            winner = layer.tune(
                data.x,
                data.ids,
                data.router_weights,
                tune_group=tune_group,
                warmup=0,
                repeat=1,
                force=True,
            )
            assert winner == layer.get_selected_plan(3)
            _check(
                layer, data, layer.forward(data.x, data.ids, data.router_weights), None
            )
        dist.barrier(group=tune_group)
    finally:
        for ranks, tp_group, tune_group in reversed(groups):
            if rank in ranks:
                dist.destroy_process_group(tune_group)
                dist.destroy_process_group(tp_group)
        dist.barrier(group=group)


@pytest.mark.parametrize("layout", ["replicated", "sharded"])
def test_tuner_fixed_plan_does_not_sweep(group, monkeypatch, layout):
    from flashinfer.experimental.sm12x_moe_tp import tuner

    data, weights = _fixture(3, ReLU2(), 512)
    plan = _fixed_plan(data, 16, 1024)
    cfg = Sm12xMoETpConfig(
        4, 512, 256, 2, 8, activation=ReLU2(), output_layout=layout, plan=plan
    )

    def no_sweep(*args, **kwargs):
        raise AssertionError("a fixed plan must not sweep or select a default")

    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        monkeypatch.setattr(tuner._TpTuningProtocol, "_capture", no_sweep)
        monkeypatch.setattr(tuner._TpTuningProtocol, "_measure", no_sweep)
        monkeypatch.setattr(layer, "_default_plan", no_sweep)
        assert (
            layer.tune(
                data.x, data.ids, data.router_weights, warmup=0, repeat=1, force=True
            )
            == plan
        )
        assert layer.get_selected_plan(3) == plan
        _check(layer, data, layer.forward(data.x, data.ids, data.router_weights), None)


@pytest.mark.parametrize("mismatch", ["tokens", "repeat"])
def test_tuner_rank_mismatch_rejected_before_sweep(group, monkeypatch, mismatch):
    from flashinfer.experimental.sm12x_moe_tp import tuner

    data, weights = _fixture(3, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())

    def no_control_group(*args, **kwargs):
        raise AssertionError("invalid collective arguments must fail before tuning")

    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        monkeypatch.setattr(tuner, "_control_group", no_control_group)
        before = layer._workspace.epoch.cpu().clone()
        count = 2 if mismatch == "tokens" and layer.rank == 0 else 3
        repeat = 2 if mismatch == "repeat" and layer.rank == 0 else 1
        with pytest.raises(ValueError, match="identical collective arguments"):
            layer.tune(
                data.x[:count],
                data.ids[:count],
                data.router_weights[:count],
                warmup=0,
                repeat=repeat,
                force=True,
            )
        assert torch.equal(layer._workspace.epoch.cpu(), before)
        assert layer._tune_group is None
        with pytest.raises(RuntimeError, match="warmup or tune"):
            layer.get_selected_plan(3)


@pytest.mark.parametrize(
    "layout,warmed", itertools.product(("replicated", "sharded"), (False, True))
)
def test_tuner_capture_failures_preserve_plan(group, monkeypatch, layout, warmed):
    from flashinfer.experimental.sm12x_moe_tp import tuner

    data, weights = _fixture(3, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2(), output_layout=layout)
    original_capture, calls = tuner._TpTuningProtocol._capture, []

    def reject_on_one_rank(protocol):
        calls.append(1)
        if protocol.layer.rank == 0:
            raise RuntimeError("injected capture rejection")
        return original_capture(protocol)

    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        previous = _fixed_plan(data)
        if warmed:
            layer._warmup_plan(3, previous, False)
        monkeypatch.setattr(tuner._TpTuningProtocol, "_capture", reject_on_one_rank)
        with pytest.raises(
            RuntimeError, match="all FC2 tuning candidates rejected capture"
        ):
            layer.tune(
                data.x, data.ids, data.router_weights, warmup=0, repeat=1, force=True
            )
        assert len(calls) == 6
        if warmed:
            assert layer.get_selected_plan(3) == previous
        else:
            with pytest.raises(RuntimeError, match="warmup or tune"):
                layer.get_selected_plan(3)
            with pytest.raises(RuntimeError, match="warmup or tune"):
                layer.forward(data.x, data.ids, data.router_weights)
            layer.warmup(3, with_shared=False)
        _check(layer, data, layer.forward(data.x, data.ids, data.router_weights), None)


@pytest.mark.parametrize("layout", ["replicated", "sharded"])
def test_compile_fc2_preserves_prepared_state(group, monkeypatch, layout):
    from flashinfer.experimental.sm12x_moe_tp.kernels import fc2_tp_fusion

    data, weights = _fixture(3, ReLU2(), 512)
    plan = _fixed_plan(data, 16, 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2(), output_layout=layout)
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        bucket = layer._make_bucket(3, plan)
        layer._prefix(data.x, data.ids, data.router_weights, bucket, plan)
        workspace = layer._workspace
        workspace.epoch.copy_(
            torch.tensor(
                [13, layer.rank, 7, 8], dtype=torch.int32, device=data.x.device
            )
        )
        workspace.ready.fill_(11)
        workspace.completed.fill_(9)
        workspace.routed.fill_(1.25)
        fields = (
            workspace.epoch,
            workspace.ready,
            workspace.completed,
            workspace.routed,
        )
        before = [tensor.cpu().clone() for tensor in fields]
        receipt = workspace._prepared
        shared = workspace.zero_shared(3)
        cache = {}
        monkeypatch.setattr(fc2_tp_fusion, "_COMPILED", cache)
        function, _ = workspace.compile_fc2(
            layer.weights,
            bucket,
            plan,
            shared,
            workspace.output[: workspace.output_rows(3)],
        )
        assert callable(function) and len(cache) == 1
        assert workspace._prepared == receipt
        assert all(
            torch.equal(tensor.cpu(), previous)
            for tensor, previous in zip(fields, before, strict=True)
        )


@pytest.mark.parametrize("failure", ["workspace", "group", "both"])
def test_destroy_cleanup_failures(group, monkeypatch, failure):
    from flashinfer.experimental.sm12x_moe_tp import tuner

    data, weights = _fixture(3, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())
    layer = Sm12xMoETpLayer(group, cfg, weights)
    try:
        layer.warmup(3, with_shared=False)
        owned_group = tuner._control_group(layer, None)
        original_workspace = layer._workspace.destroy
        original_group = dist.destroy_process_group
        workspace_error = RuntimeError("injected workspace cleanup failure")
        group_error = RuntimeError("injected control group cleanup failure")

        def close_workspace():
            original_workspace()
            if failure in ("workspace", "both"):
                raise workspace_error

        def close_group(value=None):
            if value is owned_group and failure in ("group", "both"):
                raise group_error
            return original_group(value)

        with monkeypatch.context() as patch:
            patch.setattr(layer._workspace, "destroy", close_workspace)
            patch.setattr(dist, "destroy_process_group", close_group)
            with pytest.raises(RuntimeError, match="injected") as error:
                layer.destroy()
            expected = group_error if failure == "group" else workspace_error
            assert error.value is expected
            if failure == "both":
                assert error.value.__cause__ is group_error
            assert layer._closed and layer._workspace is None
            assert not layer._buckets and not layer._plans
            assert (layer._tune_group is owned_group) == (failure in ("group", "both"))
            with pytest.raises(RuntimeError, match="closed"):
                layer.forward(data.x, data.ids, data.router_weights)
        layer.destroy()
        assert layer._tune_group is None
        layer.destroy()
    finally:
        layer.destroy()


def test_destroy_partial_close_can_retry(group, monkeypatch):
    from flashinfer.experimental.sm12x_moe_tp import tuner
    from flashinfer.experimental.sm12x_moe_tp.kernels.fc2_tp_fusion import cudart

    data, weights = _fixture(3, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())
    layer = Sm12xMoETpLayer(group, cfg, weights)
    try:
        layer.warmup(3, with_shared=False)
        tuner._control_group(layer, None)
        workspace = layer._workspace
        original_close, failed = cudart.cudaIpcCloseMemHandle, False

        def fail_once(pointer):
            nonlocal failed
            if layer.rank == 0 and not failed:
                failed = True
                raise RuntimeError("injected IPC close failure")
            return original_close(pointer)

        with monkeypatch.context() as patch:
            patch.setattr(cudart, "cudaIpcCloseMemHandle", fail_once)
            with pytest.raises(ValueError, match="closing IPC mappings"):
                layer.destroy()
        assert layer._closed and layer._workspace is workspace
        assert (
            workspace._retired
            and not workspace._closed
            and workspace._export is not None
        )
        assert layer._tune_group is None and not layer._buckets and not layer._plans
        with pytest.raises(RuntimeError, match="closed"):
            layer.forward(data.x, data.ids, data.router_weights)
        layer.destroy()
        assert layer._workspace is None
        assert workspace._closed and workspace._export is None and not workspace._opened
        layer.destroy()
    finally:
        layer.destroy()


@pytest.mark.parametrize(
    "tile,gather", [([8, 128], False), ([32, 128], True), ([128, 128], False)]
)
def test_fixed_fc1_prefix(group, tile, gather):
    data, weights = _fixture(5, ReLU2(), 512)
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": tile, "gather": gather},
        "fc2": {"bm": 16, "release_columns": 512},
    }
    cfg = Sm12xMoETpConfig(
        4, 512, 256, 2, 8, activation=ReLU2(), output_layout="sharded", plan=plan
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(5, with_shared=False)
        actual = layer.forward(data.x, data.ids, data.router_weights)
        _check(layer, data, actual, None)
        if not gather:
            bucket = layer._make_bucket(5, plan)
            q_ref, sf_ref, _ = fake_quant(data.x, data.g0)
            linear_sf = torch.zeros_like(bucket.sf0)
            rows = bucket.meta.dst_rows.reshape(-1)
            sf_rows = bucket.meta.scale_dst_rows.reshape(-1)
            for pair in range(data.ids.numel()):
                assert torch.equal(bucket.q0[int(rows[pair])], q_ref[pair // data.topk])
                linear_sf[int(sf_rows[pair])] = sf_ref[pair // data.topk]
            assert torch.equal(bucket.sf0, pack_sf(linear_sf))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer.forward(data.x, data.ids, data.router_weights)
        graph.replay()
        torch.cuda.synchronize()
        _check(layer, data, actual, None)


def test_constructor_rank_mismatch(group):
    data, weights = _fixture(1, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(
        4,
        512,
        256,
        2,
        8,
        activation=ReLU2(),
        input_layout="sharded" if dist.get_rank(group) == 0 else "replicated",
    )
    with pytest.raises(ValueError, match="identical collective arguments"):
        Sm12xMoETpLayer(group, cfg, weights)


def test_routed_q0_k_tail(group):
    data, weights = _fixture(1, ReLU2(), 2176)
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": [128, 128], "gather": False},
        "fc2": {"bm": 16, "release_columns": 512},
    }
    cfg = Sm12xMoETpConfig(
        4, 2176, 256, 2, 8, activation=ReLU2(), output_layout="sharded", plan=plan
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(1, with_shared=False)
        _check(layer, data, layer.forward(data.x, data.ids, data.router_weights), None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer.forward(data.x, data.ids, data.router_weights)
        graph.replay()
        torch.cuda.synchronize()
        _check(layer, data, actual, None)


def test_explicit_device_and_cross_stream_inputs(group):
    data, weights = _fixture(3, ReLU2(), 512)
    device = data.x.device
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())
    torch.cuda.set_device(0)
    try:
        invalid = object() if dist.get_rank(group) == 1 else cfg
        with pytest.raises(ValueError, match="validating construction"):
            Sm12xMoETpLayer(group, invalid, weights, device=device)
        with Sm12xMoETpLayer(group, cfg, weights, device=device) as layer:
            layer.warmup(3, with_shared=False)
            with torch.cuda.device(device):
                origin = torch.cuda.Stream(device=device)
                with torch.cuda.stream(origin):
                    inputs = tuple(
                        t.clone() for t in (data.x, data.ids, data.router_weights)
                    )
                torch.cuda.current_stream(device).wait_stream(origin)
                torch.cuda._sleep(2000000)
            actual = layer.forward(*inputs)
            del inputs
            with torch.cuda.device(device), torch.cuda.stream(origin):
                garbage = [
                    torch.empty_like(t).fill_(0)
                    for t in (data.x, data.ids, data.router_weights)
                ]
            torch.cuda.synchronize(device)
            _check(layer, data, actual, None)
            del garbage
            assert torch.cuda.current_device() == 0
    finally:
        torch.cuda.set_device(device)


def test_constructor_partial_open_rollback(group, monkeypatch):
    from flashinfer.experimental.sm12x_moe_tp.kernels.fc2_tp_fusion import cudart

    data, weights = _fixture(1, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())
    original, called = cudart.cudaIpcOpenMemHandle, False

    def fail_once(handle):
        nonlocal called
        if dist.get_rank(group) == 0 and not called:
            called = True
            raise RuntimeError("injected peer mapping failure")
        return original(handle)

    monkeypatch.setattr(cudart, "cudaIpcOpenMemHandle", fail_once)
    with pytest.raises(ValueError, match="binding IPC mappings"):
        Sm12xMoETpLayer(group, cfg, weights)
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(1, with_shared=False)
        _check(layer, data, layer.forward(data.x, data.ids, data.router_weights), None)


@pytest.mark.parametrize("layout", ["replicated", "sharded"])
def test_prepare_only_gaps_and_token_changes(group, layout):
    data, weights = _fixture(8, ReLU2())
    smaller = SimpleNamespace(
        x=data.x[:4],
        ids=data.ids[:4],
        router_weights=data.router_weights[:4],
        reference=data.reference[:4],
        h=data.h,
    )
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": list(data.fc1_tile[:2]), "gather": data.gather},
        "fc2": {"bm": 8, "release_columns": 512},
    }
    cfg = Sm12xMoETpConfig(
        4,
        data.h,
        256,
        2,
        8,
        activation=ReLU2(),
        output_layout=layout,
        plan=plan,
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        for tokens in (8, 4):
            layer.warmup(tokens, with_shared=False)
        bucket = layer._make_bucket(4, plan)

        def prepare_only():
            layer._prefix(smaller.x, smaller.ids, smaller.router_weights, bucket, plan)

        for gap in (1, 2):
            actual = layer.forward(data.x, data.ids, data.router_weights)
            _check(layer, data, actual, None)
            before = layer._workspace.epoch.cpu().tolist()
            for _prepare in range(gap):
                prepare_only()
            prepared = layer._workspace.epoch.cpu().tolist()
            assert prepared[0] == before[0] + gap
            assert prepared[2] == before[2]
            assert prepared[3] == before[2] + 1
            actual = layer.forward(smaller.x, smaller.ids, smaller.router_weights)
            _check(layer, smaller, actual, None)
            assert layer._workspace.epoch.cpu().tolist()[2] == before[2] + 1

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                layer.forward(data.x, data.ids, data.router_weights)
                for _prepare in range(gap):
                    prepare_only()
                actual = layer.forward(smaller.x, smaller.ids, smaller.router_weights)
            for _iteration in range(3):
                before = layer._workspace.epoch.cpu().tolist()
                graph.replay()
                torch.cuda.synchronize()
                _check(layer, smaller, actual, None)
                after = layer._workspace.epoch.cpu().tolist()
                assert after[0] == before[0] + gap + 2
                assert after[2] == after[3] == before[2] + 2


def test_forward_requires_explicit_warmup(group, monkeypatch):
    data, weights = _fixture(8, ReLU2(), 512)
    cfg = Sm12xMoETpConfig(4, 512, 256, 2, 8, activation=ReLU2())

    def unexpected(*args, **kwargs):
        raise AssertionError("forward must not enter host collective preparation")

    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        before = layer._workspace.epoch.cpu().clone()
        with monkeypatch.context() as patch:
            patch.setattr(layer, "warmup", unexpected)
            patch.setattr(layer, "_joint", unexpected)
            with pytest.raises(RuntimeError, match="warmup or tune this token count"):
                layer.forward(data.x, data.ids, data.router_weights)
        assert torch.equal(layer._workspace.epoch.cpu(), before)

        layer.warmup(8, with_shared=False)
        before = layer._workspace.epoch.cpu().clone()
        inputs = data.x[:4], data.ids[:4], data.router_weights[:4]
        with monkeypatch.context() as patch:
            patch.setattr(layer, "warmup", unexpected)
            patch.setattr(layer, "_joint", unexpected)
            with pytest.raises(RuntimeError, match="warmup or tune this token count"):
                layer.forward(*inputs)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph),
                pytest.raises(RuntimeError, match="warmup or tune this token count"),
            ):
                layer.forward(*inputs)
        assert torch.equal(layer._workspace.epoch.cpu(), before)
        _check(layer, data, layer.forward(data.x, data.ids, data.router_weights), None)


@pytest.mark.parametrize(
    "layout,width", itertools.product(("replicated", "sharded"), (512, 1024, 2048))
)
def test_bm16_power_two_tactics(group, layout, width):
    data, weights = _fixture(8, ReLU2())
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": list(data.fc1_tile[:2]), "gather": data.gather},
        "fc2": {"bm": 16, "release_columns": width},
    }
    cfg = Sm12xMoETpConfig(
        4, data.h, 256, 2, 8, activation=ReLU2(), output_layout=layout, plan=plan
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(8, with_shared=False)
        actual = layer.forward(data.x, data.ids, data.router_weights)
        _check(layer, data, actual, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer.forward(data.x, data.ids, data.router_weights)
        for _iteration in range(2):
            graph.replay()
            torch.cuda.synchronize()
            _check(layer, data, actual, None)


def test_sharded_mixed_tokens_double_buffer_safety(group):
    seq = (8, 5, 1, 6, 2, 9, 3, 8, 1)
    base, weights = _fixture(9, ReLU2(), 512)
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    parts = [torch.empty_like(base.reference) for _ in range(world)]
    dist.all_gather(parts, base.reference, group=group)
    full_ref = sum(p.float() for p in parts).bfloat16()
    expected_by_t = {}
    for t in set(seq):
        owner_rows = (t + world - 1) // world
        begin = rank * owner_rows
        end = min(t, begin + owner_rows)
        exp = torch.zeros((owner_rows, 512), dtype=torch.bfloat16, device=base.x.device)
        if end > begin:
            exp[: end - begin] = full_ref[begin:end]
        expected_by_t[t] = exp

    cfg = Sm12xMoETpConfig(
        4, 512, 256, 2, 16, activation=ReLU2(), output_layout="sharded"
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        for t in sorted(set(seq)):
            layer.warmup(t, with_shared=False)
        outputs = []
        for idx, t in enumerate(seq * 2):
            if (idx % world) == rank:
                torch.cuda._sleep(500_000)
            out = layer.forward(
                base.x[:t].contiguous(),
                base.ids[:t].contiguous(),
                base.router_weights[:t].contiguous(),
            ).clone()
            outputs.append((t, out))
        torch.cuda.synchronize()
        for t, actual in outputs:
            exp = expected_by_t[t]
            owner_rows = exp.shape[0]
            valid = max(0, min(owner_rows, t - rank * owner_rows))
            if valid > 0:
                assert calc_diff(actual[:valid], exp[:valid]) < 2e-3
            if valid < owner_rows:
                assert torch.count_nonzero(actual[valid:]).item() == 0
        if world in (2, 4):
            assert torch.count_nonzero(layer._workspace._local_ipc).item() == 0


def test_replicated_hier_2x2_mixed_tokens(group):
    if dist.get_world_size(group) != 4:
        pytest.skip("TP4 hierarchical 2+2 AllReduce test")
    seq = (64, 5, 1, 32, 2, 16, 3, 64, 8, 1)
    base, weights = _fixture(64, ReLU2(), 512)
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    parts = [torch.empty_like(base.reference) for _ in range(world)]
    dist.all_gather(parts, base.reference, group=group)
    cfg = Sm12xMoETpConfig(
        4, 512, 256, 2, 64, activation=ReLU2(), output_layout="replicated"
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        hier = layer._workspace.hier_order
        if hier is not None:
            a0, a1, b0, b1 = hier
            full_ref = (
                (parts[a0] + parts[a1]).bfloat16() + (parts[b0] + parts[b1]).bfloat16()
            ).bfloat16()
        else:
            full_ref = parts[0]
            for p in parts[1:]:
                full_ref = (full_ref + p).bfloat16()
        for t in sorted(set(seq)):
            layer.warmup(t, with_shared=False)
        outputs = []
        for idx, t in enumerate(seq * 2):
            if (idx % world) == rank:
                torch.cuda._sleep(500_000)
            out = layer.forward(
                base.x[:t].contiguous(),
                base.ids[:t].contiguous(),
                base.router_weights[:t].contiguous(),
            ).clone()
            outputs.append((t, out))
        torch.cuda.synchronize()
        for t, actual in outputs:
            assert calc_diff(actual, full_ref[:t]) < 2e-3
            gathered = [torch.empty_like(actual) for _ in range(world)]
            dist.all_gather(gathered, actual, group=group)
            for r_i in range(1, world):
                assert torch.equal(gathered[0], gathered[r_i])
        assert torch.count_nonzero(layer._workspace._local_ipc).item() == 0


def test_replicated_tp4_fallback_two_shot(group, monkeypatch):
    """Exercise topology-agnostic TP4 fallback AR across 1-shot and 2-shot branches."""
    if dist.get_world_size(group) != 4:
        pytest.skip("TP4 fallback two-shot AllReduce test")
    from flashinfer.experimental.sm12x_moe_tp.kernels import fc2_tp_fusion

    monkeypatch.setattr(fc2_tp_fusion, "_detect_tp4_switch_pairs", lambda topo: None)
    seq = (64, 17, 5, 1, 32, 9, 16, 6, 3, 64, 17, 8, 1)
    base, weights = _fixture(64, ReLU2(), 1024)
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    parts = [torch.empty_like(base.reference) for _ in range(world)]
    dist.all_gather(parts, base.reference, group=group)
    full_ref = parts[0]
    for p in parts[1:]:
        full_ref = (full_ref + p).bfloat16()
    cfg = Sm12xMoETpConfig(
        4, 1024, 256, 2, 64, activation=ReLU2(), output_layout="replicated"
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        assert layer._workspace.hier_order is None
        for t in sorted(set(seq)):
            layer.warmup(t, with_shared=False)
        outputs = []
        for idx, t in enumerate(seq * 2):
            if (idx % world) == rank:
                torch.cuda._sleep(500_000)
            out = layer.forward(
                base.x[:t].contiguous(),
                base.ids[:t].contiguous(),
                base.router_weights[:t].contiguous(),
            ).clone()
            outputs.append((t, out))
        torch.cuda.synchronize()
        for t, actual in outputs:
            assert calc_diff(actual, full_ref[:t]) < 2e-3
            gathered = [torch.empty_like(actual) for _ in range(world)]
            dist.all_gather(gathered, actual, group=group)
            for r_i in range(1, world):
                assert torch.equal(gathered[0], gathered[r_i])
        assert torch.count_nonzero(layer._workspace._local_ipc).item() == 0


@pytest.mark.parametrize("layout", ("replicated", "sharded"))
def test_tp8_fallback_flat(group, monkeypatch, layout):
    """Exercise topology-agnostic TP8 flat fallback for both AR and RS."""
    if dist.get_world_size(group) != 8:
        pytest.skip("TP8 flat fallback test")
    from flashinfer.experimental.sm12x_moe_tp.kernels import fc2_tp_fusion

    monkeypatch.setattr(fc2_tp_fusion, "_detect_tp8_islands", lambda topo: None)
    seq = (64, 49, 17, 9, 8, 7, 1, 32, 64, 1)
    base, weights = _fixture(64, ReLU2(), 1024)
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    cfg = Sm12xMoETpConfig(
        4, 1024, 256, 2, 64, activation=ReLU2(), output_layout=layout
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        assert layer._workspace.hier_order is None
        for t in sorted(set(seq)):
            layer.warmup(t, with_shared=False)
        outputs = []
        for idx, t in enumerate(seq * 2):
            if (idx % world) == rank:
                torch.cuda._sleep(500_000)
            out = layer.forward(
                base.x[:t].contiguous(),
                base.ids[:t].contiguous(),
                base.router_weights[:t].contiguous(),
            ).clone()
            routed = layer._workspace.routed[:t].clone()
            outputs.append((t, out, routed))
        torch.cuda.synchronize()
        for t, actual, routed in outputs:
            if t == 64:
                assert calc_diff(routed, base.reference) < 2e-3
            routed_parts = [torch.empty_like(routed) for _ in range(world)]
            dist.all_gather(routed_parts, routed, group=group)
            isl0 = routed_parts[0]
            for r_i in range(1, 4):
                isl0 = (isl0 + routed_parts[r_i]).bfloat16()
            isl1 = routed_parts[4]
            for r_i in range(5, 8):
                isl1 = (isl1 + routed_parts[r_i]).bfloat16()
            expected = (isl0 + isl1).bfloat16()
            if layout == "replicated":
                assert torch.equal(actual, expected)
                gathered = [torch.empty_like(actual) for _ in range(world)]
                dist.all_gather(gathered, actual, group=group)
                for r_i in range(1, world):
                    assert torch.equal(gathered[0], gathered[r_i])
            else:
                owner_rows = actual.shape[0]
                valid = max(0, min(owner_rows, t - rank * owner_rows))
                if valid > 0:
                    exp = expected[rank * owner_rows : rank * owner_rows + valid]
                    assert torch.equal(actual[:valid], exp)
                if valid < owner_rows:
                    assert (
                        torch.count_nonzero(actual[valid:].view(torch.int16)).item()
                        == 0
                    )


def test_tp8_ar_5d_mixed_regimes(group):
    """Exercise all 3 TP8 4+4 AR regimes (nofence c16, sc c16, ring_sync c8) on one workspace."""
    if dist.get_world_size(group) != 8:
        pytest.skip("TP8 5D AR regime test")
    seq = (8, 256, 16, 128, 1, 256, 32, 8)
    base, weights = _fixture(256, ReLU2(), 2048)
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    cfg = Sm12xMoETpConfig(
        4, 2048, 256, 2, 256, activation=ReLU2(), output_layout="replicated"
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        if layer._workspace.hier_order is None:
            pytest.skip("requires 4+4 PCIe island topology")
        for t in sorted(set(seq)):
            layer.warmup(t, with_shared=False)
        outputs = []
        for idx, t in enumerate(seq * 2):
            if (idx % world) == rank:
                torch.cuda._sleep(500_000)
            out = layer.forward(
                base.x[:t].contiguous(),
                base.ids[:t].contiguous(),
                base.router_weights[:t].contiguous(),
            ).clone()
            routed = layer._workspace.routed[:t].clone()
            outputs.append((t, out, routed))
        torch.cuda.synchronize()
        order = layer._workspace.hier_order
        for t, actual, routed in outputs:
            if t == 256:
                assert calc_diff(routed, base.reference) < 2e-3
            routed_parts = [torch.empty_like(routed) for _ in range(world)]
            dist.all_gather(routed_parts, routed, group=group)
            isl0 = routed_parts[order[0]]
            for r_i in order[1:4]:
                isl0 = (isl0 + routed_parts[r_i]).bfloat16()
            isl1 = routed_parts[order[4]]
            for r_i in order[5:8]:
                isl1 = (isl1 + routed_parts[r_i]).bfloat16()
            expected = (isl0 + isl1).bfloat16()
            assert torch.equal(actual, expected)
            gathered = [torch.empty_like(actual) for _ in range(world)]
            dist.all_gather(gathered, actual, group=group)
            for r_i in range(1, world):
                assert torch.equal(gathered[0], gathered[r_i])

        # Cross-regime CUDA Graph capture & alternating replay (c16 nofence <-> c8 ring_sync).
        graphs = {}
        for t in (8, 256):
            g_x = base.x[:t].contiguous()
            g_ids = base.ids[:t].contiguous()
            g_rw = base.router_weights[:t].contiguous()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = layer.forward(g_x, g_ids, g_rw)
            graphs[t] = (g, g_out)
        for t in (8, 256, 8, 256):
            g, g_out = graphs[t]
            g_out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert not torch.isnan(g_out).any().item()
            gathered = [torch.empty_like(g_out) for _ in range(world)]
            dist.all_gather(gathered, g_out, group=group)
            for r_i in range(1, world):
                assert torch.equal(gathered[0], gathered[r_i])


def _ce_ring_plan(hidden_size: int, num_bands: int, bm: int = 128):
    return {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": [128, 128], "gather": False},
        "fc2": {"bm": bm, "release_columns": hidden_size // num_bands},
    }


def _check_ce_ring_output(
    group, data, output, shared, *, output_layout: str, factor=1.0
):
    from flashinfer.utils import ceil_div

    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    tokens = data.x.shape[0]
    local_ref = (data.reference * factor).float()
    if shared is not None:
        local_ref = local_ref + shared.float()
    parts = [torch.empty_like(local_ref) for _ in range(world)]
    dist.all_gather(parts, local_ref, group=group)
    reduced = sum(parts)
    if output_layout == "replicated":
        assert tuple(output.shape) == (tokens, data.x.shape[1])
        assert calc_diff(output, reduced) < 5e-3
        return
    shard_rows = ceil_div(tokens, world)
    r0 = rank * shard_rows
    r1 = min(tokens, (rank + 1) * shard_rows)
    valid = max(0, r1 - r0)
    assert tuple(output.shape) == (shard_rows, data.x.shape[1])
    if valid > 0:
        assert calc_diff(output[:valid], reduced[r0:r1]) < 5e-3
    if valid < shard_rows:
        assert torch.count_nonzero(output[valid:]).item() == 0


@pytest.mark.parametrize("output_layout", ["sharded", "replicated"])
@pytest.mark.parametrize("num_bands", [1, 2, 4])
@pytest.mark.parametrize("with_shared", [False, True])
def test_ce_ring_bands_and_non_divisible_tail(
    group, output_layout, num_bands, with_shared
):
    tokens = 513
    data, weights = _fixture(tokens, SwiGLU())
    cfg = Sm12xMoETpConfig(
        num_experts=data.w2.shape[0],
        hidden_size=data.x.shape[1],
        local_intermediate_size=data.w2.shape[2] * 2,
        top_k=data.ids.shape[1],
        max_total_tokens=tokens,
        activation=SwiGLU(),
        output_layout=output_layout,
        enable_pdl=False,
        plan=_ce_ring_plan(data.x.shape[1], num_bands),
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(tokens, with_shared=with_shared)
        shared = (
            (torch.randn_like(data.x) * 0.1).bfloat16().contiguous()
            if with_shared
            else None
        )
        out = layer.forward(data.x, data.ids, data.router_weights, shared)
        torch.cuda.synchronize()
        _check_ce_ring_output(group, data, out, shared, output_layout=output_layout)


@pytest.mark.parametrize("output_layout", ["sharded", "replicated"])
def test_ce_ring_cuda_graph_replays_and_20call(group, output_layout):
    from flashinfer.utils import ceil_div

    tokens = 513
    data, weights = _fixture(tokens, SwiGLU())
    cfg = Sm12xMoETpConfig(
        num_experts=data.w2.shape[0],
        hidden_size=data.x.shape[1],
        local_intermediate_size=data.w2.shape[2] * 2,
        top_k=data.ids.shape[1],
        max_total_tokens=tokens,
        activation=SwiGLU(),
        output_layout=output_layout,
        enable_pdl=True,
        plan=_ce_ring_plan(data.x.shape[1], 4),
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(tokens, with_shared=True)
        sx = data.x.clone()
        ssh = (torch.randn_like(data.x) * 0.1).bfloat16().contiguous()
        sids = data.ids.clone()
        swt = data.router_weights.clone()
        out_rows = (
            tokens
            if output_layout == "replicated"
            else ceil_div(tokens, dist.get_world_size(group))
        )
        out = torch.empty(
            (out_rows, data.x.shape[1]), dtype=torch.bfloat16, device=data.x.device
        )
        cap_s = torch.cuda.Stream(device=data.x.device)
        layer.rebind_stream()
        with torch.cuda.stream(cap_s):
            layer.forward(sx, sids, swt, ssh, out=out)
        cap_s.synchronize()
        dist.barrier(group=group)

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=cap_s):
            layer.forward(sx, sids, swt, ssh, out=out)
        dist.barrier(group=group)

        for step, scale in enumerate((1.0, -0.5, 0.75, 1.25)):
            swt.copy_(data.router_weights * scale)
            ssh.fill_(0.05 * (step + 1))
            out.fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier(group=group)
            g1.replay()
            torch.cuda.synchronize()
            _check_ce_ring_output(
                group, data, out, ssh, output_layout=output_layout, factor=scale
            )
        del g1

        g20 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g20, stream=cap_s):
            for _ in range(20):
                layer.forward(sx, sids, swt, ssh, out=out)
        dist.barrier(group=group)
        swt.copy_(data.router_weights)
        ssh.fill_(0.125)
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier(group=group)
        g20.replay()
        torch.cuda.synchronize()
        _check_ce_ring_output(
            group, data, out, ssh, output_layout=output_layout, factor=1.0
        )
        del g20


@pytest.mark.parametrize("output_layout", ["sharded", "replicated"])
def test_ce_ring_and_sm_push_coexistence(group, output_layout):
    from flashinfer.experimental.sm12x_moe_tp.config import is_ce_ring_plan

    small_t = 16
    large_t = 2048
    d_large, weights = _fixture(large_t, SwiGLU())
    d_small = SimpleNamespace(
        x=d_large.x[:small_t].contiguous(),
        ids=d_large.ids[:small_t].contiguous(),
        router_weights=d_large.router_weights[:small_t].contiguous(),
        reference=d_large.reference[:small_t].contiguous(),
    )
    cfg = Sm12xMoETpConfig(
        num_experts=d_large.w2.shape[0],
        hidden_size=d_large.x.shape[1],
        local_intermediate_size=d_large.w2.shape[2] * 2,
        top_k=d_large.ids.shape[1],
        max_total_tokens=large_t,
        activation=SwiGLU(),
        output_layout=output_layout,
        enable_pdl=True,
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(small_t, with_shared=True)
        layer.warmup(large_t, with_shared=True)
        assert not is_ce_ring_plan(layer.get_selected_plan(small_t))
        assert is_ce_ring_plan(layer.get_selected_plan(large_t))

        sh_small = (torch.randn_like(d_small.x) * 0.1).bfloat16().contiguous()
        out_small = layer.forward(
            d_small.x, d_small.ids, d_small.router_weights, sh_small
        )
        torch.cuda.synchronize()
        _check_ce_ring_output(
            group, d_small, out_small, sh_small, output_layout=output_layout
        )

        sh_large = (torch.randn_like(d_large.x) * 0.1).bfloat16().contiguous()
        out_large = layer.forward(
            d_large.x, d_large.ids, d_large.router_weights, sh_large
        )
        torch.cuda.synchronize()
        _check_ce_ring_output(
            group, d_large, out_large, sh_large, output_layout=output_layout
        )


@pytest.mark.parametrize("gather", [False, True])
def test_ce_ring_with_decode_fc1_mixed_plan(group, gather):
    tokens = 64
    data, weights = _fixture(tokens, SwiGLU())
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": [8, 64], "gather": gather},
        "fc2": {"bm": 128, "release_columns": 1024},
    }
    cfg = Sm12xMoETpConfig(
        num_experts=data.w2.shape[0],
        hidden_size=data.x.shape[1],
        local_intermediate_size=data.w2.shape[2] * 2,
        top_k=data.ids.shape[1],
        max_total_tokens=tokens,
        activation=SwiGLU(),
        output_layout="sharded",
        enable_pdl=False,
        plan=plan,
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(tokens, with_shared=True)
        sh = (torch.randn_like(data.x) * 0.1).bfloat16().contiguous()
        out = layer.forward(data.x, data.ids, data.router_weights, sh)
        torch.cuda.synchronize()
        _check_ce_ring_output(group, data, out, sh, output_layout="sharded")


@pytest.mark.parametrize("row_bands", [2, 3, 4])
@pytest.mark.parametrize("with_shared", [False, True])
def test_ce_ring_row_bands_ar_and_graph(group, row_bands, with_shared):
    world = dist.get_world_size(group)
    if world < 4:
        pytest.skip("row_bands > 1 requires TP4 or TP8")
    tokens = 513
    data, weights = _fixture(tokens, SwiGLU())
    plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": [64, 128], "gather": True},
        "fc2": {"bm": 128, "release_columns": data.x.shape[1], "row_bands": row_bands},
    }
    cfg = Sm12xMoETpConfig(
        num_experts=data.w2.shape[0],
        hidden_size=data.x.shape[1],
        local_intermediate_size=data.w2.shape[2] * 2,
        top_k=data.ids.shape[1],
        max_total_tokens=tokens,
        activation=SwiGLU(),
        output_layout="replicated",
        enable_pdl=True,
        plan=plan,
    )
    with Sm12xMoETpLayer(group, cfg, weights) as layer:
        layer.warmup(tokens, with_shared=with_shared)
        sh = (
            (torch.randn_like(data.x) * 0.1).bfloat16().contiguous()
            if with_shared
            else None
        )
        out = layer.forward(data.x, data.ids, data.router_weights, sh)
        torch.cuda.synchronize()
        _check_ce_ring_output(group, data, out, sh, output_layout="replicated")

        if with_shared and row_bands == 2:
            sx = data.x.clone()
            ssh = sh.clone()
            sids = data.ids.clone()
            swt = data.router_weights.clone()
            g_out = torch.empty_like(data.x)
            cap_s = torch.cuda.Stream(device=data.x.device)
            layer.rebind_stream()
            with torch.cuda.stream(cap_s):
                layer.forward(sx, sids, swt, ssh, out=g_out)
            cap_s.synchronize()
            dist.barrier(group=group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_s):
                layer.forward(sx, sids, swt, ssh, out=g_out)
            dist.barrier(group=group)
            for step, scale in enumerate((1.0, -0.5, 0.75)):
                swt.copy_(data.router_weights * scale)
                ssh.fill_(0.05 * (step + 1))
                g_out.fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier(group=group)
                g.replay()
                torch.cuda.synchronize()
                _check_ce_ring_output(
                    group, data, g_out, ssh, output_layout="replicated", factor=scale
                )
            del g
