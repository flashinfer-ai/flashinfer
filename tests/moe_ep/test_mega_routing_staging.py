from dataclasses import replace

import pytest
import torch

from flashinfer.moe_ep import EplbRouting, MoEEpTensors
from flashinfer.moe_ep.backends.mega.kernel import routing_staging


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
        reason="Requires SM100, SM103, or SM107",
    ),
]


@pytest.fixture
def packed_inputs(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    monkeypatch.setattr(routing_staging, "_COMPILED", {})
    tensors = MoEEpTensors(
        hidden_states=torch.full((8, 64), 1, device="cuda", dtype=torch.uint8).view(
            torch.float8_e4m3fn
        ),
        scales=torch.full((8, 2), 3, device="cuda", dtype=torch.uint8),
        topk_ids=torch.arange(2, dtype=torch.int64, device="cuda").repeat(8, 1),
        topk_weights=torch.ones((8, 2), device="cuda"),
    )
    workspace = SimpleNamespace(
        x=torch.empty((16, 64), device="cuda", dtype=torch.uint8),
        x_sf=torch.empty((16, 4), device="cuda", dtype=torch.uint8),
        topk_idx=torch.empty((16, 2), device="cuda", dtype=torch.int32),
        topk_weights=torch.empty((16, 2), device="cuda"),
    )
    return tensors, workspace


@pytest.mark.parametrize("use_tvm_ffi", [False, True])
def test_packed_staging_rebinds_replaced_storage(packed_inputs, use_tvm_ffi):
    tensors, workspace = packed_inputs

    def stage():
        assert routing_staging.stage_packed_inputs(
            tensors, workspace, scale_cols=2, use_tvm_ffi=use_tvm_ffi
        )
        torch.testing.assert_close(
            workspace.x[:8], tensors.hidden_states.view(torch.uint8)
        )
        torch.testing.assert_close(workspace.x_sf[:8, :2], tensors.scales)
        assert (workspace.x_sf[:8, 2:] == 0).all()

    stage()
    entry = workspace._packed_staging
    tensors.hidden_states.view(torch.uint8).fill_(2)
    tensors.scales.fill_(4)
    stage()
    assert workspace._packed_staging is entry

    replacement = torch.full((8, 64), 9, device="cuda", dtype=torch.uint8)
    tensors.hidden_states.set_(replacement.view(torch.float8_e4m3fn))
    tensors.scales.set_(torch.full_like(tensors.scales, 5))
    stage()
    assert workspace._packed_staging is not entry
    assert workspace._packed_staging.compiled is entry.compiled


def test_unwarmed_packed_staging_copy_fallback_in_graph(packed_inputs):
    tensors, workspace = packed_inputs
    tensors.topk_ids[0, 0] = -1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert not routing_staging.stage_packed_inputs(tensors, workspace, scale_cols=2)
        routing_staging.stage_routes(
            tensors.topk_ids,
            tensors.topk_weights,
            workspace.topk_idx,
            workspace.topk_weights,
            workspace=workspace,
        )

    try:
        assert not routing_staging._COMPILED
        for weight in (1.0, 2.0):
            tensors.topk_weights.fill_(weight)
            graph.replay()
            torch.testing.assert_close(
                workspace.topk_idx[:8], tensors.topk_ids.to(torch.int32)
            )
            torch.testing.assert_close(
                workspace.topk_weights[:8],
                tensors.topk_weights.masked_fill(tensors.topk_ids == -1, 0),
            )
    finally:
        graph.reset()


def test_unwarmed_eplb_staging_requires_warmup(packed_inputs, monkeypatch):
    tensors, workspace = packed_inputs
    routing = EplbRouting(
        logical_to_physical_map=torch.arange(2, device="cuda").reshape(2, 1),
        logical_replica_count=torch.ones(2, device="cuda", dtype=torch.int32),
        expert_load=torch.zeros(2, device="cuda", dtype=torch.int32),
        should_record=torch.tensor(False, device="cuda"),
        num_unpadded_tokens=torch.tensor(8, device="cuda", dtype=torch.int32),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="Warm input staging"):
        routing_staging.stage_packed_inputs(
            tensors, workspace, scale_cols=2, eplb_routing=routing
        )
    assert not routing_staging._COMPILED


@pytest.mark.parametrize("use_tvm_ffi", [False, True])
@pytest.mark.parametrize("column_stride", [1, 2])
def test_packed_eplb_capture_reuses_dynamic_scale_stride(
    packed_inputs, use_tvm_ffi, column_stride
):
    tensors, workspace = packed_inputs
    rows = tensors.hidden_states.shape[0]
    row_stride = 5 * column_stride
    backing = torch.arange(rows * row_stride, device="cuda", dtype=torch.uint8)
    scales = tensors.scales
    scales.set_(backing.as_strided((rows, 2), (2 * column_stride, column_stride)))
    pointer = scales.data_ptr()
    tensors.topk_ids[0, 0] = -1
    routing = EplbRouting(
        logical_to_physical_map=torch.tensor([[1], [0]], device="cuda"),
        logical_replica_count=torch.ones(2, device="cuda", dtype=torch.int32),
        expert_load=torch.zeros(2, device="cuda", dtype=torch.int32),
        should_record=torch.tensor(False, device="cuda"),
        num_unpadded_tokens=torch.tensor(rows, device="cuda", dtype=torch.int32),
    )

    def stage():
        assert routing_staging.stage_packed_inputs(
            tensors,
            workspace,
            scale_cols=2,
            use_tvm_ffi=use_tvm_ffi,
            eplb_routing=routing,
        )

    stage()
    torch.cuda.synchronize()
    entry = workspace._packed_staging
    scales.set_(backing.as_strided((rows, 2), (row_stride, column_stride)))
    assert scales.data_ptr() == pointer
    assert (routing.expert_load == 0).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
    try:
        assert workspace._packed_staging is not entry
        assert workspace._packed_staging.compiled is entry.compiled
        assert len(routing_staging._COMPILED) == 1
        routing.should_record.fill_(True)
        for value in (19, 23):
            scales[:, 1].fill_(value)
            routing.expert_load.zero_()
            graph.replay()
            torch.testing.assert_close(workspace.x_sf[:rows, :2], scales)
            torch.testing.assert_close(
                workspace.topk_idx[:rows],
                torch.where(tensors.topk_ids == -1, -1, 1 - tensors.topk_ids).int(),
            )
            assert routing.expert_load.tolist() == [rows, rows - 1]
    finally:
        graph.reset()


@pytest.mark.parametrize("use_tvm_ffi", [False, True])
@pytest.mark.parametrize("kind", ["broadcast", "singleton", "singleton_broadcast"])
def test_packed_scale_staging_keeps_static_layouts_separate(
    packed_inputs, use_tvm_ffi, kind
):
    tensors, workspace = packed_inputs
    rows = tensors.hidden_states.shape[0]
    if kind == "broadcast":
        tensors.scales = torch.arange(rows * 2, device="cuda", dtype=torch.uint8).view(
            rows, 2
        )
        alternate = replace(tensors, scales=tensors.scales[:1].expand(rows, -1))
    else:
        if kind == "singleton_broadcast":
            tensors.scales = tensors.scales[:1].expand(rows, -1)
        else:
            tensors.scales = torch.arange(
                rows * 4, device="cuda", dtype=torch.uint8
            ).view(rows, 4)[:, ::2]
        alternate = replace(
            tensors,
            hidden_states=tensors.hidden_states[:1],
            topk_ids=tensors.topk_ids[:1],
            topk_weights=tensors.topk_weights[:1],
            scales=tensors.scales[:1],
        )
        assert alternate.scales.stride() == tensors.scales.stride()

    def stage(batch):
        assert routing_staging.stage_packed_inputs(
            batch, workspace, scale_cols=2, use_tvm_ffi=use_tvm_ffi
        )

    def check(batch):
        live = batch.hidden_states.shape[0]
        torch.testing.assert_close(workspace.x_sf[:live, :2], batch.scales)

    stage(alternate)
    check(alternate)
    alternate_kernel = workspace._packed_staging.compiled
    stage(tensors)
    check(tensors)
    assert workspace._packed_staging.compiled is not alternate_kernel
    assert len(routing_staging._COMPILED) == 2

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(tensors)
    try:
        graph.replay()
        check(tensors)
        assert len(routing_staging._COMPILED) == 2
    finally:
        graph.reset()
