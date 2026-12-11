"""Replay fixed Rubin plans that share rank-local launch scratch."""

import pytest
import torch

from flashinfer import moe_ep
from flashinfer.moe_ep.core.kernel import workspace_pool
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import comm
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
    GENPHASE_MAX_ROUTES_PER_RANK,
    Sm107BlockScaledSymmBuffer,
)
from tests.moe_ep import test_moe_ep_sm107_block_scaled_mega_multirank as problem
from tests.moe_ep.sm107_test_utils import weight_pack
from tests.moe_ep.test_sm107_auto_multirank import rubin_bootstrap  # noqa: F401


def _check_group_disagreement(layer, profiles, rank, monkeypatch):
    first, second, third = profiles
    with pytest.raises(ValueError, match="EP ranks disagree on shared scratch"):
        layer.create_workspace_group([first, third, second] if rank == 1 else profiles)
    with pytest.raises(ValueError, match="EP ranks disagree on shared scratch"):
        layer.create_workspace_group(profiles[:2] if rank == 1 else profiles)
    with pytest.raises(RuntimeError, match="duplicate MegaMoE workspace profile"):
        layer.create_workspace_group([first, second, second] if rank == 1 else profiles)
    with monkeypatch.context() as patch:
        if rank == 1:
            patch.setattr(workspace_pool, "pooled_workspace_key_refcount", lambda _: 1)
        with pytest.raises(ValueError, match="EP ranks disagree on shared scratch"):
            layer.create_workspace_group(profiles)
    assert not layer._workspaces


def _check_failed_group_cleanup(layer, profiles, rank, monkeypatch, failure):
    allocated = [[] for _ in profiles]
    freed = []
    member = 0
    allocate = comm.sym_empty_bytes
    bind_view = comm.zero_sym_view
    bind = Sm107BlockScaledSymmBuffer._bind_execution_state
    free_tensor = comm.free_sym_tensor
    free_root = comm.free_sym_root

    def record_allocation(nbytes):
        root = allocate(nbytes)
        allocated[member].append(int(root.handle))
        return root

    def view_or_fail(*args):
        if rank == 1 and member == len(profiles) - 1 and failure == "view":
            raise RuntimeError("injected workspace view failure")
        return bind_view(*args)

    def bind_or_fail(workspace):
        nonlocal member
        if rank == 1 and member == len(profiles) - 1 and failure == "binding":
            raise RuntimeError("injected workspace binding failure")
        bind(workspace)
        member += 1

    def record_tensor_free(tensor):
        addr = tensor.data_ptr() if tensor is not None else None
        free_tensor(tensor)
        if addr is not None:
            freed.append(addr)

    def record_root_free(root):
        addr = int(root.handle)
        free_root(root)
        freed.append(addr)

    with monkeypatch.context() as patch:
        patch.setattr(comm, "sym_empty_bytes", record_allocation)
        patch.setattr(comm, "zero_sym_view", view_or_fail)
        patch.setattr(Sm107BlockScaledSymmBuffer, "_bind_execution_state", bind_or_fail)
        patch.setattr(comm, "free_sym_tensor", record_tensor_free)
        patch.setattr(comm, "free_sym_root", record_root_free)
        with pytest.raises(RuntimeError, match=f"injected workspace {failure} failure"):
            layer.create_workspace_group(profiles)
    assert not layer._workspaces

    offset = 0
    for buffers in reversed(allocated):
        assert sorted(freed[offset : offset + len(buffers)]) == sorted(buffers)
        offset += len(buffers)
    assert len(freed) == offset


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2, architecture=107)
@pytest.mark.parametrize(
    "kind,profiles",
    [
        ("mxfp4_mxfp8", [(64, "genphase"), (128, "genphase"), (1200, "inference")]),
        ("nvfp4", [(64, "genphase"), (128, "genphase"), (1200, "inference")]),
        ("nvfp4", [(64, "genphase"), (1200, "inference")]),
        ("nvfp4", [(64, "genphase"), (128, "genphase")]),
        ("nvfp4", [(64, "inference"), (1200, "inference")]),
    ],
    ids=[
        "mixed-group",
        "nvfp4-group",
        "mixed-variant-pair",
        "genphase-pair",
        "inference-pair",
    ],
)
def test_alternating_shared_scratch_graphs(
    kind,
    profiles,
    rubin_bootstrap,  # noqa: F811
    monkeypatch,
):
    bootstrap = rubin_bootstrap
    rank, world = bootstrap.rank, bootstrap.world_size
    w13, w2, x, ids, scores = problem._global_problem(world)
    packed, _, _ = weight_pack(w13, w2, kind)
    experts_per_rank = problem.NUM_EXPERTS // world
    experts = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)
    weights = moe_ep.PrequantizedMoEWeights(
        *(
            getattr(packed, name)[experts]
            for name in ("w13", "w2", "w13_scale", "w2_scale")
        )
    )
    layers = []
    graphs = []

    def make_layer():
        layer = moe_ep.MoEEpMegaLayer(
            bootstrap,
            moe_ep.FleetParams(problem.NUM_EXPERTS, profiles[-1][0], problem.HIDDEN),
            weights,
            moe_ep.MegaConfig(
                megakernel=problem._megakernel_config(
                    kind, apply_routing_weights_before_fc2=True
                ),
            ),
        )
        layers.append(layer)
        return layer

    requests = [
        dict(
            max_tokens_per_rank=capacity,
            kernel_variant=variant,
            knobs=(
                dict(
                    cluster_shape_mn=(4, 1),
                    fallback_cluster_shape_mn=None,
                    fc2_use_bulk=True,
                )
                if variant == "genphase"
                else None
            ),
        )
        for capacity, variant in profiles
    ]
    try:
        layer = make_layer()
        control = make_layer()
        if kind == "nvfp4" and len(profiles) == 3:
            with pytest.raises(
                ValueError, match="GenPhase supports at most 65536 routes"
            ):
                layer.create_workspace(
                    GENPHASE_MAX_ROUTES_PER_RANK // problem.TOP_K + 1,
                    kernel_variant="genphase",
                )
            _check_group_disagreement(layer, requests, rank, monkeypatch)
            _check_failed_group_cleanup(layer, requests, rank, monkeypatch, "view")
            _check_failed_group_cleanup(layer, requests, rank, monkeypatch, "binding")
        members = layer.create_workspace_group(requests)
        controls = [control.create_workspace(**request) for request in requests]
        workspaces = [handle._backend_workspace for handle in members]
        for handle, (_, variant) in zip(members, profiles, strict=True):
            assert handle._backend_workspace.config.kernel_variant == variant
        assert layer._default_workspace_handle is members[-1]
        scratch = max((ws.tmp_workspace for ws in workspaces), key=torch.numel)
        assert {ws.tmp_workspace.data_ptr() for ws in workspaces} == {
            scratch.data_ptr()
        }
        for name in ("local_workspace", "shared_workspace", "output_activation"):
            assert len({getattr(ws, name).data_ptr() for ws in workspaces}) == len(
                workspaces
            )
        other_layer = make_layer()
        other_members = other_layer.create_workspace_group(requests)
        for handle, workspace in zip(other_members, workspaces, strict=True):
            assert handle._backend_workspace is workspace
        other_layer.destroy()

        def make_batch(rows, masked=False):
            route_ids = ids[rank, :rows].clone()
            if masked:
                # Rank 1 has no outgoing contributions but still computes
                # work routed to it by rank 0.
                route_ids.fill_(-1)
            return moe_ep.MoEEpTensors(
                x[rank, :rows].clone(), route_ids, scores[rank, :rows].clone()
            )

        batches = [make_batch(33 if rank == 0 else 0)]
        if len(profiles) == 3:
            batches.append(make_batch(x.shape[1], masked=rank == 1))
        batches.append(
            make_batch(x.shape[1], masked=rank == 1 and profiles[-1][1] == "genphase")
        )
        pairs = list(zip(members, controls, batches, strict=True))
        outputs = []
        for handle, control_handle, batch in pairs:
            layer.warmup(batch, workspace=handle)
            control.warmup(batch, workspace=control_handle)
            graph = torch.cuda.CUDAGraph()
            graphs.append(graph)
            with torch.cuda.graph(graph):
                outputs.append(layer.forward(batch, workspace=handle))

        def local_bytes(workspace):
            local_bytes = workspace.local_workspace.untyped_storage().nbytes()
            tmp = workspace.tmp_workspace
            return local_bytes + (0 if tmp is None else tmp.untyped_storage().nbytes())

        separate_bytes = sum(
            local_bytes(handle._backend_workspace) for handle in controls
        )
        shared_bytes = scratch.untyped_storage().nbytes() + sum(
            ws.local_workspace.untyped_storage().nbytes() for ws in workspaces
        )
        assert shared_bytes < separate_bytes
        print(
            f"{kind} rank {rank}: local scratch and state {separate_bytes} -> {shared_bytes} bytes"
        )

        both = torch.cuda.CUDAGraph()
        graphs.append(both)
        with torch.cuda.graph(both):
            both_outputs = [
                layer.forward(batch, workspace=handle) for handle, _, batch in pairs
            ]

        order = tuple(range(len(pairs)))
        for replay_order in (order, order[::-1], order):
            for index in replay_order:
                handle, control_handle, batch = pairs[index]
                batch.hidden_states.neg_()
                batch.topk_ids.copy_(
                    torch.where(
                        batch.topk_ids >= 0,
                        (batch.topk_ids + 1) % problem.NUM_EXPERTS,
                        batch.topk_ids,
                    )
                )
                expected = control.forward(batch, workspace=control_handle)
                scratch.fill_(0xA5)
                torch.testing.assert_close(
                    layer.forward(batch, workspace=handle), expected, rtol=0, atol=0
                )
                scratch.fill_(0x5A)
                graphs[index].replay()
                torch.testing.assert_close(outputs[index], expected, rtol=0, atol=0)

        expected = [
            control.forward(batch, workspace=control_handle)
            for _, control_handle, batch in pairs
        ]
        for replay_order in (order, order[::-1]):
            for index in replay_order:
                graphs[index].replay()
            for actual, reference in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        both.replay()
        for actual, reference in zip(both_outputs, expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

        graphs.pop().reset()
        graphs.pop(0).reset()
        members[0].destroy()
        graphs[0].replay()
        torch.testing.assert_close(outputs[1], expected[1], rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        for graph in reversed(graphs):
            graph.reset()
        for layer in reversed(layers):
            layer.destroy()
