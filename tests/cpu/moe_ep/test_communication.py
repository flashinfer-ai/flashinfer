"""Host-only tests of the MoEEpCommunication layer and its backends.

The backends' kernels and transports are replaced by stubs, so these tests
check the contract plumbing (payload order, id translation, state handling,
registry and split-layer routing) without GPUs. Multi-GPU correctness lives in
test_moe_ep_communication_multirank.py.
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings

import pytest
import torch

from flashinfer.fused_moe import QuantFormat
from flashinfer.moe_ep import (
    BootstrapConfig,
    CakeAlltoAll,
    CakeAlltoAllConfig,
    EpAlgorithm,
    EpLayout,
    FleetParams,
    IdentityConfig,
    MoEEpCommParams,
    MoEEpCommunication,
    MoEEpConfigError,
    MoEEpDispatchResult,
    MoEEpSplitLayer,
    MoEEpTensors,
    NCCLEPConfig,
    NVLinkOneSidedAlltoAll,
    NVLinkOneSidedConfig,
    NVLinkTwoSidedAlltoAll,
    SplitConfig,
    create_communication,
    dummy_moe_weights,
    register_communication,
)
from flashinfer.moe_ep.core.comm.communication import (
    _COMMUNICATION_REGISTRY,
    is_communication_backend,
)


class _LoopbackConfig:
    backend_name = "test_loopback"


@pytest.fixture
def loopback_backend():
    """Single-rank backend that receives its own tokens, padded to capacity."""
    log: dict = {}

    @register_communication("test_loopback")
    class _Loopback(MoEEpCommunication):
        def __init__(self, bootstrap, params, config=None, tag=None):
            super().__init__(bootstrap, params)
            log["config"] = config
            log["tag"] = tag

        @classmethod
        def is_platform_supported(cls) -> bool:
            return True

        def dispatch(
            self,
            hidden_states,
            topk_ids,
            topk_weights=None,
            *,
            hidden_states_scale=None,
            runtime_max_tokens_per_rank=None,
            eplb_local_stats=None,
        ):
            rows = self.params.max_tokens_per_rank
            n = hidden_states.shape[0]
            recv = hidden_states.new_zeros(rows, hidden_states.shape[1])
            recv[:n] = hidden_states
            ids = torch.full(
                (rows, topk_ids.shape[1]),
                self.params.invalid_expert_id,
                dtype=torch.int32,
            )
            ids[:n] = topk_ids
            weights = torch.zeros(rows, topk_ids.shape[1])
            weights[:n] = topk_weights
            log["local_num_tokens"] = n
            return MoEEpDispatchResult(
                hidden_states=recv,
                topk_ids=ids,
                topk_weights=weights,
                tokens_per_rank=rows,
            )

        def combine(self, expert_output, *, output=None):
            result = expert_output[: log["local_num_tokens"]]
            if output is not None:
                output.copy_(result)
                return output
            return result

        def destroy(self):
            log["destroyed"] = True

    yield log
    _COMMUNICATION_REGISTRY.pop("test_loopback", None)


def _params(**overrides) -> MoEEpCommParams:
    fields = dict(num_experts=4, top_k=2, max_tokens_per_rank=3, hidden_size=8)
    fields.update(overrides)
    return MoEEpCommParams(**fields)


class TestCommParams:
    @pytest.mark.cpu_only
    def test_rejects_non_positive_sizes(self) -> None:
        with pytest.raises(ValueError, match="max_tokens_per_rank"):
            _params(max_tokens_per_rank=0)

    @pytest.mark.cpu_only
    def test_rejects_top_k_above_num_experts(self) -> None:
        with pytest.raises(ValueError, match="top_k"):
            _params(top_k=5)

    @pytest.mark.cpu_only
    def test_rejects_invalid_id_inside_expert_range(self) -> None:
        with pytest.raises(ValueError, match="invalid_expert_id"):
            _params(invalid_expert_id=2)
        assert _params(invalid_expert_id=4).invalid_expert_id == 4

    @pytest.mark.cpu_only
    def test_token_dtype_defaults_to_bf16(self) -> None:
        assert _params().token_dtype == torch.bfloat16
        assert _params(dtype=torch.float32).token_dtype == torch.float32

    @pytest.mark.cpu_only
    def test_dispatch_bytes_follow_the_dispatch_format(self) -> None:
        def dispatch_bytes(**overrides):
            return _params(hidden_size=7168, **overrides).dispatch_bytes_per_token

        assert dispatch_bytes() == 2 * 7168
        assert dispatch_bytes(dtype=torch.float32) == 4 * 7168
        assert dispatch_bytes(dispatch_format=QuantFormat.MXFP8) == 7168 + 224
        assert dispatch_bytes(dispatch_format=QuantFormat.NVFP4) == 3584 + 448
        with pytest.raises(ValueError, match="dispatch_format"):
            _params(dispatch_format=QuantFormat.INT4)


class TestRegistry:
    @pytest.mark.cpu_only
    def test_builtin_backends_are_registered(self) -> None:
        for name in ("nvlink_one_sided", "cake", "nvlink_two_sided"):
            assert is_communication_backend(name)
        assert is_communication_backend(NVLinkOneSidedConfig())
        assert is_communication_backend(CakeAlltoAllConfig())
        # NCCL-EP and NIXL-EP are Fleet/Handle transports.
        assert not is_communication_backend("nccl_ep")
        assert not is_communication_backend("nixl_ep")
        assert not is_communication_backend(object())

    @pytest.mark.cpu_only
    def test_cuda_graph_capability(self) -> None:
        assert NVLinkOneSidedAlltoAll.supports_cuda_graph
        assert CakeAlltoAll.supports_cuda_graph
        assert NVLinkTwoSidedAlltoAll.supports_cuda_graph

    @pytest.mark.cpu_only
    def test_create_by_name_and_by_config(self, loopback_backend) -> None:
        bootstrap = BootstrapConfig(world_size=1, rank=0)
        comm = create_communication(bootstrap, _params(), "test_loopback", tag=7)
        assert loopback_backend["config"] is None
        assert loopback_backend["tag"] == 7
        assert comm.backend_name == "test_loopback"
        assert comm.num_local_experts == 4

        config = _LoopbackConfig()
        create_communication(bootstrap, _params(), config)
        assert loopback_backend["config"] is config

    @pytest.mark.cpu_only
    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(KeyError, match="unknown communication backend"):
            create_communication(
                BootstrapConfig(world_size=1, rank=0), _params(), "no_such_backend"
            )

    @pytest.mark.cpu_only
    def test_experts_must_divide_across_ranks(self, loopback_backend) -> None:
        with pytest.raises(ValueError, match="divisible"):
            create_communication(
                BootstrapConfig(world_size=3, rank=0), _params(), "test_loopback"
            )


@pytest.fixture
def isolated_single_rank_gloo(tmp_path):
    import torch.distributed as dist

    initialized_here = not dist.is_initialized()
    if initialized_here:
        dist.init_process_group(
            backend="gloo",
            rank=0,
            world_size=1,
            init_method=(tmp_path / "gloo-rendezvous").as_uri(),
        )
    try:
        yield
    finally:
        if initialized_here:
            dist.destroy_process_group()


def _split_layer(comm, layout=EpLayout.RANK_MAJOR, num_experts=4, hidden=8):
    return MoEEpSplitLayer(
        bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
        fleet_params=FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=3,
            token_hidden_size=hidden,
            dtype_bytes=4,
            algorithm=EpAlgorithm.LOW_LATENCY,
            layout=layout,
        ),
        weights=dummy_moe_weights(num_local_experts=num_experts, hidden=hidden),
        backend=SplitConfig(comm=comm, kernel=IdentityConfig()),
    )


class TestSplitLayerRouting:
    @pytest.mark.cpu_only
    def test_fleet_backends_keep_the_fleet_path(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "flashinfer.moe_ep.modes.split_layer.validate_arch_for_backend",
            lambda name: None,
        )
        layer = _split_layer(NCCLEPConfig(), layout=EpLayout.EXPERT_MAJOR)
        assert not layer._uses_communication()

    @pytest.mark.cpu_only
    def test_unregistered_backend_is_rejected_at_init(self) -> None:
        with pytest.raises(MoEEpConfigError, match="registered as neither"):
            _split_layer("no_such_backend")

    @pytest.mark.cpu_only
    def test_communication_backend_requires_rank_major(self, loopback_backend) -> None:
        with pytest.raises(MoEEpConfigError, match="RANK_MAJOR"):
            _split_layer(_LoopbackConfig(), layout=EpLayout.EXPERT_MAJOR)

    @pytest.mark.cpu_only
    def test_communication_path_passes_global_routing(
        self, loopback_backend, isolated_single_rank_gloo
    ) -> None:
        layer = _split_layer(_LoopbackConfig())
        assert layer._uses_communication()

        seen = {}
        compute = layer._kernel.compute

        def capture(ctx):
            seen["ctx"] = ctx
            return compute(ctx)

        layer._kernel.compute = capture
        x = torch.arange(16, dtype=torch.float32).view(2, 8)
        t = MoEEpTensors(
            hidden_states=x,
            topk_ids=torch.tensor([[0, 3], [2, 1]]),
            topk_weights=torch.full((2, 2), 0.5),
        )
        out = layer(t)

        torch.testing.assert_close(out, x)
        ctx = seen["ctx"]
        assert ctx.expert_tensors.shape == (1, 3, 8)
        assert ctx.num_tokens == 3
        # The received global ids reach the kernel unchanged; the padding row
        # carries the invalid id.
        assert ctx.recv_topk_idx_global
        assert ctx.recv_topk_idx.tolist() == [[0, 3], [2, 1], [-1, -1]]

        state = layer.create_graph_state(t)
        out = layer(t, graph_state=state)
        assert out is state.out
        torch.testing.assert_close(out, x)

        # The kernel drops its references to the receive buffers before the
        # transport that owns them is destroyed.
        order = []
        kernel_destroy = layer._kernel.destroy
        comm_destroy = layer._communication.destroy
        layer._kernel.destroy = lambda: (order.append("kernel"), kernel_destroy())
        layer._communication.destroy = lambda: (
            order.append("communication"),
            comm_destroy(),
        )
        layer.destroy()
        assert order == ["kernel", "communication"]
        assert state.destroyed
        assert loopback_backend["destroyed"]

    @pytest.mark.cpu_only
    def test_graph_state_requires_a_capturable_backend(
        self, loopback_backend, isolated_single_rank_gloo, monkeypatch
    ) -> None:
        layer = _split_layer(_LoopbackConfig())
        t = MoEEpTensors(
            hidden_states=torch.zeros(2, 8),
            topk_ids=torch.zeros(2, 2, dtype=torch.int64),
            topk_weights=torch.ones(2, 2),
        )
        monkeypatch.setattr(
            _COMMUNICATION_REGISTRY["test_loopback"], "supports_cuda_graph", False
        )
        with pytest.raises(MoEEpConfigError, match="CUDA graph"):
            layer.create_graph_state(t)
        layer.destroy()


class _FakeCakeOps:
    """Records the kernel operations CakeAlltoAll calls; dispatch returns zeros."""

    def __init__(self) -> None:
        self.calls: dict = {}

    def workspace_size_per_rank(self, *args, **kwargs):
        self.calls["workspace_size"] = (args, kwargs)
        return 1 << 12

    def dispatch(self, topk_ids, payloads, workspace, metainfo, rt, *args, **kwargs):
        self.calls["dispatch"] = (payloads, rt, args, kwargs)
        ep_size = workspace.shape[0]
        recv = [torch.zeros(ep_size, rt, *p.shape[1:], dtype=p.dtype) for p in payloads]
        return recv, 0, None

    def sanitize(self, expert_ids, workspace, metainfo, ep_rank, invalid_id, **kwargs):
        self.calls["sanitize"] = (expert_ids, invalid_id, kwargs)

    def combine(self, payload, local_num_tokens, *args, **kwargs):
        self.calls["combine"] = (payload, local_num_tokens, args, kwargs)
        return torch.zeros(local_num_tokens, payload.shape[-1])


@pytest.fixture
def fake_cake(monkeypatch):
    import flashinfer.comm.mnnvl as mnnvl
    from flashinfer.moe_ep.backends.split.comm.cake import kernels as a2a
    from flashinfer.comm.mapping import Mapping
    from flashinfer.moe_ep.backends.split.comm.cake import communication as cake

    ops = _FakeCakeOps()
    monkeypatch.setattr(a2a, "workspace_size_per_rank", ops.workspace_size_per_rank)
    monkeypatch.setattr(a2a, "dispatch", ops.dispatch)
    monkeypatch.setattr(a2a, "sanitize_expert_ids", ops.sanitize)
    monkeypatch.setattr(a2a, "combine", ops.combine)
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", staticmethod(lambda: None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    def acquire(self, mapping, workspace_size_per_rank, dispatch_bytes, combine_bytes):
        ops.calls["acquire"] = workspace_size_per_rank
        return {
            "workspace": torch.zeros(
                self.ep_size, workspace_size_per_rank, dtype=torch.uint8
            ),
            "metainfo": torch.zeros(1, dtype=torch.int64),
            "workspace_size_per_rank": workspace_size_per_rank,
            "payload_offset": 0,
            "combine_offset": workspace_size_per_rank // 2,
            "round_owner": None,
            "views": {},
            "refcount": 1,
            "key": None,
        }

    monkeypatch.setattr(CakeAlltoAll, "_acquire_workspace", acquire)
    monkeypatch.setattr(
        cake,
        "mnnvl_mapping_and_config",
        lambda bootstrap, comm_backend: (
            Mapping(
                world_size=bootstrap.world_size,
                rank=bootstrap.rank,
                tp_size=bootstrap.world_size,
                moe_ep_size=bootstrap.world_size,
            ),
            None,
        ),
    )
    monkeypatch.setattr(
        CakeAlltoAll, "is_platform_supported", classmethod(lambda cls: True)
    )
    return ops


@pytest.mark.cpu_only
def test_cake_sizes_dispatch_by_format(fake_cake) -> None:
    create_communication(
        BootstrapConfig(world_size=2, rank=0),
        _params(hidden_size=64, dispatch_format=QuantFormat.NVFP4),
        "cake",
    )
    args, _ = fake_cake.calls["workspace_size"]
    _, _, dispatch_bytes, combine_bytes, _ = args
    # NVFP4 values and scales, then int32 ids and FP32 weights for top_k=2.
    assert dispatch_bytes == 32 + 4 + 2 * 4 * 2
    assert combine_bytes == 64 * 2


@pytest.mark.cpu_only
def test_cake_payload_plumbing(fake_cake) -> None:
    comm = create_communication(
        BootstrapConfig(world_size=2, rank=0),
        _params(),
        CakeAlltoAllConfig(use_low_precision_combine=True),
    )
    assert isinstance(comm, CakeAlltoAll)

    hidden = torch.ones(2, 8, dtype=torch.bfloat16)
    scale = torch.ones(2, 1, dtype=torch.uint8)
    ids = torch.tensor([[0, 3], [1, 2]])
    weights = torch.ones(2, 2)
    result = comm.dispatch(
        hidden, ids, weights, hidden_states_scale=scale, runtime_max_tokens_per_rank=2
    )

    payloads, rt, _, kwargs = fake_cake.calls["dispatch"]
    assert rt == 2
    # Payloads are ordered descending by element size so Cake's contiguous
    # workspace packing stays aligned to every payload's element size.
    assert [p.dtype for p in payloads] == [
        torch.int32,
        torch.float32,
        torch.bfloat16,
        torch.uint8,
    ]
    # enable_pdl=None leaves the choice to the ops (device_support_pdl).
    assert kwargs["enable_pdl"] is None
    sanitized_ids, invalid_id, kwargs = fake_cake.calls["sanitize"]
    assert sanitized_ids.dtype == torch.int32 and sanitized_ids.shape == (2, 2, 2)
    assert invalid_id == -1
    assert kwargs["enable_pdl"] is None
    assert result.tokens_per_rank == 2
    assert result.hidden_states.shape == (4, 8)
    assert result.hidden_states_scale.shape == (4, 1)
    assert result.topk_ids.shape == (4, 2)
    assert result.topk_weights.dtype == torch.float32
    assert result.extra_payloads == ()

    buffer = comm.get_combine_input_buffer(torch.bfloat16)
    assert buffer.shape == (4, 8)
    # Cake dispatch also sends a token to the rank an invalid pick (such as -1)
    # maps to, where its row can have no local expert, so every row is written.
    assert not comm.combine_reads_only_local_expert_rows
    comm.combine(buffer)
    payload, local_num_tokens, args, kwargs = fake_cake.calls["combine"]
    assert payload.shape == (2, 2, 8) and local_num_tokens == 2
    # Positional payload_in_workspace follows the combine payload offset, which
    # is the region pinned at allocation, not the offset dispatch returned.
    assert args[-2] == comm._state["combine_offset"] != 0
    assert args[-1] is True
    assert kwargs["use_low_precision"] is True

    comm.dispatch(hidden, ids, weights)
    comm.combine(torch.zeros(6, 8, dtype=torch.bfloat16))
    assert fake_cake.calls["combine"][2][-1] is False

    # Mixed-dtype extras (narrow uint8 before wider int32) are sorted by
    # element size for Cake's op and returned in the caller's order.
    extra = (torch.ones(2, 3, dtype=torch.uint8), torch.ones(2, 4, dtype=torch.int32))
    result = comm.dispatch(hidden, ids, extra_payloads=extra)
    payloads = fake_cake.calls["dispatch"][0]
    assert [p.element_size() for p in payloads] == sorted(
        (p.element_size() for p in payloads), reverse=True
    )
    assert [(p.dtype, p.shape) for p in result.extra_payloads] == [
        (torch.uint8, (6, 3)),
        (torch.int32, (6, 4)),
    ]
    comm.combine(torch.zeros(6, 8, dtype=torch.bfloat16))

    # Invalid extra payloads fail before the dispatch op runs.
    fake_cake.calls.pop("dispatch")
    for bad_extra, match in (
        (torch.ones(2, dtype=torch.int32), "2-D"),
        (torch.ones(1, 4, dtype=torch.int32), "2 rows"),
        (torch.ones(2, 8, dtype=torch.int32)[:, ::2], "contiguous"),
        (torch.ones(2, 4, dtype=torch.int32, device="meta"), "device|cpu"),
    ):
        with pytest.raises(ValueError, match=match):
            comm.dispatch(hidden, ids, extra_payloads=(bad_extra,))
        assert "dispatch" not in fake_cake.calls

    with pytest.raises(ValueError, match="runtime_max_tokens_per_rank"):
        comm.dispatch(hidden, ids, weights, runtime_max_tokens_per_rank=4)
    with pytest.raises(ValueError, match="enable_rank_mask"):
        comm.dispatch(hidden, ids, weights, active_rank_mask=torch.ones(4))
    with pytest.raises(RuntimeError, match="before dispatch"):
        comm.combine(torch.zeros(6, 8, dtype=torch.bfloat16))

    comm.destroy()
    comm.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        comm.dispatch(hidden, ids, weights)


@pytest.mark.cpu_only
def test_cake_rejects_dispatch_into_the_combine_region(fake_cake) -> None:
    from flashinfer.moe_ep import (
        BootstrapConfig,
        CakeAlltoAllConfig,
        create_communication,
    )

    comm = create_communication(
        BootstrapConfig(world_size=2, rank=0), _params(), CakeAlltoAllConfig()
    )
    comm._state["combine_offset"] = 64
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3], [1, 2]])
    with pytest.raises(ValueError, match="overlap the combine region"):
        comm.dispatch(hidden, ids, torch.ones(2, 2), runtime_max_tokens_per_rank=2)
    assert "dispatch" not in fake_cake.calls
    comm.destroy()


@pytest.mark.cpu_only
def test_cake_instances_sharing_a_workspace_cannot_interleave(fake_cake) -> None:
    from flashinfer.moe_ep import (
        BootstrapConfig,
        CakeAlltoAllConfig,
        create_communication,
    )

    first, second = (
        create_communication(
            BootstrapConfig(world_size=2, rank=0), _params(), CakeAlltoAllConfig()
        )
        for _ in range(2)
    )
    second._state = first._state
    first._state["refcount"] += 1
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3], [1, 2]])
    first.dispatch(hidden, ids, torch.ones(2, 2))
    with pytest.raises(RuntimeError, match="sharing this workspace"):
        second.dispatch(hidden, ids, torch.ones(2, 2))
    with pytest.raises(RuntimeError, match="between dispatch and combine"):
        second.checkpoint_prepare()
    first.combine(torch.zeros(6, 8, dtype=torch.bfloat16))
    second.dispatch(hidden, ids, torch.ones(2, 2))
    # Destroying the owner mid-round releases the workspace for the others.
    second.destroy()
    first.dispatch(hidden, ids, torch.ones(2, 2))


@pytest.mark.cpu_only
def test_cake_checkpoint_needs_an_idle_live_instance(fake_cake) -> None:
    comm = create_communication(
        BootstrapConfig(world_size=2, rank=0), _params(), "cake"
    )
    comm.dispatch(
        torch.ones(2, 8, dtype=torch.bfloat16), torch.tensor([[0, 3], [1, 2]])
    )
    with pytest.raises(RuntimeError, match="between dispatch and combine"):
        comm.checkpoint_prepare()
    comm.combine(torch.zeros(6, 8, dtype=torch.bfloat16))
    comm.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        comm.checkpoint_prepare()
    with pytest.raises(RuntimeError, match="destroyed"):
        comm.checkpoint_restore(None)


@pytest.mark.cpu_only
def test_cake_needs_compute_capability_10_0_or_10_3(monkeypatch) -> None:
    from flashinfer.moe_ep.backends.split.comm.cake import communication as cake

    monkeypatch.setattr(cake, "nvlink_platform_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
    assert not CakeAlltoAll.is_platform_supported()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    assert CakeAlltoAll.is_platform_supported()


_ONE_SIDED_LAYOUT = {
    "NUM_METAINFO_FIELDS": 25,
    "COMBINE_INPUT_SIZE_INDEX": 16,
    "WORKSPACE_SIZE_INDEX": 24,
    "MAX_RANKS": 256,
    "MAX_PAYLOADS": 6,
    "WORKSPACE_ALIGNMENT": 256,
}


class _FakeOneSidedModule:
    """Records the NVLink one-sided ops; dispatch packs payloads from offset 0."""

    def __init__(self) -> None:
        self.calls: dict = {}

    def moe_a2a_get_workspace_layout(self, *args):
        # (ep_size, max_tokens, top_k, dispatch, combine input, EPLB experts),
        # then the sentinel limit, format and hidden size.
        self.calls["layout"] = args[:6]
        self.calls["sentinel_layout"] = args[6:9]
        metainfo = args[-1]
        metainfo.zero_()
        metainfo[_ONE_SIDED_LAYOUT["COMBINE_INPUT_SIZE_INDEX"]] = 1 << 16

    def moe_a2a_dispatch(self, ids, payloads, workspace, metainfo, rt, *args):
        self.calls["dispatch"] = (ids, payloads, rt, args)
        offsets, offset = [], 0
        for payload in payloads:
            offsets.append(offset)
            nbytes = workspace.shape[0] * rt * payload.shape[1] * payload.element_size()
            offset += -(-nbytes // 128) * 128
        return offsets, 1 << 15, -1

    def moe_a2a_sanitize_expert_ids(self, *args):
        self.calls["sanitize"] = args

    def moe_a2a_combine(self, *args):
        self.calls["combine"] = args


@pytest.fixture
def fake_one_sided(monkeypatch):
    """NVLinkOneSidedAlltoAll on a fake kernel module and a host workspace."""
    from types import SimpleNamespace

    import flashinfer.comm.mnnvl as mnnvl
    import flashinfer.utils
    from flashinfer.comm.mapping import Mapping
    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import (
        communication as one_sided,
    )

    module = _FakeOneSidedModule()

    def acquire(self, mapping, comm, metainfo):
        return {
            "key": None,
            "workspace": torch.zeros(self.ep_size, 1 << 16, dtype=torch.uint8),
            "metainfo": metainfo,
            "views": {},
            "refcount": 1,
            "round_owner": None,
        }

    monkeypatch.setattr(
        one_sided, "get_nvlink_one_sided_alltoall_module", lambda: module
    )
    monkeypatch.setattr(
        one_sided, "layout_constants", lambda: SimpleNamespace(**_ONE_SIDED_LAYOUT)
    )
    monkeypatch.setattr(
        one_sided,
        "mnnvl_mapping_and_config",
        lambda bootstrap, comm_backend: (
            Mapping(
                world_size=bootstrap.world_size,
                rank=bootstrap.rank,
                tp_size=bootstrap.world_size,
                moe_ep_size=bootstrap.world_size,
            ),
            None,
        ),
    )
    monkeypatch.setattr(
        NVLinkOneSidedAlltoAll, "is_platform_supported", classmethod(lambda cls: True)
    )
    monkeypatch.setattr(NVLinkOneSidedAlltoAll, "_acquire_workspace", acquire)
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", staticmethod(lambda: None))
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "set_comm_from_config",
        staticmethod(lambda mapping, config=None: None),
    )
    monkeypatch.setattr(
        mnnvl.MnnvlMemory,
        "get_comm",
        staticmethod(lambda mapping: SimpleNamespace(allgather=lambda data: (data,))),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(flashinfer.utils, "device_support_pdl", lambda device: True)
    return SimpleNamespace(module=module)


def _one_sided(params=None, **config):
    return create_communication(
        BootstrapConfig(world_size=2, rank=0),
        _params() if params is None else params,
        NVLinkOneSidedConfig(**config),
    )


@pytest.mark.cpu_only
def test_nvlink_one_sided_sizes_workspace_by_format(fake_one_sided) -> None:
    _one_sided(
        _params(hidden_size=64, dispatch_format=QuantFormat.NVFP4),
        extra_payload_bytes_per_token=16,
        eplb_stats_num_experts=4,
    )
    ep, max_tokens, top_k, dispatch, combine_input, eplb = fake_one_sided.module.calls[
        "layout"
    ]
    assert (ep, max_tokens, top_k, eplb) == (2, 3, 2, 4)
    tokens = ep * max_tokens
    # NVFP4 values and scales, int32 ids, FP32 weights and the extra payload,
    # plus one alignment unit for each payload's own boundary.
    assert dispatch == tokens * (32 + 4 + 2 * 4 * 2 + 16) + 6 * 256
    assert combine_input == tokens * 64 * 2


def _fake_sentinel(monkeypatch, module) -> list:
    """Sentinel-protocol support on the fake one-sided module, for BF16 rows of
    8 values. Returns the limits the sentinel regions were sized for."""
    from types import SimpleNamespace

    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import (
        communication as one_sided,
    )

    extended = []
    layout = module.moe_a2a_get_workspace_layout

    def layout_with_sentinel(*args):
        layout(*args)
        max_tokens, metainfo = args[6], args[-1]
        if max_tokens:
            extended.append(max_tokens)
            metainfo[_ONE_SIDED_LAYOUT["WORKSPACE_SIZE_INDEX"]] += 1 << 12

    module.moe_a2a_get_workspace_layout = layout_with_sentinel
    monkeypatch.setattr(
        one_sided,
        "layout_constants",
        lambda: SimpleNamespace(**_ONE_SIDED_LAYOUT, SENTINEL_FORMAT_BF16=0),
    )
    monkeypatch.setattr(one_sided, "_sentinel_unsupported_reason", lambda *a: None)
    row = one_sided._SentinelRow(16, 0, 1, 64)
    monkeypatch.setattr(one_sided, "_sentinel_row", lambda *a: row)
    return extended


@pytest.mark.cpu_only
def test_cft_probe_failure_is_a_reason(monkeypatch) -> None:
    """The CFT support probe reports failures instead of raising, so that every
    rank reaches the collective agreement."""
    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import cft

    def no_driver_version():
        raise RuntimeError("nvmlSystemGetDriverVersion: Uninitialized")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (10, 0))
    monkeypatch.setattr(cft, "_driver_branch", no_driver_version)
    reason = cft.cft_unsupported_reason(0, fabric_handles=True)
    assert reason is not None and "RuntimeError" in reason
    # POSIX file descriptor workspaces rule CFT out before any probe runs.
    assert "FABRIC" in cft.cft_unsupported_reason(0, fabric_handles=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (9, 0))
    assert "below 10.0" in cft.cft_unsupported_reason(0, fabric_handles=True)


@pytest.mark.cpu_only
def test_nvlink_one_sided_config_constructor_warnings() -> None:
    name = "nvlink_one_sided"
    with pytest.warns(DeprecationWarning, match="positional") as caught:
        config = NVLinkOneSidedConfig(name, 16, timeout_sec=5)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert "backend_name" in str(caught[0].message)
    assert config == NVLinkOneSidedConfig(
        extra_payload_bytes_per_token=16, timeout_sec=5
    )

    with pytest.warns(DeprecationWarning, match="backend_name") as caught:
        config = NVLinkOneSidedConfig(backend_name=name)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert config == NVLinkOneSidedConfig()

    with pytest.warns(DeprecationWarning, match="backend_name"):
        assert NVLinkOneSidedConfig(**dataclasses.asdict(config)) == config


@pytest.mark.cpu_only
def test_nvlink_one_sided_config_constructor_signature() -> None:
    params = inspect.signature(NVLinkOneSidedConfig).parameters
    assert list(params) == [f.name for f in dataclasses.fields(NVLinkOneSidedConfig)]
    assert params["backend_name"].default == "nvlink_one_sided"
    assert params["backend_name"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params["sync_protocol"].kind == inspect.Parameter.KEYWORD_ONLY
    assert (
        params["auto_protocol_token_threshold"].kind == inspect.Parameter.KEYWORD_ONLY
    )
    with pytest.raises(TypeError, match="multiple values"):
        NVLinkOneSidedConfig("nvlink_one_sided", backend_name="nvlink_one_sided")


@pytest.mark.cpu_only
def test_nvlink_one_sided_config_sync_protocol() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert NVLinkOneSidedConfig().sync_protocol == "auto"
        for protocol in ("auto", "fence", "sentinel"):
            config = NVLinkOneSidedConfig(sync_protocol=protocol)
            assert config._effective_sync_protocol() == protocol
            assert dataclasses.replace(config, timeout_sec=5).sync_protocol == protocol
        fence = dataclasses.replace(NVLinkOneSidedConfig(), sync_protocol="fence")
        assert fence == NVLinkOneSidedConfig(sync_protocol="fence")
        assert (
            NVLinkOneSidedConfig(
                auto_protocol_token_threshold=64
            )._effective_auto_protocol_token_threshold()
            == 64
        )
    with pytest.raises(ValueError, match="sync_protocol must be one of"):
        NVLinkOneSidedConfig(sync_protocol="lamport")
    for bad in (0, -1, True, 1.5):
        with pytest.raises(
            ValueError, match="auto_protocol_token_threshold must be a positive integer"
        ):
            NVLinkOneSidedConfig(auto_protocol_token_threshold=bad)
    for protocol in ("fence", "sentinel"):
        with pytest.raises(ValueError, match="cannot be combined with sync_protocol"):
            NVLinkOneSidedConfig(
                sync_protocol=protocol, auto_protocol_token_threshold=64
            )
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="cannot both be set"),
    ):
        NVLinkOneSidedConfig(auto_protocol_token_threshold=64, lamport_max_tokens=64)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("cft", False),
        ("cft_max_tokens_for_dispatch", 128),
        ("cft_max_tokens_for_combine", 128),
        ("lamport", True),
        ("lamport_max_tokens", 8),
    ],
)
def test_nvlink_one_sided_config_deprecated_field_warns(name, value) -> None:
    with pytest.warns(
        DeprecationWarning, match=rf"NVLinkOneSidedConfig\.{name} is deprecated"
    ) as record:
        NVLinkOneSidedConfig(**{name: value})
    assert len(record) == 1
    # Attributed to the code that constructs the config.
    assert record[0].filename == __file__


@pytest.mark.cpu_only
def test_nvlink_one_sided_config_deprecated_fields_select_a_protocol() -> None:
    """lamport=False and cft=True select the fence protocol; the deprecated
    fields that select a protocol or a limit combine with "auto" only."""

    def effective(**fields):
        with pytest.warns(DeprecationWarning):
            return NVLinkOneSidedConfig(**fields)._effective_sync_protocol()

    assert effective(lamport=False) == "fence"
    assert effective(cft=True) == "fence"
    assert effective(lamport=False, cft=True) == "fence"
    assert effective(lamport=True) == "auto"
    assert effective(cft=False) == "auto"
    assert effective(lamport=True, cft=False) == "auto"
    assert effective(lamport_max_tokens=8) == "auto"
    assert effective(cft_max_tokens_for_dispatch=8, sync_protocol="sentinel") == (
        "sentinel"
    )
    assert effective(cft_max_tokens_for_combine=8, sync_protocol="fence") == "fence"
    for fields in (
        {"lamport": True, "sync_protocol": "fence"},
        {"lamport": False, "sync_protocol": "sentinel"},
        {"lamport_max_tokens": 8, "sync_protocol": "sentinel"},
        {"lamport_max_tokens": 8, "sync_protocol": "fence"},
        {"cft": False, "sync_protocol": "fence"},
        {"cft": True, "sync_protocol": "sentinel"},
    ):
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(ValueError, match="cannot be combined with sync_protocol"),
        ):
            NVLinkOneSidedConfig(**fields)
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="lamport=True and cft=True"),
    ):
        NVLinkOneSidedConfig(lamport=True, cft=True)


@pytest.mark.cpu_only
def test_nvlink_one_sided_sentinel_selection(fake_one_sided, monkeypatch) -> None:
    """sentinel_max_tokens under each protocol, and the steps the sentinel
    protocol takes: those within it without EPLB statistics; the fence
    protocol takes the rest."""
    extended = _fake_sentinel(monkeypatch, fake_one_sided.module)

    def limit(capacity, **config):
        params = _params(num_experts=8, top_k=4, max_tokens_per_rank=capacity)
        comm = _one_sided(params, **config)
        assert comm._sentinel_enabled == (comm._sentinel_max_tokens > 0)
        return comm._sentinel_max_tokens

    assert limit(1000) == 256 and limit(3) == 3
    assert limit(1000, sync_protocol="sentinel") == 1000
    assert limit(3, sync_protocol="fence") == 0
    assert extended == [256, 3, 1000]
    assert limit(3, auto_protocol_token_threshold=1) == 1
    assert limit(3, sync_protocol="sentinel") == 3
    assert limit(1000, auto_protocol_token_threshold=300) == 300
    assert limit(3, auto_protocol_token_threshold=300) == 3
    with pytest.warns(DeprecationWarning):
        assert limit(1000, lamport_max_tokens=300) == 300
        assert limit(3, lamport_max_tokens=300) == 3
        assert limit(1000, lamport=True) == 256
        assert limit(3, lamport=False) == 0
        assert limit(3, cft=True) == 0

    comm = _one_sided(_params(num_experts=8, top_k=4), auto_protocol_token_threshold=1)
    hidden = torch.ones(3, 8, dtype=torch.bfloat16)
    weights = torch.ones(3, 4)

    def carries(tokens, eplb_local_stats=None):
        return comm._sentinel_carries(tokens, hidden, None, weights, eplb_local_stats)

    assert carries(1)
    assert not carries(2)  # above the limit: fence
    assert not carries(1, torch.zeros(8, dtype=torch.int32))  # EPLB statistics


@pytest.mark.cpu_only
def test_nvlink_one_sided_without_sentinel_support(
    fake_one_sided, monkeypatch, caplog
) -> None:
    """Without sentinel support every step takes the fence protocol, logged
    as a warning where the sentinel protocol was asked for."""
    import logging

    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import (
        communication as one_sided,
    )

    extended = _fake_sentinel(monkeypatch, fake_one_sided.module)
    monkeypatch.setattr(
        one_sided, "_sentinel_unsupported_reason", lambda *a: "no sentinel kernels"
    )
    for protocol, level in (("auto", logging.INFO), ("sentinel", logging.WARNING)):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=one_sided.__name__):
            comm = _one_sided(sync_protocol=protocol)
        assert comm._sentinel_max_tokens == 0 and not comm._sentinel_enabled
        logged = [
            (r.levelno, "no sentinel kernels" in r.getMessage())
            for r in caplog.records
            if r.name == one_sided.__name__
        ]
        assert logged == [(level, True)], protocol
    assert extended == []


@pytest.mark.cpu_only
def test_nvlink_one_sided_deprecated_properties(fake_one_sided, monkeypatch) -> None:
    _fake_sentinel(monkeypatch, fake_one_sided.module)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    for protocol, limit in (("sentinel", 3), ("fence", 0)):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            comm = _one_sided(sync_protocol=protocol)
        for name, expected in (
            ("sentinel_max_tokens", limit),
            ("sentinel_enabled", limit > 0),
            ("lamport_max_tokens", limit),
            ("lamport_enabled", limit > 0),
        ):
            with pytest.warns(
                DeprecationWarning, match=f"{name} is deprecated"
            ) as caught:
                assert getattr(comm, name) == expected
            assert len(caught) == 1
        comm.destroy()
        with pytest.warns(DeprecationWarning, match="sentinel_enabled"):
            assert comm.sentinel_enabled is False


@pytest.mark.cpu_only
def test_split_layer_step_bound_selects_sentinel(
    fake_one_sided, monkeypatch, isolated_single_rank_gloo
) -> None:
    """MoEEpSplitLayer passes MoEEpTensors.runtime_max_tokens_per_rank to
    dispatch, so a layer step within sentinel_max_tokens takes the sentinel
    protocol; a larger bound, or none (the capacity), does not."""
    _fake_sentinel(monkeypatch, fake_one_sided.module)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)  # host workspace
    layer = _split_layer(NVLinkOneSidedConfig(auto_protocol_token_threshold=1))
    calls = fake_one_sided.module.calls
    for bound, sentinel in ((1, True), (2, False), (None, False)):
        layer(
            MoEEpTensors(
                hidden_states=torch.ones(1, 8, dtype=torch.bfloat16),
                topk_ids=torch.tensor([[0, 3]]),
                topk_weights=torch.ones(1, 2),
                runtime_max_tokens_per_rank=bound,
            )
        )
        _, _, tokens_per_rank, args = calls["dispatch"]
        assert (tokens_per_rank, args[7]) == (bound or 3, sentinel)
    layer.destroy()


@pytest.mark.cpu_only
def test_split_layer_keeps_packed_rows_on_fence() -> None:
    """A split-layer kernel that packs its dispatch rows into other bytes gets
    NVLink one-sided's fence protocol, also when the comm backend is a name;
    the deprecated fields are cleared, so the new config warns no more."""
    from types import SimpleNamespace

    from flashinfer.moe_ep.modes.split_layer import _communication_backend

    packing = SimpleNamespace(packs_dispatch_payload=True)
    plain = SimpleNamespace(packs_dispatch_payload=False)
    fence = NVLinkOneSidedConfig(sync_protocol="fence")
    with pytest.warns(DeprecationWarning):
        deprecated = [
            NVLinkOneSidedConfig(
                lamport=True,
                lamport_max_tokens=8,
                cft=False,
                cft_max_tokens_for_dispatch=64,
                cft_max_tokens_for_combine=64,
                timeout_sec=7,
            ),
            NVLinkOneSidedConfig(lamport_max_tokens=8),
        ]
        deprecated_fence = [
            NVLinkOneSidedConfig(lamport=False),
            NVLinkOneSidedConfig(cft=True),
        ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for config in (
            NVLinkOneSidedConfig(),
            NVLinkOneSidedConfig(auto_protocol_token_threshold=8),
            NVLinkOneSidedConfig(sync_protocol="sentinel", timeout_sec=7),
            *deprecated,
        ):
            fenced = _communication_backend(config, packing)
            assert fenced is not config
            assert fenced == dataclasses.replace(fence, timeout_sec=config.timeout_sec)
            assert _communication_backend(config, plain) is config
        assert _communication_backend("nvlink_one_sided", packing) == fence
        assert _communication_backend("nvlink_one_sided", plain) == "nvlink_one_sided"
        for config in (fence, *deprecated_fence):
            assert _communication_backend(config, packing) is config
        for other in (
            CakeAlltoAllConfig(),
            SimpleNamespace(backend_name="cake"),
            "cake",
        ):
            assert _communication_backend(other, packing) is other


@pytest.mark.cpu_only
def test_nvlink_one_sided_mixed_configs(fake_one_sided, monkeypatch) -> None:
    """Every rank votes its protocol and whether it can run the sentinel
    protocol: ranks that differ in the protocol fail alike, and a rank that
    cannot run the sentinel protocol leaves every rank on the fence protocol.
    Every rank constructs on its own thread; the group's collectives must pair
    up."""
    import threading
    from types import SimpleNamespace

    from flashinfer.comm import mnnvl
    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided import (
        communication as one_sided,
    )

    class Group:
        def __init__(self, size):
            self.barrier = threading.Barrier(size, timeout=30)
            self.slots = [None] * size

        def allgather(self, rank, data):
            self.slots[rank] = data
            self.barrier.wait()
            gathered = list(self.slots)
            self.barrier.wait()
            return gathered

    group: dict = {}
    local = threading.local()

    def get_comm(mapping):
        rank = mapping.rank
        return SimpleNamespace(allgather=lambda data: group["g"].allgather(rank, data))

    monkeypatch.setattr(mnnvl.MnnvlMemory, "get_comm", staticmethod(get_comm))
    _fake_sentinel(monkeypatch, fake_one_sided.module)
    monkeypatch.setattr(
        one_sided,
        "_sentinel_unsupported_reason",
        lambda *a: "simulated" if local.unsupported else None,
    )

    def construct(*configs, unsupported=()):
        group["g"] = Group(len(configs))
        results: list = [None] * len(configs)

        def rank_main(rank):
            local.unsupported = rank in unsupported
            try:
                results[rank] = create_communication(
                    BootstrapConfig(world_size=len(configs), rank=rank),
                    _params(),
                    configs[rank],
                )
            except Exception as exc:  # noqa: BLE001 - checked by the caller
                results[rank] = exc

        threads = [
            threading.Thread(target=rank_main, args=(r,)) for r in range(len(configs))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        return results

    def limits(results):
        assert all(isinstance(r, NVLinkOneSidedAlltoAll) for r in results), results
        return [r._sentinel_max_tokens for r in results]

    def fail(results, name):
        for result in results:
            assert isinstance(result, ValueError), results
            assert f"{name} must be the same on every EP rank" in str(result)

    auto = NVLinkOneSidedConfig(auto_protocol_token_threshold=2)
    fence = NVLinkOneSidedConfig(sync_protocol="fence")
    sentinel = NVLinkOneSidedConfig(sync_protocol="sentinel")
    assert limits(construct(auto, auto)) == [2] * 2
    assert limits(construct(sentinel, sentinel)) == [3] * 2
    assert limits(construct(fence, fence)) == [0] * 2
    fail(construct(fence, auto), "sync_protocol")
    fail(construct(auto, sentinel), "sync_protocol")
    assert limits(construct(auto, auto, unsupported=(0,))) == [0] * 2
    assert limits(construct(sentinel, sentinel, unsupported=(1,))) == [0] * 2

    # Ranks must agree on the explicit setting even if it matches the default.
    fail(
        construct(
            NVLinkOneSidedConfig(),
            NVLinkOneSidedConfig(auto_protocol_token_threshold=256),
        ),
        "auto_protocol_token_threshold",
    )
    fail(
        construct(NVLinkOneSidedConfig(auto_protocol_token_threshold=1), auto),
        "auto_protocol_token_threshold",
    )
    with pytest.warns(DeprecationWarning):
        lamport_limit = NVLinkOneSidedConfig(lamport_max_tokens=1)
        cft_on = NVLinkOneSidedConfig(cft=True)
    assert (
        limits(
            construct(
                NVLinkOneSidedConfig(auto_protocol_token_threshold=1), lamport_limit
            )
        )
        == [1] * 2
    )
    assert limits(construct(cft_on, fence)) == [0] * 2
    fail(construct(cft_on, auto), "sync_protocol")


@pytest.mark.cpu_only
def test_nvlink_one_sided_enable_pdl_override(fake_one_sided) -> None:
    # The fixture reports PDL support; an explicit config value wins.
    assert _one_sided()._enable_pdl
    assert not _one_sided(enable_pdl=False)._enable_pdl


@pytest.mark.cpu_only
def test_nvlink_one_sided_instances_sharing_a_workspace_cannot_interleave(
    fake_one_sided,
) -> None:
    first, second = _one_sided(), _one_sided()
    second._state = first._state
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3], [1, 2]])
    first.dispatch(hidden, ids)
    with pytest.raises(RuntimeError, match="sharing this workspace"):
        second.dispatch(hidden, ids)
    with pytest.raises(RuntimeError, match="twice without an intervening combine"):
        first.dispatch(hidden, ids)
    first._round = None
    first._state["round_owner"] = None
    second.dispatch(hidden, ids)
    with pytest.raises(RuntimeError, match="sharing this workspace"):
        first.dispatch(hidden, ids)


@pytest.mark.cpu_only
def test_nvlink_one_sided_checkpoint_needs_an_idle_live_instance(
    fake_one_sided, monkeypatch
) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    comm = _one_sided()
    comm.dispatch(
        torch.ones(2, 8, dtype=torch.bfloat16), torch.tensor([[0, 3], [1, 2]])
    )
    with pytest.raises(RuntimeError, match="between dispatch and combine"):
        comm.checkpoint_prepare()
    comm._round = None
    comm.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        comm.checkpoint_prepare()
    with pytest.raises(RuntimeError, match="destroyed"):
        comm.checkpoint_restore(None)


@pytest.mark.cpu_only
def test_nvlink_one_sided_payload_plumbing(fake_one_sided) -> None:
    calls = fake_one_sided.module.calls
    comm = _one_sided(_params(num_experts=8, top_k=4), timeout_sec=60)
    hidden = torch.ones(2, 8, dtype=torch.bfloat16)
    scale = torch.ones(2, 16, dtype=torch.uint8)
    ids = torch.tensor([[0, 3, 5, 7], [1, 2, 4, 6]])
    weights = torch.ones(2, 4)
    result = comm.dispatch(
        hidden, ids, weights, hidden_states_scale=scale, runtime_max_tokens_per_rank=2
    )

    sent_ids, payloads, rt, args = calls["dispatch"]
    assert sent_ids.dtype == torch.int32 and rt == 2
    assert [p.dtype for p in payloads] == [
        torch.bfloat16,
        torch.uint8,
        torch.int32,
        torch.float32,
    ]
    rank, ep, top_k, num_experts, eplb, id_index, invalid, use_sentinel = args[:8]
    assert (rank, ep, top_k, num_experts, eplb) == (0, 2, 4, 8, None)
    # A fence step leaves the padding rows' expert ids to the sanitize op.
    assert id_index == -1 and invalid == -1
    assert use_sentinel is False
    assert args[-2] == 60
    assert calls["sanitize"][0].shape == (2, 2, 4)
    assert result.tokens_per_rank == 2
    assert result.hidden_states.shape == (4, 8)
    assert result.hidden_states_scale.shape == (4, 16)
    assert result.topk_ids.shape == (4, 4)
    assert result.topk_weights.dtype == torch.float32
    assert result.extra_payloads == ()

    buffer = comm.get_combine_input_buffer(torch.bfloat16)
    assert buffer.shape == (4, 8)
    assert comm.combine_reads_only_local_expert_rows
    out = comm.combine(buffer)
    assert out.shape == (2, 8)
    payload, local_num_tokens = calls["combine"][:2]
    assert payload.shape == (2, 2, 8) and local_num_tokens == 2
    assert calls["combine"][13] is out and calls["combine"][-1] is False

    # A full-capacity step.
    comm.dispatch(hidden, ids, weights)
    assert calls["dispatch"][2] == 3 and calls["dispatch"][3][5] == -1
    assert calls["sanitize"][0].shape == (2, 3, 4)
    output = torch.empty(2, 8, dtype=torch.bfloat16)
    assert (
        comm.combine(torch.zeros(6, 8, dtype=torch.bfloat16), output=output) is output
    )

    # Extra payloads need the fence protocol for every step: "auto" and
    # "sentinel" instances reject them.
    extra = (torch.ones(2, 3, dtype=torch.int32), torch.ones(2, 16, dtype=torch.uint8))
    for protocol in ("auto", "sentinel"):
        other = _one_sided(_params(num_experts=8, top_k=4), sync_protocol=protocol)
        with pytest.raises(ValueError, match='sync_protocol="fence"'):
            other.dispatch(hidden, ids, weights, extra_payloads=extra)
        assert other._round is None
    # On a fence instance they travel after the routing and come back in their
    # order.
    comm = _one_sided(_params(num_experts=8, top_k=4), sync_protocol="fence")
    result = comm.dispatch(hidden, ids, weights, extra_payloads=extra)
    payloads = calls["dispatch"][1]
    assert payloads[3:] == list(extra)
    assert [(p.dtype, p.shape) for p in result.extra_payloads] == [
        (torch.int32, (6, 3)),
        (torch.uint8, (6, 16)),
    ]
    assert result.topk_weights.shape == (6, 4)
    comm.combine(torch.zeros(6, 8, dtype=torch.bfloat16))

    # Invalid extra payloads are rejected before dispatch starts.
    calls.pop("dispatch")
    for bad_extra, match in (
        (torch.ones(2, dtype=torch.int32), "2-D"),
        (torch.ones(1, 3, dtype=torch.int32), "2 rows"),
        (torch.ones(2, 6, dtype=torch.int32)[:, ::2], "contiguous"),
        (torch.ones(2, 3, dtype=torch.int32, device="meta"), "cpu"),
    ):
        with pytest.raises(ValueError, match=match):
            comm.dispatch(hidden, ids, weights, extra_payloads=(bad_extra,))
        assert "dispatch" not in calls

    with pytest.raises(ValueError, match="runtime_max_tokens_per_rank"):
        comm.dispatch(hidden, ids, weights, runtime_max_tokens_per_rank=4)
    with pytest.raises(RuntimeError, match="before dispatch"):
        comm.combine(buffer)


@pytest.mark.cpu_only
def test_nvlink_one_sided_rank_mask(fake_one_sided) -> None:
    comm = _one_sided(enable_rank_mask=True)
    mask = comm.active_rank_mask([0, 1, 255 % comm.ep_size])
    assert mask.dtype == torch.uint64 and mask.tolist() == [3, 0, 0, 0]
    with pytest.raises(ValueError, match="out of range"):
        comm.active_rank_mask([2])
    with pytest.raises(ValueError, match="enable_rank_mask"):
        _one_sided().dispatch(
            torch.ones(2, 8, dtype=torch.bfloat16),
            torch.tensor([[0, 3], [1, 2]]),
            active_rank_mask=mask,
        )


@pytest.mark.cpu_only
def test_nvlink_one_sided_validates_config(fake_one_sided) -> None:
    with pytest.raises(ValueError, match="timeout_sec"):
        _one_sided(timeout_sec=0)
    with pytest.raises(ValueError, match="top_k"):
        _one_sided(_params(num_experts=8, top_k=5))
    with pytest.raises(ValueError, match="eplb_stats_num_experts"):
        _one_sided(eplb_stats_num_experts=5)


@pytest.mark.cpu_only
def test_nvlink_two_sided_marks_padding_rows_invalid(monkeypatch) -> None:
    import flashinfer.comm.mnnvl as mnnvl
    from flashinfer.comm.mapping import Mapping
    from flashinfer.moe_ep.backends.split.comm.nvlink_two_sided import (
        communication as two_sided,
    )
    from flashinfer.moe_ep.backends.split.comm.nvlink_two_sided import (
        kernels as two_sided_ops,
    )

    calls: dict = {"comm": []}

    def prepare(*args):
        calls["prepare"] = args
        recv_ids = torch.tensor([[1, 3], [4, 4], [4, 4]], dtype=torch.int32)
        indices = [torch.zeros(1, dtype=torch.int32) for _ in range(5)]
        return (recv_ids, torch.ones(3, 2), *indices, None)

    def alltoallv(x, send_cumsum, send_indices, output, *args):
        calls["comm"].append((x, output, args))
        output.fill_(1.0)

    monkeypatch.setattr(two_sided_ops, "prepare", prepare)
    monkeypatch.setattr(two_sided_ops, "alltoallv", alltoallv)
    monkeypatch.setattr(mnnvl.MnnvlMemory, "initialize", staticmethod(lambda: None))
    monkeypatch.setattr(
        NVLinkTwoSidedAlltoAll,
        "_acquire_workspaces",
        lambda self, mapping: {
            "workspace": "workspace",
            "prepare_workspace": "prepare_workspace",
        },
    )
    monkeypatch.setattr(
        two_sided,
        "mnnvl_mapping_and_config",
        lambda bootstrap, comm_backend: (Mapping(), None),
    )
    monkeypatch.setattr(
        NVLinkTwoSidedAlltoAll,
        "is_platform_supported",
        classmethod(lambda cls: True),
    )

    comm = create_communication(
        BootstrapConfig(world_size=1, rank=0), _params(), "nvlink_two_sided"
    )
    result = comm.dispatch(
        torch.ones(1, 8), torch.tensor([[1, 3]]), torch.ones(1, 2, dtype=torch.bfloat16)
    )
    prepare_args = calls["prepare"]
    assert prepare_args[0].dtype == torch.int32
    assert prepare_args[1].dtype == torch.float32
    assert prepare_args[3] == "prepare_workspace"
    assert result.topk_ids.tolist() == [[1, 3], [-1, -1], [-1, -1]]
    # Hidden states arrive in ep_size * tokens_per_rank rows.
    _, recv_hidden, args = calls["comm"][-1]
    assert recv_hidden.shape == (3, 8) and args[2] == "workspace"

    assert result.extra_payloads == ()

    out = torch.empty(1, 8)
    assert comm.combine(torch.ones(3, 8), output=out) is out
    # One row per top-k slot of the single local token, summed over the slots.
    _, per_slot, _ = calls["comm"][-1]
    assert per_slot.shape == (2, 8)
    torch.testing.assert_close(out, torch.full((1, 8), 2.0))

    # A rank without local tokens still runs the return collective.
    for expert_output, out in (
        (torch.ones(3, 8), None),
        (torch.ones(1, 3, 8), torch.empty(0, 8)),
    ):
        comm.dispatch(torch.ones(0, 8), torch.ones(0, 2, dtype=torch.int32))
        num_calls = len(calls["comm"])
        combined = comm.combine(expert_output, output=out)
        assert len(calls["comm"]) == num_calls + 1 and combined.shape == (0, 8)
        assert out is None or combined is out

    extra = torch.ones(1, 4, dtype=torch.int32)
    result = comm.dispatch(
        torch.ones(1, 8), torch.tensor([[1, 3]]), extra_payloads=(extra,)
    )
    sent, (recv_extra,) = calls["comm"][-1][0], result.extra_payloads
    assert sent is extra and recv_extra.dtype == torch.int32
    assert recv_extra.shape == (3, 4)
    comm.combine(torch.ones(3, 8))

    # Zero-token ranks with a valid extra row width still run cleanly.
    zero_extra = torch.empty(0, 4, dtype=torch.int32)
    result = comm.dispatch(
        torch.ones(0, 8),
        torch.ones(0, 2, dtype=torch.int32),
        extra_payloads=(zero_extra,),
    )
    assert result.extra_payloads[0].shape == (3, 4)
    assert result.extra_payloads[0].dtype == torch.int32
    comm.combine(torch.ones(3, 8))

    # Invalid extra payloads fail before prepare() runs any collective.
    calls.pop("prepare")
    unaligned = torch.ones(1, 5, dtype=torch.int32).as_strided((1, 4), (4, 1), 1)
    for bad_extra, match in (
        (torch.ones(1, dtype=torch.int32), "2-D"),
        (torch.ones(2, 4, dtype=torch.int32), "1 rows"),
        (torch.ones(1, 8, dtype=torch.int32)[:, ::2], "contiguous"),
        (torch.ones(1, 4, dtype=torch.int32, device="meta"), "cpu"),
        (torch.ones(1, 0, dtype=torch.int32), "positive multiple of 16"),
        (torch.ones(1, 3, dtype=torch.int32), "positive multiple of 16"),
        (torch.ones(1, 240 * 1024 + 16, dtype=torch.uint8), "at most"),
        (torch.ones(1, 1, dtype=torch.complex128), "divide 8"),
        (unaligned, "16-byte aligned"),
    ):
        with pytest.raises(ValueError, match=match):
            comm.dispatch(
                torch.ones(1, 8), torch.tensor([[1, 3]]), extra_payloads=(bad_extra,)
            )
        assert "prepare" not in calls

    comm.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        comm.dispatch(torch.ones(1, 8), torch.tensor([[1, 3]]))

    with pytest.raises(ValueError, match="divisible by 4"):
        create_communication(
            BootstrapConfig(world_size=1, rank=0),
            _params(num_experts=6),
            "nvlink_two_sided",
        )
