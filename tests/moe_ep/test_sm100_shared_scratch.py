"""Fixed Blackwell MegaMoE scratch group admission and replay."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer import moe_ep
from flashinfer.moe_ep.backends.mega.kernel.sm100 import shared_scratch
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.core.kernel.workspace_pool import release_workspace
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from tests.moe_ep.test_sm100_auto_multirank import blackwell_bootstrap, config  # noqa: F401


BOOTSTRAP = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)


def _plan(capacity, *, scalar=None, variant="inference", knobs=None, **options):
    backend = create_mega_kernel(
        config("nvfp4", variant, knobs=knobs, fc1_alpha=scalar, **options)
    )
    return backend, moe_ep.FleetParams(8, capacity, 512)


@pytest.fixture
def mock_blackwell_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(shared_scratch, "_resolve_local_device", lambda _: 0)


def test_shared_scratch_pool_preserves_scalar_bindings(
    monkeypatch, mock_blackwell_device
):
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    allocated = []

    class Workspace:
        @classmethod
        def _prepare_shared_scratch_group(cls, configs, _):
            allocated.append(configs)
            return (None,) * len(configs)

        def __init__(self, config, **_):
            self.config = config

    monkeypatch.setattr(shared_scratch, "Sm100BlockScaledSymmBuffer", Workspace)
    cls = type(_plan(64)[0])
    monkeypatch.setattr(cls, "_prepare_workspace_outputs", lambda *_: None)
    bound = torch.ones((8,), dtype=torch.float32)
    fixed = [_plan(64, scalar=bound), _plan(256), _plan(1024)]
    first = shared_scratch.acquire_shared_scratch_group(
        fixed[0][0], BOOTSTRAP, lambda: tuple(fixed)
    )
    same = shared_scratch.acquire_shared_scratch_group(
        fixed[0][0], BOOTSTRAP, lambda: tuple(fixed)
    )
    fixed[0] = _plan(64, scalar=bound.clone())
    different = shared_scratch.acquire_shared_scratch_group(
        fixed[0][0], BOOTSTRAP, lambda: tuple(fixed)
    )
    try:
        assert first is same and first is not different
        assert len(allocated) == 2
    finally:
        for group in (first, same, different):
            for _ in group:
                release_workspace(group)


def test_shared_scratch_releases_members_after_output_binding_error(
    monkeypatch, mock_blackwell_device
):
    built = []
    freed = []

    class Workspace:
        @classmethod
        def _prepare_shared_scratch_group(cls, configs, _):
            return (None,) * len(configs)

        def __init__(self, config, **_):
            self.config = config
            built.append(config.max_tokens_per_rank)

        def destroy(self):
            freed.append(self.config.max_tokens_per_rank)

    def bind(_, workspace, group):
        if workspace.config.max_tokens_per_rank == 256:
            raise RuntimeError("injected scalar binding failure")

    monkeypatch.setattr(shared_scratch, "Sm100BlockScaledSymmBuffer", Workspace)
    plans = (_plan(64), _plan(256), _plan(1024))
    monkeypatch.setattr(type(plans[0][0]), "_prepare_workspace_outputs", bind)
    with pytest.raises(RuntimeError, match="injected scalar binding"):
        shared_scratch.acquire_shared_scratch_group(
            plans[0][0], BOOTSTRAP, lambda: plans
        )
    assert built == [64, 256] and freed == [256, 64]


@pytest.mark.parametrize(
    "options,message",
    [
        ({"knobs": "auto"}, "select fixed knobs"),
        (
            {
                "knobs": {"reduce_topk_in_kernel": True},
                "enable_in_kernel_fc2_reduce": True,
            },
            "requires default separate finalization",
        ),
    ],
)
def test_shared_scratch_rejects_nonfixed_or_unqualified_plans(
    mock_blackwell_device, options, message
):
    plans = (_plan(64), _plan(256, **options))
    with pytest.raises(MoEEpConfigError, match=message):
        shared_scratch.acquire_shared_scratch_group(
            plans[0][0], BOOTSTRAP, lambda: plans
        )


def test_shared_scratch_waits_before_freeing_raw_roots(monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import comm
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.block_scaled import (
        BlockScaledSymmBuffer,
    )

    allocated, events = [], []

    def allocate(nbytes):
        root = object()
        allocated.append(root)
        return root

    def fail_view(*_):
        raise RuntimeError("injected DLPack binding failure")

    monkeypatch.setattr(comm, "sym_empty_bytes", allocate)
    monkeypatch.setattr(comm, "zero_sym_view", fail_view)
    monkeypatch.setattr(comm, "free_sym_root", lambda root: events.append(root))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("wait"))
    backend, fleet = _plan(64)
    backend.bind_ep_bootstrap(BOOTSTRAP)
    workspace = object.__new__(BlockScaledSymmBuffer)
    workspace.config = backend._workspace_config(fleet)
    workspace.sf_cols = 32
    workspace._process_group = None
    workspace.kernel = SimpleNamespace(
        _device_workspace=SimpleNamespace(total_bytes=lambda _: 1)
    )
    with pytest.raises(RuntimeError, match="injected DLPack"):
        workspace._allocate_session_symmetric(grouped=True)
    assert len(allocated) == 4 and events == ["wait", *reversed(allocated)]


def _check_group_replay(kind, variants, bootstrap, monkeypatch):
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    rank, world = bootstrap.rank, bootstrap.world_size
    total_experts = 8 * world
    capacities = (64, 128, 256)
    generator = torch.Generator(device="cuda").manual_seed(2460 + rank)

    def randn(*shape):
        return torch.randn(
            shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )

    weights = moe_ep.MoEWeightPack(w13=randn(8, 512, 512), w2=randn(8, 512, 256))

    def layer():
        return moe_ep.MoEEpMegaLayer(
            bootstrap,
            moe_ep.FleetParams(total_experts, capacities[-1], 512),
            weights,
            moe_ep.MegaConfig(megakernel=config(kind, "inference", knobs=None)),
        )

    profiles = [
        dict(max_tokens_per_rank=capacity, kernel_variant=variant)
        for capacity, variant in zip(capacities, variants, strict=True)
    ]
    graphs = []
    sequence_graph = None
    reference = layer()
    grouped = layer()
    try:
        if world > 1 and kind == "mxfp8_e4m3":
            with pytest.raises(ValueError, match="EP ranks disagree on shared scratch"):
                grouped.create_workspace_group(
                    profiles[::-1] if rank == 1 else profiles
                )
            with pytest.raises(
                RuntimeError, match="max_tokens_per_rank must be positive"
            ):
                grouped.create_workspace_group(
                    [dict(profiles[0], max_tokens_per_rank=0), *profiles[1:]]
                    if rank == 1
                    else profiles
                )
            assert not grouped._workspaces
        baseline = [reference.create_workspace(**profile) for profile in profiles]
        members = grouped.create_workspace_group(profiles)
        scratch = [grouped._resolve_workspace(member)[1] for member in members]
        assert (
            tuple(workspace.config.kernel_variant for workspace in scratch) == variants
        )
        for name in (
            "local_workspace",
            "shared_workspace",
            "x",
            "x_sf",
            "output_activation",
        ):
            assert (
                len({getattr(workspace, name).data_ptr() for workspace in scratch}) == 3
            )
        assert len({workspace.tmp_workspace.data_ptr() for workspace in scratch}) == 1
        largest = max(scratch, key=lambda workspace: workspace.tmp_workspace.numel())
        assert (
            largest.tmp_workspace.untyped_storage().nbytes()
            == largest.tmp_workspace.numel()
        )

        tensors = []
        for rows, ordinary, member in zip(
            (32, 72, 144), baseline, members, strict=True
        ):
            ids = (
                (torch.arange(rows * 3, device="cuda") % total_experts)
                .view(rows, 3)
                .int()
            )
            scores = torch.full_like(ids, 1 / 3, dtype=torch.float32)
            inputs = moe_ep.MoEEpTensors(randn(rows, 512), ids, scores)
            tensors.append(inputs)
            reference.warmup(inputs, workspace=ordinary)
            grouped.warmup(inputs, workspace=member)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = grouped.forward(inputs, workspace=member)
            graphs.append((graph, output))

        order = (2, 0, 1, 2, 0)
        sequence_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(sequence_graph):
            sequence = [
                grouped.forward(tensors[i], workspace=members[i]) for i in order
            ]
        for update in (False, True):
            if update:
                for inputs in tensors:
                    inputs.hidden_states.mul_(0.75)
                    inputs.topk_ids[:] = (inputs.topk_ids + 1) % total_experts
                    if rank == 0:
                        inputs.topk_ids.fill_(-1)
            expected = [
                reference.forward(inputs, workspace=ordinary)
                for ordinary, inputs in zip(baseline, tensors, strict=True)
            ]
            largest.tmp_workspace.fill_(0xA5)
            sequence_graph.replay()
            for index, output in zip(order, sequence, strict=True):
                torch.testing.assert_close(output, expected[index], rtol=0, atol=0)
            for graph, _ in graphs:
                graph.replay()
            for (_, output), value in zip(graphs, expected, strict=True):
                torch.testing.assert_close(output, value, rtol=0, atol=0)

        # Retire every capture that references the middle handle before destroying it.
        sequence_graph.reset()
        sequence_graph = None
        graphs[1][0].reset()
        del graphs[1]
        torch.cuda.synchronize()
        members[1].destroy()
        graphs[0][0].replay()
        expected = reference.forward(tensors[0], workspace=baseline[0])
        torch.testing.assert_close(graphs[0][1], expected, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        if sequence_graph is not None:
            sequence_graph.reset()
        for captured, _ in graphs:
            captured.reset()
        graphs.clear()
        grouped.destroy()
        reference.destroy()


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4_mxfp8"])
def test_inference_scratch_group_replay(kind, blackwell_bootstrap, monkeypatch):  # noqa: F811
    _check_group_replay(kind, ("inference",) * 3, blackwell_bootstrap, monkeypatch)


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize(
    "kind,variants",
    [
        ("nvfp4", ("genphase", "inference", "inference")),
        ("mxfp4_mxfp8", ("genphase", "genphase", "inference")),
        ("mxfp8_e4m3", ("genphase", "inference", "inference")),
    ],
)
def test_genphase_scratch_group_replay(
    kind,
    variants,
    blackwell_bootstrap,  # noqa: F811
    monkeypatch,
):
    _check_group_replay(kind, variants, blackwell_bootstrap, monkeypatch)
