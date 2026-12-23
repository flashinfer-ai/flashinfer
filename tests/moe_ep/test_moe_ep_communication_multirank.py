"""Multi-GPU dispatch/combine correctness of the MoEEpCommunication backends.

Launched via torchrun (both two- and four-rank cases are scheduled):
    torchrun --nproc_per_node=2 -m pytest tests/moe_ep/test_moe_ep_communication_multirank.py -v
    torchrun --nproc_per_node=4 -m pytest tests/moe_ep/test_moe_ep_communication_multirank.py -v
or via an MPI launcher, including across nodes:
    mpirun -np 8 pytest tests/moe_ep/test_moe_ep_communication_multirank.py -v

Each rank applies a synthetic expert computation to the rows it receives: a
token routed to expert ``e`` with weight ``w`` contributes ``w * (e + 1) * x``.
After combine every token must equal ``sum_k w_k * (e_k + 1) * x`` computed
locally, which checks routing, payload transport, invalid-row handling and the
cross-rank reduction together.
"""

from __future__ import annotations

import dataclasses
import os
from datetime import timedelta

import pytest

from ._mpi_launch import adopt_mpi_launch, init_mpi_or_torchrun_process_group

_PG_TIMEOUT = timedelta(minutes=60)
_BACKENDS = ["nvlink_one_sided", "cake", "nvlink_two_sided"]
# At import, so that collection's multi-rank checks see WORLD_SIZE.
adopt_mpi_launch()


@pytest.fixture(
    autouse=True,
    params=[
        pytest.param(
            2,
            marks=pytest.mark.gpu_resources(
                count=2, launcher="torchrun", ranks=2, nodes=(1, 2)
            ),
            id="ep2",
        ),
        pytest.param(
            4,
            marks=pytest.mark.gpu_resources(
                count=4, launcher="torchrun", ranks=4, nodes=(1, 4)
            ),
            id="ep4",
        ),
    ],
)
def _rank_count(request):
    # Keep larger direct launches on the existing EP4 matrix, without running
    # its new EP2 copy again on those same ranks.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if request.param == 2 and world_size != 2:
        pytest.skip("EP2 case requires exactly two ranks")


def _init_dist():
    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        init_mpi_or_torchrun_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
            timeout=_PG_TIMEOUT,
        )
    return dist.get_rank(), dist.get_world_size()


def _backend_config(backend, **options):
    from flashinfer.moe_ep import (
        CakeAlltoAllConfig,
        NVLinkOneSidedConfig,
        NVLinkTwoSidedConfig,
        available_communication_backends,
    )

    if backend not in available_communication_backends():
        pytest.skip(f"{backend} is not available on this machine")
    return {
        "nvlink_one_sided": NVLinkOneSidedConfig,
        "cake": CakeAlltoAllConfig,
        "nvlink_two_sided": NVLinkTwoSidedConfig,
    }[backend](**options)


def _random_routing(num_tokens, num_experts, top_k, generator):
    import torch

    scores = torch.rand(num_tokens, num_experts, generator=generator)
    topk_ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(torch.rand(num_tokens, top_k, generator=generator), -1)
    return topk_ids.cuda(), topk_weights.cuda()


def _identity_round_trip_reference(x, topk_ids, world_size, experts_per_rank):
    """Split-layer output with the identity kernel: combine sums one unchanged
    copy of each token per distinct rank its experts live on."""
    import torch

    target_ranks = topk_ids.long() // experts_per_rank
    num_target_ranks = torch.stack(
        [(target_ranks == r).any(-1) for r in range(world_size)], -1
    ).sum(-1, keepdim=True)
    return x.float() * num_target_ranks.float()


@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize(
    "backend,empty_rank",
    [pytest.param(backend, False, id=backend) for backend in _BACKENDS]
    + [pytest.param("nvlink_two_sided", True, id="nvlink_two_sided-empty-rank")],
)
def test_dispatch_combine_matches_local_reference(backend, top_k, empty_rank):
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import BootstrapConfig, MoEEpCommParams, create_communication

    rank, world_size = _init_dist()
    config = _backend_config(backend)
    num_experts = 4 * world_size
    hidden = 2048
    max_tokens_per_rank = 32

    generator = torch.Generator().manual_seed(1234 + rank)
    if empty_rank:
        num_tokens = 0 if rank == 0 else max_tokens_per_rank
    else:
        num_tokens = int(
            torch.randint(1, max_tokens_per_rank + 1, (1,), generator=generator)
        )
    step_max = torch.tensor([num_tokens], device="cuda")
    dist.all_reduce(step_max, op=dist.ReduceOp.MAX)

    x = torch.randn(num_tokens, hidden, generator=generator).to("cuda", torch.bfloat16)
    topk_ids, topk_weights = _random_routing(num_tokens, num_experts, top_k, generator)
    if empty_rank:
        # Experts 0..3 live on rank 0: it must serve peers despite its empty batch.
        topk_ids = (
            torch.arange(top_k, device="cuda", dtype=torch.int32)
            .expand(num_tokens, -1)
            .contiguous()
        )

    comm = create_communication(
        BootstrapConfig(world_size=world_size, rank=rank),
        MoEEpCommParams(
            num_experts=num_experts,
            top_k=top_k,
            max_tokens_per_rank=max_tokens_per_rank,
            hidden_size=hidden,
        ),
        config,
    )
    try:
        for _ in range(2):  # the second round reuses the workspace
            received = comm.dispatch(
                x, topk_ids, topk_weights, runtime_max_tokens_per_rank=int(step_max)
            )
            rows = comm.ep_size * received.tokens_per_rank
            assert received.hidden_states.shape == (rows, hidden)
            assert received.topk_ids.shape == (rows, top_k)

            first_local = rank * comm.num_local_experts
            ids = received.topk_ids.long()
            is_local = (ids >= first_local) & (
                ids < first_local + comm.num_local_experts
            )
            row_scale = torch.where(
                is_local,
                received.topk_weights.float() * (ids + 1).float(),
                torch.zeros((), device="cuda"),
            ).sum(-1, keepdim=True)
            expert_output = torch.where(
                is_local.any(-1, keepdim=True),
                received.hidden_states.float() * row_scale,
                torch.zeros((), device="cuda"),
            ).to(torch.bfloat16)

            out = comm.combine(expert_output)
            assert out.shape == (num_tokens, hidden)

            reference = x.float() * (topk_weights * (topk_ids.long() + 1).float()).sum(
                -1, keepdim=True
            )
            torch.testing.assert_close(out.float(), reference, rtol=2e-2, atol=5e-2)
    finally:
        dist.barrier()
        comm.destroy()


def test_dispatch_views_outlive_communication():
    """Retained dispatch views keep their descriptor and allocation alive."""
    import gc
    import weakref

    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import BootstrapConfig, MoEEpCommParams, create_communication

    rank, world_size = _init_dist()
    config = _backend_config("nvlink_one_sided")
    params = MoEEpCommParams(
        num_experts=4 * world_size, top_k=2, max_tokens_per_rank=8, hidden_size=1024
    )
    generator = torch.Generator().manual_seed(17 + rank)
    x = torch.randn(8, 1024, generator=generator).to("cuda", torch.bfloat16)
    ids, weights = _random_routing(8, params.num_experts, 2, generator)
    for _ in range(3):
        comm = create_communication(
            BootstrapConfig(world_size=world_size, rank=rank), params, config
        )
        allocation = weakref.ref(comm._state["mnnvl_mem"])
        try:
            received = comm.dispatch(x, ids, weights, runtime_max_tokens_per_rank=8)
            comm.combine(torch.zeros_like(received.hidden_states))
            expected_ids = received.topk_ids.clone()
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            comm.destroy()
        del comm
        gc.collect()
        assert allocation() is not None
        torch.testing.assert_close(received.topk_ids, expected_ids)
        torch.cuda.synchronize()
        cycle = [received]
        cycle.append(cycle)
        del received, cycle
        gc.collect()
        assert allocation() is None
        dist.barrier()


def test_split_layer_identity_round_trip_over_nvlink_one_sided():
    """MoEEpSplitLayer drives a communication backend end to end.

    The identity kernel returns received rows unchanged and combine sums them
    over ranks, so each token comes back multiplied by the number of distinct
    ranks its experts live on.
    """
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        EpAlgorithm,
        EpLayout,
        FleetParams,
        IdentityConfig,
        MoEEpLayer,
        MoEEpTensors,
        SplitConfig,
        dummy_moe_weights,
    )

    rank, world_size = _init_dist()
    config = _backend_config("nvlink_one_sided")
    num_experts = 4 * world_size
    hidden = 1024
    generator = torch.Generator().manual_seed(99 + rank)
    x = torch.randn(16, hidden, generator=generator).to("cuda", torch.bfloat16)
    topk_ids, topk_weights = _random_routing(16, num_experts, 2, generator)

    layer = MoEEpLayer(
        BootstrapConfig(world_size=world_size, rank=rank),
        FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=16,
            token_hidden_size=hidden,
            algorithm=EpAlgorithm.LOW_LATENCY,
            layout=EpLayout.RANK_MAJOR,
        ),
        dummy_moe_weights(num_local_experts=4, hidden=hidden),
        backend=SplitConfig(comm=config, kernel=IdentityConfig()),
    )
    try:
        out = layer(
            MoEEpTensors(
                hidden_states=x,
                topk_ids=topk_ids.long(),
                topk_weights=topk_weights,
            )
        )
        torch.testing.assert_close(
            out.float(), _identity_round_trip_reference(x, topk_ids, world_size, 4)
        )
    finally:
        dist.barrier()
        layer.destroy()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_split_layer_cuda_graph_replays_new_inputs(backend):
    """A captured MoEEpSplitLayer forward serves inputs rewritten in place."""
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        EpAlgorithm,
        EpLayout,
        FleetParams,
        IdentityConfig,
        MoEEpLayer,
        MoEEpTensors,
        SplitConfig,
        dummy_moe_weights,
    )

    rank, world_size = _init_dist()
    config = _backend_config(backend)
    num_tokens, hidden, top_k = 16, 1024, 2
    num_experts = 4 * world_size
    generator = torch.Generator().manual_seed(7 + rank)
    t = MoEEpTensors(
        hidden_states=torch.empty(
            num_tokens, hidden, dtype=torch.bfloat16, device="cuda"
        ),
        topk_ids=torch.empty(num_tokens, top_k, dtype=torch.int64, device="cuda"),
        topk_weights=torch.empty(num_tokens, top_k, dtype=torch.float32, device="cuda"),
    )

    def load_next_step():
        topk_ids, topk_weights = _random_routing(
            num_tokens, num_experts, top_k, generator
        )
        t.hidden_states.copy_(torch.randn(num_tokens, hidden, generator=generator))
        t.topk_ids.copy_(topk_ids)
        t.topk_weights.copy_(topk_weights)

    layer = MoEEpLayer(
        BootstrapConfig(world_size=world_size, rank=rank),
        FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=num_tokens,
            token_hidden_size=hidden,
            algorithm=EpAlgorithm.LOW_LATENCY,
            layout=EpLayout.RANK_MAJOR,
        ),
        dummy_moe_weights(num_local_experts=4, hidden=hidden),
        backend=SplitConfig(comm=config, kernel=IdentityConfig()),
    )
    try:
        load_next_step()
        state = layer.create_graph_state(t)
        layer.forward(t, graph_state=state)  # eager warmup
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layer.forward(t, graph_state=state)
        with pytest.raises(ValueError, match="runtime_max_tokens_per_rank"):
            layer.forward(
                dataclasses.replace(t, runtime_max_tokens_per_rank=num_tokens),
                graph_state=state,
            )
        for _ in range(3):
            load_next_step()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out.float(),
                _identity_round_trip_reference(
                    t.hidden_states, t.topk_ids, world_size, 4
                ),
            )
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        layer.destroy()


def _split_candidate(quant_pair, prims_ts):
    from flashinfer.fused_moe.api import (
        CuteDslConfig,
        PrimsTsConfig,
        QuantFormat,
        TrtllmFp4Config,
        TrtllmFp8BlockConfig,
    )

    weight = QuantFormat[quant_pair[0]]
    if prims_ts:
        return PrimsTsConfig()
    if weight is QuantFormat.NVFP4:
        return TrtllmFp4Config()
    if weight is QuantFormat.DeepSeekFp8:
        return TrtllmFp8BlockConfig()
    return CuteDslConfig()


def _skip_unless_prims_runner_admits(quant_pair, *, rank, world_size, num_experts):
    """Skip together when the exact Prims-TS runner rejects this test config."""
    import torch
    import torch.distributed as dist

    outcome = ("ok", None)
    try:
        from flashinfer.fused_moe.layer import _BACKEND_RUNNERS
        from flashinfer.prims_ts.utils import is_prims_ts_arch_available

        moe_config = _split_moe_config(
            quant_pair,
            rank=rank,
            world_size=world_size,
            num_experts=num_experts,
            prims_ts=True,
        )
        (candidate,) = moe_config.backend
        runner = _BACKEND_RUNNERS[type(candidate)](
            moe_config, device=torch.device("cuda", torch.cuda.current_device())
        )
        capability = torch.cuda.get_device_capability()
        try:
            runner.check_support()
        except NotImplementedError as exc:
            outcome = ("skip", str(exc))
        except RuntimeError as exc:
            # PrimsTsRunner reports an unavailable SM107 compiler target as a
            # RuntimeError. Preserve that prerequisite skip; surface other
            # runtime errors as failures.
            if capability == (10, 7) and not is_prims_ts_arch_available(*capability):
                outcome = ("skip", str(exc))
            else:
                outcome = ("error", f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        outcome = ("error", f"{type(exc).__name__}: {exc}")

    outcomes = [None] * world_size
    dist.all_gather_object(outcomes, outcome)
    for rejected_rank, (status, message) in enumerate(outcomes):
        if status == "error":
            pytest.fail(
                f"PrimsTsRunner.check_support failed on rank {rejected_rank}: "
                f"{message}",
                pytrace=False,
            )
    for status, message in outcomes:
        if status == "skip":
            assert message is not None
            pytest.skip(message)


def _split_moe_config(quant_pair, *, rank, world_size, num_experts, prims_ts=False):
    from flashinfer.fused_moe.api import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
    )

    weight, activation = (QuantFormat[name] for name in quant_pair)
    local_num_experts = num_experts // world_size
    candidate = _split_candidate(quant_pair, prims_ts)
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=2),
        quant=QuantConfig(weight=weight, activation=activation),
        experts=ExpertConfig(
            intermediate_size=512,
            local_expert_offset=rank * local_num_experts,
            local_num_experts=local_num_experts,
        ),
        backend=BackendOptions(candidates=(candidate,)),
        execution=ExecutionConfig(tune_max_num_tokens=16 * world_size),
    )


def _fused_moe_split_config(
    comm, quant_pair, *, rank, world_size, num_experts, prims_ts=False
):
    from flashinfer.moe_ep import FusedMoeKernelConfig, SplitConfig

    moe_config = _split_moe_config(
        quant_pair,
        rank=rank,
        world_size=world_size,
        num_experts=num_experts,
        prims_ts=prims_ts,
    )
    return SplitConfig(comm=comm, kernel=FusedMoeKernelConfig(moe_config=moe_config))


@pytest.mark.parametrize(
    "quant_pair, prims_ts",
    [
        (("NVFP4", "NVFP4"), False),
        (("MXFP4", "MXFP8"), False),
        (("DeepSeekFp8", "DeepSeekFp8"), False),
        (("NVFP4", "NVFP4"), True),
        (("MXFP4", "MXFP8"), True),
        (("MXFP8", "MXFP8"), True),
        (("DeepSeekFp8", "DeepSeekFp8"), True),
    ],
    ids=[
        "nvfp4",
        "mxfp4_mxfp8",
        "deepseek_fp8",
        "prims_ts-nvfp4",
        "prims_ts-mxfp4_mxfp8",
        "prims_ts-mxfp8",
        "prims_ts-deepseek_fp8",
    ],
)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_split_layer_quantizes_tokens_before_dispatch(backend, quant_pair, prims_ts):
    """Quantized activations travel over the wire and match receiver-side
    quantization.

    NVFP4, MXFP8 and DeepSeek FP8 quantize each token row on its own, so a
    layer that quantizes before dispatch must produce the output of one that
    dispatches BF16 rows and quantizes them on the receiving rank.
    """
    import torch
    import torch.distributed as dist

    from flashinfer.fused_moe.api import CuteDslConfig, QuantFormat
    from flashinfer.moe_ep import (
        BootstrapConfig,
        EpAlgorithm,
        EpLayout,
        FleetParams,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
    )

    if prims_ts:
        from flashinfer.prims_ts.utils import is_prims_ts_available

        if not is_prims_ts_available():
            pytest.skip("Prims-TS needs nvidia-cutlass-dsl with cutlass.experimental")
    candidate = _split_candidate(quant_pair, prims_ts)
    rank, world_size = _init_dist()
    capabilities = [None] * world_size
    dist.all_gather_object(capabilities, torch.cuda.get_device_capability())
    # Every rank must skip together before constructing communication buffers.
    for major, minor in capabilities:
        if not candidate.supported(major * 10 + minor):
            pytest.skip(f"{type(candidate).__name__} does not support SM{major}{minor}")
        if (
            isinstance(candidate, CuteDslConfig)
            and quant_pair == ("MXFP4", "MXFP8")
            and (major, minor) == (10, 7)
        ):
            pytest.skip("CuTe-DSL W4A8 does not support SM107")
    num_experts = 4 * world_size
    if prims_ts:
        _skip_unless_prims_runner_admits(
            quant_pair,
            rank=rank,
            world_size=world_size,
            num_experts=num_experts,
        )
    _backend_config(backend)
    num_tokens, hidden, intermediate = 16, 1024, 512
    generator = torch.Generator().manual_seed(23 + rank)
    x = torch.randn(num_tokens, hidden, generator=generator).to("cuda", torch.bfloat16)
    topk_ids, topk_weights = _random_routing(num_tokens, num_experts, 2, generator)
    t = MoEEpTensors(
        hidden_states=x, topk_ids=topk_ids.long(), topk_weights=topk_weights
    )
    weight_generator = torch.Generator().manual_seed(1000 + rank)
    w13 = torch.randn(4, 2 * intermediate, hidden, generator=weight_generator) * 0.05
    w2 = torch.randn(4, hidden, intermediate, generator=weight_generator) * 0.05

    def build_layer():
        return MoEEpLayer(
            BootstrapConfig(world_size=world_size, rank=rank),
            FleetParams(
                num_experts=num_experts,
                max_tokens_per_rank=num_tokens,
                token_hidden_size=hidden,
                algorithm=EpAlgorithm.LOW_LATENCY,
                layout=EpLayout.RANK_MAJOR,
            ),
            MoEWeightPack(
                w13=w13.to("cuda", torch.bfloat16), w2=w2.to("cuda", torch.bfloat16)
            ),
            backend=_fused_moe_split_config(
                _backend_config(backend),
                quant_pair,
                rank=rank,
                world_size=world_size,
                num_experts=num_experts,
                prims_ts=prims_ts,
            ),
        )

    quantized = build_layer()
    unquantized = build_layer()
    # Dispatch BF16 rows, so the receiving rank quantizes them.
    unquantized._kernel.dispatch_format = lambda: None
    try:
        out = quantized(t)
        expected = unquantized(t)
        assert (
            quantized._communication.params.dispatch_format
            is QuantFormat[quant_pair[1]]
        )
        assert unquantized._communication.params.dispatch_format is None
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        quantized.destroy()
        unquantized.destroy()


@pytest.mark.parametrize("sync_protocol", ["fence", "sentinel"])
def test_split_layer_leaves_rows_the_combine_never_reads(sync_protocol, monkeypatch):
    """NVLinkOneSided combines read only the received rows with a local expert,
    so the fused MoE finalizes into the combine input without their zero rows.

    The combine input is filled with NaN before every expert computation: the
    rows without a local expert keep it, and the layer output is bitwise the
    one with the zero rows written.
    """
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        EpAlgorithm,
        EpLayout,
        FleetParams,
        MoEEpLayer,
        MoEEpTensors,
        MoEWeightPack,
    )
    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided.communication import (
        NVLinkOneSidedAlltoAll,
    )
    from flashinfer.moe_ep.backends.split.kernel.fused_moe.backend import (
        FusedMoeSplitKernelBackend,
    )
    from flashinfer.prims_ts.utils import is_prims_ts_available

    if not is_prims_ts_available():
        pytest.skip("Prims-TS needs nvidia-cutlass-dsl with cutlass.experimental")
    quant_pair = ("MXFP4", "MXFP8")
    candidate = _split_candidate(quant_pair, prims_ts=True)
    rank, world_size = _init_dist()
    capabilities = [None] * world_size
    torch.distributed.all_gather_object(
        capabilities, torch.cuda.get_device_capability()
    )
    for major, minor in capabilities:
        if not candidate.supported(major * 10 + minor):
            pytest.skip(f"{type(candidate).__name__} does not support SM{major}{minor}")
    num_experts = 4 * world_size
    _skip_unless_prims_runner_admits(
        quant_pair,
        rank=rank,
        world_size=world_size,
        num_experts=num_experts,
    )
    comm = _backend_config("nvlink_one_sided", sync_protocol=sync_protocol)
    num_tokens, hidden, intermediate = 16, 1024, 512
    generator = torch.Generator().manual_seed(29 + rank)
    x = torch.randn(num_tokens, hidden, generator=generator).to("cuda", torch.bfloat16)
    topk_ids, topk_weights = _random_routing(num_tokens, num_experts, 2, generator)
    t = MoEEpTensors(
        hidden_states=x, topk_ids=topk_ids.long(), topk_weights=topk_weights
    )
    weight_generator = torch.Generator().manual_seed(1000 + rank)
    w13 = torch.randn(4, 2 * intermediate, hidden, generator=weight_generator) * 0.05
    w2 = torch.randn(4, hidden, intermediate, generator=weight_generator) * 0.05
    layer = MoEEpLayer(
        BootstrapConfig(world_size=world_size, rank=rank),
        FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=num_tokens,
            token_hidden_size=hidden,
            algorithm=EpAlgorithm.LOW_LATENCY,
            layout=EpLayout.RANK_MAJOR,
        ),
        MoEWeightPack(
            w13=w13.to("cuda", torch.bfloat16), w2=w2.to("cuda", torch.bfloat16)
        ),
        backend=_fused_moe_split_config(
            comm,
            quant_pair,
            rank=rank,
            world_size=world_size,
            num_experts=num_experts,
            prims_ts=True,
        ),
    )
    unwritten_rows, sentinel_rounds = [], []
    compute = FusedMoeSplitKernelBackend.compute

    def compute_into_nan(self, ctx):
        sentinel_rounds.append(layer._communication._round["sentinel"])
        ctx.output.fill_(float("nan"))
        expert_out = compute(self, ctx)
        unwritten_rows.append(int(torch.isnan(ctx.output).all(dim=-1).sum()))
        return expert_out

    try:
        # Tunes the fused MoE, so both measured calls run the same tactics.
        layer(t)
        # The ranks agree on the protocol, so they all skip together.
        if sync_protocol == "sentinel" and not layer._communication._sentinel_enabled:
            pytest.skip("the sentinel protocol is unavailable here")
        monkeypatch.setattr(FusedMoeSplitKernelBackend, "compute", compute_into_nan)
        skipped = layer(t)
        monkeypatch.setattr(
            NVLinkOneSidedAlltoAll, "combine_reads_only_local_expert_rows", False
        )
        zeroed = layer(t)
        assert sentinel_rounds == [sync_protocol == "sentinel"] * 2
        assert unwritten_rows[0] > 0 and unwritten_rows[1] == 0
        assert not torch.isnan(skipped).any()
        assert torch.equal(skipped, zeroed)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        layer.destroy()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_split_layer_dispatches_runtime_max_tokens_per_rank(backend):
    """MoEEpTensors.runtime_max_tokens_per_rank sizes the layer's dispatch.

    Ranks hold different token counts below the capacity; the dispatch
    reserves only the busiest rank's count per source rank and the round
    trip stays exact.
    """
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import (
        BootstrapConfig,
        EpAlgorithm,
        EpLayout,
        FleetParams,
        IdentityConfig,
        MoEEpConfigError,
        MoEEpLayer,
        MoEEpTensors,
        SplitConfig,
        dummy_moe_weights,
    )

    rank, world_size = _init_dist()
    config = _backend_config(backend)
    capacity, hidden, top_k = 32, 1024, 2
    num_experts = 4 * world_size
    counts = [3 + 2 * r for r in range(world_size)]
    runtime_max = max(counts)
    num_tokens = counts[rank]
    generator = torch.Generator().manual_seed(21 + rank)
    x = torch.randn(num_tokens, hidden, generator=generator).to("cuda", torch.bfloat16)
    topk_ids, topk_weights = _random_routing(num_tokens, num_experts, top_k, generator)

    layer = MoEEpLayer(
        BootstrapConfig(world_size=world_size, rank=rank),
        FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=capacity,
            token_hidden_size=hidden,
            algorithm=EpAlgorithm.LOW_LATENCY,
            layout=EpLayout.RANK_MAJOR,
        ),
        dummy_moe_weights(num_local_experts=4, hidden=hidden),
        backend=SplitConfig(comm=config, kernel=IdentityConfig()),
    )
    try:
        comm = layer._ensure_communication(top_k)
        dispatch = comm.dispatch
        tokens_per_rank = []

        def recording_dispatch(*args, **kwargs):
            result = dispatch(*args, **kwargs)
            tokens_per_rank.append(result.tokens_per_rank)
            return result

        comm.dispatch = recording_dispatch
        out = layer(
            MoEEpTensors(
                hidden_states=x,
                topk_ids=topk_ids.long(),
                topk_weights=topk_weights,
                runtime_max_tokens_per_rank=runtime_max,
            )
        )
        assert tokens_per_rank == [runtime_max]
        torch.testing.assert_close(
            out.float(), _identity_round_trip_reference(x, topk_ids, world_size, 4)
        )
        with pytest.raises(MoEEpConfigError, match="runtime_max_tokens_per_rank"):
            layer(
                MoEEpTensors(
                    hidden_states=x,
                    topk_ids=topk_ids.long(),
                    topk_weights=topk_weights,
                    runtime_max_tokens_per_rank=num_tokens - 1,
                )
            )
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        layer.destroy()


def test_nvlink_one_sided_low_precision_eplb_and_rank_mask():
    """FP8 combine, EPLB statistics and an all-active rank mask in one round."""
    import torch
    import torch.distributed as dist

    from flashinfer.moe_ep import BootstrapConfig, MoEEpCommParams, create_communication

    rank, world_size = _init_dist()
    backend = "nvlink_one_sided"
    num_experts = 4 * world_size
    top_k, hidden, max_tokens_per_rank = 8, 2048, 32
    config = _backend_config(
        backend,
        use_low_precision_combine=True,
        eplb_stats_num_experts=num_experts,
        enable_rank_mask=True,
    )
    generator = torch.Generator().manual_seed(4321 + rank)
    num_tokens = int(
        torch.randint(1, max_tokens_per_rank + 1, (1,), generator=generator)
    )
    step_max = torch.tensor([num_tokens], device="cuda")
    dist.all_reduce(step_max, op=dist.ReduceOp.MAX)
    x = torch.randn(num_tokens, hidden, generator=generator).to("cuda", torch.bfloat16)
    topk_ids, topk_weights = _random_routing(num_tokens, num_experts, top_k, generator)

    comm = create_communication(
        BootstrapConfig(world_size=world_size, rank=rank),
        MoEEpCommParams(
            num_experts=num_experts,
            top_k=top_k,
            max_tokens_per_rank=max_tokens_per_rank,
            hidden_size=hidden,
        ),
        config,
    )
    try:
        stats_base = torch.arange(num_experts, dtype=torch.int32, device="cuda")
        mask = comm.active_rank_mask(range(world_size))
        received = comm.dispatch(
            x,
            topk_ids,
            topk_weights,
            runtime_max_tokens_per_rank=int(step_max),
            eplb_local_stats=stats_base + 1000 * rank,
            active_rank_mask=mask,
        )
        torch.testing.assert_close(
            received.eplb_gathered_stats,
            torch.stack([stats_base + 1000 * r for r in range(world_size)]),
        )
        first_local = rank * comm.num_local_experts
        ids = received.topk_ids.long()
        is_local = (ids >= first_local) & (ids < first_local + comm.num_local_experts)
        row_scale = torch.where(
            is_local,
            received.topk_weights.float() * (ids + 1).float(),
            torch.zeros((), device="cuda"),
        ).sum(-1, keepdim=True)
        expert_output = torch.where(
            is_local.any(-1, keepdim=True),
            received.hidden_states.float() * row_scale,
            torch.zeros((), device="cuda"),
        ).to(torch.bfloat16)

        out = comm.combine(expert_output, active_rank_mask=mask)

        reference = x.float() * (topk_weights * (topk_ids.long() + 1).float()).sum(
            -1, keepdim=True
        )
        # Each rank's partial result crosses the wire as FP8 e4m3.
        error = (out.float() - reference).norm() / reference.norm()
        assert error < 0.08, f"relative error {error:.4f}"
    finally:
        dist.barrier()
        comm.destroy()


@pytest.mark.parametrize("backend", ["nvlink_one_sided", "cake"])
def test_checkpoint_restore_keeps_captured_graph_valid(backend):
    """A graph captured before checkpoint_prepare/checkpoint_restore replays
    correctly afterwards; repeated calls do nothing."""
    import torch
    import torch.distributed as dist

    from flashinfer.comm.mnnvl import MnnvlMemory, TorchDistBackend
    from flashinfer.moe_ep import (
        BootstrapConfig,
        EpAlgorithm,
        EpLayout,
        FleetParams,
        IdentityConfig,
        MoEEpLayer,
        MoEEpTensors,
        SplitConfig,
        dummy_moe_weights,
    )

    rank, world_size = _init_dist()
    config = _backend_config(backend)
    num_tokens, hidden, top_k = 16, 1024, 4
    num_experts = 4 * world_size
    generator = torch.Generator().manual_seed(11 + rank)
    t = MoEEpTensors(
        hidden_states=torch.empty(
            num_tokens, hidden, dtype=torch.bfloat16, device="cuda"
        ),
        topk_ids=torch.empty(num_tokens, top_k, dtype=torch.int64, device="cuda"),
        topk_weights=torch.empty(num_tokens, top_k, dtype=torch.float32, device="cuda"),
    )

    def load_next_step():
        topk_ids, topk_weights = _random_routing(
            num_tokens, num_experts, top_k, generator
        )
        t.hidden_states.copy_(torch.randn(num_tokens, hidden, generator=generator))
        t.topk_ids.copy_(topk_ids)
        t.topk_weights.copy_(topk_weights)

    def replay_and_check(graph, out):
        load_next_step()
        graph.replay()
        torch.cuda.synchronize()
        # Up to top_k BF16 copies are summed, so compare at BF16 precision.
        torch.testing.assert_close(
            out.float(),
            _identity_round_trip_reference(t.hidden_states, t.topk_ids, world_size, 4),
            rtol=2e-2,
            atol=5e-2,
        )

    layer = MoEEpLayer(
        BootstrapConfig(world_size=world_size, rank=rank),
        FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=num_tokens,
            token_hidden_size=hidden,
            algorithm=EpAlgorithm.LOW_LATENCY,
            layout=EpLayout.RANK_MAJOR,
        ),
        dummy_moe_weights(num_local_experts=4, hidden=hidden),
        backend=SplitConfig(comm=config, kernel=IdentityConfig()),
    )
    try:
        load_next_step()
        state = layer.create_graph_state(t)
        comm = layer._communication
        layer.forward(t, graph_state=state)  # eager warmup
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layer.forward(t, graph_state=state)
        replay_and_check(graph, out)

        memory = comm._state["mnnvl_mem"]
        comm.checkpoint_prepare()
        comm.checkpoint_prepare()
        assert not MnnvlMemory.allocated_map[memory.ptr].mapped
        fresh_backend = TorchDistBackend()
        comm.checkpoint_restore(fresh_backend)
        comm.checkpoint_restore(fresh_backend)
        assert MnnvlMemory.allocated_map[memory.ptr].mapped

        for _ in range(2):
            replay_and_check(graph, out)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        layer.destroy()


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="the empty rank needs a peer to send it a token",
)
@pytest.mark.parametrize("dispatch_format", [None, "NVFP4"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_dispatch_carries_extra_payloads(backend, dispatch_format):
    """Extra payloads arrive with their tokens, bytes unchanged, alongside the
    hidden states and scale factors; steps without them run in between. NVLink
    one-sided takes them only on the fence protocol."""
    import torch
    import torch.distributed as dist

    from flashinfer.fused_moe.api import QuantFormat
    from flashinfer.moe_ep import BootstrapConfig, MoEEpCommParams, create_communication

    rank, world_size = _init_dist()
    num_experts = 4 * world_size
    top_k, hidden, max_tokens_per_rank = 4, 2048, 32
    quantized = dispatch_format is not None
    # Each token's identity as int32 [source rank, token, token count, 7] and
    # 48 opaque bytes.
    extra_bytes = 4 * 4 + 48
    options = {}
    if backend != "nvlink_two_sided":
        options["extra_payload_bytes_per_token"] = extra_bytes
    if backend == "nvlink_one_sided":
        options["sync_protocol"] = "fence"
    config = _backend_config(backend, **options)

    def rank_inputs(src):
        """Every rank's inputs, reproducible on every rank."""
        generator = torch.Generator().manual_seed(2468 + src)
        n = int(torch.randint(1, max_tokens_per_rank + 1, (1,), generator=generator))
        if quantized:
            x = torch.randint(
                0, 256, (n, hidden // 2), generator=generator, dtype=torch.uint8
            )
            scale = torch.randint(
                0, 256, (n, hidden // 16), generator=generator, dtype=torch.uint8
            )
        else:
            x = torch.randn(n, hidden, generator=generator).to(torch.bfloat16)
            scale = None
        topk_ids, topk_weights = _random_routing(n, num_experts, top_k, generator)
        token = torch.arange(n, dtype=torch.int32)
        identity = torch.stack(
            [
                torch.full_like(token, src),
                token,
                torch.full_like(token, n),
                token * 0 + 7,
            ],
            -1,
        )
        opaque = torch.randint(0, 256, (n, 48), generator=generator, dtype=torch.uint8)
        opaque[::3] = 0xFF
        return {
            "x": x.cuda(),
            "scale": None if scale is None else scale.cuda(),
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "extra": (identity.cuda(), opaque.cuda()),
        }

    inputs = [rank_inputs(src) for src in range(world_size)]
    mine = inputs[rank]
    step_max = max(len(r["x"]) for r in inputs)

    comm = create_communication(
        BootstrapConfig(world_size=world_size, rank=rank),
        MoEEpCommParams(
            num_experts=num_experts,
            top_k=top_k,
            max_tokens_per_rank=max_tokens_per_rank,
            hidden_size=hidden,
            dispatch_format=QuantFormat[dispatch_format] if quantized else None,
        ),
        config,
    )
    first_local = rank * comm.num_local_experts
    # The tokens routed to this rank: (source rank, token) in order.
    expected = sorted(
        (src, token)
        for src, r in enumerate(inputs)
        for token, ids in enumerate(r["topk_ids"].tolist())
        if any(e // comm.num_local_experts == rank for e in ids)
    )
    sources = torch.tensor([src for src, _ in expected], device="cuda")
    tokens = torch.tensor([token for _, token in expected], device="cuda")

    def reference(name, index=None):
        """Rows of every rank's ``name`` input for the expected tokens."""
        rows = [r[name] if index is None else r[name][index] for r in inputs]
        offsets = torch.tensor([0] + [len(x) for x in rows], device="cuda").cumsum(0)
        return torch.cat(rows)[offsets[sources] + tokens]

    def as_bytes(x):
        return x.contiguous().view(torch.uint8)

    try:
        for with_extra in (False, True, False, True):
            received = comm.dispatch(
                mine["x"],
                mine["topk_ids"],
                mine["topk_weights"],
                hidden_states_scale=mine["scale"],
                runtime_max_tokens_per_rank=step_max,
                extra_payloads=mine["extra"] if with_extra else (),
            )
            rows = comm.ep_size * received.tokens_per_rank
            if with_extra:
                identity, opaque = received.extra_payloads
                assert identity.shape == (rows, 4) and identity.dtype == torch.int32
                assert opaque.shape == (rows, 48) and opaque.dtype == torch.uint8
                # Rows that hold a token have one of this rank's experts.
                ids = received.topk_ids.long()
                holds_token = (
                    (
                        (ids >= first_local)
                        & (ids < first_local + comm.num_local_experts)
                    )
                    .any(-1)
                    .tolist()
                )
                source_token = [tuple(row[:2]) for row in identity.tolist()]
                held = sorted(
                    (row for row in range(rows) if holds_token[row]),
                    key=source_token.__getitem__,
                )
                assert [source_token[row] for row in held] == expected
                held = torch.tensor(held, device="cuda")
                assert torch.equal(identity[held], reference("extra", 0))
                assert torch.equal(opaque[held], reference("extra", 1))
                assert torch.equal(
                    as_bytes(received.hidden_states[held]), as_bytes(reference("x"))
                )
                if quantized:
                    assert torch.equal(
                        received.hidden_states_scale[held], reference("scale")
                    )
            else:
                assert received.extra_payloads == ()
            comm.combine(torch.zeros(rows, hidden, dtype=torch.bfloat16, device="cuda"))

        # Rank 0 has no local rows but still receives a row from every peer.
        n = int(rank != 0)
        ids = torch.arange(top_k, dtype=torch.int32, device="cuda").view(1, top_k)[:n]
        payload = torch.empty((n, 16), dtype=torch.uint8, device="cuda")
        scale = mine["scale"][:n] if quantized else None

        def round_trip():
            received = comm.dispatch(
                mine["x"][:n],
                ids,
                mine["topk_weights"][:n],
                hidden_states_scale=scale,
                runtime_max_tokens_per_rank=1,
                extra_payloads=(payload,),
            )
            # Dispatch views may be reused by combine.
            valid = received.topk_ids[:, 0] == 0
            data = received.extra_payloads[0].clone()
            comm.combine(
                torch.zeros(world_size, hidden, dtype=torch.bfloat16, device="cuda")
            )
            return valid, data

        payload.zero_()
        round_trip()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            valid, data = round_trip()
        results = []
        for value in (17, 91):
            payload.fill_((rank + value) % 256)
            graph.replay()
            results.append((value, sorted(data[valid].tolist())))

        senders = range(1, world_size) if rank == 0 else ()
        for value, rows in results:
            assert rows == sorted([(src + value) % 256] * 16 for src in senders)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        comm.destroy()
