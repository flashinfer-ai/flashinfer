"""SM120 MXFP4 x MXFP8 FlashInfer MegaMoE integration tests."""

from __future__ import annotations

import os
import warnings

import pytest
import torch


def _require_sm120_w4a8_green_context() -> None:
    from flashinfer.jit.cpp_ext import get_cuda_version

    if get_cuda_version().major < 13:
        pytest.skip("SM120 W4A8 Green Context tests require CUDA toolkit 13+")

    from cuda.bindings import driver

    # CUDA 12.9 bindings lack the partition metadata used by green_context.py.
    required_fields = ("minSmPartitionSize", "smCoscheduledAlignment")
    if not all(hasattr(driver.CUdevSmResource, field) for field in required_fields):
        pytest.skip(
            "SM120 W4A8 Green Context tests require CUDA 13+ cuda-bindings "
            "with CUdevSmResource.minSmPartitionSize and smCoscheduledAlignment"
        )


@pytest.fixture
def require_sm120_w4a8_green_context() -> None:
    _require_sm120_w4a8_green_context()


@pytest.mark.parametrize(
    "toolkit,fields,skip_reason",
    (
        ("12.9", (), "CUDA toolkit 13"),
        ("12.9", ("minSmPartitionSize", "smCoscheduledAlignment"), "CUDA toolkit 13"),
        ("13.0", (), "cuda-bindings"),
        ("13.0", ("minSmPartitionSize",), "cuda-bindings"),
        ("13.0", ("smCoscheduledAlignment",), "cuda-bindings"),
        ("13.0", ("minSmPartitionSize", "smCoscheduledAlignment"), None),
        ("13.4", ("minSmPartitionSize", "smCoscheduledAlignment"), None),
    ),
)
def test_sm120_w4a8_green_context_requirements(
    monkeypatch, toolkit, fields, skip_reason
) -> None:
    from cuda.bindings import driver
    from packaging.version import Version

    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", lambda: Version(toolkit))
    monkeypatch.setattr(
        driver, "CUdevSmResource", type("SmResource", (), dict.fromkeys(fields))
    )
    if skip_reason is not None:
        with pytest.raises(pytest.skip.Exception, match=skip_reason):
            _require_sm120_w4a8_green_context()
    else:
        _require_sm120_w4a8_green_context()


def test_sm120_w4a8_graph_compile_bucket_selection() -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import (
        select_graph_compile_bucket,
    )

    capacity = 8192
    expected = {
        1: 7,
        7: 7,
        8: 16,
        16: 16,
        17: 32,
        127: 128,
        129: 168,
        168: 168,
        169: 256,
        256: 256,
        257: 320,
        320: 320,
        321: 384,
        384: 384,
        385: 512,
        512: 512,
        513: 1024,
        1024: 1024,
        1025: 2048,
        2048: 2048,
        2049: 4096,
        4096: 4096,
        capacity: capacity,
    }
    for requested, bucket in expected.items():
        assert select_graph_compile_bucket(requested, capacity) == bucket
    assert select_graph_compile_bucket(None, capacity) == capacity
    with warnings.catch_warnings(record=True) as caught:
        assert select_graph_compile_bucket(321, capacity) == 384
    assert not caught
    with pytest.warns(RuntimeWarning, match="falling back to workspace capacity"):
        from flashinfer.moe_ep.shims.sm120.split_cutedsl import runtime

        runtime._WARNED_DECODE_CAPACITY_FALLBACKS.discard(capacity)
        assert select_graph_compile_bucket(4097, capacity) == capacity


@pytest.mark.parametrize("capacity", (4, 300, 384, 700, 2048, 8192, 16384))
def test_sm120_w4a8_buckets_respect_capacity(capacity: int) -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import runtime

    buckets = sorted(
        {b for b in runtime.DECODE_GRAPH_COMPILE_BUCKETS if b <= capacity} | {capacity}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for requested in range(1, capacity + 1):
            chosen = runtime.select_graph_compile_bucket(requested, capacity)
            assert chosen == next(b for b in buckets if b >= requested)
    for invalid in (-1, 0, capacity + 1):
        with pytest.raises(ValueError):
            runtime.select_graph_compile_bucket(invalid, capacity)


@pytest.mark.parametrize(
    "bucket,expected_n", ((384, 64), (512, 64), (1024, 128), (2048, 128), (4096, 128))
)
def test_sm120_w4a8_medium_buckets_select_distinct_kernel_specs(
    bucket, expected_n
) -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import bootstrap_paths

    bootstrap_paths()
    from moe_sm120_mxfp4mxfp8_split.api import MegaMoEProblemSpec, select_compile_spec

    def spec(tokens):
        return select_compile_spec(
            problem=MegaMoEProblemSpec(
                tokens_per_rank=tokens,
                num_topk=6,
                num_total_experts=256,
                hidden=4096,
                intermediate=4096,
                expert_parallel_size=4,
                expert_parallel_rank=0,
            ),
            ep_same_numa_peer_count=3,
            ep_cross_numa_peer_count=0,
            num_sms=110,
            sm_min_partition=8,
            sm_partition_alignment=8,
        )

    selected = spec(bucket)
    assert selected.kernel.k1_tile[1] == expected_n
    assert selected.kernel.k2_tile[1] == expected_n
    assert selected.cache_key != spec(8192).cache_key


def test_sm120_w4a8_dp4_decode_320_uses_n32_and_unique_cache_key() -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import bootstrap_paths

    bootstrap_paths()
    from moe_sm120_mxfp4mxfp8_split.api import (
        MegaMoEProblemSpec,
        select_compile_spec,
    )

    def spec(tokens_per_rank: int):
        return select_compile_spec(
            problem=MegaMoEProblemSpec(
                tokens_per_rank=tokens_per_rank,
                num_topk=6,
                num_total_experts=256,
                hidden=4096,
                intermediate=8192,
                expert_parallel_size=4,
                expert_parallel_rank=0,
                data_parallel_size=4,
            ),
            ep_same_numa_peer_count=3,
            ep_cross_numa_peer_count=0,
            num_sms=110,
            sm_min_partition=8,
            sm_partition_alignment=8,
        )

    spec256 = spec(256)
    spec320 = spec(320)
    assert spec320.kernel.k1_tile == (64, 32, 128)
    assert spec320.kernel.k2_tile == (64, 32, 128)
    assert spec320.kernel.ready_queue_bundle == 4
    assert (spec320.kernel.k1_sms, spec320.kernel.k2_sms) == (72, 38)
    assert spec320.cache_key != spec256.cache_key


def test_sm120_w4a8_frontend_graph_cache_key_includes_bucket() -> None:
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import runtime

    weights = (
        (torch.empty(1), torch.empty(1)),
        (torch.empty(1), torch.empty(1)),
    )
    output = torch.empty(1)
    key256 = runtime._frontend_graph_cache_key(weights, output, 256)
    key320 = runtime._frontend_graph_cache_key(weights, output, 320)
    assert key256[:-1] == key320[:-1]
    assert key256[-1] == 256
    assert key320[-1] == 320
    assert key256 != key320
    keys = [
        runtime._frontend_graph_cache_key(weights, output, bucket)
        for bucket in runtime.DECODE_GRAPH_COMPILE_BUCKETS
    ]
    assert len(set(keys)) == len(keys)
    assert len({key[:-1] for key in keys}) == 1


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.arch_sm120
@pytest.mark.parametrize("bucket", (384, 512, 1024, 2048, 4096))
def test_sm120_w4a8_medium_bucket_shrink_and_graph_replay(bucket: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    problem = _problem(0, 1, tokens=bucket - 1, capacity=8192)
    small = _problem(0, 1, tokens=7, capacity=8192, seed_offset=19)["inputs"]
    layer = _make_layer(0, 1, problem)
    try:
        layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=bucket)
        expected = layer.compute_staged(output=None).clone()
        torch.cuda.synchronize()
        reference = _torch_reference(problem)
        rel_l2 = (expected.float() - reference).norm() / reference.norm().clamp_min(
            1e-6
        )
        assert rel_l2.item() < 0.03
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=bucket)
            captured = layer.compute_staged(output=None)
        for _ in range(2):
            layer.stage_inputs(small, compile_tokens_per_rank=7)
            layer.compute_staged(output=None)
            for _ in range(16):
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(expected, captured, atol=0.0, rtol=0.0)
        assert layer._workspace.config.max_tokens_per_rank == 8192
        assert set(layer._workspace._storages) == {7, bucket}
    finally:
        layer.destroy()


def _packed_e2m1(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """Sparse finite E2M1 pairs with logical values in {0, 0.5}."""

    low = torch.randint(
        0, 2, shape, dtype=torch.uint8, device="cuda", generator=generator
    )
    high = torch.randint(
        0, 2, shape, dtype=torch.uint8, device="cuda", generator=generator
    )
    return (low | (high << 4)).view(torch.float4_e2m1fn_x2)


def _unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed.device,
    )
    raw = packed.view(torch.uint8)
    output = torch.empty((*raw.shape, 2), dtype=torch.float32, device=raw.device)
    output[..., 0] = lut[(raw & 0x0F).to(torch.int64)]
    output[..., 1] = lut[(raw >> 4).to(torch.int64)]
    return output.flatten(-2)


def _dequant(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    expanded = scales.to(torch.float32).repeat_interleave(32, dim=-1)
    return data.to(torch.float32) * expanded[..., : data.shape[-1]]


def _torch_reference(problem: dict) -> torch.Tensor:
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.common.host_utils import (
        mxfp8_quantize_per_block_32_row,
    )

    inputs = problem["inputs"]
    weights = problem["weights"]
    activation_q, activation_scale = mxfp8_quantize_per_block_32_row(
        inputs.hidden_states.to(torch.float32), torch.float8_e4m3fn
    )
    activation = _dequant(activation_q, activation_scale)
    tokens = inputs.hidden_states.shape[0]
    terms = torch.zeros(
        tokens,
        problem["topk"],
        problem["hidden"],
        dtype=torch.float32,
        device="cuda",
    )
    for expert in range(problem["experts"]):
        row, slot = torch.where(inputs.topk_ids == expert)
        if row.numel() == 0:
            continue
        w13 = _dequant(_unpack_e2m1(weights.w13[expert]), weights.w13_scale[expert])
        fc1 = activation[row] @ w13.transpose(0, 1)
        gate, up = fc1.chunk(2, dim=-1)
        swiglu = torch.nn.functional.silu(gate) * up
        swiglu *= inputs.topk_weights[row, slot].unsqueeze(1)
        fc1_q, fc1_scale = mxfp8_quantize_per_block_32_row(swiglu, torch.float8_e4m3fn)
        fc1_dequant = _dequant(fc1_q, fc1_scale)
        w2 = _dequant(_unpack_e2m1(weights.w2[expert]), weights.w2_scale[expert])
        terms[row, slot] = fc1_dequant @ w2.transpose(0, 1)
    return terms.sum(dim=1)


def _problem(
    rank: int,
    world_size: int,
    *,
    tokens: int = 64,
    capacity: int = 64,
    skewed_routing: bool = False,
    seed_offset: int = 0,
    experts: int = 8,
):
    from flashinfer.moe_ep import MoEWeightPack, MoEEpTensors

    hidden = 1024
    intermediate = 1024
    topk = 4
    assert experts % world_size == 0
    local_experts = experts // world_size
    generator = torch.Generator(device="cuda").manual_seed(
        20260815 + rank + seed_offset
    )
    w13 = _packed_e2m1((local_experts, 2 * intermediate, hidden // 2), generator)
    w2 = _packed_e2m1((local_experts, hidden, intermediate // 2), generator)
    scale_dtype = torch.float8_e8m0fnu
    w13_scale = torch.full(
        (local_experts, 2 * intermediate, hidden // 32),
        127,
        dtype=torch.uint8,
        device="cuda",
    ).view(scale_dtype)
    w2_scale = torch.full(
        (local_experts, hidden, intermediate // 32),
        127,
        dtype=torch.uint8,
        device="cuda",
    ).view(scale_dtype)
    hidden_states = (
        torch.randn(
            tokens,
            hidden,
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        * 0.125
    )
    slots = torch.arange(topk, device="cuda", dtype=torch.int64)
    topk_ids = (
        torch.arange(tokens, device="cuda", dtype=torch.int64).unsqueeze(1) + slots
    ) % experts
    if skewed_routing:
        topk_ids[:, 0] = 0
        topk_ids[:, 1] = 1
        topk_ids[:, 2] = 2 + (torch.arange(tokens, device="cuda") % 2)
        topk_ids[:, 3] = 4 + (torch.arange(tokens, device="cuda") % 4)
    topk_weights = torch.full(
        (tokens, topk), 1.0 / topk, dtype=torch.float32, device="cuda"
    )
    return {
        "hidden": hidden,
        "intermediate": intermediate,
        "experts": experts,
        "topk": topk,
        "capacity": capacity,
        "weights": MoEWeightPack(w13, w2, w13_scale, w2_scale),
        "inputs": MoEEpTensors(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        ),
    }


def _all_gather_cat(tensor: torch.Tensor) -> torch.Tensor:
    import torch.distributed as dist

    contiguous = tensor.contiguous()
    byte_wire = contiguous.element_size() == 1 and contiguous.dtype != torch.uint8
    wire = contiguous.view(torch.uint8) if byte_wire else contiguous
    gathered = [torch.empty_like(wire) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, wire)
    result = torch.cat(gathered, dim=0)
    return result.view(contiguous.dtype) if byte_wire else result


def _global_weight_problem(problem: dict) -> dict:
    from flashinfer.moe_ep import MoEWeightPack

    weights = problem["weights"]
    return dict(
        problem,
        weights=MoEWeightPack(
            _all_gather_cat(weights.w13),
            _all_gather_cat(weights.w2),
            _all_gather_cat(weights.w13_scale),
            _all_gather_cat(weights.w2_scale),
        ),
    )


def _make_layer(
    rank: int,
    world_size: int,
    problem: dict,
    *,
    knobs: dict | None = None,
):
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpLayer,
        Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )

    return MoEEpLayer(
        bootstrap=BootstrapConfig(world_size=world_size, rank=rank),
        fleet_params=FleetParams(
            num_experts=problem["experts"],
            max_tokens_per_rank=problem["capacity"],
            token_hidden_size=problem["hidden"],
        ),
        weights=problem["weights"],
        backend=MegaConfig(
            megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=problem["intermediate"],
                top_k=problem["topk"],
                knobs=knobs,
            ),
            quantize_input=True,
            preprocess_weights=True,
        ),
    )


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.arch_sm120
def test_sm120_w4a8_single_rank_replay_and_cuda_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    problem = _problem(0, 1)
    layer = _make_layer(0, 1, problem)
    try:
        layer.warmup(problem["inputs"])
        eager0 = layer(problem["inputs"]).clone()
        eager1 = layer(problem["inputs"]).clone()
        torch.cuda.synchronize()
        assert torch.isfinite(eager0).all()
        torch.testing.assert_close(eager0, eager1, atol=0.0, rtol=0.0)
        frontends_before_capture = len(layer._workspace._frontends)
        reference = _torch_reference(problem)
        rel_l2 = (eager0.float() - reference).norm() / reference.norm().clamp_min(1e-6)
        assert rel_l2.item() < 0.03, f"single-rank rel_l2={rel_l2.item():.5f}"

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(problem["inputs"])
        assert len(layer._workspace._frontends) == frontends_before_capture
        graph.replay()
        replay0 = captured.clone()
        graph.replay()
        replay1 = captured.clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(replay0, replay1, atol=0.0, rtol=0.0)
        torch.testing.assert_close(eager0, replay0, atol=0.0, rtol=0.0)

        # A serving engine can prebind its graph output.  Once that exact
        # address is warmed, capture must retain the zero-copy direct path.
        direct_output = torch.empty_like(problem["inputs"].hidden_states)
        problem["inputs"].output = direct_output
        layer.warmup(problem["inputs"])
        direct_frontends_before_capture = len(layer._workspace._frontends)
        direct_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(direct_graph):
            direct_captured = layer(problem["inputs"])
        assert direct_captured.data_ptr() == direct_output.data_ptr()
        assert len(layer._workspace._frontends) == direct_frontends_before_capture
        direct_graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(eager0, direct_captured, atol=0.0, rtol=0.0)
    finally:
        layer.destroy()


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.arch_sm120
def test_sm120_w4a8_workspace_capacity_is_independent_of_compile_bucket() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    capacity = 8192
    problem7 = _problem(0, 1, tokens=7, capacity=capacity)
    problem16_inputs = _problem(0, 1, tokens=16, capacity=capacity, seed_offset=31)[
        "inputs"
    ]
    problem16 = dict(problem7, inputs=problem16_inputs)
    layer = _make_layer(0, 1, problem7)
    try:
        outputs = []
        for bucket, problem in ((7, problem7), (16, problem16)):
            layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=bucket)
            outputs.append(layer.compute_staged(output=None).clone())
            torch.cuda.synchronize()
            reference = _torch_reference(problem)
            rel_l2 = (
                outputs[-1].float() - reference
            ).norm() / reference.norm().clamp_min(1e-6)
            assert rel_l2.item() < 0.03

        workspace = layer._workspace
        assert workspace.config.max_tokens_per_rank == capacity
        assert set(workspace._executions) == {7, 16}
        assert set(workspace._storages) == {7, 16}
        assert {key[-1] for key in workspace._frontends} == {7, 16}
        for bucket in (7, 16):
            storage = workspace._storages[bucket]
            execution = workspace._executions[bucket]
            assert (
                storage.local_workspace.numel()
                >= execution.bundle.local_workspace_bytes
            )
            assert (
                storage.shared_workspace.numel()
                >= execution.bundle.shared_workspace_bytes
            )
            assert storage.combine_output.shape[0] == bucket
        assert (
            workspace._storages[7].shared_workspace.data_ptr()
            != workspace._storages[16].shared_workspace.data_ptr()
        )

        graph = torch.cuda.CUDAGraph()
        layer.stage_inputs(problem16_inputs, compile_tokens_per_rank=16)
        with torch.cuda.graph(graph):
            captured = layer.compute_staged(output=None)
        graph.replay()
        replay = captured.clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(outputs[-1], replay, atol=0.0, rtol=0.0)
    finally:
        layer.destroy()


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.arch_sm120
def test_sm120_w4a8_two_layers_share_workspace() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")

    first = _problem(0, 1)
    second = _problem(0, 1, seed_offset=97)
    second["inputs"] = first["inputs"]
    layer1 = _make_layer(0, 1, first)
    layer2 = _make_layer(0, 1, second)
    try:
        layer1.warmup(first["inputs"])
        layer2.warmup(second["inputs"])
        assert layer1._workspace is layer2._workspace
        assert len(layer1._workspace._frontends) == 2

        output1 = layer1(first["inputs"]).clone()
        output2 = layer2(second["inputs"]).clone()
        torch.cuda.synchronize()
        for output, problem in ((output1, first), (output2, second)):
            reference = _torch_reference(problem)
            rel_l2 = (output.float() - reference).norm() / reference.norm().clamp_min(
                1e-6
            )
            assert rel_l2.item() < 0.03

        layer1.destroy()
        output2_after_release = layer2(second["inputs"]).clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            output2,
            output2_after_release,
            atol=0.0,
            rtol=0.0,
        )
    finally:
        layer1.destroy()
        layer2.destroy()


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4)
@pytest.mark.arch_sm120
@pytest.mark.parametrize(
    "tokens_by_rank",
    (
        (67, 64, 19, 1),
        (383, 192, 7, 0),
        (511, 256, 7, 0),
        (1023, 512, 7, 0),
        (2047, 1024, 7, 0),
        (4095, 2048, 7, 0),
    ),
)
@pytest.mark.parametrize(
    "knobs",
    (
        None,
        {
            "dispatch_rank_cache": True,
            "rank_local_combine": True,
            "k2_tail_reclaim": False,
            "k2_warps": 8,
        },
    ),
    ids=("default", "rank-cache-local-combine"),
)
def test_sm120_w4a8_four_rank_tail_wave_and_cuda_graph_replay(
    knobs: dict | None,
    tokens_by_rank: tuple[int, ...],
) -> None:
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 4:
        pytest.skip("requires exactly four ranks")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # Exercise a real tail wave: every rank enters the collective kernel, but
    # the amount of useful work differs substantially. The one-row rank also
    # guards against accidentally requiring every rank to fill a tile.
    problem = _problem(
        rank,
        world_size,
        tokens=tokens_by_rank[rank],
        capacity=8192,
        skewed_routing=True,
    )
    layer = _make_layer(rank, world_size, problem, knobs=knobs)
    try:
        eager_outputs = []
        for _ in range(2):
            layer.stage_inputs(
                problem["inputs"], compile_tokens_per_rank=max(tokens_by_rank)
            )
            eager_outputs.append(layer.compute_staged(output=None).clone())
        eager0, eager1 = eager_outputs
        torch.cuda.synchronize()
        dist.barrier()
        torch.testing.assert_close(eager0, eager1, atol=0.0, rtol=0.0)

        global_problem = _global_weight_problem(problem)
        reference = (
            _torch_reference(global_problem)
            if tokens_by_rank[rank]
            else torch.empty_like(problem["inputs"].hidden_states, dtype=torch.float32)
        )
        rel_l2 = (eager0.float() - reference).norm() / reference.norm().clamp_min(1e-6)
        assert rel_l2.item() < 0.03, f"rank {rank} rel_l2={rel_l2.item():.5f}"

        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.stage_inputs(
                problem["inputs"], compile_tokens_per_rank=max(tokens_by_rank)
            )
            captured = layer.compute_staged(output=None)
        dist.barrier()
        replays = []
        replay_count = int(os.environ.get("FLASHINFER_MEGAMOE_REPLAY_ITERS", "16"))
        for _ in range(replay_count):
            graph.replay()
            replays.append(captured.clone())
        torch.cuda.synchronize()
        dist.barrier()
        for replay in replays:
            torch.testing.assert_close(replays[0], replay, atol=0.0, rtol=0.0)
        torch.testing.assert_close(eager0, replays[0], atol=0.0, rtol=0.0)
    finally:
        layer.destroy()


def _power_law_problem(
    rank: int, world_size: int, *, tokens: int, capacity: int, seed: int
) -> dict:
    """DSv4.1-Flash geometry with Zipf(1.2) routing whose hot experts are the
    same on every source rank: an owner receives hundreds of rows (several
    64-row K1 ready blocks) for a few experts."""
    from flashinfer.moe_ep import MoEWeightPack, MoEEpTensors

    hidden, intermediate, experts, topk = 5120, 2304, 384, 6
    local_experts = experts // world_size
    weight_generator = torch.Generator(device="cuda").manual_seed(777 + rank)
    w13 = _packed_e2m1(
        (local_experts, 2 * intermediate, hidden // 2), weight_generator
    )
    w2 = _packed_e2m1((local_experts, hidden, intermediate // 2), weight_generator)
    scale_dtype = torch.float8_e8m0fnu
    w13_scale = torch.full(
        (local_experts, 2 * intermediate, hidden // 32),
        127,
        dtype=torch.uint8,
        device="cuda",
    ).view(scale_dtype)
    w2_scale = torch.full(
        (local_experts, hidden, intermediate // 32),
        127,
        dtype=torch.uint8,
        device="cuda",
    ).view(scale_dtype)
    generator = torch.Generator(device="cuda").manual_seed(seed * 100 + rank)
    hidden_states = (
        torch.randn(
            tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        * 0.125
    )
    probability = (
        1.0 / torch.arange(1, experts + 1, device="cuda", dtype=torch.float32) ** 1.2
    )
    permutation = torch.randperm(
        experts,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    probability = probability[permutation.argsort()]
    topk_ids = torch.multinomial(
        probability.expand(tokens, experts),
        topk,
        replacement=False,
        generator=generator,
    )
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, device="cuda", generator=generator), dim=1
    )
    return {
        "hidden": hidden,
        "intermediate": intermediate,
        "experts": experts,
        "topk": topk,
        "capacity": capacity,
        "weights": MoEWeightPack(w13, w2, w13_scale, w2_scale),
        "inputs": MoEEpTensors(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights.float(),
        ),
    }


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4)
@pytest.mark.arch_sm120
def test_sm120_w4a8_four_rank_hot_expert_k2_n32_under_k1_n64() -> None:
    """8-warp K2 N32 token tiles under 64-row K1 ready blocks (the DSv4.1 EP4
    T320..512 selection) with hot multi-block experts.

    Each K2 token tile must wait on the FC2-K bundle counters of its own K1
    ready block. A tile index scaled by ``32 // 64 == 0`` made every tile of
    an expert wait on the expert's first block, so tiles in later blocks
    could load FC1 output before K1 wrote it: whole 32/64-row groups of a
    hot expert differed between calls."""
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 4:
        pytest.skip("requires exactly four ranks")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    tokens = 384
    problem = _power_law_problem(
        rank, world_size, tokens=tokens, capacity=512, seed=11 + tokens
    )
    knobs = {
        "k1_tile": (64, 64, 128),
        "k2_tile": (64, 32, 128),
        "k2_warps": 8,
        "k2_tail_reclaim": False,
        "rank_local_combine": False,
    }
    layer = _make_layer(rank, world_size, problem, knobs=knobs)
    try:
        eager_outputs = []
        for _ in range(4):
            layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=tokens)
            eager_outputs.append(layer.compute_staged(output=None).clone())
        torch.cuda.synchronize()
        dist.barrier()
        execution = layer._workspace._executions[tokens]
        assert execution.spec.kernel.k1_tile[1] == 64
        assert execution.spec.kernel.k2_tile[1] == 32
        for output in eager_outputs[1:]:
            torch.testing.assert_close(eager_outputs[0], output, atol=0.0, rtol=0.0)

        reference = _torch_reference(_global_weight_problem(problem))
        rel_l2 = (eager_outputs[0].float() - reference).norm() / reference.norm()
        assert rel_l2.item() < 0.03, f"rank {rank} rel_l2={rel_l2.item():.5f}"
        del reference

        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=tokens)
            captured = layer.compute_staged(output=None)
        dist.barrier()
        replay_count = int(os.environ.get("FLASHINFER_MEGAMOE_REPLAY_ITERS", "16"))
        replays = []
        for _ in range(replay_count):
            graph.replay()
            replays.append(captured.clone())
        torch.cuda.synchronize()
        dist.barrier()
        for replay in replays:
            torch.testing.assert_close(eager_outputs[0], replay, atol=0.0, rtol=0.0)
    finally:
        layer.destroy()


@pytest.mark.usefixtures("require_sm120_w4a8_green_context")
@pytest.mark.gpu_resources(count=8, launcher="torchrun", ranks=8)
@pytest.mark.arch_sm120
@pytest.mark.parametrize(
    "tokens_by_rank,skewed_routing,knobs,owner_combine",
    (
        ((67, 64, 19, 1, 0, 7, 33, 64), False, None, None),
        ((16, 16, 16, 16, 16, 16, 16, 16), True, None, None),
        ((383, 192, 7, 0, 255, 1, 64, 300), True, None, None),
        ((67, 64, 19, 1, 0, 7, 33, 64), False, None, True),
        ((383, 192, 7, 0, 255, 1, 64, 300), True, {"k2_tail_reclaim": True}, True),
    ),
    ids=(
        "decode-uneven",
        "decode-skewed",
        "bucket384-skewed",
        "decode-uneven-owner-combine",
        "bucket384-owner-combine-early-forwarder",
    ),
)
def test_sm120_w4a8_eight_rank_p2p_split_and_cuda_graph_replay(
    tokens_by_rank: tuple[int, ...],
    skewed_routing: bool,
    knobs: dict | None,
    owner_combine: bool | None,
    monkeypatch,
) -> None:
    """EP8 on two NUMA nodes runs p2p_split (same-NUMA P2P + NCCL GIN).

    Buckets from 128 rows use the chunked cross-NUMA dispatch, smaller ones
    the span dispatch; both share one control region. ``owner_combine``
    forces the forwarder-side owner combine (owner-grouped BF16 output); with
    K2 tail reclaim the N128 bucket forks the forwarder early on K2's Green
    Context."""

    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 8:
        pytest.skip("requires exactly eight ranks")
    if owner_combine is not None:
        monkeypatch.setenv("MEGAMOE_XNUMA_OWNER_COMBINE", "1" if owner_combine else "0")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # Skewed routing sends every route to experts 0-7, owned by ranks 0-3
    # (one NUMA node); the other node's owners receive zero-count records.
    problem = _problem(
        rank,
        world_size,
        tokens=tokens_by_rank[rank],
        capacity=4096,
        skewed_routing=skewed_routing,
        experts=16,
    )
    small = _problem(
        rank, world_size, tokens=7, capacity=4096, experts=16, seed_offset=23
    )["inputs"]
    layer = _make_layer(rank, world_size, problem, knobs=knobs)
    bucket = max(tokens_by_rank)
    try:
        eager_outputs = []
        for _ in range(2):
            layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=bucket)
            eager_outputs.append(layer.compute_staged(output=None).clone())
        eager0, eager1 = eager_outputs
        torch.cuda.synchronize()
        dist.barrier()
        workspace = layer._workspace
        compiled_bucket = workspace._compile_bucket
        topology = workspace._topology
        expected_backend = (
            "p2p_split" if topology.cross_numa_peer_count else "p2p_direct"
        )
        assert workspace._comm_backend == expected_backend
        if expected_backend == "p2p_split":
            from moe_sm120_mxfp4mxfp8_split.heuristic import select_xnuma_chunks

            execution = workspace._executions[compiled_bucket]
            layout = execution.xnuma.layout
            assert layout.chunks == select_xnuma_chunks(
                compiled_bucket,
                world_size,
                layout.n_cross,
                layout.experts_per_rank,
            )
            if owner_combine is not None:
                assert layout.ocomb == owner_combine
            if knobs and knobs.get("k2_tail_reclaim"):
                assert execution.spec.kernel.k2_tail_reclaim
        torch.testing.assert_close(eager0, eager1, atol=0.0, rtol=0.0)

        global_problem = _global_weight_problem(problem)
        reference = (
            _torch_reference(global_problem)
            if tokens_by_rank[rank]
            else torch.empty_like(problem["inputs"].hidden_states, dtype=torch.float32)
        )
        rel_l2 = (eager0.float() - reference).norm() / reference.norm().clamp_min(1e-6)
        assert rel_l2.item() < 0.03, f"rank {rank} rel_l2={rel_l2.item():.5f}"

        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.stage_inputs(problem["inputs"], compile_tokens_per_rank=bucket)
            captured = layer.compute_staged(output=None)
        dist.barrier()
        replays = []
        replay_count = int(os.environ.get("FLASHINFER_MEGAMOE_REPLAY_ITERS", "16"))
        for index in range(replay_count):
            if index == replay_count // 2:
                # Another bucket shares the cross-NUMA control region and
                # epoch; graph replay must continue from its epoch.
                layer.stage_inputs(small, compile_tokens_per_rank=7)
                layer.compute_staged(output=None)
            graph.replay()
            replays.append(captured.clone())
        torch.cuda.synchronize()
        dist.barrier()
        assert set(workspace._storages) == {7, compiled_bucket}
        for replay in replays:
            torch.testing.assert_close(replays[0], replay, atol=0.0, rtol=0.0)
        torch.testing.assert_close(eager0, replays[0], atol=0.0, rtol=0.0)
    finally:
        layer.destroy()
