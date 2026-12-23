from dataclasses import asdict, replace

import pytest
import torch

from flashinfer.autotuner import autotune
from flashinfer.fused_moe import (
    ClampedReLU2,
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    ColonelsTactic,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    ReLU2,
    RoutingConfig,
    RoutingInputMode,
    RoutingMethodType,
    SwiGLU,
    get_colonels_tactics,
)
from flashinfer.fused_moe.api import (
    GELU,
    BackendOptions,
    GeGLU,
    GeGLUTanh,
    Identity,
    ReLU,
    SiLU,
    SiTU,
    SwiGLUStep,
)
from flashinfer.fused_moe.backends.colonels.catalog import (
    get_fused_moe_configs,
    kernel_config_permutations,
)
from flashinfer.fused_moe.backends.colonels.prepare import interleave_gate_up
from flashinfer.utils import get_compute_capability


def _arch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = get_compute_capability(device)
    arch = major * 10 + minor
    if arch not in (90, 103):
        pytest.skip("Colonels requires SM90 or SM103")
    return arch


def _reference(x, w1, w2, ids, weights, activation, *, offset=0, shared=0, factor=1.0):
    result = torch.zeros_like(x, dtype=torch.float32)
    local = w1.shape[0] - shared
    for e in range(w1.shape[0]):
        z = x.float() @ w1[e].float().T
        if isinstance(activation, SwiGLU):
            up, gate = z.chunk(2, dim=-1)
            hidden = up * torch.nn.functional.silu(gate)
        else:
            hidden = torch.relu(z)
            if isinstance(activation, ClampedReLU2):
                hidden = activation.limit * torch.tanh(hidden / activation.limit)
            hidden = hidden.square()
        y = hidden @ w2[e].float().T
        route = (
            ((ids == e + offset) * weights).sum(dim=1) * factor if e < local else 1.0
        )
        result += y * (route[:, None] if isinstance(route, torch.Tensor) else route)
    return result.to(torch.bfloat16)


def _case(
    tactic,
    activation=None,
    *,
    m=9,
    h=1024,
    k=2,
    local=5,
    offset=0,
    shared=0,
    i=256,
):
    _arch()
    activation = SwiGLU() if activation is None else activation
    torch.manual_seed(731)
    global_e = local + offset + (3 if offset else 0)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16) * 0.08
    w1 = (
        torch.randn(
            local + shared,
            i * (2 if activation.is_gated else 1),
            h,
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 0.05
    )
    # Deliberately asymmetric halves detect a gate/up swap.
    if activation.is_gated:
        w1[:, :i] *= 2
    elif isinstance(activation, ClampedReLU2):
        w1 *= 4  # Exercise values where the soft clamp changes the result materially.
    w2 = torch.randn(local + shared, h, i, device="cuda", dtype=torch.bfloat16) * 0.05
    ids = torch.topk(torch.rand(m, global_e, device="cuda"), k, dim=-1).indices.int()
    weights = torch.softmax(torch.randn(m, k, device="cuda"), dim=-1) * 1.7
    tactics = (
        tuple(replace(tactic, stages=s) for s in range(1, 8))
        if tactic.variant.startswith("bf16_sm100")
        else (tactic,)
    )
    allowed = set(get_colonels_tactics(_arch(), activation=activation))
    tactics = tuple(t for t in tactics if t in allowed)
    assert tactics
    backend = ColonelsBf16Config(tactics=tactics)
    config = MoEConfig(
        quant=QuantConfig(),
        routing=RoutingConfig(num_experts=global_e, top_k=k, routed_scaling_factor=1.7),
        experts=ExpertConfig(
            i,
            local_num_experts=local,
            local_expert_offset=offset,
            num_fused_shared_experts=shared,
        ),
        activation=activation,
        backend=BackendOptions(candidates=(backend,)),
    )
    pack = MoEWeightPack()
    pack.prepare_for(
        "colonels_bf16",
        backend.prepare_weights(
            w1,
            w2,
            num_local_experts=local + shared,
            hidden_size=h,
            intermediate_size=i,
            activation=activation,
        ),
    )
    act = MoEActivationPack(x, None, ids, weights)
    layer = MoELayer(config)
    reference = _reference(
        x, w1, w2, ids, weights, activation, offset=offset, shared=shared, factor=1.0
    )
    return layer, act, pack, reference, (w1, w2)


def test_weight_order_and_repr():
    w = torch.cat(
        (torch.full((2, 128, 128), 3.0), torch.full((2, 128, 128), 7.0)), dim=1
    )
    prepared = interleave_gate_up(w, 8)
    assert torch.all(prepared[:, :8] == 7)
    assert torch.all(prepared[:, 8:16] == 3)
    import flashinfer.fused_moe.api as api

    for value in (
        ClampedReLU2(0.7),
        ColonelsBf16Config(tactics=(ColonelsTactic(),)),
        ColonelsFp8BlockConfig(),
    ):
        assert eval(repr(value), vars(api)) == value


def _bf16_tactic(variant, activation):
    arch = _arch()
    if variant != "bf16_gemv" and ("sm100" in variant) != (arch == 103):
        pytest.skip("Other GPU architecture")
    return ColonelsTactic(
        variant=variant,
        block_n=0
        if "gmem" in variant
        else 32
        if variant in ("bf16", "bf16_persistent") and not activation.is_gated
        else 64,
        warp_n=8 if arch == 90 and variant != "bf16_gemv" else 4,
        stages=2,
    )


@pytest.mark.parametrize(
    "variant",
    [
        "bf16_sm100_persistent",
        "bf16_sm100_gmem_persistent",
        "bf16_gemv",
        "bf16",
        "bf16_persistent",
    ],
)
@pytest.mark.parametrize("activation", [SwiGLU(), ReLU2(), ClampedReLU2(0.7)])
def test_bf16_families(variant, activation):
    tactic = _bf16_tactic(variant, activation)
    layer, act, pack, reference, _ = _case(tactic, activation)
    actual = layer(act, pack)
    torch.testing.assert_close(actual, reference, rtol=0.05, atol=0.002)
    actual.fill_(float("nan"))
    assert layer(replace(act, output=actual), pack) is actual
    torch.testing.assert_close(actual, reference, rtol=0.05, atol=0.002)


def test_invalid_output_buffer():
    layer, act, pack, _, _ = _case(ColonelsTactic(variant="bf16_gemv", stages=2))
    x = act.hidden_states_q
    for invalid in (
        x[:1],
        x.float(),
        x.cpu(),
        x.T.contiguous().T,
        x.new_empty(x.numel() + 1)[1:].view_as(x),
    ):
        with pytest.raises(ValueError, match="output must be a contiguous"):
            layer(replace(act, output=invalid), pack)
    with pytest.raises(ValueError, match="alias"):
        layer(replace(act, output=x), pack)


@pytest.mark.parametrize("activation", [ReLU2(), SwiGLU()])
def test_sm103_default_hidden_tail(activation):
    if _arch() != 103:
        pytest.skip("SM103 required")
    layer, act, pack, reference, _ = _case(ColonelsTactic(), activation, h=384)
    layer = MoELayer(
        replace(
            layer.config, backend=BackendOptions(candidates=(ColonelsBf16Config(),))
        )
    )
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)


@pytest.mark.parametrize("enable_pdl", [None, False, True])
@pytest.mark.parametrize(
    "m,variant,dtype",
    [
        (0, "bf16_sm100_persistent", torch.bfloat16),
        (1, "bf16_gemv", torch.bfloat16),
        (4, "bf16_gemv", torch.float32),
        (8, "bf16_sm100_persistent", torch.bfloat16),
        (16, "bf16_sm100_gmem_persistent", torch.float32),
        (64, "bf16_sm100_persistent", torch.bfloat16),
        (256, "bf16_sm100_persistent", torch.bfloat16),
        (257, "bf16_sm100_gmem_persistent", torch.float32),
        (2048, "bf16_sm100_persistent", torch.bfloat16),
        (256, "bf16", torch.float32),
        (257, "bf16_persistent", torch.bfloat16),
    ],
)
def test_routing_from_logits(m, variant, dtype, enable_pdl):
    hopper_gemm = variant in ("bf16", "bf16_persistent")
    tactic = ColonelsTactic(
        variant=variant,
        block_m=96 if hopper_gemm else 64,
        warp_n=8 if hopper_gemm else 4,
        block_n=0 if "gmem" in variant else 64,
        stages=2,
    )
    _check_logits_replay(tactic, m, dtype, enable_pdl, SwiGLU(), 256)


@pytest.mark.parametrize("activation", [ReLU2(), ClampedReLU2(0.7)])
@pytest.mark.parametrize(
    "tactic", [t for t in get_colonels_tactics(103, activation=ReLU2()) if t.is_paired]
)
def test_non_gated_pair(tactic, activation):
    # A partial final split and changing expert counts exercise both stripe counts.
    _check_logits_replay(tactic, 8, torch.float32, None, activation, 1152)


@pytest.mark.parametrize("m,k", [(8, 10), (16, 4)])
def test_bm8_pair_logits(m, k):
    tactic = ColonelsTactic(block_m=8, block_n=256, stages=6, clusters=2)
    _check_logits_replay(tactic, m, torch.float32, None, SwiGLU(), 1024, k=k)


@pytest.mark.parametrize(
    "tactic", [t for t in get_colonels_tactics(103) if t.is_paired]
)
def test_precomputed_pair(tactic):
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    layer, act, pack, reference, _ = _case(tactic, m=17, h=512, i=1024, local=16, k=4)
    runner = layer.runners[0]
    valid = runner.get_valid_tactics(runner.pack_inputs(act, pack), None)
    assert tuple(asdict(tactic).values()) in valid
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)


def _check_logits_replay(
    tactic, m, dtype, enable_pdl, activation, intermediate, *, k=8
):
    arch = _arch()
    if tactic.variant != "bf16_gemv" and ("sm100" in tactic.variant) != (arch == 103):
        pytest.skip("Other GPU architecture")
    e = 128
    layer, act, pack, _, source = _case(
        tactic, activation, m=m, h=512, local=e, k=k, i=intermediate
    )
    method = (
        RoutingMethodType.RenormalizeNaive
        if dtype == torch.bfloat16
        else RoutingMethodType.Renormalize
    )
    layer = MoELayer(
        replace(
            layer.config,
            routing=RoutingConfig(e, k, method),
            execution=replace(layer.config.execution, enable_pdl=enable_pdl),
        )
    )
    # Unique, exactly representable scores avoid ties at the top-k boundary.
    logits = torch.rand(m, e, device="cuda").argsort(-1).to(dtype) / 16
    act = MoEActivationPack(
        act.hidden_states_q,
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Capture a producer for the logits so replay exercises the PDL dependency.
        gate = torch.eye(e, device="cuda", dtype=dtype)
        actual = layer(replace(act, routing_logits=logits @ gate), pack)
        if m == 0:
            assert actual.shape == act.hidden_states_q.shape
            return
        # A PDL-aware consumer can start early, but must see every routed reduction.
        identity = torch.eye(actual.shape[-1], device=actual.device, dtype=actual.dtype)
        projected = actual @ identity
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = layer(replace(act, routing_logits=logits @ gate), pack)
            torch.mm(actual, identity, out=projected)
    torch.cuda.current_stream().wait_stream(stream)
    # Change the padded count between replays. A column shift alone only renames experts.
    for replay_logits in (logits[:1].roll(17, dims=1), logits.clone()):
        logits.copy_(replay_logits)
        graph.replay()
        torch.testing.assert_close(projected, actual, rtol=0, atol=0)
        scores, ids = logits.topk(k, dim=-1)
        weights = scores.float().softmax(-1).bfloat16().float()
        expected = _reference(act.hidden_states_q, *source, ids, weights, activation)
        torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.002)


@pytest.mark.parametrize(
    "m,e,variant,dtype",
    [
        (1, 240, "bf16_gemv", torch.float32),
        (4, 304, "bf16_gemv", torch.bfloat16),
        (8, 368, "bf16_sm100_persistent", torch.float32),
        (512, 432, "bf16_sm100_gmem_persistent", torch.bfloat16),
        (2048, 496, "bf16_sm100_persistent", torch.float32),
        (256, 256, "bf16", torch.float32),
        (512, 432, "bf16_persistent", torch.bfloat16),
    ],
)
def test_deepseek_single_group_logits(m, e, variant, dtype):
    routing = RoutingConfig(e, 9, RoutingMethodType.DeepSeekV3, 1, 1, 2.5)
    _check_sigmoid_bias_logits(m, variant, dtype, routing, ReLU2())


@pytest.mark.parametrize(
    "m,variant",
    [
        (5, "bf16_gemv"),
        (64, "bf16_sm100_persistent"),
        (64, "bf16"),
        (64, "bf16_persistent"),
    ],
)
def test_minimax2_logits(m, variant):
    routing = RoutingConfig(256, 10, RoutingMethodType.MiniMax2)
    _check_sigmoid_bias_logits(m, variant, torch.float32, routing, SwiGLU())


def _check_sigmoid_bias_logits(m, variant, dtype, routing, activation):
    e, k = routing.num_experts, routing.top_k
    tactic = _bf16_tactic(variant, activation)
    layer, act, pack, _, _ = _case(tactic, activation, m=m, h=512, local=e, k=k)
    layer = MoELayer(replace(layer.config, routing=routing))
    logits = torch.full((m, e), -8, device="cuda", dtype=dtype)
    # The bias promotes a low-scoring expert and displaces one of the top k.
    indices = torch.arange(k, device="cuda") + torch.arange(m, device="cuda")[:, None]
    logits.scatter_(
        1,
        indices % (e - 2),
        torch.linspace(-1, 1, k, device="cuda", dtype=dtype).expand(m, k),
    )
    bias_dtype = torch.bfloat16 if dtype == torch.float32 else torch.float32
    bias = torch.zeros(e, device="cuda", dtype=bias_dtype)
    bias[-1] = 1.0
    logits[:, -2:] = -1.5
    inputs = MoEActivationPack(
        act.hidden_states_q,
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
        routing_bias=bias,
    )
    layer(inputs, pack)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = layer(inputs, pack)
    for shift in (0, -1):
        bias.copy_(bias.roll(shift))
        graph.replay()
        probs = logits.float().sigmoid()
        ids = (probs + bias.float()).topk(k).indices
        w = probs.gather(1, ids)
        scale = routing.routed_scaling_factor or 1.0
        w = (w * scale / w.sum(-1, keepdim=True)).bfloat16().float()
        expected = layer(
            MoEActivationPack(act.hidden_states_q, None, ids.int(), w), pack
        )
        torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.002)
    # A row with zero sigmoid mass must not create NaN route weights.
    logits.fill_(-torch.inf)
    graph.replay()
    assert torch.count_nonzero(actual) == 0


def test_reject_unsupported_logits():
    layer, act, pack, _, _ = _case(ColonelsTactic(variant="bf16_gemv", stages=2))
    logits = torch.randn(9, 5, device="cuda")
    act = MoEActivationPack(
        act.hidden_states_q,
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
    )
    with pytest.raises(NotImplementedError, match="routing_input_mode"):
        layer(act, pack)
    routing = RoutingConfig(5, 2, RoutingMethodType.Renormalize)
    layer = MoELayer(replace(layer.config, routing=routing))
    with pytest.raises(NotImplementedError, match="routing_input_mode"):
        layer(replace(act, routing_bias=logits[0]), pack)
    routing = RoutingConfig(5, 2, RoutingMethodType.DeepSeekV3, 1, 1)
    layer = MoELayer(replace(layer.config, routing=routing))
    with pytest.raises(NotImplementedError, match="routing_input_mode"):
        layer(act, pack)
    grouped = MoELayer(replace(layer.config, routing=replace(routing, n_group=5)))
    with pytest.raises(NotImplementedError, match="routing_input_mode"):
        grouped(replace(act, routing_bias=logits[0]), pack)


@pytest.mark.parametrize("shared", [0, 1, 2])
def test_expert_parallel_shared_and_graph(shared):
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    layer, act, pack, reference, source = _case(
        ColonelsTactic(), offset=2, shared=shared
    )
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)
    act = replace(act, output=torch.empty_like(act.hidden_states_q))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(act, pack)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(act, pack)
        assert output is act.output
    torch.cuda.current_stream().wait_stream(stream)
    for shift in (0, 1, 3):
        act.topk_ids.copy_((act.topk_ids + shift) % layer.config.routing.num_experts)
        output.fill_(float("nan"))
        graph.replay()
        expected = _reference(
            act.hidden_states_q,
            *source,
            act.topk_ids,
            act.topk_weights,
            SwiGLU(),
            offset=2,
            shared=shared,
            factor=1.0,
        )
        torch.testing.assert_close(output, expected, rtol=0.05, atol=0.002)


@pytest.mark.parametrize("m", [16, 17])
def test_autotuning(m):
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    layer, act, pack, reference, _ = _case(ColonelsTactic(), m=m, i=16)
    layer = MoELayer(
        replace(
            layer.config, backend=BackendOptions(candidates=(ColonelsBf16Config(),))
        )
    )
    runner = layer.runners[0]
    assert runner.tactics == get_colonels_tactics(_arch())
    inputs = runner.pack_inputs(act, pack)
    assert runner.tuning_config_for(inputs).use_cuda_graph
    valid = runner.get_valid_tactics(inputs, None)
    if m > 16:
        # Only GEMV supports this narrow shape, so the cutoff leaves no tactics.
        assert not valid
        return
    gemv = ColonelsTactic(variant="bf16_gemv", block_n=16, up_block_k=256, stages=2)
    assert tuple(asdict(gemv).values()) in valid
    act = replace(act, output=torch.full_like(act.hidden_states_q, float("nan")))
    with autotune(True, tuning_buckets=(act.num_tokens,)):
        actual = layer(act, pack)
    assert actual is act.output
    torch.testing.assert_close(actual, reference, rtol=0.05, atol=0.002)
    assert layer.winner_backend == "colonels_bf16"


@pytest.mark.parametrize("shared", [0, 2])
def test_autotuning_routes(shared):
    tactic = ColonelsTactic(variant="bf16_gemv", block_n=16, up_block_k=256, stages=2)
    layer, act, pack, _, _ = _case(tactic, m=8, local=8, shared=shared)
    runner = layer.runners[0]
    # A balanced permutation makes an accidental round-robin replacement visible.
    ids = (torch.arange(16, dtype=torch.int32, device="cuda").view(8, 2) + 3) % 8
    shared_ids = torch.arange(8, 8 + shared, dtype=torch.int32, device="cuda")
    source = torch.cat((ids, shared_ids.expand(8, -1)), dim=1)
    act = replace(
        act, topk_ids=source, topk_weights=torch.ones_like(source, dtype=torch.float32)
    )
    inputs = runner.pack_inputs(act, pack)
    prepare = runner.tuning_config_for(inputs).inputs_pre_hook

    def profile(rows):
        tensors = [t.new_empty((rows, t.shape[1])) for t in inputs[:4]]
        prepared = prepare(tensors + inputs[4:])
        torch.testing.assert_close(prepared[2][:, 2:], shared_ids.expand(rows, -1))
        assert torch.all(prepared[3][:, :2] == 0.5)
        assert torch.all(prepared[3][:, 2:] == 1.0)
        return prepared[2][:, :2]

    torch.testing.assert_close(profile(4), ids[:4])
    torch.testing.assert_close(profile(8), ids)
    expanded = profile(16)
    assert not torch.equal(expanded[:8], expanded[8:])
    # Warmup can reuse the same buffer with identical dummy tokens.
    source[:, :2] = ids[0]
    sampled = profile(8)
    torch.testing.assert_close(profile(8), sampled)
    assert sampled.unique().numel() > 2
    assert torch.all((sampled >= 0) & (sampled < 8))
    assert torch.all(sampled[:, 0] != sampled[:, 1])
    torch.testing.assert_close(source[:, :2], ids[:1].expand(8, -1))


def test_catalogue_has_all_families():
    for arch in (90, 103):
        tactics = get_colonels_tactics(arch)
        expected = len(get_fused_moe_configs(arch, "bf16", SwiGLU())) + 2 * len(
            kernel_config_permutations("bf16_gemv")
        )
        assert len(tactics) == len(set(tactics)) == expected
        assert {t.variant for t in tactics} == (
            {"bf16", "bf16_persistent", "bf16_gemv"}
            if arch == 90
            else {"bf16_sm100_persistent", "bf16_sm100_gmem_persistent", "bf16_gemv"}
        )
        gemvs = [t for t in tactics if t.variant == "bf16_gemv"]
        assert len({t.compilation_parameters() for t in gemvs}) == 1
        assert {t.weight_eviction for t in gemvs} == {False, True}
        if arch == 103:
            gemms = [t for t in tactics if t.variant != "bf16_gemv"]
            assert {t.block_m for t in gemms} == {8, 64, 128, 256}
            assert {t.clusters for t in gemms} == {1, 2, 4}
            assert all(t.epilogue_warps == 4 for t in gemms if t.block_m == 8)
    fp8_tactics = get_colonels_tactics(90, fp8=True)
    assert min(t.stages for t in fp8_tactics) == 2
    assert max(t.block_m for t in fp8_tactics if t.warp_n == 4) == 32
    assert (
        len(fp8_tactics)
        == len(set(fp8_tactics))
        == len(get_fused_moe_configs(90, "fp8", SwiGLU()))
    )
    assert {t.variant for t in fp8_tactics} == {
        "w8a8",
        "w8a8_persistent",
    }


def test_hopper_gemm_shared_memory():
    bf16 = ColonelsTactic(variant="bf16", block_m=40, warp_n=8, stages=3)
    assert bf16 in get_colonels_tactics(90)
    assert replace(bf16, block_m=48) not in get_colonels_tactics(90)
    assert bf16 not in get_colonels_tactics(90, activation=ReLU2())

    # These tiles fit at small K, but their FP8 scales grow with K.
    for tactic in (
        ColonelsTactic(variant="w8a8", block_m=96, block_n=32, warp_n=8, stages=5),
        ColonelsTactic(variant="w8a8_persistent", block_m=112, warp_n=8, stages=2),
    ):
        assert tactic in get_colonels_tactics(90, fp8=True)
        assert tactic.supports_shape(768, 256, True)
        assert not tactic.supports_shape(4096, 256, True)


@pytest.mark.parametrize("arch", [90, 103])
@pytest.mark.parametrize("activation", [SwiGLU(), ReLU2(), ClampedReLU2(0.7)])
def test_catalogue_shared_activations(arch, activation):
    configs = get_fused_moe_configs(arch, "bf16", activation)
    assert configs
    assert min(c["stages"] for c in configs) == (2 if arch == 90 else 1)
    if arch == 90:
        assert max(c["block_m"] for c in configs if c["warp_n"] == 4) == 32
    assert all(config["gated"] == activation.is_gated for config in configs)
    tactics = get_colonels_tactics(arch, activation=activation)
    paired = {t for t in tactics if t.is_paired}
    if arch == 103:
        assert len(paired) == (6 if activation.is_gated else 5)
        assert {(t.block_m, t.block_n) for t in paired} == {
            (bm, bn)
            for bm in (8, 64, 128)
            for bn in (128, 256)
            if activation.is_gated or (bm, bn) != (128, 256)
        }
        assert all(t.clusters == 2 and t.red_store == (t.block_m != 8) for t in paired)
    else:
        assert not paired


@pytest.mark.parametrize(
    "activation",
    [
        GELU(),
        GeGLU(),
        GeGLUTanh(),
        Identity(),
        ReLU(),
        SiLU(),
        SiTU(),
        SwiGLUStep(),
        SwiGLU(alpha=2.0),
        SwiGLU(beta=1.0),
        SwiGLU(limit=7.0),
    ],
)
def test_unsupported_shared_activations(activation):
    with pytest.raises(NotImplementedError, match="Colonels"):
        get_fused_moe_configs(90, "bf16", activation)
    rows = 128 * (2 if activation.is_gated else 1)
    with pytest.raises(NotImplementedError, match="Colonels"):
        ColonelsBf16Config.prepare_weights(
            torch.empty(1, rows, 128, dtype=torch.bfloat16),
            torch.empty(1, 128, 128, dtype=torch.bfloat16),
            num_local_experts=1,
            hidden_size=128,
            intermediate_size=128,
            activation=activation,
        )


@pytest.mark.parametrize("m", [0, 1, 129, 1100])
def test_token_counts_and_masked_routes(m):
    arch = _arch()
    tactic = (
        ColonelsTactic()
        if arch == 103
        else ColonelsTactic(variant="bf16", warp_n=8, stages=2)
    )
    layer, act, pack, _, source = _case(tactic, m=m)
    if m:
        act.topk_ids[::2, 0] = -1
        act.topk_ids[::3, 1] = 99
    expected = _reference(
        act.hidden_states_q,
        *source,
        act.topk_ids,
        act.topk_weights,
        SwiGLU(),
        factor=1.0,
    )
    output = torch.full_like(act.hidden_states_q, float("nan"))
    assert layer(replace(act, output=output), pack) is output
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.002)


def test_arbitrary_expert_map_and_multiple_packs():
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    layer, act, pack, _, source = _case(ColonelsTactic())
    mapping = torch.tensor([4, 1, -1, 0, 3], device="cuda", dtype=torch.int32)
    mapped = MoEWeightPack()
    mapped.prepare_for(
        "colonels_bf16",
        ColonelsBf16Config.prepare_weights(
            *source,
            num_local_experts=5,
            hidden_size=1024,
            intermediate_size=256,
            expert_map=mapping,
        ),
    )
    for selected in (mapped, pack, mapped):
        ids = mapping[act.topk_ids.long()] if selected is mapped else act.topk_ids
        expected = _reference(
            act.hidden_states_q, *source, ids, act.topk_weights, SwiGLU(), factor=1.0
        )
        with autotune(True):
            actual = layer(act, selected)
        torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.002)


def _fp8_case(tactic, m=9):
    _, act, _, reference, source = _case(
        ColonelsTactic(variant="bf16", warp_n=8, stages=2), m=m
    )
    backend = ColonelsFp8BlockConfig(tactics=(tactic,))
    weights = backend.prepare_weights(
        *source, num_local_experts=5, hidden_size=1024, intermediate_size=256
    )
    x, scale = backend.prepare_activations(act.hidden_states_q)
    config = MoEConfig(
        RoutingConfig(5, 2, routed_scaling_factor=1.7),
        QuantConfig(QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
        ExpertConfig(256),
        backend=BackendOptions((backend,)),
    )
    pack = MoEWeightPack()
    pack.prepare_for("colonels_fp8_block", weights)
    quantized = MoEActivationPack(x, scale, act.topk_ids, act.topk_weights)
    return MoELayer(config), quantized, pack, reference, source


@pytest.mark.parametrize("persistent", [False, True])
def test_fp8_block(persistent):
    if _arch() != 90:
        pytest.skip("FP8 requires Hopper")
    tactic = ColonelsTactic(
        variant="w8a8_persistent" if persistent else "w8a8", warp_n=8, stages=2
    )
    layer, act, pack, expected, _ = _fp8_case(tactic)
    output = torch.empty_like(expected)
    actual = layer(replace(act, output=output), pack)
    assert actual is output
    torch.testing.assert_close(actual, expected, rtol=0.15, atol=0.01)


@pytest.mark.parametrize("variant", ["w8a8", "w8a8_persistent"])
@pytest.mark.parametrize(
    "method,dtype",
    [
        (RoutingMethodType.Renormalize, torch.float32),
        (RoutingMethodType.RenormalizeNaive, torch.bfloat16),
        (RoutingMethodType.DeepSeekV3, torch.float32),
        (RoutingMethodType.MiniMax2, torch.bfloat16),
    ],
)
def test_fp8_routing_from_logits(variant, method, dtype):
    if _arch() != 90:
        pytest.skip("FP8 requires Hopper")
    tactic = ColonelsTactic(variant=variant, block_m=96, warp_n=8, stages=2)
    layer, act, pack, _, _ = _fp8_case(tactic, m=257)
    biased = method in (RoutingMethodType.DeepSeekV3, RoutingMethodType.MiniMax2)
    routing = RoutingConfig(5, 2, method, routed_scaling_factor=1.7 if biased else 1.0)
    layer = MoELayer(replace(layer.config, routing=routing))
    logits = torch.rand(act.num_tokens, 5, device="cuda").argsort(-1).to(dtype) - 2
    bias = torch.tensor([0.5, 0, 0, 0, 0], device="cuda") if biased else None
    inputs = MoEActivationPack(
        act.hidden_states_q,
        act.hidden_states_scale,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
        routing_bias=bias,
    )
    layer(inputs, pack)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = layer(inputs, pack)
    for scores in (logits[:1].roll(1, dims=1), logits.clone()):
        logits.copy_(scores)
        graph.replay()
        if biased:
            probs = logits.float().sigmoid()
            ids = (probs + bias).topk(2).indices
            weights = probs.gather(1, ids)
            weights = weights * 1.7 / weights.sum(-1, keepdim=True)
        else:
            values, ids = logits.float().topk(2)
            weights = values.softmax(-1)
        # Keep the FP8 math fixed and compare with independently selected routes.
        expected = layer(
            replace(act, topk_ids=ids.int(), topk_weights=weights.bfloat16().float()),
            pack,
        )
        torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.002)


@pytest.mark.parametrize(
    "enable_pdl,m,expected_edges",
    [(None, 1, 1), (None, 9, 2), (False, 9, 0), (True, 9, 2)],
)
@pytest.mark.parametrize(
    "variant",
    [
        "bf16",
        "bf16_persistent",
        "w8a8",
        "w8a8_persistent",
        "bf16_sm100_persistent",
        "bf16_sm100_gmem_persistent",
    ],
)
def test_precomputed_pdl_graph(variant, enable_pdl, m, expected_edges):
    arch = _arch()
    if ("sm100" in variant) != (arch == 103):
        pytest.skip("Other GPU architecture")
    from tests.moe.test_cake_warp_decode_pdl_gpu import _graph_edges

    tactic = (
        ColonelsTactic(variant=variant, block_n=0 if "gmem" in variant else 64)
        if arch == 103
        else ColonelsTactic(variant=variant, warp_n=8, stages=2)
    )
    fp8 = variant.startswith("w8a8")
    make_case = _fp8_case if fp8 else _case
    layer, act, pack, expected, _ = make_case(tactic, m=m)
    config = layer.config
    layer = MoELayer(
        replace(config, execution=replace(config.execution, enable_pdl=enable_pdl))
    )
    act = replace(act, output=torch.empty_like(expected))
    layer(act, pack)
    inspect = hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph")
    graph = torch.cuda.CUDAGraph(keep_graph=True) if inspect else torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Exercise both a graph starting with sort and one with a producer.
        ids = act.topk_ids if m == 1 else act.topk_ids + 0
        out = layer(replace(act, topk_ids=ids), pack)
    if inspect:
        edges = [
            (src, dst)
            for src, dst, kind in _graph_edges(graph.raw_cuda_graph())
            if kind == 1
        ]
        assert len(edges) == expected_edges
        if expected_edges == 2:
            # A transpose or memset between sort and GEMM would break the chain.
            assert {src for src, _ in edges} & {dst for _, dst in edges}
        graph.instantiate()
    graph.replay()
    torch.testing.assert_close(
        out, expected, rtol=0.15 if fp8 else 0.05, atol=0.01 if fp8 else 0.002
    )
    if fp8:
        # Replay must read updated scales and agree with the contiguous fallback.
        act.hidden_states_scale.mul_(0.5)
        graph.replay()
        external = replace(
            act, hidden_states_scale=act.hidden_states_scale.contiguous(), output=None
        )
        torch.testing.assert_close(out, layer(external, pack), rtol=0.05, atol=0.002)
    act.topk_ids.fill_(-1)
    out.fill_(float("nan"))
    graph.replay()
    assert torch.count_nonzero(out) == 0


def test_fp8_preparation():
    torch.manual_seed(20)
    w1 = torch.randn(2, 512, 256, dtype=torch.bfloat16)
    w2 = torch.randn(2, 256, 256, dtype=torch.bfloat16)
    from flashinfer.fused_moe.backends.colonels.prepare import quantize_weights

    q1, s1 = quantize_weights(w1)
    q2, s2 = quantize_weights(w2)
    kwargs = dict(num_local_experts=2, hidden_size=256, intermediate_size=256)
    from_bf16 = ColonelsFp8BlockConfig.prepare_weights(w1, w2, **kwargs)
    from_fp8 = ColonelsFp8BlockConfig.prepare_weights(
        q1, q2, w1_scale=s1, w2_scale=s2, **kwargs
    )
    for name in ("w1", "w2", "w1_scale", "w2_scale"):
        torch.testing.assert_close(
            from_bf16[name].float(), from_fp8[name].float(), rtol=0, atol=0
        )
    x = torch.randn(7, 256, dtype=torch.bfloat16)
    q, scale = ColonelsFp8BlockConfig.prepare_activations(x)
    assert scale.shape == (2, 7)
    assert scale.T.is_contiguous()
    torch.testing.assert_close(
        q.float() * scale.T.repeat_interleave(128, dim=1),
        x.float(),
        rtol=0.065,
        atol=0.01,
    )
    q, scale = ColonelsFp8BlockConfig.prepare_activations(x[:0])
    assert q.shape == (0, 256) and scale.shape == (2, 0)


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), 1e-80, 1e80])
def test_invalid_clamp(limit):
    with pytest.raises(ValueError):
        ClampedReLU2(limit)


def test_direct_launch_buffers():
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    from flashinfer.fused_moe.backends.colonels.runtime import launch

    tactic = ColonelsTactic()
    layer, act, pack, reference, _ = _case(tactic)
    layer(act, pack)
    runner = layer.runners[0]
    ids, weights = runner._routes(act.topk_ids, act.topk_weights, runner._empty)
    routing = runner._workspace(*act.hidden_states_q.shape).sort(ids, weights, 5, 64)
    view = pack.get_view("colonels_bf16")
    output = torch.full_like(act.hidden_states_q, float("nan"))
    args = (tactic, 0, act.hidden_states_q, view["w1"], view["w2"], routing, weights)
    assert launch(*args, output)
    torch.testing.assert_close(output, reference, rtol=0.05, atol=0.002)
    assert launch(*args, output, zero_output=False)
    torch.testing.assert_close(output, reference * 2, rtol=0.05, atol=0.004)
    with pytest.raises(ValueError, match="alias"):
        launch(*args, act.hidden_states_q)
    flags = torch.zeros(100, dtype=torch.int32, device="cuda")
    with pytest.raises(Exception, match="Completion flags"):
        launch(*args, output, experts_done=flags)


@pytest.mark.parametrize(
    "updates",
    [
        dict(red_store=True),
        dict(block_m=8),
        dict(variant="bf16_sm100_gmem_persistent", block_m=8, block_n=0, clusters=2),
        dict(
            variant="bf16_sm100_gmem_persistent",
            block_n=0,
            clusters=2,
            weight_eviction=True,
            epilogue_warps=8,
        ),
        dict(
            variant="bf16_sm100_gmem_persistent",
            block_m=256,
            block_n=0,
            clusters=4,
            cluster_fallback=True,
        ),
    ],
)
def test_kernel_options(updates):
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    tactic = replace(ColonelsTactic(), **updates)
    layer, act, pack, reference, _ = _case(tactic, ReLU2(), i=512, h=384, m=257)
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)


@pytest.mark.parametrize("intermediate", [256, 384, 512])
def test_gmem_down_tile_reuse(intermediate):
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    # Four, six and eight K tiles exercise sweeps shorter than, equal to and
    # longer than the six-stage ring. The final output tile is partial.
    tactic = ColonelsTactic(
        variant="bf16_sm100_gmem_persistent",
        block_m=256,
        block_n=0,
        clusters=4,
        cluster_fallback=True,
        stages=6,
    )
    layer, act, pack, reference, _ = _case(
        tactic, SwiGLU(), i=intermediate, h=1152, m=5377
    )
    runner = layer.runners[0]
    output = runner.forward(
        runner.pack_inputs(act, pack), tactic=tuple(asdict(tactic).values())
    )
    torch.testing.assert_close(output, reference, rtol=0.05, atol=0.002)


def test_precomputed_shared_slots_and_unpacked_weights():
    tactic = (
        ColonelsTactic()
        if _arch() == 103
        else ColonelsTactic(variant="bf16_persistent", warp_n=8, stages=2)
    )
    layer, act, pack, _, source = _case(tactic, shared=2)
    global_e = layer.config.routing.num_experts
    shared_ids = torch.arange(global_e, global_e + 2, device="cuda", dtype=torch.int32)
    ids = torch.cat((act.topk_ids, shared_ids.expand(act.num_tokens, -1)), dim=1)
    weights = torch.cat(
        (act.topk_weights, torch.ones_like(ids[:, :2], dtype=torch.float32)), dim=1
    )
    packed = MoEActivationPack(
        act.hidden_states_q,
        None,
        ids,
        weights.bfloat16(),
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )
    assert layer.runners[0].pack_inputs(packed, pack)[3] is packed.topk_weights
    expected = _reference(
        act.hidden_states_q,
        *source,
        ids[:, :2],
        weights[:, :2].bfloat16().float(),
        SwiGLU(),
        shared=2,
    )
    with autotune(True):
        actual = layer(packed, pack)
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.002)


@pytest.mark.parametrize("activation", [SwiGLU(), ReLU2(), ClampedReLU2()])
def test_gemv_narrow_intermediate(activation):
    _arch()
    tactic = ColonelsTactic(variant="bf16_gemv", block_n=16, up_block_k=256, stages=2)
    layer, act, pack, reference, _ = _case(tactic, activation, i=16, m=1)
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)


def test_hopper_completion_flags():
    if _arch() != 90:
        pytest.skip("Completion protocol requires Hopper")
    from flashinfer.fused_moe.backends.colonels.runtime import launch

    tactic = ColonelsTactic(variant="bf16_persistent", block_n=32, warp_n=8, stages=2)
    layer, act, pack, reference, _ = _case(tactic)
    layer(act, pack)
    runner = layer.runners[0]
    routing = runner._workspace(*act.hidden_states_q.shape).sort(
        act.topk_ids, act.topk_weights, 5, tactic.block_m
    )
    view = pack.get_view("colonels_bf16")
    splits = view["w1"].shape[1] // (tactic.block_n * tactic.warp_n)
    flags = torch.zeros(
        act.topk_ids.numel() * splits + 1, dtype=torch.int32, device="cuda"
    )
    output = torch.empty_like(act.hidden_states_q)
    assert launch(
        tactic,
        0,
        act.hidden_states_q,
        view["w1"],
        view["w2"],
        routing,
        act.topk_weights,
        output,
        experts_done=flags,
    )
    torch.testing.assert_close(output, reference, rtol=0.05, atol=0.002)
    assert (flags == 1).all()


def _routing_workspace(weights, experts, *block_sizes):
    from flashinfer.fused_moe.backends.colonels.runtime import Workspace

    m, k = weights.shape
    return Workspace(m, 128, 128, experts, k, block_sizes, weights.device, False)


def test_shared_routing_buffers():
    # 120 routes to one expert need 15, 2, 1 tiles and 120, 160, 128 slots.
    workspace = _routing_workspace(torch.empty(120, 1, device="cpu"), 1, 8, 80, 128)
    buffers = workspace.routing[8]
    for block_m in (80, 128):
        for name, buffer in buffers.items():
            assert workspace.routing[block_m][name].data_ptr() == buffer.data_ptr()
    assert buffers["out_tile_idx_to_expert_idx"].numel() == 15
    assert buffers["out_tile_idx_to_mn_limit"].numel() == 15
    assert buffers["out_permuted_idx_to_expanded_idx"].numel() == 160


def test_shared_routing_graph_replay():
    _arch()
    ids = torch.zeros(129, 1, dtype=torch.int32, device="cuda")
    weights = torch.ones_like(ids, dtype=torch.float32)
    workspace = _routing_workspace(weights, 2, 8, 128)
    workspace.sort(ids, weights, 2, 8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        routes, experts, padded = workspace.sort(ids, weights, 2, 8)

    # Overwrite the same storage with another tile size between replays.
    for expert in (0, 1):
        ids.fill_(1 - expert)
        workspace.sort(ids[:1], weights[:1], 2, 128)
        ids.fill_(expert)
        graph.replay()
        assert padded.item() == 136
        assert (experts[:17] == expert).all()
        torch.testing.assert_close(
            routes[:129].sort().values,
            torch.arange(129, device="cuda", dtype=ids.dtype),
        )


@pytest.mark.parametrize("block_m", [8, 24, 48, 80])
def test_non_power_of_two_sort_padding(block_m):
    _arch()
    ids = torch.tensor(
        [[0, 1], [1, -1], [0, 2], [2, 1]], device="cuda", dtype=torch.int32
    )
    weights = torch.ones_like(ids, dtype=torch.float32)
    workspace = _routing_workspace(weights, 3, block_m)
    sorted_ids, experts, padded = workspace.sort(ids, weights, 3, block_m)
    padded = padded.item()
    assert padded == 3 * block_m
    seen = []
    for tile in range(padded // block_m):
        expert = experts[tile].item()
        routes = sorted_ids[tile * block_m : (tile + 1) * block_m]
        live = routes[routes < ids.numel()].long()
        assert (ids.flatten()[live] == expert).all()
        seen.extend(live.tolist())
    assert sorted(seen) == [0, 1, 2, 4, 5, 6, 7]


@pytest.mark.parametrize("m,e", [(1, 576), (2, 1024), (8, 128), (64, 128), (2048, 128)])
def test_logits_sort_padding(m, e):
    if _arch() != 103:
        pytest.skip("Blackwell routing")
    k, block_m = 8, 64
    logits = torch.randn(m, e, device="cuda")
    weights = torch.empty(m, k, dtype=torch.bfloat16, device="cuda")
    workspace = _routing_workspace(weights, e, block_m)
    workspace.routing[block_m]["out_permuted_idx_to_expanded_idx"].fill_(-1)
    sorted_ids, experts, padded = workspace.route(logits, weights, block_m)
    routes = sorted_ids[: padded.item()]
    assert ((routes >= 0) & (routes <= m * k)).all()
    live = routes < m * k
    torch.testing.assert_close(
        routes[live].sort().values,
        torch.arange(m * k, device="cuda", dtype=torch.int32),
    )
    ids = logits.topk(k).indices
    tile_ids = experts.repeat_interleave(block_m)[: routes.numel()]
    assert (tile_ids[live] == ids.flatten()[routes[live].long()]).all()


def test_explicit_gemv_larger_batch():
    _arch()
    tactic = ColonelsTactic(variant="bf16_gemv", block_n=32, up_block_k=512, stages=2)
    layer, act, pack, expected, _ = _case(tactic, m=17)
    torch.testing.assert_close(layer(act, pack), expected, rtol=0.05, atol=0.002)


@pytest.mark.parametrize("shared", [0, 2])
def test_more_routes_than_local_experts(shared):
    if _arch() != 103:
        pytest.skip("Blackwell tactic")
    layer, act, pack, expected, _ = _case(
        ColonelsTactic(), local=1, offset=2, shared=shared
    )
    torch.testing.assert_close(layer(act, pack), expected, rtol=0.05, atol=0.002)


@pytest.mark.parametrize("m,k", [(4369, 15), (8191, 17)])
def test_gemv_route_grid(m, k):
    # Exactly 65,535 routes, then three grids with a partial last grid.
    tactic = ColonelsTactic(variant="bf16_gemv", stages=2)
    layer, act, pack, reference, _ = _case(tactic, m=m, h=128, i=64, k=k, local=k + 1)
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)


# At 65,536 routes the second grid processes just the last token.
@pytest.mark.parametrize("m,k", [(4, 2), (8192, 8)])
@pytest.mark.parametrize("evict", [False, True])
def test_gemv_graph_and_direct_accumulation(evict, m, k):
    _arch()
    tactic = ColonelsTactic(
        variant="bf16_gemv",
        stages=2,
        block_n=64,
        up_block_k=64,
        block_k=32,
        down_block_n=128,
        weight_eviction=evict,
    )
    layer, act, pack, reference, _ = _case(
        tactic, h=192, i=192, m=m, k=k, local=max(5, k)
    )
    torch.testing.assert_close(layer(act, pack), reference, rtol=0.05, atol=0.002)
    act = replace(act, output=torch.empty_like(act.hidden_states_q))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = layer(act, pack)
    assert output is act.output
    graph.replay()
    torch.testing.assert_close(output, reference, rtol=0.05, atol=0.002)
    launch = layer.runners[0].runtime.launch
    view = pack.get_view("colonels_bf16")
    unused = torch.empty(1, device="cuda", dtype=torch.int32)
    args = (
        tactic,
        0,
        act.hidden_states_q,
        view["w1"],
        view["w2"],
        (act.topk_ids, unused, unused),
        act.topk_weights,
        output,
    )
    assert launch(*args, zero_output=False)
    torch.testing.assert_close(output, reference * 2, rtol=0.05, atol=0.004)
    with pytest.raises(Exception, match="scratch"):
        launch(*args, scratch=output.new_empty(act.topk_ids.numel() * 192 - 1))
    act.topk_ids.fill_(-1)
    output.fill_(float("nan"))
    graph.replay()
    assert torch.count_nonzero(output) == 0


def test_tile_geometry():
    gemv = ColonelsTactic(variant="bf16_gemv", stages=2, up_block_k=64, block_k=128)
    assert gemv.supports_shape(384, 128, True)
    assert not gemv.supports_shape(192, 128, True)
    assert not replace(gemv, block_n=32, up_block_k=512).supports_shape(768, 128, True)
    gmem = ColonelsTactic(variant="bf16_sm100_gmem_persistent", block_n=0, clusters=4)
    assert gmem.supports_shape(384, 512, True)
    assert not gmem.supports_shape(384, 512, False)
    assert not gmem.supports_shape(320, 512, True)
    paired = ColonelsTactic(block_m=8, block_n=128, stages=6, clusters=2)
    assert paired.supports_shape(384, 512, True)
    assert not paired.supports_shape(384, 384, True)
    assert not paired.supports_shape(384, 576, True)
    assert paired.supports_shape(384, 512, False)
    assert not paired.supports_shape(384, 384, False)
