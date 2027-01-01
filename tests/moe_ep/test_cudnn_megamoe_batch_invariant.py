# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Compare public MegaMoE rollout with cuDNN across batches and EP ranks."""

from contextlib import contextmanager
from dataclasses import replace
import json
import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.comm.test_helpers.distributed import gpu_cases

from ._megamoe_bi_helpers import (
    assert_bits,
    assert_collectively,
    fail_stop_distributed,
    require_cuda,
)

pytestmark = [pytest.mark.gpu, pytest.mark.megamoe_bi]

# cuDNN weight and activation formats, in that order.
_FORMATS = {
    "bf16": ("bf16", "bf16"),
    "nvfp4": ("nvfp4", "nvfp4"),
    "mxfp4": ("mxfp4", "mxfp4"),
    "mxfp4_mxfp8": ("mxfp4", "mxfp8"),
    "mxfp8_e4m3": ("mxfp8", "mxfp8"),
    "mxfp8_e5m2": ("mxfp8_e5m2", "mxfp8_e5m2"),
    "w4a16": ("nvfp4", "bf16"),
    "w8a16_e4m3": ("mxfp8", "bf16"),
    "w8a16_e5m2": ("mxfp8_e5m2", "bf16"),
}
_POINTWISE = {
    f"bf16_{activation}_{output}": (activation, act_func, scale, output)
    for activation, act_func, scale in (
        ("identity", "identity", None),
        ("relu2", "srelu", None),
        ("clamped_relu2", "tanh_clamp_srelu_act", 16.0),
    )
    for output in ("bf16", "fp32")
}
_HIDDEN = 512
_INTERMEDIATE = 256
_CAPACITY = 257
_LOCAL_EXPERTS = 4
_TOP_K = 3
_CLAMP = 2.5


def _require_support(kind):
    require_cuda()
    if kind == "mxfp4" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("MXFP4 activations require SM107")
    import cutlass

    cuda = (cutlass.CUDA_VERSION.major, cutlass.CUDA_VERSION.minor)
    if kind == "w4a16" and cuda < (13, 2):
        pytest.skip("W4A16 requires CUDA 13.2 or newer")
    if kind.startswith("w8a16") and cuda < (13, 0):
        pytest.skip("W8A16 requires CUDA 13 or newer")


@pytest.fixture
def single_rank(kind, monkeypatch):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("single-rank test")
    _require_support(kind)
    monkeypatch.setenv("MEGA_NO_DIST", "1")


def _kernel_config(kind, early):
    from flashinfer import moe_ep

    common = dict(
        intermediate_size=_INTERMEDIATE,
        top_k=_TOP_K,
        batch_invariant=True,
        gate_up_clamp=_CLAMP,
    )
    if kind in _POINTWISE:
        activation, _, scale, output = _POINTWISE[kind]
        common.update(
            gate_up_clamp=None,
            activation=activation,
            tanh_clamp_scale=scale,
            output_dtype=output,
        )
        kind = "bf16"
    if kind.startswith("w8a16"):
        return moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            **common, kind="bf16_mxfp8_" + kind.removeprefix("w8a16_")
        )
    common["apply_routing_weights_before_fc2"] = early
    if kind == "bf16":
        return moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig(**common)
    if kind == "w4a16":
        return moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
    if kind == "mxfp4":
        return moe_ep.Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
    rubin = torch.cuda.get_device_capability() == (10, 7)
    if kind == "nvfp4":
        config = (
            moe_ep.Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
            if rubin
            else moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        )
    elif kind == "mxfp4_mxfp8":
        config = (
            moe_ep.Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
            if rubin
            else moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        )
    else:
        common["kind"] = kind
        config = (
            moe_ep.Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
            if rubin
            else moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
        )
    return config(**common)


def _reference_config(kind, early, group):
    import cudnn

    path = dict(gate_up_clamp=_CLAMP)
    if kind in _POINTWISE:
        _, act_func, scale, output = _POINTWISE[kind]
        path = dict(
            act_func=act_func,
            tanh_clamp_scale=scale,
            output_format=cudnn.MoeFormat(output),
        )
        kind = "bf16"
    weight, activation = _FORMATS[kind]
    return cudnn.MoeEpConfig(
        model=cudnn.MoeEpModelConfig(
            num_experts=_LOCAL_EXPERTS * (group.size() if group is not None else 1),
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            top_k=_TOP_K,
        ),
        parallel=cudnn.MoeEpParallelConfig(
            ep_group=group, max_tokens_per_rank=_CAPACITY
        ),
        data_path=cudnn.MoeEpDataPathConfig(
            operand_format=cudnn.MoeFormat(weight),
            activation_format=cudnn.MoeFormat(activation),
            apply_topk_in_fc1=early,
            **path,
        ),
        batch_invariant=True,
    )


def _operand(shape, fmt, generator):
    options = dict(device="cuda", generator=generator)
    if fmt == "bf16":
        return torch.randn(shape, dtype=torch.bfloat16, **options).mul_(0.05), None
    if fmt in ("mxfp4", "nvfp4"):
        packed_shape = (*shape[:-1], shape[-1] // 2)
        data = torch.randint(256, packed_shape, dtype=torch.uint8, **options)
    else:
        dtype = torch.float8_e4m3fn if fmt == "mxfp8" else torch.float8_e5m2
        data = torch.randn(shape, **options).to(dtype)
    # Vary scales per block to expose transposes and mismatched expert strides.
    if fmt == "nvfp4":
        scale = torch.randint(
            8, 24, (*shape[:-1], shape[-1] // 16), dtype=torch.uint8, **options
        ).view(torch.float8_e4m3fn)
    else:
        scale = torch.randint(
            120, 124, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, **options
        ).view(torch.float8_e8m0fnu)
    return data, scale


def _problem(kind, rank, world, prequantized, *, fc1_projections=2):
    from flashinfer.moe_ep import MoEEpTensors, MoEWeightPack

    generator = torch.Generator(device="cuda").manual_seed(732 + rank)
    weight, activation = _FORMATS[kind]
    w13, s13 = _operand(
        (_LOCAL_EXPERTS, fc1_projections * _INTERMEDIATE, _HIDDEN), weight, generator
    )
    w2, s2 = _operand((_LOCAL_EXPERTS, _HIDDEN, _INTERMEDIATE), weight, generator)
    weights = MoEWeightPack(w13, w2, s13, s2)
    n = _CAPACITY - rank * 4
    if prequantized:
        x, scales = _operand((n, _HIDDEN), activation, generator)
    else:
        x = torch.randn(
            n, _HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        scales = None
    scores = torch.rand(n, _TOP_K, device="cuda", generator=generator)
    scores /= scores.sum(dim=1, keepdim=True)
    scores[19].zero_()
    scores[20, 1] = 0
    if _TOP_K == 3:
        # Every rank sends to all peers, with different batch sizes per rank.
        row = torch.arange(n, device="cuda")
        local = rank * _LOCAL_EXPERTS
        third = ((rank + row + 1) % world) * _LOCAL_EXPERTS + 2
        ids = torch.stack((local + row % 2, local + 1 - row % 2, third), dim=1)
    else:
        logits = torch.rand(
            n, _LOCAL_EXPERTS * world, device="cuda", generator=generator
        )
        ids = logits.topk(_TOP_K).indices
    return weights, MoEEpTensors(x, ids, scores, scales=scales)


def _reference_weights(weights, fmt):
    import cudnn

    def transpose(data, scale, width):
        # FI stores [expert, N, K]. cuDNN blocks the same K axis in [expert, K, N].
        if fmt in ("nvfp4", "mxfp4"):
            data = data.view(torch.uint8)
            scale = scale.view(
                torch.float8_e4m3fn if fmt == "nvfp4" else torch.float8_e8m0fnu
            )
        payload = data.transpose(1, 2).contiguous()
        if scale is None:
            return payload
        return cudnn.BlockScaledTensor(
            data=payload,
            scale=scale.transpose(1, 2).contiguous(),
            logical_shape=(_LOCAL_EXPERTS, width, data.shape[1]),
            format=cudnn.MoeFormat(fmt),
            axis=1,
        )

    return (
        transpose(weights.w13, weights.w13_scale, _HIDDEN),
        transpose(weights.w2, weights.w2_scale, _INTERMEDIATE),
    )


def _reference_activation(tensors, fmt):
    import cudnn

    if tensors.scales is None:
        return tensors.hidden_states
    return cudnn.BlockScaledTensor(
        data=tensors.hidden_states,
        scale=tensors.scales,
        logical_shape=(tensors.num_tokens, _HIDDEN),
        format=cudnn.MoeFormat(fmt),
        axis=1,
    )


def _training_reference(config, tensors, x, fc1, fc2):
    import cudnn

    def payload(data):
        experts, k, n = data.shape
        return data.new_empty((experts, n, k)).transpose(1, 2)

    weights = cudnn.MoeEpForwardWeights(fc1, fc2)
    mxfp8 = config.data_path.operand_format != cudnn.MoeFormat.BF16
    if mxfp8:
        data_path = replace(
            config.data_path,
            fc1_weight_layout=cudnn.MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
        )
        config = replace(config, data_path=data_path)
    with cudnn.MoeEp(config) as train:
        names = ["fc1_preact", "fc1_a"]
        if mxfp8:
            # Both H and I are multiples of 128. The blocked scale planes
            # have no padding, and the payloads are K-major.
            staging = cudnn.MoeEpForwardWeightStaging(
                fc1_payload=payload(fc1.data),
                fc2_payload=payload(fc2.data),
                fc1_scale=torch.empty_like(fc1.scale.flatten(1)),
                fc2_scale=torch.empty_like(fc2.scale.flatten(1)),
            )
            weights = train.pack_forward_weights(weights, out=staging)
            names.extend(["fc1_sfa", "valid_route_counts", "expert_offsets"])
        requirements = train.prepare_training(device=tensors.hidden_states.device)
        aux = {}
        for name in names:
            shape, stride, dtype, _ = requirements[name]
            aux[name] = torch.empty_strided(shape, stride, dtype=dtype, device="cuda")
        out = cudnn.MoeEpTrainingForwardOutputs(
            output=train.training_symmetric_buffers()["output"], **aux
        )
        return train.training_forward(
            x, tensors.topk_ids.int(), tensors.topk_weights, weights=weights, out=out
        ).clone()


def _fleet(world):
    from flashinfer import moe_ep

    return moe_ep.FleetParams(
        num_experts=_LOCAL_EXPERTS * world,
        token_hidden_size=_HIDDEN,
        max_tokens_per_rank=_CAPACITY,
    )


@contextmanager
def _layer(kernel, weights, *, rank=0, world=1, prequantized=False):
    from flashinfer import moe_ep

    layer = moe_ep.MoEEpMegaLayer(
        bootstrap=moe_ep.BootstrapConfig(
            rank=rank, world_size=world, auto_bootstrap=False
        ),
        fleet_params=_fleet(world),
        weights=weights,
        backend=moe_ep.MegaConfig(megakernel=kernel, quantize_input=not prequantized),
    )
    try:
        yield layer
    except BaseException as error:
        fail_stop_distributed(error, world)
        raise
    finally:
        layer.destroy()


def _select(tensors, rows):
    def select(value):
        if value is None:
            return None
        # PyTorch indexing is unavailable for some of the packed dtypes.
        return value.view(torch.uint8)[rows].contiguous().view(value.dtype)

    return replace(
        tensors,
        hidden_states=select(tensors.hidden_states),
        scales=select(tensors.scales),
        topk_ids=tensors.topk_ids[rows],
        topk_weights=tensors.topk_weights[rows],
    )


def _replay(layer, tensors, expected, *, workspace=None):
    rows = torch.arange(17, device="cuda")
    batch = _select(tensors, rows)
    batch.output = torch.empty_like(expected[:17])
    layer.warmup(batch, workspace=workspace)
    result = layer.forward(batch, workspace=workspace)
    assert result.data_ptr() == batch.output.data_ptr()
    assert_bits(result, expected[:17], "caller-provided output")
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            layer.forward(batch, workspace=workspace)
        for selected in (rows.flip(0), rows.remainder(5) + 17, rows):
            updated = _select(tensors, selected)
            # Rows 19 and 20 have zero routing scores in the dense cuDNN
            # reference. Masking those slots must ignore even a NaN score.
            masked = updated.topk_weights == 0
            updated.topk_ids.masked_fill_(masked, -1)
            updated.topk_weights.masked_fill_(masked, float("nan"))
            batch.hidden_states.copy_(updated.hidden_states)
            if batch.scales is not None:
                batch.scales.copy_(updated.scales)
            batch.topk_ids.copy_(updated.topk_ids)
            batch.topk_weights.copy_(updated.topk_weights)
            batch.output.fill_(float("nan"))
            graph.replay()
            assert_bits(
                batch.output, expected[selected], "graph replay with new routes"
            )
    finally:
        torch.cuda.synchronize()
        graph.reset()


def _replay_staged(layer, tensors, expected, *, workspace=None):
    """Capture compute alone, then restage different inputs outside the graph."""
    rows = torch.arange(17, device="cuda")
    output = torch.empty_like(expected[:17])
    layer.warmup(_select(tensors, rows), workspace=workspace)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            layer.compute_staged(output=output)
        for selected in (rows.flip(0), rows + 17):
            # Neither direct forwards nor a smaller staged batch may evict
            # the storage from which the graph reads activations and routes.
            small = _select(tensors, rows[:3])
            layer.forward(small, workspace=workspace)
            layer.stage_inputs(small, workspace=workspace)
            batch = _select(tensors, selected)
            masked = batch.topk_weights == 0
            batch.topk_ids.masked_fill_(masked, -1)
            batch.topk_weights.masked_fill_(masked, float("nan"))
            layer.stage_inputs(batch, workspace=workspace)
            batch.hidden_states.view(torch.uint8).zero_()
            if batch.scales is not None:
                batch.scales.view(torch.uint8).zero_()
            batch.topk_ids.zero_()
            batch.topk_weights.zero_()
            output.fill_(float("nan"))
            graph.replay()
            assert_bits(output, expected[selected], "compute_staged graph replay")
    finally:
        torch.cuda.synchronize()
        graph.reset()


def _check(kind, *, early=True, group=None, prequantized=False):
    import cudnn
    from flashinfer.moe_ep import MoEEpConfigError

    rank, world = (group.rank(), group.size()) if group is not None else (0, 1)
    base = "bf16" if kind in _POINTWISE else kind
    weights, tensors = _problem(
        base, rank, world, prequantized, fc1_projections=1 if kind in _POINTWISE else 2
    )
    weight_fmt, activation_fmt = _FORMATS[base]
    fc1, fc2 = _reference_weights(weights, weight_fmt)
    x = _reference_activation(tensors, activation_fmt)
    config = _reference_config(kind, early, group)
    output_format = config.data_path.output_format
    dtype = torch.float32 if output_format.value == "fp32" else torch.bfloat16
    with cudnn.MoeEp(config) as reference:
        expected = reference(x, fc1, fc2, tensors.topk_ids, tensors.topk_weights)
        assert_collectively(
            expected.dtype == dtype
            and torch.isfinite(expected).all()
            and expected.count_nonzero() > 0,
            expected.device,
            f"invalid cuDNN result for {kind}",
        )

    if base in ("bf16", "mxfp8_e4m3", "mxfp8_e5m2"):
        training = _training_reference(config, tensors, x, fc1, fc2)
        assert_collectively(training.dtype == dtype, expected.device, "training dtype")
        assert_bits(training, expected, f"{kind} cuDNN training forward")
    del fc1, fc2

    with _layer(
        _kernel_config(kind, early),
        weights,
        rank=rank,
        world=world,
        prequantized=prequantized,
    ) as layer:
        fingerprint = layer.batch_invariant_fingerprint
        contract = json.loads(fingerprint)
        assert contract["provider"] == "cudnn.MoeEp"
        assert contract["operand_format"] == weight_fmt
        assert contract["activation_format"] == activation_fmt
        assert contract["apply_routing_weights_before_fc2"] is early
        if kind in _POINTWISE:
            _, act_func, scale, output = _POINTWISE[kind]
            assert contract["fc1_projections"] == 1
            assert contract["act_func"] == act_func
            assert contract["tanh_clamp_scale"] == scale
            assert contract["output_format"] == output
        if world == 2 and base == "bf16":
            # Reject a bad first request on one rank before either rank enters
            # cuDNN. The valid forward below retries on the same workspace.
            alpha = torch.ones(_LOCAL_EXPERTS, device="cuda") if rank == 0 else None
            rejected = False
            with patch.object(
                cudnn.MoeEp, "__call__", side_effect=AssertionError("unexpected launch")
            ):
                try:
                    layer.forward(replace(tensors, fc1_alpha=alpha))
                except MoEEpConfigError as exc:
                    rejected = "fc1_alpha" in str(exc)
                assert_collectively(
                    rejected, expected.device, "rank-local staging failure"
                )
                layer.stage_inputs(tensors)
                bad_out = expected[:1] if rank == 0 else None
                rejected = False
                try:
                    layer.compute_staged(output=bad_out)
                except MoEEpConfigError as exc:
                    rejected = f"{output_format.name} output" in str(exc)
                assert_collectively(
                    rejected, expected.device, "rank-local output failure"
                )
        owned = layer.forward(tensors)
        assert_collectively(owned.dtype == dtype, expected.device, "rollout dtype")
        assert_bits(owned, expected, f"{kind} full batch")
        for selection in ([29], [128, 29, 0, 29, 19], [] if rank == 0 else [2]):
            rows = torch.tensor(selection, dtype=torch.int64, device="cuda")
            batch = _select(tensors, rows)
            result = layer.forward(batch)
            assert_bits(result, expected[rows], f"{kind} rows={selection}")
        _replay(layer, tensors, expected)
        _replay_staged(layer, tensors, expected)
        assert_bits(owned, expected, f"{kind} owned output after reuse")
        assert layer.batch_invariant_fingerprint == fingerprint


@pytest.mark.parametrize("kind", [*_FORMATS, *_POINTWISE])
def test_cudnn_megamoe_batch_invariant(kind, single_rank):
    _check(kind)


@pytest.mark.parametrize(
    "kind", [kind for kind, (_, act) in _FORMATS.items() if act != "bf16"]
)
def test_cudnn_megamoe_prequantized_activation(kind, single_rank):
    _check(kind, prequantized=True)


@pytest.mark.parametrize("kind", ["bf16", "nvfp4", "mxfp4", "mxfp4_mxfp8", "w4a16"])
def test_cudnn_megamoe_late_routing(kind, single_rank):
    _check(kind, early=False)


@pytest.mark.parametrize("kind", _FORMATS)
def test_cudnn_megamoe_bf16_source_weights(kind, single_rank):
    """Serve a BF16 checkpoint and reuse the same weights at a smaller capacity."""
    import cudnn

    from .sm107_test_utils import weight_pack

    weights, tensors = _problem("bf16", 0, 1, False)
    weight_fmt, _ = _FORMATS[kind]
    bank = weights
    if kind not in ("bf16", "mxfp8_e4m3", "mxfp8_e5m2"):
        # Compare with a single pass over the whole logical bank, independently
        # of the adapter's chunk boundaries and weight layout.
        quantizer = "mxfp8_e4m3" if weight_fmt == "mxfp8" else weight_fmt
        bank, _, _ = weight_pack(weights.w13, weights.w2, quantizer)
    fc1, fc2 = _reference_weights(bank, weight_fmt)
    with cudnn.MoeEp(_reference_config(kind, True, None)) as reference:
        expected = reference(
            tensors.hidden_states, fc1, fc2, tensors.topk_ids, tensors.topk_weights
        )
    kernel = _kernel_config(kind, True)
    with _layer(kernel, weights) as layer:
        fingerprint = layer.batch_invariant_fingerprint
        assert_bits(layer.forward(tensors), expected, f"{kind} BF16 source weights")
        workspace = layer.create_workspace(17)
        try:
            _replay(layer, tensors, expected, workspace=workspace)
            _replay_staged(layer, tensors, expected, workspace=workspace)
        finally:
            workspace.destroy()
        assert_bits(layer.forward(tensors), expected, "default workspace after reuse")
    with _layer(replace(kernel, knobs={}), weights) as fixed:
        assert fixed.batch_invariant_fingerprint == fingerprint


@pytest.mark.parametrize(
    "kind", ["bf16", "nvfp4", "w8a16_e4m3", "bf16_clamped_relu2_fp32"]
)
def test_cudnn_megamoe_auto_config(kind, single_rank):
    from flashinfer import moe_ep

    weights, tensors = _problem(
        "bf16", 0, 1, False, fc1_projections=1 if kind in _POINTWISE else 2
    )
    kernel = _kernel_config(kind, True)
    with _layer(kernel, weights) as direct:
        expected = direct.forward(tensors)
    if kind not in _POINTWISE:
        # The complete EP selector accepts [up, gate]. Direct Mega uses [gate, up].
        gate, up = weights.w13.chunk(2, dim=1)
        weights = moe_ep.MoEWeightPack(torch.cat((up, gate), dim=1), weights.w2)
    selectors = (kernel, replace(kernel, knobs={}))
    layer = moe_ep.MoEEpLayer(
        bootstrap=moe_ep.BootstrapConfig(rank=0, world_size=1),
        fleet_params=_fleet(1),
        weights=weights,
        backend=moe_ep.AutoConfig(
            candidates=tuple(moe_ep.MegaConfig(config) for config in selectors)
        ),
    )
    try:
        if kind in _POINTWISE:
            workspace = layer.create_workspace(tensors)
            output = layer.forward(tensors, workspace=workspace)
            assert output.dtype == torch.float32
            assert_bits(output, expected, "AutoConfig workspace output")
        _replay(layer, tensors, expected)
        assert layer.get_selected_plan()["candidate"] in (0, 1)
    finally:
        layer.destroy()


def pytest_generate_tests(metafunc):
    if metafunc.definition.name != "test_cudnn_megamoe_expert_parallel":
        return
    cases = [(kind, world) for kind in _FORMATS for world in (2, 4, 8)]
    cases.append(("bf16_clamped_relu2_fp32", 2))
    if metafunc.config.getoption("--full"):
        cases.append(("bf16_clamped_relu2_fp32", 4))
    metafunc.parametrize(
        "kind,ep_world_size", gpu_cases(cases, index=1, launcher="torchrun")
    )


def test_cudnn_megamoe_expert_parallel(ep_world_size, kind, monkeypatch):
    from flashinfer import moe_ep

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != ep_world_size:
        pytest.skip(f"requires torchrun with {ep_world_size} ranks")
    bootstrap = moe_ep.BootstrapConfig(rank=int(os.environ["RANK"]), world_size=world)
    moe_ep.ensure_moe_ep_cuda_device(bootstrap)
    _require_support(kind)
    if not dist.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device())
        dist.init_process_group("nccl", device_id=device)
    if world == 4 and kind in _POINTWISE:
        monkeypatch.setitem(globals(), "_LOCAL_EXPERTS", 512 // world)
        monkeypatch.setitem(globals(), "_TOP_K", 10)
        monkeypatch.setitem(globals(), "_HIDDEN", 1536)
        monkeypatch.setitem(globals(), "_INTERMEDIATE", 7168)
    try:
        _check(kind, group=dist.group.WORLD)
    except BaseException as error:
        fail_stop_distributed(error, world)
        raise
