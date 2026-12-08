"""Blackwell automatic tuning, persisted winners and captured workspace lifetime."""

import dataclasses
import json
import os

import pytest
import torch
import torch.distributed as dist

from flashinfer import autotune_v2, moe_ep
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2_reload
from flashinfer.autotuner import AutoTuner
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from flashinfer.moe_ep.modes.mega_layer import MoEEpMegaLayer
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as pkg
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
    autotune as native,
    knob_cache,
    tuning_protocol,
)


def config(kind, variant, *, knobs="auto", **options):
    common = dict(
        intermediate_size=256,
        top_k=3,
        knobs=knobs,
        finalize_mode=moe_ep.FinalizeMode.DEFAULT,
        **options,
    )
    if kind == "nvfp4":
        return moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl",
            kernel_variant=variant,
            **common,
        )
    if kind == "mxfp4_mxfp8" and variant == "inference":
        return moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(**common)
    return moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        kind=kind, kernel_variant=variant, **common
    )


@pytest.fixture(scope="module")
def blackwell_bootstrap(request):
    if not torch.cuda.is_available():
        pytest.skip("requires Blackwell")
    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103")
    bootstrap = moe_ep.BootstrapConfig(rank=rank, world_size=world)
    with pytest.MonkeyPatch.context() as patch:
        if world == 1:
            patch.setenv("MEGA_NO_DIST", "1")
        runtime = moe_ep.bootstrap_moe_ep_runtime(
            bootstrap,
            create_mega_kernel(config("nvfp4", "inference")).runtime_requirements(
                bootstrap
            ),
        )
        yield dataclasses.replace(bootstrap, auto_bootstrap=False)
        if not request.session.testsfailed:
            moe_ep.finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize("kind", ["mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2", "nvfp4"])
@pytest.mark.parametrize("variant", ["inference", "genphase"])
@pytest.mark.parametrize("quantize_input", [True, False])
def test_eplb_capture(kind, variant, quantize_input, blackwell_bootstrap, monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import pre_unification

    bootstrap = blackwell_bootstrap
    rank, world = bootstrap.rank, bootstrap.world_size
    if world < 2:
        pytest.skip("requires torchrun with at least two ranks")

    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    hidden, intermediate, local_experts, topk = 512, 256, 16, 3
    rows = 0 if variant == "inference" and rank == 0 else 17
    experts = local_experts * world
    logical_experts = experts // 2
    fleet = moe_ep.FleetParams(
        num_experts=experts, max_tokens_per_rank=32, token_hidden_size=hidden
    )
    cfg = config(
        kind,
        variant,
        knobs=None,
        **({"input_norm_const": 1.5} if kind == "nvfp4" else {}),
    )
    rng = torch.Generator(device="cuda").manual_seed(317 + rank)
    weights = moe_ep.MoEWeightPack(
        (
            torch.randn(
                local_experts, 2 * intermediate, hidden, device="cuda", generator=rng
            )
            / hidden**0.5
        ).bfloat16(),
        (
            torch.randn(
                local_experts, hidden, intermediate, device="cuda", generator=rng
            )
            / intermediate**0.5
        ).bfloat16(),
    )
    x = torch.randn(rows, hidden, device="cuda", generator=rng).bfloat16()

    def activations(value):
        if quantize_input:
            return value, None
        if kind == "nvfp4":
            dtype = torch.uint8 if variant == "inference" else torch.float4_e2m1fn_x2
            sf_dtype = torch.uint8 if variant == "inference" else torch.float8_e4m3fn
            if not rows:
                return (
                    torch.empty(0, hidden // 2, device="cuda", dtype=dtype),
                    torch.empty(0, hidden // 16, device="cuda", dtype=sf_dtype),
                )
            data, scales = pre_unification.nvfp4_quantize_per_block_16(
                value.float(), cfg.input_norm_const
            )
            return data.view(dtype), scales.view(sf_dtype)
        dtype = pre_unification.kind_data_dtype(
            "mxfp8_e4m3" if kind == "mxfp4_mxfp8" else kind
        )
        if not rows:
            return (
                torch.empty_like(value, dtype=dtype),
                torch.empty(0, hidden // 32, device="cuda", dtype=torch.float8_e8m0fnu),
            )
        quantizer = (
            pkg.quantize_mxfp8_block32
            if kind == "mxfp4_mxfp8"
            else pre_unification.mxfp8_quantize_per_block_32
        )
        return quantizer(value.float(), dtype)

    ids = torch.arange(rows * topk, device="cuda").reshape(rows, topk) % logical_experts
    if not quantize_input:
        ids = ids.to(torch.int32)
    ids[:, -1] = -1
    scores = torch.full((rows, topk), 0.5, device="cuda")
    zero_masked = quantize_input or kind == "mxfp4_mxfp8"
    scores[:, -1] = float("nan") if zero_masked else 0.125
    if kind == "nvfp4" and not quantize_input:
        ids_view = torch.empty((rows, topk * 2), dtype=ids.dtype, device="cuda")[
            :, 1::2
        ]
        scores_view = torch.empty((rows, topk * 2), device="cuda")[:, 1::2]
        ids = ids_view.copy_(ids)
        scores = scores_view.copy_(scores)
    data, scales = activations(x)
    tensors = moe_ep.MoEEpTensors(data, ids, scores, scales=scales)
    physical_ids = ids.clone()
    physical = dataclasses.replace(tensors, topk_ids=physical_ids)
    base = torch.arange(logical_experts, device="cuda", dtype=torch.int32)
    routing = moe_ep.EplbRouting(
        logical_to_physical_map=torch.stack((base, base), dim=1),
        logical_replica_count=torch.ones_like(base),
        expert_load=torch.zeros(experts, device="cuda", dtype=torch.int32),
        should_record=torch.tensor(False, device="cuda"),
        num_unpadded_tokens=torch.tensor(rows, device="cuda", dtype=torch.int32),
    )

    layer = MoEEpMegaLayer(
        bootstrap,
        fleet,
        weights,
        moe_ep.MegaConfig(megakernel=cfg, quantize_input=quantize_input),
    )
    graph = None
    try:
        with monkeypatch.context() as env:
            env.setenv("FLASHINFER_MEGA_FUSED_STAGE", "0")
            with pytest.raises(
                MoEEpConfigError, match="requires fixed Blackwell fused"
            ):
                layer.forward(tensors, eplb_routing=routing)
        layer.warmup(physical)
        layer.warmup(tensors, eplb_routing=routing)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer.forward(tensors, eplb_routing=routing)

        def check_replay(live):
            inputs = [
                value
                for value in (data, ids, scores, scales)
                if value is not None and value.numel()
            ]
            preserved = [
                value.contiguous().view(torch.uint8).clone() for value in inputs
            ]
            routing.expert_load.zero_()
            graph.replay()
            # The physical forward may reuse the layer's owned output storage.
            captured_output = output.clone()
            ws = layer._workspace
            ids_match = torch.equal(ws.topk_idx[:rows], physical_ids)
            tail_masked = (ws.topk_idx[rows:] == -1).all()
            masked_scores_match = (
                ws.topk_weights[:rows, -1] == (0 if zero_masked else 0.125)
            ).all()
            load = torch.bincount(
                physical_ids[:live, :-1].flatten().long(), minlength=experts
            ).to(torch.int32)
            staged_x = ws.x[:rows].view(torch.uint8).clone()
            staged_sf = ws.x_sf[:rows].view(torch.uint8).clone()
            physical_output = layer.forward(physical)
            checks = (
                ids_match
                and tail_masked.item()
                and masked_scores_match.item()
                and torch.equal(routing.expert_load, load)
                and torch.isfinite(captured_output).all().item()
                and torch.allclose(
                    captured_output, physical_output, atol=1e-3, rtol=1e-2
                )
                and torch.equal(staged_x, ws.x[:rows].view(torch.uint8))
                and torch.equal(staged_sf, ws.x_sf[:rows].view(torch.uint8))
                and all(
                    torch.equal(value.contiguous().view(torch.uint8), before)
                    for value, before in zip(inputs, preserved, strict=True)
                )
            )
            failed = torch.tensor(not checks, dtype=torch.int32, device="cuda")
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            assert not failed.item(), (
                ids_match,
                tail_masked.item(),
                masked_scores_match.item(),
                routing.expert_load,
                load,
            )

        check_replay(0)
        before = output.clone()
        transformed = layer.get_transformed_weights()
        updated = layer._kernel.preprocess_weights(
            dataclasses.replace(weights, w2=weights.w2 * 0.5), fleet
        )
        for dst, src in zip(transformed[1], updated[1], strict=True):
            dst.view(torch.uint8).copy_(src.view(torch.uint8))
        routing.logical_to_physical_map[:, 0].copy_(base + logical_experts)
        routing.logical_replica_count.fill_(2)
        physical_ids[::2, :-1].add_(logical_experts)
        live = max(0, rows - 3)
        routing.should_record.fill_(True)
        routing.num_unpadded_tokens.fill_(live)
        updated_data, updated_scales = activations(x * -0.5)
        data.view(torch.uint8).copy_(updated_data.view(torch.uint8))
        if scales is not None:
            scales.view(torch.uint8).copy_(updated_scales.view(torch.uint8))
        check_replay(live)
        if rows:
            assert not torch.equal(output, before)
    finally:
        if graph is not None:
            graph.reset()
        layer.destroy()


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
def test_phase_interleave_fc1_readiness(blackwell_bootstrap):
    import cutlass.cute as cute
    from cutlass import Boolean, Int32
    from cutlass.cute.runtime import from_dlpack

    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.kernel_src.schedulers import (
        fc12_scheduler as scheduler,
    )
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.kernel_src.schedulers.fc12_mapping import (
        create_phase_interleaved_fc12_mapping_state,
    )

    @dataclasses.dataclass(frozen=True)
    class Probe:
        counter: cute.Pointer | None = None
        minimum_global_fc1_claims = 8

        @cute.jit
        def get_atomic_counter_pointer(self, index):
            return self.counter + index

        @cute.kernel
        def kernel(
            self, counter: cute.Tensor, tokens: cute.Tensor, output: cute.Tensor
        ):
            worker = Probe(counter.iterator)
            mapping = create_phase_interleaved_fc12_mapping_state(
                expert_count=1,
                intermediate_gateup_size=256,
                hidden_size=256,
                mapping_cta_tile_shape_mnk=(128, 256, 128),
                mapping_cluster_shape_mn=(1, 1),
                token_padding_block=128,
                sf_padding_block=128,
                is_swap_ab=True,
                expert_token_sizes=tokens,
                expert_token_prefix_sum=None,
            )
            exhausted = (
                scheduler.PhaseInterleavedFc12Scheduler._wait_for_fc1_prologue_claims(
                    worker,
                    Boolean(False),
                    worker,
                    mapping,
                )
            )
            if cute.arch.thread_idx()[0] == 0:
                output[cute.arch.block_idx()[0]] = Int32(exhausted)

        @cute.jit
        def __call__(
            self, counter: cute.Tensor, tokens: cute.Tensor, output: cute.Tensor
        ):
            self.kernel(counter, tokens, output).launch(
                grid=(2, 1, 1), block=(32, 1, 1), cluster=(2, 1, 1)
            )

    # Exhaustion follows the runtime mapping, so both CTAs must agree even
    # when the stream ends before the static claim watermark.
    counter = torch.tensor([8], device="cuda", dtype=torch.int32)
    tokens = torch.tensor([1], device="cuda", dtype=torch.int32)
    output = torch.full((2,), -1, device="cuda", dtype=torch.int32)
    args = [from_dlpack(t) for t in (counter, tokens, output)]
    compiled = cute.compile(Probe(), *args)
    for count, exhausted in ((1, 1), (4096, 0)):
        tokens.fill_(count)
        output.fill_(-1)
        compiled(*args)
        torch.cuda.synchronize()
        assert output.tolist() == [exhausted, exhausted]


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize(
    "kind,variant,policy_name",
    [
        ("nvfp4", "inference", "native"),
        ("mxfp8_e4m3", "inference", "native"),
        ("mxfp8_e5m2", "inference", "native"),
        ("mxfp4_mxfp8", "inference", "native"),
        ("mxfp8_e4m3", "genphase", "native"),
        ("nvfp4", "inference", "eager-cold"),
        ("nvfp4", "inference", "auto-cold"),
        ("mxfp8_e4m3", "genphase", "graph-cold"),
        ("nvfp4", "inference", "cupti"),
    ],
)
def test_auto_persistence_and_capture(
    kind, variant, policy_name, blackwell_bootstrap, monkeypatch, tmp_path
):
    bootstrap = blackwell_bootstrap
    rank, world = bootstrap.rank, bootstrap.world_size
    capacity, live, hidden = 128, 65 - rank, 512
    policy = {
        "native": None,
        "auto-cold": MeasurementPolicy(cold_l2=True),
        "eager-cold": MeasurementPolicy(execution_mode="eager", cold_l2=True),
        "graph-cold": MeasurementPolicy(execution_mode="cuda_graph", cold_l2=True),
        "cupti": MeasurementPolicy(execution_mode="cuda_graph", _timer="cupti"),
    }[policy_name]
    generator = torch.Generator(device="cuda").manual_seed(317 + rank)
    weights = moe_ep.MoEWeightPack(
        (
            torch.randn(4, 512, hidden, device="cuda", generator=generator)
            / hidden**0.5
        ).bfloat16(),
        (
            torch.randn(4, hidden, 256, device="cuda", generator=generator) / 256**0.5
        ).bfloat16(),
    )
    x = torch.randn(live, hidden, device="cuda", generator=generator).bfloat16()
    ids = (
        torch.rand(live, 4 * world, device="cuda", generator=generator)
        .topk(3, dim=-1)
        .indices.int()
    )
    ids[0] = -1
    ids[1, 1] = 4 * world
    scores = torch.rand(live, 3, device="cuda", generator=generator) + 0.5
    scores[(ids < 0) | (ids >= 4 * world)] = float("nan")
    tensors = moe_ep.MoEEpTensors(x, ids, scores)
    cfg = config(kind, variant)
    fleet = moe_ep.FleetParams(
        num_experts=4 * world, max_tokens_per_rank=capacity, token_hidden_size=hidden
    )
    tuner = AutoTuner.get()
    tuner.clear_cache()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    calls = []
    sweep = native._sweep_sm100_mega_moe

    def counted(*args, **kwargs):
        result = sweep(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(native, "_sweep_sm100_mega_moe", counted)
    layers = []
    graphs = []
    root = str(tmp_path / "managed")

    def context(mode="tune", **kwargs):
        return autotune_v2(
            mode=mode, cache_root=root, measurement_policy=policy, **kwargs
        )

    def make_layer(options=cfg, transformed=None):
        layer = MoEEpMegaLayer(
            bootstrap,
            fleet,
            weights,
            moe_ep.MegaConfig(megakernel=options, transformed_weights=transformed),
        )
        layers.append(layer)
        return layer

    def check(layer, output, workspace=None):
        ws = layer._workspace if workspace is None else workspace
        indices, expected = pkg.sampled_reference(ws, *layer._transformed, live)
        error = torch.tensor(pkg.output_error(output, indices, expected), device="cuda")
        if world > 1:
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
        assert error.item() < 0.02

    try:
        layer = make_layer()
        with context("replay"):
            layer.warmup(tensors)
        assert not calls and layer._workspace._tuning_state.winner is None
        old_workspace = layer._workspace
        pointers = [
            getattr(old_workspace, n).data_ptr() for n in ("x", "x_sf", "topk_idx")
        ]
        old_graph = torch.cuda.CUDAGraph()
        graphs.append(old_graph)
        with torch.cuda.graph(old_graph):
            old_output = layer.forward(tensors)
        with context():
            layer.warmup(tensors)
        assert len(calls) == 1 and calls[0][2] > 0
        winner = layer.get_tuned_knobs()
        assert layer._workspace is not old_workspace
        assert old_workspace in layer._retired_tuning_workspaces
        assert pointers == [
            getattr(old_workspace, n).data_ptr() for n in ("x", "x_sf", "topk_idx")
        ]
        check(layer, layer.forward(tensors))
        old_graph.replay()
        torch.cuda.synchronize()
        check(layer, old_output, old_workspace)
        if rank == 0:
            assert list((tmp_path / "managed").glob("v2/*/entries/*.json"))
        tuner.clear_cache()
        tuner._managed_cache = None
        tuner._managed_stores.clear()

        native_path = tmp_path / "selected.json"
        monkeypatch.setenv(
            "FLASHINFER_MOE_EP_KNOB_CACHE", str(native_path) if rank == 0 else "off"
        )
        cached = make_layer(transformed=layer._transformed)
        with context("replay"):
            cached.warmup(tensors)
        assert cached.get_tuned_knobs() == winner and len(calls) == 1
        if rank == 0:
            record = json.loads(native_path.read_text())["entries"][0]
            assert knob_cache._decode(record, cached._workspace.config) == winner
            assert (
                record in tuner.get_protocol_records(tuning_protocol.NAMESPACE).values()
            )
        graph = torch.cuda.CUDAGraph()
        graphs.append(graph)
        with torch.cuda.graph(graph):
            captured = cached.forward(tensors)
        tensors.hidden_states.mul_(0.75)
        graph.replay()
        torch.cuda.synchronize()
        check(cached, captured)
        previous = cached._workspace
        autotune_v2_reload()
        with context():
            cached.warmup(tensors)
        assert cached._workspace is not previous and len(calls) == 1
        graph.replay()
        torch.cuda.synchronize()
        check(cached, captured, previous)
        fixed = make_layer(dataclasses.replace(cfg, knobs=winner), layer._transformed)
        handle = fixed.create_workspace(capacity, knobs=winner)
        fixed_output = fixed.forward(tensors, workspace=handle)
        check(fixed, fixed_output, handle._backend_workspace)
        with pytest.warns(UserWarning, match="live_tokens is ignored"):
            auto_handle = cached.create_workspace(capacity, live_tokens=live)
        with context():
            cached.warmup(tensors, workspace=auto_handle)
        assert cached.get_tuned_knobs(workspace=auto_handle) == winner
        assert len(calls) == 1
        with context(skip_ops={tuning_protocol.NAMESPACE}):
            cached.warmup(tensors)
            assert cached._workspace._tuning_state.winner is None
        check(cached, cached.forward(tensors))
        for g in graphs:
            g.reset()
    except BaseException:
        # Avoid collective frees while a peer may still be running a failed kernel.
        layers.clear()
        raise
    finally:
        for layer in reversed(layers):
            layer.destroy()
        tuner.clear_cache()
        tuner._managed_cache = None
        tuner._managed_stores.clear()


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4)
@pytest.mark.parametrize("kind,early", [("nvfp4", False), ("mxfp8_e4m3", True)])
def test_auto_unfinalized(kind, early, monkeypatch):
    from tests.moe_ep.test_sm100_standard_features import (
        test_standard_features as check_features,
    )

    with autotune_v2(persistent_cache=False):
        check_features(
            kind,
            "situ_unbounded",
            "NONE",
            early,
            "bf16",
            False,
            monkeypatch,
            autotune=True,
        )


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
def test_auto_nvfp4_n64_persistence_and_capture(
    blackwell_bootstrap, monkeypatch, tmp_path
):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import tuning_protocol

    original = tuning_protocol.sm100_standard_candidates

    def only_n64(config, **kwargs):
        return [k for k in original(config, **kwargs) if k["mma_tiler_mnk"][1] == 64]

    monkeypatch.setattr(tuning_protocol, "sm100_standard_candidates", only_n64)
    test_auto_persistence_and_capture(
        "nvfp4", "inference", "native", blackwell_bootstrap, monkeypatch, tmp_path
    )


def _check_auto_variant(kind, requested, bootstrap, monkeypatch, tmp_path):
    from flashinfer.moe_ep.backends.mega.kernel.sm100 import variant_selection

    rank, world = bootstrap.rank, bootstrap.world_size
    hidden, intermediate, capacity, live = 512, 256, 128, 65 - rank
    generator = torch.Generator(device="cuda").manual_seed(433 + rank)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    weights = moe_ep.MoEWeightPack(
        (randn(4, 2 * intermediate, hidden) / hidden**0.5).bfloat16(),
        (randn(4, hidden, intermediate) / intermediate**0.5).bfloat16(),
    )
    ids = (
        torch.rand(live, 4 * world, device="cuda", generator=generator)
        .topk(3, dim=-1)
        .indices.int()
    )
    ids[0].fill_(-1)
    scores = torch.full((live, 3), 1 / 3, device="cuda")
    tensors = moe_ep.MoEEpTensors(randn(live, hidden).bfloat16(), ids, scores)
    if kind == "nvfp4":
        config_type = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        options = {}
    elif kind == "mxfp4_mxfp8":
        config_type = moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        options = {}
    else:
        config_type = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
        options = {"kind": kind}
    if requested == "inference":
        options.update(swiglu_alpha=1.702, swiglu_beta=1.0)
    config = config_type(
        intermediate_size=intermediate,
        top_k=3,
        kernel_variant="auto",
        knobs="auto",
        finalize_mode=moe_ep.FinalizeMode.DEFAULT,
        **options,
    )
    fleet = moe_ep.FleetParams(4 * world, capacity, hidden)
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    cache_root = str(tmp_path / "managed")
    calls = []
    sweep = native._sweep_sm100_mega_moe

    def sample(*args, **kwargs):
        variant = args[3].config.kernel_variant
        assert kwargs["make_trial"] is not None
        kwargs.update(warmup_iters=1, timed_iters=2, calls_per_sample=1)
        kwargs["candidates"] = kwargs["candidates"][:1]
        knobs, score, count = sweep(*args, **kwargs)
        assert count > 0
        calls.append(variant)
        # Use the real trial and oracle, then fix the ranking to cover handoff.
        return knobs, 1.0 if variant == requested else max(2.0, score), count

    monkeypatch.setattr(native, "_sweep_sm100_mega_moe", sample)
    tuner = AutoTuner.get()

    def clear_cache():
        tuner.clear_cache()
        tuner._managed_cache = None
        tuner._managed_stores.clear()

    def make_layer(options=config, transformed=None):
        layer = MoEEpMegaLayer(
            bootstrap,
            fleet,
            weights,
            moe_ep.MegaConfig(megakernel=options, transformed_weights=transformed),
        )
        layers.append(layer)
        return layer

    def check(layer, output, workspace):
        indices, expected = pkg.sampled_reference(
            workspace, *layer.get_transformed_weights(), live
        )
        error = torch.tensor(pkg.output_error(output, indices, expected), device="cuda")
        if world > 1:
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
        assert error.item() < 0.02

    clear_cache()
    layers = []
    graph = torch.cuda.CUDAGraph()
    try:
        layer = make_layer()
        if world == 1 and kind == "nvfp4":
            with autotune_v2(
                mode="replay",
                skip_ops={variant_selection.NAMESPACE},
                tuning_buckets=(64,),
                cache_root=cache_root,
            ):
                layer.warmup(tensors)
        with autotune_v2(mode="replay", cache_root=cache_root):
            layer.warmup(tensors)
            fallback = layer._workspace
            assert fallback.workspace.config.kernel_variant == "inference"
            with torch.cuda.graph(graph):
                fallback_output = layer.forward(tensors)
        assert not calls
        tune_input = tensors
        if world == 1 and kind == "nvfp4":
            aliased = tensors.hidden_states.clone()
            tune_input = dataclasses.replace(
                tensors, hidden_states=aliased, output=aliased
            )
        with autotune_v2(cache_root=cache_root):
            layer.warmup(tune_input)
        assert calls == (
            ["inference", "genphase"] if requested == "genphase" else ["inference"]
        )
        assert fallback in layer._retired_tuning_workspaces
        selected = layer.get_tuned_config()
        assert selected.kernel_variant == requested
        assert selected.knobs == layer.get_tuned_knobs()
        with autotune_v2(mode="replay", cache_root=cache_root):
            expected = layer.forward(tensors)
            check(layer, expected, layer._workspace.workspace)
            if tune_input is not tensors:
                torch.testing.assert_close(tune_input.output, expected, rtol=0, atol=0)
                padded = torch.full(
                    (capacity + 1, hidden), -17, dtype=torch.bfloat16, device="cuda"
                )
                assert (
                    layer.forward(dataclasses.replace(tensors, output=padded)) is padded
                )
                torch.testing.assert_close(padded[:live], expected, rtol=0, atol=0)
                assert (padded[live:] == -17).all()
        graph.replay()
        torch.cuda.synchronize()
        check(layer, fallback_output, fallback.workspace)
        graph.reset()

        transformed = layer.get_transformed_weights()
        fixed = make_layer(selected, transformed)
        fixed.warmup(tensors)
        check(fixed, fixed.forward(tensors), fixed._workspace)
        clear_cache()
        if rank == 0:
            native_file = tmp_path / "restored-knobs.json"
            monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(native_file))
        replay = make_layer(transformed=transformed)
        with autotune_v2(mode="replay", cache_root=cache_root):
            replay.warmup(tensors)
            assert replay.get_tuned_config() == selected
            assert replay.get_tuned_knobs() == selected.knobs
            assert len(calls) == (2 if requested == "genphase" else 1)
            if rank == 0:
                records = tuner.get_protocol_records(variant_selection.NAMESPACE)
                assert records
                entry = json.loads(native_file.read_text())["entries"][0]
                assert entry["timing_boundary"] == "complete_forward"
                assert entry["problem"]["kernel_variant"] == requested
                assert (
                    knob_cache._decode(entry, replay._workspace.workspace.config)
                    == selected.knobs
                )
            with torch.cuda.graph(graph):
                replay_output = replay.forward(tensors)
            tensors.hidden_states.mul_(0.75)
            graph.replay()
            torch.cuda.synchronize()
            check(replay, replay_output, replay._workspace.workspace)
        graph.reset()
    except BaseException:
        if world > 1:
            # A rank-local failure can leave a peer inside a collective launch.
            layers.clear()
        raise
    finally:
        for layer in reversed(layers):
            layer.destroy()
        clear_cache()


@pytest.mark.arch_blackwell
@pytest.mark.parametrize(
    "kind,requested",
    [
        ("nvfp4", "genphase"),
        ("mxfp8_e4m3", "genphase"),
        ("mxfp8_e5m2", "genphase"),
        ("mxfp4_mxfp8", "genphase"),
        ("mxfp8_e4m3", "inference"),
    ],
)
def test_auto_variant_single_rank(
    kind, requested, blackwell_bootstrap, monkeypatch, tmp_path
):
    if blackwell_bootstrap.world_size != 1:
        pytest.skip("requires one rank")
    _check_auto_variant(kind, requested, blackwell_bootstrap, monkeypatch, tmp_path)


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8_e4m3", "mxfp4_mxfp8"])
def test_auto_variant_multirank(kind, blackwell_bootstrap, monkeypatch, tmp_path):
    if blackwell_bootstrap.world_size < 2:
        pytest.skip("requires at least two ranks")
    _check_auto_variant(kind, "genphase", blackwell_bootstrap, monkeypatch, tmp_path)


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"])
@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_fixed_variant_capacity_replay(
    kind, variant, blackwell_bootstrap, monkeypatch, tmp_path
):
    bootstrap = blackwell_bootstrap
    if bootstrap.world_size < 2:
        pytest.skip("requires at least two ranks")
    rank, world = bootstrap.rank, bootstrap.world_size
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    tuner = AutoTuner.get()
    tuner.clear_cache()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    generator = torch.Generator(device="cuda").manual_seed(913 + rank)
    hidden, intermediate = 512, 256
    weights = moe_ep.MoEWeightPack(
        (
            torch.randn(4, 2 * intermediate, hidden, device="cuda", generator=generator)
            / hidden**0.5
        ).bfloat16(),
        (
            torch.randn(4, hidden, intermediate, device="cuda", generator=generator)
            / intermediate**0.5
        ).bfloat16(),
    )
    ids = (
        torch.rand(64 - rank, 4 * world, device="cuda", generator=generator)
        .topk(3, dim=-1)
        .indices
    )
    tensors = moe_ep.MoEEpTensors(
        torch.randn(64 - rank, hidden, device="cuda", generator=generator).bfloat16(),
        ids.int(),
        torch.full_like(ids, 1 / 3, dtype=torch.float32),
    )
    sweep = native._sweep_sm100_mega_moe
    calls = []

    def measure(*args, **kwargs):
        assert kwargs["make_trial"] is not None
        kwargs.update(warmup_iters=1, timed_iters=2, calls_per_sample=1)
        kwargs["candidates"] = kwargs["candidates"][:1]
        calls.append(args[3].config.max_tokens_per_rank)
        return sweep(*args, **kwargs)

    monkeypatch.setattr(native, "_sweep_sm100_mega_moe", measure)
    layers = []
    graph = torch.cuda.CUDAGraph()
    root = str(tmp_path / "managed")

    def check(output, indices, expected):
        error = torch.tensor(pkg.output_error(output, indices, expected), device="cuda")
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        assert error.item() < 0.02

    try:
        for capacity in (64, 128):
            layer = MoEEpMegaLayer(
                bootstrap,
                moe_ep.FleetParams(4 * world, capacity, hidden),
                weights,
                moe_ep.MegaConfig(
                    megakernel=config(kind, variant),
                    transformed_weights=layers[0].get_transformed_weights()
                    if layers
                    else None,
                ),
            )
            layers.append(layer)
            with autotune_v2(
                mode="tune" if capacity == 64 else "replay", cache_root=root
            ):
                layer.warmup(tensors)
            assert calls == [64]
            assert layer.get_tuned_knobs() == layers[0].get_tuned_knobs()
            indices, expected = pkg.sampled_reference(
                layer._workspace, *layer.get_transformed_weights(), tensors.num_tokens
            )
            output = layer.forward(tensors)
            check(output, indices, expected)
        layer = layers[-1]
        previous = layer._workspace
        with torch.cuda.graph(graph):
            captured = layer.forward(tensors)
        with autotune_v2(cache_root=root):
            layer.warmup(tensors)
        assert calls == [64, 128]
        assert layer._workspace is not previous
        assert previous in layer._retired_tuning_workspaces
        graph.replay()
        torch.cuda.synchronize()
        check(captured, indices, expected)
        records = tuner.get_protocol_records(tuning_protocol.NAMESPACE).values()
        capacities = [{r["problem"]["max_tokens_per_rank"] for r in records}]
        dist.broadcast_object_list(capacities, src=0)
        assert capacities == [{64, 128}]
        monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
        fixed_knobs = {**layer.get_tuned_knobs(), "schedule_policy": ("grouped", 1)}
        assert knob_cache.record_knobs(
            fixed_knobs, layer._workspace.config, live_tokens=64, p50_us=1.0
        )
        for mode in (None, "cache"):
            fixed = MoEEpMegaLayer(
                bootstrap,
                moe_ep.FleetParams(4 * world, 128, hidden),
                None,
                moe_ep.MegaConfig(
                    megakernel=config(kind, variant, knobs=mode),
                    transformed_weights=layer.get_transformed_weights(),
                ),
            )
            layers.append(fixed)
            with autotune_v2(cache_root=root):
                fixed.warmup(tensors)
            assert (fixed._workspace.config.schedule_policy == ("grouped", 1)) == (
                mode == "cache"
            )
            assert fixed.live_token_buckets(128) == ([64] if mode == "cache" else [])
            check(fixed.forward(tensors), indices, expected)
        assert calls == [64, 128]
        graph.replay()
        torch.cuda.synchronize()
        check(captured, indices, expected)
        graph.reset()
    except BaseException:
        layers.clear()
        raise
    finally:
        for layer in reversed(layers):
            layer.destroy()
        tuner.clear_cache()
        tuner._managed_cache = None
        tuner._managed_stores.clear()
