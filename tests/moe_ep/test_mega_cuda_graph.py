"""CUDA graph capture/replay for the cutedsl mega paths (single rank).

Contract under test:

1. ``MoEEpMegaLayer.warmup()`` forces every lazy host-side step (workspace
   alloc, ``cute.compile``, one real launch) eagerly.
2. After warmup, ``layer.forward`` is capturable in a ``torch.cuda.CUDAGraph``
   and replays match eager forwards bit-exactly (default non-ikr configs are
   deterministic), including replays over in-place-mutated input buffers.
3. Host-side compile/alloc/free paths raise loudly if they would fire
   mid-capture instead of silently corrupting the graph.

Run on one Blackwell GPU from the FlashInfer repo root (no torchrun required)::

    cd /path/to/flashinfer
    export PYTHONPATH="${PWD}:${PYTHONPATH}"
    MEGA_NO_DIST=1 CUDA_VISIBLE_DEVICES=0 pytest \\
        tests/moe_ep/test_mega_cuda_graph.py -v \\
        -m arch_blackwell --confcutdir=tests/moe_ep
"""

from __future__ import annotations

import pytest

pytest.importorskip("flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification")

from .test_nvfp4_cutedsl_kernel_vs_reference import (  # noqa: E402, F401 -- shared pytest fixture
    w4a16_single_rank_runtime,
)


def _require_blackwell():
    import torch

    from flashinfer.utils import get_compute_capability

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cap = get_compute_capability(torch.device("cuda"))
    if cap[0] != 10:
        pytest.skip(f"cutedsl mega kernels need sm_100/sm_103; got sm_{cap[0]}{cap[1]}")


def _single_rank_layer(
    backend_name: str,
    hidden: int = 2048,
    intermediate: int = 1024,
    knobs=None,
    quantize_input: bool = True,
    config_overrides: dict | None = None,
):
    """MoEEpMegaLayer on one rank (MEGA_NO_DIST) with bf16 staging."""
    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpMegaLayer,
        MoEWeightPack,
        Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    )

    num_experts = 4
    topk = 4
    max_tokens = 64

    g = torch.Generator(device="cuda").manual_seed(21)
    w13 = torch.randn(
        num_experts,
        2 * intermediate,
        hidden,
        dtype=torch.bfloat16,
        device="cuda",
        generator=g,
    )
    w2 = torch.randn(
        num_experts,
        hidden,
        intermediate,
        dtype=torch.bfloat16,
        device="cuda",
        generator=g,
    )

    config_type = {
        "nvfp4": Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        "mxfp8": Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        "w4a16": Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    }[backend_name]
    options = (
        {"knobs": {} if knobs is None else knobs} if backend_name == "w4a16" else {}
    )
    if config_overrides:
        options.update(config_overrides)
    mk = config_type(
        intermediate_size=intermediate, top_k=topk, gate_up_clamp=10.0, **options
    )

    layer = MoEEpMegaLayer(
        bootstrap=BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False),
        fleet_params=FleetParams(
            num_experts=num_experts,
            max_tokens_per_rank=max_tokens,
            token_hidden_size=hidden,
        ),
        weights=MoEWeightPack(w13=w13, w2=w2),
        backend=MegaConfig(
            megakernel=mk,
            quantize_input=quantize_input,
            preprocess_weights=True,
        ),
    )
    return layer, dict(
        hidden=hidden,
        num_experts=num_experts,
        topk=topk,
        max_tokens=max_tokens,
        id_dtype={"nvfp4": torch.int64, "mxfp8": torch.int64, "w4a16": torch.int32}[
            backend_name
        ],
    )


def _random_batch(problem: dict, *, seed: int, num_tokens: int = 32):
    import torch

    from flashinfer.moe_ep import MoEEpTensors

    g = torch.Generator(device="cuda").manual_seed(seed)
    hidden_states = torch.randn(
        num_tokens,
        problem["hidden"],
        dtype=torch.bfloat16,
        device="cuda",
        generator=g,
    )
    scores = torch.randn(
        num_tokens,
        problem["num_experts"],
        dtype=torch.float32,
        device="cuda",
        generator=g,
    )
    topk_weights, topk_ids = torch.topk(
        scores, problem["topk"], dim=-1, largest=True, sorted=False
    )
    return MoEEpTensors(
        hidden_states=hidden_states,
        topk_ids=topk_ids.to(problem["id_dtype"]),
        topk_weights=topk_weights.to(torch.float32),
    )


@pytest.mark.arch_blackwell
@pytest.mark.parametrize(
    "backend_name,quantize_input,input_layout",
    [("nvfp4", True, "contiguous"), ("mxfp8", True, "contiguous")]
    + [
        ("w4a16", True, layout)
        for layout in ("contiguous", "transposed", "offset", "strided")
    ]
    + [("w4a16", False, "contiguous")],
)
@pytest.mark.parametrize(
    "hidden,intermediate",
    [
        (2048, 1024),
        # %64-but-not-%128: the relaxed cutedsl bound. nvfp4 keeps the fused
        # stage (%64 gate); mxfp8 falls back to torch staging (%128 gate) —
        # both must stay capturable and bit-exact.
        (1600, 832),
    ],
)
def test_mega_layer_graph_capture_replay_matches_eager(
    monkeypatch,
    request,
    backend_name,
    quantize_input,
    input_layout,
    hidden,
    intermediate,
):
    import torch
    from flashinfer.moe_ep import MoEEpTensors

    _require_blackwell()
    if backend_name == "mxfp8" and hidden % 128:
        pytest.skip("mxfp8 requires hidden % 128 == 0")

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    if backend_name == "w4a16":
        request.getfixturevalue("w4a16_single_rank_runtime")
    layer, problem = _single_rank_layer(
        backend_name,
        hidden,
        intermediate,
        knobs="auto" if backend_name == "w4a16" else None,
        quantize_input=quantize_input,
    )
    graph = None
    try:
        t = _random_batch(problem, seed=3)
        if input_layout in ("transposed", "offset"):
            t.topk_ids = t.topk_ids.to(torch.int64)

        def view(source):
            if input_layout == "contiguous":
                return source
            if input_layout == "transposed":
                return source.t().contiguous().t()
            if input_layout == "offset":
                storage = torch.empty(
                    source.numel() + 1, dtype=source.dtype, device=source.device
                )
                return storage[1:].view_as(source).copy_(source)
            if input_layout == "strided":
                storage = torch.empty(
                    (source.shape[0], 2 * source.shape[1]),
                    dtype=source.dtype,
                    device=source.device,
                )
                return storage[:, ::2].copy_(source)
            raise AssertionError(input_layout)

        t = MoEEpTensors(
            *(view(x) for x in (t.hidden_states, t.topk_ids, t.topk_weights))
        )
        control = MoEEpTensors(
            *(
                x.clone(memory_format=torch.contiguous_format)
                for x in (t.hidden_states, t.topk_ids, t.topk_weights)
            )
        )

        # 1) Warmup includes the real collective autotune sweep for knobs="auto".
        # Later eager/capture/replay calls use the selected callable normally.
        layer.warmup(t if backend_name == "w4a16" else None)

        # Eager reference on the real batch after warmup.
        y_eager = layer.forward(control).clone()
        torch.cuda.synchronize()

        # 2) Capture one forward. The graph's input buffers are t's tensors
        # (stage_inputs reads them); its output is the tensor forward()
        # returned at capture time.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_graph = layer.forward(t)

        # 3) Replay on the captured inputs: must reproduce eager bit-exactly
        # (default configs are deterministic; ikr would need tolerance).
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_graph, y_eager)

        # 4) Replay after mutating the input buffers in place: graph output
        # must track new data and match a fresh eager forward.
        t2 = _random_batch(problem, seed=11)
        t.hidden_states.copy_(t2.hidden_states)
        t.topk_ids.copy_(t2.topk_ids)
        t.topk_weights.copy_(t2.topk_weights)

        graph.replay()
        torch.cuda.synchronize()
        y_replay = y_graph.clone()

        y_eager2 = layer.forward(t)
        torch.cuda.synchronize()
        assert torch.equal(y_replay, y_eager2)
    finally:
        if graph is not None:
            graph.reset()
        layer.destroy()


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("backend_name", ["nvfp4", "w4a16"])
def test_mega_layer_capture_without_warmup_raises(monkeypatch, request, backend_name):
    """Lazy workspace alloc inside capture must fail loudly, not corrupt."""
    import torch

    _require_blackwell()

    from flashinfer.moe_ep import MoEEpConfigError

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    if backend_name == "w4a16":
        request.getfixturevalue("w4a16_single_rank_runtime")
    layer, problem = _single_rank_layer(backend_name)
    try:
        t = _random_batch(problem, seed=5)
        graph = torch.cuda.CUDAGraph()
        with (
            pytest.raises(MoEEpConfigError, match="warmup"),
            torch.cuda.graph(graph),
        ):
            layer.forward(t)
    finally:
        layer.destroy()


@pytest.mark.arch_blackwell
def test_mega_compute_output_none_returns_workspace_view(monkeypatch):
    """compute(output=None) is a zero-copy view, bit-equal to the copy path."""
    import torch

    _require_blackwell()

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    layer, problem = _single_rank_layer("nvfp4")
    try:
        layer.warmup()
        t = _random_batch(problem, seed=42)
        y_copy = layer.forward(t).clone()
        torch.cuda.synchronize()

        kernel, ws, transformed = layer._kernel, layer._workspace, layer._transformed
        kernel.stage_inputs(t, ws, quantize_input=True)
        view = kernel.compute(ws, transformed, output=None)
        torch.cuda.synchronize()
        assert view.data_ptr() == ws.output_activation.data_ptr()
        assert torch.equal(view, y_copy)
    finally:
        layer.destroy()


@pytest.mark.arch_blackwell
def test_mega_layer_forward_output_view_public_api(monkeypatch):
    """The public opt-in returns the same workspace view as output=None."""
    import torch

    _require_blackwell()

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    layer, problem = _single_rank_layer("nvfp4")
    try:
        layer.warmup()
        assert layer.supports_output_view
        workspace = layer._workspace
        for num_tokens, seed in ((64, 60), (32, 61), (64, 62), (0, 63), (48, 64)):
            t = _random_batch(problem, seed=seed, num_tokens=num_tokens)
            y_copy = layer.forward(t).clone()
            y_view = layer.forward(t, return_workspace_view=True)
            torch.cuda.synchronize()
            assert y_view.shape == (num_tokens, problem["hidden"])
            if num_tokens:
                assert y_view.data_ptr() == workspace.output_activation.data_ptr()
            assert torch.equal(y_view, y_copy)
    finally:
        layer.destroy()


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("backend_name", ["nvfp4", "w4a16"])
def test_mega_layer_multi_size_graphs_and_eager_interleave(
    monkeypatch, request, backend_name
):
    """Engine pattern: one graph per batch size + eager calls, interleaved.

    Regression test for the tail-mask memo bug: a small-size graph replayed
    after a larger one (or an eager call after replays) must not leave the
    larger batch's rows live in the shared workspace — stale live rows
    dispatch garbage work and can change outputs.
    """
    import torch

    _require_blackwell()

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    if backend_name == "w4a16":
        request.getfixturevalue("w4a16_single_rank_runtime")
    layer, problem = _single_rank_layer(backend_name)
    output_view = {"nvfp4": True, "w4a16": False}[backend_name]
    try:
        t64 = _random_batch(problem, seed=51, num_tokens=64)
        t32 = _random_batch(problem, seed=52, num_tokens=32)
        layer.warmup(t64 if backend_name == "w4a16" else None)

        y64_ref = layer.forward(t64, return_workspace_view=output_view).clone()
        y32_ref = layer.forward(t32, return_workspace_view=output_view).clone()
        torch.cuda.synchronize()

        g64 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g64):
            y64_g = layer.forward(t64, return_workspace_view=output_view)
        g32 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g32):
            y32_g = layer.forward(t32, return_workspace_view=output_view)

        # Small replay AFTER large replay: the 64-row staging must not leak
        # into the 32-row step.
        g64.replay()
        g32.replay()
        torch.cuda.synchronize()
        assert torch.equal(y32_g, y32_ref), "g32 after g64 diverged (stale rows)"
        g32.replay()
        g64.replay()
        torch.cuda.synchronize()
        assert torch.equal(y64_g, y64_ref)

        # Eager after replays: host-side state must not trust counts the
        # replays never updated.
        g64.replay()
        y32_eager = layer.forward(t32)
        torch.cuda.synchronize()
        assert torch.equal(y32_eager, y32_ref), "eager after replay diverged"

        if backend_name == "nvfp4":
            # Zero-copy view sizing must reflect the ACTUAL staged count even on
            # capture-touched buffers (regression: memo poisoning made the view
            # capacity-sized during engine capture warmup).
            kernel, ws, transformed = (
                layer._kernel,
                layer._workspace,
                layer._transformed,
            )
            kernel.stage_inputs(t32, ws, quantize_input=True)
            view = kernel.compute(ws, transformed, output=None)
            torch.cuda.synchronize()
            assert view.shape[0] == t32.hidden_states.shape[0]
            assert torch.equal(view, y32_ref)
    finally:
        layer.destroy()


@pytest.mark.arch_blackwell
def test_w4a16_scalar_epilogue_survives_captured_tensor_override(monkeypatch, request):
    """Replaying a graph that copies a noncontiguous epilogue override into
    workspace.<name> must not corrupt subsequent eager calls using a configured
    scalar epilogue value."""
    import torch

    from flashinfer.moe_ep import MoEEpTensors

    _require_blackwell()
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    request.getfixturevalue("w4a16_single_rank_runtime")

    layer, problem = _single_rank_layer("w4a16", config_overrides={"fc2_alpha": 2.0})
    graph = None
    try:
        t_default = _random_batch(problem, seed=71, num_tokens=32)
        layer.warmup(t_default)
        y_default = layer.forward(t_default).clone()
        torch.cuda.synchronize()

        noncontig_alpha = torch.full(
            (2 * problem["num_experts"],), 3.0, dtype=torch.float32, device="cuda"
        )[::2]
        assert not noncontig_alpha.is_contiguous()
        t_override = MoEEpTensors(
            hidden_states=t_default.hidden_states,
            topk_ids=t_default.topk_ids,
            topk_weights=t_default.topk_weights,
            fc2_alpha=noncontig_alpha,
        )
        y_override_ref = layer.forward(t_override).clone()
        torch.cuda.synchronize()
        assert not torch.equal(y_override_ref, y_default)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_graph = layer.forward(t_override)

        # Interleave eager default -> graph replay (writes 3.0 into workspace.fc2_alpha)
        # -> eager default (must still use configured scalar 2.0).
        y_before = layer.forward(t_default).clone()
        graph.replay()
        y_after = layer.forward(t_default).clone()
        torch.cuda.synchronize()

        assert torch.equal(y_before, y_default)
        assert torch.equal(y_graph, y_override_ref)
        assert torch.equal(y_after, y_default)
    finally:
        if graph is not None:
            graph.reset()
        layer.destroy()


@pytest.mark.arch_blackwell
def test_w4a16_peer_device_config_epilogue_scales(monkeypatch, request):
    """Configured epilogue scale tensors on a peer CUDA device must copy into
    the layer's workspace rather than direct-binding across devices."""
    import torch

    _require_blackwell()
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    request.getfixturevalue("w4a16_single_rank_runtime")

    num_experts = 4
    gen = torch.Generator(device="cuda:0").manual_seed(79)
    fc1_alpha_local = torch.rand(
        num_experts, device="cuda:0", dtype=torch.float32, generator=gen
    )
    fc2_alpha_local = torch.rand(
        num_experts, device="cuda:0", dtype=torch.float32, generator=gen
    )
    fc1_norm_local = torch.rand(
        num_experts, device="cuda:0", dtype=torch.float32, generator=gen
    )
    fc1_alpha_peer = fc1_alpha_local.to("cuda:1")
    fc2_alpha_peer = fc2_alpha_local.to("cuda:1")
    fc1_norm_peer = fc1_norm_local.to("cuda:1")

    peer_layer, problem = _single_rank_layer(
        "w4a16",
        config_overrides={
            "fc1_alpha": fc1_alpha_peer,
            "fc2_alpha": fc2_alpha_peer,
            "fc1_norm_const": fc1_norm_peer,
        },
    )
    local_layer, _ = _single_rank_layer(
        "w4a16",
        config_overrides={
            "fc1_alpha": fc1_alpha_local,
            "fc2_alpha": fc2_alpha_local,
            "fc1_norm_const": fc1_norm_local,
        },
    )
    try:
        batch = _random_batch(problem, seed=83, num_tokens=32)
        peer_layer.warmup(batch)
        local_layer.warmup(batch)

        y_peer = peer_layer.forward(batch).clone()
        y_local = local_layer.forward(batch).clone()
        torch.cuda.synchronize()
        assert torch.equal(y_peer, y_local)

        # In-place peer updates must still propagate via the workspace copy.
        fc1_alpha_local.mul_(1.5)
        fc2_alpha_local.mul_(0.75)
        fc1_norm_local.mul_(1.25)
        fc1_alpha_peer.copy_(fc1_alpha_local)
        fc2_alpha_peer.copy_(fc2_alpha_local)
        fc1_norm_peer.copy_(fc1_norm_local)
        torch.cuda.synchronize()

        y_local_updated = local_layer.forward(batch).clone()
        y_peer_updated = peer_layer.forward(batch).clone()
        torch.cuda.synchronize()
        assert not torch.equal(y_local_updated, y_local)
        assert torch.equal(y_peer_updated, y_local_updated)
    finally:
        peer_layer.destroy()
        local_layer.destroy()


@pytest.mark.arch_blackwell
def test_w4a16_aliased_workspace_epilogue_scales(monkeypatch, request):
    """Passing a workspace epilogue or token-staging buffer as a scale must
    preserve the supplied scale value without breaking direct binding for
    independent tensors."""
    import torch

    from flashinfer.moe_ep import MoEEpTensors

    _require_blackwell()
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    request.getfixturevalue("w4a16_single_rank_runtime")

    layer, problem = _single_rank_layer("w4a16")
    ref_layer, _ = _single_rank_layer("w4a16")
    try:
        num_experts = problem["num_experts"]
        batch = _random_batch(problem, seed=89, num_tokens=32)
        layer.warmup(batch)
        ref_layer.warmup(batch)

        ws = layer._workspace
        ws.fc2_alpha.fill_(2.0)
        noncontig_fc2 = torch.full(
            (2 * num_experts,), 3.0, dtype=torch.float32, device="cuda"
        )[::2]
        assert not noncontig_fc2.is_contiguous()
        t_aliased = MoEEpTensors(
            hidden_states=batch.hidden_states,
            topk_ids=batch.topk_ids,
            topk_weights=batch.topk_weights,
            fc1_alpha=ws.fc2_alpha,
            fc2_alpha=noncontig_fc2,
        )
        y_aliased = layer.forward(t_aliased).clone()

        t_ref = MoEEpTensors(
            hidden_states=batch.hidden_states,
            topk_ids=batch.topk_ids,
            topk_weights=batch.topk_weights,
            fc1_alpha=torch.full(
                (num_experts,), 2.0, dtype=torch.float32, device="cuda"
            ),
            fc2_alpha=torch.full(
                (num_experts,), 3.0, dtype=torch.float32, device="cuda"
            ),
        )
        y_ref = ref_layer.forward(t_ref).clone()
        torch.cuda.synchronize()
        assert torch.equal(y_aliased, y_ref)

        # Aliasing a token-staging buffer (ws.topk_weights[0]) must copy the
        # scale before fused staging overwrites ws.topk_weights.
        assert ws.topk_weights[0].shape == (num_experts,)
        ws.topk_weights[0].fill_(2.0)
        t_staging_aliased = MoEEpTensors(
            hidden_states=batch.hidden_states,
            topk_ids=batch.topk_ids,
            topk_weights=batch.topk_weights,
            fc2_alpha=ws.topk_weights[0],
        )
        y_staging_aliased = layer.forward(t_staging_aliased).clone()

        indep_scale = torch.full(
            (num_experts,), 2.0, dtype=torch.float32, device="cuda"
        )
        t_indep = MoEEpTensors(
            hidden_states=batch.hidden_states,
            topk_ids=batch.topk_ids,
            topk_weights=batch.topk_weights,
            fc2_alpha=indep_scale,
        )
        layer._kernel.stage_inputs(t_indep, ws, quantize_input=False)
        assert ws._live_fc2_alpha is indep_scale
        y_layer_indep = layer.forward(t_indep).clone()
        y_indep = ref_layer.forward(t_indep).clone()
        torch.cuda.synchronize()
        assert torch.equal(y_staging_aliased, y_indep)
        assert torch.equal(y_layer_indep, y_indep)
    finally:
        layer.destroy()
        ref_layer.destroy()
