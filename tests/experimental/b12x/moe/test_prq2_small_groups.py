"""P2 G32/G16 (P2_B32 / P2_B16) A4: plan contracts and CPU models of the index math.

The staged phases stage, per row and seed window, the aligned scale words that
hold the window's groups (prq_staging.stage_prq2_seed_block_small_groups) and
decode one sign per B word and one SFB byte per K16 block
(prq2_b_fragments_small_groups).  The fused A4 loop keeps one aligned scale word
per row and K64 slice (W4A16GemmKernel prq2_rows_g16).  The models below repeat
that integer math and check that every read byte was copied and is the right
group.  GPU numerics are checked by the kernel gates on GB10.
"""

from dataclasses import replace
import itertools

import pytest

from b12x.moe._shared.execution import (
    ScaleEncoding,
    make_moe_spec,
    plan_moe_weight_preparation,
)
from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401


def _spec(quant_mode, group, activation="relu2"):
    return make_moe_spec(
        quant_mode=quant_mode,
        source_format="prq2",
        activation=activation,
        io_dtype="bfloat16",
        w13_layout="w13",
        prq2_group_size=group,
    )


@pytest.mark.parametrize("group", [16, 32, 64, 256])
@pytest.mark.parametrize("activation", ["relu2", "silu"])
def test_a4_plan_selects_prq_row_formats(group, activation):
    specs = [_spec("nvfp4", group, activation), _spec("w4a16", group, activation)]
    plan = plan_moe_weight_preparation(
        specs, num_experts=2, hidden_size=256, intermediate_size=256
    )
    assert specs[0].source_weight_scale is ScaleEncoding(f"prq2_g{group}")
    assert plan.w4a16_scale_format == f"prq2_r{group}"
    for bits in (1, 3):
        rows = replace(plan, prq_codec=f"p{bits}").w4a16_scale_format
        assert rows == f"prq{bits}_r{group}"


@pytest.mark.parametrize("group", [16, 32])
def test_a16_only_plan_keeps_the_paired_format(group):
    plan = plan_moe_weight_preparation(
        _spec("w4a16", group), num_experts=2, hidden_size=128, intermediate_size=256
    )
    assert plan.w4a16_scale_format == f"prq2_g{group}"


@pytest.mark.parametrize("codec", ["p1", "p2", "p3"])
def test_g256_a16_uses_row_planes(codec):
    plan = plan_moe_weight_preparation(
        _spec("w4a16", 256),
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
        prq_codec=codec,
    )
    assert plan.quant_modes == {"w4a16"}
    assert plan.w4a16_scale_format == f"prq{codec[1]}_r256"


def test_gated_a4_small_groups_admit_i_64_but_relu2_keeps_i_128():
    plan_moe_weight_preparation(
        _spec("nvfp4", 32, "silu"),
        num_experts=2,
        hidden_size=256,
        intermediate_size=192,
    )
    with pytest.raises(ValueError, match="divisible by 128"):
        plan_moe_weight_preparation(
            _spec("nvfp4", 32, "relu2"),
            num_experts=2,
            hidden_size=256,
            intermediate_size=192,
        )


def test_a4_small_groups_admit_an_a16_cutoff():
    """A16 decode runs on the same prq2_r32/r16 planes (W4A16 A16 mode, K64 tiles)."""
    import torch

    pytest.importorskip("cuda.bindings")  # b12x.moe.fused_moe imports the CUDA driver
    from b12x.moe import fused_moe as moe

    moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq2_group_size=32, w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=8
        ),
        geometry=moe.MoEGeometry(num_experts=2, hidden_size=256, intermediate_size=256),
    )


@pytest.mark.parametrize("h,i", [(384, 256), (256, 320)])
def test_g256_requires_whole_groups_in_both_projections(h, i):
    with pytest.raises(ValueError, match="H and I divisible by 256"):
        plan_moe_weight_preparation(
            _spec("nvfp4", 256, "silu"),
            num_experts=2,
            hidden_size=h,
            intermediate_size=i,
        )


# --- staged phases: copy and read model ----------------------------------------


def _row_bytes(group, chunks):
    # prq_staging.prq2_small_group_row_bytes
    groups = 4 * chunks // (group // 16)
    max_offset = 0 if group == 16 else 2
    words = (max_offset + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def _shift(row, units, chunks):
    return (row * units) & (chunks - 1)


def _staged_bytes(row_base, row, units, g16, block, chunks):
    """Global scale byte -> slot byte offset that the staging copies for one row."""
    per_unit = 4 // g16
    groups = units * per_unit
    start = block * chunks - _shift(row, units, chunks)
    first_unit = max(start, 0)
    last_unit = min(start + chunks, units) - 1
    if last_unit < first_unit:
        return {}
    first = first_unit * per_unit
    last = last_unit * per_unit + per_unit - 1
    byte = (row_base + row) * groups + first
    words = (((byte & 3) + last - first) >> 2) + 1
    assert words * 4 <= _row_bytes(16 * g16, chunks), "slot row too small"
    word = byte >> 2
    return {4 * (word + w) + p: 4 * w + p for w in range(words) for p in range(4)}


@pytest.mark.parametrize(
    "g16,chunks,units",
    list(itertools.product((1, 2), (2, 4), (1, 2, 3, 11, 12, 21, 42, 64))),
)
def test_staged_small_group_reads_hit_copied_group_bytes(g16, chunks, units):
    per_unit = 4 // g16
    groups = units * per_unit
    for row_base in (0, 128, 384):
        for row in range(0, 128, 7):
            for k64 in range(units):
                unit = k64 + _shift(row, units, chunks)
                window = unit // chunks
                copied = _staged_bytes(row_base, row, units, g16, window, chunks)
                # prq2_b_fragments_small_groups / prq2_small_group_scales.
                first_unit = max(window * chunks + k64 - unit, 0)
                offset = (row * groups + first_unit * per_unit) & 3
                first = offset + (k64 - first_unit) * per_unit
                for block in range(4):  # K16 blocks of the slice
                    slot_byte = first + block // g16
                    want = (row_base + row) * groups + (4 * k64 + block) // g16
                    assert copied.get(want) == slot_byte


# --- fused A4 loop: one aligned word per row and K64 slice ------------------------


@pytest.mark.parametrize("group,k", [(16, 704), (16, 4096), (32, 704), (32, 2688)])
def test_fused_loop_slice_groups_share_one_aligned_word(group, k):
    per_slice = 64 // group
    groups = k // group
    for row in range(0, 64, 3):
        for k64 in range(k // 64):
            set_group = k64 * per_slice  # group + set_idx * 64 / G
            byte = row * groups + set_group
            offset = byte & 3
            # Words c and c + 4 of lane c: K16 blocks c // 2 and 2 + c // 2.
            for c in range(4):
                for blk in (c >> 1, 2 + (c >> 1)):
                    b = offset + blk // (group // 16)
                    assert b < 4
                    assert (byte >> 2) * 4 + b == row * groups + (4 * k64 + blk) // (
                        group // 16
                    )


# ---------------------------------------------------------------- GPU (SM12x) checks


def _require_gpu():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cutlass")
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("P2 G32/G16 A4 runs on SM120/SM121")
    return device


def _plan(geometry, nonlinearity, group):
    import torch
    from b12x.moe import fused_moe as moe

    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq2_group_size=group, w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=nonlinearity, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


def _random_p2(e, n13, h, i, gen, device, group, replicate_from=None):
    """Random P2 seeds and signed scales; replicate_from=128 repeats each G128
    scale over its 128 / group small groups (same values as the G128 planes)."""
    import torch
    from b12x.moe import fused_moe as moe

    def seeds(rows, k):
        return (
            torch.randint(0, 65536, (e, rows, k // 8), generator=gen)
            .to(torch.uint16)
            .to(device)
        )

    def scales(rows, k):
        g = replicate_from or group
        s = (torch.randn(e, rows, k // g, generator=gen) * 0.02).to(torch.float8_e4m3fn)
        if replicate_from:
            s = (
                s.view(torch.uint8)
                .repeat_interleave(replicate_from // group, -1)
                .view(torch.float8_e4m3fn)
            )
        return s.to(device)

    return moe.PRQ2Weights(
        w13_seeds=seeds(n13, h).view(torch.uint8),
        w13_scales=scales(n13, h),
        w2_seeds=seeds(h, i).view(torch.uint8),
        w2_scales=scales(h, i),
    )


def _with_scales(weights, w13_scales, w2_scales):
    from b12x.moe import fused_moe as moe

    return moe.PRQ2Weights(
        w13_seeds=weights.w13_seeds,
        w13_scales=w13_scales,
        w2_seeds=weights.w2_seeds,
        w2_scales=w2_scales,
    )


def _nvfp4_control(weights, geometry, activation, device):
    """ModelOpt NVFP4 experts with the expanded P2 payload and per-K16 scales."""
    import torch
    from b12x.moe import fused_moe as moe

    from .prq2_validation import expand_prq2_projection

    e, h, i = geometry
    up, up_sf = expand_prq2_projection(
        weights.w13_seeds, weights.w13_scales, codec="p2"
    )
    down, down_sf = expand_prq2_projection(
        weights.w2_seeds, weights.w2_scales, codec="p2"
    )
    one = torch.ones(1, dtype=torch.float32, device=device)
    packed = moe.PackedWeights(
        w13=up,
        w2=down,
        w13_block_scales=up_sf,
        w2_block_scales=down_sf,
        w13_global_scales=one.expand(e).contiguous(),
        w2_global_scales=one.expand(e).contiguous(),
        input_scale=one,
        intermediate_scale=one,
        immutable_input_scales=True,
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=activation, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    return moe.prepare_weights(plan=plan, weights=packed)


def _run(experts, x, ids, weights, override=None, graph=False):
    """test_prq2_hybrid._run with an optional MoeDecodeConfig override. graph: also
    capture the call in a CUDA graph, replay it into a fresh output, and return
    (plan, eager output, replayed output)."""
    import torch
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall

    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=x.shape[0], top_k=ids.shape[1]),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
        override=override,
    )
    owned = {}

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
            for spec in state.scratch.scratch_specs()
        )
        owned["scratch"] = scratch
        out = torch.empty_like(x)
        binding = state.bind(
            a=x, topk_ids=ids, topk_weights=weights, output=out, scratch=scratch
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(scratch, binding)
        )

    with PreparationSession(
        device=x.device, autotune=False, compile_workers=0
    ) as session:
        if hasattr(plan, "variants"):
            request = plan.request(
                name="prq2-small-groups",
                prepare_calls={n: prepare_call for n in plan.token_counts},
            )
        else:
            request = plan.request(name="prq2-small-groups", prepare_call=prepare_call)
        session.prepare((request,))
        output = torch.empty_like(x)
        binding = moe.bind(
            plan,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=output,
            scratch=owned["scratch"],
        )
        moe.run(binding=binding)
        torch.cuda.synchronize()
        eager = output.clone()
        if not graph:
            return plan, eager
        output.zero_()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            moe.run(binding=binding)
        output.zero_()
        captured.replay()
        torch.cuda.synchronize()
        return plan, eager, output.clone()


def _staged_config():
    """The plugin's staged ReLU2 prefill config (prq2_vllm b12x_moe._staged_prefill_config):
    above the fused A4 loop, P2 G32/G16 always runs these phases."""
    from b12x.moe import fused_moe as moe

    return moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_share_input=True,
        nvfp4_materialize_intermediate=True,
    )


def _g128_scales(scales, group):
    # The first small group of each K128 holds the replicated G128 byte.
    return scales[..., :: 128 // group].contiguous()


# ReLU2 at Nemotron-H routed (FC2 K 2688 = 21 K128), GeGLU at Gemma 4 I 768.
GPU_CASES = [
    ((240, 1024, 1536), 9, "relu2"),
    ((512, 1024, 2688), 22, "relu2"),
    ((128, 2816, 768), 8, "gelu_tanh"),
]
# 1 and 8: fused A4 loop (M8 route blocks); 128: fused loop (M16); 512: staged phases.
GPU_TOKENS = [1, 8, 128, 512]


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", GPU_TOKENS)
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES)
def test_small_group_a4_matches_the_nvfp4_control(
    geometry, topk, activation, tokens, group
):
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import check_a4_equivalence
    from .test_prq3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(3203 + group)
    weights = _random_p2(
        e, (1 if activation == "relu2" else 2) * i, h, i, gen, device, group
    )
    experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == f"prq2_r{group}"
    control = _nvfp4_control(weights, geometry, activation, device)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    _, actual = _run(experts, x, ids, route_weights)
    # Above the fused A4 loop G32/G16 run the staged phases; give the control the same path.
    override = _staged_config() if tokens > 128 and activation == "relu2" else None
    _, expected = _run(control, x, ids, route_weights, override)
    check_a4_equivalence(
        actual, expected, absolute_bound=_bf16_output_bound(expected.float())
    )


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES[1:])
def test_replicated_small_groups_equal_the_g128_kernel(
    geometry, topk, activation, tokens, group
):
    """G32/G16 planes that repeat the G128 bytes give the MMA the same operands as
    the G128 kernel: outputs must be bit-identical where the G128 path is
    deterministic (two G128 runs equal), else within the A4 equivalence bound."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import check_a4_equivalence
    from .test_prq3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(1283 + group)
    small = _random_p2(
        e,
        (1 if activation == "relu2" else 2) * i,
        h,
        i,
        gen,
        device,
        group,
        replicate_from=128,
    )
    g128 = _with_scales(
        small,
        _g128_scales(small.w13_scales, group),
        _g128_scales(small.w2_scales, group),
    )
    small_experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group), weights=small
    )
    g128_experts = moe.prepare_weights(
        plan=_plan(geometry, activation, 128), weights=g128
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    # Above the fused A4 loop G32/G16 run the staged phases; give G128 the same path.
    override = _staged_config() if tokens > 128 and activation == "relu2" else None
    _, actual = _run(small_experts, x, ids, route_weights)
    _, expected = _run(g128_experts, x, ids, route_weights, override)
    _, again = _run(g128_experts, x, ids, route_weights, override)
    if torch.equal(expected, again):
        assert torch.equal(actual, expected)
    else:
        check_a4_equivalence(
            actual, expected, absolute_bound=_bf16_output_bound(expected.float())
        )


def _fp32_reference(weights, x, ids, route_weights, activation, group, a4):
    """FP32 MoE reference on the decoded P2 weights. a4: NVFP4-quantize the input
    and the intermediate as the A4 kernels do; else BF16 activations (A16)."""
    import torch
    from b12x._lib.prq_codec import E2M1_VALUES, P2, expand_words

    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    def decode(seeds, scales):
        words = expand_words(P2, seeds)
        codes = (
            (words[..., None] >> (4 * torch.arange(8, device=seeds.device))) & 15
        ).flatten(-2)
        values = torch.tensor(E2M1_VALUES, device=seeds.device)[codes]
        return values * scales.float().repeat_interleave(group, dim=-1)

    quant = _nvfp4 if a4 else (lambda v: v)
    i = weights.w2_seeds.shape[2] * 4  # P2 seed bytes K/4
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        xq = quant(x.float())
        for expert in ids.unique().tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            w13 = decode(weights.w13_seeds[expert], weights.w13_scales[expert]).double()
            w2 = decode(weights.w2_seeds[expert], weights.w2_scales[expert]).double()
            hid = (xq[rows].double() @ w13.T).float()
            if activation == "relu2":
                act = torch.relu(hid) ** 2
            elif activation == "silu":
                act = torch.nn.functional.silu(hid[:, i:]) * hid[:, :i]
            else:
                act = (
                    torch.nn.functional.gelu(hid[:, i:], approximate="tanh")
                    * hid[:, :i]
                )
            y = (quant(act.bfloat16().float()).double() @ w2.T).float()
            expected.index_add_(0, rows, y * route_weights[rows, slots, None].float())
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    return expected


def _check_close(actual, expected, what):
    import torch

    delta = (actual.float() - expected).norm() / expected.norm()
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"{what} relative L2={delta.item()}"
    torch.testing.assert_close(
        actual.float(), expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
def test_small_group_gemma4_i_704(tokens, group):
    """Gemma 4 at the true I 704 (FC2 K % 128 == 64; phase 1 I tail) against the
    FP32 A4 reference (the expanded NVFP4 control needs K % 128 == 0)."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_prq3_staged import _routes

    e, h, i, topk = 128, 2816, 704, 8
    gen = torch.Generator().manual_seed(7040 + group)
    weights = _random_p2(e, 2 * i, h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), "gelu_tanh", group), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == f"prq2_r{group}"
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    x = x * 4
    _, actual = _run(experts, x, ids, route_weights)
    expected = _fp32_reference(
        weights, x, ids, route_weights, "gelu_tanh", group, a4=True
    )
    _check_close(actual, expected, f"A4 N={tokens}")


# A16 decode on the same A4 planes (a16_max_tokens): Nemotron-H, Gemma I 768, Gemma I 704.
A16_CASES = GPU_CASES + [((128, 2816, 704), 8, "gelu_tanh")]


@pytest.mark.parametrize(
    "group", [32, 16, 128]
)  # 128: the existing r128 A16 route, same check
@pytest.mark.parametrize("tokens", [1, 8, 16, 64, 128])
@pytest.mark.parametrize("geometry,topk,activation", A16_CASES)
def test_small_group_a16_decode_on_the_a4_planes(
    geometry, topk, activation, tokens, group
):
    """Decode at or below a16_max_tokens runs W4A16 (BF16 activations) on the
    prq2_r32/r16 planes; the same handle runs A4 above it. FP32 reference; CUDA
    graph replay equals eager."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_prq3_staged import _routes

    e, h, i = geometry
    if group == 128 and i % 128:
        pytest.skip(
            "G128 at I % 128 == 64 needs the FC2 G64 planes (covered elsewhere)"
        )
    gen = torch.Generator().manual_seed(1600 + group)
    weights = _random_p2(
        e, (1 if activation == "relu2" else 2) * i, h, i, gen, device, group
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq2_group_size=group, w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity=activation,
            io_dtype=torch.bfloat16,
            a16_max_tokens=128,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    experts = moe.prepare_weights(plan=plan, weights=weights)
    assert experts.plan._impl.w4a16_scale_format == f"prq2_r{group}"
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    exec_plan, actual, replayed = _run(experts, x, ids, route_weights, graph=True)
    query = (
        exec_plan.variants[tokens].query
        if hasattr(exec_plan, "variants")
        else exec_plan.query
    )
    assert query.quant_mode == "w4a16"
    assert torch.equal(actual, replayed)
    expected = _fp32_reference(
        weights, x, ids, route_weights, activation, group, a4=False
    )
    _check_close(actual, expected, f"A16 N={tokens}")


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
def test_small_group_a4_graph_replay_equals_eager(tokens, group):
    """A4 (fused loop at N 8, staged phases at N 512) captured in a CUDA graph:
    replay equals eager bit for bit."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_prq3_staged import _routes

    (e, h, i), topk, activation = GPU_CASES[0]
    gen = torch.Generator().manual_seed(2200 + group)
    weights = _random_p2(e, i, h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group), weights=weights
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    _, actual, replayed = _run(experts, x, ids, route_weights, graph=True)
    assert torch.equal(actual, replayed)


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [1, 8, 16])
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES)
def test_replicated_small_groups_a16_equal_the_g128_kernel(
    geometry, topk, activation, tokens, group
):
    """A16 decode: G32/G16 rows take the prq2_r128 tiles, so planes that repeat the
    G128 bytes give the G128 outputs bit for bit (same tiles, same K order)."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_prq3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(1650 + group)
    small = _random_p2(
        e,
        (1 if activation == "relu2" else 2) * i,
        h,
        i,
        gen,
        device,
        group,
        replicate_from=128,
    )
    g128 = _with_scales(
        small,
        _g128_scales(small.w13_scales, group),
        _g128_scales(small.w2_scales, group),
    )

    def a16_plan(g):
        return moe.plan_weights(
            source=moe.PackedSource(format="prq2", prq2_group_size=g, w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a4",
                nonlinearity=activation,
                io_dtype=torch.bfloat16,
                a16_max_tokens=16,
            ),
            geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
        )

    small_experts = moe.prepare_weights(plan=a16_plan(group), weights=small)
    g128_experts = moe.prepare_weights(plan=a16_plan(128), weights=g128)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    _, actual = _run(small_experts, x, ids, route_weights)
    _, expected = _run(g128_experts, x, ids, route_weights)
    assert torch.equal(actual, expected)


def _tie_inputs(tokens, h, gen, device):
    """BF16 activations whose NVFP4 blocks hold exact E2M1 ties: block amax 0.703125
    (E4M3 scale 0.1171875 = 15/128, an inexact reciprocal) and elements at 5, 2.5 and
    1.25 times the scale. Round to nearest even keeps them on codes 4, 2 and 1;
    a reciprocal multiply pushes them just over the tie (codes 6, 3, 1.5)."""
    import torch

    x = (torch.rand(tokens, h, generator=gen) * 0.25 - 0.125).float()
    blocks = x.view(tokens, -1, 16)
    blocks[:, :, 0] = 0.703125
    signs = torch.where(torch.rand(tokens, h // 16, 3, generator=gen) < 0.5, -1.0, 1.0)
    blocks[:, :, 1:4] = signs * torch.tensor([0.5859375, 0.29296875, 0.146484375])
    return x.bfloat16().to(device)


@pytest.mark.parametrize("activation", ["relu2", "silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens", [1, 8, 512])
def test_a4_activation_ties_round_to_nearest_even(activation, tokens):
    """B12X NVFP4 activation quantization divides by the block scale, so exact ties
    round to the even code (a reciprocal-multiply emulation flagged
    up to 0.097 per-token relative L2 on such ties; B12X was right). The output must
    match the exact-division FP32 A4 reference per token."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    e, h, i, topk = 8, 1024, 768, 2
    gen = torch.Generator().manual_seed(4242)
    weights = _random_p2(
        e, (1 if activation == "relu2" else 2) * i, h, i, gen, device, 128
    )
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, 128), weights=weights
    )
    x = _tie_inputs(tokens, h, gen, device)
    # Precondition: the ties are real (division and reciprocal quantization differ).
    blocks = x.float().reshape(-1, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).to(torch.float8_e4m3fn).float()
    assert torch.equal(scale.unique(), torch.tensor([0.1171875], device=device))
    assert not torch.equal((blocks / scale), (blocks * (1 / scale)))
    ids = torch.stack([torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)])
    ids = ids.to(device=device, dtype=torch.int32)
    route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
        device
    )
    _, actual = _run(experts, x, ids, route_weights)
    expected = _fp32_reference(weights, x, ids, route_weights, activation, 128, a4=True)
    assert torch.equal(
        _nvfp4(x.float())[0, 1:4] / 0.1171875,
        torch.tensor([4.0, 2.0, 1.0], device=device) * x[0, 1:4].float().sign(),
    )
    for t in range(tokens):
        delta = ((actual[t].float() - expected[t]).norm() / expected[t].norm()).item()
        assert delta < 0.006, f"token {t}: relative L2 {delta}"
