"""P1 G32/G16 (P1_B32 / P1_B16) A4 and A16: plan contracts, CPU models, GPU gates.

P1 keeps one uint16 seed per 16 weights (seeds uint16[E,N,K/16]) and one signed
E4M3 scale per 32 or 16 weights (scale formats nrv1_r32 / nrv1_r16).  The staged
phases read P1 rows as 8-byte K64 halves in aligned windows and stage, per row,
the aligned scale words of the window's groups
(nvfp4_phase1.stage_nrv1_seed_block_small_groups, nrv1_b_fragments_small_groups).
The fused A4 loop and the A16 route read the same planes (W4A16GemmKernel
nrv2_rows_g16 with the nrv1 flag).  The CPU models below repeat the staged index
math; the GPU tests run on SM12x with the tolerance rules of
test_nrv2_small_groups.
"""

import dataclasses
import itertools

import pytest

from b12x.moe._shared.execution import make_moe_spec, plan_moe_weight_preparation
from tests.experimental.b12x.moe.nrv2_validation import drop_cached_expert_views  # noqa: F401


def _spec(quant_mode, group, activation="relu2"):
    return make_moe_spec(
        quant_mode=quant_mode,
        source_format="nrv2",
        activation=activation,
        io_dtype="bfloat16",
        w13_layout="w13",
        nrv2_group_size=group,
    )


@pytest.mark.parametrize("group", [16, 32])
@pytest.mark.parametrize("activation", ["relu2", "silu"])
def test_p1_a4_plan_selects_nrv1_small_group_rows(group, activation):
    plan = plan_moe_weight_preparation(
        [_spec("nvfp4", group, activation), _spec("w4a16", group, activation)],
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
    )
    assert plan.w4a16_scale_format == f"nrv2_r{group}"
    assert (
        dataclasses.replace(plan, nrv_codec="p1").w4a16_scale_format == f"nrv1_r{group}"
    )
    # G128 P1 keeps nrv1_r128.
    g128 = plan_moe_weight_preparation(
        [_spec("nvfp4", 128), _spec("w4a16", 128)],
        num_experts=2,
        hidden_size=256,
        intermediate_size=256,
    )
    assert dataclasses.replace(g128, nrv_codec="p1").w4a16_scale_format == "nrv1_r128"


def _plan(geometry, nonlinearity, group, cutoff=0, mode="a4", p1_codebook=None):
    import torch
    from b12x.moe import fused_moe as moe

    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="nrv2",
            nrv2_group_size=group,
            w13_layout="w13",
            nrv_codec="p1",
            p1_codebook=p1_codebook,
        ),
        activation=moe.ActivationSpec(
            mode=mode,
            nonlinearity=nonlinearity,
            io_dtype=torch.bfloat16,
            a16_max_tokens=cutoff,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


def _rows_format(group):
    """Scale format of P1 G32/G16 planes packed without a codebook: nrv1_r{G} for
    the default dual32, nrv1_<codebook>_r{G} under the B12X_NRV1_PRNG override."""
    from b12x._lib.nrv_codec import p1_default_codebook, p1_rows_scale_format

    return p1_rows_scale_format(p1_default_codebook(), False, group)


@pytest.mark.parametrize("group", [16, 32])
def test_p1_plans_admit_g32_g16_and_reject_g64_and_a16_mode(group):
    pytest.importorskip("cuda.bindings")  # b12x.moe.fused_moe imports the CUDA driver
    plan = _plan((2, 256, 256), "relu2", group, cutoff=8)._impl
    assert plan.w4a16_scale_format == _rows_format(group)
    # Gated I % 128 == 64 (Gemma 4 I 704 class) is admitted.
    _plan((2, 256, 192), "gelu_tanh", group)
    with pytest.raises(ValueError, match="A4 mode"):
        _plan((2, 256, 256), "relu2", group, mode="a16")
    with pytest.raises(ValueError, match="G128"):
        _plan((2, 256, 256), "relu2", 64)


@pytest.mark.parametrize("group", [16, 32])
def test_p1_small_group_plans_name_the_codebook(group, monkeypatch):
    """The P1 seed codebook rides in the G32/G16 scale format like at G128
    (nrv1_r32 for dual32, nrv1_<codebook>_r32 otherwise)."""
    pytest.importorskip("cuda.bindings")  # b12x.moe.fused_moe imports the CUDA driver
    monkeypatch.delenv("B12X_NRV1_PRNG", raising=False)
    for book, fmt in (
        (None, f"nrv1_r{group}"),
        ("dual32", f"nrv1_r{group}"),
        ("lcg64", f"nrv1_lcg64_r{group}"),
        ("knuth64", f"nrv1_knuth64_r{group}"),
    ):
        for activation in ("relu2", "gelu_tanh"):
            plan = _plan(
                (2, 256, 256), activation, group, cutoff=8, p1_codebook=book
            )._impl
            assert plan.w4a16_scale_format == fmt
            assert plan.p1_codebook == (book or "dual32")


# --- CPU oracle: the NVFP4 control and the FP32 reference decode equal the codec ----


@pytest.mark.parametrize("group", [16, 32])
def test_p1_control_and_reference_decode_equal_the_codec(group):
    import torch
    from b12x._lib.nrv_codec import E2M1_VALUES, decode, p1_active

    from .nrv2_validation import expand_nrv2_projection

    gen = torch.Generator().manual_seed(77 + group)
    e, n, k = 1, 128, 256
    seeds = torch.randint(0, 65536, (e, n, k // 16), generator=gen).to(torch.uint16)
    scales = (torch.randn(e, n, k // group, generator=gen) * 0.05).to(
        torch.float8_e4m3fn
    )
    want = decode(p1_active(), seeds, scales, group)
    # FP32 reference of the GPU tests.
    assert torch.equal(_decoded_p1(seeds, scales), want)
    # NVFP4 control: E2M1 nibbles with the sign folded, |scale| per K16 (swizzled).
    payload, swizzled = expand_nrv2_projection(seeds, scales, codec="p1")
    codes = torch.stack((payload & 15, payload >> 4), -1).flatten(-2).long()
    magnitude = (
        swizzled.reshape(e, n // 128, k // 64, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(e, n, k // 16)
        .view(torch.float8_e4m3fn)
        .float()
    )
    values = torch.tensor(E2M1_VALUES)[codes.reshape(e, n, k)]
    assert torch.equal(values * magnitude.repeat_interleave(16, -1), want)


# --- staged phases: copy and read model (K64 halves, windows of 2 * chunks) ----------


def _row_bytes(group, chunks):
    # nrv2_small_group_row_bytes(group, 2 * chunks)
    groups = 4 * 2 * chunks // (group // 16)
    max_offset = 0 if group == 16 else 2
    words = (max_offset + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def _shift(row, halves, chunks):
    return (row * halves) & (2 * chunks - 1)


def _staged(row_base, row, halves, g16, block, chunks, row_limit=128):
    """(seed halves copied: global half -> (chunk, byte), scale bytes: global ->
    slot byte) of stage_nrv1_seed_block_small_groups for one row."""
    seeds = {}
    for chunk in range(chunks):
        half = block * 2 * chunks + chunk * 2 - _shift(row, halves, chunks)
        if half >= -1 and half < halves and row < row_limit:
            for j in (0, 1):
                if 0 <= half + j < halves:
                    seeds[(row_base + row) * halves + half + j] = (chunk, 8 * j)
    per_half = 4 // g16
    groups = halves * per_half
    start = block * 2 * chunks - _shift(row, halves, chunks)
    first_half, last_half = max(start, 0), min(start + 2 * chunks, halves) - 1
    if last_half < first_half or row >= row_limit:
        return seeds, {}
    first = first_half * per_half
    last = last_half * per_half + per_half - 1
    byte = (row_base + row) * groups + first
    words = (((byte & 3) + last - first) >> 2) + 1
    assert words * 4 <= _row_bytes(16 * g16, chunks), "slot row too small"
    word = byte >> 2
    return seeds, {
        4 * (word + w) + p: 4 * w + p for w in range(words) for p in range(4)
    }


@pytest.mark.parametrize(
    "g16,chunks,halves",
    list(itertools.product((1, 2), (2, 4, 8), (2, 10, 11, 16, 21 * 2, 44, 64))),
)
def test_staged_p1_small_group_reads_hit_copied_bytes(g16, chunks, halves):
    per_half = 4 // g16
    groups = halves * per_half
    # Row bases: expert/tile multiples of 128 and the Gemma I-tail gate offset (I 704).
    for row_base in (0, 128, 384, 704):
        if (row_base * halves) % (2 * chunks) or (row_base * groups) % 4:
            continue
        for row in range(0, 128, 5):
            for k64 in range(halves):
                shift = _shift(row, halves, chunks)
                a = k64 + shift
                window = a // (2 * chunks)
                seeds, scales = _staged(row_base, row, halves, g16, window, chunks)
                # nrv1_b_fragments_small_groups: seed bytes of the half.
                assert seeds.get((row_base + row) * halves + k64) == (
                    (a >> 1) % chunks,
                    (a & 1) * 8,
                )
                first_half = max(window * 2 * chunks - shift, 0)
                offset = (row * groups + first_half * per_half) & 3
                first = offset + (k64 - first_half) * per_half
                for block in range(4):  # K16 blocks (seeds) of the half
                    want = (row_base + row) * groups + (4 * k64 + block) // g16
                    assert scales.get(want) == first + block // g16


def test_staged_p1_rows_past_the_limit_copy_nothing():
    seeds, scales = _staged(704, 70, 44, 1, 0, 4, row_limit=64)
    assert not seeds and not scales


# ---------------------------------------------------------------- GPU (SM12x) checks


def _require_gpu():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cutlass")
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("P1 G32/G16 runs on SM120/SM121")
    return device


def _random_p1(e, n13, h, i, gen, device, group, replicate_from=None):
    """Random P1 seeds and signed scales; replicate_from=128 repeats each G128
    scale over its 128 / group small groups."""
    import torch
    from b12x.moe import fused_moe as moe

    def seeds(rows, k):
        return (
            torch.randint(0, 65536, (e, rows, k // 16), generator=gen)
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

    return moe.NRV2Weights(
        w13_seeds=seeds(n13, h).view(torch.uint8),
        w13_scales=scales(n13, h),
        w2_seeds=seeds(h, i).view(torch.uint8),
        w2_scales=scales(h, i),
    )


def _decoded_p1(seeds, scales, book=None):
    import torch
    from b12x._lib.nrv_codec import E2M1_VALUES, expand_words, p1_active, p1_codec

    words = expand_words(p1_active() if book is None else p1_codec(book), seeds)
    codes = (
        (words[..., None] >> (4 * torch.arange(8, device=seeds.device))) & 15
    ).flatten(-2)
    values = torch.tensor(E2M1_VALUES, device=seeds.device)[codes]
    group = codes.shape[-1] // scales.shape[-1]
    return values * scales.float().repeat_interleave(group, dim=-1)


def _fp32_reference(weights, x, ids, route_weights, activation, a4, book=None):
    """test_nrv2_small_groups._fp32_reference on the decoded P1 weights."""
    import torch

    from tests.experimental.b12x.moe.test_nrv2_a4_fused import _nvfp4

    quant = _nvfp4 if a4 else (lambda v: v)
    i = weights.w2_seeds.shape[2] * 8  # P1 seed bytes K/8
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        xq = quant(x.float())
        for expert in ids.unique().tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            w13 = _decoded_p1(
                weights.w13_seeds[expert], weights.w13_scales[expert], book
            ).double()
            w2 = _decoded_p1(
                weights.w2_seeds[expert], weights.w2_scales[expert], book
            ).double()
            hid = (xq[rows].double() @ w13.T).float()
            if not a4:
                # A16: the activation kernel reads BF16 FC1 output (test_nrv1._reference_p1).
                hid = hid.bfloat16().float()
            if activation == "relu2":
                act = torch.relu(hid) ** 2
            else:
                gate = hid[:, i:]
                g = (
                    torch.nn.functional.silu(gate)
                    if activation == "silu"
                    else torch.nn.functional.gelu(gate, approximate="tanh")
                )
                if not a4:
                    g = g.bfloat16().float()  # A16 rounds the activated gate to BF16
                act = g * hid[:, :i]
            y = (quant(act.bfloat16().float()).double() @ w2.T).float()
            expected.index_add_(0, rows, y * route_weights[rows, slots, None].float())
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    return expected


def _nvfp4_control(weights, geometry, activation, device):
    from .test_nrv1 import _nvfp4_control as control

    return control(weights, geometry, activation, device)


def _run(*args, **kwargs):
    from .test_nrv2_small_groups import _run as run

    return run(*args, **kwargs)


def _run_graph_and_eager_repeats(experts, x, ids, route_weights, max_repeats=200):
    """One prepared call: eager output, CUDA graph replay output, and (only when the
    replay differs) the per-element largest difference of further eager runs from
    the first eager output, over up to max_repeats runs (stops once it covers the
    replay difference at every element)."""
    import torch
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall

    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=x.shape[0], top_k=ids.shape[1]),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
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
            a=x, topk_ids=ids, topk_weights=route_weights, output=out, scratch=scratch
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(scratch, binding)
        )

    with PreparationSession(
        device=x.device, autotune=False, compile_workers=0
    ) as session:
        if hasattr(plan, "variants"):
            request = plan.request(
                name="nrv1-small-groups",
                prepare_calls={n: prepare_call for n in plan.token_counts},
            )
        else:
            request = plan.request(name="nrv1-small-groups", prepare_call=prepare_call)
        session.prepare((request,))
        output = torch.empty_like(x)
        binding = moe.bind(
            plan,
            a=x,
            topk_ids=ids,
            topk_weights=route_weights,
            output=output,
            scratch=owned["scratch"],
        )
        moe.run(binding=binding)
        torch.cuda.synchronize()
        eager = output.clone()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            moe.run(binding=binding)
        output.zero_()
        captured.replay()
        torch.cuda.synchronize()
        replayed = output.clone()
        replay_diff = (replayed.float() - eager.float()).abs()
        eager_diff = torch.zeros_like(replay_diff)
        for _ in range(max_repeats if bool((replay_diff > 0).any()) else 0):
            output.zero_()
            moe.run(binding=binding)
            torch.cuda.synchronize()
            eager_diff = torch.maximum(
                eager_diff, (output.float() - eager.float()).abs()
            )
            if bool((eager_diff >= replay_diff).all()):
                break
        return plan, eager, replayed, eager_diff


def _staged_config():
    from .test_nrv2_small_groups import _staged_config as config

    return config()


def _check_close(actual, expected, what):
    from .test_nrv2_small_groups import _check_close as check

    check(actual, expected, what)


def _g128_scales(scales, group):
    return scales[..., :: 128 // group].contiguous()


# Release shapes: ReLU2 at Nemotron-H routed (FC2 K 2688 = 21 K128),
# GeGLU at Gemma 4 (I 768 here for the NVFP4 control; I 704 below).
GPU_CASES = [
    ((240, 1024, 1536), 9, "relu2"),
    ((512, 1024, 2688), 22, "relu2"),
    ((128, 2816, 768), 8, "gelu_tanh"),
]
# 1 and 8: fused A4 loop (M8); 128: fused loop; 512: staged phases.
GPU_TOKENS = [1, 8, 128, 512]


def _n13(activation, i):
    return (1 if activation == "relu2" else 2) * i


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", GPU_TOKENS)
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES)
def test_p1_small_group_a4_matches_the_fp32_reference(
    geometry, topk, activation, tokens, group
):
    """A4 against the FP32 A4 reference (NVFP4-quantized input and intermediate,
    decoded P1 weights) with the reference bound of the other NRV tests
    (_check_close). The expanded NVFP4 control is reported, not asserted: at E512/I2688
    N 128 the control itself is the less accurate side (GB10: control vs FP32
    reference rel L2 0.0060, P1 0.0023)."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .nrv2_validation import a4_control_metrics
    from .test_nrv3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(4103 + group)
    weights = _random_p1(e, _n13(activation, i), h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == _rows_format(group)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    _, actual = _run(experts, x, ids, route_weights)
    expected = _fp32_reference(weights, x, ids, route_weights, activation, a4=True)
    _check_close(actual, expected, f"A4 N={tokens}")
    control = _nvfp4_control(weights, geometry, activation, device)
    override = _staged_config() if tokens > 128 and activation == "relu2" else None
    _, ctl = _run(control, x, ids, route_weights, override)
    metrics = a4_control_metrics(
        actual, ctl, absolute_bound=_bf16_output_bound(ctl.float())
    )
    print(
        f"report only, vs NVFP4 control: {metrics}; control vs FP32 reference rel L2 "
        f"{float((ctl.float() - expected).norm() / expected.norm()):.5f}"
    )


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES[1:])
def test_p1_replicated_small_groups_equal_the_g128_kernel(
    geometry, topk, activation, tokens, group
):
    """G32/G16 planes that repeat the G128 bytes give the MMA the same operands as
    the P1 G128 kernel: bit-identical where two G128 runs are equal."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .nrv2_validation import check_a4_equivalence
    from .test_nrv3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(1383 + group)
    small = _random_p1(
        e, _n13(activation, i), h, i, gen, device, group, replicate_from=128
    )
    g128 = moe.NRV2Weights(
        w13_seeds=small.w13_seeds.view(torch.uint8),
        w13_scales=_g128_scales(small.w13_scales, group),
        w2_seeds=small.w2_seeds.view(torch.uint8),
        w2_scales=_g128_scales(small.w2_scales, group),
    )
    small_experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group), weights=small
    )
    g128_experts = moe.prepare_weights(
        plan=_plan(geometry, activation, 128), weights=g128
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    _, actual = _run(small_experts, x, ids, route_weights)
    _, expected = _run(g128_experts, x, ids, route_weights)
    _, again = _run(g128_experts, x, ids, route_weights)
    if torch.equal(expected, again):
        assert torch.equal(actual, expected)
    else:
        check_a4_equivalence(
            actual, expected, absolute_bound=_bf16_output_bound(expected.float())
        )


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
def test_p1_small_group_gemma4_i_704(tokens, group):
    """Gemma 4 at the true I 704 (FC2 K % 128 == 64; phase 1 I tail) against the
    FP32 A4 reference."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_nrv3_staged import _routes

    e, h, i, topk = 128, 2816, 704, 8
    gen = torch.Generator().manual_seed(7140 + group)
    weights = _random_p1(e, 2 * i, h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), "gelu_tanh", group), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == _rows_format(group)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    x = x * 4
    _, actual = _run(experts, x, ids, route_weights)
    expected = _fp32_reference(weights, x, ids, route_weights, "gelu_tanh", a4=True)
    _check_close(actual, expected, f"A4 N={tokens}")


A16_CASES = GPU_CASES + [((128, 2816, 704), 8, "gelu_tanh")]


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [1, 8, 64, 128])
@pytest.mark.parametrize("geometry,topk,activation", A16_CASES)
def test_p1_small_group_a16_decode_on_the_a4_planes(
    geometry, topk, activation, tokens, group
):
    """Decode at or below a16_max_tokens (128) runs W4A16 on the nrv1_r32/r16
    planes. FP32 reference. CUDA graph replay equals eager, except for the rule of
    paths with an atomic reduction: the W4A16 FC2 route sum adds the top-k routes
    of a token with FP32 atomics (w4a16/kernel.py, "FC2 route reduction atomically
    accumulates into one row per token"), so eager itself can change one BF16 step
    run to run (GB10, E512/I2688 N 128 G16: 5 of 50 eager runs, one element, 6.1e-5).
    So eager and replay are each checked against the reference, and replay may
    differ from eager, per element, by at most one BF16 step or by the eager
    run-to-run difference measured at that element on the same inputs."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_nrv3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(1700 + group)
    weights = _random_p1(e, _n13(activation, i), h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group, cutoff=128), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == _rows_format(group)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    exec_plan, actual, replayed, eager_diff = _run_graph_and_eager_repeats(
        experts, x, ids, route_weights
    )
    query = (
        exec_plan.variants[tokens].query
        if hasattr(exec_plan, "variants")
        else exec_plan.query
    )
    assert query.quant_mode == "w4a16"
    # One BF16 step (8 mantissa bits) of the larger of the two values, per element,
    # or the measured eager run-to-run difference: near-zero sums of signed routes
    # make the relative step smaller than the FP32 atomic-order noise itself.
    step = torch.maximum(actual.float().abs(), replayed.float().abs()) * 2.0**-7
    step = torch.maximum(step, eager_diff)  # per element
    replay_diff = (replayed.float() - actual.float()).abs()
    assert bool((replay_diff <= step + 1e-30).all()), (
        f"replay vs eager: max {float(replay_diff.max())} "
        f"(eager run to run {float(eager_diff.max())})"
    )
    expected = _fp32_reference(weights, x, ids, route_weights, activation, a4=False)
    _check_close(actual, expected, f"A16 N={tokens}")
    _check_close(replayed, expected, f"A16 replay N={tokens}")


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
@pytest.mark.parametrize("case", [0, 2])
def test_p1_small_group_a4_graph_replay_equals_eager(case, tokens, group):
    """A4 (fused loop at N 8, staged phases at N 512) in a CUDA graph: replay
    equals eager bit for bit (no host sync or allocation in the launch path)."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_nrv3_staged import _routes

    (e, h, i), topk, activation = GPU_CASES[case]
    gen = torch.Generator().manual_seed(2300 + group)
    weights = _random_p1(e, _n13(activation, i), h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group), weights=weights
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    _, actual, replayed = _run(experts, x, ids, route_weights, graph=True)
    assert torch.equal(actual, replayed)


@pytest.mark.parametrize("group", [32, 16])
def test_p1_small_group_preparation_keeps_one_weight_set(group):
    """prepare_weights reads the seed and scale planes in place: the prepared
    experts use the caller's storage (no expanded or second weight copy)."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    (e, h, i), _, activation = GPU_CASES[0]
    gen = torch.Generator().manual_seed(900 + group)
    weights = _random_p1(e, i, h, i, gen, device, group)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(device)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group, cutoff=64), weights=weights
    )
    torch.cuda.synchronize()
    grown = torch.cuda.memory_allocated(device) - before
    planes = sum(
        t.numel() * t.element_size()
        for t in (
            weights.w13_seeds,
            weights.w13_scales,
            weights.w2_seeds,
            weights.w2_scales,
        )
    )
    assert grown < planes // 100, (
        f"preparation allocated {grown} bytes (planes {planes})"
    )
    assert experts.plan._impl.w4a16_scale_format == _rows_format(group)


# --- seed codebooks (lcg64, knuth64) on the G32/G16 paths -----------------------------
# Nemotron-H ReLU2 (staged phases above 128 tokens) and Gemma 4 GeGLU at I 704 (I tail,
# FC2 K % 128 == 64). Each codebook is checked against its own FP32 reference, and
# its output must differ from the dual32 layer on the same planes (one process).
BOOK_CASES = [GPU_CASES[0], ((128, 2816, 704), 8, "gelu_tanh")]


@pytest.mark.parametrize("book", ["knuth64", "lcg64"])
@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
@pytest.mark.parametrize("case", [0, 1])
def test_p1_small_group_codebooks_a4_and_graph_replay(case, tokens, group, book):
    """A4 with a non-default codebook: fused loop (N 8) and staged phases (N 512)
    against the FP32 A4 reference of that codebook; CUDA graph replay equals eager
    bit for bit; the dual32 layer on the same planes gives a different output."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_nrv3_staged import _routes

    (e, h, i), topk, activation = BOOK_CASES[case]
    gen = torch.Generator().manual_seed(5200 + group + 7 * case)
    weights = _random_p1(e, _n13(activation, i), h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group, p1_codebook=book), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == f"nrv1_{book}_r{group}"
    dual32 = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group, p1_codebook="dual32"), weights=weights
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    if activation != "relu2":
        x = x * 4
    _, actual, replayed = _run(experts, x, ids, route_weights, graph=True)
    assert torch.equal(actual, replayed)
    expected = _fp32_reference(
        weights, x, ids, route_weights, activation, a4=True, book=book
    )
    _check_close(actual, expected, f"{book} A4 N={tokens}")
    _, other = _run(dual32, x, ids, route_weights)
    assert not torch.equal(actual, other)


@pytest.mark.parametrize("book", ["knuth64", "lcg64"])
@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [1, 64])
@pytest.mark.parametrize("case", [0, 1])
def test_p1_small_group_codebooks_a16_decode(case, tokens, group, book):
    """A16 decode (N <= a16_max_tokens 128) on the nrv1_<codebook>_r32/r16 planes
    against the FP32 reference of that codebook; replay vs eager under the
    one-BF16-step rule of test_p1_small_group_a16_decode_on_the_a4_planes."""
    import torch

    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_nrv3_staged import _routes

    (e, h, i), topk, activation = BOOK_CASES[case]
    gen = torch.Generator().manual_seed(6100 + group + 7 * case)
    weights = _random_p1(e, _n13(activation, i), h, i, gen, device, group)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group, cutoff=128, p1_codebook=book),
        weights=weights,
    )
    assert experts.plan._impl.w4a16_scale_format == f"nrv1_{book}_r{group}"
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    exec_plan, actual, replayed, eager_diff = _run_graph_and_eager_repeats(
        experts, x, ids, route_weights
    )
    query = (
        exec_plan.variants[tokens].query
        if hasattr(exec_plan, "variants")
        else exec_plan.query
    )
    assert query.quant_mode == "w4a16"
    step = torch.maximum(actual.float().abs(), replayed.float().abs()) * 2.0**-7
    step = torch.maximum(step, eager_diff)  # per element
    replay_diff = (replayed.float() - actual.float()).abs()
    assert bool((replay_diff <= step + 1e-30).all()), (
        f"replay vs eager: max {float(replay_diff.max())} "
        f"(eager run to run {float(eager_diff.max())})"
    )
    expected = _fp32_reference(
        weights, x, ids, route_weights, activation, a4=False, book=book
    )
    _check_close(actual, expected, f"{book} A16 N={tokens}")
    _check_close(replayed, expected, f"{book} A16 replay N={tokens}")
