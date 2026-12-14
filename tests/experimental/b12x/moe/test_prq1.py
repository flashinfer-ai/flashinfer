"""PRQ1 (P1; seed codebook PackedSource.p1_codebook: dual32 default, lcg64, knuth64) fused MoE on the A4 planes.

P1 stores one uint16 seed per 16 weights (seeds uint16[E,N,K/16]) and the PRQ2
signed E4M3 G128 scales. The plans are A4 with an A16 cutoff: A16 (W2A16 kernel
on the row planes) serves N <= cutoff, the fused A4 loop N <= 128, and the staged
phases larger N. Gates: A16 against the FP32 decoded reference (the PRQ2 A16
BF16 bound), A4 against an expanded NVFP4 control (the PRQ2 A4 bound).
"""

import pytest
import torch

from b12x.moe import fused_moe as moe

from .test_prq2_hybrid import _assert_bf16_bound, _run
from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401


def _plan(
    cutoff,
    geometry,
    nonlinearity="relu2",
    *,
    mode="a4",
    group=128,
    codec="p1",
    w2_group=None,
    p1_codebook=None,
):
    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="prq2",
            prq2_group_size=group,
            w13_layout="w13",
            prq_codec=codec,
            prq2_w2_group_size=w2_group,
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


def test_p1_plans_select_prq1_r128(monkeypatch):
    monkeypatch.delenv("B12X_PRQ1_PRNG", raising=False)
    plan = _plan(8, (2, 128, 256))._impl
    assert plan.w4a16_scale_format == "prq1_r128"
    assert plan.prq_codec == "p1"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(mode="a16"), "A4 mode"),
        (dict(group=256), "divisible by 256"),
    ],
)
def test_p1_rejects_unsupported_plans(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _plan(0, (2, 128, 256), **kwargs)


def _decoded_p1(seeds, scales, book=None):
    from b12x._lib.prq_codec import E2M1_VALUES, expand_words, p1_active, p1_codec

    words = expand_words(p1_active() if book is None else p1_codec(book), seeds)
    shifts = 4 * torch.arange(8, device=seeds.device)
    codes = ((words[..., None] >> shifts) & 15).flatten(-2)
    values = torch.tensor(E2M1_VALUES, device=seeds.device)
    group = codes.shape[-1] // scales.shape[-1]
    return values[codes] * scales.float().repeat_interleave(group, dim=-1)


def _reference_p1(weights, x, ids, route_weights, i, activation, book=None):
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for expert in ids.unique().tolist():
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        w13 = _decoded_p1(weights.w13_seeds[expert], weights.w13_scales[expert], book)
        w2 = _decoded_p1(weights.w2_seeds[expert], weights.w2_scales[expert], book)
        h = (x[tokens].float() @ w13.T).bfloat16().float()
        if activation == "relu2":
            act = h.relu().square()
        else:
            up, gate = h[:, :i], h[:, i:]
            g = (
                torch.nn.functional.silu(gate)
                if activation == "silu"
                else torch.nn.functional.gelu(gate, approximate="tanh")
            )
            act = g.bfloat16().float() * up
        y = act.bfloat16().float() @ w2.T
        out.index_add_(0, tokens, y * route_weights[tokens, slots, None].float())
    return out


def _random_p1(e, n13, h, i, gen, device, w2_group=128):
    def seeds(*shape):
        return torch.randint(0, 65536, shape, generator=gen).to(torch.uint16).to(device)

    def scales(*shape):
        return (
            (torch.randn(*shape, generator=gen) * 0.02)
            .to(torch.float8_e4m3fn)
            .to(device)
        )

    return moe.PRQ2Weights(
        w13_seeds=seeds(e, n13, h // 16).view(torch.uint8),
        w13_scales=scales(e, n13, h // 128),
        w2_seeds=seeds(e, h, i // 16).view(torch.uint8),
        w2_scales=scales(e, h, i // w2_group),
    )


def _nvfp4_control(weights, geometry, activation, device):
    from .prq2_validation import expand_prq2_projection

    e = geometry[0]
    up, up_sf = expand_prq2_projection(
        weights.w13_seeds, weights.w13_scales, codec="p1"
    )
    down, down_sf = expand_prq2_projection(
        weights.w2_seeds, weights.w2_scales, codec="p1"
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
    e, h, i = geometry
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=activation, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    return moe.prepare_weights(plan=plan, weights=packed)


# The expanded-NVFP4 control is a report line, not an assertion: its max_abs can sit
# just above _bf16_output_bound for some codebook/shape pairs: dual32 E512/I2688
# (512,1024,2688) 0.00586 vs 0.00542, knuth64 Nemotron-H (240,1024,1536) 0.0078 vs 0.00723;
# relative L2 <= 0.64 %, cosine >= 0.99998 (a wrong decode gives relative L2 ~100 %).
# (geometry, top-k, activation, token counts): ReLU2 at the staged Nemotron-H shape
# (240, 1024, 1536, top-9), gated SwiGLU at E512/I640 and GeGLU at Gemma 4 (I 768).
CASES = [
    ((240, 1024, 1536), 9, "relu2", (1, 2, 8, 64, 129, 512)),
    # E512/I2688 routed: FC2 K = I = 2688 (21 K128 units, shifted P1 rows).
    ((512, 1024, 2688), 22, "relu2", (1, 8, 128, 256)),
    ((512, 2560, 640), 10, "silu", (1, 8, 128, 256)),
    ((128, 2816, 768), 8, "gelu_tanh", (1, 8, 128, 256)),
]


@pytest.mark.parametrize("geometry,topk,activation,token_counts", CASES)
def test_p1_a16_and_a4_match_their_references(geometry, topk, activation, token_counts):
    from b12x.testing.reference.helpers import require_b12x

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import a4_control_metrics

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("PRQ1 runs on SM12x")
    e, h, i = geometry
    gated = activation != "relu2"
    gen = torch.Generator().manual_seed(4242)
    weights = _random_p1(e, (2 if gated else 1) * i, h, i, gen, device)
    cutoff = 8
    hybrid = moe.prepare_weights(
        plan=_plan(cutoff, geometry, activation), weights=weights
    )
    assert hybrid._impl.w1_fp4.dtype == torch.int16
    assert hybrid._impl.w1_fp4.data_ptr() == weights.w13_seeds.data_ptr()
    control = _nvfp4_control(weights, geometry, activation, device)
    for tokens in token_counts:
        x = (torch.randn(tokens, h, generator=gen) * 0.125).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
            device
        )
        plan, actual = _run(hybrid, x, ids, route_weights)
        query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
        if tokens <= cutoff:
            assert query.quant_mode == "w4a16"
            previous = torch.backends.cuda.matmul.fp32_precision
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            try:
                expected = _reference_p1(weights, x, ids, route_weights, i, activation)
            finally:
                torch.backends.cuda.matmul.fp32_precision = previous
            _assert_bf16_bound(actual, expected)
        else:
            # A4 against the FP32 A4 reference (NVFP4-quantized input and
            # intermediate) with the bound of test_p1_gemma4_fc2_g64_at_i_704; the
            # expanded NVFP4 control is a report line (at E512/I2688 N 128 the control's
            # default path is the less accurate side: GB10 max_abs vs P1 0.00586 >
            # bound 0.00542, rel L2 0.0063).
            assert query.quant_mode == "nvfp4"
            previous = torch.backends.cuda.matmul.fp32_precision
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            try:
                expected = _a4_reference_p1(
                    weights, x, ids, route_weights, i, activation
                )
            finally:
                torch.backends.cuda.matmul.fp32_precision = previous
            delta = (actual.float() - expected).norm() / expected.norm()
            assert torch.isfinite(actual).all()
            assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"
            torch.testing.assert_close(
                actual.float(),
                expected,
                rtol=0.03,
                atol=float(expected.abs().max()) * 0.02,
            )
            _, ctl = _run(control, x, ids, route_weights)
            metrics = a4_control_metrics(
                actual, ctl, absolute_bound=_bf16_output_bound(ctl.float())
            )
            print(f"report only, vs NVFP4 control at N={tokens}: {metrics}")


def _a4_reference_p1(weights, x, ids, route_weights, i, activation, book=None):
    """FP32 reference of the A4 kernels (test_prq2_hybrid._a4_reference) with P1 decode
    (ReLU2, SiLU or GELU-tanh)."""
    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xq = _nvfp4(x.float())
    for expert in ids.unique().tolist():
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        w13 = _decoded_p1(
            weights.w13_seeds[expert], weights.w13_scales[expert], book
        ).double()
        w2 = _decoded_p1(
            weights.w2_seeds[expert], weights.w2_scales[expert], book
        ).double()
        h = (xq[tokens].double() @ w13.T).float()
        if activation == "relu2":
            act = _nvfp4((h.relu() ** 2).bfloat16().float())
        else:
            up, gate = h[:, :i], h[:, i:]
            g = (
                torch.nn.functional.gelu(gate, approximate="tanh")
                if activation == "gelu_tanh"
                else torch.nn.functional.silu(gate)
            )
            act = _nvfp4((g * up).bfloat16().float())
        y = (act.double() @ w2.T).float()
        out.index_add_(0, tokens, y * route_weights[tokens, slots, None].float())
    return out


@pytest.mark.parametrize("tokens", [1, 8, 128, 256])
def test_p1_gemma4_fc2_g64_at_i_704(tokens):
    """Gemma 4 at the true I 704: FC1 G128, FC2 G64 (88-byte P1 rows, 8-byte row
    starts). A16 (N <= 8) meets the BF16 bound; A4 meets the NVFP4-oracle bound."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("PRQ1 runs on SM12x")
    e, h, i, topk, activation = 128, 2816, 704, 8, "gelu_tanh"
    gen = torch.Generator().manual_seed(7041)
    weights = _random_p1(e, 2 * i, h, i, gen, device, w2_group=64)
    experts = moe.prepare_weights(
        plan=_plan(8, (e, h, i), activation, w2_group=64), weights=weights
    )
    book = experts.plan._impl.p1_codebook  # default codebook (B12X_PRQ1_PRNG override)
    assert experts.plan._impl.w4a16_scale_format == (
        "prq1_r128_w2g64" if book == "dual32" else f"prq1_{book}_r128_w2g64"
    )
    x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
        device
    )
    plan, actual = _run(experts, x, ids, route_weights)
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        if tokens <= 8:
            expected = _reference_p1(weights, x, ids, route_weights, i, activation)
        else:
            expected = _a4_reference_p1(weights, x, ids, route_weights, i, activation)
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    if tokens <= 8:
        _assert_bf16_bound(actual, expected)
        return
    delta = (actual.float() - expected).norm() / expected.norm()
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"
    torch.testing.assert_close(
        actual.float(), expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )


def test_p1_codebook_plans_name_the_scale_format(monkeypatch):
    monkeypatch.delenv("B12X_PRQ1_PRNG", raising=False)
    for book, fmt in (
        (None, "prq1_r128"),
        ("dual32", "prq1_r128"),
        ("lcg64", "prq1_lcg64_r128"),
        ("knuth64", "prq1_knuth64_r128"),
    ):
        plan = _plan(8, (2, 128, 256), p1_codebook=book)._impl
        assert plan.w4a16_scale_format == fmt
        assert plan.p1_codebook == (book or "dual32")
    plan = _plan(
        8, (2, 256, 256), "gelu_tanh", w2_group=64, p1_codebook="knuth64"
    )._impl
    assert plan.w4a16_scale_format == "prq1_knuth64_r128_w2g64"


# Gemma 4 GeGLU (I 768 G128, I 704 FC2 G64) and a ReLU2 shape at the AutoQuant
# checkpoint's per-expert K range (H 2560, I 1280).
@pytest.mark.parametrize(
    "geometry,topk,activation,w2_group,token_counts",
    [
        ((128, 2816, 768), 8, "gelu_tanh", 128, (1, 8, 128, 256)),
        ((128, 2816, 704), 8, "gelu_tanh", 64, (1, 8, 128, 256)),
        ((64, 2560, 1280), 6, "relu2", 128, (1, 8, 128)),
    ],
)
def test_p1_codebooks_run_side_by_side_in_one_process(
    geometry, topk, activation, w2_group, token_counts
):
    """dual32, lcg64 and knuth64 MoE layers (same seeds and scales) in one process,
    calls interleaved: A16 (N <= 8) meets the BF16 bound and A4 (fused loop N 128,
    staged phases N 256) the NVFP4-oracle bound, each against its own codebook."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("PRQ1 runs on SM12x")
    e, h, i = geometry
    gated = activation != "relu2"
    gen = torch.Generator().manual_seed(9091)
    weights = _random_p1(
        e, (2 if gated else 1) * i, h, i, gen, device, w2_group=w2_group
    )
    books = ("dual32", "lcg64", "knuth64")
    experts = {
        book: moe.prepare_weights(
            plan=_plan(8, (e, h, i), activation, w2_group=w2_group, p1_codebook=book),
            weights=weights,
        )
        for book in books
    }
    for tokens in token_counts:
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
            device
        )
        outputs = {}
        for book in books:
            _, actual = _run(experts[book], x, ids, route_weights)
            outputs[book] = actual
            previous = torch.backends.cuda.matmul.fp32_precision
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            try:
                reference = _reference_p1 if tokens <= 8 else _a4_reference_p1
                expected = reference(
                    weights, x, ids, route_weights, i, activation, book
                )
            finally:
                torch.backends.cuda.matmul.fp32_precision = previous
            if tokens <= 8:
                _assert_bf16_bound(actual, expected)
                continue
            delta = (actual.float() - expected).norm() / expected.norm()
            assert torch.isfinite(actual).all()
            assert delta < 0.01, f"{book} A4 relative L2={delta.item()} at N={tokens}"
        assert not torch.equal(outputs["dual32"], outputs["knuth64"])
        assert not torch.equal(outputs["lcg64"], outputs["knuth64"])


def test_dynamic_launch_policy_carries_the_p1_codebook(monkeypatch):
    """The dynamic launch op takes the codebook in its policy integer (bits 40-41:
    1 = lcg64 and 2 = knuth64 as in the first layout, 3 = explicit dual32); the
    lower bits keep their old layout, and code 0 (no codebook given, every older
    policy) decodes as the default codebook (B12X_PRQ1_PRNG override included)."""
    from b12x.moe.fused_moe import _impl

    fields = dict(
        volatile_launch_state=True,
        external_route_plan_requested=False,
        policy_max_active_clusters=2,
        planned_tile_m=_impl._DYNAMIC_POLICY_TILE_MS[0],
        planned_direct_routing=True,
        w4a8_n64_repacked=False,
    )
    monkeypatch.setenv("B12X_PRQ1_PRNG", "lcg64")
    for book in ("dual32", "lcg64", "knuth64"):
        decoded = _impl._decode_dynamic_launch_policy(
            _impl._encode_dynamic_launch_policy(**fields, p1_codebook=book)
        )
        assert decoded[-3:] == (2, book, False)
    old = _impl._encode_dynamic_launch_policy(**fields)
    assert old >> 40 == 0  # the older layout: no codebook bits
    assert _impl._decode_dynamic_launch_policy(old)[-2] == "lcg64"
    monkeypatch.delenv("B12X_PRQ1_PRNG")
    assert _impl._decode_dynamic_launch_policy(old)[-2] == "dual32"
    # Policy integers of the first codebook layout (lcg64 = 1, knuth64 = 2).
    for code, book in ((1, "lcg64"), (2, "knuth64")):
        assert _impl._decode_dynamic_launch_policy(old | (code << 40))[-2] == book
    # Bit 42: W2-s A4 prefill scales; the codebook bits stay.
    w2s = _impl._decode_dynamic_launch_policy(
        _impl._encode_dynamic_launch_policy(
            **fields, p1_codebook="knuth64", prq_w2s=True
        )
    )
    assert w2s[-3:] == (2, "knuth64", True)
    assert _impl._decode_dynamic_launch_policy(old)[-1] is False


def test_direct_p1_preparation_resolves_an_omitted_codebook(monkeypatch):
    """prepare_prq2_moe_weights(codec="p1") without p1_codebook uses the default
    codebook (B12X_PRQ1_PRNG override included), as PackedSource does; an explicit
    codebook stays."""
    from b12x.moe._shared.kernels.w4a16.prq2 import prepare_prq2_moe_weights
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    e, h, i = 2, 256, 256
    w = _random_p1(e, i, h, i, torch.Generator().manual_seed(11), device)
    args = (w.w13_seeds, w.w13_scales, w.w2_seeds, w.w2_scales)
    kw = dict(
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation="relu2",
        activation_mode="a4",
        codec="p1",
    )
    monkeypatch.setenv("B12X_PRQ1_PRNG", "lcg64")
    assert prepare_prq2_moe_weights(*args, **kw).scale_format == "prq1_lcg64_r128"
    explicit = prepare_prq2_moe_weights(*args, **kw, p1_codebook="dual32")
    assert explicit.scale_format == "prq1_r128"
    monkeypatch.delenv("B12X_PRQ1_PRNG")
    assert prepare_prq2_moe_weights(*args, **kw).scale_format == "prq1_r128"
