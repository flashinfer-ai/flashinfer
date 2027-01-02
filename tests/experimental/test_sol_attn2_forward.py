"""Exercise the experimental MAGI-2 forward path on contiguous and packed QKV."""

import math

import pytest
import torch

from flashinfer.diffusion_ops import sol_attn2
from flashinfer.utils import get_compute_capability


_CC = (
    get_compute_capability(torch.device("cuda")) if torch.cuda.is_available() else None
)
_FORMAT = "e2m1" if _CC == (10, 7) else "int4"
pytestmark = pytest.mark.skipif(
    _CC not in ((10, 3), (10, 7)), reason="Requires SM103a or SM107a"
)


def _inputs(tokens, seed=42):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    buf = torch.randn(
        tokens, 10, 128, generator=rng, device="cuda", dtype=torch.bfloat16
    )
    sinks = torch.linspace(math.log(tokens), 0, 8, device="cuda")
    return buf, sinks


@pytest.mark.parametrize("prefix", [0, 65, 513])
def test_packed_forward_and_state(prefix):
    tokens, padded = 513, 648
    packed, sinks = _inputs(tokens)
    views = packed.split([8, 1, 1], dim=1)
    options = dict(prefix=prefix, fp4_format=_FORMAT, return_state=True)
    raw, state = sol_attn2(*(x.contiguous() for x in views), **options)
    out, actual = sol_attn2(*views, sinks=sinks, padded_tokens=padded, **options)

    assert raw.shape == (tokens, 8, 128)
    assert out.shape == (padded, 8, 128)
    assert out.is_contiguous() and out.dtype == torch.bfloat16
    assert torch.count_nonzero(out[tokens:]).item() == 0
    assert state.basis.shape == state.denominator.shape == (8, tokens)
    assert state.basis.dtype == state.denominator.dtype == torch.float32
    assert torch.equal(state.words, actual.words)
    assert torch.equal(state.basis, actual.basis)
    assert torch.equal(state.denominator, actual.denominator)

    # The saved state is in provider order. The returned output is already restored.
    log_mass = state.denominator.log() + math.log(2) * state.basis
    scale = torch.sigmoid(log_mass - sinks[:, None]).roll(-prefix, dims=1)
    expected = (raw.float() * scale.T.unsqueeze(-1)).bfloat16()
    torch.testing.assert_close(out[:tokens], expected, rtol=2**-7, atol=1e-7)


@pytest.mark.skipif(_CC != (10, 3), reason="Fused key centering requires SM103")
@pytest.mark.parametrize(
    "blocks", [640, 641, 734, 1020, 1021, 1536, 1537, 2049, 10596, 12288]
)
def test_center_keys_matches_torch_reduction(blocks):
    from flashinfer.experimental.sol_attn2.forward import _load

    # Cover both register tiles, the two split paths, and the 46,968- and
    # 678,120-token workloads (734 and 10,596 K64 blocks, respectively).
    rng = torch.Generator(device="cuda").manual_seed(67)
    keys = torch.randn(
        8, blocks, 128, generator=rng, device="cuda", dtype=torch.float32
    )
    expected_mean = keys.mean(dim=1, keepdim=True)
    expected_keys = keys - expected_mean
    mean = torch.empty_like(expected_mean)
    if blocks >= 1021:
        props = torch.cuda.get_device_properties(keys.device)
        target = props.multi_processor_count * (
            props.max_threads_per_multi_processor // 128
        )
        if (target + 7) // 8 < (blocks + 63) // 64:
            pytest.skip("Split reduction unavailable on small GPU partitions")
    assert _load("103a").center_keys(keys, mean)
    assert torch.equal(mean.view(torch.uint8), expected_mean.view(torch.uint8))
    assert torch.equal(keys.view(torch.uint8), expected_keys.view(torch.uint8))


def test_zero_scores_route_across_ballot_batches():
    # Five 256-key groups fill a ballot batch. Leave a partial group and
    # a partial word in the next batch, including a short last K64 block.
    blocks = 5 * 256 + 35
    tokens = blocks * 64 - 7
    q = torch.zeros(tokens, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(tokens, 1, 128, device=q.device, dtype=q.dtype)
    _, state = sol_attn2(q, k, k, prefix=65, fp4_format=_FORMAT, return_state=True)

    # All scores equal their threshold. Only the two prefix blocks and
    # the four-block diagonal window are selected outside the first tile.
    words = state.words.view(torch.int32)
    lane = torch.arange(32, device=q.device, dtype=torch.int32)
    actual = ((words.unsqueeze(-1) >> lane) & 1).bool().flatten(-2)
    key = torch.arange(actual.size(-1), device=q.device)
    start = 2 * torch.arange(actual.size(1), device=q.device)[:, None]
    diagonal = (key >= start - 1) & (key <= start + 2)
    expected = (key < blocks) & ((start < 2) | (key < 2) | diagonal)
    assert torch.equal(actual, expected.expand_as(actual))


def test_short_schedule_matches_head_order_at_cutoff():
    # At the two-wave cutoff, leave exactly one K64 outside the prefix.
    # Every 128-row query tile still starts inside it, so both schedules
    # visit every KV block in the same order for a given query.
    device = torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    tokens = 2 * sms * 128
    prefix = tokens - 64
    packed, sinks = _inputs(tokens)
    options = dict(sinks=sinks, fp4_format=_FORMAT, return_state=True)
    expected, ref = sol_attn2(*packed.split([8, 1, 1], dim=1), prefix=tokens, **options)
    # Undo the input rotation so both calls see identical internal rows.
    shifted = packed.roll(-prefix, 0)
    out, state = sol_attn2(*shifted.split([8, 1, 1], dim=1), prefix=prefix, **options)
    assert torch.equal(
        out.roll(prefix, 0).view(torch.uint8), expected.view(torch.uint8)
    )
    assert torch.equal(state.words, ref.words)
    assert torch.equal(state.basis.view(torch.uint8), ref.basis.view(torch.uint8))
    assert torch.equal(
        state.denominator.view(torch.uint8), ref.denominator.view(torch.uint8)
    )


@pytest.mark.parametrize("magnitude", [0.25, 1.0])
def test_negative_scores_with_partial_center_group(magnitude):
    # The reference includes zero-filled centers when initializing the basis.
    # Both real K64 blocks have negative scores. Only the larger magnitude
    # underflows the four-bit probability grid.
    q = torch.full((128, 8, 128), magnitude, dtype=torch.bfloat16, device="cuda")
    v = torch.ones((128, 1, 128), dtype=q.dtype, device=q.device)
    k = -v * magnitude
    kwargs = dict(return_state=True, fp4_format=_FORMAT)
    raw, state = sol_attn2(q, k, v, **kwargs)
    sinks = torch.zeros(8, dtype=torch.float32, device=q.device)
    out, saved = sol_attn2(q, k, v, sinks=sinks, **kwargs)
    assert torch.equal(state.words, saved.words)
    assert torch.equal(state.basis, saved.basis)
    assert torch.equal(state.denominator, saved.denominator)
    assert state.basis.count_nonzero() == 0
    assert torch.isfinite(out).all()
    if magnitude == 1.0:
        assert state.denominator.count_nonzero() == 0
        assert raw.count_nonzero() == 0
        assert out.count_nonzero() == 0
    else:
        assert (state.denominator > 0).all()
        assert (raw > 0).all()
        assert (out > 0).all()


def test_dense4_with_zero_value_sink():
    tokens = 256
    packed, sinks = _inputs(tokens)
    q, k, v = packed.split([8, 1, 1], dim=1)
    q[:, 0].zero_()  # Zero logits and a log(T) sink give the sink half the mass.
    out, state = sol_attn2(
        q, k, v, prefix=tokens, sinks=sinks, fp4_format=_FORMAT, return_state=True
    )
    mass = (state.basis[0] * math.log(2)).exp() * state.denominator[0]
    torch.testing.assert_close(mass, torch.full_like(mass, tokens), rtol=1e-5, atol=0)

    # FP32 reference includes the extra softmax entry independently of saved state.
    scores = (q.float().transpose(0, 1) @ k[:, 0].float().T) / math.sqrt(128)
    logits = torch.cat([scores, sinks[:, None, None].expand(-1, tokens, 1)], dim=-1)
    ref = (logits.softmax(-1)[..., :-1] @ v[:, 0].float()).transpose(0, 1)
    delta = out.float() - ref
    # The dense path still quantizes Q/K, probabilities and V to four bits.
    assert delta.norm() < 0.4 * ref.norm()
    assert delta[:, 0].norm() < 0.2 * ref[:, 0].norm()


def test_forward_cuda_graph_changed_inputs():
    packed, sinks = _inputs(1025)

    def run():
        return sol_attn2(
            *packed.split([8, 1, 1], dim=1), prefix=63, sinks=sinks, fp4_format=_FORMAT
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()

    for seed in (11, 29):
        packed.copy_(_inputs(1025, seed)[0])
        sinks.add_(0.5)
        graph.replay()
        torch.testing.assert_close(captured, run(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "invalid",
    [
        {"prefix": -1},
        {"prefix": 257},
        {"padded_tokens": 255},
        {"beta": math.nan},
        {"fp4_format": "unknown"},
    ],
)
def test_invalid_options(invalid):
    packed, _ = _inputs(256)
    options = {"fp4_format": _FORMAT, **invalid}
    with pytest.raises(ValueError):
        sol_attn2(*packed.split([8, 1, 1], dim=1), **options)


@pytest.mark.parametrize(
    "invalid", ["heads", "length", "stride", "dtype", "sink", "grad"]
)
def test_invalid_inputs(invalid):
    packed, sinks = _inputs(256)
    q, k, v = packed.split([8, 1, 1], dim=1)
    if invalid == "heads":
        q = q[:, :7]
    elif invalid == "length":
        k = k[:-1]
    elif invalid == "stride":
        v = torch.stack([v, v], dim=-1)[..., 0]
    elif invalid == "dtype":
        q = q.half()
    elif invalid == "sink":
        sinks = sinks[:-1]
    else:
        q = q.contiguous().requires_grad_()
    with pytest.raises(ValueError):
        sol_attn2(q, k, v, sinks=sinks, fp4_format=_FORMAT)


@pytest.mark.parametrize("rows", [1, 3, 65, 513])
def test_qkv_exchange_layout(rows):
    from flashinfer.experimental.sol_attn2.cute_kernels import (
        pack_qkv,
        restore_output,
        scale_output,
    )

    rng = torch.Generator(device="cuda").manual_seed(8653)
    q, k, v = [
        torch.randn(rows, h, 128, generator=rng, device="cuda", dtype=torch.bfloat16)
        for h in (64, 8, 8)
    ]
    q[0, 0, 0] = -0.0
    expected = torch.cat(
        [x.view(rows, 8, -1, 128).transpose(0, 1) for x in (q, k, v)], dim=2
    ).flatten(0, 1)
    send = pack_qkv(q, k, v)
    assert send.shape == (8 * rows, 10, 128) and send.is_contiguous()
    assert torch.equal(send.view(torch.uint8), expected.view(torch.uint8))
    recv = send[:, :8].contiguous()
    result = restore_output(recv)
    assert result.is_contiguous()
    assert torch.equal(result.view(torch.uint8), q.view(torch.uint8))
    weights = torch.randn(8, rows * 8, device="cuda", generator=rng).T
    scaled = torch.empty_like(recv)
    scale_output(recv, weights, scaled)
    ref = (recv.float() * weights[:, :, None]).bfloat16()
    assert torch.equal(scaled.view(torch.uint8), ref.view(torch.uint8))


def test_sink_unaligned_contiguous_view():
    from flashinfer.diffusion_ops import sol_attn2_apply_sinks

    x = torch.randn(8 * 128 + 1, device="cuda", dtype=torch.bfloat16)[1:].view(
        8, 1, 128
    )
    basis = torch.zeros(1, 8, device="cuda")
    denom = torch.ones_like(basis)
    sinks = torch.zeros(1, device="cuda")
    actual = sol_attn2_apply_sinks(x, basis, denom, sinks, prefix=3, padded_tokens=11)
    assert torch.equal(actual[:8], x.roll(-3, dims=0) * 0.5)
    assert actual[8:].count_nonzero() == 0
