"""CUDA tests for the experimental Sol-Attn2 learned-sink correction."""

import math

import pytest
import torch
import torch.nn.functional as F

from flashinfer.diffusion_ops import sol_attn2_apply_sinks
from flashinfer.utils import get_compute_capability


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) < (8, 0),
    reason="Sol-Attn2 sink correction requires CUDA BF16 support",
)


def _inputs(tokens, heads, seed=42):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, device="cuda", dtype=torch.float32)

    output = normal(tokens, heads, 128).bfloat16()
    basis = normal(heads, tokens) * 3
    denominator = normal(heads, tokens).exp()
    sinks = normal(heads)
    return output, basis, denominator, sinks


def _reference(output, basis, denominator, sinks, *, prefix=0, padded_tokens=None):
    log_mass = denominator.log() + math.log(2) * basis
    scale = torch.sigmoid(log_mass - sinks[:, None])
    corrected = (output.float() * scale.T.unsqueeze(-1)).bfloat16()
    restored = corrected.roll(-prefix, dims=0)
    padding = 0 if padded_tokens is None else padded_tokens - output.shape[0]
    return F.pad(restored, (0, 0, 0, 0, 0, padding))


def _check(actual, expected, tokens):
    assert actual.is_contiguous()
    assert actual.dtype == torch.bfloat16
    # Allow one BF16 rounding step for differences in FP32 log/sigmoid evaluation.
    torch.testing.assert_close(actual, expected, rtol=2**-7, atol=1e-7)
    assert torch.count_nonzero(actual[tokens:]).item() == 0


@pytest.mark.parametrize(
    "tokens,heads,prefix,padded_tokens",
    [(1, 1, 0, None), (17, 3, 17, 17), (65, 5, 1, 129), (513, 8, 31, 520)],
)
def test_apply_sinks(tokens, heads, prefix, padded_tokens):
    args = _inputs(tokens, heads)
    options = dict(prefix=prefix, padded_tokens=padded_tokens)
    expected = _reference(*args, **options)
    actual = sol_attn2_apply_sinks(*args, **options)
    _check(actual, expected, tokens)


def test_apply_sinks_extreme_log_mass():
    # Computing exp2(basis) directly would overflow the positive entry.
    args = _inputs(3, 1)
    args[1].copy_(torch.tensor([[-256.0, 0.0, 256.0]], device="cuda"))
    args[2].fill_(1)
    args[3].zero_()
    expected = _reference(*args)
    _check(sol_attn2_apply_sinks(*args), expected, 3)


def test_apply_sinks_cuda_graph_replay():
    tokens, heads = 131, 3
    args = _inputs(tokens, heads)
    options = dict(prefix=27, padded_tokens=160)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sol_attn2_apply_sinks(*args, **options)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = sol_attn2_apply_sinks(*args, **options)

    for seed in (11, 29):
        new_inputs = _inputs(tokens, heads, seed)
        for dst, src in zip(args, new_inputs, strict=True):
            dst.copy_(src)
        graph.replay()
        _check(captured, _reference(*new_inputs, **options), tokens)


@pytest.mark.parametrize(
    "arg", [0, 1, 2, 3], ids=["output", "basis", "denominator", "sinks"]
)
@pytest.mark.parametrize("invalid", ["shape", "dtype", "stride", "device"])
def test_apply_sinks_rejects_invalid_tensor(arg, invalid):
    args = list(_inputs(11, 3))
    value = args[arg]
    if invalid == "shape":
        args[arg] = value[..., :-1].contiguous()
    elif invalid == "dtype":
        args[arg] = value.half()
    elif invalid == "stride":
        args[arg] = torch.stack((value, value), dim=-1)[..., 0]
    else:
        args[arg] = value.cpu()
    with pytest.raises(ValueError):
        sol_attn2_apply_sinks(*args)


@pytest.mark.parametrize("tokens,heads", [(0, 3), (11, 0)])
def test_apply_sinks_rejects_empty_input(tokens, heads):
    with pytest.raises(ValueError):
        sol_attn2_apply_sinks(*_inputs(tokens, heads))


@pytest.mark.parametrize(
    "options",
    [
        {"prefix": -1},
        {"prefix": 12},
        {"prefix": 1.5},
        {"padded_tokens": 10},
        {"padded_tokens": 11.5},
    ],
)
def test_apply_sinks_rejects_invalid_layout(options):
    with pytest.raises(ValueError):
        sol_attn2_apply_sinks(*_inputs(11, 3), **options)


@pytest.mark.parametrize("arg", [0, 1, 2, 3])
def test_apply_sinks_rejects_gradients(arg):
    args = _inputs(11, 3)
    args[arg].requires_grad_(True)
    with pytest.raises(ValueError, match="inference-only"):
        sol_attn2_apply_sinks(*args)
    with torch.no_grad():
        _check(sol_attn2_apply_sinks(*args), _reference(*args), 11)
