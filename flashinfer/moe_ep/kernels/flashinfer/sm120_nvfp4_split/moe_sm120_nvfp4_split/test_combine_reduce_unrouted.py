"""K3 must skip negative (unrouted) top-k slots instead of reading their rows."""

import pytest
import torch
from cuda.bindings import driver as cuda

from moe_sm120_nvfp4_split.api import compile_combine_reduce


def _require_sm12x():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires an SM12x CUDA device")


@pytest.mark.parametrize("with_score", [False, True])
def test_k3_skips_unrouted_slots(with_score):
    _require_sm12x()
    tokens, top_k, hidden = 16, 6, 4096
    generator = torch.Generator(device="cuda").manual_seed(5)
    combine = torch.randn(
        (tokens, top_k, hidden),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    ids = torch.randint(
        0, 256, (tokens, top_k), dtype=torch.int64, device="cuda", generator=generator
    )
    invalid = torch.rand((tokens, top_k), device="cuda", generator=generator) < 0.3
    invalid[3] = True  # a fully unrouted token
    ids[invalid] = -1
    # K2 never writes unrouted rows; they may hold anything, including NaN.
    combine[invalid] = float("nan")
    score = (
        torch.rand((tokens, top_k), device="cuda", generator=generator)
        if with_score
        else None
    )
    output = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled, combine_cute, output_cute, score_cute, k3_stream, idx_cute = (
        compile_combine_reduce(combine, output, score, topk_idx=ids, stream=stream)
    )
    compiled(
        combine_cute=combine_cute,
        reduced_cute=output_cute,
        topk_score_cute=score_cute,
        stream=k3_stream,
        topk_idx_cute=idx_cute,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(output.float()).all()
    assert not output[3].any()
    rows = combine.float().masked_fill(invalid[..., None], 0.0)
    if score is None:
        expected = rows.sum(dim=1).to(torch.bfloat16)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    else:
        # The kernel uses packed FMA in slot order; compare at BF16 tolerance.
        expected = (rows * score[..., None]).sum(dim=1).to(torch.bfloat16)
        torch.testing.assert_close(output, expected, rtol=1.6e-2, atol=1e-2)


def test_k3_rejects_bad_topk_idx():
    _require_sm12x()
    combine = torch.zeros((4, 2, 1024), dtype=torch.bfloat16, device="cuda")
    output = torch.empty((4, 1024), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError):
        compile_combine_reduce(
            combine, output, None, topk_idx=torch.zeros((4, 3), dtype=torch.int64, device="cuda")
        )
    with pytest.raises(TypeError):
        compile_combine_reduce(
            combine, output, None, topk_idx=torch.zeros((4, 2), dtype=torch.float32, device="cuda")
        )
