"""PRQ2 A4 in the fused W4A16 loop (run_w4a16_moe(prq2_a4=True)) against an NVFP4 oracle."""

from __future__ import annotations

import pytest
import torch

from tests.experimental.b12x.moe.test_prq2 import decode, raw_weights

_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4(values: torch.Tensor) -> torch.Tensor:
    """quantize_block_fp4 with global scale 1, dequantized: per-16 E4M3 scale of
    amax / 6, E2M1 codes rounded to nearest (ties to even code)."""
    blocks = values.float().reshape(-1, 16)
    amax = blocks.abs().amax(-1, keepdim=True)
    scale = (amax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    mag = (blocks / safe).abs()
    t = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    idx = (
        (mag > t[0]).long()
        + (mag >= t[1]).long()
        + (mag > t[2]).long()
        + (mag >= t[3]).long()
        + (mag > t[4]).long()
        + (mag >= t[5]).long()
        + (mag > t[6]).long()
    )
    codes = torch.tensor(_GRID, device=values.device)[idx] * torch.sign(blocks)
    return torch.where(scale > 0, codes * scale, torch.zeros_like(codes)).reshape(
        values.shape
    )


@pytest.mark.parametrize("activation", ["relu2", "silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens", [1, 2, 4, 5, 17])
def test_fused_prq2_a4_matches_nvfp4_oracle(activation, tokens):
    # I 384: FC2 rows of three K128 units start off the 64-byte windows.
    _check_fused_case(activation, tokens, i=384, w2_group=128)


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens", [1, 5, 17, 64])
def test_fused_prq2_a4_fc2_g64_half_k_tile(activation, tokens):
    """FC2 G64 (two scales per K128 tile) at I 192 = 1.5 K128 tiles, as Gemma 4 I 704."""
    _check_fused_case(activation, tokens, i=192, w2_group=64)


@pytest.mark.parametrize("activation", ["relu2", "silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens", [17, 40])
def test_fused_prq2_a4_m16_route_blocks(activation, tokens):
    """M16 route blocks: one N8 token MMA per 8-row half, epilogue per half."""
    _check_fused_case(activation, tokens, i=384, w2_group=128, block=16)


@pytest.mark.parametrize("tokens", [17, 40])
def test_fused_prq2_a4_m16_fc2_g64(tokens):
    _check_fused_case("gelu_tanh", tokens, i=192, w2_group=64, block=16)


def _check_fused_case(activation, tokens, *, i, w2_group, block=8):
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
    from b12x.moe._shared.kernels.w4a16.kernel import run_w4a16_moe
    from b12x.moe._shared.kernels.w4a16.prq2 import prepare_prq2_moe_weights

    device = require_b12x()
    e, h, topk = 4, 256, 2
    gated = activation != "relu2"
    rows13 = 2 * i if gated else i
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, rows13, h, 128)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, w2_group)]
    prepared = prepare_prq2_moe_weights(
        up_seed.view(torch.uint8),
        up_scale,
        down_seed.view(torch.uint8),
        down_scale,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation=activation,
        group_size=128,
        activation_mode="a4",
        w2_group_size=w2_group,
    )
    buffers = make_w4a16_packed_buffers(
        prepared,
        m=tokens,
        topk=topk,
        dtype=torch.bfloat16,
        device=device,
        block_size_m=block,
    )
    generator = torch.Generator(device=device).manual_seed(5)
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.125).bfloat16()
    ids = torch.randint(
        e, (tokens, topk), device=device, dtype=torch.int32, generator=generator
    )
    weights = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    up = decode(up_seed, up_scale, 128)
    down = decode(down_seed, down_scale, w2_group)

    actual = run_w4a16_moe(
        x,
        prepared,
        weights,
        ids,
        activation=activation,
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        prefill_sum_accum=buffers.prefill_sum_accum,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        fast_math=False,
        route_mode="packed",
        prq2_a4=True,
        route_block_size_m=block,
    ).float()

    xq = _nvfp4(x)
    expected = torch.zeros(tokens, h, device=device)
    for token in range(tokens):
        for route in range(topk):
            expert = int(ids[token, route])
            hidden = (xq[token].double() @ up[expert].double().T).float()
            if gated:  # PRQ2 FC1 rows are up-first: [up, gate]
                gate = hidden[i:]
                if activation == "gelu_tanh":
                    act = (
                        torch.nn.functional.gelu(gate, approximate="tanh") * hidden[:i]
                    )
                else:
                    act = gate * torch.sigmoid(gate) * hidden[:i]
            else:
                act = hidden.relu().square()
            act = _nvfp4(
                act.bfloat16().float()
            )  # the B12X A4 phases quantize the BF16 activation
            expected[token] += (
                act.double() @ down[expert].double().T
            ).float() * weights[token, route]
    delta = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"relative L2={delta.item()}"
    torch.testing.assert_close(
        actual, expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )


def test_single_token_a4_runs_on_the_launch_stream_in_preallocated_ids():
    """M1 A4 builds its masked block IDs on the launch stream, inside the
    caller's preallocated block_expert_ids; an ID >= E contributes nothing."""
    import cuda.bindings.driver as cuda
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
    from b12x.moe._shared.kernels.w4a16.kernel import run_w4a16_moe
    from b12x.moe._shared.kernels.w4a16.prq2 import prepare_prq2_moe_weights

    device = require_b12x()
    e, h, i, topk = 4, 256, 384, 3
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, i, h, 128)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, 128)]
    prepared = prepare_prq2_moe_weights(
        up_seed.view(torch.uint8),
        up_scale,
        down_seed.view(torch.uint8),
        down_scale,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation="relu2",
        group_size=128,
        activation_mode="a4",
    )
    x = (torch.randn(1, h, device=device) * 0.125).bfloat16()
    ids = torch.tensor([[2, e, 0]], device=device, dtype=torch.int32)  # e: dropped
    weights = torch.tensor([[0.5, 0.3, 0.2]], device=device)

    def run(stream):
        buffers = make_w4a16_packed_buffers(
            prepared, m=1, topk=topk, dtype=torch.bfloat16, device=device
        )
        block_ptr = buffers.block_expert_ids.data_ptr()
        out = run_w4a16_moe(
            x,
            prepared,
            weights,
            ids,
            activation="relu2",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=buffers.output,
            prefill_sum_accum=buffers.prefill_sum_accum,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            fast_math=False,
            prq2_a4=True,  # route_mode "auto" resolves to packed routes
            stream=stream,
        )
        torch.cuda.synchronize()
        assert buffers.block_expert_ids.data_ptr() == block_ptr
        assert buffers.block_expert_ids[:topk].tolist() == [2, -1, 0]
        return out.clone()

    from b12x.moe._shared.kernels.w4a16 import kernel as w4a16_kernel

    # The side stream goes first, so it builds the cached route tensors (a miss).
    w4a16_kernel._prq2_a4_single_token_route_cache.pop((ids.device, topk), None)
    side = torch.cuda.Stream(device=device)
    actual = run(cuda.CUstream(side.cuda_stream))
    expected = run(None)
    assert torch.equal(actual, expected)
    assert torch.isfinite(expected.float()).all()


def test_single_token_route_cache_keeps_the_first_published_tensors(monkeypatch):
    """A builder that missed the cache while another thread published the same
    key returns the published tensors: a captured graph may already read them."""
    from b12x.testing.reference.helpers import require_b12x

    device = torch.device(require_b12x())
    from b12x.moe._shared.kernels.w4a16 import kernel as w4a16_kernel

    class Racy(dict):  # the other thread publishes between get and setdefault
        def get(self, key, default=None):
            return default

    published = (torch.zeros(24, dtype=torch.int32, device=device),) * 2
    cache = Racy({(device, 3): published})
    monkeypatch.setattr(w4a16_kernel, "_prq2_a4_single_token_route_cache", cache)
    stream = torch.cuda.current_stream(device)
    assert w4a16_kernel._prq2_a4_single_token_routes(device, 3, stream) is published
