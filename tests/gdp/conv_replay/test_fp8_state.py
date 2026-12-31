# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay_quantize_state / gdp_conv_replay_dequantize_state (FP8 checkpoint <-> 16 / 32-bit state): the
quantizer bit for bit against the FP8 reference's checkpoint quantizer (fp8_reference/quant.py, the bit-exact model of
the decode flush's conversions; test_fp8's bits tests hold the op's flush to the same model) for both roundings and
fits, input dtypes and seeds; the host quantizer of the op's tests (host.quantize_state_e4m3); the dequantizer as one
rounding of scale x code; the round trip; argument checks (CPU), and the same results on the GPU, inside a CUDA graph
too."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fixtures import GPU, bits
from fp8_reference import quant

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from flashinfer.gdp_conv_replay_kernels.host import quantize_state_e4m3

quantize = gdp_kernels.gdp_conv_replay_quantize_state
dequantize = gdp_kernels.gdp_conv_replay_dequantize_state
FP8 = torch.float8_e4m3fn


def _states(dtype, device="cpu", seed=0):
    """[2, 3, 64, 128] states with rows of very different magnitudes, a zero row, a row of one nonzero value, tiny
    (subnormal-grid) values and exact ties of the E4M3 grid."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((2, 3, 64, 128), generator=g, dtype=torch.float64)
    x = x * torch.logspace(-6, 3, 64, dtype=torch.float64)[:, None]
    x[0, 0, 0] = 0.0
    x[0, 0, 1] = 0.0
    x[0, 0, 1, 5] = -3.0
    x[0, 1, 2, :64] = 2.0**-12 * torch.randn(64, generator=g, dtype=torch.float64)
    x[1, 2, 3] = torch.arange(128, dtype=torch.float64) / 8.0 - 8.0
    return x.to(dtype).to(device)


def _reference(state, mode, seed, fit):
    codes, scale = quant.quantize_rows(
        state.float().cpu().numpy(),
        mode=mode,
        rbits=seed & 0xFFFFFFFF,
        norm=True,
        fit=fit,
    )
    return torch.from_numpy(codes), torch.from_numpy(scale)


@pytest.mark.parametrize("fit", ["lsq", "norm"])
@pytest.mark.parametrize(
    "mode,seed",
    [("rn", 0), ("sr", 123456789), ("sr", -5), ("sr", (7 << 32) + 0x1234ABCD)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_quantize_matches_reference(dtype, mode, seed, fit):
    """Codes and scales bit for bit against the reference quantizer (FP64 fit sums, one FP32 rounding of the scale)."""
    state = _states(dtype)
    rand_seed = torch.tensor([seed], dtype=torch.int64) if mode == "sr" else None
    codes, scale = quantize(state, fp8_scale_fit=fit, rand_seed=rand_seed)
    want_codes, want_scale = _reference(state, mode, seed, fit)
    assert codes.dtype == FP8 and tuple(codes.shape) == tuple(state.shape)
    assert scale.dtype == torch.float32 and tuple(scale.shape) == tuple(
        state.shape[:-1]
    )
    assert torch.equal(bits(codes), want_codes), int((bits(codes) != want_codes).sum())
    assert torch.equal(bits(scale), want_scale.view(torch.int32))
    if mode == "rn":
        # the op tests' host quantizer (round to nearest) gives the same bytes
        host_codes, host_scale = quantize_state_e4m3(state, fit=fit)
        assert torch.equal(bits(codes), bits(host_codes)) and torch.equal(
            bits(scale), bits(host_scale)
        )


def test_quantize_rounding_modes_and_outputs():
    """stochastic_rounding: None follows rand_seed, "none" rounds to nearest whatever rand_seed, "shared_value" needs
    rand_seed; state_out / state_scale_out receive the results (e.g. a pool slot)."""
    state = _states(torch.float32)
    seed = torch.tensor([99], dtype=torch.int64)
    rn = quantize(state)
    assert all(
        torch.equal(bits(a), bits(b))
        for a, b in zip(
            rn,
            quantize(state, rand_seed=seed, stochastic_rounding="none"),
            strict=False,
        )
    )
    sr = quantize(state, rand_seed=seed)
    assert all(
        torch.equal(bits(a), bits(b))
        for a, b in zip(
            sr,
            quantize(state, rand_seed=seed, stochastic_rounding="shared_value"),
            strict=False,
        )
    )
    assert not torch.equal(bits(sr[0]), bits(rn[0]))
    pool, pool_scale = torch.zeros((4, 3, 64, 128), dtype=FP8), torch.zeros((4, 3, 64))
    codes, scale = quantize(state[1], pool[2], pool_scale[2], rand_seed=seed)
    assert (
        codes.data_ptr() == pool[2].data_ptr()
        and scale.data_ptr() == pool_scale[2].data_ptr()
    )
    assert torch.equal(bits(pool[2]), bits(sr[0][1])) and torch.equal(
        bits(pool_scale[2]), bits(sr[1][1])
    )
    assert not bits(pool[[0, 1, 3]]).any() and not bits(pool_scale[[0, 1, 3]]).any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dequantize(dtype):
    """scale x code rounded once to dtype (the FP64 product is exact); out= receives it; the round trip of a state is
    within one E4M3 grid step of its row grid (round to nearest: half a step, plus the fit's scale change)."""
    state = _states(torch.float32, seed=3)
    for fit in ("lsq", "norm"):
        codes, scale = quantize(state, fp8_scale_fit=fit)
        exact = torch.from_numpy(quant.decode_rows(bits(codes).numpy(), scale.numpy()))
        got = dequantize(codes, scale, dtype)
        assert got.dtype == dtype and torch.equal(bits(got), bits(exact.to(dtype)))
        out = torch.empty(state.shape, dtype=dtype)
        assert dequantize(codes, scale, dtype, out) is out and torch.equal(
            bits(out), bits(got)
        )
        if dtype == torch.float32:
            x = state.double().numpy()
            inv_r = np.maximum(np.abs(x).max(-1), float(quant.AMAX_FLOOR)) / 448.0
            step = quant.ulp8(np.abs(x), inv_r)
            # scale = inv_r c: the fit moves a decoded value by (1 - 1 / c) of itself
            fit_change = np.abs(1 - inv_r / scale.double().numpy())[..., None] * np.abs(
                exact.numpy()
            )
            assert (
                np.abs(exact.numpy() - x) <= (0.5 * step + fit_change) * (1 + 2.0**-20)
            ).all()


def test_argument_checks():
    state = _states(torch.float32)
    with pytest.raises(ValueError, match="state must be"):
        quantize(state[..., :64])
    with pytest.raises(ValueError, match="state must be"):
        quantize(state.double())
    with pytest.raises(ValueError, match="fp8_scale_fit"):
        quantize(state, fp8_scale_fit="l2")
    with pytest.raises(ValueError, match="needs rand_seed"):
        quantize(state, stochastic_rounding="shared_value")
    with pytest.raises(ValueError, match="rand_seed must be"):
        quantize(state, rand_seed=torch.tensor([1], dtype=torch.int32))
    with pytest.raises(TypeError):
        quantize(state, stochastic_rounding=1)
    with pytest.raises(ValueError, match="state_out"):
        quantize(state, torch.empty(state.shape, dtype=torch.uint8))
    with pytest.raises(ValueError, match="state_scale_out"):
        quantize(state, None, torch.empty(state.shape[:-1], dtype=torch.float16))
    codes, scale = quantize(state)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        dequantize(codes.view(torch.uint8), scale)
    with pytest.raises(ValueError, match="state_scale"):
        dequantize(codes, scale[..., :32])
    with pytest.raises(ValueError, match="dtype"):
        dequantize(codes, scale, torch.float64)
    with pytest.raises(ValueError, match="out"):
        dequantize(
            codes, scale, torch.float16, torch.empty(state.shape, dtype=torch.float32)
        )


@GPU
def test_gpu_and_graph():
    """On the GPU: the same bytes as on the CPU, and inside a CUDA graph (no host sync): a replay with a new seed value
    gives that seed's codes."""
    state = _states(torch.bfloat16).cuda()
    seed = torch.tensor([2024], dtype=torch.int64, device="cuda")
    for fit in ("lsq", "norm"):
        codes, scale = quantize(state, fp8_scale_fit=fit, rand_seed=seed)
        want_codes, want_scale = _reference(state, "sr", 2024, fit)
        assert torch.equal(bits(codes), want_codes) and torch.equal(
            bits(scale), want_scale.view(torch.int32)
        )
        values = dequantize(codes, scale, torch.float16)
        assert torch.equal(
            bits(values), bits(dequantize(codes.cpu(), scale.cpu(), torch.float16))
        )
    pool, pool_scale = (
        torch.zeros((2, 3, 64, 128), dtype=FP8, device="cuda"),
        torch.zeros((2, 3, 64), device="cuda"),
    )
    quantize(state, pool, pool_scale, rand_seed=seed)  # warm-up
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quantize(state, pool, pool_scale, rand_seed=seed)
    seed.fill_(-77)
    graph.replay()
    torch.cuda.synchronize()
    want_codes, want_scale = _reference(state, "sr", -77, "lsq")
    assert torch.equal(bits(pool), want_codes) and torch.equal(
        bits(pool_scale), want_scale.view(torch.int32)
    )
