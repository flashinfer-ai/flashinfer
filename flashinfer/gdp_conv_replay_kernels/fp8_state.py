# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 (float8_e4m3fn) checkpoint conversions between `gdp_conv_replay`'s FP8 state and the 16 / 32-bit states other
kernels read or write, e.g. a prefill kernel:

  gdp_conv_replay_quantize_state     a 16 / 32-bit state [..., 64, 128] -> E4M3 codes + one FP32 scale per dv row, with
                                     the decode flush's row quantizer (fit and rounding), e.g. a prefill's final state
                                     written into an FP8 pool slot;
  gdp_conv_replay_dequantize_state   E4M3 codes + row scales -> FP16 / BF16 / FP32 values (scale x code, rounded once),
                                     e.g. the input of a prefill kernel that reads 16 / 32-bit states only.

Both are torch operations on any device (no host sync: CUDA graph capturable); neither changes the FP8 pool format.
"""
from __future__ import annotations

import torch

from .conv_math import DK, DV
from .host import check_rand_seed, stochastic_rounding_enabled

__all__ = ["gdp_conv_replay_quantize_state", "gdp_conv_replay_dequantize_state", "FP8_SCALE_FITS"]

E4M3_MAX = 448.0
# The row quantizer's amax floor 448 x 2^-117 (= 1.75 x 2^-109, an FP32 normal; gdp_stages.E4M3_AMAX_FLOOR)
E4M3_AMAX_FLOOR = 448.0 * 2.0 ** -117
# gdp_conv_replay's fp8_scale_fit values
FP8_SCALE_FITS = ("lsq", "norm")
_STATE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_M32 = 0xFFFFFFFF


def _bitrev16(v):
    """bit-reverse of the 16-bit values of an int64 tensor."""
    out = torch.zeros_like(v)
    for i in range(16):
        out = out | (((v >> i) & 1) << (15 - i))
    return out


def _key_noise(rand_seed, keys):
    """The decode flush's 16-bit SR noise per key (int64 [keys]) for the 32 low bits of rand_seed: cvt.rs.e4m3x4
    rounds keys 4j .. 4j + 3 (bytes 0..3 of a code word) with rbits[15:0], bitrev16(rbits[15:0]), rbits[31:16],
    bitrev16(rbits[31:16]); every word of the launch uses the same 32 bits."""
    rbits = rand_seed.reshape(1).to(torch.int64) & _M32
    lo, hi = rbits & 0xFFFF, (rbits >> 16) & 0xFFFF
    return torch.cat([lo, _bitrev16(lo), hi, _bitrev16(hi)]).repeat(keys // 4)


def _e4m3_sr(y, noise):
    """cvt.rs.satfinite.e4m3 of FP32 y with 16-bit noise per element: t = floor(|y| / ulp x 2^16) (ulp: the E4M3 grid
    spacing at |y|, 2^-9 below 2^-6), code = (t + noise) >> 16 grid steps, |v| > 448 -> 448, the sign kept (also on
    zero). Exact in FP64."""
    a = y.abs().double()
    _, e = torch.frexp(a)                       # a = f 2^e, f in [0.5, 1): floor(log2 a) = e - 1
    ulp = torch.ldexp(torch.ones_like(a), torch.clamp(e - 1, min=-6) - 3)
    steps = (torch.floor(a / ulp * 65536.0).to(torch.int64) + noise) >> 16
    v = torch.clamp(steps.double() * ulp, max=E4M3_MAX)
    return torch.copysign(v, y.double()).to(torch.float8_e4m3fn)


def _to_fp32_odd(x):
    """FP64 x rounded to FP32 with round to odd: truncated toward zero, the last significand bit set when inexact.
    Rounding that to FP16 / BF16 (11 / 8 significant bits, at least two fewer than FP32's 24, in FP32's exponent range
    or a narrower one) to nearest even gives x rounded once to nearest even; a direct cast rounds twice (FP64 -> FP32
    -> the 16-bit type), which can differ near a 16-bit tie. Overflow and NaN stay as in the direct cast."""
    y = x.to(torch.float32)
    wide = y.double()
    word = y.view(torch.int32)
    # a magnitude rounded up steps down one ulp (the int32 view's magnitude bits), then the sticky bit
    word = (word - (wide.abs() > x.abs()).to(torch.int32)) | (wide != x).to(torch.int32)
    return word.view(torch.float32)


def _check_out(out, shape, dtype, device, name):
    if out is not None and (not isinstance(out, torch.Tensor) or out.dtype != dtype or tuple(out.shape) != shape
                            or out.device != device):
        raise ValueError(f"{name} must be a {dtype} {shape} tensor on {device}")


def gdp_conv_replay_quantize_state(
    state: torch.Tensor,
    state_out: torch.Tensor | None = None,
    state_scale_out: torch.Tensor | None = None,
    *,
    fp8_scale_fit: str = "lsq",
    rand_seed: torch.Tensor | None = None,
    stochastic_rounding: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """An FP8 checkpoint (E4M3 codes, FP32 scales: value = scale x code) of a 16 / 32-bit state, with the row quantizer
    of `gdp_conv_replay`'s flush: e.g. a prefill kernel's final state written into an FP8 pool slot.

    state: [..., 64, 128] FP16 / BF16 / FP32 (V x K, as the op stores it), any device. Per dv row x of 128 keys (in
    FP32): den = max(max |x|, 448 x 2^-117), r = fl32(448 / den), y = fl32(x r), code = E4M3(y) (satfinite), scale =
    fl32(den / 448) x c rounded once to FP32, with the fit c (the op's fp8_scale_fit, computed in FP64 from y and the
    codes; 1 when every code of the row is 0): "lsq" (default) c = sum y q / sum q^2, "norm" c = sqrt(sum y^2 /
    sum q^2). The op's flush computes the same quantities with FP32 sums, so its scale can differ from this one by a
    few FP32 ulps; the codes of the same FP32 rows are the same.

    Rounding (the op's names and modes): rand_seed, an int64 [1] tensor on the state's device, selects stochastic
    rounding with the op's scheme (one 32-bit value, the seed's low 32 bits, shared by every row; keys 4j .. 4j + 3 take
    rbits[15:0], bitrev16(rbits[15:0]), rbits[31:16], bitrev16(rbits[31:16]) as 16-bit noise); None (default): round
    to nearest even. stochastic_rounding: None follows rand_seed, "shared_value" requires it, "none" rounds to nearest.

    state_out / state_scale_out: optional float8_e4m3fn [..., 64, 128] / FP32 [..., 64] tensors on the state's device
    (e.g. a pool slot, `pool_state[slot]` / `pool_state_scale[slot]`) that receive the result; otherwise new tensors
    are returned. Returns (codes, scales). No host sync (graph capturable); a non-finite
    input gives unspecified codes and scale."""
    if not isinstance(state, torch.Tensor) or state.dtype not in _STATE_DTYPES or state.dim() < 2 \
            or tuple(state.shape[-2:]) != (DV, DK):
        raise ValueError(f"state must be an FP16 / BF16 / FP32 [..., {DV}, {DK}] tensor")
    if fp8_scale_fit not in FP8_SCALE_FITS:
        raise ValueError(f"fp8_scale_fit: one of {FP8_SCALE_FITS}")
    stochastic = check_rand_seed(stochastic_rounding_enabled(stochastic_rounding, rand_seed), rand_seed,
                                 "float8_e4m3fn")
    if stochastic and (not isinstance(rand_seed, torch.Tensor) or rand_seed.dtype != torch.int64
                       or tuple(rand_seed.shape) != (1,) or rand_seed.device != state.device):
        raise ValueError("rand_seed must be an int64 [1] tensor on the state's device")
    _check_out(state_out, tuple(state.shape), torch.float8_e4m3fn, state.device, "state_out")
    _check_out(state_scale_out, tuple(state.shape[:-1]), torch.float32, state.device, "state_scale_out")
    x = state.float()
    den = torch.clamp(x.abs().amax(dim=-1), min=E4M3_AMAX_FLOOR)
    full = torch.full_like(den, E4M3_MAX)
    r = full / den
    inv_r = den / full          # tensor / tensor: CUDA turns a division by a Python scalar into a reciprocal multiply
    y = x * r[..., None]
    if stochastic:
        codes = _e4m3_sr(y, _key_noise(rand_seed, DK))
    else:
        codes = torch.clamp(y, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    q = codes.double()
    y64 = y.double()
    sum_q2 = q.square().sum(-1)
    num = (y64 * q).sum(-1) if fp8_scale_fit == "lsq" else y64.square().sum(-1)
    nonzero = sum_q2 > 0
    ratio = torch.where(nonzero, num, 1.0) / torch.where(nonzero, sum_q2, 1.0)
    fit = ratio if fp8_scale_fit == "lsq" else ratio.sqrt()
    scale = (inv_r.double() * torch.where(nonzero, fit, 1.0)).float()
    if state_out is not None:
        state_out.copy_(codes)
        codes = state_out
    if state_scale_out is not None:
        state_scale_out.copy_(scale)
        scale = state_scale_out
    return codes, scale


def gdp_conv_replay_dequantize_state(
    state: torch.Tensor,
    state_scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The values of an FP8 checkpoint (E4M3 codes [..., 64, 128], FP32 scales [..., 64]: value = scale x code) as an
    FP16 / BF16 / FP32 state: scale x code rounded once to `dtype` (round to nearest even), e.g. the input of a prefill
    kernel that reads 16 / 32-bit states only, expanded per call so the pool keeps the FP8 format. FP16 overflows to
    inf where |scale x code| > 65504. out: an optional `dtype` [..., 64, 128] tensor on the codes' device that receives
    the values; otherwise a new tensor is returned. No host sync (graph capturable)."""
    if not isinstance(state, torch.Tensor) or state.dtype != torch.float8_e4m3fn or state.dim() < 2 \
            or tuple(state.shape[-2:]) != (DV, DK):
        raise ValueError(f"state must be a float8_e4m3fn [..., {DV}, {DK}] tensor (E4M3 codes)")
    if not isinstance(state_scale, torch.Tensor) or state_scale.dtype != torch.float32 \
            or tuple(state_scale.shape) != tuple(state.shape[:-1]) or state_scale.device != state.device:
        raise ValueError(f"state_scale must be an FP32 {tuple(state.shape[:-1])} tensor on the codes' device")
    if dtype not in _STATE_DTYPES:
        raise ValueError("dtype: torch.float16, torch.bfloat16 or torch.float32")
    _check_out(out, tuple(state.shape), dtype, state.device, "out")
    # exact in FP64 (an E4M3 value has 4 significant bits, the scale 24), then one rounding
    exact = state.double() * state_scale.double()[..., None]
    values = exact.to(dtype) if dtype == torch.float32 else _to_fp32_odd(exact).to(dtype)
    if out is None:
        return values
    out.copy_(values)
    return out
