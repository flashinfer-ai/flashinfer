# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Independent Torch fixtures for canonical grouped NVFP4 FC2 tests."""

import torch
import torch.nn.functional as F

from .cake_stepfun_moe_reference import e2m1_pack as pack_e2m1_codes
from .cake_stepfun_moe_reference import e2m1_values as dequant_e2m1_codes
from .cake_stepfun_moe_reference import swizzle_sf_128x4


def ceil_div(a, b):
    return (a + b - 1) // b


def compute_padded_offset(offset, expert, alignment):
    return (offset + expert * (alignment - 1)) // alignment * alignment


def pack_nvfp4_sf_128x4(sf):
    rows, columns = sf.shape
    padded_rows, padded_columns = ceil_div(rows, 128) * 128, ceil_div(columns, 4) * 4
    padded = F.pad(sf, (0, padded_columns - columns, 0, padded_rows - rows))
    return swizzle_sf_128x4(padded).view(padded_rows, padded_columns)


def calc_diff(actual, expected):
    actual, expected = actual.double(), expected.double()
    denominator = (actual * actual + expected * expected).sum().item()
    return (
        0.0
        if denominator == 0
        else 1.0 - 2.0 * (actual * expected).sum().item() / denominator
    )


def make_e2m1_test_codes(rows, k, seed):
    row = torch.arange(rows, device="cuda", dtype=torch.int64)[:, None]
    col = torch.arange(k, device="cuda", dtype=torch.int64)[None, :]
    magnitude = (
        row * 5
        + col * 3
        + (row >> 5) * 2
        + (row >> 7)
        + (col >> 2) * 3
        + (col >> 7) * 5
        + seed
    ) & 7
    sign = (
        (row + col + (row >> 5) + (row >> 7) + (col >> 2) + (col >> 7) + seed) & 1
    ) << 3
    return (magnitude | sign).to(torch.uint8)


def make_e4m3_test_scale_codes(rows, cols, seed):
    row = torch.arange(rows, device="cuda", dtype=torch.int64)[:, None]
    col = torch.arange(cols, device="cuda", dtype=torch.int64)[None, :]
    choices = (
        torch.tensor(
            [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0],
            device="cuda",
            dtype=torch.float32,
        )
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    index = (
        row * 5
        + col * 3
        + (row >> 5) * 2
        + (row >> 7)
        + (col >> 2) * 3
        + (col >> 7) * 5
        + seed
    ) % 7
    return choices[index]


def _build(counts, n, k, seed=0):
    e, m, sf_cols = len(counts), sum(counts), ceil_div(k, 16)
    offsets = torch.tensor(
        [0, *torch.tensor(counts).cumsum(0).tolist()],
        dtype=torch.int32,
        device="cuda",
    )
    a_codes = make_e2m1_test_codes(m, k, seed + 1)
    a_scale_codes = make_e4m3_test_scale_codes(m, sf_cols, seed + 2)
    a_q = pack_e2m1_codes(a_codes)
    padded_scale_codes = torch.zeros(
        compute_padded_offset(m, e, 128),
        sf_cols,
        dtype=torch.uint8,
        device="cuda",
    )
    bounds = offsets.tolist()
    for expert, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False)):
        scale_start = compute_padded_offset(start, expert, 128)
        padded_scale_codes[scale_start : scale_start + end - start] = a_scale_codes[
            start:end
        ]
    a_scale = pack_nvfp4_sf_128x4(padded_scale_codes)
    b_codes = torch.stack(
        [make_e2m1_test_codes(n, k, seed + 3 + expert) for expert in range(e)]
    )
    b_scale_codes = torch.stack(
        [
            make_e4m3_test_scale_codes(n, sf_cols, seed + 11 + expert)
            for expert in range(e)
        ]
    )
    b_q = torch.stack([pack_e2m1_codes(codes) for codes in b_codes])
    b_scale = (
        torch.stack([pack_nvfp4_sf_128x4(codes) for codes in b_scale_codes])
        .view(e, ceil_div(n, 128), ceil_div(sf_cols, 4), 32, 16)
        .view(torch.float8_e4m3fn)
    )
    weight_global_scale = (
        torch.arange(1, e + 1, dtype=torch.float32, device="cuda") * 0.125
    )
    input_global_scale = torch.tensor([4.0], dtype=torch.float32, device="cuda")
    a = (
        dequant_e2m1_codes(a_codes).reshape(m, sf_cols, 16)
        * a_scale_codes.view(torch.float8_e4m3fn).float()[:, :, None]
    ).reshape(m, k)
    b = (
        dequant_e2m1_codes(b_codes).reshape(e, n, sf_cols, 16)
        * b_scale_codes.view(torch.float8_e4m3fn).float()[:, :, :, None]
    ).reshape(e, n, k)
    down = torch.zeros(m, n, dtype=torch.float32, device="cuda")
    for expert, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False)):
        if start < end:
            down[start:end] = a[start:end] @ b[expert].t()
    return (
        (a_q, a_scale, b_q, b_scale, offsets, weight_global_scale, input_global_scale),
        down,
        b,
    )


def _reference(
    down,
    src_token,
    pair_scales,
    weight_global_scale,
    input_global_scale,
    num_tokens,
    initial=None,
    *,
    offsets,
):
    alpha = (weight_global_scale / input_global_scale).repeat_interleave(
        offsets.diff().long(), output_size=int(down.shape[0])
    )[:, None]
    n = int(down.shape[1])
    out = (
        torch.zeros(num_tokens, n, dtype=torch.bfloat16, device="cuda")
        if initial is None
        else initial.clone()
    )
    contribution = (
        (down * alpha.float()).to(torch.bfloat16).float() * pair_scales[:, None]
    ).to(torch.bfloat16)
    for pair in range(int(down.shape[0])):
        token = int(src_token[pair])
        out[token] = (out[token].float() + contribution[pair].float()).to(
            torch.bfloat16
        )
    return out


def _logical_sf(sf, offsets, n):
    cols = n // 16
    out = torch.empty(offsets[-1].item(), cols, dtype=torch.uint8, device=sf.device)
    flat = sf.view(-1)
    bounds = offsets.tolist()
    col = torch.arange(cols, device=sf.device, dtype=torch.int64)[None, :]
    for expert, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False)):
        row_base = compute_padded_offset(start, expert, 128)
        row = (
            row_base + torch.arange(end - start, device=sf.device, dtype=torch.int64)
        )[:, None]
        index = (
            ((row >> 7) * (sf.shape[1] >> 2) + (col >> 2)) * 512
            + (row & 31) * 16
            + ((row & 127) >> 5) * 4
            + (col & 3)
        )
        out[start:end] = flat[index]
    return out


def _dequant(q, sf_logical, global_scale):
    codes = torch.stack((q & 0x0F, q >> 4), dim=2).reshape(q.shape[0], -1)
    values = dequant_e2m1_codes(codes).reshape(q.shape[0], -1, 16)
    scales = sf_logical.view(torch.float8_e4m3fn).float()[:, :, None]
    return (values * scales / global_scale).reshape(q.shape[0], -1)
