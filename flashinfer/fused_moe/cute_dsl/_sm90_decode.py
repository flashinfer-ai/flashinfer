"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Deterministic small-batch BF16 expert GEMMs for Hopper.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sm90_m16_gemm(
    A,
    W,
    Out,
    Expert,
    Limit,
    Slots,
    Count,
    nslots,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    GATED: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // (N // BN)
    # moe_sort leaves the rest of the metadata allocation uninitialized.
    if tile >= tl.load(Count):
        return
    expert = tl.load(Expert + tile)
    pos = tile * 16 + tl.arange(0, 16)
    live = pos < tl.load(Limit + tile)
    slot = tl.load(Slots + pos, live, other=0)
    live = live & (slot >= 0) & (slot < nslots)
    col = pid % (N // BN) * BN + tl.arange(0, BN)
    if GATED:
        row = slot // 8
        # Groups of 32 up columns followed by their corresponding gates.
        wcol = col // 32 * 64 + col % 32
        base = expert * (2 * N * K)
    else:
        row = slot
        wcol = col
        base = expert * (N * K)

    acc = tl.full((16, BN), 0.0, tl.float32)
    if GATED:
        gate = tl.full((16, BN), 0.0, tl.float32)
    for start in range(0, K, 128):
        k = start + tl.arange(0, 128)
        a = tl.load(A + row[:, None] * K + k[None, :], live[:, None], other=0.0)
        ptr = W + base + wcol[None, :] * K + k[:, None]
        acc = tl.dot(a, tl.load(ptr), acc)
        if GATED:
            gate = tl.dot(a, tl.load(ptr + 32 * K), gate)
    if GATED:
        # Match the SM90 SwiGLU epilogue's approximate reciprocal.
        sigmoid = tl.inline_asm_elementwise(
            "rcp.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[1.0 + tl.exp(-gate)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        acc = (gate * sigmoid) * acc
    tl.store(Out + slot[:, None] * N + col[None, :], acc, live[:, None])


def run_m16(x, ids, scales, w1, w2, out, *, tile_n):
    from .moe_utils import moe_sort, moe_unpermute

    tokens, hidden = x.shape
    experts, _, inter = w2.shape
    # Ordinary stream ordering across the Triton launches. Both GEMMs
    # write expanded slots, so no padded intermediate needs to survive.
    with torch.cuda.device(x.device):
        expert, limit, inverse, slots, _, count = moe_sort(
            ids, scales, experts, 8, tile_tokens_dim=16, enable_pdl=False
        )
        mid = x.new_empty((tokens * 8, inter))
        expanded = x.new_empty((tokens * 8, hidden))
        for first, a, w, y, n, k, bn in (
            (True, x, w1, mid, inter, hidden, tile_n),
            (False, mid, w2, expanded, hidden, inter, 128),
        ):
            _sm90_m16_gemm[(expert.numel() * (n // bn),)](
                a,
                w,
                y,
                expert,
                limit,
                slots,
                count,
                tokens * 8,
                n,
                k,
                bn,
                first,
                num_warps=4,
                num_stages=3,
            )
        # The inverse map masks rows not written by a local expert.
        moe_unpermute(
            expanded,
            out,
            inverse,
            scales,
            tokens,
            8,
            enable_pdl=False,
            input_is_expanded=True,
        )
    return out
