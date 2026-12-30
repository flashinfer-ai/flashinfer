# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 classes' host references (torch only, no kernel import): the ``mxfp4`` weight decode the class is defined
by (:mod:`.spec_w4a16`) and the two layouts of the UE8M0 scales (row-major as checkpoints store them, k-tile-major as the
W4A16 swapped body reads them)."""

from __future__ import annotations

import torch

from .spec_w4a16 import MX_BLOCK

__all__ = ["decode_mxfp4", "scales_ktile_major", "scales_row_major"]

_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _scale_bits(sf: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes -> the bf16 powers of two ``2^(s - 127)`` (``0x00`` -> the subnormal ``2^-127``, ``0xFF`` -> NaN)."""
    s = sf.to(torch.int32)
    bits = torch.where(
        s == 0,
        torch.full_like(s, 0x40),
        torch.where(s == 255, torch.full_like(s, 0x7FC0), s << 7),
    )
    return bits.to(torch.int16).view(torch.bfloat16)


def decode_mxfp4(w4: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """The class's weight decode (the reference): ``w4 [..., K / 2]`` uint8 packed e2m1 (low nibble first), ``sf [..., K /
        32]`` uint8 UE8M0 -> ``[..., K]`` bf16, ``bf16(e2m1) * 2^(s - 127)`` rounded once (exact for ``s <= 252``; the
    largest codes at 253 / 254 round to +-inf; 255 is NaN). Chunked over the leading rows."""
    if w4.dtype != torch.uint8 or sf.dtype != torch.uint8:
        raise TypeError("decode_mxfp4 takes uint8 packed codes and uint8 UE8M0 scales")
    KB = w4.shape[-1]
    K = 2 * KB
    if sf.shape[-1] * MX_BLOCK != K or sf.shape[:-1] != w4.shape[:-1]:
        raise ValueError(
            f"scales {tuple(sf.shape)} do not match codes {tuple(w4.shape)}"
        )
    lut = torch.tensor(_E2M1, dtype=torch.bfloat16, device=w4.device)
    w2 = w4.reshape(-1, KB)
    s2 = sf.reshape(-1, sf.shape[-1])
    out = torch.empty(w2.shape[0], K, dtype=torch.bfloat16, device=w4.device)
    step = max(1, (1 << 24) // max(K, 1))
    for r0 in range(0, w2.shape[0], step):
        b = w2[r0 : r0 + step]
        codes = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(b.shape[0], K)
        vals = lut[codes.long()]
        scale = _scale_bits(s2[r0 : r0 + step]).repeat_interleave(MX_BLOCK, dim=-1)
        out[r0 : r0 + step] = vals * scale  # an exact product, rounded to itself
    return out.reshape(*w4.shape[:-1], K)


def scales_ktile_major(sf: torch.Tensor) -> torch.Tensor:
    """The decoding swapped body's scale layout: ``sf [E, N, K / 32]`` uint8 -> ``[E, K / 128, N]`` int32, word ``(e, t,
    n)`` = row ``n``'s four scale bytes of the k-tile ``t`` (little-endian: byte ``j`` the block ``4 t + j``), so one TMA box
    of 128 rows x one k-tile is 512 contiguous bytes. A copy of the scales (1/16 of the codes' bytes), no arithmetic: always
    a fresh tensor, also at one k-tile (``K = 128``), where the permutation keeps ``sf``'s layout and ``contiguous()`` would
    return ``sf`` itself, so the int32 view never meets an odd storage offset and the kernel's operand is allocator-aligned."""
    E, N, KS = sf.shape
    return (
        sf.view(E, N, KS // 4, 4)
        .permute(0, 2, 1, 3)
        .clone(memory_format=torch.contiguous_format)
        .view(torch.int32)
        .view(E, KS // 4, N)
    )


def scales_row_major(st: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`scales_ktile_major`: ``[E, K / 128, N]`` int32 -> ``sf [E, N, K / 32]`` uint8 (a copy, no
    arithmetic: always a fresh tensor, also at one k-tile, where the permutation keeps ``st``'s layout and ``reshape``
    would return a view of it)."""
    E, KT, N = st.shape
    return (
        st.contiguous()
        .view(torch.uint8)
        .view(E, KT, N, 4)
        .permute(0, 2, 1, 3)
        .clone(memory_format=torch.contiguous_format)
        .view(E, N, 4 * KT)
    )
