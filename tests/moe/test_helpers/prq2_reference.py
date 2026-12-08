"""PRQ2 (W2, G128 signed) test oracle: synthetic weights and their NVFP4 expansion.

PRQ2 stores one uint16 seed per eight weights and one signed E4M3 scale byte per
128 weights along K. Kernels keep the seeds as K-contiguous int32 pairs
``[E, N, K/16]`` (low half = first eight values) and the scales as
``[E, N, K/128]`` bytes. Seed ``s`` decodes with one LCG step,
``word = (s * 1664525 + 1013904223) mod 2**32``; the word holds eight E2M1
values in memory order (low nibble first). A negative scale flips the sign bit of
each E2M1 value, and its magnitude applies to all 128 values of the group.

``expand_prq2_to_nvfp4`` builds the equivalent NVFP4 operands that the stock
SM100 kernels consume: packed E2M1 bytes ``[E, N, K/2]`` and SF16 E4M3 scales in
the six-dimensional MMA view ``(32, 4, N/128, 4, K/64, E)`` over canonical
storage ``(E, N/128, K/64, 32, 4, 4)``. The PRQ2 kernels
must give the same storage bits as the stock kernels on these operands.
"""

import torch

LCG_A = 1664525
LCG_C = 1013904223


def make_prq2_weights(experts, rows, k, *, generator, device, scale_span=(-12, 4)):
    """Random PRQ2 seed pairs and signed, finite, nonzero G128 scale bytes."""
    if rows % 128 or k % 128:
        raise ValueError("PRQ2 needs N and K divisible by 128")
    seeds = torch.randint(
        0, 1 << 16, (experts, rows, k // 8), generator=generator, dtype=torch.int64
    )
    pairs = (seeds[..., 0::2] | (seeds[..., 1::2] << 16)).to(torch.int64)
    pairs = torch.where(pairs >= 1 << 31, pairs - (1 << 32), pairs).to(torch.int32)
    exponent = torch.randint(
        scale_span[0], scale_span[1], (experts, rows, k // 128), generator=generator
    )
    magnitude = torch.ldexp(
        1 + torch.randint(0, 8, exponent.shape, generator=generator) / 8,
        exponent,
    )
    sign = torch.randint(0, 2, exponent.shape, generator=generator) * 2 - 1
    scales = (sign * magnitude).to(torch.float8_e4m3fn).view(torch.uint8)
    return pairs.to(device), scales.to(device)


def prq2_words(seed_pairs):
    """LCG words [E, N, K/8] (int64, unsigned 32-bit values) of int32 seed pairs."""
    pairs = seed_pairs.to(torch.int64) & 0xFFFFFFFF
    seeds = torch.stack((pairs & 0xFFFF, pairs >> 16), dim=-1).flatten(-2)
    return (seeds * LCG_A + LCG_C) & 0xFFFFFFFF


def expand_prq2_to_nvfp4(seed_pairs, scales):
    """Return (packed E2M1 bytes [E, N, K/2], SF16 MMA view) equal to PRQ2."""
    experts, rows, k16 = seed_pairs.shape
    k = 16 * k16
    raw = scales.view(torch.uint8).to(torch.int64)
    words = prq2_words(seed_pairs)
    sign = (raw >> 7).repeat_interleave(16, dim=-1)
    words = words ^ (sign * 0x88888888)
    payload = (words[..., None] >> (8 * torch.arange(4, device=words.device))) & 255
    payload = payload.to(torch.uint8).reshape(experts, rows, k // 2)
    magnitude = (raw & 0x7F).to(torch.uint8).repeat_interleave(8, dim=-1)
    # Storage order (expert, row//128, group//4, row%32, (row%128)//32, group%4),
    # returned as the 6D view (row%32, (row%128)//32, row//128, group%4, group//4, expert).
    sf = magnitude.reshape(experts, rows // 128, 4, 32, k // 64, 4)
    sf = sf.permute(0, 1, 4, 3, 2, 5).contiguous()
    return payload, sf.permute(3, 4, 1, 5, 2, 0)


# PRQ1 (1 bit, G128 scales, 1.06 bpw): one uint16 seed per 16 weights, stored as uint16
# ``[E, N, K/16]`` (K-contiguous), the same signed G128 scales ``[E, N, K/128]``.
# Seed ``s`` decodes with the lcg64 step
# ``word = (s * 16645251664525 + 10139042231013904223) mod 2**64``; the 64-bit word
# holds 16 E2M1 values, low nibble first. Kernels read two seeds as one int32
# (low half = first 16 values).
LCG64_MUL = 16645251664525
LCG64_ADD = 10139042231013904223
# PRQ1 "dual32" codebook (same storage): low word (1664525 s + 1013904223) mod 2**32,
# high word (1103515245 s + 12345) mod 2**32.
DUAL32_LO = (1664525, 1013904223)
DUAL32_HI = (1103515245, 12345)


def make_prq1_weights(experts, rows, k, *, generator, device, scale_span=(-12, 4)):
    """Random PRQ1 uint16 seeds [E, N, K/16] and signed G128 scale bytes."""
    if rows % 128 or k % 128:
        raise ValueError("PRQ1 needs N and K divisible by 128")
    seeds = torch.randint(
        0, 1 << 16, (experts, rows, k // 16), generator=generator, dtype=torch.int64
    )
    seeds = torch.where(seeds >= 1 << 15, seeds - (1 << 16), seeds).to(torch.int16)
    _, scales = make_prq2_weights(
        experts, rows, k, generator=generator, device="cpu", scale_span=scale_span
    )
    return seeds.view(torch.uint16).to(device), scales.to(device)


def prq1_words(seeds, codebook="lcg64"):
    """lcg64 (or dual32) words as 32-bit halves [E, N, K/8] (int64; low word first) of uint16 seeds."""
    s = seeds.view(torch.int16).to(torch.int64) & 0xFFFF
    mask = 0xFFFFFFFF
    if codebook == "dual32":
        lo = (DUAL32_LO[0] * s + DUAL32_LO[1]) & mask  # < 2**63, exact
        hi = (DUAL32_HI[0] * s + DUAL32_HI[1]) & mask
        return torch.stack((lo, hi), dim=-1).flatten(-2)
    if codebook != "lcg64":
        raise ValueError(f"Unsupported PRQ1 codebook {codebook!r}")
    low = (LCG64_MUL & mask) * s + (LCG64_ADD & mask)  # < 2**49, exact
    lo = low & mask
    hi = ((LCG64_MUL >> 32) * s + (LCG64_ADD >> 32) + (low >> 32)) & mask
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _words_to_nvfp4(words, scales):
    experts, rows, k8 = words.shape
    k = 8 * k8
    raw = scales.view(torch.uint8).to(torch.int64)
    sign = (raw >> 7).repeat_interleave(16, dim=-1)
    words = words ^ (sign * 0x88888888)
    payload = (words[..., None] >> (8 * torch.arange(4, device=words.device))) & 255
    payload = payload.to(torch.uint8).reshape(experts, rows, k // 2)
    magnitude = (raw & 0x7F).to(torch.uint8).repeat_interleave(8, dim=-1)
    sf = magnitude.reshape(experts, rows // 128, 4, 32, k // 64, 4)
    sf = sf.permute(0, 1, 4, 3, 2, 5).contiguous()
    return payload, sf.permute(3, 4, 1, 5, 2, 0)


def expand_prq1_to_nvfp4(seeds, scales, codebook="lcg64"):
    """Return (packed E2M1 bytes [E, N, K/2], SF16 MMA view) equal to PRQ1."""
    return _words_to_nvfp4(prq1_words(seeds, codebook), scales)
