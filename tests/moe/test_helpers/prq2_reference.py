"""PRQ1/PRQ2/PRQ3 test oracle: synthetic weights and their NVFP4 expansion.

A PRQ weight row stores uint8 seed bytes (one bitstream, low bits first) and one
signed E4M3 scale byte per group of G weights along K (G = 128, 32 or 16):

- PRQ2: ``[E, N, K/4]``, one 16-bit seed per 8 weights. Seed ``s`` gives the
  LCG word ``(s * 1664525 + 1013904223) mod 2**32``: eight E2M1 values.
- PRQ1: ``[E, N, K/8]``, one 16-bit seed per 16 weights. Seed ``s`` gives 64
  bits: "dual32" (default) low word ``1664525 s + 1013904223``, high word
  ``1103515245 s + 12345`` (each mod 2**32), or "lcg64"
  ``s * 16645251664525 + 10139042231013904223`` (mod 2**64).
- PRQ3: ``[E, N, 3K/8]``, one 12-bit seed per 4 weights. Two seeds form one
  24-bit container ``even | odd << 12`` (three bytes); each seed gives the low
  16 bits of the PRQ2 LCG word (four E2M1 values).

E2M1 values are in memory order (low nibble first). A negative scale flips the
sign bit of each E2M1 value of its group; the magnitude is the E4M3 scale.

``expand_prq_to_nvfp4`` builds the equivalent NVFP4 operands that the stock
SM100 kernels consume: packed E2M1 bytes ``[E, N, K/2]`` and SF16 E4M3 scales in
the six-dimensional MMA view ``(32, 4, N/128, 4, K/64, E)`` over canonical
storage ``(E, N/128, K/64, 32, 4, 4)``.
"""

import torch

LCG_A = 1664525
LCG_C = 1013904223
LCG64_MUL = 16645251664525
LCG64_ADD = 10139042231013904223
DUAL32_LO = (LCG_A, LCG_C)
DUAL32_HI = (1103515245, 12345)
# Seed bytes per 32 weights.
SEED_BYTES_PER_32 = {"prq1": 4, "prq2": 8, "prq3": 12}


def make_prq_weights(
    fmt, experts, rows, k, *, generator, device, group=128, scale_span=(-12, 4)
):
    """Random uint8 seed bytes and signed, finite, nonzero group scale bytes."""
    if rows % 128 or k % 128:
        raise ValueError("PRQ needs N and K divisible by 128")
    seeds = torch.randint(
        0,
        256,
        (experts, rows, k * SEED_BYTES_PER_32[fmt] // 32),
        generator=generator,
        dtype=torch.int64,
    ).to(torch.uint8)
    exponent = torch.randint(
        scale_span[0], scale_span[1], (experts, rows, k // group), generator=generator
    )
    magnitude = torch.ldexp(
        1 + torch.randint(0, 8, exponent.shape, generator=generator) / 8,
        exponent,
    )
    sign = torch.randint(0, 2, exponent.shape, generator=generator) * 2 - 1
    scales = (sign * magnitude).to(torch.float8_e4m3fn).view(torch.uint8)
    return seeds.to(device), scales.to(device)


def make_prq2_weights(experts, rows, k, *, generator, device, **kwargs):
    return make_prq_weights(
        "prq2", experts, rows, k, generator=generator, device=device, **kwargs
    )


def make_prq1_weights(experts, rows, k, *, generator, device, **kwargs):
    return make_prq_weights(
        "prq1", experts, rows, k, generator=generator, device=device, **kwargs
    )


def _bytes(seeds):
    return seeds.contiguous().view(torch.uint8).to(torch.int64)


def prq_words(fmt, seeds, codebook="dual32"):
    """E2M1 words [E, N, K/8] (int64 holding uint32, eight values each)."""
    b = _bytes(seeds)
    mask = 0xFFFFFFFF
    if fmt == "prq3":
        b = b.reshape(*b.shape[:-1], -1, 3)
        c = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        lo = ((c & 4095) * LCG_A + LCG_C) & 0xFFFF
        hi = (((c >> 12) * LCG_A + LCG_C) & 0xFFFF) << 16
        return lo | hi
    s = b[..., 0::2] | (b[..., 1::2] << 8)
    if fmt == "prq2":
        return (s * LCG_A + LCG_C) & mask
    if codebook == "dual32":
        lo = (DUAL32_LO[0] * s + DUAL32_LO[1]) & mask  # < 2**63, exact
        hi = (DUAL32_HI[0] * s + DUAL32_HI[1]) & mask
    elif codebook == "lcg64":
        low = (LCG64_MUL & mask) * s + (LCG64_ADD & mask)  # < 2**49, exact
        lo = low & mask
        hi = ((LCG64_MUL >> 32) * s + (LCG64_ADD >> 32) + (low >> 32)) & mask
    else:
        raise ValueError(f"Unsupported PRQ1 codebook {codebook!r}")
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def prq2_words(seeds):
    return prq_words("prq2", seeds)


def prq1_words(seeds, codebook="dual32"):
    return prq_words("prq1", seeds, codebook)


def _words_to_nvfp4(words, scales):
    experts, rows, k8 = words.shape
    k = 8 * k8
    group = k // scales.shape[-1]
    raw = scales.view(torch.uint8).to(torch.int64)
    sign = (raw >> 7).repeat_interleave(group // 8, dim=-1)
    words = words ^ (sign * 0x88888888)
    payload = (words[..., None] >> (8 * torch.arange(4, device=words.device))) & 255
    payload = payload.to(torch.uint8).reshape(experts, rows, k // 2)
    magnitude = (raw & 0x7F).to(torch.uint8).repeat_interleave(group // 16, dim=-1)
    # Storage order (expert, row//128, group//4, row%32, (row%128)//32, group%4),
    # returned as the 6D view (row%32, (row%128)//32, row//128, group%4, group//4, expert).
    sf = magnitude.reshape(experts, rows // 128, 4, 32, k // 64, 4)
    sf = sf.permute(0, 1, 4, 3, 2, 5).contiguous()
    return payload, sf.permute(3, 4, 1, 5, 2, 0)


def expand_prq_to_nvfp4(fmt, seeds, scales, codebook="dual32"):
    """Return (packed E2M1 bytes [E, N, K/2], SF16 MMA view) equal to the PRQ weights."""
    return _words_to_nvfp4(prq_words(fmt, seeds, codebook), scales)


def expand_prq2_to_nvfp4(seeds, scales):
    return expand_prq_to_nvfp4("prq2", seeds, scales)


def expand_prq1_to_nvfp4(seeds, scales, codebook="dual32"):
    return expand_prq_to_nvfp4("prq1", seeds, scales, codebook)
