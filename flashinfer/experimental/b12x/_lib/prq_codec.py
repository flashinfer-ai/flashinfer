"""PRQ seed codecs (P1, P2, P3): parameters and CPU reference decode.

A PRQ weight row stores one seed per ``values_per_seed`` weights and one
signed E4M3 scale per group of G weights. A seed expands through an LCG into
packed E2M1 nibbles (LSB first); the scale sign flips every nibble sign.

- P2 (PRQ2, vs8_sb16): uint16 seed -> 32-bit LCG word = 8 nibbles.
- P3 (vs4_sb12): 12-bit seed -> low 16 bits of the same 32-bit LCG = 4 nibbles.
  Two seeds form one 24-bit container ``even | odd << 12``; four containers
  fill 3 int32 words (little-endian byte stream).
- P1 (vs16_sb16): uint16 seed -> 16 nibbles through one of three seed
  codebooks (P1_CODEBOOKS), chosen per weight tensor: "dual32" (default,
  P1_DUAL32: two 32-bit LCG words), "lcg64" (one
  64-bit LCG, P1) or "knuth64" (Knuth MMIX LCG,
  P1_KNUTH64). The test override B12X_PRQ1_PRNG changes only the default
  codebook of weights packed without an explicit one (p1_default_codebook).

This module has no CUDA or CuTe dependency. The kernel expanders in
``intrinsics.py`` (``prq2_fp4_word``, ``prq1_fp4_words``, ``prq3_fp4_word``)
use the same 32-bit operations as ``expand_words`` below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

PRQ_GROUP_SIZES = (16, 32, 64, 128, 256)
M32 = 0xFFFFFFFF
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # fmt: skip


@dataclass(frozen=True)
class PrqCodec:
    """Seed format: ``values_per_seed`` weights per ``seed_bits``-bit seed."""

    name: str
    values_per_seed: int
    seed_bits: int
    lcg_mul: int
    lcg_add: int
    lcg_bits: int  # 32 or 64; the word modulus
    # dual32 (P1 variant): the high word comes from a second 32-bit LCG.
    hi_mul: int | None = None
    hi_add: int | None = None

    def bits_per_weight(self, group_size: int) -> float:
        """Stored bits per weight: seed bits plus one E4M3 scale byte per group."""
        return self.seed_bits / self.values_per_seed + 8 / group_size

    def seed_bytes(self, k: int) -> int:
        """Seed bytes of one row of K weights (P2 K/4, P1 K/8, P3 3K/8).

        Every kernel byte count (smem tiles, TMA boxes, mbarrier expect-tx,
        row strides) must use this, not an integer "weights per byte" factor:
        P3 has 8/3 weights per byte.
        """
        bits = k * self.seed_bits
        if bits % (8 * self.values_per_seed):
            raise ValueError(
                f"PRQ {self.name}: K {k} is not a whole number of seed bytes"
            )
        return bits // (8 * self.values_per_seed)

    def seed_shape(self, n: int, k: int) -> tuple[tuple[int, int], torch.dtype]:
        """Storage shape and dtype of one [N,K] seed plane."""
        # P1/P2: whole uint16 seeds; P3: whole int32 containers (8 seeds, 32 weights).
        unit = self.values_per_seed if self.seed_bits == 16 else 32
        if k % unit:
            raise ValueError(f"PRQ {self.name} needs K divisible by {unit}")
        if self.seed_bits == 16:
            return (n, k // self.values_per_seed), torch.uint16
        return (n, 3 * k // 32), torch.int32  # P3: 8 seeds (32 weights) in 3 int32


P2 = PrqCodec("p2", 8, 16, 1664525, 1013904223, 32)
P3 = PrqCodec("p3", 4, 12, 1664525, 1013904223, 32)
P1 = PrqCodec("p1", 16, 16, 16645251664525, 10139042231013904223, 64)
# P1 with the dual32 expander: low word 1664525*s + 1013904223, high word 1103515245*s + 12345.
P1_DUAL32 = PrqCodec("p1_dual32", 16, 16, 1664525, 1013904223, 32, 1103515245, 12345)
# P1 with the Knuth MMIX 64-bit LCG (ModelOpt AutoQuant checkpoints).
P1_KNUTH64 = PrqCodec(
    "p1_knuth64", 16, 16, 6364136223846793005, 1442695040888963407, 64
)
PRQ_CODECS = {codec.name: codec for codec in (P1, P2, P3)}
# P1 seed codebooks by name (b12x dense codec suffix, MoE PackedSource.p1_codebook).
P1_CODEBOOKS = {"dual32": P1_DUAL32, "lcg64": P1, "knuth64": P1_KNUTH64}


def p1_codec(codebook: str) -> PrqCodec:
    """The P1 codec of a seed codebook name ("dual32", "lcg64" or "knuth64")."""
    if codebook not in P1_CODEBOOKS:
        raise ValueError(
            f"P1 codebook must be dual32, lcg64 or knuth64, got {codebook!r}"
        )
    return P1_CODEBOOKS[codebook]


def p1_default_codebook() -> str:
    """Codebook of P1 weights packed without one: dual32, or the test override
    B12X_PRQ1_PRNG (read at each call)."""
    codebook = os.environ.get("B12X_PRQ1_PRNG", "dual32")
    p1_codec(codebook)
    return codebook


def p1_active() -> PrqCodec:
    """The P1 codec of p1_default_codebook() (tests build references with it)."""
    return p1_codec(p1_default_codebook())


# MoE row formats encode the P1 codebook and scale group. The mixed
# r128_w2g64 layout keeps FC1 at G128 and FC2 at G64.
_P1_ROW_PREFIXES = {
    book: "prq1" if book == "dual32" else f"prq1_{book}" for book in P1_CODEBOOKS
}
_ROW_GROUPS = {**{f"r{g}": g for g in PRQ_GROUP_SIZES}, "r128_w2g64": 128}
P1_ROWS_SCALE_FORMATS = {
    f"{prefix}_{tail}": (book, f"prq1_{tail}")
    for book, prefix in _P1_ROW_PREFIXES.items()
    for tail in _ROW_GROUPS
}
PRQ_ROWS_GROUPS = {
    f"{prefix}_{tail}": group
    for prefix in (*_P1_ROW_PREFIXES.values(), "prq2", "prq3")
    for tail, group in _ROW_GROUPS.items()
}


def p1_rows_scale_format(codebook: str, w2g64: bool, group_size: int = 128) -> str:
    """MoE scale format for a P1 codebook, group, and optional G64 FC2."""
    p1_codec(codebook)
    if group_size not in PRQ_GROUP_SIZES or (w2g64 and group_size != 128):
        raise ValueError(f"no P1 row scale format for G{group_size}, w2g64={w2g64}")
    tail = f"r{group_size}" + ("_w2g64" if w2g64 else "")
    return f"{_P1_ROW_PREFIXES[codebook]}_{tail}"


def split_p1_rows_scale_format(scale_format: str | None) -> tuple[str, str | None]:
    """(codebook, dual32 format) of a P1 row format; ("dual32", format) otherwise."""
    return P1_ROWS_SCALE_FORMATS.get(scale_format, ("dual32", scale_format))


def seed_bytes_error(name: str, layout: str, seeds) -> str | None:
    """The error text for seeds that are not uint8 seed bytes, else None."""
    if isinstance(seeds, torch.Tensor) and seeds.dtype == torch.uint8:
        return None
    got = seeds.dtype if isinstance(seeds, torch.Tensor) else type(seeds).__name__
    return (
        f"{name} seeds must be uint8 seed bytes {layout}, got {got}; uint16 or "
        "int32 seed words are little-endian, so pass seeds.view(torch.uint8)"
    )


def seed_words(seeds: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``seeds.view(dtype)``, through one dense copy only when the bytes are not
    contiguous or not aligned for the word view (address, storage offset and
    the outer strides, which a size-1 dimension may leave unaligned)."""
    ratio = dtype.itemsize // seeds.element_size()
    if (
        not seeds.is_contiguous()
        or seeds.data_ptr() % dtype.itemsize
        or seeds.storage_offset() % ratio
        or any(stride % ratio for stride in seeds.stride()[:-1])
    ):
        seeds = seeds.clone(memory_format=torch.contiguous_format)
    return seeds.view(dtype)


def weight_scale_2_error(name: str, value, counts: tuple[int, ...]) -> str | None:
    """The error text for a weight_scale_2 that is not float32 [n], n in counts."""
    if (
        isinstance(value, torch.Tensor)
        and value.dtype == torch.float32
        and value.ndim <= 1
        and value.numel() in counts
    ):
        return None
    got = (
        f"{value.dtype}{list(value.shape)}"
        if isinstance(value, torch.Tensor)
        else type(value).__name__
    )
    sizes = " or ".join(f"[{n}]" for n in counts)
    return f"{name} weight_scale_2 must be a float32 tensor {sizes}, got {got}"


def pack_p3_seeds(seeds: torch.Tensor) -> torch.Tensor:
    """Pack 12-bit seeds [..., K/4] into int32 [..., 3K/32] (reference layout)."""
    if seeds.shape[-1] % 8:
        raise ValueError("P3 packing needs a multiple of 8 seeds per row")
    if seeds.dtype == torch.bool or seeds.is_floating_point() or seeds.is_complex():
        raise ValueError("P3 seeds must be an integer tensor")
    s = seeds.to(torch.int64)
    if bool(((s < 0) | (s >= 4096)).any()):
        raise ValueError("P3 seeds must be in [0, 4096)")
    c = s[..., 0::2] | (s[..., 1::2] << 12)
    stream = torch.stack(((c & 255), (c >> 8) & 255, (c >> 16) & 255), -1)
    width = seeds.shape[-1] * 3 // 2  # bytes per row
    stream = stream.to(torch.uint8).reshape(*seeds.shape[:-1], width).contiguous()
    return stream.view(torch.int32)


def unpack_p3_seeds(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_p3_seeds``: int32 [..., 3K/32] or uint8 [..., 3K/8]
    -> int64 seeds [..., K/4]."""
    if packed.dtype not in (torch.int32, torch.uint8):
        raise ValueError(f"P3 packed seeds must be int32 or uint8, got {packed.dtype}")
    width = packed.shape[-1] * packed.element_size()  # bytes per row
    if width % 3:
        raise ValueError("P3 packed seeds need a multiple of 3 bytes per row")
    b = packed.contiguous().view(torch.uint8).to(torch.int64)
    b = b.reshape(*packed.shape[:-1], width // 3, 3)
    c = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    return torch.stack((c & 4095, c >> 12), -1).flatten(-2)


def _seed_values(codec: PrqCodec, seeds: torch.Tensor) -> torch.Tensor:
    if codec is P3 and seeds.dtype in (torch.int32, torch.uint8):
        return unpack_p3_seeds(seeds)
    if seeds.dtype == torch.uint8:  # seed bytes: little-endian uint16 seeds
        seeds = seed_words(seeds, torch.uint16)
    return seeds.to(torch.int32).to(torch.int64) & ((1 << codec.seed_bits) - 1)


def expand_words(codec: PrqCodec, seeds: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 words [..., K/8] (int64 holding uint32), with kernel 32-bit math.

    P2: one IMAD per seed. P3: two IMADs per seed pair, then PRMT 0x5410 (low
    halves). P1: ``mad.wide.u32`` (mul_lo * s + ADD, mod 2^64) and ``mad.lo.u32``
    (mul_hi * s + high half) per seed give the low and the high word.
    """
    s = _seed_values(codec, seeds)
    if codec.hi_mul is not None:
        lo = (codec.lcg_mul * s + codec.lcg_add) & M32
        hi = (codec.hi_mul * s + codec.hi_add) & M32
        return torch.stack((lo, hi), -1).flatten(-2)
    if codec.lcg_bits == 32:
        word = (codec.lcg_mul * s + codec.lcg_add) & M32
        if codec.values_per_seed == 8:
            return word
        return (word[..., 0::2] & 0xFFFF) | ((word[..., 1::2] & 0xFFFF) << 16)
    mul_lo, mul_hi = codec.lcg_mul & M32, codec.lcg_mul >> 32
    # mul_lo * s < 2^48, so the wide product is exact; only ADD wraps mod 2^64
    # (ADD as a signed int64 keeps the low 64 bits).
    add = codec.lcg_add - (1 << 64) if codec.lcg_add >> 63 else codec.lcg_add
    wide = mul_lo * s + torch.tensor(add, dtype=torch.int64)
    lo = wide & M32
    hi = (((wide >> 32) & M32) + mul_hi * s) & M32
    return torch.stack((lo, hi), -1).flatten(-2)


def decode_codes(codec: PrqCodec, seeds: torch.Tensor) -> torch.Tensor:
    """E2M1 codes [..., K] from the full-width LCG (independent of expand_words)."""
    s = _seed_values(codec, seeds)
    flat = [int(x) for x in s.flatten().tolist()]
    width = 1 << codec.lcg_bits
    if codec.hi_mul is not None:
        words = [
            ((codec.lcg_mul * x + codec.lcg_add) % width)
            | (((codec.hi_mul * x + codec.hi_add) % width) << 32)
            for x in flat
        ]
    else:
        words = [(codec.lcg_mul * x + codec.lcg_add) % width for x in flat]
    nibbles = [(w >> (4 * i)) & 15 for w in words for i in range(codec.values_per_seed)]
    return torch.tensor(nibbles, dtype=torch.int64).reshape(*s.shape[:-1], -1)


def decode(
    codec: PrqCodec, seeds: torch.Tensor, scales: torch.Tensor, group_size: int
) -> torch.Tensor:
    """Reference float32 weights [..., K] = E2M1(seed) * signed E4M3 scale.

    ``scales`` holds ceil(K / G) groups; a partial last group covers a K tail.
    """
    if group_size not in PRQ_GROUP_SIZES:
        raise ValueError(f"PRQ scale group must be one of {PRQ_GROUP_SIZES}")
    values = torch.tensor(E2M1_VALUES)[decode_codes(codec, seeds)]
    k = values.shape[-1]
    if scales.shape[-1] != (k + group_size - 1) // group_size:
        raise ValueError(
            f"PRQ scales must hold ceil(K/G) = {-(-k // group_size)} groups per row"
        )
    expanded = scales.float().repeat_interleave(group_size, dim=-1)
    return values * expanded[..., : values.shape[-1]]


# W2-s (scale-only W2): the A4 prefill operand of a PRQ weight keeps its codes
# and replaces each K16 block-scale byte |g| by T_G[|g|], the NVFP4 block scale
# that ModelOpt (dynamic block 16, E4M3 scales, static range A_w) gives a block
# whose largest code is +-6. G is the per-expert-projection global; the A4
# epilogue multiplies by G. The kernels build T_G with the same FP32 steps
# (div.rn, min.f32, cvt.rn.satfinite.e4m3).
W2S_RANGE_DIVISOR = 6.0 * 448.0  # E2M1 max x E4M3 max


def p2_row_planes_max_stages(tile_k: int, k: int) -> int:
    """Most W4A16 pipeline stages over P2 row planes (128-byte seed slots).

    A slot is refilled stages - 1 tiles ahead, so at most 128 * 4 / tile_k tiles
    may be in flight. An odd K/64 count shifts each row by half a slot: tile 0
    then reads two windows, and the refill must stay one more tile behind.
    """
    lag = 128 * 4 // int(tile_k) - (1 if (int(k) // 64) % 2 else 0)
    return lag + 1


def e4m3_has_nan(scales: torch.Tensor, chunk_bytes: int = 1 << 26) -> bool:
    """True if any E4M3 byte is NaN (|byte| == 0x7F; E4M3 has no infinity).

    Reads about ``chunk_bytes`` bytes per step with one host check per step: a
    contiguous plane through a flat view, otherwise slabs of whole leading
    rows (a row larger than ``chunk_bytes`` is split the same way).
    """
    raw = scales.view(torch.uint8)
    if raw.numel() == 0:
        return False
    step = max(1, int(chunk_bytes))
    if raw.is_contiguous() or raw.ndim <= 1:
        flat = raw.reshape(-1)  # a view for contiguous (and 0-D/1-D) tensors
        for start in range(0, flat.numel(), step):
            if bool(((flat[start : start + step] & 0x7F) == 0x7F).any()):
                return True
        return False
    row_bytes = max(1, raw[0].numel())
    if row_bytes > step:
        return any(e4m3_has_nan(row, chunk_bytes) for row in raw)
    rows = max(1, step // row_bytes)
    for start in range(0, raw.shape[0], rows):
        if bool(((raw[start : start + rows] & 0x7F) == 0x7F).any()):
            return True
    return False


def w2s_global(a_w: torch.Tensor) -> torch.Tensor:
    """FP32 prefill global G = fp32(A_w) / 2688 of each saved range A_w."""
    # The divisor lives on a_w's device: a CPU scalar divisor of a CUDA tensor
    # becomes a multiplication by its rounded reciprocal (not IEEE division).
    divisor = torch.tensor(W2S_RANGE_DIVISOR, dtype=torch.float32, device=a_w.device)
    return a_w.to(torch.float32) / divisor


def w2s_scale_table(global_scale: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 128] on the device of G: W2-s block-scale byte for each |g| byte 0..127.

    T_G[b] = E4M3_RNE(min((6 * e4m3(b)) / (6 * G), 448)). Byte 127 (NaN) maps
    to 448 like min.f32 in the kernels; PRQ checkpoints never store it.
    """
    cpu = torch.device(
        "cpu"
    )  # every input on the CPU, also under a CUDA default device
    g = global_scale.to(device=cpu, dtype=torch.float32)[..., None]
    gval = (
        torch.arange(128, dtype=torch.uint8, device=cpu)
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    six = torch.tensor(6.0, dtype=torch.float32, device=cpu)
    s = torch.fmin(
        (six * gval) / (six * g), torch.tensor(448.0, dtype=torch.float32, device=cpu)
    )
    return s.to(torch.float8_e4m3fn).view(torch.uint8).to(global_scale.device)
