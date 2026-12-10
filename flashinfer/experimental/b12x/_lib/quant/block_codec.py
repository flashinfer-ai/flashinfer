"""Static storage contracts for packed weight-only codecs.

These properties are consumed while preparing weights and constructing CuTe
kernels. Codec selection is never a device runtime argument.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BlockCodec:
    name: str
    block_weights: int
    payload_bytes: int
    base_bytes: int
    subscale_bytes: int
    grid_entries: int = 0

    @property
    def block_bytes(self) -> int:
        return self.payload_bytes + self.base_bytes + self.subscale_bytes

    @property
    def metadata_bytes(self) -> int:
        return self.base_bytes + self.subscale_bytes

    @property
    def pack_factor(self) -> int:
        return self.block_weights // self.payload_bytes

    def lut_bytes(self, *, selectors: bool = False) -> int:
        return self.grid_entries * (8 if selectors else 16)


IQ2_CODECS = ("iq2_xs", "iq2_xxs")
BLOCK_CODECS = (*IQ2_CODECS, "q8_0")
# PRQ2 shares dense XXS storage, but not generic IQ2 block semantics.
DENSE_BLOCK_CODECS = (*BLOCK_CODECS, "prq2")
_CODECS = {
    "iq2_xs": BlockCodec("iq2_xs", 256, 64, 2, 8, 512),
    "iq2_xxs": BlockCodec("iq2_xxs", 256, 64, 2, 0, 256),
    "q8_0": BlockCodec("q8_0", 32, 32, 2, 0),
}

_PRQ2_DENSE_CODEC = BlockCodec("prq2", 256, 64, 2, 0)

# Dense PRQ seed codecs. Seed bytes per row and K256 block: P2 (prq2) 64, P1
# (prq1) 32, P3 (prq3) 96. One signed E4M3 scale per group of G weights; the
# metadata (base) bytes are the scale bytes per row and K256 block (256 / G).
# G128 is the plain family name with [K/256, N, 2] metadata. G32 and G16 are
# "<family>_g32" / "<family>_g16" with [K/128, N, 128 / G] metadata, so that a
# K128 tile stages at most N * K / 16 bytes (the NVFP4 SFB tile of the A4 GEMM).
PRQ_FAMILIES = ("prq2", "prq1", "prq3")
PRQ_GROUP_SIZES = (128, 32, 16)
_PRQ_SEED_BYTES = {"prq2": 64, "prq1": 32, "prq3": 96}
# P1 seed codebooks (b12x._lib.prq_codec.P1_CODEBOOKS). dual32 keeps the plain
# name; the others add a suffix: "prq1_knuth64", "prq1_g32_lcg64", ...
PRQ1_CODEBOOKS = ("dual32", "lcg64", "knuth64")


def prq_codec_name(family: str, group_size: int, p1_codebook: str = "dual32") -> str:
    if family not in PRQ_FAMILIES or group_size not in PRQ_GROUP_SIZES:
        raise ValueError(f"unsupported PRQ dense codec {family!r} G{group_size}")
    if p1_codebook not in PRQ1_CODEBOOKS or (
        family != "prq1" and p1_codebook != "dual32"
    ):
        raise ValueError(
            f"unsupported PRQ seed codebook {p1_codebook!r} for {family!r}"
        )
    name = family if group_size == 128 else f"{family}_g{group_size}"
    return name if p1_codebook == "dual32" else f"{name}_{p1_codebook}"


PRQ_DENSE_CODECS = {
    prq_codec_name(family, group, book): BlockCodec(
        prq_codec_name(family, group, book),
        256,
        _PRQ_SEED_BYTES[family],
        256 // group,
        0,
    )
    for book in PRQ1_CODEBOOKS
    for group in PRQ_GROUP_SIZES
    for family in PRQ_FAMILIES
    if family == "prq1" or book == "dual32"
}
# An explicit dual32 P1 weight packed while the default codebook is another one
# (B12X_PRQ1_PRNG test override) names its codebook: prq1[_gG]_dual32.
PRQ_DENSE_CODECS.update(
    {
        f"{prq_codec_name('prq1', group)}_dual32": BlockCodec(
            f"{prq_codec_name('prq1', group)}_dual32",
            256,
            _PRQ_SEED_BYTES["prq1"],
            256 // group,
            0,
        )
        for group in PRQ_GROUP_SIZES
    }
)


def prq_family(name: str) -> str:
    """Seed family ("prq2", "prq1", "prq3") of an PRQ dense codec name."""
    return PRQ_DENSE_CODECS[name].name.split("_")[0]


def prq_p1_codebook(name: str) -> str:
    """P1 seed codebook of an PRQ dense codec name (dual32 for P2 and P3). A P1
    name without a codebook suffix (prq1, prq1_g32, prq1_g16, also packed by older
    builds) decodes with the default codebook (prq_codec.p1_default_codebook)."""
    from b12x._lib.prq_codec import p1_default_codebook

    suffix = PRQ_DENSE_CODECS[name].name.split("_")[-1]
    if suffix in PRQ1_CODEBOOKS:
        return suffix
    return p1_default_codebook() if prq_family(name) == "prq1" else "dual32"


def prq_group_size(name: str) -> int:
    return 256 // PRQ_DENSE_CODECS[name].base_bytes


def prq_scale_unit(name: str) -> tuple:
    """(K per metadata unit, bytes per row and unit): G128 (256, 2), else (128, 128 / G)."""
    group = prq_group_size(name)
    return (256, 2) if group == 128 else (128, 128 // group)


def prq_metadata_shape(name: str, n: int, k: int) -> tuple:
    """Dense signed-scale metadata shape: [K/256, N, 2] (G128) or [K/128, N, 128/G].

    With a K tail (K % unit != 0, K % 64 == 0) the whole units are followed by
    one partial unit [N, ceil((K % unit) / G)]; the metadata is then the flat
    byte vector of N * ceil(K / G) scales (no padding).
    """
    unit_k, unit_bytes = prq_scale_unit(name)
    if k % unit_k:
        group = prq_group_size(name)
        return (n * ((k + group - 1) // group),)
    return (k // unit_k, n, unit_bytes)


def block_codec(name: str) -> BlockCodec:
    try:
        return _CODECS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported packed block codec {name!r}") from exc


def dense_block_codec(name: str) -> BlockCodec:
    """Include PRQ2 storage only where the dense decoder is implemented."""
    return _PRQ2_DENSE_CODEC if name == "prq2" else block_codec(name)
