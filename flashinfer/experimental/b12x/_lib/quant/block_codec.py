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
# NRV2 shares dense XXS storage, but not generic IQ2 block semantics.
DENSE_BLOCK_CODECS = (*BLOCK_CODECS, "nrv2")
_CODECS = {
    "iq2_xs": BlockCodec("iq2_xs", 256, 64, 2, 8, 512),
    "iq2_xxs": BlockCodec("iq2_xxs", 256, 64, 2, 0, 256),
    "q8_0": BlockCodec("q8_0", 32, 32, 2, 0),
}

_NRV2_DENSE_CODEC = BlockCodec("nrv2", 256, 64, 2, 0)

# Dense NRV seed codecs. Seed bytes per row and K256 block: P2 (nrv2) 64, P1
# (nrv1) 32, P3 (nrv3) 96. One signed E4M3 scale per group of G weights; the
# metadata (base) bytes are the scale bytes per row and K256 block (256 / G).
# G128 is the plain family name with [K/256, N, 2] metadata. G32 and G16 are
# "<family>_g32" / "<family>_g16" with [K/128, N, 128 / G] metadata, so that a
# K128 tile stages at most N * K / 16 bytes (the NVFP4 SFB tile of the A4 GEMM).
NRV_FAMILIES = ("nrv2", "nrv1", "nrv3")
NRV_GROUP_SIZES = (128, 32, 16)
_NRV_SEED_BYTES = {"nrv2": 64, "nrv1": 32, "nrv3": 96}
# P1 seed codebooks (b12x._lib.nrv_codec.P1_CODEBOOKS). dual32 keeps the plain
# name; the others add a suffix: "nrv1_knuth64", "nrv1_g32_lcg64", ...
NRV1_CODEBOOKS = ("dual32", "lcg64", "knuth64")


def nrv_codec_name(family: str, group_size: int, p1_codebook: str = "dual32") -> str:
    if family not in NRV_FAMILIES or group_size not in NRV_GROUP_SIZES:
        raise ValueError(f"unsupported NRV dense codec {family!r} G{group_size}")
    if p1_codebook not in NRV1_CODEBOOKS or (
        family != "nrv1" and p1_codebook != "dual32"
    ):
        raise ValueError(
            f"unsupported NRV seed codebook {p1_codebook!r} for {family!r}"
        )
    name = family if group_size == 128 else f"{family}_g{group_size}"
    return name if p1_codebook == "dual32" else f"{name}_{p1_codebook}"


NRV_DENSE_CODECS = {
    nrv_codec_name(family, group, book): BlockCodec(
        nrv_codec_name(family, group, book),
        256,
        _NRV_SEED_BYTES[family],
        256 // group,
        0,
    )
    for book in NRV1_CODEBOOKS
    for group in NRV_GROUP_SIZES
    for family in NRV_FAMILIES
    if family == "nrv1" or book == "dual32"
}
# An explicit dual32 P1 weight packed while the default codebook is another one
# (B12X_NRV1_PRNG test override) names its codebook: nrv1[_gG]_dual32.
NRV_DENSE_CODECS.update(
    {
        f"{nrv_codec_name('nrv1', group)}_dual32": BlockCodec(
            f"{nrv_codec_name('nrv1', group)}_dual32",
            256,
            _NRV_SEED_BYTES["nrv1"],
            256 // group,
            0,
        )
        for group in NRV_GROUP_SIZES
    }
)


def nrv_family(name: str) -> str:
    """Seed family ("nrv2", "nrv1", "nrv3") of an NRV dense codec name."""
    return NRV_DENSE_CODECS[name].name.split("_")[0]


def nrv_p1_codebook(name: str) -> str:
    """P1 seed codebook of an NRV dense codec name (dual32 for P2 and P3). A P1
    name without a codebook suffix (nrv1, nrv1_g32, nrv1_g16, also packed by older
    builds) decodes with the default codebook (nrv_codec.p1_default_codebook)."""
    from b12x._lib.nrv_codec import p1_default_codebook

    suffix = NRV_DENSE_CODECS[name].name.split("_")[-1]
    if suffix in NRV1_CODEBOOKS:
        return suffix
    return p1_default_codebook() if nrv_family(name) == "nrv1" else "dual32"


def nrv_group_size(name: str) -> int:
    return 256 // NRV_DENSE_CODECS[name].base_bytes


def nrv_scale_unit(name: str) -> tuple:
    """(K per metadata unit, bytes per row and unit): G128 (256, 2), else (128, 128 / G)."""
    group = nrv_group_size(name)
    return (256, 2) if group == 128 else (128, 128 // group)


def nrv_metadata_shape(name: str, n: int, k: int) -> tuple:
    """Dense signed-scale metadata shape: [K/256, N, 2] (G128) or [K/128, N, 128/G].

    With a K tail (K % unit != 0, K % 64 == 0) the whole units are followed by
    one partial unit [N, ceil((K % unit) / G)]; the metadata is then the flat
    byte vector of N * ceil(K / G) scales (no padding).
    """
    unit_k, unit_bytes = nrv_scale_unit(name)
    if k % unit_k:
        group = nrv_group_size(name)
        return (n * ((k + group - 1) // group),)
    return (k // unit_k, n, unit_bytes)


def block_codec(name: str) -> BlockCodec:
    try:
        return _CODECS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported packed block codec {name!r}") from exc


def dense_block_codec(name: str) -> BlockCodec:
    """Include NRV2 storage only where the dense decoder is implemented."""
    return _NRV2_DENSE_CODEC if name == "nrv2" else block_codec(name)
