"""Checkpoint-side fused-MoE weight representations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

from ..._lib.nrv_codec import NRV_CODECS, NRV_GROUP_SIZES, p1_codec, p1_default_codebook
from .._shared.trellis_codebooks import validate_codebook_bits
from .config import RateGranularity, TrellisConfig


class PackedSourceFormat(str, Enum):
    """Packed checkpoint encoding, including its scale-grid contract."""

    MXFP4_E8M0_K32 = "fp4_e8m0_k32"
    MODELOPT_NVFP4 = "modelopt_nvfp4"
    COMPRESSED_TENSORS_FP4 = "compressed_tensors"
    MXFP6_E8M0_K32 = "mxfp6_e2m3"
    MXFP8_E8M0_K32 = "mxfp8_e8m0_k32"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    NRV2 = "nrv2"


class W13Layout(str, Enum):
    """Logical order of the two gated FC1 projections."""

    W13 = "w13"
    W31 = "w31"


@dataclass(frozen=True, kw_only=True)
class PackedSource:
    """Source encoding and packing of one ordinary MoE checkpoint."""

    format: PackedSourceFormat
    w13_layout: W13Layout = W13Layout.W13
    nrv2_group_size: int | None = None
    # NRV seed codec (b12x._lib.nrv_codec): "p2" (default), "p1" or "p3".
    nrv_codec: str | None = None
    # FC2 (down) scale group of NRV2 A4 planes when it differs from FC1:
    # 64 with nrv2_group_size 128 (Gemma 4: FC2 K = I = 704 = 11 x 64).
    nrv2_w2_group_size: int | None = None
    # P1 seed codebook (b12x._lib.nrv_codec.P1_CODEBOOKS): "dual32" (default),
    # "lcg64" or "knuth64"; a compile-time choice per MoE layer. None resolves to
    # the default (test override B12X_NRV1_PRNG); codecs p2/p3 keep None.
    p1_codebook: str | None = None
    # W2-s A4 prefill scales (b12x._lib.nrv_codec.w2s_scale_table): the weights
    # carry per-expert prefill globals (NRV2Weights.w13/w2_prefill_global).
    nrv_w2s: bool = False
    # Static A4 activation scales (NRV2Weights.w13/w2_input_scale): the A4
    # quantizer multipliers are 1 / input_scale instead of 1.
    nrv_static_input: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "format", PackedSourceFormat(self.format))
        object.__setattr__(self, "w13_layout", W13Layout(self.w13_layout))
        if self.format is PackedSourceFormat.NRV2:
            group = 128 if self.nrv2_group_size is None else self.nrv2_group_size
            if type(group) is not int or group not in NRV_GROUP_SIZES:
                raise ValueError("NRV2 scale group must be 16, 32, 64, or 128")
            object.__setattr__(self, "nrv2_group_size", group)
            codec = "p2" if self.nrv_codec is None else self.nrv_codec
            if codec not in NRV_CODECS:
                raise ValueError(f"NRV codec must be one of {sorted(NRV_CODECS)}")
            object.__setattr__(self, "nrv_codec", codec)
            if codec == "p1":
                book = (
                    p1_default_codebook()
                    if self.p1_codebook is None
                    else self.p1_codebook
                )
                p1_codec(book)
                object.__setattr__(self, "p1_codebook", book)
            elif self.p1_codebook is not None:
                raise ValueError("p1_codebook requires NRV codec p1")
            w2_group = (
                group if self.nrv2_w2_group_size is None else self.nrv2_w2_group_size
            )
            if type(w2_group) is not int or (
                w2_group != group and (group, w2_group) != (128, 64)
            ):
                raise ValueError(
                    "NRV2 FC2 scale group must equal the FC1 group, or be 64 with G128"
                )
            object.__setattr__(self, "nrv2_w2_group_size", w2_group)
        elif (
            self.nrv2_group_size is not None
            or self.nrv2_w2_group_size is not None
            or self.nrv_codec is not None
            or self.p1_codebook is not None
            or self.nrv_w2s
            or self.nrv_static_input
        ):
            raise ValueError(
                "nrv2_group_size requires NRV2 weights (so do nrv2_w2_group_size and nrv_codec)"
            )


@dataclass(frozen=True, kw_only=True)
class TrellisExtent:
    """Contiguous 32-channel slots in the checkpoint-global intermediate axis.

    Sign sequences are generated at ``global_intermediate_size`` and sliced,
    never regenerated using a tensor-parallel rank's shorter local length.
    """

    global_intermediate_size: int
    first_slot: int
    slot_count: int

    def __post_init__(self) -> None:
        for name in ("global_intermediate_size", "first_slot", "slot_count"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"TrellisExtent.{name} must be an integer")
        if self.global_intermediate_size <= 0 or self.global_intermediate_size % 32:
            raise ValueError(
                "global_intermediate_size must be a positive multiple of 32"
            )
        if self.first_slot < 0 or self.slot_count <= 0:
            raise ValueError(
                "a trellis extent requires first_slot >= 0 and slot_count > 0"
            )
        if 32 * (self.first_slot + self.slot_count) > self.global_intermediate_size:
            raise ValueError("trellis extent exceeds the global intermediate axis")

    @property
    def intermediate_size(self) -> int:
        return 32 * self.slot_count


@dataclass(frozen=True, kw_only=True)
class TrellisSource:
    """Container-independent trellis encoding and optional global coordinates.

    ``uniform_bits`` declares the scalar rate before weights are transferred;
    preparation verifies it against the rate tensor. Omitting it retains the
    native config's K3 LUT or K3/K4/K5 projection-tiered MCG contract.
    """

    config: TrellisConfig
    uniform_bits: int | None = None
    extent: TrellisExtent | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, TrellisConfig):
            raise TypeError("TrellisSource.config must be a TrellisConfig")
        if self.uniform_bits is not None:
            if type(self.uniform_bits) is not int or self.uniform_bits not in (
                2,
                3,
                4,
                5,
                6,
            ):
                raise ValueError("uniform_bits must be one of 2, 3, 4, 5, 6")
            if self.config.rate.granularity is not RateGranularity.UNIFORM:
                raise ValueError("uniform_bits requires uniform rate granularity")
            validate_codebook_bits(self.config.codebook.value, self.uniform_bits)
            if self.config.codebook.value == "mcg" and self.uniform_bits < 3:
                raise ValueError("MCG trellis execution requires at least K3")
        if self.extent is not None and not isinstance(self.extent, TrellisExtent):
            raise TypeError("TrellisSource.extent must be a TrellisExtent or None")


WeightSource: TypeAlias = PackedSource | TrellisConfig | TrellisSource


__all__ = [
    "TrellisExtent",
    "TrellisSource",
    "PackedSource",
    "PackedSourceFormat",
    "W13Layout",
    "WeightSource",
]
