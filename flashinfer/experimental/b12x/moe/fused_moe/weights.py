"""Typed checkpoint tensor bundles accepted by fused-MoE preparation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional

import torch

from b12x._lib.quant.block_codec import block_codec
from b12x._lib.quant.x4t_encode import encode_x4t_scales

if TYPE_CHECKING:
    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfBatch
    from b12x._lib.quant.x4t_scales import X4TScaleBatch

    from ._impl import B12XFP4ExpertWeights
    from .planning import WeightPlan


class WeightEncoding(str, Enum):
    """Numeric encoding of prepared weight elements."""

    FP4_E2M1 = "fp4_e2m1"
    FP6_E2M3 = "fp6_e2m3"
    FP8_E4M3 = "fp8_e4m3"
    TRELLIS = "trellis"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    PRQ2 = "prq2"


class ScaleEncoding(str, Enum):
    """Scale encoding consumed with the prepared weights."""

    E4M3_K16 = "e4m3_k16"
    E4M3_K32 = "e4m3_k32"
    E8M0_K32 = "e8m0_k32"
    E8M0_K32_E4M3_RESIDUAL = "e8m0_k32_x_e4m3_k16_residual"
    TRELLIS_SCALES = "trellis_scales"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    PRQ2_G16 = "prq2_g16"
    PRQ2_G32 = "prq2_g32"
    PRQ2_G64 = "prq2_g64"
    PRQ2_G256 = "prq2_g256"
    PRQ2_G128 = "prq2_g128"


class WeightPacking(str, Enum):
    """In-memory packing or zero-copy view exposed after preparation."""

    SOURCE_NATIVE = "source_native"
    MMA_VIEW = "mma_view"
    MMA_PACKED = "mma_packed"
    QMMA_REPACKED = "qmma_repacked"
    TRELLIS_NATIVE = "trellis_native"
    IQ2_XS_COMPACT = "iq2_xs_compact"
    IQ2_XXS_COMPACT = "iq2_xxs_compact"
    Q8_0_COMPACT = "q8_0_compact"
    PRQ2_COMPACT = "prq2_compact"


@dataclass(frozen=True, kw_only=True)
class PreparedWeightFormat:
    """Numeric and physical contract produced by weight preparation."""

    weights: WeightEncoding
    scales: ScaleEncoding
    packing: WeightPacking
    available_packings: frozenset[WeightPacking]

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", WeightEncoding(self.weights))
        object.__setattr__(self, "scales", ScaleEncoding(self.scales))
        object.__setattr__(self, "packing", WeightPacking(self.packing))
        available = frozenset(WeightPacking(value) for value in self.available_packings)
        if self.packing not in available:
            raise ValueError("packing must be present in available_packings")
        object.__setattr__(self, "available_packings", available)


@dataclass(frozen=True)
class ScaleFactors:
    """One scale boundary represented as vectors times optional gains."""

    vectors: torch.Tensor
    gains: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.vectors, torch.Tensor):
            raise TypeError("ScaleFactors.vectors must be a torch.Tensor")
        if self.gains is not None and not isinstance(self.gains, torch.Tensor):
            raise TypeError("ScaleFactors.gains must be a torch.Tensor or None")


@dataclass(frozen=True)
class TrellisWeights:
    """Container-independent layer-local trellis tensors.

    ``codes`` is the rank-local ``[I_local/32, payload_bytes]`` uint8 payload.
    Its physical row stride may include padding outside the logical columns.
    ``rate`` is a view selected from the single model-level uint8 rate tensor;
    it is never copied merely to give each layer its own rate parameter.
    CPU payloads may be prepared onto an explicitly selected CUDA device.
    Row padding is removed and checked by the checkpoint adapter, not by the
    execution planner. All scale vectors and gains retain FP16 storage.
    """

    codes: torch.Tensor
    rate: torch.Tensor
    input_scales: ScaleFactors
    intermediate_scales: ScaleFactors
    output_scales: ScaleFactors
    expert_sign_patterns: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.codes, torch.Tensor):
            raise TypeError("TrellisWeights.codes must be a torch.Tensor")
        if not isinstance(self.rate, torch.Tensor):
            raise TypeError("TrellisWeights.rate must be a torch.Tensor")
        for name in (
            "input_scales",
            "intermediate_scales",
            "output_scales",
        ):
            if not isinstance(getattr(self, name), ScaleFactors):
                raise TypeError(f"TrellisWeights.{name} must be ScaleFactors")
        if self.expert_sign_patterns is not None and not isinstance(
            self.expert_sign_patterns, torch.Tensor
        ):
            raise TypeError(
                "TrellisWeights.expert_sign_patterns must be a tensor or None"
            )


@dataclass(frozen=True)
class BlockQuantWeights:
    """Raw uint8[E,N,K/block_weights,block_bytes] checkpoint blocks.

    Codec identity must match PackedSource; w13 uses its projection order.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    codec: str = "iq2_xs"

    def __post_init__(self) -> None:
        spec = block_codec(self.codec)
        for name in ("w13", "w2"):
            tensor = getattr(self, name)
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
                raise TypeError(f"IQ2XSWeights.{name} must be a uint8 tensor")
            if tensor.ndim != 4 or tensor.shape[-1] != spec.block_bytes:
                raise ValueError(
                    f"{self.codec} {name} must have shape [E,N,K/{spec.block_weights},{spec.block_bytes}]"
                )


IQ2XSWeights = BlockQuantWeights


def _aligned_prq2_a4_plane(tensor: torch.Tensor) -> torch.Tensor:
    """Retain aligned, exactly sized owned storage or copy a compact A4 plane.

    A view into a larger buffer (for example a prefix of a checkpoint blob) is
    copied, so the prepared plane does not keep that whole buffer alive.
    """
    if (
        not tensor.is_contiguous()
        or tensor.storage_offset() != 0
        or tensor.data_ptr() % 16 != 0
        or tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size()
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


@dataclass(frozen=True)
class PRQ2Weights:
    """Compact PRQ2 seeds and signed E4M3 scales for both expert projections.

    Seeds are uint8 bytes of the little-endian seed words: uint8[E,N,K/4] (P2),
    uint8[E,N,K/8] (P1) or uint8[E,N,3K/8] (P3, prq_codec.pack_p3_seeds(s).view(torch.uint8)).
    Scales use E4M3[E,N,K/G]. K must be divisible by the group size G in
    PackedSource. Preparation preserves signed scale values.
    """

    w13_seeds: torch.Tensor
    w13_scales: torch.Tensor
    w2_seeds: torch.Tensor
    w2_scales: torch.Tensor
    # W2-s A4 prefill: per-expert FP32 globals [E] (G = A_w / 2688,
    # b12x._lib.prq_codec.w2s_global), or None (block scale |g|, global 1).
    w13_prefill_global: Optional[torch.Tensor] = None
    w2_prefill_global: Optional[torch.Tensor] = None
    # Static A4 activation scales: one FP32 value per projection, in the
    # checkpoint convention of ModelOpt (input_scale = A_x / 2688; the kernels
    # quantize with the multiplier 1 / input_scale), or None (multiplier 1).
    # This is NOT the PackedWeights.input_scale convention, which takes the
    # multiplier itself (2688 / A_x). The A16 decode ignores them.
    w13_input_scale: Optional[torch.Tensor] = None
    w2_input_scale: Optional[torch.Tensor] = None
    # Per-tensor FP32 weight scale_2 (as ModelOpt NVFP4), [E] or one value; None: 1.
    w13_weight_scale_2: Optional[torch.Tensor] = None
    w2_weight_scale_2: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if (self.w13_prefill_global is None) != (self.w2_prefill_global is None):
            raise ValueError("PRQ2Weights needs both prefill globals or neither")
        if (self.w13_input_scale is None) != (self.w2_input_scale is None):
            raise ValueError("PRQ2Weights needs both input scales or neither")
        for name in ("w13_input_scale", "w2_input_scale"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32
                or value.numel() != 1
            ):
                raise TypeError(f"PRQ2Weights.{name} must be one float32 value")
        from b12x._lib.prq_codec import seed_bytes_error, weight_scale_2_error

        for name in ("w13_seeds", "w2_seeds", "w13_scales", "w2_scales"):
            tensor = getattr(self, name)
            if name.endswith("seeds"):
                error = seed_bytes_error(f"PRQ2Weights.{name}", "[E,N,bytes]", tensor)
            elif (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.float8_e4m3fn
            ):
                error = f"PRQ2Weights.{name} must be a torch.float8_e4m3fn tensor"
            else:
                error = None
            if error:
                raise TypeError(error)
            if tensor.ndim != 3:
                raise ValueError(f"PRQ2Weights.{name} must have three dimensions")
        counts = (1, self.w13_seeds.shape[0])
        for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
            value = getattr(self, name)
            error = value is not None and weight_scale_2_error(
                f"PRQ2Weights.{name.removesuffix('_weight_scale_2')}", value, counts
            )
            if error:
                raise TypeError(error)


@dataclass(frozen=True)
class PackedWeights:
    """Ordinary packed MoE checkpoint tensors, without runtime policy fields.

    Activation scales are optional source metadata. A16 preparation uses unit
    scales; ModelOpt NVFP4 A4/A8 preparation requires both scale tensors.
    ``immutable_input_scales`` promises that input scale values remain unchanged
    throughout prepared bindings and graph replay; reprepare after mutation.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    w13_block_scales: torch.Tensor
    w2_block_scales: torch.Tensor
    w13_global_scales: torch.Tensor
    w2_global_scales: torch.Tensor
    input_scale: torch.Tensor | None = None
    intermediate_scale: torch.Tensor | None = None
    immutable_input_scales: bool = False

    def __post_init__(self) -> None:
        if type(self.immutable_input_scales) is not bool:
            raise TypeError("immutable_input_scales must be boolean")
        for name in (
            "w13",
            "w2",
            "w13_block_scales",
            "w2_block_scales",
            "w13_global_scales",
            "w2_global_scales",
        ):
            if not isinstance(getattr(self, name), torch.Tensor):
                raise TypeError(f"PackedWeights.{name} must be a torch.Tensor")
        for name in ("input_scale", "intermediate_scale"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, torch.Tensor):
                raise TypeError(f"PackedWeights.{name} must be a tensor or None")


@dataclass(frozen=True)
class CsfScalePlanes:
    """Rank-local compressed scale planes in canonical 16-row slab order.

    Each tuple contains one CPU tensor per expert: uint8 fixed bytes and uint32
    exceptions. The weight plan supplies matrix geometry and the scale codec.
    ``prepare_weights`` uploads and rearranges these planes for its kernels.
    ``encode_mxfp4_csf_scales`` builds MXFP4 planes from raw E8M0 scales.
    """

    fixed: tuple[torch.Tensor, ...]
    exceptions: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if not self.fixed or len(self.fixed) != len(self.exceptions):
            raise ValueError(
                "CSF requires matching nonempty fixed and exception planes"
            )
        for planes, dtype in (
            (self.fixed, torch.uint8),
            (self.exceptions, torch.uint32),
        ):
            for plane in planes:
                if not isinstance(plane, torch.Tensor) or plane.dtype != dtype:
                    raise TypeError(f"CSF planes must be {dtype} tensors")
                if plane.device.type != "cpu":
                    raise ValueError("Unprepared CSF planes must reside on CPU")


def encode_mxfp4_csf_scales(scales: torch.Tensor) -> CsfScalePlanes:
    """Encode E8M0 block scales ``[experts, rows, cols]`` as CSF scale planes.

    ``scales`` is any one-byte dtype with ``rows % 16 == 0`` and
    ``1 <= cols <= 255``; the encoding is lossless. Per row, the base is the
    lowest ``b`` maximizing ``count(b) + count(b + 1)``, ``base + 1`` is a
    selector bit, and every other byte is an exception. The planes are CPU
    tensors, ready for ``Mxfp4CsfWeights``. Not usable during CUDA graph capture.
    """

    fixed, exceptions = encode_x4t_scales(scales)
    return CsfScalePlanes(fixed=fixed, exceptions=exceptions)


@dataclass(frozen=True)
class Nvfp4CsfWeights:
    """Native NVFP4 weights with compressed E4M3 scales and shared scratch.

    FC1 weights and compressed rows use up/gate order. Scale planes may be
    canonical CPU tensors or a prepared device batch.
    The packed bundle's block-scale tensors are caller-owned expansion
    buffers. Their contents are overwritten before each expert invocation.
    Separate concurrent execution streams require separate buffers.
    """

    packed: PackedWeights
    w13_scales: CsfScalePlanes | Nvfp4CsfBatch
    w2_scales: CsfScalePlanes | Nvfp4CsfBatch


@dataclass(frozen=True)
class Mxfp4CsfWeights:
    """MXFP4-CSF nibbles, one-bit byte offsets and caller-owned scale buffers.

    Scale planes may be canonical CPU tensors or a prepared device batch.
    Buffers may be shared only by serialized layer executions on one CUDA
    stream. Concurrent model execution lanes require separate buffers.
    Compact W4A8 preparation (intermediate size 64 mod 128) uses the buffers
    once to build inline storage. Plans above the inline capacity expand into
    those buffers before each call; smaller plans read inline storage directly.
    B12X_W4A8_CSF_INLINE=0 keeps routed-expert expansion at all capacities.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    w13_scales: CsfScalePlanes | X4TScaleBatch
    w2_scales: CsfScalePlanes | X4TScaleBatch
    w13_scale_scratch: torch.Tensor
    w2_scale_scratch: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class PreparedExperts:
    """Prepared expert tensors owned by a canonical weight plan."""

    plan: "WeightPlan"
    _impl: "B12XFP4ExpertWeights"

    def __post_init__(self) -> None:
        from ._impl import B12XFP4ExpertWeights
        from .planning import WeightPlan

        if not isinstance(self.plan, WeightPlan):
            raise TypeError("plan must be a canonical WeightPlan")
        if not isinstance(self._impl, B12XFP4ExpertWeights):
            raise TypeError("_impl must be prepared B12X expert weights")
        if self._impl.plan != self.plan._impl:
            raise ValueError("prepared experts do not match the canonical plan")

    @property
    def num_experts(self) -> int:
        return self._impl.num_experts

    @property
    def hidden_size(self) -> int:
        return self._impl.hidden_size

    @property
    def intermediate_size(self) -> int:
        return self._impl.intermediate_size

    @property
    def device(self) -> torch.device:
        return self._impl.w1_fp4.device


__all__ = [
    "CsfScalePlanes",
    "encode_mxfp4_csf_scales",
    "Nvfp4CsfWeights",
    "Mxfp4CsfWeights",
    "PackedWeights",
    "IQ2XSWeights",
    "BlockQuantWeights",
    "PRQ2Weights",
    "PreparedExperts",
    "PreparedWeightFormat",
    "ScaleEncoding",
    "ScaleFactors",
    "TrellisWeights",
    "WeightEncoding",
    "WeightPacking",
]
