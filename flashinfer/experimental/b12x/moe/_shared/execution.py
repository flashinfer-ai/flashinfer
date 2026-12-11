"""Canonical MoE semantics and execution-regime descriptors.

The public ``quant_mode`` names in :mod:`b12x.moe.fused_moe._impl` historically
identify several independent choices at once: activation encoding, weight-scale
encoding, route materialization, work scheduling, graph fusion, and prepared
weight layout.  That makes genuinely orthogonal implementations look like
unrelated kernels.

This module names those axes independently.  It deliberately contains no CUDA,
Torch, or CuTe code so that planning, diagnostics, and tests can reason about a
MoE implementation without importing a kernel lowering.

The central scheduling distinction is ``WorkAvailability``:

* ``INLINE`` work is decoded directly from top-k routing by a tiny kernel.
* ``PRECOMPUTED`` work has been materialized before its compute phase (either
  by an earlier launch or by an earlier globally synchronized phase of the
  same kernel) and can therefore use either arithmetic grid assignment or a
  work-stealing queue without readiness checks.
* ``STREAMING`` work is published while the compute kernel is already resident;
  a readiness-aware source (currently the append-only ready queue) is required.

Thus readiness, load balancing, and arithmetic precision are separate axes.
"""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS, block_codec

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from .trellis_codebooks import (
    CODEBOOKS as _TRELLIS_CODEBOOKS,
    MCG as _TRELLIS_MCG,
    LUT_E4M3 as _TRELLIS_LUT_E4M3,
    validate_codebook_bits as _validate_trellis_codebook_bits,
)


class _StringEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class OperandEncoding(_StringEnum):
    BF16 = "bf16"
    FP4_E2M1 = "fp4_e2m1"
    FP6_E2M3 = "fp6_e2m3"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    PRQ2 = "prq2"
    MXFP8_E4M3 = "mxfp8_e4m3"


class ScaleEncoding(_StringEnum):
    E4M3_K16 = "e4m3_k16"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    PRQ2_G16 = "prq2_g16"
    PRQ2_G32 = "prq2_g32"
    PRQ2_G64 = "prq2_g64"
    PRQ2_G128 = "prq2_g128"
    # FC1 G128, FC2 G64 (row-major A4 planes only).
    PRQ2_G128_W2G64 = "prq2_g128_w2g64"
    E4M3_K32 = "e4m3_k32"
    E8M0_K32 = "e8m0_k32"
    E8M0_K32_X_E4M3_K16_RESIDUAL = "e8m0_k32_x_e4m3_k16_residual"


class MoERegime(_StringEnum):
    """Graph-level implementation regime, intentionally precision-neutral."""

    DIRECT = "direct"
    STREAMING_FUSED = "streaming_fused"
    MATERIALIZED_FUSED = "materialized_fused"
    MATERIALIZED_PERSISTENT = "materialized_persistent"


class RouteLayout(_StringEnum):
    DIRECT_TOPK = "direct_topk"
    APPEND_ONLY_EXPERT = "append_only_expert"
    SORTED_PADDED_EXPERT = "sorted_padded_expert"


class WorkAvailability(_StringEnum):
    INLINE = "inline"
    PRECOMPUTED = "precomputed"
    STREAMING = "streaming"


class WorkScheduler(_StringEnum):
    DIRECT = "direct"
    PERSISTENT_GRID = "persistent_grid"
    ATOMIC_QUEUE = "atomic_queue"
    READY_QUEUE = "ready_queue"


class GraphPartition(_StringEnum):
    """Partitioning of FC1 -> activation/quantization -> FC2.

    Route materialization is represented independently by
    :class:`WorkAvailability`.
    """

    FUSED = "fused"


class GemmEngine(_StringEnum):
    DIRECT_DOT = "direct_dot"
    NVFP4_MMA = "nvfp4_mma"
    MXFP8_QMMA = "mxfp8_qmma"
    MXFP6_QMMA = "mxfp6_qmma"
    W4A16_MMA = "w4a16_mma"


class PreparedWeightLayout(_StringEnum):
    SOURCE_NATIVE = "source_native"
    TRELLIS_NATIVE = "trellis_native"
    IQ2_XS_COMPACT = "iq2_xs_compact"
    IQ2_XXS_COMPACT = "iq2_xxs_compact"
    Q8_0_COMPACT = "q8_0_compact"
    PRQ2_COMPACT = "prq2_compact"
    MMA_VIEW = "mma_view"
    MMA_PACKED = "mma_packed"
    QMMA_REPACKED = "qmma_repacked"


class PreparedScaleLayout(_StringEnum):
    """Physical scale/metadata forms made available at model load time."""

    SOURCE_NATIVE = "source_native"
    RUNTIME_ALPHA = "runtime_alpha"
    MMA_PACKED = "mma_packed"
    QMMA_SFB = "qmma_sfb"


class WeightPreparationTransform(_StringEnum):
    """Concrete one-time transforms executed by the tensor integration layer."""

    RUNTIME_ALPHAS = "runtime_alphas"
    W4A16_NATIVE = "w4a16_native"
    W4A16_PACKED = "w4a16_packed"
    W4A16_TRELLIS = "w4a16_trellis"
    W4A16_IQ2_XS = "w4a16_iq2_xs"
    W4A16_IQ2_XXS = "w4a16_iq2_xxs"
    W4A16_Q8_0 = "w4a16_q8_0"
    W4A16_PRQ2 = "w4a16_prq2"
    W4A8_QMMA = "w4a8_qmma"
    W4A8_TRELLIS = "w4a8_trellis"
    W6A8_MXFP6 = "w6a8_mxfp6"
    W8A8_MXFP8 = "w8a8_mxfp8"


class WeightStoragePolicy(_StringEnum):
    """Ownership policy for checkpoint storage after preparation.

    ``KEEP_SOURCE`` leaves source tensors as the canonical runtime storage.
    ``TRANSFER_SOURCE`` keeps their bytes unchanged but transfers ownership to
    a prepared representation, allowing checkpoint parameter handles to go
    away. ``REUSE_SOURCE`` transforms those bytes in-place and also transfers
    ownership. There is intentionally no policy that keeps a source allocation
    plus a second model-sized repack: incompatible representation requests are
    planning errors.
    """

    KEEP_SOURCE = "keep_source"
    TRANSFER_SOURCE = "transfer_source"
    REUSE_SOURCE = "reuse_source"


class OutputReduction(_StringEnum):
    FUSED_TOPK_SUM = "fused_topk_sum"
    ATOMIC_SCATTER = "atomic_scatter"
    ROUTE_BUFFER_TOPK_SUM = "route_buffer_topk_sum"
    SEPARATE_TOPK_SUM = "separate_topk_sum"


_QUANT_MODES = {"nvfp4", "w4a16", "w4a8_mx", "w4a8_nvfp4", "w6a8_mx", "w8a8_mx"}
_SOURCE_FORMATS = {
    "modelopt_nvfp4",
    "fp4_e8m0_k32",
    "compressed_tensors",
    "mxfp6_e2m3",
    "mxfp8_e8m0_k32",
    "b12x_trellis",
    "iq2_xs",
    "iq2_xxs",
    "q8_0",
    "prq2",
    "exl3",
}
_TRELLIS_SOURCE_FORMATS = frozenset({"b12x_trellis", "exl3"})
_SOURCES_BY_QUANT_MODE = {
    "nvfp4": frozenset({"modelopt_nvfp4", "prq2"}),
    "w4a8_nvfp4": frozenset({"modelopt_nvfp4"}),
    "w4a8_mx": frozenset({"fp4_e8m0_k32", "exl3"}),
    # The packed MX-FP6 source is exclusive to the w6a8_mx recipe.
    "w4a16": frozenset(
        {
            "modelopt_nvfp4",
            "fp4_e8m0_k32",
            "compressed_tensors",
            "b12x_trellis",
            "iq2_xs",
            "iq2_xxs",
            "q8_0",
            "prq2",
            "exl3",
        }
    ),
    "w6a8_mx": frozenset({"mxfp6_e2m3"}),
    # Raw MXFP8 E4M3 bytes with UE8M0 K/32 scales are exclusive to w8a8_mx.
    "w8a8_mx": frozenset({"mxfp8_e8m0_k32"}),
}


def validate_moe_source_quant(*, source_format: str, quant_mode: str) -> None:
    """Validate the canonical checkpoint-format/numeric-recipe pairing."""

    quant_mode = str(quant_mode).lower()
    source_format = str(source_format).lower()
    if quant_mode not in _QUANT_MODES:
        raise ValueError(f"unsupported quant_mode {quant_mode!r}")
    if source_format not in _SOURCE_FORMATS:
        raise ValueError(f"unsupported source_format {source_format!r}")
    if source_format not in _SOURCES_BY_QUANT_MODE[quant_mode]:
        raise ValueError(
            f"source_format={source_format!r} is incompatible with "
            f"quant_mode={quant_mode!r}"
        )


@dataclass(frozen=True, kw_only=True)
class MoESpec:
    """Semantic/numeric contract before choosing a kernel regime.

    ``source_weight_scale`` describes checkpoint storage.  ``weight_scale``
    describes the representation consumed by the selected arithmetic recipe;
    they differ for W4A8-on-NVFP4, whose K/16 E4M3 scales are decomposed into
    a K/32 E8M0 grid and a K/16 residual.
    """

    quant_mode: str
    source_format: str
    activation: str
    io_dtype: str
    activation_encoding: OperandEncoding
    activation_scale: ScaleEncoding | None
    weight_encoding: OperandEncoding
    source_weight_scale: ScaleEncoding
    weight_scale: ScaleEncoding
    w13_layout: str
    apply_router_weight_on_input: bool = False
    accumulator_dtype: str = "float32"

    def __post_init__(self) -> None:
        object.__setattr__(self, "quant_mode", str(self.quant_mode).lower())
        object.__setattr__(self, "source_format", str(self.source_format).lower())
        object.__setattr__(
            self,
            "activation_encoding",
            OperandEncoding(self.activation_encoding),
        )
        object.__setattr__(
            self,
            "activation_scale",
            None
            if self.activation_scale is None
            else ScaleEncoding(self.activation_scale),
        )
        object.__setattr__(
            self,
            "weight_encoding",
            OperandEncoding(self.weight_encoding),
        )
        object.__setattr__(
            self,
            "source_weight_scale",
            ScaleEncoding(self.source_weight_scale),
        )
        object.__setattr__(
            self,
            "weight_scale",
            ScaleEncoding(self.weight_scale),
        )
        if self.quant_mode not in _QUANT_MODES:
            raise ValueError(f"unsupported quant_mode {self.quant_mode!r}")
        if self.source_format not in _SOURCE_FORMATS:
            raise ValueError(f"unsupported source_format {self.source_format!r}")
        validate_moe_source_quant(
            source_format=self.source_format,
            quant_mode=self.quant_mode,
        )


@dataclass(frozen=True, kw_only=True)
class MoEWeightPreparationPlan:
    """Load-time representations required by a set of runtime MoE recipes.

    The plan is deliberately tensor-free.  Kernel planning owns the choice of
    representation; an integration layer merely executes ``transforms`` and
    applies ``storage_policy`` before CUDA graph capture.
    """

    specs: tuple[MoESpec, ...]
    num_experts: int
    hidden_size: int
    intermediate_size: int
    transforms: frozenset[WeightPreparationTransform]
    weight_layouts: frozenset[PreparedWeightLayout]
    scale_layouts: frozenset[PreparedScaleLayout]
    storage_policy: WeightStoragePolicy
    trellis_bits: int | None = None
    trellis_tile_config: tuple[int, int, int, int] | None = None
    intermediate_hadamard: bool = False
    # Trellis declarations used by preparation and private kernel planning.
    trellis_codebook: str | None = None
    trellis_rate_granularity: str | None = None
    trellis_pair_kinds: frozenset[str] | None = None
    intermediate_hadamard_blocks: tuple[int, int] | None = None
    nvfp4_inline_scales: bool = False
    # Packed W4A16 experts keep their E4M3 K16 scales as stage-readable CSF
    # storage. Kernels rebuild each pipeline stage from it; calls planned above
    # the stage-read token limit expand their routed experts into scratch first.
    w4a16_compressed_scales: bool = False
    # Compact (N64) W4A8 experts prepared from MXFP4-CSF checkpoints keep their
    # E8M0 scales as inline storage (b12x._lib.quant.mxfp4_csf_inline). Every
    # compact W4A8 launch within the inline capacity rebuilds its scale words;
    # larger capacities expand into scratch before execution.
    w4a8_csf_inline: bool = False
    # PRQ seed codec of PRQ2-format sources (b12x._lib.prq_codec): "p2", "p1" or "p3".
    prq_codec: str = "p2"
    # P1 seed codebook of codec p1 (b12x._lib.prq_codec.P1_CODEBOOKS); it is
    # part of the P1 row scale format (prq1_r128 = dual32, prq1_knuth64_r128, ...).
    p1_codebook: str = "dual32"
    # PRQ A4 prefill with W2-s block scales (PRQ2Weights.w13/w2_prefill_global).
    prq_w2s: bool = False
    # PRQ A4 prefill with static activation scales (PRQ2Weights.w13/w2_input_scale).
    prq_static_input: bool = False
    # N64 packing is independent of whether the final N tile has 64 rows.
    w4a8_n64_repacked: bool = False

    def __post_init__(self) -> None:
        specs = tuple(self.specs)
        if not specs:
            raise ValueError("weight preparation requires at least one MoE spec")
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "num_experts", int(self.num_experts))
        object.__setattr__(self, "hidden_size", int(self.hidden_size))
        object.__setattr__(self, "intermediate_size", int(self.intermediate_size))
        object.__setattr__(
            self,
            "transforms",
            frozenset(WeightPreparationTransform(value) for value in self.transforms),
        )
        object.__setattr__(
            self,
            "weight_layouts",
            frozenset(PreparedWeightLayout(value) for value in self.weight_layouts),
        )
        object.__setattr__(
            self,
            "scale_layouts",
            frozenset(PreparedScaleLayout(value) for value in self.scale_layouts),
        )
        object.__setattr__(
            self, "storage_policy", WeightStoragePolicy(self.storage_policy)
        )
        object.__setattr__(
            self, "intermediate_hadamard", bool(self.intermediate_hadamard)
        )
        if self.source_format in _TRELLIS_SOURCE_FORMATS:
            bits = 3 if self.trellis_bits is None else int(self.trellis_bits)
            codebook = (
                None
                if self.trellis_codebook is None
                else str(self.trellis_codebook).lower()
            )
            if codebook not in _TRELLIS_CODEBOOKS:
                raise ValueError(
                    "Trellis weights require trellis_codebook in "
                    f"{sorted(_TRELLIS_CODEBOOKS)}; got "
                    f"{self.trellis_codebook!r}"
                )
            _validate_trellis_codebook_bits(codebook, bits)
            if codebook == "mcg" and bits == 2:
                raise ValueError("MCG Trellis weights require trellis_bits>=3")
            object.__setattr__(self, "trellis_codebook", codebook)
            tile_config = self.trellis_tile_config or (64, 256, 64, 256)
            tile_config = tuple(int(value) for value in tile_config)
            if len(tile_config) != 4 or any(
                value <= 0 or value % 16 != 0 for value in tile_config
            ):
                raise ValueError(
                    "trellis_tile_config must contain four positive multiples of 16"
                )
            object.__setattr__(self, "trellis_bits", bits)
            object.__setattr__(self, "trellis_tile_config", tile_config)
            granularity = (
                "uniform"
                if self.trellis_rate_granularity is None
                else str(self.trellis_rate_granularity).lower()
            )
            pair_kinds = (
                None
                if self.trellis_pair_kinds is None
                else frozenset(str(kind).upper() for kind in self.trellis_pair_kinds)
            )
            if granularity in {"uniform", "per_layer", "per_expert"}:
                if pair_kinds is not None:
                    raise ValueError(
                        f"{granularity} trellis rates declare no pair kinds"
                    )
            elif granularity == "per_expert_pair":
                if self.intermediate_hadamard:
                    raise ValueError(
                        "intermediate-Hadamard trellis execution is qualified "
                        "only for uniform rate granularity"
                    )
                if bits != 3:
                    raise ValueError(
                        "per-expert-pair Trellis rates require the "
                        "trellis_bits=3 base specialization"
                    )
                if pair_kinds is None:
                    raise ValueError(
                        "per-expert-pair Trellis rates declare trellis_pair_kinds"
                    )
                if "P44" in pair_kinds:
                    raise ValueError(
                        "Trellis pair-kind sets containing P44 (whole-expert"
                        " K4 tiers) have no fused execution arm; use"
                        " mixed-tier or multi-launch execution"
                    )
                if pair_kinds not in (
                    frozenset({"P33"}),
                    frozenset({"P33", "P24"}),
                    frozenset({"P33", "P43"}),
                ):
                    raise ValueError(
                        "Trellis pair-kind sets must be {P33}, {P33,P24}, "
                        f"or {{P33,P43}}; got {sorted(pair_kinds)}"
                    )
            elif granularity == "per_expert_projection":
                if self.intermediate_hadamard:
                    raise ValueError(
                        "intermediate-Hadamard trellis execution requires uniform rates"
                    )
                if self.trellis_codebook != _TRELLIS_MCG:
                    raise ValueError(
                        "per-expert-projection trellis rates require the mcg codebook"
                    )
                if pair_kinds is not None:
                    raise ValueError(
                        "per-expert-projection rates do not declare pair kinds"
                    )
            else:
                raise ValueError(
                    "trellis rate granularity must be 'uniform', 'per_layer', "
                    "'per_expert', 'per_expert_pair', or "
                    "'per_expert_projection'; "
                    f"got {granularity!r}"
                )
            blocks = (
                None
                if self.intermediate_hadamard_blocks is None
                else tuple(int(value) for value in self.intermediate_hadamard_blocks)
            )
            if self.intermediate_hadamard:
                if self.trellis_codebook != _TRELLIS_LUT_E4M3:
                    raise ValueError(
                        "intermediate-Hadamard trellis execution is qualified only"
                        " for the lut_e4m3 codebook"
                    )
                if blocks is None:
                    blocks = (512, 128)
                if blocks != (512, 128):
                    raise ValueError(
                        "intermediate-Hadamard trellis execution implements "
                        f"blocks (512, 128); got {blocks}"
                    )
            elif blocks is not None:
                raise ValueError(
                    "intermediate_hadamard_blocks require intermediate_hadamard"
                )
            object.__setattr__(self, "trellis_rate_granularity", granularity)
            object.__setattr__(self, "trellis_pair_kinds", pair_kinds)
            object.__setattr__(self, "intermediate_hadamard_blocks", blocks)
        elif (
            self.trellis_bits is not None
            or self.trellis_tile_config is not None
            or self.intermediate_hadamard
            or self.trellis_codebook is not None
            or self.trellis_rate_granularity is not None
            or self.trellis_pair_kinds is not None
            or self.intermediate_hadamard_blocks is not None
        ):
            raise ValueError("trellis storage settings require a trellis source format")
        for name in ("num_experts", "hidden_size", "intermediate_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

        contract = (
            specs[0].source_format,
            specs[0].activation,
            specs[0].io_dtype,
            specs[0].w13_layout,
        )
        seen_modes: set[str] = set()
        for spec in specs:
            actual = (
                spec.source_format,
                spec.activation,
                spec.io_dtype,
                spec.w13_layout,
            )
            if actual != contract:
                raise ValueError(
                    "all weight-preparation specs must share source format, "
                    "activation, dtype, and W13 layout"
                )
            if spec.quant_mode in seen_modes:
                raise ValueError(
                    f"duplicate quant_mode in weight preparation: {spec.quant_mode!r}"
                )
            seen_modes.add(spec.quant_mode)
        if not self.transforms:
            raise ValueError("weight preparation plan has no transforms")
        if not self.weight_layouts:
            raise ValueError("weight preparation plan has no weight layouts")

    @property
    def source_format(self) -> str:
        return self.specs[0].source_format

    @property
    def activation(self) -> str:
        return self.specs[0].activation

    @property
    def io_dtype(self) -> str:
        return self.specs[0].io_dtype

    @property
    def w13_layout(self) -> str:
        return self.specs[0].w13_layout

    @property
    def quant_modes(self) -> frozenset[str]:
        return frozenset(spec.quant_mode for spec in self.specs)

    @property
    def prepares_runtime_alphas(self) -> bool:
        return WeightPreparationTransform.RUNTIME_ALPHAS in self.transforms

    @property
    def discards_source_parameters(self) -> bool:
        return self.storage_policy in {
            WeightStoragePolicy.TRANSFER_SOURCE,
            WeightStoragePolicy.REUSE_SOURCE,
        }

    @property
    def reuses_source_storage(self) -> bool:
        return self.storage_policy is WeightStoragePolicy.REUSE_SOURCE

    @property
    def w4a16_weight_layout(self) -> str | None:
        if any(
            WeightPreparationTransform("w4a16_" + codec) in self.transforms
            for codec in (*BLOCK_CODECS, "prq2")
        ):
            return self.specs[0].source_format
        if WeightPreparationTransform.W4A16_TRELLIS in self.transforms:
            return "trellis_t256"
        if WeightPreparationTransform.W4A16_NATIVE in self.transforms:
            return "modelopt"
        if WeightPreparationTransform.W4A16_PACKED in self.transforms:
            return "packed"
        return None

    @property
    def w4a8_weight_layout(self) -> str | None:
        """Kernel weight-layout string for the w4a8_mx recipe, if planned."""

        if WeightPreparationTransform.W4A8_TRELLIS in self.transforms:
            return "trellis_t256"
        if WeightPreparationTransform.W4A8_QMMA in self.transforms:
            return "qmma_repacked"
        return None

    @property
    def w4a16_scale_format(self) -> str | None:
        if self.w4a16_weight_layout is None:
            return None
        if self.w4a16_compressed_scales:
            return "e4m3_k16_csf"
        if self.specs[0].source_format == "prq2" and "nvfp4" in self.quant_modes:
            # A4 plans (with or without an A16 cutoff) use the row-major A4
            # planes; the A16 route reads them too (no paired-row copy).
            w2g64 = self.specs[0].source_weight_scale is ScaleEncoding.PRQ2_G128_W2G64
            # P3 G32/G16 (P3_B32/B16): row planes with one scale per 32/16 weights.
            if self.prq_codec == "p3" and self.specs[0].source_weight_scale in {
                ScaleEncoding.PRQ2_G32,
                ScaleEncoding.PRQ2_G16,
            }:
                return self.specs[0].source_weight_scale.value.replace(
                    "prq2_g", "prq3_r"
                )
            # P1 (any codebook): prq1[_<codebook>]_r128[_w2g64], _r32 or _r16 row
            # planes (P1_B32/B16 at FC1 and FC2 G32/G16).
            if self.prq_codec == "p1":
                small = {ScaleEncoding.PRQ2_G32: 32, ScaleEncoding.PRQ2_G16: 16}
                group = small.get(self.specs[0].source_weight_scale, 128)
                from b12x._lib.prq_codec import p1_rows_scale_format

                return p1_rows_scale_format(self.p1_codebook, w2g64, group)
            if self.prq_codec == "p3":
                return "prq3_r128_w2g64" if w2g64 else "prq3_r128"
            # P2 G32/G16 (P2_B32/B16): row planes with one scale per 32/16 weights.
            if self.specs[0].source_weight_scale in {
                ScaleEncoding.PRQ2_G32,
                ScaleEncoding.PRQ2_G16,
            }:
                return self.specs[0].source_weight_scale.value.replace("_g", "_r")
            if w2g64:
                return "prq2_r128_w2g64"
            return "prq2_r128"
        return self.specs[0].source_weight_scale.value

    def required_weight_layout(self, quant_mode: str) -> PreparedWeightLayout | None:
        """Return a fixed load-time layout for ``quant_mode``, if it has one.

        Source-native NVFP4 recipes deliberately return ``None`` because their
        direct and tensor-core regimes consume two zero-copy views of the same
        allocation.  The execution lowering chooses between those views.
        """

        quant_mode = str(quant_mode).lower()
        if quant_mode not in self.quant_modes:
            raise ValueError(
                f"quant_mode={quant_mode!r} is absent from this preparation plan"
            )
        if quant_mode == "nvfp4" and self.specs[0].source_format == "prq2":
            return PreparedWeightLayout.PRQ2_COMPACT
        if quant_mode == "w4a16":
            if any(
                WeightPreparationTransform("w4a16_" + codec) in self.transforms
                for codec in (*BLOCK_CODECS, "prq2")
            ):
                return PreparedWeightLayout(self.specs[0].source_format + "_compact")
            if WeightPreparationTransform.W4A16_TRELLIS in self.transforms:
                return PreparedWeightLayout.TRELLIS_NATIVE
            return (
                PreparedWeightLayout.SOURCE_NATIVE
                if WeightPreparationTransform.W4A16_NATIVE in self.transforms
                else PreparedWeightLayout.MMA_PACKED
            )
        if quant_mode == "w4a8_mx":
            if WeightPreparationTransform.W4A8_TRELLIS in self.transforms:
                return PreparedWeightLayout.TRELLIS_NATIVE
            return PreparedWeightLayout.QMMA_REPACKED
        if quant_mode == "w6a8_mx":
            # Packed MX-FP6 codes are consumed as-is; only scales are
            # swizzled into a separate MMA_PACKED allocation.
            return PreparedWeightLayout.SOURCE_NATIVE
        if quant_mode == "w8a8_mx":
            # Raw E4M3 weight bytes are consumed as-is; only the UE8M0 K/32
            # scales are swizzled into a separate MMA_PACKED allocation.
            return PreparedWeightLayout.SOURCE_NATIVE
        return None

    def supports(
        self,
        *,
        quant_mode: str,
        execution: "MoEExecutionPlan",
    ) -> bool:
        quant_mode = str(quant_mode).lower()
        if quant_mode not in self.quant_modes:
            return False
        required = self.required_weight_layout(quant_mode)
        if required is not None:
            return execution.weight_layout is required
        return execution.weight_layout in {
            PreparedWeightLayout.SOURCE_NATIVE,
            PreparedWeightLayout.MMA_VIEW,
        }


@dataclass(frozen=True, kw_only=True)
class MoEExecutionPlan:
    """A lowering of :class:`MoESpec` onto one concrete execution regime."""

    regime: MoERegime
    route_layout: RouteLayout
    work_availability: WorkAvailability
    scheduler: WorkScheduler
    graph_partition: GraphPartition
    gemm_engine: GemmEngine
    weight_layout: PreparedWeightLayout
    reduction: OutputReduction
    tile_m: int | None = None
    tile_n: int | None = None
    route_block_rows: int | None = None

    def __post_init__(self) -> None:
        for name, enum_type in (
            ("regime", MoERegime),
            ("route_layout", RouteLayout),
            ("work_availability", WorkAvailability),
            ("scheduler", WorkScheduler),
            ("graph_partition", GraphPartition),
            ("gemm_engine", GemmEngine),
            ("weight_layout", PreparedWeightLayout),
            ("reduction", OutputReduction),
        ):
            object.__setattr__(self, name, enum_type(getattr(self, name)))
        if self.work_availability is WorkAvailability.STREAMING:
            if self.scheduler is not WorkScheduler.READY_QUEUE:
                raise ValueError("streaming work requires a readiness-aware scheduler")
        elif self.scheduler is WorkScheduler.READY_QUEUE:
            raise ValueError("ready_queue is only valid for streaming work")
        if self.scheduler is WorkScheduler.ATOMIC_QUEUE:
            if self.work_availability is not WorkAvailability.PRECOMPUTED:
                raise ValueError("atomic_queue is only valid for precomputed work")
        if self.route_layout is RouteLayout.APPEND_ONLY_EXPERT:
            if self.work_availability not in {
                WorkAvailability.PRECOMPUTED,
                WorkAvailability.STREAMING,
            }:
                raise ValueError(
                    "append-only expert routing must materialize or stream work"
                )
        if self.route_layout is RouteLayout.SORTED_PADDED_EXPERT:
            if self.work_availability is not WorkAvailability.PRECOMPUTED:
                raise ValueError(
                    "sorted/padded routes must be materialized before compute"
                )
        for name, value in (
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("route_block_rows", self.route_block_rows),
        ):
            if value is not None and int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

    @property
    def work_is_streamed(self) -> bool:
        return self.work_availability is WorkAvailability.STREAMING

    @property
    def grid_addressable(self) -> bool:
        """Whether all compute work is knowable without waiting in-kernel."""

        return self.work_availability in {
            WorkAvailability.INLINE,
            WorkAvailability.PRECOMPUTED,
        }

    @property
    def uses_explicit_task_queue(self) -> bool:
        return self.scheduler in {
            WorkScheduler.ATOMIC_QUEUE,
            WorkScheduler.READY_QUEUE,
        }


def _prq2_k2_alignment(spec) -> int:
    """Required I (FC2 K) alignment of a PRQ2 A4 spec: 64 (the A4 kernels, and the
    A16 route of an A4 plan, read K64 slices; G128 FC2 rows with I % 128 == 64
    have a partial last group and run in the fused W4A16 loop). A pure A16 plan on
    the paired layout still needs I % 128 (prepare_prq2_moe_weights)."""
    del spec
    return 64


def _prq2_h_alignment(spec) -> int:
    """Required H alignment: FC2 G64 runs A16 on N256 FC2 tiles (H % 256). H is
    also the FC2 N, and the A4 FC2 tiles are 128 wide, so H % 128 otherwise."""
    return 256 if spec.source_weight_scale is ScaleEncoding.PRQ2_G128_W2G64 else 128


def make_moe_spec(
    *,
    quant_mode: str,
    source_format: str,
    activation: str,
    io_dtype: str,
    w13_layout: str,
    apply_router_weight_on_input: bool = False,
    prq2_group_size: int | None = None,
    prq2_w2_group_size: int | None = None,
) -> MoESpec:
    """Build the canonical numeric contract for a normalized public request."""

    quant_mode = str(quant_mode).lower()
    source_format = str(source_format).lower()
    validate_moe_source_quant(
        source_format=source_format,
        quant_mode=quant_mode,
    )

    if source_format == "prq2":
        group = 128 if prq2_group_size is None else prq2_group_size
        from b12x._lib.prq_codec import PRQ_GROUP_SIZES

        if type(group) is not int or group not in PRQ_GROUP_SIZES:
            raise ValueError("PRQ2 scale group must be 16, 32, 64, or 128")
        w2_group = group if prq2_w2_group_size is None else prq2_w2_group_size
        if w2_group != group and (group, w2_group) != (128, 64):
            raise ValueError("PRQ2 FC2 scale group must equal G, or be 64 with G128")
        source_scale = ScaleEncoding(
            f"prq2_g{group}" + ("" if w2_group == group else f"_w2g{w2_group}")
        )
    elif source_format in BLOCK_CODECS:
        source_scale = ScaleEncoding(source_format)
    elif source_format in _TRELLIS_SOURCE_FORMATS:
        # Trellis stores codebook indices without a per-weight scale grid. The
        # W4A16 ABI still carries a four-byte dummy E4M3 K/32 scale pointer.
        source_scale = ScaleEncoding.E4M3_K32
    elif source_format in ("fp4_e8m0_k32", "mxfp6_e2m3", "mxfp8_e8m0_k32"):
        source_scale = ScaleEncoding.E8M0_K32
    else:
        source_scale = ScaleEncoding.E4M3_K16
    if quant_mode == "w4a16":
        activation_encoding = OperandEncoding.BF16
        activation_scale = None
        weight_scale = source_scale
    elif quant_mode == "nvfp4":
        activation_encoding = OperandEncoding.FP4_E2M1
        activation_scale = ScaleEncoding.E4M3_K16
        weight_scale = ScaleEncoding.E4M3_K16
    elif quant_mode in ("w4a8_mx", "w6a8_mx", "w8a8_mx"):
        activation_encoding = OperandEncoding.MXFP8_E4M3
        activation_scale = ScaleEncoding.E8M0_K32
        weight_scale = ScaleEncoding.E8M0_K32
    else:
        activation_encoding = OperandEncoding.MXFP8_E4M3
        activation_scale = ScaleEncoding.E8M0_K32
        weight_scale = ScaleEncoding.E8M0_K32_X_E4M3_K16_RESIDUAL

    return MoESpec(
        quant_mode=quant_mode,
        source_format=source_format,
        activation=str(activation),
        io_dtype=str(io_dtype),
        activation_encoding=activation_encoding,
        activation_scale=activation_scale,
        weight_encoding=(
            OperandEncoding(source_format)
            if source_format in (*BLOCK_CODECS, "prq2")
            else OperandEncoding.FP6_E2M3
            if quant_mode == "w6a8_mx"
            else OperandEncoding.MXFP8_E4M3
            if quant_mode == "w8a8_mx"
            else OperandEncoding.FP4_E2M1
        ),
        source_weight_scale=source_scale,
        weight_scale=weight_scale,
        w13_layout=str(w13_layout),
        apply_router_weight_on_input=bool(apply_router_weight_on_input),
    )


def plan_moe_weight_preparation(
    specs: MoESpec | Iterable[MoESpec],
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    w4a16_layout: PreparedWeightLayout | str | None = None,
    trellis_bits: int | None = None,
    trellis_tile_config: tuple[int, int, int, int] | None = None,
    intermediate_hadamard: bool | None = None,
    trellis_codebook: str | None = None,
    trellis_rate_granularity: str | None = None,
    trellis_pair_kinds: Iterable[str] | None = None,
    intermediate_hadamard_blocks: tuple[int, int] | None = None,
) -> MoEWeightPreparationPlan:
    """Choose the minimal representation set for the requested recipes.

    Shared NVFP4 recipes retain native weights and scales; uniform W4A16 uses
    the packed MMA representation. Compact E8M0 K tails stay native. An
    explicit ``w4a16_layout`` is a development/deployment override, not an
    adapter-side reimplementation of the policy.
    """

    if isinstance(specs, MoESpec):
        normalized_specs = (specs,)
    else:
        normalized_specs = tuple(specs)
    if not normalized_specs:
        raise ValueError("weight preparation requires at least one MoE spec")
    num_experts = int(num_experts)
    hidden_size = int(hidden_size)
    intermediate_size = int(intermediate_size)
    for name, value in (
        ("num_experts", num_experts),
        ("hidden_size", hidden_size),
        ("intermediate_size", intermediate_size),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")

    source_format = normalized_specs[0].source_format
    requested_w4a16_layout = (
        None if w4a16_layout is None else PreparedWeightLayout(w4a16_layout)
    )
    if requested_w4a16_layout not in {
        None,
        PreparedWeightLayout.SOURCE_NATIVE,
        PreparedWeightLayout.MMA_PACKED,
        PreparedWeightLayout.TRELLIS_NATIVE,
        PreparedWeightLayout.IQ2_XS_COMPACT,
        PreparedWeightLayout.IQ2_XXS_COMPACT,
        PreparedWeightLayout.Q8_0_COMPACT,
        PreparedWeightLayout.PRQ2_COMPACT,
    }:
        raise ValueError(
            "W4A16 preparation requires source_native, mma_packed, or "
            "trellis_native layout"
        )
    if (
        requested_w4a16_layout is PreparedWeightLayout.TRELLIS_NATIVE
        and source_format not in _TRELLIS_SOURCE_FORMATS
    ):
        raise ValueError("trellis_native layout requires a trellis source format")

    for codec in (*BLOCK_CODECS, "prq2"):
        if (
            requested_w4a16_layout is PreparedWeightLayout(codec + "_compact")
            and source_format != codec
        ):
            raise ValueError(
                f"{codec}_compact packing requires {codec.upper()} weights"
            )

    transforms: set[WeightPreparationTransform] = set()
    weight_layouts: set[PreparedWeightLayout] = set()
    scale_layouts: set[PreparedScaleLayout] = set()
    source_recipe_selected = source_format != "prq2" and bool(
        {"nvfp4", "w4a8_nvfp4"} & {spec.quant_mode for spec in normalized_specs}
    )
    # The A16 route of a PRQ2 A4 plan reads the A4 row planes (I % 64 suffices).
    prq2_row_planes = source_format == "prq2" and any(
        spec.quant_mode == "nvfp4" for spec in normalized_specs
    )
    for spec in normalized_specs:
        if spec.source_format != source_format:
            raise ValueError("all preparation specs must share one source format")
        if spec.quant_mode == "nvfp4" and source_format == "prq2":
            if (
                spec.io_dtype != "bfloat16"
                or spec.activation not in {"relu2", "silu", "gelu_tanh"}
                or spec.source_weight_scale
                not in {
                    ScaleEncoding.PRQ2_G128,
                    ScaleEncoding.PRQ2_G128_W2G64,
                    ScaleEncoding.PRQ2_G32,
                    ScaleEncoding.PRQ2_G16,
                }
            ):
                raise ValueError(
                    "PRQ2 A4 requires BF16 I/O, ReLU², SiLU, or GELU-tanh, and G128 "
                    "(or G32/G16)"
                )
            # The A4 paths run the I % 128 == 64 tail only for gated FC1 (the
            # fused loop has no N-tile tail; the dynamic kernel takes the tail
            # for gated activations only), so ReLU2 keeps I % 128.
            k2_alignment = (
                128 if spec.activation == "relu2" else _prq2_k2_alignment(spec)
            )
            if (
                hidden_size % _prq2_h_alignment(spec)
                or intermediate_size % k2_alignment
            ):
                raise ValueError(
                    "PRQ2 A4 requires H divisible by 128 and I by 64 (FC2 G64: H by 256; ReLU2: I divisible by 128)"
                )
            # At I = 64 the G64 and G128 FC2 scales have the same single group, so
            # the dynamic launch cannot tell FC2 G64 from G128.
            if (
                spec.source_weight_scale
                in {
                    ScaleEncoding.PRQ2_G128_W2G64,
                    ScaleEncoding.PRQ2_G32,
                    ScaleEncoding.PRQ2_G16,
                }
                and intermediate_size < 128
            ):
                raise ValueError("PRQ2 FC2 scale groups 64, 32 and 16 require I >= 128")
            transforms.add(WeightPreparationTransform.W4A16_PRQ2)
            weight_layouts.add(PreparedWeightLayout.PRQ2_COMPACT)
            scale_layouts.add(PreparedScaleLayout.RUNTIME_ALPHA)
            continue
        if spec.quant_mode in {"nvfp4", "w4a8_nvfp4"}:
            transforms.add(WeightPreparationTransform.RUNTIME_ALPHAS)
            # One source allocation supplies both direct-micro and dynamic MMA
            # views; these are execution contracts, not duplicate byte copies.
            weight_layouts.update(
                {PreparedWeightLayout.SOURCE_NATIVE, PreparedWeightLayout.MMA_VIEW}
            )
            scale_layouts.update(
                {
                    PreparedScaleLayout.SOURCE_NATIVE,
                    PreparedScaleLayout.RUNTIME_ALPHA,
                }
            )
            continue
        if spec.quant_mode == "w4a8_mx":
            if spec.activation not in {"silu", "situ"}:
                raise ValueError("W4A8-MX preparation currently requires silu or situ")
            if source_format in _TRELLIS_SOURCE_FORMATS:
                # Trellis payloads stay source-native (fully scaled E4M3
                # after in-kernel decode; identity weight block scales).
                # The w4a8 trellis kernels window K and I in 16s and run
                # the 128-wide activation boundary per intermediate chunk.
                if (
                    trellis_codebook is not None
                    and str(trellis_codebook).lower() != "lut_e4m3"
                ):
                    raise ValueError(
                        "W4A8-MX Trellis execution requires the lut_e4m3 codebook"
                    )
                if (
                    trellis_rate_granularity is not None
                    and str(trellis_rate_granularity).lower() != "uniform"
                ):
                    # The W4A8 kernels decode one compile-time rate for the
                    # whole payload; the mixed-rate pair machinery is
                    # W4A16-only.
                    raise ValueError(
                        "W4A8-MX trellis execution supports only "
                        "uniform-rate profiles; mixed-rate profiles "
                        "require quant_mode='w4a16'"
                    )
                if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
                    raise ValueError(
                        "W4A8-MX trellis execution requires hidden_size % "
                        "128 == 0 and intermediate_size % 128 == 0"
                    )
                transforms.add(WeightPreparationTransform.W4A8_TRELLIS)
                weight_layouts.add(PreparedWeightLayout.TRELLIS_NATIVE)
                scale_layouts.add(PreparedScaleLayout.SOURCE_NATIVE)
                continue
            if hidden_size % 256 != 0 or intermediate_size % 32 != 0:
                raise ValueError(
                    "W4A8-MX requires hidden_size % 256 == 0 and "
                    "intermediate_size % 32 == 0"
                )
            transforms.add(WeightPreparationTransform.W4A8_QMMA)
            weight_layouts.add(PreparedWeightLayout.QMMA_REPACKED)
            scale_layouts.add(PreparedScaleLayout.QMMA_SFB)
            continue
        if spec.quant_mode == "w6a8_mx":
            if spec.activation != "silu":
                raise ValueError("W6A8-MXFP6 preparation currently requires silu")
            # The MX-FP6 kernel streams 128-wide K tiles of 3:4 packed codes;
            # both GEMM K extents (hidden for FC1, intermediate for FC2) must
            # be 128-aligned.
            if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
                raise ValueError(
                    "W6A8-MXFP6 preparation requires hidden_size % 128 == 0 "
                    "and intermediate_size % 128 == 0"
                )
            # Packed FP6 codes stay source-native; UE8M0 scales are swizzled
            # into the MMA layout and per-expert alphas are derived from the
            # checkpoint's *_weight_scale_2 globals.
            transforms.add(WeightPreparationTransform.W6A8_MXFP6)
            weight_layouts.add(PreparedWeightLayout.SOURCE_NATIVE)
            scale_layouts.update(
                {
                    PreparedScaleLayout.MMA_PACKED,
                    PreparedScaleLayout.RUNTIME_ALPHA,
                }
            )
            continue
        if spec.quant_mode == "w8a8_mx":
            if spec.activation != "silu":
                raise ValueError("W8A8-MXFP8 preparation requires silu")
            # FC1 streams 128-wide K tiles over hidden (one E4M3 byte per
            # element), so hidden must be 128-aligned.  The intermediate is
            # the FC2 K extent and the FC1 N extent: FC2 needs whole UE8M0
            # K/32 blocks, and non-128 FC1 halves use independent up/gate
            # TMA descriptors whose tail tile is zero-filled by TMA.
            if hidden_size % 128 != 0 or intermediate_size % 32 != 0:
                raise ValueError(
                    "W8A8-MXFP8 preparation requires hidden_size % 128 == 0 "
                    "and intermediate_size % 32 == 0"
                )
            # Weight bytes are preserved losslessly (no FP4/FP6 requantization);
            # UE8M0 scales are swizzled into the MMA layout and per-expert
            # alphas are derived from the checkpoint's *_weight_scale_2 globals.
            transforms.add(WeightPreparationTransform.W8A8_MXFP8)
            weight_layouts.add(PreparedWeightLayout.SOURCE_NATIVE)
            scale_layouts.update(
                {
                    PreparedScaleLayout.MMA_PACKED,
                    PreparedScaleLayout.RUNTIME_ALPHA,
                }
            )
            continue
        if spec.quant_mode == "w4a16":
            if source_format == "prq2":
                if spec.io_dtype != "bfloat16" or spec.activation not in {
                    "relu2",
                    "silu",
                    "gelu_tanh",
                }:
                    raise ValueError(
                        "PRQ2 requires BF16 A16 with ReLU², SiLU, or GELU-tanh"
                    )
                # A16 plans keep the K128 rules of the paired layout; the A16
                # route of an A4 plan (row planes) and FC2 G64 / G32 / G16 take
                # I % 64 (FC2 G64: H % 256).
                if hidden_size % (
                    256
                    if spec.source_weight_scale is ScaleEncoding.PRQ2_G128_W2G64
                    else 128
                ) or intermediate_size % (
                    # Row planes (A4 plans and their A16 route) take I % 64.
                    # Pure A16 plans use paired planes: I % 128 for every scale
                    # group (G128, G32, G16) and FC2 G64 needs A4 planes anyway.
                    64 if prq2_row_planes else 128
                ):
                    raise ValueError(
                        "PRQ2 requires H/I divisible by 128 (A4 row planes and their "
                        "A16 route: I by 64; FC2 G64: H by 256)"
                    )
                if requested_w4a16_layout not in {
                    None,
                    PreparedWeightLayout.PRQ2_COMPACT,
                }:
                    raise ValueError("PRQ2 requires prq2_compact packing")
                transforms.add(WeightPreparationTransform.W4A16_PRQ2)
                weight_layouts.add(PreparedWeightLayout.PRQ2_COMPACT)
                scale_layouts.add(PreparedScaleLayout.MMA_PACKED)
                continue
            if source_format in BLOCK_CODECS:
                if spec.io_dtype != "bfloat16" or spec.activation not in {
                    "silu",
                    "relu2",
                    "gelu_tanh",
                }:
                    raise ValueError(
                        "IQ2_XS requires BF16 A16 with SiLU, ReLU², or GELU-tanh"
                    )
                if hidden_size % max(
                    128, block_codec(source_format).block_weights
                ) or intermediate_size % max(
                    128, block_codec(source_format).block_weights
                ):
                    raise ValueError("IQ2_XS requires H/I divisible by 256")
                if requested_w4a16_layout not in {
                    None,
                    PreparedWeightLayout(source_format + "_compact"),
                }:
                    raise ValueError("IQ2_XS requires iq2_xs_compact packing")
                transforms.add(WeightPreparationTransform("w4a16_" + source_format))
                weight_layouts.add(PreparedWeightLayout(source_format + "_compact"))
                scale_layouts.add(PreparedScaleLayout.MMA_PACKED)
                continue
            if source_format in _TRELLIS_SOURCE_FORMATS:
                if spec.activation not in {"silu", "situ"}:
                    raise ValueError("Trellis W4A16 currently requires silu or situ")
                if requested_w4a16_layout not in {
                    None,
                    PreparedWeightLayout.TRELLIS_NATIVE,
                }:
                    raise ValueError("Trellis W4A16 requires trellis_native layout")
                transforms.add(WeightPreparationTransform.W4A16_TRELLIS)
                weight_layouts.add(PreparedWeightLayout.TRELLIS_NATIVE)
                scale_layouts.add(PreparedScaleLayout.SOURCE_NATIVE)
                continue
            layout = requested_w4a16_layout
            if layout is None:
                # The packed MMA kernels only have tile configs for
                # 128-aligned intermediate shards; the native path already
                # supports compact sub-32 tails (see
                # test_w4a16_e8m0_native_compact_tail_uses_ceil_scale_grid),
                # so route every non-128-aligned e8m0 shard through it
                # instead of failing at kernel-config time (e.g. 2048/TP6 =
                # 352, 3072/TP16 = 192).
                layout = (
                    PreparedWeightLayout.SOURCE_NATIVE
                    if (source_format == "modelopt_nvfp4" and source_recipe_selected)
                    or (
                        source_format == "fp4_e8m0_k32" and intermediate_size % 128 != 0
                    )
                    else PreparedWeightLayout.MMA_PACKED
                )
            if (
                source_format == "modelopt_nvfp4"
                and layout is PreparedWeightLayout.SOURCE_NATIVE
                and not source_recipe_selected
            ):
                raise ValueError(
                    "uniform NVFP4 W4A16 requires mma_packed storage; "
                    "select shared NVFP4 recipes for native A16 promotion"
                )
            if (
                source_format == "compressed_tensors"
                and layout is not PreparedWeightLayout.MMA_PACKED
            ):
                raise ValueError(
                    "CompressedTensors W4A16 requires the packed MMA layout"
                )
            transforms.add(
                WeightPreparationTransform.W4A16_NATIVE
                if layout is PreparedWeightLayout.SOURCE_NATIVE
                else WeightPreparationTransform.W4A16_PACKED
            )
            weight_layouts.add(layout)
            scale_layouts.add(
                PreparedScaleLayout.SOURCE_NATIVE
                if source_format == "modelopt_nvfp4"
                and layout is PreparedWeightLayout.SOURCE_NATIVE
                else PreparedScaleLayout.MMA_PACKED
            )
            continue
        raise ValueError(f"unsupported quant_mode {spec.quant_mode!r}")

    mutating = transforms & {
        WeightPreparationTransform.W4A16_PACKED,
        WeightPreparationTransform.W4A8_QMMA,
    }
    native_representation = (
        WeightPreparationTransform.W4A16_NATIVE in transforms
        or any(
            WeightPreparationTransform("w4a16_" + codec) in transforms
            for codec in (*BLOCK_CODECS, "prq2")
        )
        or WeightPreparationTransform.W4A16_TRELLIS in transforms
        or WeightPreparationTransform.W4A8_TRELLIS in transforms
        # W6A8-MXFP6 keeps the packed FP6 bytes unchanged and transfers
        # ownership to the prepared representation (swizzled scales replace
        # the source grids), mirroring the native W4A16 storage policy.
        or WeightPreparationTransform.W6A8_MXFP6 in transforms
        # W8A8-MXFP8 keeps the E4M3 weight bytes unchanged and transfers
        # ownership to the prepared representation, exactly like W6A8-MXFP6.
        or WeightPreparationTransform.W8A8_MXFP8 in transforms
    )
    if len(mutating) > 1:
        raise ValueError(
            "requested MoE recipes require multiple incompatible model-sized "
            "weight repacks; keeping both is not a supported serving policy"
        )
    if mutating and (source_recipe_selected or native_representation):
        raise ValueError(
            "requested MoE recipes require both source-native weights and a "
            "model-sized repack; choose a shared/native regime instead"
        )
    if source_recipe_selected:
        storage_policy = WeightStoragePolicy.KEEP_SOURCE
    elif native_representation:
        storage_policy = WeightStoragePolicy.TRANSFER_SOURCE
    elif mutating:
        storage_policy = WeightStoragePolicy.REUSE_SOURCE
    else:
        storage_policy = WeightStoragePolicy.KEEP_SOURCE

    if intermediate_hadamard is None:
        intermediate_hadamard = False
    return MoEWeightPreparationPlan(
        specs=normalized_specs,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        transforms=frozenset(transforms),
        weight_layouts=frozenset(weight_layouts),
        scale_layouts=frozenset(scale_layouts),
        storage_policy=storage_policy,
        trellis_bits=trellis_bits,
        trellis_tile_config=trellis_tile_config,
        intermediate_hadamard=intermediate_hadamard,
        trellis_codebook=trellis_codebook,
        trellis_rate_granularity=trellis_rate_granularity,
        trellis_pair_kinds=(
            None
            if trellis_pair_kinds is None
            else frozenset(str(kind) for kind in trellis_pair_kinds)
        ),
        intermediate_hadamard_blocks=intermediate_hadamard_blocks,
    )


def _gemm_engine_for_spec(spec: MoESpec) -> GemmEngine:
    """Select the GEMM engine that executes a MoE spec's operand encodings."""
    if spec.activation_encoding is OperandEncoding.BF16:
        return GemmEngine.W4A16_MMA
    if spec.activation_encoding is OperandEncoding.MXFP8_E4M3:
        if spec.weight_encoding is OperandEncoding.FP6_E2M3:
            # W6A8-MX: FP6 weights x FP8 activations on the mxf8f6f4 MMA.
            return GemmEngine.MXFP6_QMMA
        # W8A8-MX: E4M3 weights x E4M3 activations on the same
        # ``.kind::mxf8f6f4`` MMA, emitted natively by ``MmaMXF8Op``.
        return GemmEngine.MXFP8_QMMA
    return GemmEngine.NVFP4_MMA


def lower_moe_execution(
    spec: MoESpec,
    *,
    regime: MoERegime,
    tile_m: int | None = None,
    tile_n: int | None = None,
    route_block_rows: int | None = None,
    direct_routes: bool = False,
    deterministic_output: bool = False,
    scheduler: WorkScheduler | None = None,
    required_weight_layout: PreparedWeightLayout | str | None = None,
) -> MoEExecutionPlan:
    """Lower one semantic spec without coupling regime to precision.

    Activation precision does not select the scheduler: an MXFP8 activation
    spec can lower to either queue or persistent-grid ownership in the unified
    materialized kernel.
    """

    regime = MoERegime(regime)
    required_weight_layout = (
        None
        if required_weight_layout is None
        else PreparedWeightLayout(required_weight_layout)
    )
    if regime is MoERegime.DIRECT:
        return MoEExecutionPlan(
            regime=regime,
            route_layout=RouteLayout.DIRECT_TOPK,
            work_availability=WorkAvailability.INLINE,
            scheduler=WorkScheduler.DIRECT,
            graph_partition=GraphPartition.FUSED,
            gemm_engine=GemmEngine.DIRECT_DOT,
            weight_layout=(
                required_weight_layout or PreparedWeightLayout.SOURCE_NATIVE
            ),
            reduction=OutputReduction.FUSED_TOPK_SUM,
            tile_m=tile_m,
            tile_n=tile_n,
        )

    if regime is MoERegime.STREAMING_FUSED:
        engine = _gemm_engine_for_spec(spec)
        reduction = (
            OutputReduction.ROUTE_BUFFER_TOPK_SUM
            if deterministic_output
            else OutputReduction.ATOMIC_SCATTER
        )
        return MoEExecutionPlan(
            regime=regime,
            route_layout=RouteLayout.APPEND_ONLY_EXPERT,
            work_availability=WorkAvailability.STREAMING,
            scheduler=WorkScheduler.READY_QUEUE,
            graph_partition=GraphPartition.FUSED,
            gemm_engine=engine,
            weight_layout=required_weight_layout or PreparedWeightLayout.MMA_VIEW,
            reduction=reduction,
            tile_m=tile_m,
            tile_n=tile_n,
        )

    if regime is MoERegime.MATERIALIZED_FUSED:
        engine = _gemm_engine_for_spec(spec)
        resolved_scheduler = (
            WorkScheduler.ATOMIC_QUEUE
            if scheduler is None
            else WorkScheduler(scheduler)
        )
        if resolved_scheduler not in {
            WorkScheduler.PERSISTENT_GRID,
            WorkScheduler.ATOMIC_QUEUE,
        }:
            raise ValueError(
                "materialized_fused requires persistent_grid or atomic_queue"
            )
        reduction = (
            OutputReduction.ROUTE_BUFFER_TOPK_SUM
            if deterministic_output
            else OutputReduction.ATOMIC_SCATTER
        )
        if required_weight_layout is not None:
            weight_layout = required_weight_layout
        elif spec.quant_mode == "w4a8_mx":
            weight_layout = PreparedWeightLayout.QMMA_REPACKED
        elif spec.quant_mode in ("w6a8_mx", "w8a8_mx"):
            # Packed MX-FP6 codes and raw MXFP8 E4M3 codes are both consumed
            # source-native; the reduction regimes (atomic scatter,
            # route-buffer top-k sum when deterministic) are shared with
            # w4a8_mx above.
            weight_layout = PreparedWeightLayout.SOURCE_NATIVE
        else:
            weight_layout = PreparedWeightLayout.MMA_VIEW
        return MoEExecutionPlan(
            regime=regime,
            route_layout=RouteLayout.APPEND_ONLY_EXPERT,
            work_availability=WorkAvailability.PRECOMPUTED,
            scheduler=resolved_scheduler,
            graph_partition=GraphPartition.FUSED,
            gemm_engine=engine,
            weight_layout=weight_layout,
            reduction=reduction,
            tile_m=tile_m,
            tile_n=tile_n,
        )

    if regime is MoERegime.MATERIALIZED_PERSISTENT:
        engine = _gemm_engine_for_spec(spec)
        return MoEExecutionPlan(
            regime=regime,
            route_layout=(
                RouteLayout.DIRECT_TOPK
                if direct_routes
                else RouteLayout.SORTED_PADDED_EXPERT
            ),
            work_availability=WorkAvailability.PRECOMPUTED,
            scheduler=WorkScheduler.PERSISTENT_GRID,
            graph_partition=GraphPartition.FUSED,
            gemm_engine=engine,
            weight_layout=required_weight_layout or PreparedWeightLayout.MMA_PACKED,
            reduction=OutputReduction.SEPARATE_TOPK_SUM,
            tile_m=tile_m,
            tile_n=tile_n,
            route_block_rows=route_block_rows,
        )

    raise ValueError(f"unsupported MoE execution regime {regime!s}")


__all__ = [
    "GemmEngine",
    "GraphPartition",
    "MoEExecutionPlan",
    "MoERegime",
    "MoESpec",
    "OperandEncoding",
    "OutputReduction",
    "PreparedScaleLayout",
    "PreparedWeightLayout",
    "RouteLayout",
    "ScaleEncoding",
    "WorkAvailability",
    "WeightPreparationTransform",
    "WeightStoragePolicy",
    "WorkScheduler",
    "lower_moe_execution",
    "make_moe_spec",
    "MoEWeightPreparationPlan",
    "plan_moe_weight_preparation",
    "validate_moe_source_quant",
]
