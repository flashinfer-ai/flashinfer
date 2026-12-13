"""Configuration contract for fused-MoE decode preparation."""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS, block_codec
from b12x._lib.prq_codec import P1_ROWS_SCALE_FORMATS, split_p1_rows_scale_format

from dataclasses import dataclass, replace

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
    make_fixed_contract,
)


@dataclass(frozen=True)
class MoeDecodeQuery:
    """Numerical and lowering contract for a planned token capacity."""

    quant_mode: str
    quant_modes: tuple[str, ...]
    source_format: str
    activation: str
    io_dtype: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_tokens: int
    routed_rows: int
    route_num_experts: int | None
    route_logits_dtype: str | None
    apply_router_weight_on_input: bool
    collect_activation_amax: bool
    deterministic_output: bool | None
    swiglu_limit: object
    swiglu_alpha: object
    swiglu_beta: object
    w13_layout: str
    weight_layouts: tuple[str, ...]
    w4a16_weight_layout: str | None
    w4a16_scale_format: str | None
    w4a16_block_size_m: int | None
    fast_math: bool
    numerical_recipe: str | None
    controls: FrozenMapping
    shared_input_scales: bool = False
    nvfp4_inline_scales: bool = False
    # PRQ A4 prefill with W2-s block scales (PackedSource(prq_w2s=True)).
    prq_w2s: bool = False
    # PRQ A4 prefill with static activation scales (PackedSource(prq_static_input=True)).
    prq_static_input: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "prq_w2s": self.prq_w2s,
            "prq_static_input": self.prq_static_input,
            "activation": self.activation,
            "apply_router_weight_on_input": self.apply_router_weight_on_input,
            "collect_activation_amax": self.collect_activation_amax,
            "controls": self.controls.to_dict(),
            "shared_input_scales": self.shared_input_scales,
            "nvfp4_inline_scales": self.nvfp4_inline_scales,
            "deterministic_output": self.deterministic_output,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "io_dtype": self.io_dtype,
            "num_experts": self.num_experts,
            "num_tokens": self.num_tokens,
            "quant_mode": self.quant_mode,
            "quant_modes": self.quant_modes,
            "route_logits_dtype": self.route_logits_dtype,
            "route_num_experts": self.route_num_experts,
            "routed_rows": self.routed_rows,
            "source_format": self.source_format,
            "swiglu_alpha": self.swiglu_alpha,
            "swiglu_beta": self.swiglu_beta,
            "swiglu_limit": self.swiglu_limit,
            "numerical_recipe": self.numerical_recipe,
            "top_k": self.top_k,
            "w13_layout": self.w13_layout,
            "w4a16_scale_format": self.w4a16_scale_format,
            "w4a16_weight_layout": self.w4a16_weight_layout,
            "w4a16_block_size_m": self.w4a16_block_size_m,
            "fast_math": self.fast_math,
            "weight_layouts": self.weight_layouts,
        }


@dataclass(frozen=True)
class MoeDecodeConfig:
    backend: str
    route_planner: str
    max_active_clusters: int | None
    dynamic_tile_m: int | None = None
    dynamic_route_mode: str | None = None
    w4a16_route_mode: str | None = None
    nvfp4_share_input: bool = False
    nvfp4_materialize_intermediate: bool = False
    nvfp4_inline_scales: bool = False
    w4a16_tile_config: tuple[int, int, int, int] | None = None
    w4a16_block_size_m: int | None = None
    w4a16_pipeline_stages: int | None = None

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "MoeDecodeConfig":
        expected = {
            "backend",
            "dynamic_route_mode",
            "dynamic_tile_m",
            "max_active_clusters",
            "route_planner",
            "w4a16_route_mode",
            "nvfp4_share_input",
            "nvfp4_materialize_intermediate",
            "nvfp4_inline_scales",
            "w4a16_tile_config",
            "w4a16_block_size_m",
            "w4a16_pipeline_stages",
        }
        if set(payload) != expected:
            raise ValueError(
                "MoE decode config fields must be exactly "
                f"{sorted(expected)}; got {sorted(payload)}"
            )
        backend = payload["backend"]
        route_planner = payload["route_planner"]
        max_active_clusters = payload["max_active_clusters"]
        dynamic_tile_m = payload["dynamic_tile_m"]
        dynamic_route_mode = payload["dynamic_route_mode"]
        w4a16_route_mode = payload["w4a16_route_mode"]
        if not isinstance(backend, str) or not isinstance(route_planner, str):
            raise TypeError("MoE backend and route_planner must be strings")
        if max_active_clusters is not None and (
            not isinstance(max_active_clusters, int)
            or isinstance(max_active_clusters, bool)
        ):
            raise TypeError("max_active_clusters must be an integer or null")
        if dynamic_tile_m is not None and (
            not isinstance(dynamic_tile_m, int) or isinstance(dynamic_tile_m, bool)
        ):
            raise TypeError("dynamic_tile_m must be an integer or null")
        if dynamic_route_mode is not None and not isinstance(dynamic_route_mode, str):
            raise TypeError("dynamic_route_mode must be a string or null")
        if w4a16_route_mode is not None and not isinstance(w4a16_route_mode, str):
            raise TypeError("w4a16_route_mode must be a string or null")
        if any(
            type(payload[name]) is not bool
            for name in (
                "nvfp4_share_input",
                "nvfp4_materialize_intermediate",
                "nvfp4_inline_scales",
            )
        ):
            raise TypeError("NVFP4 lowering controls must be boolean")
        for name in ("w4a16_block_size_m", "w4a16_pipeline_stages"):
            if payload[name] is not None and type(payload[name]) is not int:
                raise TypeError(f"{name} must be an integer or null")
        tiles = payload["w4a16_tile_config"]
        if tiles is not None and (
            not isinstance(tiles, tuple)
            or len(tiles) != 4
            or any(type(value) is not int for value in tiles)
        ):
            raise TypeError(
                "w4a16_tile_config must contain FC1 K/N and FC2 K/N integers"
            )
        return cls(
            backend=backend,
            route_planner=route_planner,
            max_active_clusters=max_active_clusters,
            dynamic_tile_m=dynamic_tile_m,
            dynamic_route_mode=dynamic_route_mode,
            w4a16_route_mode=w4a16_route_mode,
            nvfp4_share_input=payload["nvfp4_share_input"],
            nvfp4_materialize_intermediate=payload["nvfp4_materialize_intermediate"],
            nvfp4_inline_scales=payload["nvfp4_inline_scales"],
            w4a16_tile_config=tiles,
            w4a16_block_size_m=payload["w4a16_block_size_m"],
            w4a16_pipeline_stages=payload["w4a16_pipeline_stages"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "route_planner": self.route_planner,
            "max_active_clusters": self.max_active_clusters,
            "dynamic_tile_m": self.dynamic_tile_m,
            "dynamic_route_mode": self.dynamic_route_mode,
            "w4a16_route_mode": self.w4a16_route_mode,
            "nvfp4_share_input": self.nvfp4_share_input,
            "nvfp4_materialize_intermediate": self.nvfp4_materialize_intermediate,
            "nvfp4_inline_scales": self.nvfp4_inline_scales,
            "w4a16_tile_config": self.w4a16_tile_config,
            "w4a16_block_size_m": self.w4a16_block_size_m,
            "w4a16_pipeline_stages": self.w4a16_pipeline_stages,
        }


# Each pair is (K, N). Both fused phases share a CTA, hence their thread
# counts must match; their tile shapes may differ. These are existing kernel
# geometries, independent of the codec's packed storage and live token count.
_BLOCK_MOE_TILES = ((128, 64), (64, 128), (128, 128), (64, 256))


def _validate_block_moe_launch(query, config):
    knobs = (
        config.w4a16_tile_config,
        config.w4a16_block_size_m,
        config.w4a16_pipeline_stages,
    )
    if all(value is None for value in knobs) or (
        getattr(query, "quant_mode", None) == "nvfp4"
        and prq2_a4_fused_selected(query, config)
    ):
        return  # the fused PRQ2 A4 loop validates its own knobs (_validate_prq2_a4_fused)
    if config.backend != "w4a16" or query.source_format not in (*BLOCK_CODECS, "prq2"):
        raise ValueError("W4A16 tile tuning requires a block-codec W4A16 query")
    if any(value is None for value in knobs):
        raise ValueError(
            "W4A16 tile, route-block and pipeline choices must be specified together"
        )
    tiles, block, stages = knobs
    if (
        not isinstance(tiles, tuple)
        or len(tiles) != 4
        or any(type(v) is not int for v in tiles)
    ):
        raise ValueError("W4A16 tile config must contain four integers")
    if type(block) is not int or block not in (8, 16, 32, 48, 64):
        raise ValueError("unsupported W4A16 route-block size")
    if type(stages) is not int or stages not in (2, 3, 4, 5):
        raise ValueError("unsupported W4A16 pipeline depth")
    if query.w4a16_block_size_m is not None and block != query.w4a16_block_size_m:
        raise ValueError("W4A16 tuning conflicts with the declared route-block size")
    if config.w4a16_route_mode == "direct" and block != 8:
        raise ValueError("direct block-codec routing requires an M8 route block")
    if tiles[:2] not in _BLOCK_MOE_TILES or tiles[2:] not in _BLOCK_MOE_TILES:
        raise ValueError("unsupported W4A16 tile geometry")
    if tiles[0] * tiles[1] != tiles[2] * tiles[3]:
        raise ValueError("fused W4A16 FC1/FC2 thread counts must match")
    from b12x.moe._shared.kernels.w4a16.kernel import (
        _candidate_tile_fits,
        _DEFAULT_MAX_SHARED_MEM,
        _prq3_ring_max_lag,
        _split_prq2_scale_format,
    )
    from b12x._lib.prq_codec import P3, p2_row_planes_max_stages

    from b12x.moe._shared.kernels.activations import is_gated_moe_activation

    fc1_n = query.intermediate_size * (
        2 if is_gated_moe_activation(query.activation) else 1
    )
    scale_format, p3 = _w4a16_tile_scale_format(query.w4a16_scale_format)
    formats = _split_prq2_scale_format(scale_format)
    if p3:
        for tile_k in (tiles[0], tiles[2]):
            if tile_k not in (64, 128) or stages - 1 > _prq3_ring_max_lag(
                P3.seed_bytes(tile_k) // 8
            ):
                raise ValueError(
                    "P3 W4A16 needs K64/K128 tiles within the seed-window stage limit"
                )
    if str(query.w4a16_scale_format).startswith("prq2_r"):  # P2 row planes
        for k, tile_k in (
            (query.hidden_size, tiles[0]),
            (query.intermediate_size, tiles[2]),
        ):
            if stages > p2_row_planes_max_stages(tile_k, k):
                raise ValueError(
                    "P2 row planes allow at most 128*4/tile_k + 1 pipeline stages "
                    "(128*4/tile_k with an odd K/64 count)"
                )
    for n, k, tile_k, tile_n, scale_format in (
        (fc1_n, query.hidden_size, *tiles[:2], formats[0]),
        (query.hidden_size, query.intermediate_size, *tiles[2:], formats[1]),
    ):
        if not _candidate_tile_fits(
            problem_n=n,
            problem_k=k,
            cta_m_blocks=(block + 15) // 16,
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=tile_n * tile_k // 64,
            max_shared_mem=_DEFAULT_MAX_SHARED_MEM - 512,
            scale_format=scale_format,
            weight_layout=query.source_format,
            uses_m_block_8=block == 8,
            pipeline_stages=stages,
        ):
            raise ValueError(
                "W4A16 tile/pipeline exceeds geometry or shared-memory limits"
            )


def _w4a16_tile_scale_format(scale_format: str | None) -> tuple[str, bool]:
    """Scale format whose tile rules apply to an explicit W4A16 tile/pipeline
    choice, and whether it is P3. P1/P3 row planes (prq1_/prq3_r128[_w2g64]) use
    the prq2_r128[_w2g64] rules, as compile_w4a16_fused_moe maps them; P3 adds
    its own seed-window stage limit (_prq3_ring_max_lag)."""
    scale_format = split_p1_rows_scale_format(scale_format or "e4m3_k16")[1]
    if scale_format.startswith(("prq1_", "prq3_")):
        return "prq2_" + scale_format[5:], scale_format.startswith("prq3_")
    return scale_format, False


def _validate_query(query: MoeDecodeQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, MoeDecodeQuery):
        raise TypeError("query must be MoeDecodeQuery")
    if not isinstance(query.controls, FrozenMapping):
        raise TypeError("MoE controls must be frozen declaration metadata")
    if query.controls.get("trellis_decode_table", "auto") not in {
        "auto",
        "compact",
        "full",
    }:
        raise ValueError("trellis decode table must be auto, compact, or full")
    if query.io_dtype not in {"bfloat16", "float16"}:
        raise TypeError("MoE I/O dtype must be bfloat16 or float16")
    if query.route_logits_dtype not in {None, "float16", "bfloat16", "float32"}:
        raise TypeError("MoE router logits dtype is unsupported")
    if query.numerical_recipe is not None and not isinstance(
        query.numerical_recipe, str
    ):
        raise TypeError("MoE numerical_recipe must be a string or null")
    if type(query.shared_input_scales) is not bool:
        raise TypeError("shared_input_scales must be boolean")
    if type(query.nvfp4_inline_scales) is not bool:
        raise TypeError("nvfp4_inline_scales must be boolean")
    if not query.weight_layouts:
        raise ValueError("MoE query requires declared weight layouts")


def _nvfp4_query(query):
    return query.quant_mode in {"nvfp4", "nvfp4_auto"} or (
        query.quant_mode == "multi" and "nvfp4" in query.quant_modes
    )


def _nvfp4_inline_eligible(query, config):
    """Shared-slot reconstruction needs prepared planes and fused A4 execution."""
    tile = query.controls.get("dynamic_tile_mn")
    return bool(
        query.nvfp4_inline_scales
        and _nvfp4_query(query)
        and config.backend == "dynamic"
        and not config.nvfp4_materialize_intermediate
        and query.activation == "silu"
        and query.hidden_size % 128 == 0
        and query.intermediate_size % 64 == 0
        and (tile is None or tuple(tile)[1] == 128)
    )


def _compact_w4a8_query(query):
    return (
        query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 64
    )


def _repacked_w4a8_decode_query(query):
    from ._impl import SITU, _W4A8_DECODE_MAX_ROUTED_ROWS

    return (
        query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 0
        and query.activation in {"silu", SITU}
        and 0 < query.routed_rows <= _W4A8_DECODE_MAX_ROUTED_ROWS
        and not query.deterministic_output
        and query.controls.get("dynamic_work_source") != "ready_queue"
    )


# Staged prefill accepts 1 to 131072 tokens. The compiled program does not depend on
# M, so a staged capacity plan (for example M4096) also runs its short inputs.
_PRQ2_STAGED_PREFILL_MAX_TOKENS = 131072


def _prq2_staged_prefill_tokens(num_tokens) -> bool:
    return 1 <= int(num_tokens) <= _PRQ2_STAGED_PREFILL_MAX_TOKENS


def _prq2_staged_prefill_geometry(
    num_experts, hidden_size, intermediate_size, top_k
) -> bool:
    """True for a Nemotron-H MoE geometry that the staged ReLU2 prefill admits."""
    return (
        int(hidden_size) == 1024
        and (int(num_experts), int(intermediate_size), int(top_k))
        in _PRQ2_STAGED_PREFILL_SHAPES
    )


# Explicit staged-prefill shapes (num_experts, intermediate, top_k) of Nemotron-H
# MoE layers with a 1024-wide MoE latent: one list at top-k 9, one at top-k 22,
# and the E512/I2688 top-22 shape (512, 2688) plus its I-padded (512, 2816) form
# (I % 256 == 0, the layout of the paired IQ2 checkpoint). Each entry is qualified
# at its own top-k: the staged phases take top-k as a launch argument, but the
# fixed-order route sum (W4A16TopKSumKernel) unrolls it.
_PRQ2_STAGED_PREFILL_SHAPES = frozenset(
    {
        (e, i, 22)
        for e, i in (
            (256, 1280),
            (256, 1536),
            (256, 2048),
            (256, 2304),
            (256, 2560),
            (320, 2048),
            (320, 2304),
            (320, 2560),
            (384, 2048),
            (384, 2304),
            (384, 2560),
            (448, 2304),
            (448, 2560),
            (512, 2304),
            (512, 2560),
            (512, 2688),  # the E512/I2688 top-22 shape
            (512, 2816),  # E512/I2688 with I padded to a multiple of 256
        )
    }
    | {
        (e, i, 9)
        for e, i in (
            (240, 1536),
            (240, 2048),
            (240, 2304),
            (304, 2048),
            (304, 2304),
            (304, 2560),
            (368, 2048),
            (368, 2304),
            (368, 2560),
            (432, 2304),
            (432, 2560),
            (496, 2560),
        )
    }
)
_PRQ2_STAGED_PREFILL_TOP_K = frozenset(k for _, _, k in _PRQ2_STAGED_PREFILL_SHAPES)


# Gated (SwiGLU, GeGLU) staged shapes (experts, hidden, intermediate, top-k) that
# admit the fixed-order route sum: Gemma 4 26B-A4B (I 704 padded to 768),
# an E512/I640 model, an E384/I2304 model. The atomic route sum has no shape list.
_PRQ2_GATED_STAGED_SHAPES = frozenset(
    {
        (128, 2816, 768, 8),
        # Gemma 4 at the true I 704 with FC2 G64.
        (128, 2816, 704, 8),
        (512, 2560, 640, 10),
        (384, 5120, 2304, 6),
    }
)


# PRQ2 A4 prefill at the gated staged shapes runs the staged phases by default
# from this many tokens (deterministic output only, as the shapes admit).
_PRQ2_GATED_STAGED_MIN_TOKENS = 8


def prq2_a4_fused_selected(query, config) -> bool:
    """PRQ2 A4 in the fused W4A16 loop: backend "w4a16" on an NVFP4 PRQ2 query
    (the W4A16 kernel with NVFP4 activations, kernel.py prq2_a4)."""
    return bool(
        config.backend == "w4a16"
        and query.source_format == "prq2"
        and query.quant_mode == "nvfp4"
    )


# Largest token capacity of the fused PRQ2 A4 loop: the workspace planners size
# its FC1 scratch (NVFP4 input rows) for at most this many tokens.
_PRQ2_A4_FUSED_MAX_TOKENS = 1024


def _validate_prq2_a4_fused(query, config) -> None:
    if int(query.num_tokens) > _PRQ2_A4_FUSED_MAX_TOKENS:
        raise ValueError(
            f"fused PRQ2 A4 supports at most {_PRQ2_A4_FUSED_MAX_TOKENS} tokens, "
            f"got {int(query.num_tokens)}"
        )
    if not (
        config.w4a16_route_mode == "packed"
        and config.w4a16_tile_config is None
        and config.w4a16_pipeline_stages is None
        and config.w4a16_block_size_m in (None, 8, 16)
        and query.activation in {"relu2", "silu", "gelu_tanh"}
        and query.swiglu_limit is None
        and query.w4a16_scale_format
        in (
            "prq2_r128",
            "prq2_r128_w2g64",
            "prq2_r32",
            "prq2_r16",
            *P1_ROWS_SCALE_FORMATS,  # prq1[_<codebook>]_r128[_w2g64], _r32, _r16
            "prq3_r128",
            "prq3_r128_w2g64",
            "prq3_r32",
            "prq3_r16",
        )
        and query.io_dtype == "bfloat16"
        and not query.apply_router_weight_on_input
        and not query.collect_activation_amax
    ):
        raise ValueError(
            "fused PRQ2 A4 needs packed routes, the default tile, M8 or M16 route blocks, "
            "ReLU2, plain SiLU or GELU-tanh, BF16 inputs, PRQ row planes (P1, P2 or P3 "
            "at G128 with FC2 G128/G64, or G32/G16), and no router-weight input "
            "scaling or activation amax"
        )


# Row formats whose A4 kernels read K64 slices (I % 64 == 0 suffices) and that have
# no micro kernel: FC2 G64 of every codec, and P2 G32/G16 (P2_B32/B16).
_PRQ_K64_SCALE_FORMATS = (
    "prq2_r128_w2g64",
    *(f for f in P1_ROWS_SCALE_FORMATS if f.endswith("_w2g64")),
    "prq3_r128_w2g64",
    "prq2_r32",
    "prq2_r16",
    "prq3_r32",
    "prq3_r16",
    # P1 G32/G16 (P1_B32/B16, any codebook): the staged phases read P1 rows as
    # K64 halves.
    *(
        f
        for f, (_, rows) in P1_ROWS_SCALE_FORMATS.items()
        if rows in ("prq1_r32", "prq1_r16")
    ),
)


def _prq_fused_only(query) -> bool:
    """PRQ2 A4 K tail that only the fused W4A16 loop reads: FC2 I % 128 == 64 with
    G128 FC2 rows (a partial last G128 group)."""
    return bool(
        query.source_format == "prq2"
        and query.quant_mode == "nvfp4"
        and query.intermediate_size % 128
        and query.w4a16_scale_format not in _PRQ_K64_SCALE_FORMATS
    )


def _prq_staged_only_format(query) -> bool:
    """P1 (PRQ1), P3 (PRQ3) or P2 G32/G16 rows: outside the fused W4A16 loop,
    only the staged phases decode them in A4."""
    return str(query.w4a16_scale_format or "").startswith(
        ("prq1_", "prq3_", "prq2_r32", "prq2_r16")
    )


def _prq_staged_phases_selected(query) -> bool:
    """The default policy (_default_config) runs this NVFP4 query in the staged
    phases: a staged default that the materialization rules and controls admit."""
    if not (_prq2_gated_staged_default(query) or _prq1_relu2_staged_default(query)):
        return False
    staged = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_materialize_intermediate=True,
        nvfp4_share_input=bool(query.shared_input_scales),
    )
    return bool(
        _nvfp4_materialization_eligible(query, staged)
        and query.controls.get("dynamic_nvfp4_materialized") is not False
    )


def _prq2_gated_staged_default(query) -> bool:
    return bool(
        _nvfp4_query(query)
        and query.source_format == "prq2"
        and query.activation in {"silu", "gelu_tanh"}
        and query.deterministic_output
        and query.shared_input_scales
        and query.io_dtype == "bfloat16"
        and query.num_tokens >= _PRQ2_GATED_STAGED_MIN_TOKENS
        and (query.num_experts, query.hidden_size, query.intermediate_size, query.top_k)
        in _PRQ2_GATED_STAGED_SHAPES
        and query.controls.get("dynamic_tile_mn") is None
    )


def _prq1_relu2_staged_default(query) -> bool:
    """P1 (PRQ1), P3 (PRQ3) or P2 G32/G16 ReLU2 above the fused A4 loop: only the
    staged phases decode P1 and P3 seeds and read G32/G16 scales."""
    return bool(
        _nvfp4_query(query)
        and query.source_format == "prq2"
        and (
            str(query.w4a16_scale_format or "").startswith(
                ("prq1_", "prq3_", "prq2_r32", "prq2_r16")
            )
            # W2-s A4: only the staged phases and the fused loop apply T_G.
            or getattr(query, "prq_w2s", False)
        )
        and query.activation == "relu2"
        and query.deterministic_output
        and query.shared_input_scales
        and query.io_dtype == "bfloat16"
        and _prq2_staged_prefill_tokens(int(query.num_tokens))
        and _prq2_staged_prefill_geometry(
            query.num_experts, query.hidden_size, query.intermediate_size, query.top_k
        )
        and query.controls.get("dynamic_tile_mn") is None
    )


def _nvfp4_materialization_eligible(query, config):
    tile = query.controls.get("dynamic_tile_mn")
    return bool(
        _nvfp4_query(query)
        and config.backend == "dynamic"
        and config.dynamic_tile_m == 128
        and (tile is None or tuple(tile) == (128, 128))
        and (
            (
                query.activation in {"silu", "gelu_tanh"}
                # The gated PRQ2 phase 1 reads aligned row windows with two seed
                # slots, which needs an even hidden / 128 (set_prq2_k_parity).
                and (
                    query.source_format != "prq2" or (query.hidden_size // 128) % 2 == 0
                )
                and (
                    not query.deterministic_output
                    or (
                        config.nvfp4_materialize_intermediate
                        and query.source_format in {"prq2", "modelopt_nvfp4"}
                        and (
                            query.num_experts,
                            query.hidden_size,
                            query.intermediate_size,
                            query.top_k,
                        )
                        in _PRQ2_GATED_STAGED_SHAPES
                    )
                )
            )
            or (
                config.nvfp4_materialize_intermediate
                and query.activation == "relu2"
                and query.deterministic_output
                and query.source_format in {"prq2", "modelopt_nvfp4"}
                and query.io_dtype == "bfloat16"
                and _prq2_staged_prefill_tokens(query.num_tokens)
                and _prq2_staged_prefill_geometry(
                    query.num_experts,
                    query.hidden_size,
                    query.intermediate_size,
                    query.top_k,
                )
                and config.dynamic_route_mode in {None, "grouped"}
                and config.route_planner == "internal"
            )
        )
        and query.hidden_size % 128 == 0
        and (
            query.intermediate_size % 128 == 0
            # PRQ2 FC2 G64: the staged phases read the I % 128 == 64 tail.
            or (
                query.source_format == "prq2"
                and query.w4a16_scale_format in _PRQ_K64_SCALE_FORMATS
                and query.intermediate_size % 64 == 0
            )
        )
        and query.controls.get("dynamic_work_source", "materialized_queue")
        != "ready_queue"
        and not query.controls.get("dynamic_down_scale", False)
        and query.controls.get("dynamic_swap_ab") in (None, "0")
        and query.shared_input_scales
        and config.nvfp4_share_input
    )


# top-9 Nemotron-H M1 shapes (num_experts, intermediate) of the balanced packed micro kernel
# and the explicit ReLU2 direct route. This is the only copy of the list.
_PRQ2_M1_DIRECT_SHAPES = frozenset(
    {
        (368, 2048),
        (304, 2048),
        (432, 2560),
        (240, 2048),
        (368, 2304),
        (304, 2304),
        (240, 2304),
        (240, 1536),
        (432, 2304),
        (368, 2560),
        (496, 2560),
        (304, 2560),
    }
)


# Other M1 geometries (hidden, top-k, experts, intermediate) of the packed micro
# kernel only (not the direct route): the E512/I2688 top-22 shape.
_PRQ2_M1_PACKED_EXTRA_SHAPES = frozenset({(1024, 22, 512, 2688)})


def _prq2_m1_packed_geometry(
    m, hidden_size, top_k, num_experts, intermediate_size
) -> bool:
    """True for an M1 geometry of the packed micro kernel: top-9 Nemotron-H (also the
    direct route) and _PRQ2_M1_PACKED_EXTRA_SHAPES."""
    if int(m) != 1:
        return False
    shape = (int(hidden_size), int(top_k), int(num_experts), int(intermediate_size))
    return (shape[:2] == (1024, 9) and shape[2:] in _PRQ2_M1_DIRECT_SHAPES) or (
        shape in _PRQ2_M1_PACKED_EXTRA_SHAPES
    )


def _validate_relu2_direct_scope(query, config):
    """Limit explicit ReLU2 direct routing across both public planning APIs."""
    if (
        config.backend == "dynamic"
        and config.dynamic_route_mode == "direct"
        and query.activation == "relu2"
        and not (
            query.quant_mode == "nvfp4"
            and query.source_format in {"prq2", "modelopt_nvfp4"}
            and query.io_dtype == "bfloat16"
            and query.routed_rows == 9
            and _prq2_m1_packed_geometry(
                query.num_tokens,
                query.hidden_size,
                query.top_k,
                query.num_experts,
                query.intermediate_size,
            )
            and not query.deterministic_output
        )
    ):
        raise ValueError(
            "ReLU2 direct routing requires a supported M1 geometry (PRQ2 or expanded NVFP4)"
        )


def _w2s_backend_ok(query, config) -> bool:
    """The staged phases, the unstaged dynamic tile and the fused A4 loop map the
    block scales through T_G; the micro kernel would read |g| with the W2-s globals.
    The unstaged dynamic tile decodes only P2 with FC1 G128 (FC2 G128 or G64)."""
    # getattr: validation also takes partial queries (SimpleNamespace) without W2-s.
    if not (getattr(query, "prq_w2s", False) and query.quant_mode == "nvfp4"):
        return True
    if config.backend == "w4a16":
        return True
    return config.backend == "dynamic" and bool(
        config.nvfp4_materialize_intermediate
        or query.w4a16_scale_format in ("prq2_r128", "prq2_r128_w2g64")
    )


def _validate_w2s_backend(query, config) -> None:
    if (
        getattr(query, "prq_w2s", False)
        and query.quant_mode == "nvfp4"
        and (query.apply_router_weight_on_input or query.collect_activation_amax)
    ):
        raise ValueError(
            "PRQ W2-s A4 supports neither input router weights nor activation-amax "
            "collection (NVFP4 MoE runs neither)"
        )
    if not _w2s_backend_ok(query, config):
        if config.backend == "dynamic":
            raise ValueError(
                "PRQ W2-s A4 unstaged dynamic execution needs P2 with FC1 G128 and FC2 "
                f"G128 or G64, not scale format {query.w4a16_scale_format!r}; use the "
                "staged phases or the fused W4A16 loop"
            )
        raise ValueError(
            "PRQ W2-s A4 runs in the dynamic (staged or unstaged) kernels or the "
            f"fused W4A16 loop, not backend {config.backend!r}"
        )


def validate_moe_decode_config(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    _device: DeviceIdentity | None,
) -> None:
    """Reject a decode config the query's recipe cannot execute."""
    _validate_relu2_direct_scope(query, config)
    _validate_block_moe_launch(query, config)
    if query.source_format == "prq2":
        # Row planes (A4, and A16 on the A4 planes) take I % 64; the A16
        # paired planes keep I % 128.
        rows = str(
            split_p1_rows_scale_format(query.w4a16_scale_format)[1] or ""
        ).startswith(("prq1_r", "prq2_r", "prq3_r"))
        if (
            query.quant_mode not in {"w4a16", "nvfp4"}
            or query.io_dtype != "bfloat16"
            or query.activation not in {"relu2", "silu", "gelu_tanh"}
            or query.hidden_size % 128
            or query.intermediate_size % (64 if rows else 128)
        ):
            raise ValueError(
                "PRQ2 requires BF16 A16/A4, ReLU², SiLU or GELU-tanh, "
                "and H/I divisible by 128 (row planes: I by 64)"
            )
        if (
            query.quant_mode == "nvfp4"
            and config.backend == "w4a16"
            and query.controls.get("dynamic_down_scale", False)
        ):
            raise ValueError(
                "PRQ2 A4 in the fused W4A16 loop quantizes the FC2 input with one "
                "global scale: unset B12X_ENABLE_DYNAMIC_DOWN_SCALE"
            )
        if (
            query.quant_mode == "nvfp4"
            and getattr(query, "prq_static_input", False)
            and query.controls.get("dynamic_down_scale", False)
        ):
            # The dynamic down scale replaces the FC2 input multiplier per tile.
            raise ValueError(
                "PRQ2 A4 with static activation scales quantizes the FC2 input with "
                "its static multiplier: unset B12X_ENABLE_DYNAMIC_DOWN_SCALE"
            )
        _validate_w2s_backend(query, config)
        if _prq_fused_only(query) and config.backend != "w4a16":
            # G128 FC2 with I % 128 == 64 (a partial last group): the micro,
            # dynamic and staged kernels read whole G128 groups of K128 tiles.
            raise ValueError(
                "PRQ2 A4 with G128 FC2 and I % 128 == 64 runs in the fused W4A16 "
                f"loop only (N <= {_PRQ2_A4_FUSED_MAX_TOKENS} tokens), not the "
                f"{config.backend} kernel; use FC2 G64 for larger N"
            )
        if (
            query.w4a16_scale_format in _PRQ_K64_SCALE_FORMATS
            and query.quant_mode == "nvfp4"
            and config.backend not in ("w4a16", "dynamic")
        ):
            # The micro kernel reads G128 FC2 scales.
            raise ValueError(
                "PRQ2 FC2 G64 runs A4 in the fused W4A16 loop "
                f"(N <= {_PRQ2_A4_FUSED_MAX_TOKENS}), the dynamic kernel or the staged "
                f"phases, not the {config.backend} kernel"
            )
        if query.quant_mode == "nvfp4" and _prq_staged_only_format(query):
            # The micro kernel decodes only P2 seeds, and the dynamic kernel
            # decodes P1, P3 and G32/G16 rows only in the staged phases.
            if config.backend == "micro" or (
                config.backend == "dynamic"
                and not config.nvfp4_materialize_intermediate
            ):
                staged = (
                    "deterministic_output=True and the staged prefill shapes"
                    if query.activation == "relu2"
                    else "dynamic M128 tiles with shared input scales "
                    "(deterministic output: the gated staged shapes)"
                )
                raise ValueError(
                    f"PRQ A4 with {query.w4a16_scale_format} runs in the fused W4A16 "
                    f"loop (N <= {_PRQ2_A4_FUSED_MAX_TOKENS}) or the staged phases "
                    f"({staged}), not the {config.backend} kernel"
                )
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError("PRQ2 direct routing is unsupported for this query")
    if query.source_format in BLOCK_CODECS:
        if query.quant_mode != "w4a16" or query.io_dtype != "bfloat16":
            raise ValueError("IQ2_XS requires BF16 W4A16 execution")
        if (
            query.activation not in {"silu", "relu2", "gelu_tanh"}
            or query.hidden_size
            % max(128, block_codec(query.source_format).block_weights)
            or query.intermediate_size
            % max(128, block_codec(query.source_format).block_weights)
        ):
            raise ValueError(
                "IQ2_XS requires aligned SiLU, ReLU², or GELU-tanh geometry"
            )
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError(
                    "IQ2_XS direct routing requires nondeterministic SiLU or ReLU² capacity <= 8, "
                    "without activation amax or input router weights"
                )
    if query.quant_mode == "multi":
        if config.backend == "w4a16":
            if "w4a16" not in query.quant_modes:
                raise ValueError(
                    "W4A16 backend is absent from the declared MoE recipes"
                )
            query = replace(query, quant_mode="w4a16")
        else:
            non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
            if len(non_a16) != 1:
                raise ValueError(
                    "non-W4A16 multi-recipe MoE requires an explicit recipe route"
                )
            query = replace(query, quant_mode=non_a16[0])
    if query.quant_mode == "nvfp4_auto":
        if query.source_format != "modelopt_nvfp4" or query.activation != "silu":
            raise ValueError(
                "automatic MoE precision requires ModelOpt NVFP4 weights and SiLU"
            )
        if (
            config.backend == "w4a16"
            and config.w4a16_route_mode == "direct"
            and query.num_tokens > 8
        ):
            raise ValueError(
                "source-native A16 direct decode requires capacity at most 8"
            )
        query = replace(
            query, quant_mode="w4a16" if config.backend == "w4a16" else "nvfp4"
        )
    if any(
        type(value) is not bool
        for value in (
            config.nvfp4_share_input,
            config.nvfp4_materialize_intermediate,
            config.nvfp4_inline_scales,
        )
    ):
        raise TypeError("NVFP4 lowering controls must be boolean")
    if config.nvfp4_share_input and not (
        query.quant_mode == "nvfp4"
        and config.backend == "dynamic"
        and query.shared_input_scales
    ):
        raise ValueError(
            "shared NVFP4 input requires validated uniform input scales and dynamic execution"
        )
    if config.nvfp4_materialize_intermediate and not _nvfp4_materialization_eligible(
        query, config
    ):
        raise ValueError(
            "NVFP4 split materialization requires shared-input SiLU M128 or the explicit staged ReLU2 prefill scope"
        )
    if config.nvfp4_inline_scales and not _nvfp4_inline_eligible(query, config):
        raise ValueError(
            "NVFP4 inline scales require prepared compressed planes and fused dynamic SiLU execution"
        )
    if (
        query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 64
        and config.backend == "dynamic"
        and (config.dynamic_tile_m != 16 or config.dynamic_route_mode != "grouped")
    ):
        raise ValueError(
            "compact N64 W4A8 dynamic execution requires grouped M16 routing"
        )
    if config.backend not in {"micro", "dynamic", "w4a16"}:
        raise ValueError(f"unsupported MoE backend {config.backend!r}")
    if query.quant_mode == "w4a16":
        if config.backend != "w4a16":
            raise ValueError("W4A16 queries require the W4A16 backend")
        if config.w4a16_route_mode not in {"direct", "packed"}:
            raise ValueError("W4A16 route mode must be 'direct' or 'packed'")
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError(
                    "W4A16 direct routing does not support this concrete query"
                )
    elif prq2_a4_fused_selected(query, config):
        _validate_prq2_a4_fused(query, config)
    else:
        if config.backend == "w4a16":
            raise ValueError("the W4A16 backend requires quant_mode='w4a16'")
        if config.w4a16_route_mode is not None:
            raise ValueError("w4a16_route_mode is only valid for W4A16")
    if query.quant_mode in {"w6a8_mx", "w8a8_mx"} and config.backend != "dynamic":
        raise ValueError("MX byte-container queries require the dynamic backend")
    if config.route_planner not in {"internal", "triton"}:
        raise ValueError(f"unsupported MoE route planner {config.route_planner!r}")
    if config.route_planner == "triton" and config.backend != "dynamic":
        raise ValueError("the Triton route planner requires dynamic MoE")
    if config.route_planner == "triton" and config.dynamic_route_mode != "grouped":
        raise ValueError("the Triton route planner requires grouped dynamic routing")
    if config.route_planner == "triton" and config.dynamic_tile_m != 16:
        raise ValueError("the Triton route planner requires dynamic_tile_m=16")
    if config.route_planner == "triton" and not (
        (
            query.quant_mode == "nvfp4"
            or (
                _compact_w4a8_query(query)
                and not query.deterministic_output
                and query.controls.get("dynamic_work_source", "materialized_queue")
                in {"materialized_queue", "persistent_grid"}
            )
        )
        and query.activation == "silu"
        and 0 < query.routed_rows <= 256
    ):
        raise ValueError(
            "the Triton route planner requires small NVFP4 or compact W4A8 SiLU workloads"
        )
    if config.max_active_clusters is not None and config.max_active_clusters <= 0:
        raise ValueError("max_active_clusters must be positive when set")
    if config.max_active_clusters is not None:
        if (
            config.route_planner == "triton"
            and _device is not None
            and config.max_active_clusters > _device.sm_count
        ):
            raise ValueError("NVFP4 grid exceeds the resident SM count")
        repacked_decode = (
            _repacked_w4a8_decode_query(query)
            and config.backend == "dynamic"
            and config.dynamic_tile_m in {16, 32}
        )
        if (
            config.route_planner != "triton"
            and not (
                _compact_w4a8_query(query) and config.backend in {"micro", "dynamic"}
            )
            and not repacked_decode
        ):
            raise ValueError(
                "max_active_clusters requires Triton routing, compact W4A8, "
                "or repacked W4A8 M16/M32 decode"
            )
        if (
            _compact_w4a8_query(query)
            and _device is not None
            and config.max_active_clusters > _device.sm_count
        ):
            raise ValueError(
                "max_active_clusters must not exceed the resident SM count"
            )
        if (
            repacked_decode
            and _device is not None
            and config.max_active_clusters > 2 * _device.sm_count
        ):
            raise ValueError(
                "max_active_clusters exceeds the two-CTA-per-SM resident grid"
            )
    if config.backend == "dynamic":
        if config.dynamic_tile_m not in {16, 32, 64, 128}:
            raise ValueError("dynamic_tile_m must be one of 16, 32, 64, 128")
        if query.quant_mode in {"w6a8_mx", "w8a8_mx"} and config.dynamic_tile_m != 128:
            # The MX byte-container dynamic kernels build only the (128, 128)
            # MMA tile; a smaller declared tile could not be materialized.
            raise ValueError(
                "MX byte-container recipes require the production M128 dynamic tile"
            )
        if config.dynamic_route_mode not in {"direct", "grouped"}:
            raise ValueError("dynamic_route_mode must be 'direct' or 'grouped'")
    elif config.dynamic_tile_m is not None:
        raise ValueError("dynamic_tile_m is only valid for dynamic MoE")
    elif config.dynamic_route_mode is not None:
        raise ValueError("dynamic_route_mode is only valid for dynamic MoE")


def _default_config(
    query: MoeDecodeQuery, device: DeviceIdentity | None
) -> MoeDecodeConfig:
    from ._impl import _heuristic_moe_decode_config

    if query.quant_mode == "multi":
        non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
        if len(non_a16) != 1:
            raise ValueError(
                "multi-recipe MoE requires an explicit default recipe route"
            )
        query = replace(query, quant_mode=non_a16[0])
    config = _heuristic_moe_decode_config(query, device)
    if (
        _prq2_gated_staged_default(query) or _prq1_relu2_staged_default(query)
    ) and not prq2_a4_fused_selected(query, config):
        config = replace(
            config,
            backend="dynamic",
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_materialize_intermediate=True,
        )
    elif (
        query.source_format == "prq2"
        and query.quant_mode == "nvfp4"
        and _prq_staged_only_format(query)
        and not prq2_a4_fused_selected(query, config)
        and query.deterministic_output is not None
        and query.controls.get("dynamic_nvfp4_materialized") is not False
        and not query.apply_router_weight_on_input
        and not query.collect_activation_amax
    ):
        # Above the fused loop's token limit only the staged phases decode these
        # formats: take staged M128 where it is eligible.
        staged = replace(
            config,
            backend="dynamic",
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            w4a16_route_mode=None,
            w4a16_tile_config=None,
            w4a16_block_size_m=None,
            w4a16_pipeline_stages=None,
            nvfp4_share_input=bool(query.shared_input_scales),
            nvfp4_materialize_intermediate=True,
        )
        if _nvfp4_materialization_eligible(query, staged):
            config = staged
    config = replace(
        config,
        nvfp4_share_input=bool(
            _nvfp4_query(query)
            and config.backend == "dynamic"
            and query.shared_input_scales
        ),
    )
    config = replace(
        config,
        nvfp4_materialize_intermediate=bool(
            _nvfp4_materialization_eligible(query, config)
            and query.controls.get("dynamic_nvfp4_materialized") is not False
        ),
    )
    if not _w2s_backend_ok(query, config):
        # W2-s without the staged default (e.g. non-deterministic routing): take
        # the staged phases where they are eligible, else the fused A4 loop where
        # it is valid, else the unstaged dynamic tile (P2 G128); otherwise
        # validation rejects the plan.
        staged = replace(
            config,
            backend="dynamic",
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            w4a16_route_mode=None,
            w4a16_tile_config=None,
            w4a16_block_size_m=None,
            w4a16_pipeline_stages=None,
            nvfp4_share_input=bool(query.shared_input_scales),
            nvfp4_materialize_intermediate=True,
        )
        unstaged = replace(
            staged, nvfp4_share_input=False, nvfp4_materialize_intermediate=False
        )
        fused = replace(
            config,
            backend="w4a16",
            w4a16_route_mode="packed",
            max_active_clusters=None,
            dynamic_tile_m=None,
            dynamic_route_mode=None,
            nvfp4_share_input=False,
            nvfp4_materialize_intermediate=False,
        )
        if (
            # The staged phases need a resolved determinism (tensor plans pass
            # None and resolve it later) and honour the materialization opt-out.
            query.deterministic_output is not None
            and query.controls.get("dynamic_nvfp4_materialized") is not False
            and _nvfp4_materialization_eligible(query, staged)
        ):
            config = staged
        else:
            try:
                if query.controls.get("dynamic_down_scale", False):
                    raise ValueError("the fused A4 loop has one FC2 input scale")
                _validate_prq2_a4_fused(query, fused)
                config = fused
            except ValueError:
                if _w2s_backend_ok(query, unstaged):
                    config = unstaged
    return replace(config, nvfp4_inline_scales=_nvfp4_inline_eligible(query, config))


def _materialize_tuning(query, device, choice):
    """Apply the same concrete route eligibility used by production resolution."""
    from ._impl import (
        _dynamic_direct_routing_selected,
        _dynamic_kernel_intermediate_size,
        _policy_micro_supported,
    )

    config = MoeDecodeConfig.from_config(choice)
    validate_moe_decode_config(query, config, device)
    if (
        min(
            query.num_experts,
            query.hidden_size,
            query.intermediate_size,
            query.top_k,
            query.num_tokens,
        )
        <= 0
        or query.top_k > query.num_experts
        or query.routed_rows != query.num_tokens * query.top_k
    ):
        raise ValueError("MoE tuning requires consistent concrete routing geometry")
    effective_query = query
    if query.quant_mode == "multi":
        if config.backend == "w4a16":
            effective_query = replace(query, quant_mode="w4a16")
        else:
            non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
            if len(non_a16) != 1:
                raise ValueError(
                    "non-W4A16 multi-recipe MoE requires an explicit recipe route"
                )
            effective_query = replace(query, quant_mode=non_a16[0])
    elif query.quant_mode == "nvfp4_auto" and config.backend != "w4a16":
        effective_query = replace(query, quant_mode="nvfp4")
    if (
        config.backend == "micro"
        and effective_query.quant_mode == "w4a8_mx"
        and query.intermediate_size % 128 == 64
        and query.io_dtype != "bfloat16"
    ):
        raise ValueError("compact W4A8 micro requires BF16 activations")
    if config.backend == "micro" and not _policy_micro_supported(effective_query):
        raise ValueError("micro MoE does not support this concrete query")
    if config.backend == "micro" and query.deterministic_output:
        # Deterministic MXFP4 tiny decode uses BF16 inputs directly. Keep it
        # explicit so tuning cannot change a dynamic query's activation recipe.
        raise ValueError("deterministic micro MoE is not an autotuning candidate")
    if config.backend == "dynamic":
        if (
            effective_query.quant_mode in {"w6a8_mx", "w8a8_mx"}
            and config.dynamic_tile_m != 128
        ):
            raise ValueError(
                "MX byte-container recipes require the production M128 dynamic tile"
            )
        try:
            _dynamic_direct_routing_selected(
                route_mode=config.dynamic_route_mode,
                quant_mode=effective_query.quant_mode,
                activation=query.activation,
                routed_rows=query.routed_rows,
                num_experts=query.num_experts,
                n=_dynamic_kernel_intermediate_size(
                    query.intermediate_size, effective_query.quant_mode
                ),
                deterministic_output=bool(query.deterministic_output),
                planned_tile_m=config.dynamic_tile_m,
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
    return config


def _tuning_parameters(query, device):
    if device is None or device.sm_count <= 0:
        raise ValueError("MoE launch tuning requires the device SM count")
    if query.source_format == "prq2":
        # The heuristic picks M8 or M16 route blocks for the fused A4 loop;
        # autotuning must be able to evaluate both.
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else (None, 16)  # None is the heuristic (M8 or M16); 16 forces M16
        )
        return {"max_active_clusters": (None,), "w4a16_block_size_m": blocks}
    if query.source_format in BLOCK_CODECS:
        from itertools import product

        tiles = tuple(
            a + b
            for a, b in product(_BLOCK_MOE_TILES, repeat=2)
            if a[0] * a[1] == b[0] * b[1]
        )
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else (8, 16, 32, 48, 64)
        )
        return {
            "max_active_clusters": (None,),
            "w4a16_tile_config": (None, *tiles),
            "w4a16_block_size_m": (None, *blocks),
            "w4a16_pipeline_stages": (None, 2, 3, 4, 5),
        }
    if _compact_w4a8_query(query):
        # FC1 and FC2 expose different task counts. Retain the full SM ladder
        # for both, plus half/three-quarter grids and the original uncapped path.
        sms = device.sm_count
        ladder = sorted(
            {1 << exponent for exponent in range(sms.bit_length())}
            | {max(1, sms // 2), max(1, 3 * sms // 4), sms}
        )
        return ParameterSpace.create(
            tuple(
                replace(knob, when=FrozenMapping())
                if knob.name == "max_active_clusters"
                else knob
                for knob in TUNING.knobs
            ),
            values={"max_active_clusters": (None, *ladder)},
        )
    if _repacked_w4a8_decode_query(query):
        # M16/M32 repacked kernels permit two resident CTAs per SM. The knob
        # counts physical CTAs after that occupancy expansion, not logical SMs.
        # Keep the uncapped choice and race smaller grids without recompiling.
        limit = 2 * device.sm_count
        ladder = sorted(
            {1 << exponent for exponent in range(limit.bit_length())}
            | {device.sm_count, max(1, 3 * limit // 4), limit}
        )
        return ParameterSpace.create(
            tuple(
                replace(knob, when=FrozenMapping({"backend": "dynamic"}))
                if knob.name == "max_active_clusters"
                else knob
                for knob in TUNING.knobs
            ),
            values={"max_active_clusters": (None, *ladder)},
        )
    from ._impl import (
        _LEVEL_TILE_N,
        _dynamic_kernel_intermediate_size,
        _dynamic_task_geometry,
    )

    # The Triton planner is legal only for grouped NVFP4 dynamic routing at tile
    # M16. Its grid is clamped to the resident SMs, and a cluster beyond the
    # planned task queue takes no task and only joins the resident-grid barrier.
    tasks = _dynamic_task_geometry(
        query.num_experts,
        _dynamic_kernel_intermediate_size(query.intermediate_size, "nvfp4"),
        query.routed_rows,
        tile_m=16,
        tile_n=_LEVEL_TILE_N,
    )[2]
    clamp = min(device.sm_count, tasks)
    # Race partial resident grids without compiling another kernel.
    ladder = sorted(
        {1 << exponent for exponent in range(clamp.bit_length())}
        | {
            clamp,
            min(clamp, max(1, device.sm_count // 2)),
            min(clamp, max(1, 3 * device.sm_count // 4)),
        }
    )
    return {"max_active_clusters": (None, *ladder)}


@dataclass(frozen=True, kw_only=True)
class MoeRouteQuery:
    """Immutable ABI for the native top-k routing program."""

    num_tokens: int
    num_experts: int
    top_k: int
    logits_dtype: str
    score_func: str
    renormalize: bool
    has_correction_bias: bool
    has_image_correction_bias: bool
    has_image_mask: bool
    routed_scaling_factor: float
    logits_row_stride: int
    topk_row_stride: int
    ids_row_stride: int
    weights_row_stride: int


@dataclass(frozen=True, kw_only=True)
class MoeFC2Query:
    """Immutable ABI for the standalone W4A16 FC2 launch."""

    max_routes: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    route_ids_dtype: str


def _validate_route_query(query: MoeRouteQuery, _device) -> None:
    if min(query.num_tokens, query.num_experts, query.top_k) <= 0:
        raise ValueError("native route preparation requires positive geometry")
    if query.num_experts > 1024 or query.top_k > query.num_experts:
        raise ValueError("native route preparation supports top-k within 1024 experts")
    if query.logits_dtype not in {"float16", "bfloat16", "float32"}:
        raise TypeError("router logits must be float16, bfloat16, or float32")
    if query.score_func not in {"softmax", "sqrtsoftplus"}:
        raise ValueError("unsupported router score function")
    if query.has_image_correction_bias != query.has_image_mask:
        raise ValueError(
            "image correction bias and image mask must be supplied together"
        )
    if (
        min(
            query.logits_row_stride,
            query.topk_row_stride,
            query.ids_row_stride,
            query.weights_row_stride,
        )
        <= 0
    ):
        raise ValueError("route row strides must be positive")


def _validate_fc2_query(query: MoeFC2Query, _device) -> None:
    if (
        min(
            query.max_routes,
            query.hidden_size,
            query.intermediate_size,
            query.num_experts,
        )
        <= 0
    ):
        raise ValueError("FC2 preparation requires positive geometry")
    if query.route_ids_dtype not in {"int32", "int64"}:
        raise TypeError("FC2 route IDs must be int32 or int64")


ROUTE_TUNING = make_fixed_contract(
    component_id="moe.route_topk", query_type=MoeRouteQuery, backend="triton"
)
ROUTE_TUNING = replace(ROUTE_TUNING, validate_query=_validate_route_query)

FC2_TUNING = make_fixed_contract(
    component_id="moe.fc2_w4a16", query_type=MoeFC2Query, backend="cutedsl"
)
FC2_TUNING = replace(FC2_TUNING, validate_query=_validate_fc2_query)


TUNING = TuningContract(
    component_id="moe.decode",
    # 22: PRQ queries and the PRQ2 candidate rules; 23: the PRQ format names
    # (prq_w2s, prq_static_input) and the gated staged default above 1024 tokens.
    query_schema_version=23,
    config_schema_version=9,
    query_fields=frozenset(MoeDecodeQuery.__dataclass_fields__),
    config_fields=frozenset(MoeDecodeConfig.__dataclass_fields__),
    encode_query=MoeDecodeQuery.to_dict,
    encode_config=MoeDecodeConfig.to_dict,
    decode_config=MoeDecodeConfig.from_config,
    validate_query=_validate_query,
    validate_config=validate_moe_decode_config,
    default_config=_default_config,
    candidate_contract_version=25,
    knobs=(
        # Enumeration order prefers A16 at equal measured latency on every rank.
        Knob(
            name="backend",
            values=("w4a16", "micro", "dynamic"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="route_planner",
            values=("internal", "triton"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="max_active_clusters",
            values=None,
            binding=ParameterBinding.RUNTIME,
            when=FrozenMapping({"route_planner": "triton"}),
        ),
        Knob(
            name="dynamic_tile_m",
            values=(16, 32, 64, 128),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
        ),
        Knob(
            name="dynamic_route_mode",
            values=("direct", "grouped"),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
        ),
        Knob(
            name="nvfp4_share_input",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
            otherwise=False,
        ),
        Knob(
            name="nvfp4_materialize_intermediate",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"nvfp4_share_input": True}),
            otherwise=False,
        ),
        Knob(
            name="nvfp4_inline_scales",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
            otherwise=False,
        ),
        Knob(
            name="w4a16_route_mode",
            values=("direct", "packed"),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_tile_config",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_block_size_m",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_pipeline_stages",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
    ),
    materialize=_materialize_tuning,
    parameters=_tuning_parameters,
)


__all__ = [
    "TUNING",
    "ROUTE_TUNING",
    "FC2_TUNING",
    "MoeDecodeConfig",
    "MoeDecodeQuery",
    "MoeRouteQuery",
    "MoeFC2Query",
    "validate_moe_decode_config",
]
