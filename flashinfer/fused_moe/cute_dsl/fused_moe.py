"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
CuteDSL-based fused MoE API for block-scaled kernels on Blackwell and Rubin.

This module provides high-level APIs for running Mixture of Experts (MoE)
computations using CuteDSL kernels.

Two APIs are provided:

1. **Functional API** (`cute_dsl_fused_moe`):
   Simple function call with auto-tuning support via `autotune()` context.
   Best for: simple use cases, experimenting, auto-tuning.

2. **Wrapper API** (`CuteDslMoEWrapper`):
   Class-based API that holds persistent CUDA stream/event resources for
   async-memset overlap and CUDA graph compatibility.
   Best for: production inference with CUDA graphs, fine-grained control.

Both APIs share the same mode-specific runners and support auto-tuning.

Example (Functional API):
    >>> from flashinfer import cute_dsl_fused_moe
    >>> output = cute_dsl_fused_moe(x, x_sf, ..., num_experts=8, top_k=2)

Example (Wrapper API with CUDA Graph):
    >>> from flashinfer.cute_dsl import CuteDslMoEWrapper
    >>> moe = CuteDslMoEWrapper(num_experts=256, top_k=8, ..., use_cuda_graph=True)
    >>> # Warmup
    >>> for _ in range(3):
    ...     output = moe.run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, ...)
    >>> # Capture
    >>> with torch.cuda.graph(g):
    ...     output = moe.run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, ...)
    >>> # Replay
    >>> g.replay()
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union

import warnings
import weakref

import torch

from ...api_logging import _is_current_stream_capturing, flashinfer_api
from ...trace.templates.moe import (
    cute_dsl_fused_moe_mxfp8_mxfp4_trace,
    cute_dsl_fused_moe_trace,
    cute_dsl_moe_wrapper_run_trace,
    cute_dsl_mxfp8_mxfp4_moe_wrapper_run_trace,
)
from ...tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from ...autotuner import AutoTuner
from ...cute_dsl.utils import convert_sf_to_mma_layout
from ...cute_dsl.utils import require_cute_dsl_arch as _require_cute_dsl_arch_for
from ...quantization.kernels.nvfp4_quantize import (
    SF_LAYOUT_128x4,
    _nvfp4_quantize_per_token_cute_dsl,
    nvfp4_quantize_per_token_cute_dsl,
)
from ...quantization.nvfp4_quantization_utils import (
    nvfp4_per_token_scale_inv,
    NVFP4_PER_TOKEN_SCALE_RTOL,
    _UNSET,
    NVFP44Over6Config,
    nvfp4_e4m3_max,
    resolve_nvfp4_4over6,
)
from ...utils import supported_compute_capability
from .moe_utils import (
    _allocate_moe_sort_buffers,
    get_max_num_tiles,
    _moe_output_memset_on_stream,
    moe_output_memset_inplace,
    moe_sort,
    normalize_cute_dsl_moe_activation_type,
    rubin_moe_cluster_covers_one_tile,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_pre_fc2_options,
    validate_pre_fc2_routing,
    NVFP4_BLOCK_SIZE,
    NVFP4_VALUES_PER_BYTE,
    NVFP4_SF_TILE_COLS,
    NVFP4_SF_TILE_ROWS,
    PRE_FC2_TILE_SIZE,
    PRE_FC2_MMA_SHAPE,
    PRE_FC2_CLUSTER_SHAPE,
    validate_cute_dsl_moe_situ_config,
)
from .blackwell.moe_finalize import moe_unpermute
from .blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
    blockscaled_contiguous_gather_grouped_gemm_act_fusion,
)
from .blockscaled_contiguous_grouped_gemm_finalize_fusion import (
    blockscaled_contiguous_grouped_gemm_finalize_fusion,
)
from .tuner import (
    ALL_W4A8_MOE_TACTICS,
    DEFAULT_BLACKWELL_MOE_TACTIC,
    VALID_TILE_SIZES,
    CuteDslFusedMoERunner,
    CuteDslFusedMoEW4A16Runner,
    W4A16_MOE_TACTICS,
    _get_arch_tactics,
)

# =============================================================================
# Module-level Resources for CUDA Graph Compatibility
# =============================================================================

_cuda_graph_resources: Dict[str, Any] = {}


def _intermediate_c_dtype(output_dtype: torch.dtype) -> str:
    if output_dtype == torch.float16:
        return "float16"
    if output_dtype == torch.bfloat16:
        return "bfloat16"
    raise ValueError(
        "CuTe-DSL MoE per-token FC2 input quantization supports only "
        f"torch.float16 and torch.bfloat16 intermediate dtypes, got {output_dtype}."
    )


def _canonicalize_quant_mode(quant_mode: str) -> str:
    quant_mode = quant_mode.lower()
    if quant_mode == "nvfp4":
        warnings.warn(
            "quant_mode='nvfp4' is deprecated; use quant_mode='w4a4' instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return "w4a4"
    return quant_mode


def _check_clamped_relu2_supported(
    activation: ActivationType,
    quant_mode: str,
    device: Union[str, torch.device],
    routing_weights_before_fc2: bool = False,
) -> None:
    """ClampedRelu2 needs the SM100-family gather GEMM1 epilogue: W4A16 and the
    Rubin (SM107) NVFP4 kernels do not implement it. SM107 runs the SM100-family
    kernels for MXFP8 and for W4A4 with ``routing_weights_before_fc2``, which
    never selects a Rubin tactic, so both are supported there."""
    if activation != ActivationType.ClampedRelu2:
        return
    if quant_mode == "w4a16":
        raise ValueError(
            "ActivationType.ClampedRelu2 is not supported when quant_mode='w4a16'"
        )
    device = torch.device(device)
    if (
        quant_mode != "mxfp8"
        and not (quant_mode == "w4a4" and routing_weights_before_fc2)
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (10, 7)
    ):
        raise ValueError(
            "ActivationType.ClampedRelu2 on SM107 requires quant_mode='mxfp8', "
            "or quant_mode='w4a4' with routing_weights_before_fc2=True"
        )


#: ``(data_ptr, device index, e4m3_max, _version)`` of GEMM2-input scales
#: already checked against their recipe. The scale is a weight-pack constant,
#: so checking it once per tensor avoids a device->host sync on every forward.
#: An in-place write bumps ``_version`` and re-checks; a ``weakref.finalize``
#: evicts the entry when the tensor dies, so a reused address is re-checked.
_validated_gemm2_input_scales: set[tuple[int, int, float, int]] = set()


def _check_gemm2_input_scale(
    fc2_input_scale: torch.Tensor | float,
    nvfp4_4over6_config: Optional[NVFP44Over6Config],
) -> None:
    """Verify ``fc2_input_scale`` was built from the pinned 4over6 recipe.

    The 4over6 candidate search bakes ``1 / (6 * e4m3_max)`` into the
    dequantization it ranks its candidates with, so any other GEMM2-input
    scale ranks them on the wrong magnitudes. Raising beats overriding a
    caller-supplied pack constant. ``None`` (standard NVFP4) returns
    immediately; a CUDA tensor is read once and remembered by storage pointer.
    """
    if nvfp4_4over6_config is None:
        return
    e4m3_max = nvfp4_e4m3_max(nvfp4_4over6_config)
    key = None
    if isinstance(fc2_input_scale, torch.Tensor):
        if fc2_input_scale.is_cuda:
            key = (
                fc2_input_scale.data_ptr(),
                fc2_input_scale.device.index,
                e4m3_max,
                fc2_input_scale._version,
            )
            if key in _validated_gemm2_input_scales:
                return
            if _is_current_stream_capturing():
                # Reading a device tensor mid-capture is illegal; the warmup
                # iterations CUDA graphs require have already checked it.
                return
        value = float(fc2_input_scale.reshape(-1)[0])
    else:
        value = float(fc2_input_scale)
    expected = nvfp4_per_token_scale_inv(nvfp4_4over6_config)
    if abs(value - expected) > NVFP4_PER_TOKEN_SCALE_RTOL * expected:
        raise ValueError(
            f"fc2_input_scale={value!r} does not match the requested NVFP4 "
            f"4over6 recipe {nvfp4_4over6_config!r}, which implies "
            f"fc2_input_scale={expected!r}. Build the pack with "
            "prepare_cute_dsl_weights(..., nvfp4_4over6=<the same value>) "
            "(CuteDslConfig.prepare_weights) or the scale with "
            "flashinfer.make_nvfp4_global_scale(x, per_token_activation=True, "
            "nvfp4_4over6_config=<the same value>)."
        )
    if key is not None:
        _validated_gemm2_input_scales.add(key)
        weakref.finalize(fc2_input_scale, _validated_gemm2_input_scales.discard, key)


def _localized_fc2_split(localized_options: Optional[dict]) -> str:
    """How locality-domain shards divide FC2: "n" (hidden columns, the W4A4 path) or
    "k" (reduction columns, the MXFP8 intermediate split + add path)."""
    fc2_split = (localized_options or {}).get("fc2_split", "n")
    if fc2_split not in ("n", "k"):
        raise ValueError(
            f"localized_options['fc2_split'] must be 'n' or 'k', got {fc2_split!r}"
        )
    return fc2_split


def _moe_hidden_size(
    w2_weight: torch.Tensor, localized_weights: Optional[list], fc2_split: str = "n"
) -> int:
    if localized_weights is None:
        return w2_weight.size(1)
    if len(localized_weights) != 2:
        raise ValueError(
            "locality-domain localization requires exactly two weight shards"
        )
    widths = [shard["w2_weight"].size(1) for shard in localized_weights]
    if widths[0] <= 0 or widths[0] != widths[1]:
        raise ValueError(
            f"localized FC2 shards must have equal positive widths, got {widths}"
        )
    if fc2_split == "k":
        # Each die holds a K shard of every expert's w2 at the full hidden width.
        return widths[0]
    return sum(widths)


def _get_cuda_graph_resources() -> Dict[str, Any]:
    """Get or create pre-allocated CUDA events and streams.

    These resources must be created outside CUDA graph capture.
    """
    if not _cuda_graph_resources:
        _cuda_graph_resources["main_event"] = torch.cuda.Event()
        _cuda_graph_resources["memset_event"] = torch.cuda.Event()
        _cuda_graph_resources["aux_stream"] = torch.cuda.Stream()
    return _cuda_graph_resources


# =============================================================================
# Core Implementation (Shared by Functional and Wrapper APIs)
# =============================================================================


def _validate_mxfp_weight_dtype(
    quant_mode: str,
    x: torch.Tensor,
    w1_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    swap_ab: bool,
) -> None:
    if quant_mode == "w4a8":
        weight_dtype = torch.uint8
    elif quant_mode == "mxfp8":
        weight_dtype = torch.float8_e4m3fn
    else:
        raise ValueError(f"Unexpected MXFP quant_mode {quant_mode!r}")
    if x.dtype is not torch.float8_e4m3fn:
        raise TypeError(f"quant_mode={quant_mode!r} requires float8_e4m3fn input")
    if not swap_ab:
        if quant_mode == "mxfp8" and w1_weight.dtype is not torch.float8_e4m3fn:
            raise TypeError("quant_mode='mxfp8' requires float8_e4m3fn weights")
        return
    if w1_weight.dtype is not weight_dtype or w2_weight.dtype is not weight_dtype:
        raise TypeError(
            f"quant_mode={quant_mode!r} requires {weight_dtype} GEMM1 and GEMM2 weights"
        )


def validate_w4a8_inputs(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    token_final_scales: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    weight_elems_per_byte: int = 2,
) -> None:
    """Validate mixed-format contracts not checked by the GEMM entry points.

    ``weight_elems_per_byte`` is 2 for packed FP4 weights and 1 for 8-bit weights.
    """
    expected_x_sf = (x.shape[0], x.shape[1] // 32)
    if tuple(x_sf.shape) != expected_x_sf:
        raise ValueError(f"x_sf must have shape {expected_x_sf}")
    if x_sf.dtype is not torch.uint8:
        raise TypeError(
            "W4A8 x_sf must have dtype torch.uint8; view e8m0 scales as uint8"
        )
    if token_final_scales.dtype is not torch.float32:
        raise TypeError("W4A8 token_final_scales must have dtype torch.float32")
    for name, weight, scale in (
        ("w1_weight_sf", w1_weight, w1_weight_sf),
        ("w2_weight_sf", w2_weight, w2_weight_sf),
    ):
        if scale.dtype is not torch.uint8:
            raise TypeError(f"W4A8 {name} must have dtype torch.uint8")
        rows, columns = weight.shape[1], weight.shape[2] * weight_elems_per_byte
        m_tiles, k_tiles = (rows + 127) // 128, (columns + 127) // 128
        shape = (32, 4, m_tiles, 4, k_tiles, weight.shape[0])
        strides = (16, 4, k_tiles * 512, 1, 512, m_tiles * k_tiles * 512)
        if tuple(scale.shape) != shape or tuple(scale.stride()) != strides:
            raise ValueError(
                f"{name} must use MMA scale strides {strides}, shape {shape}"
            )


def _localized_intermediate_split_pipelines(
    *,
    x: torch.Tensor,
    x_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    token_final_scales: torch.Tensor,
    localized_weights: list,
    localized_streams: list,
    localized_options: dict,
    sm_count: int,
    moe_output: torch.Tensor,
    num_tokens: int,
    top_k: int,
    gated: bool,
    weight_dtype: str,
    activation,
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    clamped_relu2_limit: Optional[torch.Tensor],
    output_dtype: torch.dtype,
    enable_pdl: bool,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    gemm1_mma_tiler_mn,
    gemm1_cluster_shape_mn,
    gemm2_mma_tiler_mn,
    gemm2_cluster_shape_mn,
) -> torch.Tensor:
    """Locality-domain MXFP8 MoE with the intermediate split + add (fc2_split="k").

    Die d runs FC1 on its N shard of w1 into a private intermediate in its own
    memory, then FC2 on the matching K shard of w2, adding its partial sum into
    the zeroed token output with the fused atomic finalize. The dies fork after
    routing and join at the end; with output_memset="overlap_fc1" each die also
    waits for the main stream's memset before FC2. fc2_accumulator="float32"
    sums both dies in fp32 and rounds once; "output" adds each die's BF16
    partial sum straight into the output, rounding twice.
    """
    if gated:
        raise NotImplementedError(
            "localized fc2_split='k' does not support gated activations"
        )
    output_memset = localized_options.get("output_memset", "overlap_fc1")
    if output_memset not in ("overlap_fc1", "before_fork"):
        raise ValueError(
            "localized_options['output_memset'] must be 'overlap_fc1' or "
            f"'before_fork', got {output_memset!r}"
        )
    accumulator = localized_options.get("fc2_accumulator", "float32")
    if accumulator not in ("float32", "output"):
        raise ValueError(
            "localized_options['fc2_accumulator'] must be 'float32' or 'output', "
            f"got {accumulator!r}"
        )
    fc1_widths = [s["w1_weight"].shape[1] for s in localized_weights]
    width = fc1_widths[0]
    if width <= 0 or width % 128 != 0 or any(w != width for w in fc1_widths):
        raise ValueError(
            "localized fc2_split='k' shards must produce the same positive multiple "
            f"of 128 FC1 output columns; got {fc1_widths}"
        )
    for i, s in enumerate(localized_weights):
        if s["w2_weight"].shape[2] != width:
            raise ValueError(
                f"localized fc2_split='k': shard {i} w2 has K={s['w2_weight'].shape[2]} "
                f"but its FC1 shard produces {width} columns"
            )
    permuted_m = permuted_idx_to_expanded_idx.shape[0]
    if permuted_m % 128 != 0:
        raise ValueError(
            f"locality-domain mode requires permuted_m ({permuted_m}) to be a multiple of 128"
        )
    k_tiles = width // 128
    rows_tiles = permuted_m // 128
    given_out = localized_options.get("gemm1_out")
    given_sf = localized_options.get("gemm1_out_scale")
    gemm1_outs, gemm1_sfs = [], []
    for i in range(len(localized_weights)):
        if given_out is not None:
            o = given_out[i]
            if (
                o.dtype != torch.float8_e4m3fn
                or o.dim() != 2
                or o.shape[0] < permuted_m
                or o.shape[1] != width
                or not o.is_contiguous()
            ):
                raise ValueError(
                    f"localized gemm1_out[{i}] must be a contiguous float8_e4m3fn "
                    f"[>= {permuted_m}, {width}] tensor, got {tuple(o.shape)} {o.dtype}"
                )
            o = o[:permuted_m]
        else:
            o = torch.empty(
                (permuted_m, width), dtype=torch.float8_e4m3fn, device=x.device
            )
        if given_sf is not None:
            sf = given_sf[i]
            if (
                sf.dtype != torch.uint8
                or not sf.is_contiguous()
                or sf.dim() != 6
                or sf.shape[4] != k_tiles
                or sf.shape[2] < rows_tiles
            ):
                raise ValueError(
                    f"localized gemm1_out_scale[{i}] must be a contiguous uint8 "
                    f"(32, 4, >= {rows_tiles}, 4, {k_tiles}, 1) tensor, got {tuple(sf.shape)}"
                )
            # Physical order is (row tiles, k tiles, 32, 4, 4): a prefix of a
            # larger buffer is the buffer of fewer row tiles.
            sf = sf.view(-1)[: rows_tiles * k_tiles * 512].view(
                32, 4, rows_tiles, 4, k_tiles, 1
            )
        else:
            sf = torch.empty(
                (32, 4, rows_tiles, 4, k_tiles, 1), dtype=torch.uint8, device=x.device
            )
        gemm1_outs.append(o)
        gemm1_sfs.append(sf)

    hidden = localized_weights[0]["w2_weight"].shape[1]
    # With the float32 accumulator the FC2 kernel writes the accumulator, not
    # moe_output, so check moe_output as the FC2 kernel checks its out.
    if moe_output.shape != (num_tokens, hidden):
        raise ValueError(
            f"moe_output must have shape ({num_tokens}, {hidden}), "
            f"got {tuple(moe_output.shape)}"
        )
    if moe_output.dtype != output_dtype:
        raise TypeError(
            f"moe_output must have dtype {output_dtype}, got {moe_output.dtype}"
        )
    if moe_output.device != x.device:
        raise ValueError(f"moe_output must be on {x.device}, got {moe_output.device}")
    if not moe_output.is_contiguous():
        raise ValueError("moe_output must be contiguous")
    if accumulator == "float32":
        fc2_out = localized_options.get("output_accumulator")
        if fc2_out is None:
            fc2_out = torch.empty(
                (num_tokens, hidden), dtype=torch.float32, device=x.device
            )
        elif (
            fc2_out.dtype != torch.float32
            or fc2_out.dim() != 2
            or fc2_out.shape[0] < num_tokens
            or fc2_out.shape[1] != hidden
            or not fc2_out.is_contiguous()
        ):
            raise ValueError(
                "localized output_accumulator must be a contiguous float32 "
                f"[>= {num_tokens}, {hidden}] tensor, got {tuple(fc2_out.shape)} {fc2_out.dtype}"
            )
        else:
            fc2_out = fc2_out[:num_tokens]
        fc2_out_dtype = "float32"
    else:
        fc2_out = moe_output
        fc2_out_dtype = _intermediate_c_dtype(output_dtype)

    # cudaMemsetAsync on the accumulator's bytes (the helper takes 16-bit views).
    fc2_out_bytes_view = (
        fc2_out if fc2_out.dtype != torch.float32 else fc2_out.view(torch.bfloat16)
    )

    main_stream = torch.cuda.current_stream()
    if output_memset == "before_fork":
        moe_output_memset_inplace(fc2_out_bytes_view)
    fork_event = torch.cuda.Event()
    fork_event.record(main_stream)
    for stream in localized_streams:
        stream.wait_event(fork_event)
    done_events = []
    try:
        # Enqueue both dies' FC1 first (so neither launch trails the other's
        # work in the captured graph), then zero the accumulator on the idle main
        # stream, then both dies' FC2.
        for i, stream in enumerate(localized_streams):
            shard = localized_weights[i]
            with torch.cuda.stream(stream):
                blockscaled_contiguous_gather_grouped_gemm_act_fusion(
                    a=x,
                    b=shard["w1_weight"],
                    a_scale=x_sf,
                    b_scale=shard["w1_weight_sf"],
                    alpha=w1_alpha,
                    tile_idx_to_expert_idx=tile_idx_to_expert_idx,
                    tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                    token_id_mapping=permuted_idx_to_expanded_idx,
                    num_non_exiting_tiles=num_non_exiting_tiles,
                    out=gemm1_outs[i],
                    out_scale=gemm1_sfs[i],
                    global_scale=None,
                    a_per_token_scale=None,
                    c_dtype="float8_e4m3fn",
                    a_dtype="float8_e4m3fn",
                    b_dtype=weight_dtype,
                    sf_dtype="float8_e8m0fnu",
                    sf_vec_size=32,
                    quantize_output=True,
                    topk=top_k,
                    mma_tiler_mn=gemm1_mma_tiler_mn,
                    cluster_shape_mn=gemm1_cluster_shape_mn,
                    sm_count=sm_count,
                    enable_pdl=enable_pdl,
                    activation_type=activation.value,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    swiglu_limit=swiglu_limit,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    gated=gated,
                    clamped_relu2_limit=clamped_relu2_limit,
                )
        memset_done = None
        if output_memset == "overlap_fc1":
            # The main stream is idle while both dies run FC1.
            moe_output_memset_inplace(fc2_out_bytes_view)
            memset_done = torch.cuda.Event()
            memset_done.record(main_stream)
        for i, stream in enumerate(localized_streams):
            shard = localized_weights[i]
            with torch.cuda.stream(stream):
                if memset_done is not None:
                    stream.wait_event(memset_done)
                blockscaled_contiguous_grouped_gemm_finalize_fusion(
                    a=gemm1_outs[i],
                    b=shard["w2_weight"],
                    a_scale=gemm1_sfs[i],
                    b_scale=shard["w2_weight_sf"],
                    alpha=w2_alpha,
                    tile_idx_to_expert_idx=tile_idx_to_expert_idx,
                    num_non_exiting_tiles=num_non_exiting_tiles,
                    tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                    permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
                    token_final_scales=token_final_scales,
                    out=fc2_out,
                    a_per_token_scale=None,
                    a_dtype="float8_e4m3fn",
                    b_dtype=weight_dtype,
                    sf_dtype="float8_e8m0fnu",
                    sf_vec_size=32,
                    out_dtype=fc2_out_dtype,
                    mma_tiler_mn=gemm2_mma_tiler_mn,
                    cluster_shape_mn=gemm2_cluster_shape_mn,
                    sm_count=sm_count,
                    enable_pdl=enable_pdl,
                    use_fused_finalize=True,
                )
                done_event = torch.cuda.Event()
                done_event.record(stream)
                done_events.append(done_event)
    except BaseException:
        # Join the dies so the caller's stream does not run ahead of work
        # already enqueued on them.
        for stream in localized_streams:
            main_stream.wait_stream(stream)
        raise
    for done_event in done_events:
        main_stream.wait_event(done_event)
    if accumulator == "float32":
        # One rounding of the fp32 sum of both dies' partial sums.
        moe_output.copy_(fc2_out)
    return moe_output


def _moe_core_impl(
    # Input
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    # Routing
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    # GEMM1 weights
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    # GEMM2 intermediate scale
    fc2_input_scale: Optional[torch.Tensor],
    # GEMM2 weights
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    # MoE config
    num_experts: int,
    top_k: int,
    num_local_experts: int,
    local_expert_offset: int = 0,
    # Tactic parameters (Blackwell)
    tile_size: int = 128,
    gemm1_mma_tiler_mn: Tuple[int, int] = (128, 128),
    gemm1_cluster_shape_mn: Tuple[int, int] = (1, 1),
    gemm2_mma_tiler_mn: Tuple[int, int] = (128, 128),
    gemm2_cluster_shape_mn: Tuple[int, int] = (1, 1),
    # Tactic parameters (Rubin — when set, use SM107 kernel)
    gemm1_mma_tiler: Optional[Tuple[int, int, int]] = None,
    gemm1_mma_inst_shape: Optional[Tuple[int, int, int]] = None,
    gemm2_mma_tiler: Optional[Tuple[int, int, int]] = None,
    gemm2_mma_inst_shape: Optional[Tuple[int, int, int]] = None,
    gemm2_raster_along_m: bool = False,
    gemm2_epilogue: Optional[Tuple[int, ...]] = None,
    # Pre-allocated buffers (for CUDA graph)
    moe_sort_buffers: Optional[Dict[str, torch.Tensor]] = None,
    gemm1_out: Optional[torch.Tensor] = None,
    gemm1_out_scale: Optional[torch.Tensor] = None,
    moe_output: Optional[torch.Tensor] = None,
    per_token_scale: Optional[torch.Tensor] = None,
    # locality-domain localization (Rubin only). When localized_weights is set, both GEMMs are
    # split across the device's locality domains ("dies"): one dict of per-die
    # weight shards per domain, one long-lived green-context stream per domain,
    # and sm_count set to the PER-DIE SM count. See the fan-out below.
    localized_memset_stream: Optional[torch.cuda.Stream] = None,
    localized_weights: Optional[list] = None,
    localized_streams: Optional[list] = None,
    sm_count: Optional[int] = None,
    # fc2_split ("n" or "k") and the "k" path's options; see cute_dsl_fused_moe.
    localized_options: Optional[dict] = None,
    # Stream resources
    aux_stream: Optional[torch.cuda.Stream] = None,
    main_event: Optional[torch.cuda.Event] = None,
    memset_event: Optional[torch.cuda.Event] = None,
    # Options
    output_dtype: torch.dtype = torch.bfloat16,
    use_async_memset: bool = True,
    use_fused_finalize: bool = True,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    clamped_relu2_limit: Optional[torch.Tensor] = None,
    routing_weights_before_fc2: bool = False,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    weight_dtype: Optional[str] = None,
    gemm1_k_steps: Optional[int] = None,
    gemm2_k_steps: Optional[int] = None,
    gemm1_use_dynamic_scheduler: bool = True,
    gemm2_use_dynamic_scheduler: bool = True,
    swap_ab: bool = False,
) -> torch.Tensor:
    """Core MoE implementation shared by functional and wrapper APIs.

    ``weight_dtype`` is the element type of ``w1_weight``/``w2_weight``:
    ``"float4_e2m1fn"`` (packed FP4, the W4A4/W4A8 modes) or ``"float8_e4m3fn"``
    (the ``mxfp8`` mode; only valid with MXFP8 activations). When ``None`` it is
    inferred from ``w1_weight.dtype`` (``float8_e4m3fn`` selects FP8 weights).

    This function handles:
    1. moe_sort: Token routing computation
    2. GEMM1 + activation
    3. GEMM2 with optional atomic finalize
    4. Routing-weight reduction in deterministic mode

    Args:
        x: Packed W4A4 or MXFP8 W4A8/W8A8 input tensor.
        x_sf: W4A4, W4A8, or W8A8 scale factors for x.
        token_selected_experts: Expert assignments [num_tokens, top_k].
        token_final_scales: Routing weights [num_tokens, top_k].
        w1_weight: GEMM1 weights (gate + up fused for gated activations, or a
            single projection for non-gated activations).
        w1_weight_sf: Scale factors for w1_weight.
        w1_alpha: Per-expert global scale for GEMM1.
        fc2_input_scale: Global scale for W4A4 GEMM2 input quantization;
            must be None for W4A8 and W8A8.
        w2_weight: GEMM2 weights (down projection).
        w2_weight_sf: Scale factors for w2_weight.
        w2_alpha: Per-expert global scale for GEMM2.
        localized_weights: Two domain-ordered dictionaries containing w1_weight,
            w1_weight_sf, w2_weight, and w2_weight_sf. Split both GEMMs along
            output rows, preserving FC1 gate/up pairs, and allocate each shard
            in its domain's memory pool. See cute_dsl_fused_moe for layouts and
            the full-weight argument contract.
        localized_streams: Green-context streams in the same order as the shards.
        localized_memset_stream: Optional stream for output zeroing.
        num_experts: Total number of experts.
        top_k: Number of experts per token.
        num_local_experts: Number of local experts (for EP).
        local_expert_offset: Expert offset for EP.
        tile_size: Tile size for moe_sort.
        gemm1_mma_tiler_mn: GEMM1 MMA tiler shape.
        gemm1_cluster_shape_mn: GEMM1 cluster shape.
        gemm2_mma_tiler_mn: GEMM2 MMA tiler shape.
        gemm2_cluster_shape_mn: GEMM2 cluster shape.
        gemm2_raster_along_m: GEMM2 tile raster order.
        gemm2_epilogue: Optional GEMM2 epilogue
            (num_c_stage, num_store_warps, swizzle_size[, use_l2_hints]);
            None keeps the default epilogue.
        moe_sort_buffers: Pre-allocated moe_sort output buffers.
        gemm1_out: Pre-allocated GEMM1 output buffer.
        gemm1_out_scale: Pre-allocated GEMM1 output scale buffer.
        moe_output: Pre-allocated final output buffer.
        per_token_scale: Optional per-token input row scale for GEMM1.
        aux_stream: Auxiliary CUDA stream for async memset.
        main_event: CUDA event for main stream.
        memset_event: CUDA event for memset completion.
        output_dtype: Output data type.
        use_async_memset: Use async memset on aux stream.
        use_fused_finalize: Use atomic fused finalize; otherwise use the
            deterministic two-stage finalize.
        activation_type: Activation type to apply after GEMM1. Use
            ActivationType.Swiglu for gated SwiGLU/OAI/SiTU,
            ActivationType.GegluTanh for tanh-approximate GeGLU, and
            ActivationType.Relu2 or ActivationType.ClampedRelu2 for non-gated
            mode. Setting situ_beta selects SiTU; swiglu_oai is represented as
            Swiglu with non-default swiglu_alpha/beta/limit.
        swiglu_alpha: SwiGLU sigmoid multiplier.
        swiglu_beta: SwiGLU up-projection bias.
        swiglu_limit: SwiGLU clamp limit.
        situ_beta: When set with ActivationType.Swiglu, use the SiTU gate.
        situ_linear_beta: Optional SiTU tanh clamp for the up branch.
        clamped_relu2_limit: Model-wide clamp scale ``L`` for
            ActivationType.ClampedRelu2 (``relu(L * tanh(x / L)) ** 2`` on the
            alpha-scaled FC1 output), a one-element float32 CUDA tensor read
            at runtime; required with it and rejected otherwise.
        routing_weights_before_fc2: Apply routing weights to BF16-rounded
            ClampedRelu2 activations before NVFP4 quantization for GEMM2.
            Requires W4A4, BF16 output, and the single-CTA 128x128 path.
            Per-token scales, swap-AB and localized weights are unsupported.
        nvfp4_4over6: NVFP4 4over6 recipe for the GEMM2-input quantization.
            - omitted (the default): read FLASHINFER_NVFP4_4OVER6* on every
              call.
            - None: 4over6 off regardless of the environment.
            - NVFP44Over6Config: exactly that recipe, no per-field merge.
            Only consulted with per_token_scale: otherwise the GEMM2 input
            comes out of GEMM1's NVFP4 epilogue, which has no 4over6 variant.
            A pinned recipe requires fc2_input_scale == 1 / (6 * e4m3_max)
            (what prepare_cute_dsl_weights(..., nvfp4_4over6=...) emits), or
            ValueError is raised.

    Returns:
        Output tensor [num_tokens, hidden_size].
    """
    activation, gated = normalize_cute_dsl_moe_activation_type(activation_type)
    is_mxfp8 = x.dtype == torch.float8_e4m3fn
    if weight_dtype is None:
        # The localized path may pass w1_weight=None; read the shards instead.
        probe_weight = (
            w1_weight
            if w1_weight is not None or localized_weights is None
            else localized_weights[0]["w1_weight"]
        )
        weight_dtype = (
            "float8_e4m3fn"
            if probe_weight is not None and probe_weight.dtype == torch.float8_e4m3fn
            else "float4_e2m1fn"
        )
    if weight_dtype not in ("float4_e2m1fn", "float8_e4m3fn"):
        raise ValueError(f"Unsupported weight_dtype {weight_dtype!r}")
    if weight_dtype == "float8_e4m3fn" and not is_mxfp8:
        raise ValueError("MXFP8 weights require MXFP8 (float8_e4m3fn) activations")
    weight_elems_per_byte = 2 if weight_dtype == "float4_e2m1fn" else 1
    if not is_mxfp8 and x.dtype != torch.uint8:
        raise TypeError(
            "CuTe-DSL block-scaled MoE requires packed NVFP4 (torch.uint8) "
            f"or MXFP8 (torch.float8_e4m3fn) activations, got {x.dtype}"
        )
    if x_sf is None:
        raise ValueError("x_sf is required for block-scaled MoE")
    if not is_mxfp8 and fc2_input_scale is None:
        raise ValueError("fc2_input_scale is required when quant_mode='w4a4'")
    if is_mxfp8 and fc2_input_scale is not None:
        raise ValueError("fc2_input_scale must be None for MXFP8 activations")
    if is_mxfp8 and per_token_scale is not None:
        raise ValueError("per_token_scale is not supported for MXFP8 activations")
    if is_mxfp8 and output_dtype is not torch.bfloat16:
        raise ValueError("MXFP8 activations support only torch.bfloat16 output")
    if is_mxfp8 and not swap_ab:
        if not use_fused_finalize:
            raise ValueError(
                "MXFP8 activations require fused finalize with swap_ab=False"
            )
        if situ_beta is not None or situ_linear_beta is not None:
            raise ValueError("SiTU with MXFP8 activations requires swap_ab=True")
    validate_cute_dsl_moe_clamped_relu2_config(
        activation, clamped_relu2_limit, x.device
    )
    validate_cute_dsl_moe_situ_config(activation, situ_beta, situ_linear_beta)
    if is_mxfp8:
        # The localized path may pass no full-width weights: check each shard.
        for w1_, w1_sf_, w2_, w2_sf_ in (
            [(w1_weight, w1_weight_sf, w2_weight, w2_weight_sf)]
            if localized_weights is None
            else [
                (s["w1_weight"], s["w1_weight_sf"], s["w2_weight"], s["w2_weight_sf"])
                for s in localized_weights
            ]
        ):
            validate_w4a8_inputs(
                x,
                x_sf,
                token_final_scales,
                w1_,
                w1_sf_,
                w2_,
                w2_sf_,
                weight_elems_per_byte=weight_elems_per_byte,
            )

    validate_pre_fc2_routing(
        routing_weights_before_fc2,
        "w4a8" if is_mxfp8 else "w4a4",
        activation,
        output_dtype,
        swap_ab,
        per_token_scale=per_token_scale is not None,
        localized_weights=localized_weights is not None,
    )
    if routing_weights_before_fc2:
        if (
            tile_size != PRE_FC2_TILE_SIZE
            or gemm1_mma_tiler_mn != PRE_FC2_MMA_SHAPE
            or gemm2_mma_tiler_mn != PRE_FC2_MMA_SHAPE
            or gemm1_cluster_shape_mn != PRE_FC2_CLUSTER_SHAPE
            or gemm2_cluster_shape_mn != PRE_FC2_CLUSTER_SHAPE
            or gemm1_mma_tiler is not None
            or gemm2_mma_tiler is not None
        ):
            raise ValueError(
                "Pre-FC2 routing weighting requires single-CTA 128x128 tactics"
            )
        from ._routed_nvfp4 import (
            _nvfp4_moe_with_pre_fc2_routing_weights,
            _validate_pre_fc2_inputs,
            _validate_pre_fc2_output,
        )

        _validate_pre_fc2_inputs(
            x,
            x_sf,
            token_selected_experts,
            token_final_scales,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
            fc2_input_scale,
        )
        if token_selected_experts.shape[1] != top_k:
            raise ValueError("top_k must match the routing tensors")
        if w1_weight.shape[0] != num_local_experts:
            raise ValueError("num_local_experts must match the expert weights")
        if (
            num_local_experts <= 0
            or local_expert_offset < 0
            or local_expert_offset + num_local_experts > num_experts
        ):
            raise ValueError("Local expert range must be within num_experts")
        if moe_output is not None:
            _validate_pre_fc2_output(
                moe_output, x, x.shape[0], x.shape[1] * NVFP4_VALUES_PER_BYTE
            )
        # The output is zeroed in-stream before GEMM1 (see _routed_nvfp4).
        use_async_memset = False

    num_tokens = token_selected_experts.size(0)
    fc2_split = _localized_fc2_split(localized_options)
    hidden_size = _moe_hidden_size(w2_weight, localized_weights, fc2_split)
    use_per_token_activation = per_token_scale is not None

    # A pinned recipe is either honored or refused: the GEMM2-input quantizer
    # only measures what it claims to when fc2_input_scale came from the same
    # recipe. An omitted argument keeps the pre-existing behaviour and reads
    # neither the environment nor the scale here.
    if use_per_token_activation and nvfp4_4over6 is not _UNSET:
        _check_gemm2_input_scale(fc2_input_scale, resolve_nvfp4_4over6(nvfp4_4over6))
    # locality-domain localization. Reject the paths the fan-out does not implement rather
    # than silently diverging from them.
    use_localized_path = localized_weights is not None
    if use_localized_path:
        if is_mxfp8 and (weight_dtype != "float8_e4m3fn" or fc2_split != "k"):
            raise NotImplementedError(
                "locality-domain localization of MXFP8 activations is implemented for "
                "MXFP8 weights with localized_options fc2_split='k' only"
            )
        if not is_mxfp8 and fc2_split != "n":
            raise NotImplementedError(
                "locality-domain localization of W4A4 is implemented for fc2_split='n' only"
            )
        if is_mxfp8 and swap_ab:
            raise NotImplementedError(
                "locality-domain localization of MXFP8 requires swap_ab=False"
            )
        if len(localized_weights) != 2:
            raise ValueError(
                "locality-domain localization requires exactly two weight shards, "
                f"got {len(localized_weights)}"
            )
        if localized_streams is None or len(localized_streams) != len(
            localized_weights
        ):
            raise ValueError(
                f"localized_weights ({len(localized_weights)} shards) needs one green-context "
                f"stream per die, got "
                f"{None if localized_streams is None else len(localized_streams)}"
            )
        if sm_count is None:
            raise ValueError(
                "locality-domain localization requires the per-domain SM count"
            )
        if use_per_token_activation:
            raise NotImplementedError(
                "locality-domain localization does not support per-token activation scales: "
                "the Rubin gather kernel has no a_per_token_scale_ptr parameter."
            )
        if not use_fused_finalize:
            raise NotImplementedError(
                "locality-domain localization requires use_fused_finalize=True; the "
                "deterministic path's moe_unpermute reduction is not split-aware."
            )
        if fc2_split == "n" and not hasattr(torch.cuda, "execute_on_streams"):
            raise RuntimeError(
                "Localized MoE execution requires torch.cuda.execute_on_streams. "
                "Please install a PyTorch build that provides this API."
            )
        # The generic async-memset path cannot be composed with the localized
        # fork/join. The localized path orders its optional memset stream
        # explicitly below.
        use_async_memset = False

    if moe_output is None:
        moe_output = torch.empty(
            (num_tokens, hidden_size),
            dtype=output_dtype,
            device=x.device,
        )
    else:
        assert moe_output.size(0) == num_tokens, (
            f"moe_output must be sliced to num_tokens rows before calling "
            f"_moe_core_impl (got {moe_output.size(0)}, expected {num_tokens})"
        )

    if routing_weights_before_fc2 and num_tokens == 0:
        return moe_output

    # Fused finalize overlaps output zeroing with GEMM1.
    if use_async_memset and use_fused_finalize:
        if aux_stream is None or main_event is None or memset_event is None:
            resources = _get_cuda_graph_resources()
            aux_stream = aux_stream or resources["aux_stream"]
            main_event = main_event or resources["main_event"]
            memset_event = memset_event or resources["memset_event"]

    is_rubin = gemm1_mma_tiler is not None and gemm1_mma_inst_shape is not None
    gather_gemm: Callable[..., Tuple[torch.Tensor, Optional[torch.Tensor]]]
    finalize_gemm: Callable[..., torch.Tensor]
    if swap_ab:
        for phase, mma_tiler_mn in (
            ("GEMM1", gemm1_mma_tiler_mn),
            ("GEMM2", gemm2_mma_tiler_mn),
        ):
            if mma_tiler_mn[1] != tile_size:
                raise ValueError(
                    f"Blackwell {phase} routed-token N={mma_tiler_mn[1]} must match "
                    f"the routing tile_size={tile_size}."
                )
        from .blackwell.moe_swap_ab import (
            launch_gather_gemm,
            launch_finalize_gemm,
        )

        gather_gemm = launch_gather_gemm
        finalize_gemm = launch_finalize_gemm
        gemm1_options: Dict[str, Any] = {
            "k_steps": gemm1_k_steps,
            "use_dynamic_scheduler": gemm1_use_dynamic_scheduler,
        }
        gemm2_options: Dict[str, Any] = {
            "k_steps": gemm2_k_steps,
            "use_dynamic_scheduler": gemm2_use_dynamic_scheduler,
        }
    else:
        gather_gemm = blockscaled_contiguous_gather_grouped_gemm_act_fusion
        finalize_gemm = blockscaled_contiguous_grouped_gemm_finalize_fusion
        gemm1_options = {
            "mma_tiler": gemm1_mma_tiler,
            "mma_inst_shape": gemm1_mma_inst_shape,
        }
        gemm2_options = {
            "mma_tiler": gemm2_mma_tiler,
            "mma_inst_shape": gemm2_mma_inst_shape,
        }
    # Reject before routing so an unsupported call does no GPU work. A Rubin tactic
    # implies SM107; MXFP8 runs the SM100-family kernels on SM107, so without a Rubin
    # tactic the localized path is gated on the device itself.
    if (
        use_localized_path
        and not is_rubin
        and torch.cuda.get_device_capability(x.device) != (10, 7)
    ):
        raise NotImplementedError("locality-domain localization is Rubin (SM107) only")
    if use_localized_path and fc2_split == "n" and not is_rubin:
        raise NotImplementedError(
            "locality-domain localization with fc2_split='n' needs the SM107 kernels; "
            "pass gemm1_mma_tiler / gemm1_mma_inst_shape."
        )

    # Rubin clusters that span several routing tiles along M are filtered out
    # in tuner.get_valid_tactics; this is the backstop for callers that pass
    # tactic parameters directly. A 2-CTA MMA (mma_inst_shape[0] == 256) with
    # cluster_shape_m == 2 covers exactly one routing tile and is supported.
    if is_rubin:
        for name, mma_tiler, mma_inst_shape, cluster_shape_mn in (
            ("gemm1", gemm1_mma_tiler, gemm1_mma_inst_shape, gemm1_cluster_shape_mn),
            ("gemm2", gemm2_mma_tiler, gemm2_mma_inst_shape, gemm2_cluster_shape_mn),
        ):
            if mma_tiler is None or mma_inst_shape is None:
                # No MMA CTA group size to check the cluster against, so
                # keep requiring a single-CTA cluster along M.
                supported = cluster_shape_mn[0] == 1
            else:
                supported = rubin_moe_cluster_covers_one_tile(
                    tile_size, mma_tiler, mma_inst_shape, cluster_shape_mn
                )
            if not supported:
                raise NotImplementedError(
                    f"Rubin MoE {name} with mma_tiler={mma_tiler}, "
                    f"mma_inst_shape={mma_inst_shape}, "
                    f"cluster_shape_m={cluster_shape_mn[0]} at tile_size="
                    f"{tile_size} is not supported. Each cluster must cover "
                    "exactly one routing tile (mma_tiler[0] == tile_size and "
                    "cluster_shape_m equal to the MMA CTA group size: 2 for a "
                    "2-CTA mma_inst_shape[0] == 256, else 1). A cluster over "
                    "several routing tiles would need the tile count rounded "
                    "up to a multiple of the cluster and tile_idx_to_expert_idx "
                    "/ tile_idx_to_mn_limit initialized past "
                    "num_non_exiting_tiles to match."
                )

    # Reuse the caller's stream only within this invocation. Any temporary
    # stream switch must restore it before the next main-stream operation.
    main_stream = (
        torch.cuda.current_stream() if use_async_memset and use_fused_finalize else None
    )
    if main_stream is not None and not swap_ab and not use_localized_path:
        gemm1_options["_main_stream"] = main_stream
        gemm2_options["_main_stream"] = main_stream

    # Step 1: Sort tokens by expert
    moe_sort_kwargs = moe_sort_buffers or {}
    (
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=local_expert_offset,
        num_local_experts=num_local_experts,
        tile_tokens_dim=tile_size,
        enable_pdl=enable_pdl,
        _main_stream=main_stream,
        **moe_sort_kwargs,
    )

    if routing_weights_before_fc2:
        return _nvfp4_moe_with_pre_fc2_routing_weights(
            x,
            x_sf,
            token_final_scales,
            token_selected_experts,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            fc2_input_scale,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            clamped_relu2_limit,
            moe_output,
            use_fused_finalize,
            enable_pdl,
        )

    if use_localized_path and fc2_split == "k":
        return _localized_intermediate_split_pipelines(
            x=x,
            x_sf=x_sf,
            w1_alpha=w1_alpha,
            w2_alpha=w2_alpha,
            token_final_scales=token_final_scales,
            localized_weights=localized_weights,
            localized_streams=localized_streams,
            localized_options=localized_options or {},
            sm_count=sm_count,
            moe_output=moe_output,
            num_tokens=num_tokens,
            top_k=top_k,
            gated=gated,
            weight_dtype=weight_dtype,
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            clamped_relu2_limit=clamped_relu2_limit,
            output_dtype=output_dtype,
            enable_pdl=enable_pdl,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            gemm1_mma_tiler_mn=gemm1_mma_tiler_mn,
            gemm1_cluster_shape_mn=gemm1_cluster_shape_mn,
            gemm2_mma_tiler_mn=gemm2_mma_tiler_mn,
            gemm2_cluster_shape_mn=gemm2_cluster_shape_mn,
        )

    if use_localized_path:
        # Allocate once: both domains fill disjoint columns of this buffer.
        permuted_m = permuted_idx_to_expanded_idx.shape[0]
        sf_vec_size = 16  # NVFP4
        # Captured before any fork: both fan-outs and the memset between them are
        # ordered against this stream.
        localization_main_stream = torch.cuda.current_stream()

        n_per_die = localized_weights[0]["w1_weight"].shape[1]
        if any(s["w1_weight"].shape[1] != n_per_die for s in localized_weights):
            raise ValueError(
                "locality-domain shards must be equal width; got "
                f"{[s['w1_weight'].shape[1] for s in localized_weights]}"
            )
        # Mirrors the dispatcher's own intermediate_size: a gated w1 packs gate+up,
        # so each die contributes half its rows as output columns.
        localized_intermediate_size = len(localized_weights) * (
            n_per_die // (2 if gated else 1)
        )
        # The scale-factor layout tiles M by 128 (see the dispatcher's own
        # allocation, which this mirrors). A non-multiple would silently undersize
        # a buffer that BOTH kernel launches write into.
        if permuted_m % 128 != 0:
            raise ValueError(
                f"locality-domain mode requires permuted_m ({permuted_m}) to be a multiple of 128 "
                "for the shared scale-factor buffer"
            )
        if gemm1_out is None:
            gemm1_out = torch.empty(
                (permuted_m, localized_intermediate_size // 2),  # 2 fp4 per byte
                dtype=torch.uint8,
                device=x.device,
            )
        if gemm1_out_scale is None:
            gemm1_out_scale = torch.empty(
                (
                    32,
                    4,
                    permuted_m // 128,
                    4,
                    (localized_intermediate_size // sf_vec_size) // 4,
                    1,
                ),
                dtype=torch.uint8,
                device=x.device,
            )

    # Record event for async memset synchronization
    if use_async_memset and use_fused_finalize:
        main_event.record(main_stream)
        moe_output.record_stream(aux_stream)

    # Step 2: GEMM1 + activation
    a_dtype = "float8_e4m3fn" if is_mxfp8 else "float4_e2m1fn"
    sf_dtype = "float8_e8m0fnu" if is_mxfp8 else "float8_e4m3fn"
    sf_vec_size = 32 if is_mxfp8 else 16
    c_dtype = (
        "float8_e4m3fn"
        if is_mxfp8
        else _intermediate_c_dtype(output_dtype)
        if use_per_token_activation
        else "float4_e2m1fn"
    )
    intermediate_per_token_scale = None
    if use_localized_path:
        # execute_on_streams forks and joins the main stream, ordering
        # both domains after moe_sort and before consumers of the shared output.
        # The join also orders buffer reuse; record_stream is unnecessary and
        # could leave allocator events referencing destroyed green streams.
        # Per-expert/global scales are shared because only N is partitioned.
        def _fc1_die(i):
            """Compute domain i's FC1 shard on its current CUDA stream."""
            shard = localized_weights[i]
            blockscaled_contiguous_gather_grouped_gemm_act_fusion(
                a=x,
                b=shard["w1_weight"],
                a_scale=x_sf,
                b_scale=shard["w1_weight_sf"],
                alpha=w1_alpha,
                tile_idx_to_expert_idx=tile_idx_to_expert_idx,
                tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                token_id_mapping=permuted_idx_to_expanded_idx,
                num_non_exiting_tiles=num_non_exiting_tiles,
                out=gemm1_out,
                out_scale=gemm1_out_scale,
                global_scale=fc2_input_scale,
                a_per_token_scale=None,
                c_dtype=c_dtype,
                a_dtype=a_dtype,
                b_dtype="float4_e2m1fn",
                sf_dtype=sf_dtype,
                sf_vec_size=sf_vec_size,
                quantize_output=True,
                topk=top_k,
                mma_tiler_mn=gemm1_mma_tiler_mn,
                cluster_shape_mn=gemm1_cluster_shape_mn,
                mma_tiler=gemm1_mma_tiler,
                mma_inst_shape=gemm1_mma_inst_shape,
                sm_count=sm_count,
                domain_id=i,
                enable_pdl=enable_pdl,
                activation_type=activation.value,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                clamped_relu2_limit=clamped_relu2_limit,
                gated=gated,
            )

        localized_memset_done = None
        if use_fused_finalize and localized_memset_stream is not None:
            localized_memset_done = torch.cuda.Event()
            localized_memset_stream.wait_stream(localization_main_stream)
            with torch.cuda.stream(localized_memset_stream):
                moe_output_memset_inplace(moe_output)
                localized_memset_done.record(localized_memset_stream)

        try:
            torch.cuda.execute_on_streams(
                localized_streams, _fc1_die, range(len(localized_streams))
            )
        except BaseException:
            # Older executors skip the join when a callback raises.
            for stream in localized_streams:
                localization_main_stream.wait_stream(stream)
            raise
        finally:
            if localized_memset_done is not None:
                localization_main_stream.wait_event(localized_memset_done)
        intermediate, intermediate_sf = gemm1_out, gemm1_out_scale
    else:
        intermediate, intermediate_sf = gather_gemm(
            a=x,
            b=w1_weight,
            a_scale=x_sf,
            b_scale=w1_weight_sf,
            alpha=w1_alpha,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            token_id_mapping=permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            out=gemm1_out,
            out_scale=None if use_per_token_activation else gemm1_out_scale,
            global_scale=(
                fc2_input_scale
                if not is_mxfp8 and not use_per_token_activation
                else None
            ),
            a_per_token_scale=per_token_scale,
            c_dtype=c_dtype,
            a_dtype=a_dtype,
            b_dtype=weight_dtype,
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
            quantize_output=not use_per_token_activation,
            topk=top_k,
            mma_tiler_mn=gemm1_mma_tiler_mn,
            cluster_shape_mn=gemm1_cluster_shape_mn,
            enable_pdl=enable_pdl,
            activation_type=activation.value,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            clamped_relu2_limit=clamped_relu2_limit,
            gated=gated,
            **gemm1_options,
        )
    if use_per_token_activation:
        if swap_ab:
            expected_active_rows = max(
                tile_size,
                (num_tokens * top_k * num_local_experts) // max(num_experts, 1),
            )
            # Dynamic-N Swap-AB GEMM2 only reads scale rows up to the 16-row MMA
            # alignment boundary inside each routed group; skip zeroing trailing
            # unread inactive rows.
            intermediate, intermediate_sf, intermediate_per_token_scale = (
                _nvfp4_quantize_per_token_cute_dsl(
                    intermediate,
                    fc2_input_scale,
                    sf_layout=SF_LAYOUT_128x4,
                    enable_pdl=enable_pdl,
                    nvfp4_4over6=nvfp4_4over6,
                    valid_rows=total_num_padded_tokens,
                    row_limits=tile_idx_to_mn_limit,
                    rows_per_group=tile_size,
                    sf_rows_per_group=(tile_size + 127) // 128 * 128,
                    expected_rows=min(intermediate.shape[0], expected_active_rows),
                    sf_zero_alignment=16 if tile_size % 16 == 0 else 0,
                )
            )
        else:
            intermediate, intermediate_sf, intermediate_per_token_scale = (
                nvfp4_quantize_per_token_cute_dsl(
                    intermediate,
                    fc2_input_scale,
                    sf_layout=SF_LAYOUT_128x4,
                    enable_pdl=enable_pdl,
                    nvfp4_4over6=nvfp4_4over6,
                )
            )
        intermediate_sf = convert_sf_to_mma_layout(
            intermediate_sf,
            m=intermediate_sf.shape[0] if swap_ab else intermediate.shape[0],
            k=intermediate.shape[1] * 2,
            num_groups=1,
            sf_vec_size=16,
        )

    # Atomic finalize requires a zeroed token output. Deterministic finalize
    # writes each route to a unique scratch row.
    if use_fused_finalize:
        if use_async_memset:
            # Keep the caller's current stream unchanged throughout the fork.
            main_event.wait(aux_stream)
            _moe_output_memset_on_stream(moe_output, aux_stream.cuda_stream)
            memset_event.record(aux_stream)
            memset_event.wait(main_stream)
        elif use_localized_path:
            if localized_memset_done is None:
                # Pin to the main stream explicitly. The FC2 fan-out below forks
                # from it, so every die observes the zeroed output.
                with torch.cuda.stream(localization_main_stream):
                    moe_output_memset_inplace(moe_output)
        else:
            moe_output_memset_inplace(moe_output)
        gemm2_output = moe_output
    else:
        gemm2_output = torch.empty(
            (
                permuted_idx_to_expanded_idx.numel() if swap_ab else num_tokens * top_k,
                hidden_size,
            ),
            dtype=output_dtype,
            device=x.device,
        )

    # Step 3: GEMM2 with optional atomic finalize
    if gemm2_epilogue is not None and (use_localized_path or swap_ab):
        raise ValueError(
            "gemm2_epilogue is not supported on the localized or swap_ab path"
        )
    if gemm2_epilogue is not None:
        gemm2_options.update(
            raster_along_m=gemm2_raster_along_m,
            num_c_stage=gemm2_epilogue[0],
            num_store_warps=gemm2_epilogue[1],
            swizzle_size=gemm2_epilogue[2],
            use_l2_hints=len(gemm2_epilogue) > 3 and bool(gemm2_epilogue[3]),
        )
    if use_localized_path:
        # Both domains read the joined FC1 output and write disjoint hidden
        # columns. Each contracts the full intermediate, so no reduction is needed.
        def _fc2_die(i):
            """Compute domain i's output columns using the full intermediate."""
            shard = localized_weights[i]
            blockscaled_contiguous_grouped_gemm_finalize_fusion(
                a=intermediate,
                b=shard["w2_weight"],
                a_scale=intermediate_sf,
                b_scale=shard["w2_weight_sf"],
                alpha=w2_alpha,
                tile_idx_to_expert_idx=tile_idx_to_expert_idx,
                num_non_exiting_tiles=num_non_exiting_tiles,
                tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
                token_final_scales=token_final_scales,
                out=gemm2_output,
                a_per_token_scale=None,
                a_dtype=a_dtype,
                b_dtype="float4_e2m1fn",
                sf_dtype=sf_dtype,
                sf_vec_size=sf_vec_size,
                out_dtype=_intermediate_c_dtype(output_dtype),
                mma_tiler_mn=gemm2_mma_tiler_mn,
                cluster_shape_mn=gemm2_cluster_shape_mn,
                mma_tiler=gemm2_mma_tiler,
                mma_inst_shape=gemm2_mma_inst_shape,
                sm_count=sm_count,
                domain_id=i,
                enable_pdl=enable_pdl,
                use_fused_finalize=use_fused_finalize,
            )

        try:
            torch.cuda.execute_on_streams(
                localized_streams, _fc2_die, range(len(localized_streams))
            )
        except BaseException:
            for stream in localized_streams:
                localization_main_stream.wait_stream(stream)
            raise
    else:
        finalize_gemm(
            a=intermediate,
            b=w2_weight,
            a_scale=intermediate_sf,
            b_scale=w2_weight_sf,
            alpha=w2_alpha,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            token_final_scales=token_final_scales,
            out=gemm2_output,
            a_per_token_scale=intermediate_per_token_scale,
            a_dtype=a_dtype,
            b_dtype=weight_dtype,
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
            out_dtype=_intermediate_c_dtype(output_dtype),
            mma_tiler_mn=gemm2_mma_tiler_mn,
            cluster_shape_mn=gemm2_cluster_shape_mn,
            enable_pdl=enable_pdl,
            use_fused_finalize=use_fused_finalize,
            **gemm2_options,
        )

    # Step 4: Deterministic routing-weight reduction
    if not use_fused_finalize:
        moe_unpermute(
            permuted_input=gemm2_output,
            output=moe_output,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            topk_scales=token_final_scales,
            num_tokens=num_tokens,
            top_k=top_k,
            input_is_expanded=not swap_ab,
            enable_pdl=enable_pdl,
            expected_active_slots=max(
                1, (top_k * num_local_experts) // max(num_experts, 1)
            ),
        )

    return moe_output[:num_tokens]


# =============================================================================
# Wrapper API (Class-based, CUDA Graph Compatible)
# =============================================================================


class _W4A4Workspace:
    """Fixed storage for one wrapper's routing and packed GEMM1 outputs."""

    def __init__(
        self,
        capacity: int,
        top_k: int,
        local_experts: int,
        intermediate_size: int,
        device: str,
    ):
        self.capacity = capacity
        self.top_k = top_k
        self.local_experts = local_experts
        # A smaller tile can need more descriptors, while a larger tile
        # can need more padded rows. Bound each independently.
        tiles = {
            tile: get_max_num_tiles(capacity, top_k, local_experts, tile)
            for tile in VALID_TILE_SIZES
        }
        rows = max(tile * count for tile, count in tiles.items())
        if rows > torch.iinfo(torch.int32).max:
            raise ValueError("Workspace padded row indices must fit in int32")
        self.routing = _allocate_moe_sort_buffers(
            capacity, top_k, max(tiles.values()), rows, device
        )
        self.packed = torch.empty(
            (rows, intermediate_size // NVFP4_VALUES_PER_BYTE),
            dtype=torch.uint8,
            device=device,
        )
        # GEMM1 stores scales in 128-row by 4-block atoms. Slice whole
        # atoms before viewing the active prefix in MMA layout.
        atom_width = NVFP4_BLOCK_SIZE * NVFP4_SF_TILE_COLS
        self.scale_cols = (intermediate_size + atom_width - 1) // atom_width
        self.scales = torch.empty(
            (
                rows // NVFP4_SF_TILE_ROWS,
                NVFP4_SF_TILE_ROWS * NVFP4_SF_TILE_COLS * self.scale_cols,
            ),
            dtype=torch.uint8,
            device=device,
        )

    def views(
        self, num_tokens: int, tile_size: int, per_token: bool
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if tile_size not in VALID_TILE_SIZES:
            raise ValueError(f"Unsupported workspace tile size {tile_size}")
        tiles = get_max_num_tiles(num_tokens, self.top_k, self.local_experts, tile_size)
        rows = tiles * tile_size
        # Kernel shapes depend on these extents, including for smaller
        # replays on a wrapper shared by several graphs.
        routing = self.routing.copy()
        for key in ("out_tile_idx_to_expert_idx", "out_tile_idx_to_mn_limit"):
            routing[key] = routing[key][:tiles]
        key = "out_expanded_idx_to_permuted_idx"
        routing[key] = routing[key][:num_tokens]
        key = "out_permuted_idx_to_expanded_idx"
        routing[key] = routing[key][:rows]
        if per_token:
            # The per-token path emits an unquantized intermediate.
            return routing, None, None
        m_tiles = rows // NVFP4_SF_TILE_ROWS
        scales = self.scales[:m_tiles].view(32, 4, m_tiles, 4, self.scale_cols, 1)
        return routing, self.packed[:rows], scales


class CuteDslMoEWrapper:
    """Wrapper class for CuteDSL MoE with CUDA graph and auto-tuning support.

    With `use_cuda_graph=True`, the wrapper creates persistent CUDA stream
    and event resources outside graph capture, enabling async-memset / GEMM1
    overlap during capture and replay. Auto-tuning is supported via the `tactic`
    parameter or `autotune()` context.

    Supported architectures: SM100, SM103, and SM107. W4A8 and W8A8 are limited to
    SM100 and SM103.
    SM8x runs the SM80 path of :func:`cute_dsl_fused_moe`.

    Attributes:
        num_experts: Total number of experts.
        top_k: Number of experts per token.
        hidden_size: Hidden dimension size.
        intermediate_size: Intermediate dimension size.
        use_cuda_graph: Whether the wrapper holds persistent stream/event
            resources for CUDA graph capture.
        use_fused_finalize: Use atomic fused finalize; otherwise use the
            deterministic two-stage finalize.
        quant_mode: Selected W4A4, W4A8, W8A8, or W4A16 compute mode.
        max_num_tokens: Deprecated; accepted for backwards compatibility
            but ignored.

    Example (CUDA Graph):
        >>> moe = CuteDslMoEWrapper(
        ...     num_experts=256, top_k=8,
        ...     hidden_size=7168, intermediate_size=2048,
        ...     use_cuda_graph=True,
        ... )
        >>> # Warmup
        >>> for _ in range(3):
        ...     output = moe.run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, ...)
        >>> # Capture
        >>> g = torch.cuda.CUDAGraph()
        >>> with torch.cuda.graph(g):
        ...     output = moe.run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, ...)
        >>> # Replay
        >>> g.replay()

    Example (Auto-tuning):
        >>> moe = CuteDslMoEWrapper(num_experts=256, top_k=8, ...)
        >>> # Run with auto-tuning
        >>> with autotune(True):
        ...     output = moe.run(x, x_sf, topk_ids, topk_weights, w1, w1_sf, ...)
    """

    @supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
    @flashinfer_api
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        use_cuda_graph: bool = False,
        max_num_tokens: Optional[int] = None,
        num_local_experts: Optional[int] = None,
        local_expert_offset: int = 0,
        tile_size: int = 128,
        sf_vec_size: int = 16,
        output_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        enable_pdl: bool = True,
        activation_type: int = ActivationType.Swiglu.value,
        swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
        swiglu_beta: float = DEFAULT_SWIGLU_BETA,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
        use_fused_finalize: bool = True,
        quant_mode: str = "w4a4",
        clamped_relu2_limit: Optional[torch.Tensor] = None,
        swap_ab: bool = False,
        *,
        routing_weights_before_fc2: bool = False,
        workspace_max_tokens: Optional[int] = None,
    ):
        r"""Configure the CuTe-DSL block-scaled fused-MoE wrapper.

        Parameters
        ----------
        num_experts : int
            Total number of experts.
        top_k : int
            Number of experts routed to per token.
        hidden_size : int
            Hidden dimension size.
        intermediate_size : int
            Intermediate dimension size after the fused activation.
        use_cuda_graph : bool
            Create persistent CUDA stream/events for W4A4 async-memset
            overlap. W4A16 is CUDA-graph safe without those resources.
            Defaults to ``False``.
        max_num_tokens : Optional[int]
            Deprecated; accepted for backwards compatibility but ignored.
        workspace_max_tokens : Optional[int]
            Opt in to persistent routing and packed GEMM1 buffers for up to
            this many tokens per call. Supported for W4A4 on SM10x with
            ``swap_ab=False`` and ``routing_weights_before_fc2=False``.
            Calls with per-token scales reuse only routing buffers. The
            returned output still has its own storage. Defaults to ``None``,
            which keeps per-call allocation.

            Each wrapper retains its own workspace. Share a wrapper across
            compatible layers to limit memory use. Serialize calls and graph
            replays using the same workspace, and keep the wrapper alive
            until all work and replays have completed. Use separate wrappers
            for overlapping executions. Larger batches require a new wrapper.
        num_local_experts : Optional[int]
            Local experts for expert parallelism.  Defaults to
            ``num_experts``.
        local_expert_offset : int
            Offset of local experts in the global expert space.  Defaults
            to ``0``.
        tile_size : int
            Tile size for ``moe_sort``.  Defaults to ``128``.
        sf_vec_size : int
            Scale-factor vector size.  Defaults to ``16``.
        output_dtype : torch.dtype
            Output dtype.  Defaults to ``torch.bfloat16``.
        device : str
            Device on which to allocate buffers.  Defaults to ``"cuda"``.
        enable_pdl : bool
            Enable Programmatic Dependent Launch.  Defaults to ``True``.
        activation_type : int
            FC1 activation type. Use ``ActivationType.Swiglu`` for gated
            SwiGLU/SiTU, ``ActivationType.GegluTanh`` for tanh-approximate
            GeGLU, ``ActivationType.Relu2`` for non-gated ReLU^2, and
            ``ActivationType.ClampedRelu2`` for non-gated clamped ReLU^2
            (requires ``clamped_relu2_limit``). Setting ``situ_beta`` selects
            SiTU.
        swiglu_alpha, swiglu_beta, swiglu_limit : float
            SwiGLU parameters. ``swiglu_oai`` is represented as
            ``ActivationType.Swiglu`` with non-default values.
        situ_beta : Optional[float]
            When set with ``ActivationType.Swiglu``, use the SiTU gate
            ``beta * tanh(gate / beta) * sigmoid(gate)``.
        situ_linear_beta : Optional[float]
            Optional SiTU tanh clamp for the up branch.
        use_fused_finalize : bool
            Use atomic fused finalize; otherwise use the deterministic
            two-stage finalize. Defaults to ``True``.
        quant_mode : str
            Compute mode: ``"w4a4"``, ``"w4a8"``, ``"w4a16"``, or ``"mxfp8"``.
            Defaults to ``"w4a4"``. ``"nvfp4"`` is a deprecated alias for
            ``"w4a4"``. W4A8 uses packed MXFP4 weights and MXFP8 activations;
            W8A8 uses float8_e4m3fn weights and activations. Both use E8M0
            block-32 scales, BF16 output, and either finalize mode on Blackwell
            (SM100/SM103) with ``swap_ab=True``, including SiTU. The existing
            path requires fused finalize and does not support SiTU. Neither
            mode supports Rubin or per-token scales.
        swap_ab : bool
            Select the optimized SM100/SM103 implementation. Gated FC1 weights
            and scales must use up16/gate16 rows when True, or the existing
            up64/gate64 rows when False (default). W4A16 always uses weights
            on A and activations on B; False handles the original 64-row
            layout with an in-kernel transpose.
        clamped_relu2_limit : Optional[torch.Tensor]
            Model-wide positive clamp scale ``L`` for
            ``ActivationType.ClampedRelu2``, provided as a one-element float32
            CUDA tensor of shape ``(1,)``, as in :func:`cutlass_fused_moe`.
            ClampedRelu2 computes ``relu(L * tanh(x / L)) ** 2`` on the
            alpha-scaled FC1 output ``x`` (equivalently
            ``(L * tanh(relu(x) / L)) ** 2``). The kernel reads the tensor at
            runtime, so its value may be updated in place (e.g. between CUDA
            graph replays) without recompiling. Required with ``ClampedRelu2``
            and rejected for every other activation. Not supported by
            ``"w4a16"``. On SM107, requires ``"w4a4"`` with
            ``routing_weights_before_fc2=True``.
        routing_weights_before_fc2 : bool
            Apply routing weights before GEMM2-input NVFP4 quantization,
            preserving BF16 rounding after GEMM1, clamping, squaring and
            weighting. Requires W4A4, ClampedRelu2, BF16 output,
            ``tile_size=128``, ``sf_vec_size=16`` and ``swap_ab=False``.
            Per-token scales are unsupported. See :func:`cute_dsl_fused_moe`.
        """
        activation, gated = normalize_cute_dsl_moe_activation_type(activation_type)
        quant_mode = _canonicalize_quant_mode(quant_mode)
        validate_cute_dsl_moe_clamped_relu2_config(activation, clamped_relu2_limit)
        validate_cute_dsl_moe_situ_config(activation, situ_beta, situ_linear_beta)
        _check_clamped_relu2_supported(
            activation, quant_mode, device, routing_weights_before_fc2
        )
        validate_pre_fc2_routing(
            routing_weights_before_fc2, quant_mode, activation, output_dtype, swap_ab
        )
        if routing_weights_before_fc2 and (
            tile_size != PRE_FC2_TILE_SIZE or sf_vec_size != NVFP4_BLOCK_SIZE
        ):
            raise ValueError(
                "Pre-FC2 routing weighting requires tile_size=128 and sf_vec_size=16"
            )
        self._workspace = None
        if workspace_max_tokens is not None:
            if (
                not isinstance(workspace_max_tokens, int)
                or isinstance(workspace_max_tokens, bool)
                or workspace_max_tokens <= 0
            ):
                raise ValueError("workspace_max_tokens must be a positive integer")
            if quant_mode != "w4a4" or swap_ab or routing_weights_before_fc2:
                raise ValueError(
                    "workspace_max_tokens requires W4A4 with swap_ab=False "
                    "and routing_weights_before_fc2=False"
                )
            local_experts = (
                num_experts if num_local_experts is None else num_local_experts
            )
            if (
                not 0 < top_k <= num_experts
                or local_experts <= 0
                or not 0 <= local_expert_offset <= num_experts - local_experts
            ):
                raise ValueError("Invalid expert range for W4A4 workspace")
            if (
                sf_vec_size != NVFP4_BLOCK_SIZE
                or min(hidden_size, intermediate_size) <= 0
                or hidden_size % NVFP4_VALUES_PER_BYTE
                or intermediate_size % NVFP4_VALUES_PER_BYTE
            ):
                raise ValueError(
                    "W4A4 workspace requires sf_vec_size=16 and positive even dimensions"
                )
            if (
                torch.device(device).type == "cuda"
                and torch.cuda.get_device_capability(device)[0] != 10
            ):
                raise ValueError("workspace_max_tokens requires SM10x")
            self._workspace = _W4A4Workspace(
                workspace_max_tokens,
                top_k,
                local_experts,
                intermediate_size,
                device,
            )
        self.routing_weights_before_fc2 = routing_weights_before_fc2
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.use_cuda_graph = use_cuda_graph
        self.num_local_experts = num_local_experts or num_experts
        self.local_expert_offset = local_expert_offset
        self.tile_size = tile_size
        self.sf_vec_size = sf_vec_size
        self.output_dtype = output_dtype
        self.device = device
        self.enable_pdl = enable_pdl
        self.activation_type: ActivationType = activation
        self.gated = gated
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.swiglu_limit = swiglu_limit
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta
        self.clamped_relu2_limit = clamped_relu2_limit
        self.use_fused_finalize = use_fused_finalize
        self.quant_mode = quant_mode
        self.swap_ab = swap_ab
        if swap_ab:
            from ..prepare import _cute_dsl_gated_weight_group_size

            _cute_dsl_gated_weight_group_size(torch.device(device), swap_ab)
        if quant_mode in ("w4a8", "mxfp8"):
            if not swap_ab:
                if not use_fused_finalize:
                    raise ValueError(
                        "MXFP8 activations require fused finalize with swap_ab=False"
                    )
                if situ_beta is not None or situ_linear_beta is not None:
                    raise ValueError(
                        "SiTU with MXFP8 activations requires swap_ab=True"
                    )
            if output_dtype is not torch.bfloat16:
                raise ValueError(
                    f"quant_mode={quant_mode!r} supports only bfloat16 output"
                )
            device_obj = torch.device(device)
            if (
                device_obj.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(device_obj) == (10, 7)
            ):
                raise ValueError(f"quant_mode={quant_mode!r} is not supported on SM107")
            if (
                quant_mode == "mxfp8"
                and device_obj.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(device_obj)[0] == 8
            ):
                raise NotImplementedError(
                    "On SM8x CuTe-DSL MoE runs W4A4, W4A16 and W4A8 on packed weights, "
                    "not quant_mode='mxfp8'."
                )

        # Persistent CUDA resources for async-memset / GEMM1 overlap. These
        # are created outside graph capture (so they can be reused inside it)
        # when ``use_cuda_graph=True``. When None, ``_moe_core_impl`` falls
        # back to module-level resources via ``_get_cuda_graph_resources``.
        self._aux_stream: Optional[torch.cuda.Stream] = None
        self._main_event: Optional[torch.cuda.Event] = None
        self._memset_event: Optional[torch.cuda.Event] = None

        self._runner: Optional[CuteDslFusedMoERunner] = None
        self._per_token_runner: Optional[CuteDslFusedMoERunner] = None
        self._w4a16_runner: Optional[CuteDslFusedMoEW4A16Runner] = None
        if quant_mode in ("w4a4", "w4a8", "mxfp8"):
            wrapper_ref = weakref.ref(self)

            def _forward_with_tactic_weak(*args, **kwargs):
                wrapper = wrapper_ref()
                if wrapper is None:
                    raise RuntimeError(
                        "CuteDslMoEWrapper was destroyed before runner invocation"
                    )
                return wrapper._forward_with_tactic(*args, **kwargs)

            # Create auto-tuner runner. Use a weak trampoline instead of a bound
            # method so the runner cannot keep CUDA graph resources alive after the
            # wrapper drops out of scope.
            self._runner = CuteDslFusedMoERunner(
                forward_impl=_forward_with_tactic_weak,
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=self.num_local_experts,
                local_expert_offset=local_expert_offset,
                use_fused_finalize=use_fused_finalize,
                output_dtype=output_dtype,
                enable_pdl=enable_pdl,
                activation_type=activation.value,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                clamped_relu2_limit=clamped_relu2_limit,
                use_per_token_activation=False,
                routing_weights_before_fc2=routing_weights_before_fc2,
                quant_mode=quant_mode,
                swap_ab=swap_ab,
            )
            if quant_mode == "w4a4" and not routing_weights_before_fc2:
                self._per_token_runner = CuteDslFusedMoERunner(
                    forward_impl=_forward_with_tactic_weak,
                    num_experts=num_experts,
                    top_k=top_k,
                    num_local_experts=self.num_local_experts,
                    local_expert_offset=local_expert_offset,
                    use_fused_finalize=use_fused_finalize,
                    output_dtype=output_dtype,
                    enable_pdl=enable_pdl,
                    activation_type=activation.value,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    swiglu_limit=swiglu_limit,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    clamped_relu2_limit=clamped_relu2_limit,
                    use_per_token_activation=True,
                    quant_mode=quant_mode,
                    swap_ab=swap_ab,
                )

            if use_cuda_graph and not routing_weights_before_fc2:
                self._aux_stream = torch.cuda.Stream(device=self.device)
                self._main_event = torch.cuda.Event()
                self._memset_event = torch.cuda.Event()
        elif quant_mode == "w4a16":
            self._w4a16_runner = CuteDslFusedMoEW4A16Runner(
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=self.num_local_experts,
                local_expert_offset=local_expert_offset,
                use_fused_finalize=use_fused_finalize,
                output_dtype=output_dtype,
                enable_pdl=enable_pdl,
                activation_type=activation.value,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                swap_ab=swap_ab,
            )
        else:
            raise ValueError(
                "quant_mode must be 'w4a4', 'w4a8', 'w4a16', or 'mxfp8' "
                f"(got {quant_mode!r})."
            )

    def _forward_with_tactic(
        self,
        x: torch.Tensor,
        x_sf: Optional[torch.Tensor],
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        w1_weight: torch.Tensor,
        w1_weight_sf: torch.Tensor,
        w1_alpha: torch.Tensor,
        fc2_input_scale: Optional[torch.Tensor],
        w2_weight: torch.Tensor,
        w2_weight_sf: torch.Tensor,
        w2_alpha: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int = 0,
        tile_size: int = 128,
        gemm1_mma_tiler_mn: Tuple[int, int] = (128, 128),
        gemm1_cluster_shape_mn: Tuple[int, int] = (1, 1),
        gemm2_mma_tiler_mn: Tuple[int, int] = (128, 128),
        gemm2_cluster_shape_mn: Tuple[int, int] = (1, 1),
        gemm1_mma_tiler=None,
        gemm1_mma_inst_shape=None,
        gemm2_mma_tiler=None,
        gemm2_mma_inst_shape=None,
        output_dtype: torch.dtype = torch.bfloat16,
        use_fused_finalize: bool = True,
        moe_output: Optional[torch.Tensor] = None,
        per_token_scale: Optional[torch.Tensor] = None,
        enable_pdl: bool = True,
        use_async_memset: bool = True,
        nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
        gemm1_k_steps: Optional[int] = None,
        gemm2_k_steps: Optional[int] = None,
        gemm1_use_dynamic_scheduler: bool = True,
        gemm2_use_dynamic_scheduler: bool = True,
        gemm2_raster_along_m: bool = False,
        gemm2_epilogue: Optional[Tuple[int, ...]] = None,
        workspace: Optional[_W4A4Workspace] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward implementation called by auto-tuner."""
        buffers = packed = scales = None
        if workspace is not None:
            buffers, packed, scales = workspace.views(
                token_selected_experts.size(0), tile_size, per_token_scale is not None
            )
        return _moe_core_impl(
            x=x,
            x_sf=x_sf,
            token_selected_experts=token_selected_experts,
            token_final_scales=token_final_scales,
            w1_weight=w1_weight,
            w1_weight_sf=w1_weight_sf,
            w1_alpha=w1_alpha,
            fc2_input_scale=fc2_input_scale,
            w2_weight=w2_weight,
            w2_weight_sf=w2_weight_sf,
            w2_alpha=w2_alpha,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tile_size=tile_size,
            gemm1_mma_tiler_mn=gemm1_mma_tiler_mn,
            gemm1_cluster_shape_mn=gemm1_cluster_shape_mn,
            gemm2_mma_tiler_mn=gemm2_mma_tiler_mn,
            gemm2_cluster_shape_mn=gemm2_cluster_shape_mn,
            gemm1_mma_tiler=gemm1_mma_tiler,
            gemm1_mma_inst_shape=gemm1_mma_inst_shape,
            gemm2_mma_tiler=gemm2_mma_tiler,
            gemm2_mma_inst_shape=gemm2_mma_inst_shape,
            moe_sort_buffers=buffers,
            gemm1_out=packed,
            gemm1_out_scale=scales,
            moe_output=moe_output,
            per_token_scale=per_token_scale,
            aux_stream=self._aux_stream,
            main_event=self._main_event,
            memset_event=self._memset_event,
            output_dtype=output_dtype,
            use_async_memset=use_async_memset,
            use_fused_finalize=use_fused_finalize,
            enable_pdl=enable_pdl,
            activation_type=self.activation_type.value,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
            situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta,
            clamped_relu2_limit=self.clamped_relu2_limit,
            routing_weights_before_fc2=self.routing_weights_before_fc2,
            nvfp4_4over6=nvfp4_4over6,
            gemm1_k_steps=gemm1_k_steps,
            gemm2_k_steps=gemm2_k_steps,
            gemm1_use_dynamic_scheduler=gemm1_use_dynamic_scheduler,
            gemm2_use_dynamic_scheduler=gemm2_use_dynamic_scheduler,
            swap_ab=self.swap_ab,
            gemm2_raster_along_m=gemm2_raster_along_m,
            gemm2_epilogue=gemm2_epilogue,
        )

    @flashinfer_api(trace=cute_dsl_moe_wrapper_run_trace)
    def run(
        self,
        x: torch.Tensor,
        x_sf: Optional[torch.Tensor],
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        w1_weight: torch.Tensor,
        w1_weight_sf: torch.Tensor,
        w1_alpha: torch.Tensor,
        fc2_input_scale: Optional[torch.Tensor],
        w2_weight: torch.Tensor,
        w2_weight_sf: torch.Tensor,
        w2_alpha: torch.Tensor,
        tactic: Optional[Tuple] = None,
        *,
        per_token_scale: Optional[torch.Tensor] = None,
        nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    ) -> torch.Tensor:
        r"""Run the CuTe-DSL fused-MoE forward pass.

        CUDA-graph safe when the wrapper was constructed with
        ``use_cuda_graph=True``.  Supports auto-tuning via the ``tactic``
        argument or the surrounding :func:`autotune` context manager.

        Parameters
        ----------
        x : torch.Tensor
            Packed NVFP4 input for ``quant_mode="w4a4"``, MXFP8 input for
            ``quant_mode="w4a8"`` or ``"mxfp8"``, or BF16 input for ``quant_mode="w4a16"``.
        x_sf : Optional[torch.Tensor]
            Scale factors for W4A4, W4A8, or W8A8;
            must be ``None`` for ``quant_mode="w4a16"``.
            On SM8x, W4A4's are linear per token, ``[num_tokens, K / 16]``.
        token_selected_experts : torch.Tensor
            Expert assignments of shape ``[num_tokens, top_k]``.
        token_final_scales : torch.Tensor
            Routing weights of shape ``[num_tokens, top_k]``.
        w1_weight : torch.Tensor
            GEMM1 weights (gate + up fused for gated activations, or a single
            projection for non-gated activations).
        w1_weight_sf : torch.Tensor
            Scale factors for ``w1_weight``.
        w1_alpha : torch.Tensor
            Per-expert global scale for GEMM1.
        fc2_input_scale : Optional[torch.Tensor]
            Global scale for W4A4 GEMM2 input quantization; must be ``None``
            for W4A8, W8A8, and W4A16.
        w2_weight : torch.Tensor
            GEMM2 weights (down projection).
        w2_weight_sf : torch.Tensor
            Scale factors for ``w2_weight``.
        w2_alpha : torch.Tensor
            Per-expert global scale for GEMM2.
        tactic : Optional[Tuple]
            Tactic tuple, or ``None`` for auto-selection via the runtime
            tuner.
        per_token_scale : Optional[torch.Tensor]
            Optional W4A4 per-token input row scale for GEMM1.
        nvfp4_4over6 : NVFP44Over6Config or None
            NVFP4 4over6 recipe for the W4A4 per-token requantization of the
            GEMM2 input; see :func:`cute_dsl_fused_moe`. Unset reads the
            environment, ``None`` turns 4over6 off, a pinned recipe requires
            ``per_token_scale`` and a matching ``fc2_input_scale``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``[num_tokens, hidden_size]``.
        """
        if self._workspace is not None:
            n = x.size(0)
            if n > self._workspace.capacity:
                raise ValueError(
                    f"{n} tokens exceed workspace_max_tokens={self._workspace.capacity}"
                )
            if any(
                t.device != self._workspace.packed.device
                for t in (
                    x,
                    token_selected_experts,
                    token_final_scales,
                    w1_weight,
                    w2_weight,
                )
            ):
                raise ValueError("Inputs and workspace must be on the same device")
            route_shape = (n, self.top_k)
            if (
                token_selected_experts.shape != route_shape
                or token_final_scales.shape != route_shape
            ):
                raise ValueError(
                    "Workspace expects routing tensors of shape [num_tokens, top_k]"
                )
            expected_rows = self.intermediate_size * (2 if self.gated else 1)
            packed_hidden = self.hidden_size // NVFP4_VALUES_PER_BYTE
            packed_intermediate = self.intermediate_size // NVFP4_VALUES_PER_BYTE
            if (
                x.shape != (n, packed_hidden)
                or w1_weight.shape
                != (self.num_local_experts, expected_rows, packed_hidden)
                or w2_weight.shape
                != (self.num_local_experts, self.hidden_size, packed_intermediate)
            ):
                raise ValueError(
                    "Input or weight dimensions do not match the W4A4 workspace"
                )
        if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 8:
            # SM8x: the functional API's SM80 path under this configuration.
            if w2_weight.shape[1] != self.hidden_size:
                raise ValueError(
                    f"w2_weight has {w2_weight.shape[1]} output rows, expected "
                    f"hidden_size={self.hidden_size}"
                )
            return cute_dsl_fused_moe(
                x, x_sf, token_selected_experts, token_final_scales, w1_weight, w1_weight_sf,
                w1_alpha, fc2_input_scale, w2_weight, w2_weight_sf, w2_alpha, self.num_experts,
                self.top_k, self.num_local_experts, self.local_expert_offset, self.output_dtype,
                enable_pdl=self.enable_pdl, activation_type=self.activation_type.value,
                swiglu_alpha=self.swiglu_alpha, swiglu_beta=self.swiglu_beta,
                swiglu_limit=self.swiglu_limit, situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta, quant_mode=self.quant_mode,
                per_token_scale=per_token_scale, tactic=tactic, nvfp4_4over6=nvfp4_4over6,
                clamped_relu2_limit=self.clamped_relu2_limit,
                routing_weights_before_fc2=self.routing_weights_before_fc2,
            )  # fmt: skip
        validate_pre_fc2_options(
            self.routing_weights_before_fc2,
            per_token_scale=per_token_scale is not None,
        )
        num_tokens = token_selected_experts.size(0)

        if self.quant_mode in ("w4a8", "mxfp8"):
            _validate_mxfp_weight_dtype(
                self.quant_mode, x, w1_weight, w2_weight, self.swap_ab
            )
            if per_token_scale is not None:
                raise ValueError(
                    "per_token_scale is not supported for MXFP8 activations"
                )
        if self.quant_mode == "w4a4" and x.dtype is not torch.uint8:
            raise TypeError("quant_mode='w4a4' requires packed uint8 input")

        moe_output = torch.empty(
            (num_tokens, self.hidden_size),
            dtype=self.output_dtype,
            device=x.device,
        )

        # Use auto-tuner for tactic selection
        tuner = AutoTuner.get()
        runner: CuteDslFusedMoERunner | CuteDslFusedMoEW4A16Runner | None

        if self.quant_mode in ("w4a4", "w4a8", "mxfp8"):
            use_per_token_activation = per_token_scale is not None
            runner = (
                self._per_token_runner if use_per_token_activation else self._runner
            )
            inputs = [
                x,
                x_sf,
                token_selected_experts,
                token_final_scales,
                w1_weight,
                w1_weight_sf,
                w1_alpha,
                fc2_input_scale,
                w2_weight,
                w2_weight_sf,
                w2_alpha,
            ]
            if use_per_token_activation:
                inputs.append(per_token_scale)
            inputs.append(moe_output)
            activation_name = (
                "Situ" if self.situ_beta is not None else self.activation_type.name
            )
            format_name = self.quant_mode
            op_name = f"CuteDslMoEWrapper::run::{format_name}::{activation_name}"
        elif self.quant_mode == "w4a16":
            if (
                x_sf is not None
                or fc2_input_scale is not None
                or per_token_scale is not None
            ):
                raise ValueError(
                    "x_sf, fc2_input_scale, and per_token_scale must be None "
                    "when quant_mode='w4a16'"
                )
            runner = self._w4a16_runner
            inputs = [
                x,
                token_selected_experts,
                token_final_scales,
                w1_weight,
                w1_weight_sf,
                w1_alpha,
                w2_weight,
                w2_weight_sf,
                w2_alpha,
                moe_output,
            ]
            activation_name = (
                "Situ" if self.situ_beta is not None else self.activation_type.name
            )
            op_name = f"CuteDslMoEWrapper::run::W4A16::{activation_name}"
        else:
            raise RuntimeError(f"Unexpected quant_mode {self.quant_mode!r}")

        if self.swap_ab:
            op_name += "::SwapAB"
        if runner is None:
            raise RuntimeError(f"{self.quant_mode} runner was not initialized")
        recipe_kwargs = _cute_dsl_recipe_kwargs(
            nvfp4_4over6, self.quant_mode, per_token_scale
        )
        runner_kwargs: dict[str, Any] = {}
        if tactic is None:
            _, tactic = tuner.choose_one(
                op_name,
                [runner],
                runner.tuning_config,
                inputs,
                **recipe_kwargs,
            )
            if self.quant_mode in ("w4a4", "w4a8", "mxfp8"):
                # Timed tactic runs retain the default async path.
                runner_kwargs["use_async_memset"] = not tuner.is_tuning_mode
        # Only the selected execution uses the workspace. Profiling can
        # synthesize buckets larger than the caller's capacity.
        if self._workspace is not None:
            runner_kwargs["workspace"] = self._workspace
        return runner(inputs, tactic=tactic, **runner_kwargs, **recipe_kwargs)

    def get_valid_tactics(self) -> list:
        """Return list of valid tactics for this MoE configuration."""
        cuda = torch.cuda.is_available()
        if (
            cuda and torch.cuda.get_device_capability(self.device)[0] == 8
        ):  # SM80 W4A16 path
            from ..w4a16_moe_sm80 import _W4A16_SM80_PER_TOKEN_TACTICS
            from ..prepare import W4A16_SM80_TACTICS

            # W4A4 may run per token, on a subset of the tactics
            pt = self.quant_mode == "w4a4"
            return list(_W4A16_SM80_PER_TOKEN_TACTICS if pt else W4A16_SM80_TACTICS)
        if self.routing_weights_before_fc2:
            return [DEFAULT_BLACKWELL_MOE_TACTIC]
        if self.swap_ab and self.quant_mode != "w4a16":
            from .blackwell.moe_swap_ab_tuner import ALL_SWAP_AB_MOE_TACTICS

            return list(ALL_SWAP_AB_MOE_TACTICS)
        if self.quant_mode in ("nvfp4", "w4a4"):
            # _get_arch_tactics() replaces main's ALL_MOE_TACTICS: the tactic
            # list is now architecture-dependent (Blackwell vs Rubin).
            return _get_arch_tactics()
        elif self.quant_mode in ("w4a8", "mxfp8"):
            return list(ALL_W4A8_MOE_TACTICS)
        elif self.quant_mode == "w4a16":
            return list(W4A16_MOE_TACTICS)
        else:
            raise RuntimeError(f"Unexpected quant_mode {self.quant_mode!r}")


# =============================================================================
# Functional API (Simple Function Call)
# =============================================================================


def _cute_dsl_recipe_kwargs(
    nvfp4_4over6: Optional[NVFP44Over6Config],
    quant_mode: str,
    per_token_scale: Optional[torch.Tensor],
) -> dict:
    """Forward kwargs for the public ``nvfp4_4over6=``; empty when unset.

    A pinned recipe is only honored on the W4A4 per-token path, the one path
    whose GEMM2-input quantizer has a 4over6 variant; elsewhere it is rejected
    rather than dropped. ``None`` is forwarded only where it means anything.
    """
    if nvfp4_4over6 is _UNSET:
        return {}
    pinned = resolve_nvfp4_4over6(nvfp4_4over6) is not None
    on_per_token_w4a4 = quant_mode == "w4a4" and per_token_scale is not None
    if pinned and not on_per_token_w4a4:
        raise ValueError(
            "nvfp4_4over6 requires quant_mode='w4a4' with per_token_scale; no "
            "other CuTe-DSL path has a 4over6 requantization. Pass None to turn "
            "4over6 off, or omit it to read the environment."
        )
    return {"nvfp4_4over6": nvfp4_4over6} if quant_mode == "w4a4" else {}


def _cute_dsl_fused_moe_impl(
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    fc2_input_scale: Optional[torch.Tensor],
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    num_experts: int,
    top_k: int,
    num_local_experts: int,
    local_expert_offset: int = 0,
    tile_size: int = 128,
    gemm1_mma_tiler_mn: Tuple[int, int] = (128, 128),
    gemm1_cluster_shape_mn: Tuple[int, int] = (1, 1),
    gemm2_mma_tiler_mn: Tuple[int, int] = (128, 128),
    gemm2_cluster_shape_mn: Tuple[int, int] = (1, 1),
    gemm1_mma_tiler=None,
    gemm1_mma_inst_shape=None,
    gemm2_mma_tiler=None,
    gemm2_mma_inst_shape=None,
    output_dtype: torch.dtype = torch.bfloat16,
    use_fused_finalize: bool = True,
    moe_output: Optional[torch.Tensor] = None,
    per_token_scale: Optional[torch.Tensor] = None,
    aux_stream: Optional[torch.cuda.Stream] = None,
    enable_pdl: bool = True,
    use_async_memset: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    clamped_relu2_limit: Optional[torch.Tensor] = None,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    localized_memset_stream: Optional[torch.cuda.Stream] = None,
    localized_weights: Optional[list] = None,
    localized_streams: Optional[list] = None,
    sm_count: Optional[int] = None,
    gemm1_k_steps: Optional[int] = None,
    gemm2_k_steps: Optional[int] = None,
    gemm1_use_dynamic_scheduler: bool = True,
    gemm2_use_dynamic_scheduler: bool = True,
    swap_ab: bool = False,
    routing_weights_before_fc2: bool = False,
    localized_options: Optional[dict] = None,
    gemm2_raster_along_m: bool = False,
    gemm2_epilogue: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Internal implementation called by auto-tuner for functional API."""
    return _moe_core_impl(
        x=x,
        x_sf=x_sf,
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        w1_weight=w1_weight,
        w1_weight_sf=w1_weight_sf,
        w1_alpha=w1_alpha,
        fc2_input_scale=fc2_input_scale,
        w2_weight=w2_weight,
        w2_weight_sf=w2_weight_sf,
        w2_alpha=w2_alpha,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=local_expert_offset,
        tile_size=tile_size,
        gemm1_mma_tiler_mn=gemm1_mma_tiler_mn,
        gemm1_cluster_shape_mn=gemm1_cluster_shape_mn,
        gemm2_mma_tiler_mn=gemm2_mma_tiler_mn,
        gemm2_cluster_shape_mn=gemm2_cluster_shape_mn,
        gemm1_mma_tiler=gemm1_mma_tiler,
        gemm1_mma_inst_shape=gemm1_mma_inst_shape,
        gemm2_mma_tiler=gemm2_mma_tiler,
        gemm2_mma_inst_shape=gemm2_mma_inst_shape,
        moe_output=moe_output,
        per_token_scale=per_token_scale,
        aux_stream=aux_stream,
        output_dtype=output_dtype,
        use_async_memset=use_async_memset,
        use_fused_finalize=use_fused_finalize,
        enable_pdl=enable_pdl,
        activation_type=activation_type,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        clamped_relu2_limit=clamped_relu2_limit,
        routing_weights_before_fc2=routing_weights_before_fc2,
        nvfp4_4over6=nvfp4_4over6,
        localized_memset_stream=localized_memset_stream,
        localized_weights=localized_weights,
        localized_streams=localized_streams,
        sm_count=sm_count,
        gemm1_k_steps=gemm1_k_steps,
        gemm2_k_steps=gemm2_k_steps,
        gemm1_use_dynamic_scheduler=gemm1_use_dynamic_scheduler,
        gemm2_use_dynamic_scheduler=gemm2_use_dynamic_scheduler,
        swap_ab=swap_ab,
        localized_options=localized_options,
        gemm2_raster_along_m=gemm2_raster_along_m,
        gemm2_epilogue=gemm2_epilogue,
    )


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
@flashinfer_api(trace=cute_dsl_fused_moe_trace)
def cute_dsl_fused_moe(
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    fc2_input_scale: Optional[torch.Tensor],
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    num_experts: int,
    top_k: int,
    num_local_experts: Optional[int] = None,
    local_expert_offset: int = 0,
    output_dtype: torch.dtype = torch.bfloat16,
    use_fused_finalize: bool = True,
    moe_output: Optional[torch.Tensor] = None,
    aux_stream: Optional[torch.cuda.Stream] = None,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    *,
    quant_mode: str = "w4a4",
    per_token_scale: Optional[torch.Tensor] = None,
    tactic: Optional[Tuple] = None,
    # locality-domain localization (Rubin NVFP4 only). One weight-shard dict and one
    # green-context stream per locality domain, plus the PER-DIE SM count.
    localized_weights: Optional[list] = None,
    localized_streams: Optional[list] = None,
    localized_sm_count: Optional[int] = None,
    localized_memset_stream: Optional[torch.cuda.Stream] = None,
    localized_allow_nonlocalized: bool = False,
    localized_options: Optional[dict] = None,
    autotune_use_cuda_graph: bool = False,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    clamped_relu2_limit: Optional[torch.Tensor] = None,
    swap_ab: bool = False,
    routing_weights_before_fc2: bool = False,
) -> torch.Tensor:
    r"""Run a fused MoE forward pass using CuTe-DSL block-scaled kernels.

    Supported architectures: SM100, SM103, and SM107. W4A8 and W8A8 are limited to
    SM100 and SM103. This is the simple functional API; for CUDA-graph support
    use :class:`CuteDslMoEWrapper` instead.
    SM8x runs W4A4 and W4A16 on the packed weights of
    :func:`prepare_sm80_nvfp4_weights` in ``w1_weight_sf`` and ``w2_weight_sf``, W4A8 on
    those of :func:`prepare_sm80_mxfp4_weights` (their global scales in the alphas).

    Auto-tuning is controlled by the :func:`autotune` context manager::

        with autotune(True):
            output = cute_dsl_fused_moe(...)

    Parameters
    ----------
    x : torch.Tensor
        Packed NVFP4 input for ``quant_mode="w4a4"``, MXFP8 input for
        ``quant_mode="w4a8"`` or ``"mxfp8"``, or BF16 input for ``quant_mode="w4a16"``.
    x_sf : Optional[torch.Tensor]
        Scale factors for W4A4, W4A8, or W8A8;
        must be ``None`` for ``quant_mode="w4a16"``.
        On SM8x, W4A4's are linear per token, ``[num_tokens, K / 16]``.
    token_selected_experts : torch.Tensor
        Expert assignments of shape ``[num_tokens, top_k]``.
    token_final_scales : torch.Tensor
        Routing weights of shape ``[num_tokens, top_k]``.
    w1_weight : torch.Tensor
        GEMM1 weights (gate + up fused for gated activations, or a single
        projection for non-gated activations).
    w1_weight_sf : torch.Tensor
        Scale factors for ``w1_weight``.
    w1_alpha : torch.Tensor
        Per-expert global scale for GEMM1.
    fc2_input_scale : Optional[torch.Tensor]
        Global scale for W4A4 GEMM2 input quantization; must be ``None`` for
        W4A8, W8A8, and W4A16.
    w2_weight : torch.Tensor
        GEMM2 weights (down projection).
    w2_weight_sf : torch.Tensor
        Scale factors for ``w2_weight``.
    w2_alpha : torch.Tensor
        Per-expert global scale for GEMM2.
    num_experts : int
        Total number of experts.
    top_k : int
        Number of experts routed to per token.
    num_local_experts : Optional[int]
        Local experts for expert parallelism.  Defaults to ``num_experts``.
    local_expert_offset : int
        Offset of local experts in the global expert space.  Defaults to ``0``.
    output_dtype : torch.dtype
        Output dtype.  Defaults to ``torch.bfloat16``.
    use_fused_finalize : bool
        Use atomic fused finalize; otherwise use the deterministic two-stage
        finalize. Defaults to ``True``.
    moe_output : Optional[torch.Tensor]
        Pre-allocated output buffer.  Allocated internally if ``None``.
    aux_stream : Optional[torch.cuda.Stream]
        Optional auxiliary CUDA stream used to overlap setup work with the
        main computation.
    enable_pdl : bool
        Enable Programmatic Dependent Launch.  Defaults to ``True``.
    activation_type : int
        FC1 activation type. Use ``ActivationType.Swiglu`` for gated
        SwiGLU/SiTU, ``ActivationType.GegluTanh`` for tanh-approximate GeGLU,
        ``ActivationType.Relu2`` for non-gated ReLU^2, and
        ``ActivationType.ClampedRelu2`` for non-gated clamped ReLU^2 (requires
        ``clamped_relu2_limit``). Setting ``situ_beta`` selects SiTU;
        ``swiglu_oai`` is represented as ``ActivationType.Swiglu`` with
        non-default ``swiglu_alpha/beta/limit``.
    swiglu_alpha, swiglu_beta, swiglu_limit : float
        SwiGLU parameters.
    quant_mode : str
        Compute mode: ``"w4a4"``, ``"w4a8"``, ``"w4a16"``, or ``"mxfp8"``.
        Defaults to ``"w4a4"``. ``"nvfp4"`` is a deprecated alias for
        ``"w4a4"``. ``"mxfp8"`` runs MXFP8 weights (``float8_e4m3fn`` with E8M0
        block-32 scales in the MMA layout) against MXFP8 activations
        (``x`` is ``float8_e4m3fn`` and ``x_sf`` the row-major E8M0 scales as
        ``uint8``), with ``fc2_input_scale=None`` and BF16 output.
        W4A8 and MXFP8 support SiTU and either finalize mode on Blackwell
        (SM100/SM103) with ``swap_ab=True``. The existing path requires fused
        finalize and does not support SiTU. Neither mode supports Rubin or
        per-token scales.
    situ_beta : Optional[float]
        When set with ``ActivationType.Swiglu``, use the SiTU gate
        ``beta * tanh(gate / beta) * sigmoid(gate)``.
    situ_linear_beta : Optional[float]
        Optional SiTU tanh clamp for the up branch.
    clamped_relu2_limit : Optional[torch.Tensor]
        Model-wide positive clamp scale ``L`` for
        ``ActivationType.ClampedRelu2``, provided as a one-element float32
        CUDA tensor of shape ``(1,)`` on the device of ``x``, as in
        :func:`cutlass_fused_moe`. ClampedRelu2 computes
        ``relu(L * tanh(x / L)) ** 2`` on the alpha-scaled FC1 output ``x``
        (equivalently ``(L * tanh(relu(x) / L)) ** 2``, the CUTLASS MoE
        ``ClampedRelu2``). The kernel reads the tensor at runtime, so the
        compiled kernel does not depend on its value. Required with
        ``ClampedRelu2`` and rejected for every other activation. Supported
        by ``"w4a4"``, ``"w4a8"`` and ``"mxfp8"``; not by ``"w4a16"``. On
        SM107, requires ``"mxfp8"``, or ``"w4a4"`` with
        ``routing_weights_before_fc2=True``.
    per_token_scale : Optional[torch.Tensor]
        Optional W4A4 per-token input row scale for GEMM1.
    nvfp4_4over6 : NVFP44Over6Config or None
        NVFP4 4over6 recipe for the W4A4 per-token requantization of the
        GEMM2 input (the GEMM1 input is quantized by the caller).

        - omitted (the default): read the legacy ``FLASHINFER_NVFP4_4OVER6*``
          environment variables.
        - ``None``: 4over6 off, environment ignored.
        - :class:`NVFP44Over6Config`: that recipe. Requires ``quant_mode="w4a4"``
          with ``per_token_scale``, otherwise :class:`ValueError`;
          ``fc2_input_scale`` must have been built for the same recipe.
    tactic : Optional[Tuple]
        Tactic tuple, or ``None`` for auto-selection via the runtime tuner.
    localized_weights : Optional[list]
        Per-locality-domain W4A4 weight-shard dictionaries. Supplying these
        enables localized execution; exactly two equal-width shards are required.
        Entry ``i`` contains ``w1_weight``, ``w1_weight_sf``, ``w2_weight``,
        and ``w2_weight_sf`` for ``localized_streams[i]``. Allocate all four
        tensors in the corresponding locality-domain memory pool, for example
        inside ``torch.cuda.use_mem_pool(domain_pool)``; slicing an allocation
        from another pool does not relocate its storage.

        For gated W4A4 with E local experts, hidden size H, and intermediate
        size I, packed uint8 full weights have shapes ``[E, 2*I, H/2]`` (FC1)
        and ``[E, H, I/2]`` (FC2). Split dimension 1 into two contiguous halves:
        each domain receives ``[E, I, H/2]`` and ``[E, H/2, I/2]``. Keep each
        interleaved 64-row up/gate pair together in FC1. Split the corresponding
        unswizzled scale rows identically, then swizzle each shard independently
        into the CuTe MMA scale layout. FC2 retains the full reduction dimension;
        its shards produce disjoint hidden-output columns.

        Continue passing the original full-width ``w1_weight``, ``w2_weight``,
        and their ``*_sf`` tensors to the regular arguments; do not pass ``None``
        or shard tensors there. With ``localized_allow_nonlocalized=False``,
        neither the GEMMs nor the autotuner read them, so a placeholder that
        keeps the full-width metadata but releases its storage (for example
        ``w.untyped_storage().resize_(0)``) is valid; only
        ``FLASHINFER_LOGLEVEL=5`` statistics would touch its data. With
        ``True``, retain their valid contents because autotuning may run and
        select the full-width path. ``w1_alpha``, ``w2_alpha``, and
        ``fc2_input_scale`` remain shared across domains.

        Example with shards already allocated in their domain pools and
        scale factors already converted to the MMA layout::

            shards = [
                {
                    "w1_weight": w1_domain0,
                    "w1_weight_sf": w1_sf_domain0,
                    "w2_weight": w2_domain0,
                    "w2_weight_sf": w2_sf_domain0,
                },
                {
                    "w1_weight": w1_domain1,
                    "w1_weight_sf": w1_sf_domain1,
                    "w2_weight": w2_domain1,
                    "w2_weight_sf": w2_sf_domain1,
                },
            ]
    localized_streams : Optional[list]
        One long-lived green-context CUDA stream for each locality domain
        (for example ``GreenContext.Stream()``). Work is forked from and
        joined to the caller's current stream with
        ``torch.cuda.execute_on_streams``. Localized execution requires a
        PyTorch build providing this API and raises ``RuntimeError`` if it
        is unavailable. Non-localized execution does not require this API.
    localized_sm_count : Optional[int]
        Number of SMs available to each locality-domain stream, used to size
        the persistent kernel grid.
    localized_memset_stream : Optional[torch.cuda.Stream]
        Optional CUDA stream used to overlap fused-finalize output zeroing
        with FC1.
    localized_allow_nonlocalized : bool
        Include the full-width path in autotuning when localized weights are
        supplied. The caller must retain usable full-width weights.
    localized_options : Optional[dict]
        How the locality domains divide the work. ``fc2_split="n"`` (default)
        is the W4A4 path above. ``fc2_split="k"`` (``quant_mode="mxfp8"``)
        splits the intermediate dimension: shard ``i`` holds rows
        ``[i*I/2, (i+1)*I/2)`` of every expert's FC1 and the same columns of
        its FC2, with scale factors swizzled per shard, and both dies add their
        FC2 partial sums into the output. Optional ``"k"`` keys:
        ``fc2_accumulator`` (``"float32"``, the default, or ``"output"``),
        ``output_accumulator`` (float32 buffer for ``"float32"``),
        ``output_memset`` (``"overlap_fc1"`` or ``"before_fork"``), and per-die
        ``gemm1_out`` / ``gemm1_out_scale`` FC1 output buffers.
    swap_ab : bool
        Select the optimized SM100/SM103 implementation. Gated FC1 weights
        and scales must use up16/gate16 rows when True, or the existing
        up64/gate64 rows when False (default). W4A16 always uses weights
        on A and activations on B; False handles the original 64-row
        layout with an in-kernel transpose.
    autotune_use_cuda_graph : bool
        Profile tactics through CUDA Graph replay. Always enabled when
        ``swap_ab=True``.

    routing_weights_before_fc2 : bool
        Apply routing weights after ClampedRelu2 and before NVFP4
        quantization of the GEMM2 input. Rounds to BF16 after GEMM1,
        soft clamping, squaring, and routing-weight multiplication.
        Requires W4A4, BF16 output and ``swap_ab=False`` on SM100/SM103/SM107.
        Per-token scales and localized weights are unsupported. This path
        uses a single-CTA 128x128 tactic on one stream without PDL.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``[num_tokens, hidden_size]``.
    """
    quant_mode = _canonicalize_quant_mode(quant_mode)
    recipe_kwargs = _cute_dsl_recipe_kwargs(nvfp4_4over6, quant_mode, per_token_scale)
    if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 8:
        from ..w4a16_moe_sm80 import sm8x_cute_dsl_fused_moe_nvfp4

        return sm8x_cute_dsl_fused_moe_nvfp4(locals())
    _require_cute_dsl_arch_for(x.device, native_only=True)
    if swap_ab:
        from ..prepare import _cute_dsl_gated_weight_group_size

        _cute_dsl_gated_weight_group_size(x.device, swap_ab)
    activation, _ = normalize_cute_dsl_moe_activation_type(activation_type)
    validate_cute_dsl_moe_clamped_relu2_config(
        activation, clamped_relu2_limit, x.device
    )
    validate_cute_dsl_moe_situ_config(activation, situ_beta, situ_linear_beta)
    _check_clamped_relu2_supported(
        activation, quant_mode, x.device, routing_weights_before_fc2
    )
    validate_pre_fc2_routing(
        routing_weights_before_fc2,
        quant_mode,
        activation,
        output_dtype,
        swap_ab,
        per_token_scale=per_token_scale is not None,
        localized_weights=localized_weights is not None,
    )

    if quant_mode in ("w4a8", "mxfp8"):
        _validate_mxfp_weight_dtype(quant_mode, x, w1_weight, w2_weight, swap_ab)
        # MXFP8 x MXFP8 runs the SM100-family kernels on SM107 as well.
        is_sm107 = torch.cuda.get_device_capability(x.device) == (10, 7)
        if quant_mode == "w4a8" and is_sm107:
            raise ValueError(f"quant_mode={quant_mode!r} is not supported on SM107")
    elif quant_mode == "w4a4" and x.dtype is not torch.uint8:
        raise TypeError("quant_mode='w4a4' requires packed uint8 input")

    if num_local_experts is None:
        num_local_experts = num_experts

    num_tokens = token_selected_experts.size(0)
    hidden_size = _moe_hidden_size(
        w2_weight, localized_weights, _localized_fc2_split(localized_options)
    )

    if moe_output is None:
        moe_output = torch.empty(
            (num_tokens, hidden_size),
            dtype=output_dtype,
            device=x.device,
        )

    tuner = AutoTuner.get()
    runners: list[CuteDslFusedMoERunner | CuteDslFusedMoEW4A16Runner]

    if localized_weights is not None and quant_mode not in ("w4a4", "mxfp8"):
        raise NotImplementedError(
            "locality-domain localization is implemented for the W4A4 and MXFP8 "
            f"paths only, got quant_mode={quant_mode!r}."
        )

    if quant_mode in ("w4a4", "w4a8", "mxfp8"):
        use_per_token_activation = per_token_scale is not None
        if localized_weights is not None and use_per_token_activation:
            raise NotImplementedError(
                "locality-domain localization does not support per-token "
                "activation scales"
            )
        if localized_weights is not None and not use_fused_finalize:
            raise NotImplementedError(
                "locality-domain localization requires use_fused_finalize=True"
            )
        runner_kwargs = dict(
            forward_impl=_cute_dsl_fused_moe_impl,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            use_fused_finalize=use_fused_finalize,
            output_dtype=output_dtype,
            enable_pdl=enable_pdl,
            activation_type=activation.value,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            clamped_relu2_limit=clamped_relu2_limit,
            routing_weights_before_fc2=routing_weights_before_fc2,
            use_per_token_activation=use_per_token_activation,
            quant_mode=quant_mode,
            use_cuda_graph=autotune_use_cuda_graph or swap_ab,
            swap_ab=swap_ab,
        )
        if localized_weights is None:
            runners = [CuteDslFusedMoERunner(**runner_kwargs)]
        else:
            localized_runner = CuteDslFusedMoERunner(
                **runner_kwargs,
                localized_weights=localized_weights,
                localized_streams=localized_streams,
                localized_sm_count=localized_sm_count,
                localized_memset_stream=localized_memset_stream,
                localized_options=localized_options,
            )
            runners = [localized_runner]
            if localized_allow_nonlocalized:
                runners.append(CuteDslFusedMoERunner(**runner_kwargs))

        inputs = [
            x,
            x_sf,
            token_selected_experts,
            token_final_scales,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            fc2_input_scale,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
        ]
        if localized_weights is not None and not localized_allow_nonlocalized:
            # Only the shards are read on this path. Cold-L2 profiling clones
            # every tensor input, so keep the unused full-width weights out of
            # the tuner inputs; callers may then release their storage.
            for idx in (4, 5, 8, 9):
                inputs[idx] = None
        if use_per_token_activation:
            inputs.append(per_token_scale)
        inputs.append(moe_output)

        activation_name = "Situ" if situ_beta is not None else activation.name
        format_name = quant_mode
        op_name = f"CuteDslFusedMoE::run_moe_{format_name}::{activation_name}"
        if localized_weights is not None:
            policy = (
                "AdaptiveLocalized" if localized_allow_nonlocalized else "Localized"
            )
            op_name = f"{op_name}::{policy}"
    elif quant_mode == "w4a16":
        if (
            x_sf is not None
            or fc2_input_scale is not None
            or per_token_scale is not None
        ):
            raise ValueError(
                "x_sf, fc2_input_scale, and per_token_scale must be None "
                "when quant_mode='w4a16'"
            )
        runner = CuteDslFusedMoEW4A16Runner(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            use_fused_finalize=use_fused_finalize,
            output_dtype=output_dtype,
            enable_pdl=enable_pdl,
            activation_type=activation.value,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            swap_ab=swap_ab,
            use_cuda_graph=autotune_use_cuda_graph or swap_ab,
        )
        runners = [runner]
        inputs = [
            x,
            token_selected_experts,
            token_final_scales,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
            moe_output,
        ]
        activation_name = "Situ" if situ_beta is not None else activation.name
        op_name = f"CuteDslFusedMoE::run_moe_w4a16::{activation_name}"
    else:
        raise ValueError(
            "quant_mode must be 'w4a4', 'w4a8', 'w4a16', or 'mxfp8' "
            f"(got {quant_mode!r})."
        )

    if swap_ab:
        op_name += "::SwapAB"
    if tactic is not None:
        return runners[0](inputs, tactic=tactic, aux_stream=aux_stream, **recipe_kwargs)

    best_runner, best_tactic = tuner.choose_one(
        op_name,
        runners,
        runners[0].tuning_config,
        inputs,
        aux_stream=aux_stream,
        **recipe_kwargs,
    )
    call_kwargs = {"aux_stream": aux_stream, **recipe_kwargs}
    if quant_mode != "w4a16":
        call_kwargs["use_async_memset"] = not tuner.is_tuning_mode
    return best_runner(inputs, tactic=best_tactic, **call_kwargs)


@supported_compute_capability([80, 86, 87, 89, 100, 103, 107])
@flashinfer_api(trace=cute_dsl_fused_moe_trace)
def cute_dsl_fused_moe_nvfp4(
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    fc2_input_scale: Optional[torch.Tensor],
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    num_experts: int,
    top_k: int,
    num_local_experts: Optional[int] = None,
    local_expert_offset: int = 0,
    output_dtype: torch.dtype = torch.bfloat16,
    use_fused_finalize: bool = True,
    moe_output: Optional[torch.Tensor] = None,
    aux_stream: Optional[torch.cuda.Stream] = None,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    *,
    quant_mode: str = "w4a4",
    per_token_scale: Optional[torch.Tensor] = None,
    localized_weights: Optional[list] = None,
    localized_streams: Optional[list] = None,
    localized_sm_count: Optional[int] = None,
    localized_memset_stream: Optional[torch.cuda.Stream] = None,
    localized_allow_nonlocalized: bool = False,
    autotune_use_cuda_graph: bool = False,
    nvfp4_4over6: Optional[NVFP44Over6Config] = _UNSET,
    clamped_relu2_limit: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Run a fused MoE forward pass using the CuTe-DSL NVFP4 kernels.

    Warning
    -------
    This API will be deprecated in the future, please use
    :func:`cute_dsl_fused_moe` with ``quant_mode="w4a4"`` instead.

    See :func:`cute_dsl_fused_moe` for the full parameter documentation; this
    function forwards every argument unchanged.
    """
    warnings.warn(
        "cute_dsl_fused_moe_nvfp4 is deprecated; use cute_dsl_fused_moe with "
        "quant_mode='w4a4' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return cute_dsl_fused_moe(
        x,
        x_sf,
        token_selected_experts,
        token_final_scales,
        w1_weight,
        w1_weight_sf,
        w1_alpha,
        fc2_input_scale,
        w2_weight,
        w2_weight_sf,
        w2_alpha,
        num_experts,
        top_k,
        num_local_experts,
        local_expert_offset,
        output_dtype,
        use_fused_finalize,
        moe_output,
        aux_stream,
        enable_pdl,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        quant_mode=quant_mode,
        per_token_scale=per_token_scale,
        localized_weights=localized_weights,
        localized_streams=localized_streams,
        localized_sm_count=localized_sm_count,
        localized_memset_stream=localized_memset_stream,
        localized_allow_nonlocalized=localized_allow_nonlocalized,
        autotune_use_cuda_graph=autotune_use_cuda_graph,
        nvfp4_4over6=nvfp4_4over6,
        clamped_relu2_limit=clamped_relu2_limit,
    )


@supported_compute_capability([80, 86, 87, 89, 100, 103])
@flashinfer_api(trace=cute_dsl_fused_moe_mxfp8_mxfp4_trace)
def cute_dsl_fused_moe_mxfp8_mxfp4(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    num_experts: int,
    top_k: int,
    num_local_experts: Optional[int] = None,
    local_expert_offset: int = 0,
    moe_output: Optional[torch.Tensor] = None,
    aux_stream: Optional[torch.cuda.Stream] = None,
    tactic: Optional[Tuple[Any, ...]] = None,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
) -> torch.Tensor:
    """Run fused MoE with MXFP8 activations and packed MXFP4 weights.

    Warning
    -------
    This API will be deprecated in the future, please use
    :func:`cute_dsl_fused_moe` with ``quant_mode="w4a8"`` instead.

    Unlike the NVFP4 entry point this interface has no ``fc2_input_scale``;
    it is forwarded as ``None``. See :func:`cute_dsl_fused_moe` for the full
    parameter documentation.
    """
    warnings.warn(
        "cute_dsl_fused_moe_mxfp8_mxfp4 is deprecated; use cute_dsl_fused_moe "
        "with quant_mode='w4a8' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return cute_dsl_fused_moe(
        x,
        x_sf,
        token_selected_experts,
        token_final_scales,
        w1_weight,
        w1_weight_sf,
        w1_alpha,
        None,
        w2_weight,
        w2_weight_sf,
        w2_alpha,
        num_experts,
        top_k,
        num_local_experts,
        local_expert_offset,
        torch.bfloat16,
        True,
        moe_output,
        aux_stream,
        enable_pdl,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        quant_mode="w4a8",
        tactic=tactic,
    )


class CuteDslMxfp8Mxfp4MoEWrapper(CuteDslMoEWrapper):
    """Production wrapper for the MXFP8 x MXFP4 fused-MoE pipeline.

    Warning
    -------
    This API will be deprecated in the future, please use
    :class:`CuteDslMoEWrapper` with ``quant_mode="w4a8"`` instead.

    Because the stream and event resources are reused, one wrapper instance is
    not reentrant or safe for concurrent calls. The first ``run`` binds the
    instance to that call's CUDA stream; create one wrapper per stream.
    """

    @supported_compute_capability([80, 86, 87, 89, 100, 103])
    @flashinfer_api
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        max_num_tokens: Optional[int] = None,
        num_local_experts: Optional[int] = None,
        local_expert_offset: int = 0,
        use_cuda_graph: bool = False,
        device: str = "cuda",
        enable_pdl: bool = True,
        activation_type: int = ActivationType.Swiglu.value,
        swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
        swiglu_beta: float = DEFAULT_SWIGLU_BETA,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    ) -> None:
        """Initialize a reusable mixed-precision fused-MoE runner.

        Warning
        -------
        This API will be deprecated in the future, please use
        :class:`CuteDslMoEWrapper` with ``quant_mode="w4a8"`` instead.

        ``max_num_tokens`` is accepted for backwards compatibility but
        ignored. See :class:`CuteDslMoEWrapper` for the full parameter
        documentation.
        """
        warnings.warn(
            "CuteDslMxfp8Mxfp4MoEWrapper is deprecated; use CuteDslMoEWrapper "
            "with quant_mode='w4a8' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            max_num_tokens=max_num_tokens,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            use_cuda_graph=use_cuda_graph,
            device=device,
            enable_pdl=enable_pdl,
            activation_type=activation_type,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            quant_mode="w4a8",
        )

    @flashinfer_api(trace=cute_dsl_mxfp8_mxfp4_moe_wrapper_run_trace)
    def run(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        w1_weight: torch.Tensor,
        w1_weight_sf: torch.Tensor,
        w1_alpha: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_sf: torch.Tensor,
        w2_alpha: torch.Tensor,
        tactic: Optional[Tuple[Any, ...]] = None,
    ) -> torch.Tensor:
        """Run the MXFP8 x MXFP4 fused-MoE forward pass.

        Warning
        -------
        This API will be deprecated in the future, please use
        :meth:`CuteDslMoEWrapper.run` with ``quant_mode="w4a8"`` instead.

        This entry point has no ``fc2_input_scale``; it is forwarded as
        ``None``. See :meth:`CuteDslMoEWrapper.run` for the full parameter
        documentation.
        """
        return super().run(
            x,
            x_sf,
            token_selected_experts,
            token_final_scales,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            None,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
            tactic,
        )


__all__ = [
    "cute_dsl_fused_moe",
    "CuteDslMoEWrapper",
    "cute_dsl_fused_moe_nvfp4",
    "cute_dsl_fused_moe_mxfp8_mxfp4",
    "CuteDslMxfp8Mxfp4MoEWrapper",
]
