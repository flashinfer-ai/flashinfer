# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host launchers for SM100 split MoE with activations on MMA operand B."""

from typing import Any, Dict, Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
import torch

from flashinfer.cute_dsl.utils import (
    current_cuda_stream,
    cutlass_to_torch_dtype,
    get_cutlass_dtype,
    get_max_active_clusters,
    get_num_sm,
    make_ptr,
    torch_to_cutlass_dtype,
)
from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from flashinfer import tllm_enums
from flashinfer.tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from flashinfer.utils import get_compute_capability

from .. import moe_utils as _moe_utils_module
from ..moe_utils import (
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_cute_dsl_moe_situ_config,
)
from .._cache_utils import cached_source_sha256, canonical_cache_digest
from . import (
    custom_pipeline as _custom_pipeline_module,
    moe_scheduler as _moe_scheduler_module,
    moe_swap_ab_kernel as _moe_swap_ab_kernel_module,
    utils as _blackwell_utils_module,
)
from .moe_scheduler import acquire_sched_counter
from .moe_swap_ab_kernel import Sm100BlockScaledGroupedGemmKernel


_DISK_MODULE_NAME = "blackwell_moe_swap_ab"
_blockscaled_kernel_cache: Dict[Tuple, Any] = {}


def _swap_ab_cache_key_files() -> Tuple[str, ...]:
    """Source files whose content invalidates persisted Swap-AB MoE kernels."""
    from flashinfer.fused_moe.cute_dsl.common import kernel_utils
    from flashinfer.quantization import quantization_cute_dsl_utils

    return (
        __file__,
        _moe_swap_ab_kernel_module.__file__,
        _custom_pipeline_module.__file__,
        _moe_scheduler_module.__file__,
        _blackwell_utils_module.__file__,
        kernel_utils.__file__,
        quantization_cute_dsl_utils.__file__,
        tllm_enums.__file__,
        _moe_utils_module.__file__,
    )


def _swap_ab_disk_kernel_name(
    arch_cap: Tuple[int, int],
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    output_dtype: Any,
    activation_dtype: Any,
    weight_dtype: Any,
    sf_dtype: Any,
    sf_vec_size: int,
    native_mma_k: int,
    generate_sfc: bool,
    has_norm_const: bool,
    scale_dtype: Any,
    channels: int,
    reduction: int,
    experts: int,
    max_active_clusters: int,
    top_k: int,
    gather_input: bool,
    scatter_output: bool,
    per_token_scale_is_routed: bool,
    k_steps: Optional[int],
    overlap_activation_accumulators: Optional[bool],
    pdl_signal_at: str,
    use_dynamic_scheduler: bool,
    num_tile_info_stages: int,
    publish_routing_before_signal: bool,
    activation_cache_hint: int,
    activation_type: Optional[int],
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    use_per_token_scale: bool,
    has_token_final_scales: bool,
    has_clamped_relu2_limit: bool,
    use_fused_finalize: bool,
    enable_pdl: bool,
) -> str:
    """Symbol-safe on-disk kernel name encoding every Swap-AB codegen parameter."""
    digest = canonical_cache_digest(
        {
            "arch_cap": arch_cap,
            "mma_tiler_mn": mma_tiler_mn,
            "cluster_shape_mn": cluster_shape_mn,
            "output_dtype": output_dtype,
            "activation_dtype": activation_dtype,
            "weight_dtype": weight_dtype,
            "sf_dtype": sf_dtype,
            "sf_vec_size": sf_vec_size,
            "native_mma_k": native_mma_k,
            "generate_sfc": generate_sfc,
            "has_norm_const": has_norm_const,
            "scale_dtype": scale_dtype,
            "channels": channels,
            "reduction": reduction,
            "experts": experts,
            "max_active_clusters": max_active_clusters,
            "top_k": top_k,
            "gather_input": gather_input,
            "scatter_output": scatter_output,
            "per_token_scale_is_routed": per_token_scale_is_routed,
            "k_steps": k_steps,
            "overlap_activation_accumulators": overlap_activation_accumulators,
            "pdl_signal_at": pdl_signal_at,
            "use_dynamic_scheduler": use_dynamic_scheduler,
            "num_tile_info_stages": num_tile_info_stages,
            "publish_routing_before_signal": publish_routing_before_signal,
            "activation_cache_hint": activation_cache_hint,
            "activation_type": activation_type,
            "swiglu_alpha": swiglu_alpha,
            "swiglu_beta": swiglu_beta,
            "swiglu_limit": swiglu_limit,
            "situ_beta": situ_beta,
            "situ_linear_beta": situ_linear_beta,
            "use_per_token_scale": use_per_token_scale,
            "has_token_final_scales": has_token_final_scales,
            "has_clamped_relu2_limit": has_clamped_relu2_limit,
            "use_fused_finalize": use_fused_finalize,
            "enable_pdl": enable_pdl,
        }
    )
    return (
        f"sm{arch_cap[0]}{arch_cap[1]}"
        f"_t{mma_tiler_mn[0]}x{mma_tiler_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}_{digest}"
    )


def _compile_blockscaled_kernel(
    kernel: Sm100BlockScaledGroupedGemmKernel,
    args: Tuple[Any, ...],
    stream: Any,
    disk_name: str,
) -> Any:
    key_files = _swap_ab_cache_key_files()
    return build_and_load_cute_dsl_kernel(
        _DISK_MODULE_NAME,
        disk_name,
        lambda: cute.compile(kernel.wrapper, *args, stream=stream),
        extra_key_files=key_files,
        enable_tvm_ffi=False,
        source_sha256=cached_source_sha256(key_files),
    )


def _blockscaled_ptr(tensor, dtype, alignment=16):
    if tensor is None:
        return None
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=alignment
    )


def _run_blockscaled_gemm(
    weight,
    weight_sf,
    activation,
    activation_sf,
    output,
    output_sf,
    alpha,
    norm_const,
    token_mapping,
    expert_idx,
    mn_limit,
    num_tiles,
    token_final_scales,
    per_token_scale,
    num_tokens,
    top_k,
    mma_tiler_mn,
    cluster_shape_mn,
    activation_type,
    swiglu_alpha,
    swiglu_beta,
    swiglu_limit,
    situ_beta,
    situ_linear_beta,
    clamped_relu2_limit,
    use_fused_finalize,
    enable_pdl,
    activation_dtype,
    weight_dtype,
    sf_dtype,
    sf_vec_size,
    gather_input,
    scatter_output,
    per_token_scale_is_routed,
    k_steps,
    overlap_activation_accumulators,
    pdl_signal_at,
    use_dynamic_scheduler,
    sm_count=None,
    publish_routing_before_signal=False,
    activation_cache_policy: str = "normal",
):
    cache_policies = {
        "normal": 0,
        "evict_first": 0x12F0000000000000,
        "evict_last": 0x14F0000000000000,
    }
    if activation_cache_policy not in cache_policies:
        raise ValueError(
            f"Unsupported block-scaled cache policy: {activation_cache_policy!r}"
        )
    activation_cache_hint = cache_policies[activation_cache_policy]
    if output.dtype == torch.uint8:
        output_dtype = cutlass.Float4E2M1FN
    else:
        output_dtype = torch_to_cutlass_dtype(output.dtype)
    if token_final_scales is None:
        scale_dtype = cutlass.Float32
    else:
        scale_dtype = torch_to_cutlass_dtype(token_final_scales.dtype)
    channels, reduction, experts = (
        weight.shape[1],
        weight.shape[2] * (2 if weight_dtype is cutlass.Float4E2M1FN else 1),
        weight.shape[0],
    )
    if type(use_dynamic_scheduler) is not bool:
        raise ValueError("use_dynamic_scheduler must be a boolean")
    if len(mma_tiler_mn) != 2 or len(cluster_shape_mn) != 2:
        raise ValueError(
            "Unsupported split block-scaled GEMM shape, output dtype, or K steps"
        )
    routes = token_mapping.numel()
    mma_m, route_tile = mma_tiler_mn
    cta_group_size = cluster_shape_mn[0]
    device_sms = get_num_sm(activation.device)
    num_sms = device_sms if sm_count is None else sm_count
    if (
        mma_m <= 0
        or route_tile <= 0
        or routes <= 0
        or routes % route_tile != 0
        or cta_group_size <= 0
        or num_sms < cta_group_size
    ):
        raise ValueError(
            "Unsupported split block-scaled GEMM shape, output dtype, or K steps"
        )
    max_active_clusters = min(
        get_max_active_clusters(cta_group_size, activation.device),
        num_sms // cta_group_size,
    )
    work_clusters = ((channels + mma_m - 1) // mma_m) * (routes // route_tile)
    tile_k, native_mma_k = (
        (256, 64)
        if activation_dtype is cutlass.Float4E2M1FN
        and weight_dtype is cutlass.Float4E2M1FN
        else (128, 32)
    )
    is_low_latency_tile = route_tile < 64
    effective_tile_k = tile_k * (k_steps if k_steps is not None else 4) // 4
    k_tiles = (reduction + effective_tile_k - 1) // effective_tile_k
    # Dynamic scheduling eliminates load imbalance on multi-wave problems,
    # except when work fits in one wave, at ultra-low token counts (<= 4,
    # where every active expert has ~1 token so tile work is uniform), or on
    # short-K low-latency decode tiles (k_tiles <= 3) where MMA finishes
    # faster than the scheduler's atomic claim / broadcast round-trip.
    use_dynamic_scheduler = (
        use_dynamic_scheduler
        and (work_clusters > max_active_clusters)
        and (num_tokens > 4)
        and not (is_low_latency_tile and k_tiles <= 3)
    )
    key = (
        activation.device.index,
        mma_tiler_mn,
        cluster_shape_mn,
        output_dtype,
        activation_dtype,
        weight_dtype,
        sf_dtype,
        sf_vec_size,
        output_sf is not None,
        norm_const is not None,
        scale_dtype,
        channels,
        reduction,
        experts,
        max_active_clusters,
        top_k,
        gather_input,
        scatter_output,
        per_token_scale_is_routed,
        k_steps,
        overlap_activation_accumulators,
        pdl_signal_at,
        use_dynamic_scheduler,
        publish_routing_before_signal,
        activation_cache_hint,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        per_token_scale is not None,
        token_final_scales is not None,
        clamped_relu2_limit is not None,
        use_fused_finalize,
        enable_pdl,
    )
    compiled = _blockscaled_kernel_cache.get(key)
    if compiled is None and not Sm100BlockScaledGroupedGemmKernel.can_implement(
        m=channels,
        n=routes,
        k=reduction,
        output_dtype=output_dtype,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        k_steps=k_steps,
    ):
        raise ValueError(
            "Unsupported split block-scaled GEMM shape, output dtype, or K steps"
        )
    sched_counter: Optional[torch.Tensor] = None
    sched_counter_event: Optional[torch.cuda.Event] = None
    if use_dynamic_scheduler:
        sched_counter, sched_counter_event = acquire_sched_counter(
            activation.device, slot=0 if gather_input else 1
        )
    pointers = (
        _blockscaled_ptr(weight, weight_dtype, 32),
        _blockscaled_ptr(weight_sf, sf_dtype),
        _blockscaled_ptr(activation, activation_dtype, 32),
        _blockscaled_ptr(activation_sf, sf_dtype, 4 if gather_input else 16),
        _blockscaled_ptr(output, output_dtype, 32),
        _blockscaled_ptr(
            output_sf,
            cutlass.Uint8
            if output_dtype is cutlass.Float8E4M3FN
            and sf_dtype is cutlass.Float8E8M0FNU
            and sf_vec_size == 32
            else sf_dtype,
        ),
        _blockscaled_ptr(alpha, cutlass.Float32),
        _blockscaled_ptr(norm_const, cutlass.Float32),
        _blockscaled_ptr(token_mapping, cutlass.Int32),
        _blockscaled_ptr(expert_idx, cutlass.Int32),
        _blockscaled_ptr(mn_limit, cutlass.Int32),
        _blockscaled_ptr(num_tiles, cutlass.Int32),
        _blockscaled_ptr(token_final_scales, scale_dtype),
        _blockscaled_ptr(per_token_scale, cutlass.Float32),
        _blockscaled_ptr(clamped_relu2_limit, cutlass.Float32, 4),
        _blockscaled_ptr(sched_counter, cutlass.Int32, 8),
    )
    with torch.cuda.device(activation.device):
        stream = current_cuda_stream()
        if compiled is None:
            arch_cap = get_compute_capability(activation.device)
            if native_mma_k == 64 and sf_vec_size == 16 and arch_cap == (10, 3):
                native_mma_k = 96
            # Short-K tiles finish MMA faster than epilogue and need multi-tile
            # scheduler lookahead to keep the operand ring full. Low-latency
            # decode tiles with long K avoid tail tile hoarding at 1 stage, while
            # prefill tiles (route_tile >= 64) use >= 2 stages to hide epilogue
            # and cluster-broadcast latency.
            if k_tiles <= 3:
                num_tile_info_stages = 4
            elif is_low_latency_tile:
                num_tile_info_stages = 1
            else:
                num_tile_info_stages = 4 if k_tiles <= 5 else 2
            kernel = Sm100BlockScaledGroupedGemmKernel(
                mma_tiler_mnk=(mma_m, route_tile, tile_k),
                activation_type=activation_type,
                activation_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                sf_dtype=sf_dtype,
                sf_vec_size=sf_vec_size,
                native_mma_k=native_mma_k,
                gather_input=gather_input,
                scatter_output=scatter_output,
                per_token_scale_is_routed=per_token_scale_is_routed,
                k_steps=k_steps,
                num_stages=None,
                overlap_activation_accumulators=overlap_activation_accumulators,
                pdl_signal_at=pdl_signal_at,
                use_dynamic_scheduler=use_dynamic_scheduler,
                num_tile_info_stages=num_tile_info_stages,
                # Gather consumes moe_sort directly: its early PDL signal does not
                # publish routing yet. FC2 retains the completed-ancestor contract.
                prefetch_weights_before_wait=enable_pdl and not gather_input,
                publish_routing_before_signal=publish_routing_before_signal,
                activation_cache_policy=activation_cache_hint,
                generate_sfc=output_sf is not None,
                output_dtype=output_dtype,
                final_scale_dtype=scale_dtype,
                top_k=top_k,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                use_per_token_scale=per_token_scale is not None,
                use_fused_finalize=use_fused_finalize,
                enable_pdl=enable_pdl,
                max_active_clusters=max_active_clusters,
            )
            disk_name = _swap_ab_disk_kernel_name(
                arch_cap=arch_cap,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                output_dtype=output_dtype,
                activation_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                sf_dtype=sf_dtype,
                sf_vec_size=sf_vec_size,
                native_mma_k=native_mma_k,
                generate_sfc=output_sf is not None,
                has_norm_const=norm_const is not None,
                scale_dtype=scale_dtype,
                channels=channels,
                reduction=reduction,
                experts=experts,
                max_active_clusters=max_active_clusters,
                top_k=top_k,
                gather_input=gather_input,
                scatter_output=scatter_output,
                per_token_scale_is_routed=per_token_scale_is_routed,
                k_steps=k_steps,
                overlap_activation_accumulators=overlap_activation_accumulators,
                pdl_signal_at=pdl_signal_at,
                use_dynamic_scheduler=use_dynamic_scheduler,
                num_tile_info_stages=num_tile_info_stages,
                publish_routing_before_signal=publish_routing_before_signal,
                activation_cache_hint=activation_cache_hint,
                activation_type=activation_type,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                use_per_token_scale=per_token_scale is not None,
                has_token_final_scales=token_final_scales is not None,
                has_clamped_relu2_limit=clamped_relu2_limit is not None,
                use_fused_finalize=use_fused_finalize,
                enable_pdl=enable_pdl,
            )
            args = (*pointers, channels, routes, reduction, experts, num_tokens)
            compiled = _compile_blockscaled_kernel(kernel, args, stream, disk_name)
            _blockscaled_kernel_cache[key] = compiled
        # Channels, reduction, and experts already specialize the cache entry.
        # Only routed capacity and token count remain runtime shape arguments.
        compiled(*pointers, routes, num_tokens, stream=stream)
        if sched_counter_event is not None:
            sched_counter_event.record(torch.cuda.current_stream(activation.device))


def _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps):
    assert a.device.type == "cuda", "Input tensors must be on CUDA device"
    assert b.device.type == "cuda", "Input tensors must be on CUDA device"
    arch = get_compute_capability(a.device)
    if arch not in ((10, 0), (10, 3), (10, 7)):
        raise ValueError(
            f"Swap-AB block-scaled MoE requires SM100, SM103 or SM107, got SM{arch[0]}{arch[1]}"
        )
    k = a.shape[1] * (2 if a_dtype == "float4_e2m1fn" else 1)
    b_k = b.shape[2] * (2 if b_dtype == "float4_e2m1fn" else 1)
    if b_k != k:
        raise ValueError(f"A and B logical K dimensions must match, got {k} and {b_k}")
    if k_steps is not None and (type(k_steps) is not int or k_steps not in (4, 8)):
        raise ValueError("Blackwell k_steps must be None, 4, or 8")
    if a_per_token_scale is not None:
        if a_per_token_scale.device.type != "cuda":
            raise ValueError("a_per_token_scale must be on CUDA device")
        if a_per_token_scale.dtype != torch.float32:
            raise ValueError("a_per_token_scale must have dtype torch.float32")
        if not a_per_token_scale.is_contiguous():
            raise ValueError("a_per_token_scale must be contiguous")
        if a_per_token_scale.shape != (a.shape[0],):
            raise ValueError(
                f"a_per_token_scale must have shape ({a.shape[0]},), "
                f"got {tuple(a_per_token_scale.shape)}"
            )


def launch_gather_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    alpha: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    token_id_mapping: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    a_per_token_scale: Optional[torch.Tensor] = None,
    topk: int = 8,
    a_dtype: str = "float4_e2m1fn",
    b_dtype: str = "float4_e2m1fn",
    sf_dtype: str = "float8_e4m3fn",
    c_dtype: str = "bfloat16",
    sf_vec_size: int = 16,
    quantize_output: bool = False,
    mma_tiler_mn: Tuple[int, int] = (128, 128),
    cluster_shape_mn: Tuple[int, int] = (1, 1),
    sm_count: Optional[int] = None,
    enable_pdl: bool = True,
    activation_type: Union[int, ActivationType] = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    clamped_relu2_limit: Optional[torch.Tensor] = None,
    gated: bool = True,
    k_steps: Optional[int] = None,
    use_dynamic_scheduler: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Gather input inside FC1 with the swap-AB weight layout."""
    _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps)
    if a.dtype == torch.uint8:
        reduction = a.shape[1] * 2
    elif a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        reduction = a.shape[1]
    else:
        raise TypeError(f"unsupported blockscaled activation dtype {a.dtype}")
    if sf_vec_size not in (16, 32) or reduction % (sf_vec_size * 4):
        raise ValueError("unsupported SF geometry")
    if a_scale is None:
        raise ValueError("source SF must be byte-valued linear per-token scales")
    if any(
        not tensor.is_cuda or tensor.device != a.device or not tensor.is_contiguous()
        for tensor in (
            a,
            a_scale,
            token_id_mapping,
            tile_idx_to_mn_limit,
            num_non_exiting_tiles,
        )
    ):
        raise ValueError("same-device contiguous CUDA tensors required")
    if (
        a_scale.numel() != a.shape[0] * (reduction // sf_vec_size)
        or a_scale.element_size() != 1
    ):
        raise ValueError("source SF must be byte-valued linear per-token scales")
    if any(
        tensor.dtype != torch.int32
        for tensor in (
            token_id_mapping,
            tile_idx_to_mn_limit,
            num_non_exiting_tiles,
        )
    ):
        raise TypeError("routing metadata must be int32")
    route_tile = mma_tiler_mn[1]
    if (
        token_id_mapping.numel() % route_tile
        or tile_idx_to_mn_limit.numel() < token_id_mapping.numel() // route_tile
        or num_non_exiting_tiles.numel() != 1
    ):
        raise ValueError("metadata capacity mismatch")
    if a.shape[1] * a.element_size() % 16:
        raise ValueError("payload rows require 16-byte alignment")
    if a.data_ptr() % 32 or a_scale.data_ptr() % 4:
        raise ValueError("unaligned gather input storage")
    normalized_activation_type, expected_gated = normalize_cute_dsl_moe_activation_type(
        activation_type
    )
    if gated != expected_gated:
        raise ValueError(
            f"gated={gated} is inconsistent with activation_type "
            f"{normalized_activation_type!r}"
        )
    validate_cute_dsl_moe_situ_config(
        normalized_activation_type, situ_beta, situ_linear_beta
    )
    validate_cute_dsl_moe_clamped_relu2_config(
        normalized_activation_type, clamped_relu2_limit, a.device
    )

    n = b.shape[1]
    intermediate_size = n // (2 if gated else 1)
    permuted_m = token_id_mapping.shape[0]
    if n % 128 != 0:
        raise ValueError(f"GEMM1 output dim n={n} must be a multiple of 128.")

    # Output quantization is explicit because Float8E4M3FN can also be used as
    # an ordinary (non-block-scaled) output by other internal configurations.
    if quantize_output:
        if c_dtype not in {"float4_e2m1fn", "float8_e4m3fn"}:
            raise ValueError(
                f"Output scale generation is unsupported for c_dtype={c_dtype}"
            )
        is_mxfp8_output = (
            c_dtype == "float8_e4m3fn"
            and sf_dtype == "float8_e8m0fnu"
            and sf_vec_size == 32
        )
        if not is_mxfp8_output and global_scale is None:
            raise ValueError(
                "global_scale is required for normalized block-scaled output"
            )
    elif out_scale is not None or global_scale is not None:
        raise ValueError(
            "out_scale and global_scale are only supported when quantize_output is True"
        )

    a_dtype_cutlass = get_cutlass_dtype(a_dtype)
    b_dtype_cutlass = get_cutlass_dtype(b_dtype)
    sf_dtype_cutlass = get_cutlass_dtype(sf_dtype)
    c_dtype_cutlass = get_cutlass_dtype(c_dtype)
    if (
        a_dtype_cutlass is not b_dtype_cutlass
        and c_dtype_cutlass is not cutlass.Float8E4M3FN
    ):
        raise ValueError(
            "Mixed activation/weight formats require Float8E4M3FN FC1 output"
        )

    # Create output tensor if not provided
    if out is None:
        if quantize_output and c_dtype == "float4_e2m1fn":
            # FP4 output: 2 values per byte
            out = torch.empty(
                (permuted_m, intermediate_size // 2),
                dtype=torch.uint8,
                device=a.device,
            )
        else:
            out = torch.empty(
                (permuted_m, intermediate_size),
                dtype=cutlass_to_torch_dtype(c_dtype_cutlass),
                device=a.device,
            )

    # Create output scale tensor if needed and not provided
    if quantize_output:
        # Scale factor layout for output
        scale_atom_n = sf_vec_size * 4
        scale_rest_n = (intermediate_size + scale_atom_n - 1) // scale_atom_n
        scale_rest_m = (
            (permuted_m + route_tile - 1) // route_tile * ((route_tile + 127) // 128)
        )
        # MMA-compatible scale factor shape, with complete atoms per route.
        if out_scale is None:
            out_scale = torch.empty(
                (32, 4, scale_rest_m, 4, scale_rest_n, 1),
                dtype=torch.uint8,
                device=a.device,
            )
        elif out_scale.numel() != 512 * scale_rest_m * scale_rest_n:
            raise ValueError("output SF storage must contain complete atoms per route")

    _run_blockscaled_gemm(
        weight=b,
        weight_sf=b_scale,
        activation=a,
        activation_sf=a_scale,
        output=out,
        output_sf=out_scale,
        alpha=alpha,
        norm_const=global_scale,
        token_mapping=token_id_mapping,
        expert_idx=tile_idx_to_expert_idx,
        mn_limit=tile_idx_to_mn_limit,
        num_tiles=num_non_exiting_tiles,
        token_final_scales=None,
        per_token_scale=a_per_token_scale,
        num_tokens=a.shape[0],
        top_k=topk,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        activation_type=normalized_activation_type.value,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        clamped_relu2_limit=clamped_relu2_limit,
        use_fused_finalize=False,
        enable_pdl=enable_pdl,
        activation_dtype=a_dtype_cutlass,
        weight_dtype=b_dtype_cutlass,
        sf_dtype=sf_dtype_cutlass,
        sf_vec_size=sf_vec_size,
        gather_input=True,
        scatter_output=False,
        per_token_scale_is_routed=False,
        k_steps=k_steps,
        overlap_activation_accumulators=None,
        pdl_signal_at="startup",
        publish_routing_before_signal=enable_pdl,
        activation_cache_policy="evict_last",
        use_dynamic_scheduler=use_dynamic_scheduler,
        sm_count=sm_count,
    )
    return out, out_scale


def launch_finalize_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    alpha: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    token_final_scales: torch.Tensor,
    a_dtype: str,
    b_dtype: str,
    out: Optional[torch.Tensor] = None,
    a_per_token_scale: Optional[torch.Tensor] = None,
    sf_dtype: str = "float8_e4m3fn",
    out_dtype: str = "bfloat16",
    sf_vec_size: int = 16,
    mma_tiler_mn: Tuple[int, int] = (128, 128),
    cluster_shape_mn: Tuple[int, int] = (1, 1),
    sm_count: Optional[int] = None,
    enable_pdl: bool = True,
    use_fused_finalize: bool = True,
    k_steps: Optional[int] = None,
    use_dynamic_scheduler: bool = True,
) -> torch.Tensor:
    """Launch FC2 with padded routed rows or fused atomic finalize.

    Unfused output has one row per entry in ``permuted_idx_to_expanded_idx``;
    fused output has one row per token.
    """
    _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps)
    a_dtype_cutlass = get_cutlass_dtype(a_dtype)
    b_dtype_cutlass = get_cutlass_dtype(b_dtype)
    sf_dtype_cutlass = get_cutlass_dtype(sf_dtype)
    out_dtype_cutlass = get_cutlass_dtype(out_dtype)
    if token_final_scales.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"Unsupported routing weight dtype: {token_final_scales.dtype}")
    if out_dtype_cutlass not in (cutlass.Float32, cutlass.BFloat16, cutlass.Float16):
        raise ValueError(f"Unsupported FC2 output dtype: {out_dtype}")
    if (
        a_dtype_cutlass is not b_dtype_cutlass
        and out_dtype_cutlass is not cutlass.BFloat16
    ):
        raise ValueError("Mixed activation/weight formats require BF16 FC2 output")

    seq_len, topk = token_final_scales.shape
    n = b.shape[1]
    output_rows = (
        seq_len if use_fused_finalize else permuted_idx_to_expanded_idx.numel()
    )
    # Atomic fused finalize requires zero-initialized output.
    if out is None:
        allocator = torch.zeros if use_fused_finalize else torch.empty
        out = allocator(
            (output_rows, n),
            dtype=cutlass_to_torch_dtype(out_dtype_cutlass),
            device=a.device,
        )
    else:
        expected_out_dtype = cutlass_to_torch_dtype(out_dtype_cutlass)
        if out.shape != (output_rows, n):
            raise ValueError(
                f"out must have shape ({output_rows}, {n}), got {tuple(out.shape)}"
            )
        if out.dtype != expected_out_dtype:
            raise TypeError(
                f"out must have dtype {expected_out_dtype}, got {out.dtype}"
            )
        if out.device != a.device:
            raise ValueError(f"out must be on {a.device}, got {out.device}")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

    _run_blockscaled_gemm(
        weight=b,
        weight_sf=b_scale,
        activation=a,
        activation_sf=a_scale,
        output=out,
        output_sf=None,
        alpha=alpha,
        norm_const=None,
        token_mapping=permuted_idx_to_expanded_idx,
        expert_idx=tile_idx_to_expert_idx,
        mn_limit=tile_idx_to_mn_limit,
        num_tiles=num_non_exiting_tiles,
        token_final_scales=token_final_scales,
        per_token_scale=a_per_token_scale,
        num_tokens=seq_len,
        top_k=topk,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        activation_type=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        swiglu_limit=0.0,
        situ_beta=None,
        situ_linear_beta=None,
        clamped_relu2_limit=None,
        use_fused_finalize=use_fused_finalize,
        enable_pdl=enable_pdl,
        activation_dtype=a_dtype_cutlass,
        weight_dtype=b_dtype_cutlass,
        sf_dtype=sf_dtype_cutlass,
        sf_vec_size=sf_vec_size,
        gather_input=False,
        scatter_output=True,
        per_token_scale_is_routed=True,
        k_steps=k_steps,
        overlap_activation_accumulators=False,
        pdl_signal_at="producer_exit",
        activation_cache_policy="evict_last",
        use_dynamic_scheduler=use_dynamic_scheduler,
        sm_count=sm_count,
    )
    return out
