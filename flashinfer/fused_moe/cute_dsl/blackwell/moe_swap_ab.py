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
    get_num_sm,
    make_ptr,
    torch_to_cutlass_dtype,
)
from flashinfer.tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from flashinfer.utils import get_compute_capability

from ..moe_utils import (
    canonicalize_prq_name,
    normalize_cute_dsl_moe_activation_type,
    prq_reduction_size,
    prq_scale_group,
    prq_seed_words,
    take_deprecated_kwarg,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_cute_dsl_moe_situ_config,
)
from .moe_swap_ab_kernel import Sm100BlockScaledGroupedGemmKernel


_CUDA_GRID_Y_MAX = 65_535

_blockscaled_kernel_cache: Dict[Tuple, Any] = {}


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
    use_clc_scheduler,
    sm_count=None,
    publish_routing_before_signal=False,
    activation_cache_policy: str = "normal",
    # False, or the seed codec ("prq2", "prq3", "prq1", "prq1_dual32" or
    # "prq1_lcg64")
    # from _prq2_weight_check.
    prq2_weights=False,
    prq2_operand_a: Optional[str] = None,
    epilogue_warps: int = 4,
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
    prq1_weights = prq2_weights in PRQ1_WEIGHT_DTYPES
    prq1_codebook = "lcg64" if prq2_weights == PRQ1_LCG64_WEIGHT_DTYPE else "dual32"
    prq3_weights = prq2_weights == PRQ3_WEIGHT_DTYPE
    # Int32 seed words per 128 weights.
    seed_unit_words = 4 if prq1_weights else 12 if prq3_weights else 8
    seed_reduction = _seed_reduction(weight, prq2_weights) if prq2_weights else 0
    prq2_weights = bool(prq2_weights)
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
        seed_reduction
        if prq2_weights
        else weight.shape[2] * (2 if weight_dtype is cutlass.Float4E2M1FN else 1),
        weight.shape[0],
    )
    routes = token_mapping.numel()
    if not Sm100BlockScaledGroupedGemmKernel.can_implement(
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
        prq2_weights=prq2_weights,
        seed_unit_words=seed_unit_words,
    ):
        raise ValueError(
            "Unsupported split block-scaled GEMM shape, output dtype, or K steps"
        )
    mma_m, route_tile = mma_tiler_mn
    # PRQ2 decodes operand A into tensor memory where it fits (M128/M256 at
    # K256 or K512, M512 at K256 with route tiles up to 128); other tactics
    # keep shared operand A.
    # PRQ2 operand A: "tmem" (default) decodes into tensor memory where eligible,
    # "shared" into shared memory, "slab" into one TMEM stage per K tile that is
    # reused across one expert's route tiles (blocked static schedule).
    if prq2_operand_a not in (None, "tmem", "shared", "slab", "tsfa"):
        raise ValueError(f"Unsupported PRQ2 operand-A placement {prq2_operand_a!r}")
    prq2_tmem_a = (
        prq2_weights
        and prq2_operand_a != "shared"
        and Sm100BlockScaledGroupedGemmKernel.prq2_tmem_a_fits(
            mma_m, route_tile, k_steps
        )
    )
    prq2_slab_stages = 0
    if (
        prq2_tmem_a
        and prq2_operand_a == "slab"
        and mma_m <= 256
        and k_steps in (None, 8)
    ):
        k_tiles = (reduction + 511) // 512
        allocated_n = max(32, route_tile)
        sfb_cols = 32 * max(1, allocated_n // 128)
        # One accumulator, the SFB and one K512 A stage (64 A + 32 SFA columns)
        # per K tile in 512 columns.
        # The slab schedule gives every CTA group one M tile: it needs at least
        # as many CTA groups as M tiles.
        cta_groups = (sm_count or get_num_sm(activation.device)) // cluster_shape_mn[0]
        if (
            allocated_n + sfb_cols + 96 * k_tiles <= 512
            and cta_groups >= (channels + mma_m - 1) // mma_m
        ):
            prq2_slab_stages = k_tiles
            use_clc_scheduler = False
    stream = current_cuda_stream()
    # PRQ scales [E, N, K/G]: the kernel reads the scales of 128 weights as one
    # uint8 (G128), int32 (G32) or int64 (G16) element.
    scale_group = reduction // weight_sf.shape[2] if prq2_weights else 128
    scale_ptr_dtype = {128: cutlass.Uint8, 32: cutlass.Int32, 16: cutlass.Int64}[
        scale_group
    ]
    pointers = (
        _blockscaled_ptr(weight, cutlass.Int32 if prq2_weights else weight_dtype, 32),
        _blockscaled_ptr(
            weight_sf,
            scale_ptr_dtype if prq2_weights else sf_dtype,
            # Compiled kernels are cached without the scale address: assume
            # only the alignment that prq_scale_group checks for G32/G16.
            16 if scale_group == 128 else 128 // scale_group,
        ),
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
    )
    device_sms = get_num_sm(activation.device)
    num_sms = device_sms if sm_count is None else sm_count
    # A CLC grid can occupy the whole device, so honor an explicit SM budget
    # with the bounded persistent launch. There is also no cancellation
    # opportunity when the entire allocated work grid fits concurrently.
    # The CLC grid's Y axis is the allocated route-tile capacity.
    work_clusters = ((channels + mma_m - 1) // mma_m) * (routes // route_tile)
    use_clc_scheduler = use_clc_scheduler and (
        num_sms >= device_sms
        and work_clusters > num_sms // cluster_shape_mn[0]
        and routes // route_tile <= _CUDA_GRID_Y_MAX
    )
    # Shared scale block (TMEM SFA path): full M tiles and a 16-byte aligned
    # scale tensor for the bulk copy; otherwise per-row global scale loads.
    scale_block_groups = (
        reduction // 128
        if prq2_tmem_a and channels % mma_m == 0 and weight_sf.data_ptr() % 16 == 0
        else 0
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
        num_sms,
        top_k,
        gather_input,
        scatter_output,
        per_token_scale_is_routed,
        k_steps,
        overlap_activation_accumulators,
        pdl_signal_at,
        use_clc_scheduler,
        publish_routing_before_signal,
        activation_cache_hint,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        per_token_scale is not None,
        use_fused_finalize,
        enable_pdl,
        prq2_weights,
        prq2_tmem_a,
        prq2_slab_stages,
        prq1_weights,
        prq1_codebook,
        prq3_weights,
        epilogue_warps,
        prq2_operand_a == "tsfa",
        scale_block_groups,
        scale_group,
    )
    seed_box_words = (
        Sm100BlockScaledGroupedGemmKernel.prq2_seed_box_words(
            reduction,
            prq1_weights,
            64 * (k_steps if k_steps is not None else (8 if mma_m <= 256 else 4)),
            prq3_weights,
        )
        if prq2_tmem_a
        else 4
    )
    compiled = _blockscaled_kernel_cache.get(key)
    if compiled is None:
        tile_k, native_mma_k = (
            (256, 64)
            if activation_dtype is cutlass.Float4E2M1FN
            and weight_dtype is cutlass.Float4E2M1FN
            else (128, 32)
        )
        if (
            native_mma_k == 64
            and sf_vec_size == 16
            and not prq2_weights
            and get_compute_capability(activation.device) == (10, 3)
        ):
            native_mma_k = 96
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
            use_clc_scheduler=use_clc_scheduler,
            num_tile_info_stages=1,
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
            max_active_clusters=num_sms,
            prq2_weights=prq2_weights,
            prq2_tmem_a=prq2_tmem_a,
            prq2_slab_stages=prq2_slab_stages,
            prq1_weights=prq1_weights,
            prq1_codebook=prq1_codebook,
            prq3_weights=prq3_weights,
            epilogue_warps=epilogue_warps,
            seed_box_words=seed_box_words,
            force_tmem_sfa=prq2_tmem_a and prq2_operand_a == "tsfa",
            scale_block_groups=scale_block_groups,
            scale_group=scale_group,
        )
        args = (*pointers, channels, routes, reduction, experts, num_tokens)
        compiled = cute.compile(kernel.wrapper, *args, stream=stream)
        _blockscaled_kernel_cache[key] = compiled
    # Channels, reduction, and experts already specialize the cache entry.
    # Only routed capacity and token count remain runtime shape arguments.
    compiled(*pointers, routes, num_tokens, stream=stream)


PRQ2_WEIGHT_DTYPE = "prq2"
# PRQ1 seeds expand with the dual32 codebook ("prq1", or the explicit
# "prq1_dual32"), or with lcg64 ("prq1_lcg64"); the storage is the same.
PRQ1_WEIGHT_DTYPE = "prq1"
PRQ1_DUAL32_WEIGHT_DTYPE = "prq1_dual32"
PRQ1_LCG64_WEIGHT_DTYPE = "prq1_lcg64"
PRQ1_WEIGHT_DTYPES = (
    PRQ1_WEIGHT_DTYPE,
    PRQ1_DUAL32_WEIGHT_DTYPE,
    PRQ1_LCG64_WEIGHT_DTYPE,
)
# PRQ3 (3 bit): uint8 seeds [E, N, 3K/8], two 12-bit seeds per 24-bit container.
PRQ3_WEIGHT_DTYPE = "prq3"
SEED_WEIGHT_DTYPES = (PRQ2_WEIGHT_DTYPE, PRQ3_WEIGHT_DTYPE, *PRQ1_WEIGHT_DTYPES)


def _prq_seed_view(b, b_dtype):
    """PRQ uint8 seed bytes -> the kernel word view (no copy); others unchanged."""
    if b_dtype not in SEED_WEIGHT_DTYPES:
        return b
    return prq_seed_words(b, b_dtype[:4], "b")


def _seed_reduction(b, b_dtype):
    """Logical K of the kernel word view ``b`` of PRQ seeds."""
    return prq_reduction_size(b_dtype[:4], b.shape[2] * b.element_size())


def _prq2_weight_check(b, b_scale, b_dtype, a_dtype, sf_vec_size):
    """Seed weights: False, or the codec name (an entry of SEED_WEIGHT_DTYPES).

    ``b`` is the kernel word view of the uint8 seed bytes (``_prq_seed_view``):
    PRQ2 int32 seed pairs [E, N, K/16]; PRQ1 (1 bit) uint16 seeds [E, N, K/16]
    (dual32, or lcg64 for "prq1_lcg64"); PRQ3 int32 words [E, N, 3K/32]
    (24-bit containers of two 12-bit seeds). All use signed E4M3 scale bytes
    [E, N, K/G], G = 128, 32 or 16 (``prq_scale_group``).
    """
    if b_dtype not in SEED_WEIGHT_DTYPES:
        return False
    if a_dtype != "float4_e2m1fn" or sf_vec_size != 16:
        raise ValueError("PRQ weights require NVFP4 activations")
    seed_dtypes = (
        (torch.uint16, torch.int16) if b_dtype in PRQ1_WEIGHT_DTYPES else (torch.int32,)
    )
    if b.dtype not in seed_dtypes or b.dim() != 3 or not b.is_contiguous():
        raise ValueError(
            "PRQ2 seeds must be contiguous int32 [E, N, K/16]; "
            "PRQ1 seeds contiguous uint16 [E, N, K/16]; "
            "PRQ3 seeds contiguous int32 [E, N, 3K/32]"
        )
    k = _seed_reduction(b, b_dtype)
    if k % 128:
        raise ValueError("PRQ seeds must cover a multiple of 128 weights per row")
    prq_scale_group(b_scale, b, k, "b_scale")
    return b_dtype


def _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps):
    assert a.device.type == "cuda", "Input tensors must be on CUDA device"
    assert b.device.type == "cuda", "Input tensors must be on CUDA device"
    if b_dtype in SEED_WEIGHT_DTYPES and b.device != a.device:
        raise ValueError("PRQ seeds must be on the activation device")
    arch = get_compute_capability(a.device)
    if b_dtype in SEED_WEIGHT_DTYPES and arch not in ((10, 0), (10, 3)):
        raise ValueError(
            f"PRQ weights require SM100 or SM103, got SM{arch[0]}{arch[1]}"
        )
    if arch not in ((10, 0), (10, 3), (10, 7)):
        raise ValueError(
            f"Swap-AB block-scaled MoE requires SM100, SM103 or SM107, got SM{arch[0]}{arch[1]}"
        )
    k = a.shape[1] * (2 if a_dtype == "float4_e2m1fn" else 1)
    b_k = (
        _seed_reduction(b, b_dtype)
        if b_dtype in SEED_WEIGHT_DTYPES
        else b.shape[2] * (2 if b_dtype == "float4_e2m1fn" else 1)
    )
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
    use_clc_scheduler: bool = True,
    prq2_operand_a: Optional[str] = None,
    epilogue_warps: int = 4,
    nrv2_operand_a: Optional[str] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Gather input inside FC1 with the swap-AB weight layout.

    ``epilogue_warps`` is 4 or 8 (two epilogue warpgroups split the token slabs).
    """
    b_dtype = canonicalize_prq_name(b_dtype, "b_dtype")
    prq2_operand_a = take_deprecated_kwarg(
        "nrv2_operand_a", nrv2_operand_a, "prq2_operand_a", prq2_operand_a, None
    )
    b = _prq_seed_view(b, b_dtype)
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
    if type(use_clc_scheduler) is not bool:
        raise ValueError("use_clc_scheduler must be a boolean")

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

    prq2_weights = _prq2_weight_check(b, b_scale, b_dtype, a_dtype, sf_vec_size)
    a_dtype_cutlass = get_cutlass_dtype(a_dtype)
    b_dtype_cutlass = get_cutlass_dtype("float4_e2m1fn" if prq2_weights else b_dtype)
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
        use_clc_scheduler=use_clc_scheduler,
        sm_count=sm_count,
        prq2_weights=prq2_weights,
        prq2_operand_a=prq2_operand_a,
        epilogue_warps=epilogue_warps,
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
    use_clc_scheduler: bool = False,
    prq2_operand_a: Optional[str] = None,
    nrv2_operand_a: Optional[str] = None,
) -> torch.Tensor:
    """Launch FC2 with padded routed rows or fused atomic finalize.

    Unfused output has one row per entry in ``permuted_idx_to_expanded_idx``;
    fused output has one row per token.
    """
    b_dtype = canonicalize_prq_name(b_dtype, "b_dtype")
    prq2_operand_a = take_deprecated_kwarg(
        "nrv2_operand_a", nrv2_operand_a, "prq2_operand_a", prq2_operand_a, None
    )
    b = _prq_seed_view(b, b_dtype)
    _check_gemm_inputs(a, b, a_dtype, b_dtype, a_per_token_scale, k_steps)
    prq2_weights = _prq2_weight_check(b, b_scale, b_dtype, a_dtype, sf_vec_size)
    a_dtype_cutlass = get_cutlass_dtype(a_dtype)
    b_dtype_cutlass = get_cutlass_dtype("float4_e2m1fn" if prq2_weights else b_dtype)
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
        use_clc_scheduler=use_clc_scheduler,
        sm_count=sm_count,
        prq2_weights=prq2_weights,
        prq2_operand_a=prq2_operand_a,
    )
    return out
