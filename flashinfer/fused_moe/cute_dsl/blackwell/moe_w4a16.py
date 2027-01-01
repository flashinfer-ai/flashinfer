# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: Apache-2.0

"""SM100 NVFP4-weight, BF16-activation fused MoE launcher."""

from dataclasses import dataclass
from functools import partial
from typing import Dict, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from flashinfer.cute_dsl.utils import (
    current_cuda_stream,
    get_max_active_clusters,
    make_ptr,
)
from flashinfer.fused_moe.cute_dsl.moe_utils import (
    allocate_moe_sort_buffers,
    get_max_num_permuted_tokens,
    moe_output_memset_inplace,
    moe_sort,
    W4A16_CUTE_DSL_MOE_ACTIVATION_TYPES,
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_situ_config,
)
from flashinfer.jit.cute_dsl_core import _compile_in_process
from flashinfer.tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from flashinfer.utils import get_compute_capability

from .moe_finalize import moe_unpermute
from .moe_scheduler import (
    _retired_sched_counters as _retired_sched_counters,
    _sched_counter_lock as _sched_counter_lock,
    acquire_sched_counter as _acquire_sched_counter,
)
from .moe_w4a16_kernel import Sm100W4A16GroupedGemmKernel


W4A16GemmTactic = Tuple[Tuple[int, int, int], Tuple[int, int], bool]
W4A16MoeTactic = Tuple[W4A16GemmTactic, W4A16GemmTactic]

# Fixed correctness fallback used when no tuned tactic is available. Runtime
# performance selection belongs to CuteDslFusedMoEW4A16Runner.
DEFAULT_W4A16_MOE_TACTIC: W4A16MoeTactic = (
    ((256, 128, 256), (2, 1), True),
    ((256, 128, 256), (2, 1), True),
)


@dataclass
class _W4A16Workspace:
    moe_sort_buffers: Dict[str, torch.Tensor]
    hidden_workspace: Optional[torch.Tensor]
    intermediate: torch.Tensor


_kernel_cache: Dict[Tuple, object] = {}
_gated_weight_group_size_cache: Dict[Tuple[Optional[int], bool], int] = {}


def _w4a16_ptr(address, dtype, alignment: int = 16):
    if address is None or not isinstance(address, int):
        return address
    return make_ptr(dtype, address, cutlass.AddressSpace.gmem, assumed_align=alignment)


def _get_gated_weight_group_size(device: torch.device, swap_ab: bool) -> int:
    key = (device.index, swap_ab)
    group_size = _gated_weight_group_size_cache.get(key)
    if group_size is None:
        from flashinfer.fused_moe.prepare import _cute_dsl_gated_weight_group_size

        group_size = _cute_dsl_gated_weight_group_size(device, swap_ab)
        _gated_weight_group_size_cache[key] = group_size
    return group_size


def _uses_dynamic_scheduler(
    m: int,
    n: int,
    tactic: W4A16GemmTactic,
    max_active_clusters: int,
    k: Optional[int] = None,
    num_tokens: Optional[int] = None,
) -> bool:
    """Select exact-bound dynamic counter scheduling for multi-wave GEMMs.

    Skip dynamic scheduling at ultra-low token counts (<= 4, where active
    experts have ~1 token each), on single-K-tile GEMMs (k_tiles <= 1, where
    there is no multi-stage K-loop to hide atomic claim / DSMEM broadcast
    latency), and on short-K low-latency decode tiles (route_tile < 64 and
    k_tiles <= 3).
    """
    (mma_tiler_m, route_tile, mma_tiler_k), cluster_shape_mn, _ = tactic
    if num_tokens is not None and num_tokens <= 4:
        return False
    if k is not None:
        k_tiles = (k + mma_tiler_k - 1) // mma_tiler_k
        if k_tiles <= 1 or (route_tile < 64 and k_tiles <= 3):
            return False
    cta_group_size = 2 if mma_tiler_m == 256 else 1
    cta_tile_m = mma_tiler_m // cta_group_size
    num_ctas_m = (m + cta_tile_m - 1) // cta_tile_m
    num_ctas_n = (n + route_tile - 1) // route_tile
    num_problem_clusters = (
        (num_ctas_m + cluster_shape_mn[0] - 1) // cluster_shape_mn[0]
    ) * ((num_ctas_n + cluster_shape_mn[1] - 1) // cluster_shape_mn[1])
    return num_problem_clusters > max_active_clusters


def _get_workspace(
    x: torch.Tensor,
    top_k: int,
    num_experts: int,
    num_local_experts: int,
    intermediate_size: int,
    route_tile: int,
    use_fused_finalize: bool = False,
) -> _W4A16Workspace:
    num_tokens = int(x.size(0))
    route_slots = get_max_num_permuted_tokens(
        num_tokens, top_k, num_local_experts, route_tile
    )
    return _W4A16Workspace(
        moe_sort_buffers=allocate_moe_sort_buffers(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            tile_tokens_dim=route_tile,
            device=x.device,
        ),
        # Match the established W4A4 wrapper path: scratch tensors are local to
        # one invocation, so PyTorch's caching allocator can reuse them across
        # sequential layers and its private graph pool owns captured addresses.
        hidden_workspace=(
            None
            if use_fused_finalize
            else torch.empty(
                (route_slots, x.size(1)), dtype=torch.bfloat16, device=x.device
            )
        ),
        intermediate=torch.empty(
            (route_slots, intermediate_size),
            dtype=torch.bfloat16,
            device=x.device,
        ),
    )


def _get_compiled_kernel(
    num_local_experts: int,
    weight_ptr,
    weight_sf_ptr,
    activation_ptr,
    tile_idx_to_expert_idx_ptr,
    tile_idx_to_mn_limit_ptr,
    num_non_exiting_tiles_ptr,
    alpha_ptr,
    output_ptr,
    permuted_idx_to_expanded_idx_ptr,
    token_final_scales_ptr,
    sched_counter_ptr,
    m: int,
    n: int,
    k: int,
    num_tokens: int,
    top_k: int,
    max_active_clusters: int,
    stream,
    activation_type: Optional[ActivationType],
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    use_fused_finalize: bool,
    enable_pdl: bool,
    use_dynamic_scheduler: bool,
    mma_tiler_mnk: Tuple[int, int, int],
    cluster_shape_mn: Tuple[int, int],
    raster_along_m: bool,
    gated_weight_group_size: int,
    gather_input: bool,
    compute_capability: Optional[Tuple[int, int]] = None,
):
    mma_tiler_m, route_tile, mma_tiler_k = mma_tiler_mnk
    use_2cta_instrs = mma_tiler_m == 256
    cta_tile_m = mma_tiler_m // (2 if use_2cta_instrs else 1)
    m_cluster_aligned = m > 0 and m % (cta_tile_m * cluster_shape_mn[0]) == 0
    transform_fragment_size = 128
    cache_key = (
        compute_capability,
        num_local_experts,
        m,
        k,
        max_active_clusters,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        use_fused_finalize,
        top_k,
        enable_pdl,
        use_dynamic_scheduler,
        mma_tiler_m,
        mma_tiler_k,
        route_tile,
        cluster_shape_mn,
        raster_along_m,
        transform_fragment_size,
        m_cluster_aligned,
        gated_weight_group_size,
        gather_input,
        permuted_idx_to_expanded_idx_ptr is not None,
        token_final_scales_ptr is not None,
        sched_counter_ptr is not None,
    )
    compiled = _kernel_cache.get(cache_key)
    if compiled is None:
        kernel = Sm100W4A16GroupedGemmKernel(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=use_2cta_instrs,
            mma_tiler_mnk=(mma_tiler_m, route_tile, mma_tiler_k),
            cluster_shape_mn=cluster_shape_mn,
            group_count=num_local_experts,
            activation_type=(
                int(activation_type) if activation_type is not None else None
            ),
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_fused_finalize=use_fused_finalize,
            enable_pdl=enable_pdl,
            use_dynamic_scheduler=use_dynamic_scheduler,
            raster_along_m=raster_along_m,
            transform_fragment_size=transform_fragment_size,
            m_cluster_aligned=m_cluster_aligned,
            gated_weight_group_size=gated_weight_group_size,
            gather_input=gather_input,
            gather_top_k=top_k if gather_input else 1,
        )
        compile_options = (
            "--enable-tvm-ffi --ptxas-options='-maxrregcount=96'"
            if kernel.threads_per_cta > 512
            else "--enable-tvm-ffi"
        )
        compile_stream = (
            cuda.CUstream(stream) if isinstance(stream, int) else stream
        )
        compile_fn = partial(
            cute.compile,
            kernel.wrapper,
            _w4a16_ptr(weight_ptr, cutlass.Float4E2M1FN, 32),
            _w4a16_ptr(weight_sf_ptr, cutlass.Float8E4M3FN, 16),
            _w4a16_ptr(activation_ptr, cutlass.BFloat16, 16),
            _w4a16_ptr(tile_idx_to_expert_idx_ptr, cutlass.Int32, 16),
            _w4a16_ptr(tile_idx_to_mn_limit_ptr, cutlass.Int32, 16),
            _w4a16_ptr(num_non_exiting_tiles_ptr, cutlass.Int32, 16),
            _w4a16_ptr(alpha_ptr, cutlass.Float32, 16),
            _w4a16_ptr(output_ptr, cutlass.BFloat16, 32),
            _w4a16_ptr(permuted_idx_to_expanded_idx_ptr, cutlass.Int32, 16),
            _w4a16_ptr(token_final_scales_ptr, cutlass.Float32, 16),
            _w4a16_ptr(sched_counter_ptr, cutlass.Int32, 8),
            m,
            n,
            k,
            num_tokens,
            top_k,
            max_active_clusters=max_active_clusters,
            stream=compile_stream,
            options=compile_options,
        )
        compiled = _compile_in_process(compile_fn)
        _kernel_cache[cache_key] = compiled
    return compiled


def _prepare_sched_counter(
    device: torch.device,
    m: int,
    n: int,
    k: int,
    num_tokens: int,
    tactic: W4A16GemmTactic,
    max_active_clusters: int,
    slot: int,
    cur_dev: Optional[int] = None,
    stream_id: Optional[int] = None,
    is_capturing: Optional[bool] = None,
) -> Tuple[bool, Optional[torch.Tensor], Optional[torch.cuda.Event]]:
    use_dynamic = _uses_dynamic_scheduler(
        m=m,
        n=n,
        k=k,
        num_tokens=num_tokens,
        tactic=tactic,
        max_active_clusters=max_active_clusters,
    )
    if not use_dynamic:
        return False, None, None
    counter, event = _acquire_sched_counter(
        device,
        slot=slot,
        cur_dev=cur_dev,
        stream_id=stream_id,
        is_capturing=is_capturing,
    )
    return True, counter, event


def _run_grouped_gemm(
    weight: torch.Tensor,
    weight_sf: torch.Tensor,
    activations: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    alpha: torch.Tensor,
    output: torch.Tensor,
    num_local_experts: int,
    activation_type: Optional[ActivationType],
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    use_fused_finalize: bool,
    permuted_idx_to_expanded_idx: Optional[torch.Tensor],
    token_final_scales: Optional[torch.Tensor],
    enable_pdl: bool,
    tactic: W4A16GemmTactic,
    swap_ab: bool,
    gather_input: bool = False,
    gather_top_k: int = 1,
    sched_counter: Optional[torch.Tensor] = None,
    sched_counter_event: Optional[torch.cuda.Event] = None,
    use_dynamic_scheduler: Optional[bool] = None,
    max_active_clusters: Optional[int] = None,
    gated_weight_group_size: Optional[int] = None,
    _main_stream: Optional[torch.cuda.Stream] = None,
    _stream_int: Optional[int] = None,
    _cur_dev: Optional[int] = None,
    _compute_capability: Optional[Tuple[int, int]] = None,
) -> None:
    if gated_weight_group_size is None:
        gated_weight_group_size = _get_gated_weight_group_size(weight.device, swap_ab)
    m = int(weight.size(1))
    k = int(weight.size(2)) * 2
    n = int(output.size(0)) if gather_input else int(activations.size(0))
    mma_tiler_mnk, cluster_shape_mn, raster_along_m = tactic
    if max_active_clusters is None:
        max_active_clusters = get_max_active_clusters(
            cluster_shape_mn[0] * cluster_shape_mn[1], weight.device
        )
    if use_dynamic_scheduler is None:
        use_dynamic_scheduler = _uses_dynamic_scheduler(
            m=m,
            n=n,
            k=k,
            num_tokens=int(activations.size(0)) if gather_input else None,
            tactic=tactic,
            max_active_clusters=max_active_clusters,
        )
    if use_dynamic_scheduler and sched_counter is None:
        sched_counter, sched_counter_event = _acquire_sched_counter(
            weight.device,
            slot=0 if activation_type is not None else 1,
            cur_dev=_cur_dev,
            stream_id=_stream_int,
        )
    weight_ptr = weight.data_ptr()
    weight_sf_ptr = weight_sf.data_ptr()
    activation_ptr = activations.data_ptr()
    tile_idx_to_expert_idx_ptr = tile_idx_to_expert_idx.data_ptr()
    tile_idx_to_mn_limit_ptr = tile_idx_to_mn_limit.data_ptr()
    num_non_exiting_tiles_ptr = num_non_exiting_tiles.data_ptr()
    alpha_ptr = alpha.data_ptr()
    output_ptr = output.data_ptr()
    permuted_idx_to_expanded_idx_ptr = (
        permuted_idx_to_expanded_idx.data_ptr()
        if permuted_idx_to_expanded_idx is not None
        else None
    )
    token_final_scales_ptr = (
        token_final_scales.data_ptr() if token_final_scales is not None else None
    )
    sched_counter_ptr = (
        sched_counter.data_ptr()
        if use_dynamic_scheduler and sched_counter is not None
        else None
    )
    if (weight_ptr | output_ptr) % 32:
        raise ValueError("weight and output must be 32-byte aligned")
    align16_bits = (
        weight_sf_ptr
        | activation_ptr
        | tile_idx_to_expert_idx_ptr
        | tile_idx_to_mn_limit_ptr
        | num_non_exiting_tiles_ptr
        | alpha_ptr
        | (permuted_idx_to_expanded_idx_ptr or 0)
        | (token_final_scales_ptr or 0)
    )
    if align16_bits % 16:
        raise ValueError("scale, activation, and metadata tensors must be 16-byte aligned")
    if sched_counter_ptr is not None and sched_counter_ptr % 8:
        raise ValueError("scheduler counter must be 8-byte aligned")
    num_tokens = (
        int(activations.size(0))
        if gather_input
        else int(output.size(0))
        if use_fused_finalize
        else 0
    )
    top_k = (
        gather_top_k
        if gather_input
        else int(token_final_scales.size(1))
        if token_final_scales is not None
        else 0
    )

    dev_idx = weight.device.index
    prev_dev = torch.cuda.current_device() if _cur_dev is None else _cur_dev
    switch_dev = dev_idx is not None and dev_idx != prev_dev
    if switch_dev:
        torch.cuda.set_device(dev_idx)
    try:
        if _stream_int is not None:
            stream_int = _stream_int
            current_stream = _main_stream
        elif _main_stream is not None:
            current_stream = _main_stream
            stream_int = current_stream.cuda_stream
        else:
            current_stream = torch.cuda.current_stream(weight.device)
            stream_int = current_stream.cuda_stream
        cc = (
            get_compute_capability(weight.device)
            if _compute_capability is None
            else _compute_capability
        )
        compiled = _get_compiled_kernel(
            num_local_experts,
            weight_ptr,
            weight_sf_ptr,
            activation_ptr,
            tile_idx_to_expert_idx_ptr,
            tile_idx_to_mn_limit_ptr,
            num_non_exiting_tiles_ptr,
            alpha_ptr,
            output_ptr,
            permuted_idx_to_expanded_idx_ptr,
            token_final_scales_ptr,
            sched_counter_ptr,
            m,
            n,
            k,
            num_tokens,
            top_k,
            max_active_clusters,
            stream_int,
            activation_type,
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
            situ_beta,
            situ_linear_beta,
            use_fused_finalize,
            enable_pdl,
            use_dynamic_scheduler,
            mma_tiler_mnk,
            cluster_shape_mn,
            raster_along_m,
            gated_weight_group_size,
            gather_input,
            compute_capability=cc,
        )
        compiled(
            weight_ptr,
            weight_sf_ptr,
            activation_ptr,
            tile_idx_to_expert_idx_ptr,
            tile_idx_to_mn_limit_ptr,
            num_non_exiting_tiles_ptr,
            alpha_ptr,
            output_ptr,
            permuted_idx_to_expanded_idx_ptr,
            token_final_scales_ptr,
            sched_counter_ptr,
            n,
            num_tokens,
            stream_int,
        )
        if sched_counter_event is not None:
            if current_stream is None:
                current_stream = torch.cuda.current_stream(weight.device)
            sched_counter_event.record(current_stream)
    finally:
        if switch_dev:
            torch.cuda.set_device(prev_dev)


def launch_w4a16_moe(
    x: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_weight_sf: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    num_experts: int,
    num_local_experts: int,
    local_expert_offset: int,
    moe_output: torch.Tensor,
    use_fused_finalize: bool,
    enable_pdl: bool,
    activation_type: ActivationType,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    tactic: Optional[W4A16MoeTactic] = None,
    swap_ab: bool = False,
) -> torch.Tensor:
    """Run BF16 activations against online-decoded NVFP4 expert weights."""
    top_k = int(token_selected_experts.size(1))
    intermediate_size = int(w2_weight.size(2)) * 2
    activation_type, gated = normalize_cute_dsl_moe_activation_type(
        activation_type, W4A16_CUTE_DSL_MOE_ACTIVATION_TYPES, backend="W4A16"
    )
    validate_cute_dsl_moe_situ_config(activation_type, situ_beta, situ_linear_beta)
    gemm1_output_size = intermediate_size * (2 if gated else 1)
    if int(w1_weight.size(1)) != gemm1_output_size:
        raise ValueError(
            f"w1_weight dim 1 must be {gemm1_output_size} for "
            f"{activation_type.name}, got {w1_weight.size(1)}"
        )
    if tactic is None:
        tactic = DEFAULT_W4A16_MOE_TACTIC
    gemm1_tactic, gemm2_tactic = tactic
    route_tile = gemm1_tactic[0][1]
    if gemm2_tactic[0][1] != route_tile:
        raise ValueError("W4A16 GEMM tactics must use the same routed-row tile")
    if gemm1_tactic[1][1] != 1 or gemm2_tactic[1][1] != 1:
        raise ValueError("W4A16 grouped GEMM tactics require cluster N == 1")
    workspace = _get_workspace(
        x,
        top_k,
        num_experts,
        num_local_experts,
        intermediate_size,
        route_tile,
        use_fused_finalize=use_fused_finalize,
    )
    device = x.device
    dev_idx = device.index
    prev_dev = torch.cuda.current_device()
    active_dev = dev_idx if dev_idx is not None else prev_dev
    switch_dev = dev_idx is not None and dev_idx != prev_dev
    if switch_dev:
        torch.cuda.set_device(dev_idx)
    try:
        main_stream = torch.cuda.current_stream(device)
        stream_int = main_stream.cuda_stream
        is_capturing = torch.cuda.is_current_stream_capturing()
        cc = get_compute_capability(device)
        gated_weight_group_size = _get_gated_weight_group_size(device, swap_ab)
        num_tokens = int(x.size(0))
        route_slots = int(workspace.intermediate.size(0))
        gemm1_cluster_size = gemm1_tactic[1][0] * gemm1_tactic[1][1]
        gemm2_cluster_size = gemm2_tactic[1][0] * gemm2_tactic[1][1]
        gemm1_max_active_clusters = get_max_active_clusters(gemm1_cluster_size, dev_idx)
        gemm2_max_active_clusters = (
            gemm1_max_active_clusters
            if gemm2_cluster_size == gemm1_cluster_size
            else get_max_active_clusters(gemm2_cluster_size, dev_idx)
        )
        gemm1_use_dynamic, gemm1_sched_counter, gemm1_sched_event = (
            _prepare_sched_counter(
                device,
                int(w1_weight.size(1)),
                route_slots,
                int(w1_weight.size(2)) * 2,
                num_tokens,
                gemm1_tactic,
                gemm1_max_active_clusters,
                slot=0,
                cur_dev=active_dev,
                stream_id=stream_int,
                is_capturing=is_capturing,
            )
        )
        gemm2_use_dynamic, gemm2_sched_counter, gemm2_sched_event = (
            _prepare_sched_counter(
                device,
                int(w2_weight.size(1)),
                route_slots,
                intermediate_size,
                num_tokens,
                gemm2_tactic,
                gemm2_max_active_clusters,
                slot=1,
                cur_dev=active_dev,
                stream_id=stream_int,
                is_capturing=is_capturing,
            )
        )

        (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            _,
            num_non_exiting_tiles,
        ) = moe_sort(
            token_selected_experts=token_selected_experts,
            token_final_scales=token_final_scales,
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=local_expert_offset,
            num_local_experts=num_local_experts,
            tile_tokens_dim=route_tile,
            enable_pdl=enable_pdl,
            _main_stream=main_stream,
            **workspace.moe_sort_buffers,
        )
        hidden_workspace = workspace.hidden_workspace
        intermediate = workspace.intermediate
        _run_grouped_gemm(
            weight=w1_weight,
            weight_sf=w1_weight_sf,
            activations=x,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            num_non_exiting_tiles=num_non_exiting_tiles,
            alpha=w1_alpha,
            output=intermediate,
            num_local_experts=num_local_experts,
            activation_type=activation_type,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_fused_finalize=False,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            token_final_scales=None,
            enable_pdl=enable_pdl,
            tactic=gemm1_tactic,
            swap_ab=swap_ab,
            gather_input=True,
            gather_top_k=top_k,
            sched_counter=gemm1_sched_counter,
            sched_counter_event=gemm1_sched_event,
            use_dynamic_scheduler=gemm1_use_dynamic,
            max_active_clusters=gemm1_max_active_clusters,
            gated_weight_group_size=gated_weight_group_size,
            _main_stream=main_stream,
            _stream_int=stream_int,
            _cur_dev=active_dev,
            _compute_capability=cc,
        )
        if use_fused_finalize:
            gemm2_output = moe_output
            moe_output_memset_inplace(moe_output)
        else:
            assert hidden_workspace is not None
            gemm2_output = hidden_workspace
        _run_grouped_gemm(
            weight=w2_weight,
            weight_sf=w2_weight_sf,
            activations=intermediate,
            tile_idx_to_expert_idx=tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            num_non_exiting_tiles=num_non_exiting_tiles,
            alpha=w2_alpha,
            output=gemm2_output,
            num_local_experts=num_local_experts,
            activation_type=None,
            swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
            swiglu_beta=DEFAULT_SWIGLU_BETA,
            swiglu_limit=DEFAULT_SWIGLU_LIMIT,
            situ_beta=None,
            situ_linear_beta=None,
            use_fused_finalize=use_fused_finalize,
            permuted_idx_to_expanded_idx=(
                permuted_idx_to_expanded_idx if use_fused_finalize else None
            ),
            token_final_scales=token_final_scales if use_fused_finalize else None,
            enable_pdl=enable_pdl,
            tactic=gemm2_tactic,
            swap_ab=swap_ab,
            gather_input=False,
            gather_top_k=1,
            sched_counter=gemm2_sched_counter,
            sched_counter_event=gemm2_sched_event,
            use_dynamic_scheduler=gemm2_use_dynamic,
            max_active_clusters=gemm2_max_active_clusters,
            gated_weight_group_size=gated_weight_group_size,
            _main_stream=main_stream,
            _stream_int=stream_int,
            _cur_dev=active_dev,
            _compute_capability=cc,
        )
        if not use_fused_finalize:
            moe_unpermute(
                permuted_input=gemm2_output,
                output=moe_output,
                expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                topk_scales=token_final_scales,
                num_tokens=num_tokens,
                top_k=top_k,
                enable_pdl=enable_pdl,
                expected_active_slots=max(
                    1, (top_k * num_local_experts) // max(num_experts, 1)
                ),
                _stream_int=stream_int,
                _cur_dev=active_dev,
            )
        return moe_output
    finally:
        if switch_dev:
            torch.cuda.set_device(prev_dev)


__all__ = ["launch_w4a16_moe"]
