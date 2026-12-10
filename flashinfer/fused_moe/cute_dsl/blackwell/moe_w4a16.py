# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: Apache-2.0

"""SM100 NVFP4-weight, BF16-activation fused MoE launcher."""

from dataclasses import dataclass
import sys
import threading
from typing import Dict, List, Optional, Tuple
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from flashinfer.utils import get_compute_capability

from flashinfer.cute_dsl.utils import (
    current_cuda_stream,
    get_max_active_clusters,
    make_ptr,
)
from flashinfer.fused_moe.cute_dsl.moe_utils import (
    prq_reduction_size,
    prq_scale_group,
    prq_seed_words,
    take_deprecated_kwarg,
    allocate_moe_sort_buffers,
    get_max_num_permuted_tokens,
    moe_output_memset_inplace,
    moe_sort,
    W4A16_CUTE_DSL_MOE_ACTIVATION_TYPES,
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_situ_config,
)
from flashinfer.tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)

from .moe_finalize import moe_unpermute
from .moe_w4a16_kernel import Sm100W4A16GroupedGemmKernel


W4A16GemmTactic = Tuple[Tuple[int, int, int], Tuple[int, int], bool]
W4A16MoeTactic = Tuple[W4A16GemmTactic, W4A16GemmTactic]

# Fixed correctness fallback used when no tuned tactic is available. Runtime
# performance selection belongs to CuteDslFusedMoEW4A16Runner.
DEFAULT_W4A16_MOE_TACTIC: W4A16MoeTactic = (
    ((256, 128, 256), (2, 1), True),
    ((256, 128, 256), (2, 1), True),
)

# PRQ2 W2A16 supports one-CTA M128 tiles only.
DEFAULT_PRQ2_W2A16_MOE_TACTIC: W4A16MoeTactic = (
    ((128, 8, 256), (1, 1), True),
    ((128, 8, 256), (1, 1), True),
)


@dataclass
class _W4A16Workspace:
    moe_sort_buffers: Dict[str, torch.Tensor]
    hidden_workspace: torch.Tensor
    intermediate: torch.Tensor


_kernel_cache: Dict[Tuple, object] = {}
_SCHED_CAPTURE_POOL_CHUNK = 256
_SCHED_CAPTURE_POOL_REFILL = 64
_sched_counter_lock = threading.RLock()
_sched_counters_by_stream: Dict[Tuple[int, int], torch.Tensor] = {}
_sched_per_thread = threading.local()
_retired_sched_counters: List[Tuple[torch.Tensor, torch.cuda.Event]] = []


class _CaptureCounterPool:
    """Per-device O(1) pool of pre-zeroed exclusive counter slots for graphs."""

    __slots__ = (
        "active_chunk",
        "next_idx",
        "ready_chunks",
        "pending_chunks",
        "retired_chunks",
        "remaining",
        "pending_slots",
        "init_stream",
        "_raw_stream",
        "refill_lock",
    )

    def __init__(self) -> None:
        self.active_chunk: Optional[torch.Tensor] = None
        self.next_idx: int = 0
        self.ready_chunks: List[torch.Tensor] = []
        self.pending_chunks: List[Tuple[torch.Tensor, torch.cuda.Event]] = []
        # Keep exhausted backing chunks alive for live captured graphs without
        # ever scanning them on future eager or capture acquisitions.
        self.retired_chunks: List[torch.Tensor] = []
        self.remaining: int = 0
        self.pending_slots: int = 0
        self.init_stream: Optional[torch.cuda.ExternalStream] = None
        self._raw_stream: Optional[cuda.CUstream] = None
        self.refill_lock = threading.Lock()


_sched_capture_pools: Dict[int, _CaptureCounterPool] = {}


class _PerThreadSchedCounter:
    """Thread-lifetime owner for a CU_STREAM_PER_THREAD scheduler counter."""

    __slots__ = ("counter", "event", "__weakref__")

    def __init__(self, counter: torch.Tensor, event: torch.cuda.Event) -> None:
        self.counter = counter
        self.event = event


def _reap_retired_sched_counters_locked() -> None:
    if not _retired_sched_counters:
        return
    pending = []
    for counter, event in _retired_sched_counters:
        try:
            done = event.query()
        except RuntimeError:
            done = True
        if not done:
            pending.append((counter, event))
    _retired_sched_counters[:] = pending


def _retire_per_thread_sched_counter(
    counter: torch.Tensor, event: torch.cuda.Event
) -> None:
    if sys.is_finalizing():
        return
    try:
        done = event.query()
    except RuntimeError:
        return
    with _sched_counter_lock:
        _reap_retired_sched_counters_locked()
        if not done:
            _retired_sched_counters.append((counter, event))


def _is_stream_capturing(device: torch.device) -> bool:
    if not torch.cuda.is_available():
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if dev_idx == torch.cuda.current_device():
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(dev_idx):
        return torch.cuda.is_current_stream_capturing()


def _get_or_create_capture_pool(dev_idx: int) -> _CaptureCounterPool:
    with _sched_counter_lock:
        pool = _sched_capture_pools.get(dev_idx)
        if pool is None:
            pool = _CaptureCounterPool()
            _sched_capture_pools[dev_idx] = pool
        return pool


def _promote_pending_chunks_locked(pool: _CaptureCounterPool) -> None:
    """Publish asynchronously zeroed chunks once their refill event completes."""
    if not pool.pending_chunks:
        return
    still_pending: List[Tuple[torch.Tensor, torch.cuda.Event]] = []
    for chunk, event in pool.pending_chunks:
        try:
            done = event.query()
        except RuntimeError:
            done = False
        if done:
            pool.ready_chunks.append(chunk)
            pool.remaining += chunk.size(0)
            pool.pending_slots -= chunk.size(0)
        else:
            still_pending.append((chunk, event))
    pool.pending_chunks = still_pending


def _ensure_capture_pool(device: torch.device, dev_idx: int) -> None:
    """Keep pre-zeroed exclusive counter slots ready outside graph capture."""
    pool = _get_or_create_capture_pool(dev_idx)
    with _sched_counter_lock:
        _promote_pending_chunks_locked(pool)
        if pool.remaining + pool.pending_slots >= _SCHED_CAPTURE_POOL_REFILL:
            return
    with pool.refill_lock:
        with _sched_counter_lock:
            _promote_pending_chunks_locked(pool)
            if pool.remaining + pool.pending_slots >= _SCHED_CAPTURE_POOL_REFILL:
                return
        # Zero asynchronously on a private non-blocking CUstream outside
        # PyTorch's shared stream pool and gate publication on a completion
        # event so eager callers never stall waiting for refill.
        with torch.cuda.device(device):
            if pool.init_stream is None:
                torch.cuda.current_stream(device)
                err, raw_stream = cuda.cuStreamCreate(
                    cuda.CUstream_flags.CU_STREAM_NON_BLOCKING.value
                )
                if err != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(
                        f"cuStreamCreate failed for scheduler counter pool: {err}"
                    )
                pool._raw_stream = raw_stream
                pool.init_stream = torch.cuda.ExternalStream(
                    int(raw_stream), device=device
                )
            with torch.cuda.stream(pool.init_stream):
                chunk = torch.zeros(
                    (_SCHED_CAPTURE_POOL_CHUNK, 2), dtype=torch.int32, device=device
                )
                ready_event = torch.cuda.Event()
                ready_event.record(pool.init_stream)
        with _sched_counter_lock:
            pool.pending_chunks.append((chunk, ready_event))
            pool.pending_slots += chunk.size(0)
            _promote_pending_chunks_locked(pool)


def _pop_capture_counter(device: torch.device, dev_idx: int) -> torch.Tensor:
    """Claim one exclusive pre-zeroed counter slot for a captured graph launch."""
    with _sched_counter_lock:
        pool = _sched_capture_pools.get(dev_idx)
        if pool is not None and pool.remaining > 0:
            if pool.active_chunk is None or pool.next_idx >= pool.active_chunk.size(0):
                if pool.active_chunk is not None:
                    pool.retired_chunks.append(pool.active_chunk)
                pool.active_chunk = pool.ready_chunks.pop()
                pool.next_idx = 0
            slot = pool.active_chunk[pool.next_idx]
            pool.next_idx += 1
            pool.remaining -= 1
            return slot
    # Fallback when capture occurs before any pre-zeroed refill has completed.
    return torch.zeros((2,), dtype=torch.int32, device=device)


def _acquire_sched_counter(
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.cuda.Event]]:
    """Return a zero-initialized 2-int32 self-resetting scheduler counter and
    optional per-thread completion event.

    During CUDA Graph capture, claim an exclusive pre-zeroed slot whose initial
    zero-fill has already completed on device (falling back to capture-local
    allocation if none is ready), avoiding per-replay memset/fill nodes while
    preventing aliasing across graphs and eager streams. Outside capture, keep
    one self-resetting counter per CUDA stream so first-use zero-initialization
    is ordered on the owning stream and concurrent streams never share state;
    for CU_STREAM_PER_THREAD (0x2), key by thread lifetime via threading.local
    and keep exited threads' counters alive until their recorded GPU work ends.
    """
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if _is_stream_capturing(device):
        return _pop_capture_counter(device, dev_idx), None
    if _retired_sched_counters:
        with _sched_counter_lock:
            _reap_retired_sched_counters_locked()
    current_stream = torch.cuda.current_stream(device)
    stream_id = current_stream.cuda_stream
    if stream_id == 2:
        # CU_STREAM_PER_THREAD (0x2) resolves to a distinct stream per thread;
        # bind counter ownership to thread lifetime so recycled get_ident()
        # values cannot alias an exited thread's in-flight GPU work.
        by_dev: Optional[Dict[int, _PerThreadSchedCounter]] = getattr(
            _sched_per_thread, "counters", None
        )
        if by_dev is None:
            by_dev = {}
            _sched_per_thread.counters = by_dev
        entry = by_dev.get(dev_idx)
        if entry is None:
            counter = torch.zeros((2,), dtype=torch.int32, device=device)
            event = torch.cuda.Event()
            event.record(current_stream)
            entry = _PerThreadSchedCounter(counter, event)
            finalizer = weakref.finalize(
                entry, _retire_per_thread_sched_counter, counter, event
            )
            finalizer.atexit = False
            by_dev[dev_idx] = entry
        _ensure_capture_pool(device, dev_idx)
        return entry.counter, entry.event
    key = (dev_idx, stream_id)
    counter = _sched_counters_by_stream.get(key)
    if counter is None:
        with _sched_counter_lock:
            counter = _sched_counters_by_stream.get(key)
            if counter is None:
                counter = torch.zeros((2,), dtype=torch.int32, device=device)
                _sched_counters_by_stream[key] = counter
    _ensure_capture_pool(device, dev_idx)
    return counter, None


def _uses_dynamic_scheduler(
    m: int,
    n: int,
    activation_type: Optional[ActivationType],
    tactic: W4A16GemmTactic,
    max_active_clusters: int,
) -> bool:
    """Select exact-bound dynamic counter scheduling for multi-wave GEMM1."""
    if activation_type is None:
        return False
    (mma_tiler_m, route_tile, _), cluster_shape_mn, _ = tactic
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
        hidden_workspace=torch.empty(
            (route_slots, x.size(1)), dtype=torch.bfloat16, device=x.device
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
    prq2_weights: bool = False,
    prq1_weights: bool = False,
    prq1_codebook: str = "dual32",
    scale_group: int = 128,
    prq3_weights: bool = False,
):
    mma_tiler_m, route_tile, mma_tiler_k = mma_tiler_mnk
    use_2cta_instrs = mma_tiler_m == 256
    cta_tile_m = mma_tiler_m // (2 if use_2cta_instrs else 1)
    m_cluster_aligned = m > 0 and m % (cta_tile_m * cluster_shape_mn[0]) == 0
    transform_fragment_size = 128
    cache_key = (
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
        prq2_weights,
        prq1_weights,
        prq1_codebook,
        scale_group,
        prq3_weights,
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
            prq2_weights=prq2_weights,
            prq1_weights=prq1_weights,
            prq1_codebook=prq1_codebook,
            scale_group=scale_group,
            prq3_weights=prq3_weights,
        )
        compiled = cute.compile(
            kernel.wrapper,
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
            max_active_clusters=max_active_clusters,
            stream=stream,
            options=(
                "--ptxas-options='-maxrregcount=96'"
                if kernel.threads_per_cta > 512
                else ""
            ),
        )
        _kernel_cache[cache_key] = compiled
    return compiled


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
    prq2_weights: bool = False,
    prq1_weights: bool = False,
    prq1_codebook: str = "dual32",
    scale_group: int = 128,
    prq3_weights: bool = False,
) -> None:
    from flashinfer.fused_moe.prepare import _cute_dsl_gated_weight_group_size

    gated_weight_group_size = _cute_dsl_gated_weight_group_size(weight.device, swap_ab)
    m = int(weight.size(1))
    # PRQ2 stores one int32 seed pair per 16 weights, PRQ1 one uint16 seed per
    # 16 weights, PRQ3 three int32 words per 32 weights; NVFP4 packs 2 per byte.
    if prq3_weights:
        k = int(weight.size(2)) * 32 // 3
    else:
        k = int(weight.size(2)) * (16 if prq2_weights or prq1_weights else 2)
    n = int(output.size(0)) if gather_input else int(activations.size(0))
    stream = current_cuda_stream()
    mma_tiler_mnk, cluster_shape_mn, raster_along_m = tactic
    max_active_clusters = get_max_active_clusters(
        cluster_shape_mn[0] * cluster_shape_mn[1]
    )
    use_dynamic_scheduler = _uses_dynamic_scheduler(
        m=m,
        n=n,
        activation_type=activation_type,
        tactic=tactic,
        max_active_clusters=max_active_clusters,
    )
    if use_dynamic_scheduler and sched_counter is None:
        sched_counter, sched_counter_event = _acquire_sched_counter(weight.device)
    weight_ptr = make_ptr(
        cutlass.Float4E2M1FN,
        weight.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=32,
    )
    weight_sf_ptr = make_ptr(
        cutlass.Float8E4M3FN,
        weight_sf.data_ptr(),
        cute.AddressSpace.gmem,
        # PRQ G32/G16 scales: natural element alignment (no bulk copy).
        assumed_align=16 if scale_group == 128 else 128 // scale_group,
    )
    activation_ptr = make_ptr(
        cutlass.BFloat16,
        activations.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    tile_idx_to_expert_idx_ptr = make_ptr(
        cutlass.Int32,
        tile_idx_to_expert_idx.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    tile_idx_to_mn_limit_ptr = make_ptr(
        cutlass.Int32,
        tile_idx_to_mn_limit.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    num_non_exiting_tiles_ptr = make_ptr(
        cutlass.Int32,
        num_non_exiting_tiles.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    alpha_ptr = make_ptr(
        cutlass.Float32,
        alpha.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    output_ptr = make_ptr(
        cutlass.BFloat16,
        output.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=32,
    )
    permuted_idx_to_expanded_idx_ptr = (
        make_ptr(
            cutlass.Int32,
            permuted_idx_to_expanded_idx.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        if permuted_idx_to_expanded_idx is not None
        else None
    )
    token_final_scales_ptr = (
        make_ptr(
            cutlass.Float32,
            token_final_scales.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        if token_final_scales is not None
        else None
    )
    sched_counter_ptr = (
        make_ptr(
            cutlass.Int32,
            sched_counter.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        if use_dynamic_scheduler and sched_counter is not None
        else None
    )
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
        stream,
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
        prq2_weights,
        prq1_weights,
        prq1_codebook,
        scale_group,
        prq3_weights,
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
        stream=stream,
    )
    if sched_counter_event is not None:
        sched_counter_event.record(torch.cuda.current_stream(weight.device))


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
    prq2_weights: bool = False,
    prq1_weights: bool = False,
    prq1_codebook: str = "dual32",
    prq3_weights: bool = False,
    nrv2_weights: Optional[bool] = None,
    nrv1_weights: Optional[bool] = None,
    nrv1_codebook: Optional[str] = None,
) -> torch.Tensor:
    """Run BF16 activations against online-decoded NVFP4 expert weights.

    ``prq2_weights=True``: the weights are PRQ2 uint8 seed bytes [E, N, K/4]
    (one 16-bit seed per 8 weights) and signed E4M3 scales [E, N, K/G], G in
    (128, 32, 16)
    (the same tensors as ``prq2_w2a4``); requires swap_ab and one-CTA M128
    tactics.
    ``prq1_weights=True``: PRQ1 uint8 seed bytes [E, N, K/8] (one 16-bit seed
    per 16 weights) and the same signed scales (the same tensors as
    ``prq1_w1a4``); same requirements. ``prq1_codebook`` selects the seed
    expansion (see ``cute_dsl_fused_moe``).
    ``prq3_weights=True``: PRQ3 uint8 seed bytes [E, N, 3K/8] (two 12-bit seeds
    per 24-bit container, four weights each) and the same signed scales (the
    same tensors as ``prq3_w3a4``); same requirements.
    The old keywords ``nrv2_weights``, ``nrv1_weights`` and ``nrv1_codebook``
    are deprecated aliases.
    """
    prq2_weights = take_deprecated_kwarg(
        "nrv2_weights", nrv2_weights, "prq2_weights", prq2_weights, False
    )
    prq1_weights = take_deprecated_kwarg(
        "nrv1_weights", nrv1_weights, "prq1_weights", prq1_weights, False
    )
    prq1_codebook = take_deprecated_kwarg(
        "nrv1_codebook", nrv1_codebook, "prq1_codebook", prq1_codebook, "dual32"
    )
    if prq1_codebook not in ("lcg64", "dual32"):
        raise ValueError(f"Unsupported PRQ1 codebook {prq1_codebook!r}")
    if not prq1_weights:
        prq1_codebook = "dual32"  # neutral value for the other formats
    if prq2_weights + prq1_weights + prq3_weights > 1:
        raise ValueError("prq2_weights, prq1_weights and prq3_weights are exclusive")
    seeds = prq2_weights or prq1_weights or prq3_weights
    if seeds and not swap_ab:
        raise ValueError("PRQ W2A16/W1A16/W3A16 requires swap_ab=True")
    fmt = "prq1" if prq1_weights else "prq3" if prq3_weights else "prq2"
    if seeds:
        w1_weight = prq_seed_words(w1_weight, fmt, "w1_weight")
        w2_weight = prq_seed_words(w2_weight, fmt, "w2_weight")
        arch = get_compute_capability(x.device)
        if arch not in ((10, 0), (10, 3)):
            raise ValueError(
                f"PRQ weights require SM100 or SM103, got SM{arch[0]}{arch[1]}"
            )
        scale_groups = []
        seed_ks = []
        for w, sf in ((w1_weight, w1_weight_sf), (w2_weight, w2_weight_sf)):
            seed_ks.append(prq_reduction_size(fmt, w.shape[2] * w.element_size()))
            if seed_ks[-1] % 128 or w.device != x.device:
                raise ValueError(
                    "PRQ seeds must cover a multiple of 128 weights per row and "
                    "be on the activation device"
                )
            # Signed E4M3 scales [E, N, K/G], G = 128, 32 or 16.
            scale_groups.append(prq_scale_group(sf, w, seed_ks[-1]))
            # The kernel builds a TMA descriptor on the scale pointer (and the
            # G128 tile scale block is one cp.async.bulk): 16-byte aligned.
            if sf.data_ptr() % 16:
                raise ValueError("PRQ scales must start at a 16-byte aligned address")
            if w.shape[0] != num_local_experts:
                raise ValueError("PRQ seeds must have num_local_experts experts")
        if seed_ks[0] != x.size(1):
            raise ValueError("PRQ FC1 seeds must cover the activation K")
    top_k = int(token_selected_experts.size(1))
    intermediate_size = seed_ks[1] if seeds else int(w2_weight.size(2)) * 2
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
        tactic = DEFAULT_PRQ2_W2A16_MOE_TACTIC if seeds else DEFAULT_W4A16_MOE_TACTIC
    gemm1_tactic, gemm2_tactic = tactic
    if (prq1_weights or prq3_weights) and min(
        gemm1_tactic[0][2], gemm2_tactic[0][2]
    ) < 128:
        # A PRQ1 (8 bytes) or PRQ3 (24 bytes) seed row of a K64 tile is not a
        # multiple of the 16-byte chunk.
        raise ValueError("PRQ1/PRQ3 A16 needs K tiles of at least 128")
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
    )
    gemm1_cluster_shape = gemm1_tactic[1]
    gemm1_sched_counter, gemm1_sched_event = (
        _acquire_sched_counter(x.device)
        if _uses_dynamic_scheduler(
            m=int(w1_weight.size(1)),
            n=int(workspace.intermediate.size(0)),
            activation_type=activation_type,
            tactic=gemm1_tactic,
            max_active_clusters=get_max_active_clusters(
                gemm1_cluster_shape[0] * gemm1_cluster_shape[1]
            ),
        )
        else (None, None)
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
        prq2_weights=prq2_weights,
        prq1_weights=prq1_weights,
        prq1_codebook=prq1_codebook,
        scale_group=scale_groups[0] if seeds else 128,
        prq3_weights=prq3_weights,
    )
    gemm2_output = moe_output if use_fused_finalize else hidden_workspace
    if use_fused_finalize:
        moe_output_memset_inplace(moe_output)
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
        prq2_weights=prq2_weights,
        prq1_weights=prq1_weights,
        prq1_codebook=prq1_codebook,
        scale_group=scale_groups[1] if seeds else 128,
        prq3_weights=prq3_weights,
    )
    if not use_fused_finalize:
        moe_unpermute(
            permuted_input=gemm2_output,
            output=moe_output,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            topk_scales=token_final_scales,
            num_tokens=int(x.size(0)),
            top_k=top_k,
            enable_pdl=enable_pdl,
            expected_active_slots=max(
                1, (top_k * num_local_experts) // max(num_experts, 1)
            ),
        )
    return moe_output


__all__ = ["launch_w4a16_moe"]
