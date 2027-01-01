"""Production construction API for SM120 Split-MegaMoE.

This module intentionally does not import :mod:`mega_runner`.  Frameworks own
input conversion, symmetric-buffer allocation, Green Context streams and graph
capture; this API owns deterministic heuristic selection, CuTe kernel
construction and the opaque workspace contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from functools import lru_cache, cached_property
import json
from typing import Any, Dict, Literal, Optional, Tuple

from .heuristic import (
    _rank_local_combine_tuning_min_tokens,
    MegaMoEHeuristicInput,
    MegaMoEHeuristicOverrides,
    MegaMoEKernelConfig,
    select_mainloop_opt,
    RESET_BARRIER_ELISION_MAX_K1_CTAS,
    RESET_BARRIER_ELISION_SPLIT_MAX_K1_CTAS,
    FUSED_SINGLE_KERNEL_CO_RESERVE_SMS,
    RESET_BARRIER_ELISION_SPLIT_MAX_TOKENS,
    select_megamoe_config,
    select_config_and_dispatch,
)
from .jit_config import Sm120JitConfig


# Bump for every generated-kernel code path or opaque workspace change. This
# Revision 23 adds the 320-row DP4 decode specialization. The bucket is part
# of the problem record, while the ABI bump also invalidates any standalone
# 320-row artifacts compiled with the former N64 heuristic. Revision 25
# narrows rank-local synchronization and removes tail-off graph reset nodes.
# Revision 26 adds the opt-in dispatch rank-cache workspace and code path.
# Revision 31 adds rank-local combine on top of the rank-cache workspace.
# Revision 32 uses the public 128-byte online TMA descriptor stride.
# Revision 33 moves the N64 SFB half selection out of the QMMA hot loop by
# loading the selected N64 scale tile into the packed compact fragment.
# Revision 34 orders the raw compact-fragment load after its TMA/mbarrier
# producer so cached v34 CUBINs cannot retain the weaker load semantics.
# Revision 36 integrates the upstream active-dispatch-warp transport contract.
# ABI38: whole-warp LC specialization and workload-based midrange tuning.
# ABI40: optional FC1 utility postprocessing, its shared handoff budget,
# scheduler participation and bounded default selection. The utility flag is
# included in the immutable kernel configuration and therefore the cache key.
# ABI41: explicit joint FC1/FC2 weight TMA cache policy, including tail drain.
# ABI42: widen FC2 workspace row indices after direct-stage mapping.
# ABI44: push dispatch (same-NUMA input shadows, MegaMoEKernelConfig.push_dispatch)
# and one fence per published K1 ready tile.
# ABI45: t=0 FC1 weight prefetch with static K1 ready-queue positions
# (MegaMoEKernelConfig.k1_t0_prefetch).
# ABI46: proxy fence before every K2 consumer A/B stage release.
# ABI48: expert-grouped K1 publish (mainloop_opt bit 64) for any K1 tile, on
# by default for p2p_direct EP4 decode; K1 reset-barrier elision under the
# K2 finalizer (token_comm.reset_barrier_elided).
# ABI49: p2p_split chunked cross-NUMA dispatch (record-first commit, per-chunk
# commits waited in the K1 pull; XnumaLayout.chunks).
# ABI50: rank-local combine at EP > top-k (owner partial at the token's first
# top-k slot routed to that owner), p2p_split K2-side RLC return queue and
# forwarder-side owner combine (XnumaLayout.rlc / ocomb).
# ABI51: p2p_split flagged records (XnumaLayout.rflags: record put without
# commit, epoch-tagged 8 B words polled by K1 CTA 0 and the pull).
# ABI52: flagged records on the span dispatch too (span put carries the
# dispatch commit, compact offs | lists record without one).
# ABI53: decode K2 staged 16-byte stores (mainloop_opt bit 32 for N in 16/32/64)
# and p2p_split EP8 decode mainloop_opt defaults (bit 64 T64, bit 96 T128-256).
# ABI54: decode K1 A-stage deepening (mainloop_opt bit 16 on N16/32/64),
# w12_n16 xnuma epilogue support, and p2p_split T<=16 160-CTA reset-barrier elision.
# ABI56: fused single-kernel decode (B3, split_role="fused") for p2p_split T<=16
# and pure-ratio L2 prefetch scaling.
# ABI59: EP8/EP4 large-T prefill optimizations + VRAM P0/P1 & opt-in direct RDMA return.
# ABI60: weight_cache_policy on weight-scale TMA loads.
# ABI61: B3 fused_tile_n32, coalesced K2 progress fence, 128-bit K1 landed-chunk mask,
# and xnuma streaming return / sender->B3 PDL.
# ABI62: 2D (source_j, expert_e) parallel cross-NUMA record unpack.
KERNEL_CACHE_ABI = 62


@dataclass(frozen=True)
class MegaMoEProblemSpec:
    """Static problem dimensions consumed by one EP-rank kernel instance.

    ``intermediate`` is the gate+up width stored by this rank.  For TP it is
    the already-sharded local width, matching the local weight tensors.
    """

    tokens_per_rank: int
    num_topk: int
    num_total_experts: int
    hidden: int
    intermediate: int
    expert_parallel_size: int
    expert_parallel_rank: int
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    gate_up_clamp: Optional[float] = None

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_total_experts // self.expert_parallel_size

    def validate(self) -> None:
        positive = {
            "tokens_per_rank": self.tokens_per_rank,
            "num_topk": self.num_topk,
            "num_total_experts": self.num_total_experts,
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "expert_parallel_size": self.expert_parallel_size,
            "data_parallel_size": self.data_parallel_size,
            "tensor_parallel_size": self.tensor_parallel_size,
        }
        invalid = {name: value for name, value in positive.items() if value <= 0}
        if invalid:
            raise ValueError(f"problem dimensions must be positive: {invalid}")
        if self.num_total_experts % self.expert_parallel_size:
            raise ValueError(
                "num_total_experts must be divisible by expert_parallel_size"
            )
        if not 0 <= self.expert_parallel_rank < self.expert_parallel_size:
            raise ValueError("expert_parallel_rank is outside the EP group")
        if self.num_topk > self.num_total_experts:
            raise ValueError("num_topk cannot exceed num_total_experts")
        if self.hidden % 32 or self.intermediate % 64:
            raise ValueError(
                "SM120 MXFP4 x MXFP8 requires hidden % 32 == 0 and "
                "intermediate % 64 == 0"
            )
        if self.gate_up_clamp is not None and self.gate_up_clamp < 0:
            raise ValueError("gate_up_clamp must be non-negative")


@dataclass(frozen=True)
class SplitKernelBuildOptions:
    """Production host-side options shared by K1 and K2 construction."""

    cluster_shape_mnk: Tuple[int, int, int] = (1, 1, 1)
    force_static_sched: bool = True
    clc_bundle_size: Optional[int] = None
    num_sched_stages: Optional[int] = None
    load_balance_mode: Literal["static", "atomic_counter"] = "static"
    group_hint: Optional[int] = None
    non_ubulk_fc2_store: bool = True
    in_kernel_fc2_reduce: bool = False
    flag_batch: int = 4
    epi_flag_batch: Optional[Tuple[int, int]] = (1, 1)
    concurrent_k1_k2: bool = True
    k1_active_clusters: Optional[int] = None
    k2_active_clusters: Optional[int] = None
    ep_numa_split: bool = False

    def validate(self) -> None:
        cm, cn, ck = self.cluster_shape_mnk
        if (cm, cn, ck) != (1, 1, 1):
            raise NotImplementedError(
                "the production split API currently supports cluster 1x1x1"
            )
        if not self.force_static_sched:
            raise NotImplementedError("dynamic CLC is not a production path")
        if self.flag_batch <= 0:
            raise ValueError("flag_batch must be positive")
        for name, value in (
            ("k1_active_clusters", self.k1_active_clusters),
            ("k2_active_clusters", self.k2_active_clusters),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class MegaMoECompileSpec:
    """Complete immutable specialization record for one compiled kernel set."""

    problem: MegaMoEProblemSpec
    kernel: MegaMoEKernelConfig
    jit: Sm120JitConfig = Sm120JitConfig()
    build: SplitKernelBuildOptions = SplitKernelBuildOptions()

    def __post_init__(self) -> None:
        self.problem.validate()
        self.build.validate()
        if self.kernel.total_sms <= 0:
            raise ValueError("kernel SM partition must be non-empty")

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "cache_abi": KERNEL_CACHE_ABI,
            "architecture": "sm_120a",
            "weight_dtype": "mxfp4_e2m1_block32_e8m0",
            "activation_dtype": "mxfp8_e4m3_block32_e8m0",
            "weight_layout": "packed_k_major_x2",
            "problem": asdict(self.problem),
            "kernel": asdict(self.kernel),
            "jit": self.jit.canonical_dict(),
            "build": asdict(self.build),
        }

    @cached_property
    def cache_key(self) -> str:
        payload = json.dumps(
            self.canonical_dict(),
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return (
            f"sm120-mxfp4mxfp8-split-v{KERNEL_CACHE_ABI}-"
            f"{sha256(payload).hexdigest()}"
        )


@dataclass(frozen=True)
class SplitKernelBundle:
    """Constructed K1/K2 (or fused single-kernel) objects and workspace contract."""

    k1: Any
    k2: Optional[Any]
    k2_drain: Optional[Any]
    k2_finalizer: Optional[Any]
    local_workspace_bytes: int
    shared_workspace_bytes: int
    cache_key: str
    fused_launch_ctas: Optional[int] = None


_ONE_DISPATCH_WARP_ROWS_PER_EXPERT_MAX = 192.0


def _select_dispatch_warp_count(
    problem: MegaMoEProblemSpec,
    kernel: MegaMoEKernelConfig,
) -> int:
    """Select the K1 ingest width for the compiled kernel.

    Short waves use one warp. The bounded local-combine retune also uses one
    warp at large sizes; other shapes keep the historical four-warp ingest.
    """

    if (
        kernel.kernel_comm_backend != "p2p_direct"
        or kernel.token_back_mode != "epi_warps"
    ):
        return 4
    # Wide activation rows benefit from fewer dispatch participants even
    # before the local-combine crossover. Preserve explicit JIT overrides.
    if (
        not kernel.rank_local_combine
        and kernel.total_sms == 110
        and problem.expert_parallel_size == 4
        and problem.tensor_parallel_size == 1
        and problem.hidden >= 6144
        and 192.0 < kernel.expected_rows_per_expert <= 256.0
    ):
        return 1
    tuning_min_tokens = _rank_local_combine_tuning_min_tokens(
        problem.hidden, problem.intermediate, problem.num_topk,
        problem.num_total_experts,
    )
    if (
        kernel.rank_local_combine
        and kernel.total_sms == 110
        and problem.expert_parallel_size == 4
        and problem.tensor_parallel_size == 1
        and tuning_min_tokens is not None
        and tuning_min_tokens <= problem.tokens_per_rank <= 24576
    ):
        return 1
    return (
        1
        if kernel.expected_rows_per_expert
        <= _ONE_DISPATCH_WARP_ROWS_PER_EXPERT_MAX
        else 4
    )


def _resolve_jit_config(
    problem: MegaMoEProblemSpec,
    kernel: MegaMoEKernelConfig,
    jit: Sm120JitConfig,
    ep_numa_split: bool = False,
) -> Sm120JitConfig:
    if jit.mainloop_opt is None:
        jit = replace(jit, mainloop_opt=select_mainloop_opt(
            problem.expert_parallel_size, kernel, ep_numa_split,
            tokens_per_rank=problem.tokens_per_rank))
    if jit.dispatch_warp_count is not None:
        return jit
    if kernel.k1_ctas_per_sm == 2:
        # Two resident K1 CTAs only fit half-SM shared memory with one
        # dispatch warp.
        return replace(jit, dispatch_warp_count=1)
    return replace(
        jit,
        dispatch_warp_count=_select_dispatch_warp_count(problem, kernel),
    )


@lru_cache(maxsize=256)
def select_compile_spec(
    *,
    problem: MegaMoEProblemSpec,
    ep_same_numa_peer_count: int,
    ep_cross_numa_peer_count: int,
    num_sms: int,
    sm_min_partition: int,
    sm_partition_alignment: int,
    overrides: Optional[MegaMoEHeuristicOverrides] = None,
    jit: Optional[Sm120JitConfig] = None,
    build: Optional[SplitKernelBuildOptions] = None,
    use_tuned_defaults: bool = True,
    ep_numa_split: bool = False,
    ep_split_domain_size: int = 4,
) -> MegaMoECompileSpec:
    """Resolve the production heuristic into a cacheable compile spec.

    ``ep_numa_split`` selects the p2p_split view of a NUMA-split EP world:
    callers fold the cross-NUMA peers into ``ep_same_numa_peer_count`` and
    pass the real P2P-domain size (4: a NUMA node of a 2 x 4 host) in
    ``ep_split_domain_size``. Unfolded cross-NUMA peers require an explicit
    ``overrides.comm_backend`` (the GIN-ring transport is opt-in only).
    """

    problem.validate()
    heuristic_input = MegaMoEHeuristicInput(
        tokens_per_rank=problem.tokens_per_rank,
        hidden=problem.hidden,
        intermediate=problem.intermediate,
        num_topk=problem.num_topk,
        num_total_experts=problem.num_total_experts,
        data_parallel_size=problem.data_parallel_size,
        tensor_parallel_size=problem.tensor_parallel_size,
        expert_parallel_size=problem.expert_parallel_size,
        ep_same_numa_peer_count=ep_same_numa_peer_count,
        ep_cross_numa_peer_count=ep_cross_numa_peer_count,
        num_sms=num_sms,
        sm_min_partition=sm_min_partition,
        sm_partition_alignment=sm_partition_alignment,
        ep_numa_split=ep_numa_split,
        ep_split_domain_size=ep_split_domain_size,
    )
    kernel, dispatch = select_config_and_dispatch(heuristic_input, overrides,
        use_tuned_defaults=use_tuned_defaults)
    jit_config = jit or Sm120JitConfig()
    if kernel.k1_ctas_per_sm == 2 and dispatch is not None:
        dispatch = 1  # dual K1 residency needs one dispatch warp
    if dispatch is not None and jit_config.dispatch_warp_count is None:
        jit_config = replace(jit_config, dispatch_warp_count=dispatch)
    jit_config = _resolve_jit_config(problem, kernel, jit_config, ep_numa_split)
    # Automatic hints require the measured default code generation; explicit
    # weight and activation overrides are independently honored.
    reference_jit = _resolve_jit_config(
        problem, kernel, Sm120JitConfig(dispatch_warp_count=dispatch), ep_numa_split)
    if jit_config != reference_jit:
        updates = {name: "default" for name in
                   ("weight_eviction_policy", "activation_eviction_policy")
                   if overrides is None or getattr(overrides, name) is None}
        kernel = replace(kernel, **updates)
    return MegaMoECompileSpec(
        problem=problem,
        kernel=kernel,
        jit=jit_config,
        build=build or SplitKernelBuildOptions(),
    )


def build_split_kernels(spec: MegaMoECompileSpec) -> SplitKernelBundle:
    """Construct K1/K2/K2-tail objects without benchmark-runner dependencies."""

    if spec.jit.dispatch_warp_count is None or spec.jit.mainloop_opt is None:
        spec = replace(
            spec,
            jit=_resolve_jit_config(spec.problem, spec.kernel, spec.jit),
        )

    import cutlass

    from common.megamoe_constants import SfPaddingBlock
    from .kernel_dispatch_fc1 import build_sm120_dispatch_fc1_kernel
    from .kernel_fc2_combine import Sm120Fc2CombineKernel
    from .kernel_fc2_combine_n16_dual import (
        Sm120Fc2CombineN16DualGroupKernel,
    )
    from .kernel_k2_finalizer import Sm120K2TailFinalizerKernel
    from .megamoe_kernel import ready_queue_done_sentinels
    from .sm120_mma import CTA_TOKEN_TILE

    problem = spec.problem
    config = spec.kernel
    options = spec.build

    if config.fused_single_kernel:
        from .megamoe_kernel import Sm120MegaMoEMxfp8SwapABKernel

        fused_tile_n = int(config.fused_tile_n)
        fused_stages = 5 if fused_tile_n <= 32 else 3
        fused_ctas_per_sm = 1
        fused_dw = 4
        fused_launch_ctas = (
            config.total_sms * fused_ctas_per_sm
            - FUSED_SINGLE_KERNEL_CO_RESERVE_SMS
        )
        fused_group_hint = options.group_hint or fused_launch_ctas
        token_padding_block = min(CTA_TOKEN_TILE, fused_tile_n)
        fused_jit = replace(
            spec.jit,
            fc2_ready_bundle_k_tiles=36,
            dispatch_warp_count=fused_dw,
        )
        k_fused = Sm120MegaMoEMxfp8SwapABKernel(
            mma_tiler_mnk=(64, fused_tile_n, 128),
            cluster_shape_mnk=options.cluster_shape_mnk,
            use_2cta_instrs=False,
            group_hint=fused_group_hint,
            token_padding_block=token_padding_block,
            sf_padding_block=SfPaddingBlock,
            load_balance_mode="atomic_counter",
            static_expert_shape=(
                problem.num_experts_per_rank,
                problem.intermediate,
                problem.hidden,
            ),
            force_static_sched=options.force_static_sched,
            clc_bundle_size=options.clc_bundle_size,
            num_sched_stages=options.num_sched_stages,
            num_ab_stages_override=fused_stages,
            world_size=problem.expert_parallel_size,
            local_rank=problem.expert_parallel_rank,
            num_topk=problem.num_topk,
            max_tokens_per_rank=problem.tokens_per_rank,
            hidden=problem.hidden,
            comm_backend=config.kernel_comm_backend,
            ibgda_dispatch_chunk_tokens=config.dispatch_chunk_tokens,
            fc2_output_dtype=cutlass.BFloat16,
            non_ubulk_fc2_store=options.non_ubulk_fc2_store,
            in_kernel_fc2_reduce=options.in_kernel_fc2_reduce,
            token_back_mode="epi_warps",
            apply_topk_in_fc1=False,
            gate_up_clamp=problem.gate_up_clamp,
            epi_flag_batch=options.epi_flag_batch,
            flag_batch=options.flag_batch,
            dispatch_pull_mode="token_strided",
            dispatch_warps_per_tile=config.dispatch_warps_per_tile,
            dispatch_compute_overlap=config.dispatch_compute_overlap,
            dispatch_rank_cache=False,
            dispatch_rank_cache_debug=False,
            rank_local_combine=False,
            fc1_ready_tile_tokens=fused_tile_n,
            fc1_producer_tile_tokens=fused_tile_n,
            k2_token_tile_tokens=fused_tile_n,
            split_role="fused",
            k1_ready_queue_workspace=True,
            k2_ready_queue=False,
            k2_ready_queue_bundle=1,
            k2_tail_reclaim=False,
            skip_global_tail=False,
            dispatch_warp_count=fused_dw,
            jit_config=fused_jit,
            green_trace_role=0,
            ready_queue_done_sentinels=ready_queue_done_sentinels(config.total_sms),
        )
        k_fused.fc1_utility_postprocess = True
        k_fused.fused_single_barrier_tail = True
        k_fused.k1_t0_prefetch = config.k1_t0_prefetch if config.k1_t0_prefetch > 0 else 64
        k_fused.fused_active_t0_pf = False
        k_fused.fused_interleaved_fc2 = False
        k_fused.token_comm.fused_interleaved_fc2 = False
        k_fused.token_comm.k2_done_sentinels = ready_queue_done_sentinels(config.total_sms)
        k_fused.token_comm.k1_static_order = k_fused.k1_t0_prefetch > 0
        k_fused.weight_eviction_policy = (
            config.weight_eviction_policy
            if config.weight_eviction_policy != "default"
            else "evict_first"
        )
        k_fused.activation_eviction_policy = (
            config.activation_eviction_policy
            if config.activation_eviction_policy != "default"
            else "evict_last"
        )
        k_fused.weight_prefetch_ahead = config.weight_prefetch_ahead
        k_fused.token_comm.call_end_barrier = True
        local_bytes, shared_bytes = k_fused.get_workspace_sizes()
        return SplitKernelBundle(
            k1=k_fused,
            k2=None,
            k2_drain=None,
            k2_finalizer=None,
            local_workspace_bytes=local_bytes,
            shared_workspace_bytes=shared_bytes,
            cache_key=spec.cache_key,
            fused_launch_ctas=fused_launch_ctas,
        )
    cluster_size = options.cluster_shape_mnk[0] * options.cluster_shape_mnk[1]
    k1_clusters = options.k1_active_clusters or config.k1_sms // cluster_size
    k2_clusters = options.k2_active_clusters or config.k2_sms // cluster_size
    k2_ctas_per_sm = 2 if config.k2_warps == 12 else 1
    k2_launch_clusters = k2_clusters * k2_ctas_per_sm
    k1_group_hint = options.group_hint or k1_clusters
    k2_group_hint = options.group_hint or k2_launch_clusters

    k1_token_n = config.k1_tile[1]
    k2_token_n = config.k2_tile[1]
    ready_token_n = max(k1_token_n, k2_token_n)
    token_padding_block = min(CTA_TOKEN_TILE, k1_token_n)
    if (
        ready_token_n % k1_token_n
        or ready_token_n % k2_token_n
        or k1_token_n % token_padding_block
    ):
        raise ValueError("K1/K2 token tiles do not share a valid ready block")

    common_kwargs = dict(
        cluster_shape_mnk=options.cluster_shape_mnk,
        use_2cta_instrs=False,
        token_padding_block=token_padding_block,
        sf_padding_block=SfPaddingBlock,
        fc1_ready_tile_tokens=k1_token_n,
        fc1_producer_tile_tokens=k1_token_n,
        k2_token_tile_tokens=k2_token_n,
        static_expert_shape=(
            problem.num_experts_per_rank,
            problem.intermediate,
            problem.hidden,
        ),
        force_static_sched=options.force_static_sched,
        clc_bundle_size=options.clc_bundle_size,
        num_sched_stages=options.num_sched_stages,
        world_size=problem.expert_parallel_size,
        local_rank=problem.expert_parallel_rank,
        num_topk=problem.num_topk,
        max_tokens_per_rank=problem.tokens_per_rank,
        hidden=problem.hidden,
        comm_backend=config.kernel_comm_backend,
        ibgda_dispatch_chunk_tokens=config.dispatch_chunk_tokens,
        fc2_output_dtype=cutlass.BFloat16,
        non_ubulk_fc2_store=options.non_ubulk_fc2_store,
        in_kernel_fc2_reduce=options.in_kernel_fc2_reduce,
        token_back_mode=config.token_back_mode,
        apply_topk_in_fc1=False,
        gate_up_clamp=problem.gate_up_clamp,
        flag_batch=options.flag_batch,
        epi_flag_batch=options.epi_flag_batch,
        dispatch_pull_mode=config.dispatch_pull_mode,
        dispatch_warps_per_tile=config.dispatch_warps_per_tile,
        dispatch_compute_overlap=config.dispatch_compute_overlap,
        dispatch_rank_cache=config.dispatch_rank_cache,
        dispatch_rank_cache_debug=config.dispatch_rank_cache_debug,
        rank_local_combine=config.rank_local_combine,
        k1_ready_queue_workspace=config.k1_ready_queue,
        k2_ready_queue=config.k2_ready_queue,
        k2_ready_queue_bundle=config.ready_queue_bundle,
        k2_natural_regs=config.k2_natural_regs,
        k2_min_blocks_per_sm=config.k2_min_blocks_per_sm,
        k1_ready_queue_m_rotation=config.k1_ready_queue_m_rotation,
        dispatch_warp_count=spec.jit.dispatch_warp_count,
        jit_config=spec.jit,
        ready_queue_done_sentinels=ready_queue_done_sentinels(config.total_sms),
    )

    k1 = build_sm120_dispatch_fc1_kernel(
        group_hint=k1_group_hint,
        mma_tiler_mnk=config.k1_tile,
        load_balance_mode=options.load_balance_mode,
        k2_tail_reclaim=config.k2_tail_reclaim,
        green_trace_role=0,
        **common_kwargs,
    )
    # The flag is part of the immutable compile spec/cache key. Only K1
    # consumes the extra descriptor and handoff barriers; K2 stays unchanged.
    k1.fc1_utility_postprocess = config.fc1_utility_postprocess
    if config.k1_ctas_per_sm == 2 and getattr(k1, "k1_dual_n64", False):
        raise ValueError(
            "mainloop_opt bit 4 (K1 dual-N64, 13+ warps) requires k1_ctas_per_sm=1"
        )
    if config.k1_ctas_per_sm == 2:
        # Dual residency: natural register allocation (no warpgroup
        # realloc) so two CTAs fit per SM; callers double the K1 grid.
        k1.occupancy = 2
        k1.use_warpgroup_reg_realloc = False
        if config.k1_stages is None:
            # Two stages where SMEM allows (validated decode default); larger
            # K1 tiles at two CTAs/SM may only fit one.
            k1.num_ab_stages_soft_cap = 2
    if config.k1_stages is not None:
        k1.num_ab_stages_override = config.k1_stages
    # t=0 FC1 weight prefetch: the K1 sched warp prefetches the weight tile of
    # its first queue claim; the dispatch publishes at static queue positions.
    k1.k1_t0_prefetch = config.k1_t0_prefetch
    k1.token_comm.k1_static_order = config.k1_t0_prefetch > 0

    k2_load_balance = (
        "atomic_counter" if config.k2_tail_reclaim
        else options.load_balance_mode
    )
    k2_common = dict(
        group_hint=k2_group_hint,
        mma_tiler_mnk=config.k2_tile,
        num_ab_stages_override=config.k2_stages,
        compact_k2=(config.k2_warps in (8, 12) or config.k2_tile[1] == 256),
        load_balance_mode=k2_load_balance,
        k2_tail_reclaim=config.k2_tail_reclaim,
        skip_global_tail=(
            config.k2_tail_reclaim
            or config.k2_warps == 12
            or config.rank_local_combine
        ),
        producer_sm_count=(
            k1_clusters * cluster_size if options.concurrent_k1_k2 else 0
        ),
        green_trace_role=1,
    )
    k2_kernel_cls = (
        Sm120Fc2CombineN16DualGroupKernel
        if config.k2_warps == 12
        else Sm120Fc2CombineKernel
    )
    k2 = k2_kernel_cls(**k2_common, **common_kwargs)

    k2_drain = None
    k2_finalizer = None
    if config.k2_tail_reclaim:
        tail_common = dict(k2_common)
        tail_common.update(
            load_balance_mode="atomic_counter",
            k2_tail_reclaim=True,
            producer_sm_count=0,
        )
        tail_common.update(group_hint=k2_group_hint, green_trace_role=2)
        # The drain shares the main K2 atomic queue and opaque scheduler
        # storage.  N16 dual-group K2 has a distinct physical warp layout, so
        # its drain must use the same kernel class even though the K1 stream
        # launches only one drain CTA per newly released SM.
        k2_drain = k2_kernel_cls(**tail_common, **common_kwargs)

    if (
        config.k2_tail_reclaim
        or config.k2_warps == 12
        or config.rank_local_combine
    ):
        finalizer_common = dict(k2_common)
        finalizer_common.update(
            group_hint=1,
            load_balance_mode=options.load_balance_mode,
            k2_tail_reclaim=config.k2_tail_reclaim,
            producer_sm_count=0,
            skip_global_tail=False,
            green_trace_role=3,
        )
        k2_finalizer = Sm120K2TailFinalizerKernel(
            **finalizer_common, **common_kwargs
        )

    # The dual-N8 policy reserves the twelfth role in the config/cache key but
    # physically omits the idle aux warp at launch.
    expected_threads = 32 * (11 if config.k2_warps == 12 else config.k2_warps)
    if getattr(k2, "k2_dual_n64", False):
        # mainloop_opt bit 8: eight compute warps plus four producer roles.
        expected_threads = 32 * 12
    if k2.threads_per_cta != expected_threads:
        raise RuntimeError(
            f"K2 requested {expected_threads} threads, got {k2.threads_per_cta}"
        )
    # All weight readers must use the same policy, including tail reclaim.
    # The immutable kernel config participates in the compile/cache key.
    for kernel in (k1, k2, k2_drain, k2_finalizer):
        if kernel is not None:
            kernel.weight_eviction_policy = config.weight_eviction_policy
            kernel.activation_eviction_policy = config.activation_eviction_policy
            kernel.weight_prefetch_ahead = config.weight_prefetch_ahead
    # Every call then ends with the finalizer's peer barriers after K1/K2
    # drained; K1 may elide its replay-entry barrier
    # (token_comm.reset_barrier_elided, MEGA_SPLIT_ELIDE_RESET_BARRIER).
    # Scoped to K1 grids of at most RESET_BARRIER_ELISION_MAX_K1_CTAS
    # resident CTAs (see heuristic).
    _elide_cap = (
        RESET_BARRIER_ELISION_SPLIT_MAX_K1_CTAS
        if (
            options.ep_numa_split
            and spec.problem.tokens_per_rank <= RESET_BARRIER_ELISION_SPLIT_MAX_TOKENS
        )
        else RESET_BARRIER_ELISION_MAX_K1_CTAS
    )
    k1.token_comm.call_end_barrier = (
        k2_finalizer is not None
        and config.k1_sms * config.k1_ctas_per_sm <= _elide_cap
    )
    workspace_sizes = k1.get_workspace_sizes()
    peers = [k2]
    if k2_drain is not None:
        peers.append(k2_drain)
    if k2_finalizer is not None:
        peers.append(k2_finalizer)
    peer_workspace_sizes = [
        (type(kernel).__name__, kernel.get_workspace_sizes()) for kernel in peers
    ]
    if any(sizes != workspace_sizes for _, sizes in peer_workspace_sizes):
        def _regions(kernel):
            return {
                "local": [
                    (r.name, r.shape, r.nbytes, kernel._local_offsets[r.name])
                    for r in kernel._local_region_specs
                ],
                "shared": [
                    (r.name, r.shape, r.nbytes, kernel._shared_offsets[r.name])
                    for r in kernel._shared_region_specs
                ],
            }

        raise RuntimeError(
            "K1/K2 workspace layouts are not byte-identical: "
            f"K1={workspace_sizes}, peers={peer_workspace_sizes}; "
            f"K1 regions={_regions(k1)}, peer regions="
            f"{[(type(kernel).__name__, _regions(kernel)) for kernel in peers]}"
        )

    return SplitKernelBundle(
        k1=k1,
        k2=k2,
        k2_drain=k2_drain,
        k2_finalizer=k2_finalizer,
        local_workspace_bytes=workspace_sizes[0],
        shared_workspace_bytes=workspace_sizes[1],
        cache_key=spec.cache_key,
    )


def compile_combine_reduce(*args, **kwargs):
    """Compile K3 lazily so importing the host API does not initialize CuTe."""

    from .kernel_combine_reduce import compile_topk_reduce

    return compile_topk_reduce(*args, **kwargs)


def compile_rank_local_combine(*args, **kwargs):
    """Compile the explicit owner-local BF16 K3 reduction lazily."""

    from .kernel_rank_local_combine import compile_rank_local_combine as compile_k3

    return compile_k3(*args, **kwargs)


__all__ = [
    "KERNEL_CACHE_ABI",
    "MegaMoECompileSpec",
    "MegaMoEProblemSpec",
    "SplitKernelBuildOptions",
    "SplitKernelBundle",
    "Sm120JitConfig",
    "build_split_kernels",
    "compile_combine_reduce",
    "compile_rank_local_combine",
    "select_compile_spec",
]
