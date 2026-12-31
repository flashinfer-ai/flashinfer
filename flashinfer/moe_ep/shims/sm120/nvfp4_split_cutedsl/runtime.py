"""Framework runtime for the SM120 NVFP4 x NVFP4 split MegaMoE kernels."""

from __future__ import annotations

import dataclasses
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from .comm import (
    PeerMemorySession,
    _no_dist,
    compute_peer_offsets,
    ensure_not_capturing,
    free_sym_tensor,
    sym_byte_view,
    sym_zeros,
)
from .staging import ACTIVATION_DTYPE
from .weights import SCALE_DTYPE, TransformedWeights, ceil_div, round_up

DECODE_GRAPH_COMPILE_BUCKETS = (7, 16, 32, 64, 128, 168, 256, 320, 384)
_WARNED_DECODE_CAPACITY_FALLBACKS: set[int] = set()
# Largest compile bucket that may run the p2p_split EP8 backend. Its xnuma
# return buffers need about 2*n_cross*2*T*topk*(2*hidden+16) bytes per rank
# (DSV4.1-Flash: ~0.38 GB at T=384, ~4 GB at T=4096), so only the decode
# buckets qualify by default.
P2P_SPLIT_MAX_TOKENS_ENV = "FLASHINFER_MEGAMOE_P2P_SPLIT_MAX_TOKENS"
_BRIDGE_AUTO_MAX_TOKENS = 4


def _xnuma_fp8_combine_enabled() -> bool:
    """Default-on FP8 E4M3 + FP32 block-32 scale cross-NUMA RLC combine (opt-out with MEGAMOE_XNUMA_FP8_COMBINE=0)."""
    return os.environ.get("MEGAMOE_XNUMA_FP8_COMBINE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _xnuma_bridge_p2p_mode(p2p_split: bool) -> str:
    """Bridge P2P policy for p2p_split (MEGAMOE_XNUMA_BRIDGE_P2P=auto|1|0)."""
    if not p2p_split:
        return "off"
    raw = os.environ.get("MEGAMOE_XNUMA_BRIDGE_P2P", "auto").strip().lower()
    if raw in ("0", "false", "off", "gin"):
        return "off"
    if raw in ("1", "true", "on", "force"):
        return "force"
    if raw in ("", "auto"):
        return "auto"
    raise ValueError(f"MEGAMOE_XNUMA_BRIDGE_P2P={raw!r}: expected auto, 1, or 0")


def _xnuma_bridge_max_tokens() -> int:
    raw = os.environ.get("MEGAMOE_XNUMA_BRIDGE_MAX_TOKENS", "").strip()
    return int(raw) if raw else _BRIDGE_AUTO_MAX_TOKENS


def _is_single_node_symmetric_2numa(topology: Any, shadow: Any) -> bool:
    """True when EP spans 1 host and 2 symmetric P2P domains (EP8 4+4, EP16 8+8)."""
    if topology is None or shadow is None or not getattr(topology, "peers", None):
        return False
    hosts = {p.host for p in topology.peers}
    if len(hosts) != 1:
        return False
    domains = {p.p2p_domain for p in topology.peers}
    if len(domains) != 2:
        return False
    return (shadow.world % 2 == 0) and (shadow.num_cross * 2 == shadow.world)


def ep_layout(topology) -> tuple[int, int]:
    """(hosts, GPUs per P2P domain) of the real EP world, before any p2p_split
    folding of the peer counts; (0, 0) when unknown (the tuned table then
    applies its historical peer-count rules)."""
    peers = getattr(topology, "peers", None) or ()
    hosts = {getattr(peer, "host", "") for peer in peers}
    if not peers or "" in hosts:
        return 0, 0
    return len(hosts), int(topology.same_numa_peer_count) + 1


def plan_p2p_split_buckets(
    config, topology, buckets, *, cached_knobs: dict[int, dict[str, Any]] | None = None
) -> set[int]:
    """Compile buckets that run p2p_split on an EP spanning NUMA nodes.

    Same-NUMA peers keep direct P2P; every cross-NUMA peer is served through
    a local shadow segment kept in sync over GIN (``transport.xnuma``). With
    no explicit ``comm_backend`` knob a bucket follows the measured anchor
    table (or its rule for untabulated shapes); ``"p2p_split"`` selects it for
    every eligible bucket and ``"gin"`` disables it. Buckets above
    ``FLASHINFER_MEGAMOE_P2P_SPLIT_MAX_TOKENS`` (default: the largest decode
    bucket) always use gin.
    """
    if _no_dist() or not getattr(topology, "cross_numa_peer_count", 0):
        return set()
    requested = (config.knobs or {}).get("comm_backend")
    if requested == "gin":
        return set()
    from moe_sm120_nvfp4_split.heuristic import MegaMoEHeuristicInput
    from moe_sm120_nvfp4_split.runtime.green_context import query_sm_resource_info
    from moe_sm120_nvfp4_split.transport.shadow import ShadowLayout
    from moe_sm120_nvfp4_split.tuned_table import (
        SPLIT_MAX_EXPERTS_PER_RANK,
        preferred_ep8_backend,
        with_ep_layout,
    )

    num_hosts, domain_size = ep_layout(topology)

    if config.local_experts > SPLIT_MAX_EXPERTS_PER_RANK:
        return set()
    try:
        ShadowLayout.from_topology(topology, config.rank)
    except (AttributeError, ValueError):
        return set()
    limit = int(
        os.environ.get(P2P_SPLIT_MAX_TOKENS_ENV, str(DECODE_GRAPH_COMPILE_BUCKETS[-1]))
    )
    num_sms, minimum, alignment = query_sm_resource_info()
    chosen = set()
    for bucket in buckets:
        if bucket > limit:
            continue
        if requested == "p2p_split":
            chosen.add(bucket)
            continue
        if requested is None and cached_knobs:
            cached_backend = (cached_knobs.get(bucket) or {}).get("comm_backend")
            if cached_backend == "gin":
                continue
            if cached_backend == "p2p_split":
                chosen.add(bucket)
                continue
        shape = MegaMoEHeuristicInput(
            tokens_per_rank=bucket,
            hidden=config.hidden,
            intermediate=2 * config.intermediate,
            num_topk=config.num_topk,
            num_total_experts=config.num_total_experts,
            data_parallel_size=config.data_parallel_size,
            tensor_parallel_size=config.tensor_parallel_size,
            expert_parallel_size=config.world_size,
            ep_same_numa_peer_count=topology.same_numa_peer_count,
            ep_cross_numa_peer_count=topology.cross_numa_peer_count,
            num_sms=num_sms,
            sm_min_partition=minimum,
            sm_partition_alignment=alignment,
        )
        with_ep_layout(shape, num_hosts=num_hosts, p2p_domain_size=domain_size)
        if preferred_ep8_backend(shape) == "p2p_split":
            chosen.add(bucket)
    return chosen


def _p2p_split_plan_supported(spec, bundle) -> bool:
    from moe_sm120_nvfp4_split.kernel_fc2_combine import Sm120Fc2CombineKernel
    from moe_sm120_nvfp4_split.megamoe_kernel import Sm120MegaMoENvfp4SwapABKernel

    if spec.kernel.comm_backend != "p2p_direct":
        return False
    if (
        getattr(spec.kernel, "fused_single_kernel", False)
        and bundle.k2 is None
        and getattr(bundle, "fused_launch_ctas", None) is not None
    ):
        return (
            not spec.kernel.rank_local_combine
            and type(bundle.k1) is Sm120MegaMoENvfp4SwapABKernel
        )
    return type(bundle.k2) is Sm120Fc2CombineKernel


def select_graph_compile_bucket(
    requested_tokens_per_rank: int | None,
    workspace_capacity: int,
) -> int:
    """Map a collective graph row count to a kernel specialization.

    Buckets above the decode range intentionally fall back to the full
    workspace capacity. This keeps the prefill policy unchanged while decode
    graphs use the measured low-latency specializations.
    """
    if workspace_capacity <= 0:
        raise ValueError("workspace_capacity must be positive")
    if requested_tokens_per_rank is None:
        return workspace_capacity
    if not 0 < requested_tokens_per_rank <= workspace_capacity:
        raise ValueError(
            f"compile token count {requested_tokens_per_rank} is outside "
            f"workspace capacity {workspace_capacity}"
        )
    selected = next(
        (
            bucket
            for bucket in DECODE_GRAPH_COMPILE_BUCKETS
            if requested_tokens_per_rank <= bucket <= workspace_capacity
        ),
        workspace_capacity,
    )
    if (
        selected == workspace_capacity
        and workspace_capacity > DECODE_GRAPH_COMPILE_BUCKETS[-1]
        and requested_tokens_per_rank > DECODE_GRAPH_COMPILE_BUCKETS[-1]
        and requested_tokens_per_rank < workspace_capacity
        and requested_tokens_per_rank <= 2 * DECODE_GRAPH_COMPILE_BUCKETS[-1]
        and workspace_capacity not in _WARNED_DECODE_CAPACITY_FALLBACKS
    ):
        _WARNED_DECODE_CAPACITY_FALLBACKS.add(workspace_capacity)
        warnings.warn(
            "SM120 NVFP4 MegaMoE decode compile request "
            f"({requested_tokens_per_rank} rows) exceeds the largest dedicated "
            f"decode graph bucket ({DECODE_GRAPH_COMPILE_BUCKETS[-1]}); "
            f"falling back to workspace capacity ({workspace_capacity}). "
            "Decode performance may regress because this selects the prefill "
            "kernel heuristic.",
            RuntimeWarning,
            stacklevel=2,
        )
    return selected


@dataclass(frozen=True)
class MegaMoESm120Nvfp4Config:
    rank: int
    world_size: int
    max_tokens_per_rank: int
    num_topk: int
    num_total_experts: int
    hidden: int
    intermediate: int
    gate_up_clamp: float | None = None
    input_norm_const: float = 1.0
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    knobs: dict[str, Any] | None = None

    @property
    def local_experts(self) -> int:
        return self.num_total_experts // self.world_size

    def validate(self) -> None:
        if self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError("invalid EP rank/world size")
        if self.num_total_experts % self.world_size:
            raise ValueError("num_total_experts must be divisible by EP world size")
        if self.hidden % 32 or self.intermediate % 32:
            raise ValueError(
                "hidden and post-SwiGLU intermediate must be multiples of 32"
            )
        if self.num_topk <= 0 or self.num_topk > self.num_total_experts:
            raise ValueError("invalid top-k")
        if self.max_tokens_per_rank <= 0:
            raise ValueError("max_tokens_per_rank must be positive")
        if self.input_norm_const <= 0:
            raise ValueError("input_norm_const must be positive")


@dataclass
class MegaMoESm120Nvfp4Inputs:
    activation: torch.Tensor
    activation_scale: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor
    output: torch.Tensor


@dataclass
class _ExecutionStorage:
    local_workspace: torch.Tensor
    shared_workspace: torch.Tensor
    combine_output: torch.Tensor
    epilogue_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    rank_combine_ready: torch.Tensor | None = None
    green_trace: torch.Tensor | None = None
    network: Any = None
    xnuma: Any = None


@dataclass
class _ExecutionBuffers:
    bundle: Any
    spec: Any
    local_workspace: torch.Tensor
    shared_workspace: torch.Tensor
    combine_output: torch.Tensor
    epilogue_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    rank_combine_ready: torch.Tensor | None = None
    green_trace: torch.Tensor | None = None
    network: Any = None
    xnuma: Any = None


@dataclass
class _CompiledSplit:
    execution: _ExecutionBuffers
    k1: Any
    k2: Any
    k2_drain: Any
    k2_finalizer: Any
    k3: Any
    streams: tuple[torch.cuda.Stream, torch.cuda.Stream, torch.cuda.Stream]
    graph: Any
    runtime_k1: dict[str, Any]
    runtime_k2: dict[str, Any]
    runtime_k2_drain: dict[str, Any] | None
    runtime_k2_finalizer: dict[str, Any] | None


@dataclass
class MegaMoESm120Nvfp4Workspace:
    config: MegaMoESm120Nvfp4Config
    x: torch.Tensor
    x_scale: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    output: torch.Tensor
    fc1_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    fc1_norm_const: torch.Tensor
    _sym_roots: list[torch.Tensor] = field(default_factory=list)
    _comm_session: Any = None
    _control_group: Any = None
    _topology: Any = None
    _shared_local_workspace: torch.Tensor | None = None
    _shared_combine_output: torch.Tensor | None = None
    _shared_shared_workspace: torch.Tensor | None = None
    _storages: dict[int, _ExecutionStorage] = field(default_factory=dict)
    _execution_plans: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    _compiled_k12: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    _compiled_aux: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    _executions: dict[int, _ExecutionBuffers] = field(default_factory=dict)
    _compile_bucket: int = 0
    _frontends: dict[tuple[int, ...], "MegaMoESm120Nvfp4Frontend"] = field(
        default_factory=dict
    )
    _green_resources: dict[tuple[int, int], Any] = field(default_factory=dict)
    _capture_streams: Any = None
    _transport_streams: dict[str, Any] = field(default_factory=dict)
    _staged_tokens: int = 0
    # p2p_split: bucket -> "p2p_split", the preallocated (combine_output,
    # shared_workspace) inside the shadowed prefix, and the shared xnuma
    # control-region layout and device epoch.
    _bucket_backends: dict[int, str] = field(default_factory=dict)
    _split_buffers: dict[
        int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
    ] = field(default_factory=dict)
    _xnuma_region: Any = None
    _xnuma_epoch: Any = None
    # Forwarder CTAs per cross source, one value for every p2p_split bucket.
    _xnuma_fsplit: int = 2
    # p2p_split bucket -> (pack, chunks, owner combine) of its xnuma layout.
    _xnuma_modes: dict[int, tuple[bool, int, bool]] = field(default_factory=dict)
    _xnuma_bridge_offsets: dict[int, int] = field(default_factory=dict)
    _cached_knobs: dict[int, dict[str, Any]] = field(default_factory=dict)
    _destroyed: bool = False

    def _has_prepared_frontend(self, transformed_weights, output: torch.Tensor) -> bool:
        key = _frontend_graph_cache_key(
            transformed_weights, output, self._compile_bucket
        )
        frontend = self._frontends.get(key)
        return frontend is not None and frontend._compiled is not None

    def destroy(self) -> None:
        if self._destroyed:
            return
        for frontend in self._frontends.values():
            frontend.release()
        self._frontends.clear()
        for resources in self._green_resources.values():
            resources.close()
        self._green_resources.clear()
        self._executions.clear()
        self._compiled_k12.clear()
        self._compiled_aux.clear()
        self._execution_plans.clear()
        self._storages.clear()
        self._shared_local_workspace = None
        self._shared_combine_output = None
        self._shared_shared_workspace = None
        from .quant_stage import (
            forget_staged_tokens,
        )

        forget_staged_tokens(self.topk_ids)
        for root in reversed(self._sym_roots):
            free_sym_tensor(root)
        self._sym_roots.clear()
        if self._comm_session is not None:
            self._comm_session.close()
        self._destroyed = True


class MegaMoESm120Nvfp4Frontend:
    """Lazy JIT + native Green Context graph session for direct-P2P EP."""

    _LOCAL_RESET_REGIONS = (
        "l1_arrival_count",
        "expert_send_count",
        "grid_sync_counter",
        "fc1_done_counter",
        "fc2_done_counter",
        "atomic_counter",
        "load_balance_counter",
        "k2_ready_queue_desc",
        "k2_ready_queue_ready",
        "k2_ready_queue_state",
        "dispatch_rank_cache_state",
        "rank_combine_tile_done",
    )

    # ``nvlink_barrier_counter`` is deliberately not reset by graph replay.
    # It carries the phase/sign paired with the persistent two-slot
    # ``nvlink_barrier_signal`` allocation. Resetting only the counter can make
    # a later replay observe a stale target value and leave the rank barrier
    # before every peer has entered the current invocation.

    def __init__(
        self,
        workspace: MegaMoESm120Nvfp4Workspace,
        *,
        compile_bucket: int,
        control_group: Any = None,
    ) -> None:
        self.workspace = workspace
        self.config = workspace.config
        self.compile_bucket = compile_bucket
        self.control_group = control_group
        self._compiled: _CompiledSplit | None = None
        if compile_bucket not in (
            *DECODE_GRAPH_COMPILE_BUCKETS,
            self.config.max_tokens_per_rank,
        ):
            raise ValueError(f"unsupported NVFP4 compile bucket {compile_bucket}")

    @staticmethod
    def _to_cute(
        tensor: torch.Tensor,
        assumed_align: int = 16,
        *,
        static_layout: bool = False,
    ):
        import cutlass.torch as cutlass_torch

        from moe_sm120_nvfp4_split.runtime.low_precision_dlpack import wrap

        result = cutlass_torch.from_dlpack(wrap(tensor), assumed_align=assumed_align)
        if static_layout:
            return result
        return result.mark_layout_dynamic(
            leading_dim=cutlass_torch.get_leading_dim(tensor)
        )

    def _barrier(self) -> None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier(group=self.control_group)

    def _is_p2p_split(self, bucket: int) -> bool:
        backends = getattr(self.workspace, "_bucket_backends", None) or {}
        return backends.get(bucket) == "p2p_split"

    def _use_xnuma_bridge(self, spec: Any = None) -> bool:
        if not self._is_p2p_split(self.compile_bucket):
            return False
        session = getattr(self.workspace, "_comm_session", None)
        if session is None or not getattr(session, "bridge_available", False):
            return False
        if self.compile_bucket not in self.workspace._xnuma_bridge_offsets:
            return False
        if spec is not None and spec.kernel.rank_local_combine:
            return False
        mode = _xnuma_bridge_p2p_mode(True)
        if mode == "force":
            return True
        if mode == "auto":
            return self.compile_bucket <= _xnuma_bridge_max_tokens()
        return False

    def _heuristic_overrides(self, *, p2p_split: bool = False, bucket: int | None = None):
        from moe_sm120_nvfp4_split.heuristic import MegaMoEHeuristicOverrides

        fields = {field.name for field in dataclasses.fields(MegaMoEHeuristicOverrides)}
        cross = self.workspace._topology.cross_numa_peer_count
        backend = "gin" if cross else "p2p_direct"
        allowed = {backend, "p2p_split"} if cross else {backend}

        # Precedence: explicit config.knobs > FLASHINFER_MOE_EP_KNOB_CACHE > tuned_table > heuristic.
        values: dict[str, Any] = {}
        cached_map = getattr(self.workspace, "_cached_knobs", None) or {}
        lookup_bucket = getattr(self, "compile_bucket", None) if bucket is None else bucket
        cached = cached_map.get(lookup_bucket) or {} if lookup_bucket is not None else {}
        if cached:
            bad_cached = sorted(set(cached) - fields)
            if bad_cached:
                warnings.warn(
                    f"Ignoring unknown cached SM120 NVFP4 knobs for bucket {lookup_bucket}: {bad_cached}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            for key, val in cached.items():
                if key not in fields:
                    continue
                if key == "comm_backend" and val not in allowed:
                    continue
                values[key] = val

        explicit = dict(self.config.knobs or {})
        unknown = sorted(set(explicit) - fields)
        if unknown:
            raise ValueError(f"unknown SM120 NVFP4 tuning knobs: {unknown}")
        if explicit.get("comm_backend", backend) not in allowed:
            raise ValueError(
                "Communication override conflicts with discovered EP topology"
            )
        values.update(explicit)

        if p2p_split:
            # Kernels see one P2P group; cross-NUMA peers are shadowed.
            backend = "p2p_direct"
        values["comm_backend"] = backend
        return MegaMoEHeuristicOverrides(**values)

    def _select_spec(self, tokens_per_rank: int):
        from moe_sm120_nvfp4_split.api import (
            MegaMoEProblemSpec,
            SplitKernelBuildOptions,
            select_compile_spec,
        )
        from moe_sm120_nvfp4_split.runtime.green_context import (
            query_green_context_sm_counts,
            query_sm_resource_info,
        )

        cfg = self.config
        jit = None
        if (
            os.environ.get("MEGA_SPLIT_GLOBALTIMER") == "1"
            or os.environ.get("MEGA_SPLIT_K2_TILE_TRACE") == "1"
            or "MEGA_FC1_UTILITY_POSTPROCESS" in os.environ
        ):
            from moe_sm120_nvfp4_split.jit_config import Sm120JitConfig

            jit = Sm120JitConfig.from_environment()
        num_sms, minimum, alignment = query_sm_resource_info()
        problem = MegaMoEProblemSpec(
            tokens_per_rank=tokens_per_rank,
            num_topk=cfg.num_topk,
            num_total_experts=cfg.num_total_experts,
            hidden=cfg.hidden,
            intermediate=2 * cfg.intermediate,
            expert_parallel_size=cfg.world_size,
            expert_parallel_rank=cfg.rank,
            data_parallel_size=cfg.data_parallel_size,
            tensor_parallel_size=cfg.tensor_parallel_size,
            gate_up_clamp=cfg.gate_up_clamp,
        )
        # The native policy calls local P2P + cross-NUMA GIN gin_hybrid;
        # FlashInfer's topology-owned transport calls the same mode gin.
        p2p_split = self._is_p2p_split(tokens_per_rank)
        overrides = self._heuristic_overrides(p2p_split=p2p_split, bucket=tokens_per_rank)
        if overrides.comm_backend == "gin":
            overrides = dataclasses.replace(overrides, comm_backend="gin_hybrid")
        same_numa = self.workspace._topology.same_numa_peer_count
        cross_numa = self.workspace._topology.cross_numa_peer_count
        num_hosts, domain_size = ep_layout(self.workspace._topology)
        if p2p_split:
            # Same folded view as the native runner: one P2P group.
            same_numa, cross_numa = same_numa + cross_numa, 0
        spec = select_compile_spec(
            problem=problem,
            ep_same_numa_peer_count=same_numa,
            ep_cross_numa_peer_count=cross_numa,
            ep_num_hosts=num_hosts,
            ep_p2p_domain_size=domain_size,
            num_sms=num_sms,
            sm_min_partition=minimum,
            sm_partition_alignment=alignment,
            overrides=overrides,
            numerical_contract="owner_bf16",
            jit=jit,
        )
        if spec.kernel.comm_backend == "gin_hybrid":
            spec = dataclasses.replace(
                spec, kernel=dataclasses.replace(spec.kernel, comm_backend="gin")
            )
        if spec.kernel.comm_backend == "gin":
            resources = self._green_resources_for(spec)
            actual_k1, actual_k2 = resources.k1_sm_count, resources.k2_sm_count
        else:
            actual_k1, actual_k2 = query_green_context_sm_counts(
                k1_sm_count=spec.kernel.k1_sms
            )
        if (actual_k1, actual_k2) != (spec.kernel.k1_sms, spec.kernel.k2_sms):
            raise RuntimeError(
                "Green Context partition differs from the heuristic: "
                f"actual={(actual_k1, actual_k2)}, "
                f"expected={(spec.kernel.k1_sms, spec.kernel.k2_sms)}"
            )
        return dataclasses.replace(
            spec,
            build=SplitKernelBuildOptions(
                concurrent_k1_k2=True,
                k1_active_clusters=actual_k1,
                k2_active_clusters=actual_k2,
            ),
        )

    def _green_resources_for(self, spec):
        from moe_sm120_nvfp4_split.runtime.green_context import (
            NativeGreenContextPair,
            NativeGreenContextResources,
        )

        k = spec.kernel
        network = k.comm_backend == "gin"
        key = (
            torch.cuda.current_device(),
            k.k1_sms,
            k.k2_sms,
            k.tx_sms if network else 0,
            k.rx_sms if network else 0,
        )
        resources = self.workspace._green_resources.get(key)
        if resources is None:
            if network:
                resources = NativeGreenContextResources.create(
                    device=key[0],
                    k1_sm_count=k.k1_sms,
                    k2_sm_count=k.k2_sms,
                    comm_tx_sm_count=k.tx_sms,
                    comm_rx_sm_count=k.rx_sms,
                )
            else:
                resources = NativeGreenContextPair.create(
                    device=key[0], k1_sm_count=k.k1_sms
                )
            self.workspace._green_resources[key] = resources
        return resources

    def _runtime_tensors(
        self,
        inputs: MegaMoESm120Nvfp4Inputs,
        local_workspace: torch.Tensor,
        shared_workspace: torch.Tensor,
        combine_output: torch.Tensor,
        epilogue_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        rank_combine_ready: torch.Tensor | None,
        green_trace: torch.Tensor | None,
        stream,
    ) -> dict[str, Any]:
        from moe_sm120_nvfp4_split.support.src.sym_buffer import SymBufferHost

        network = self.workspace._executions[self.compile_bucket].network
        if network is None:
            base, offsets = compute_peer_offsets(
                shared_workspace,
                self.config.world_size,
                bridge=self._use_xnuma_bridge(),
            )
            activation, activation_sf, topk_weights = (
                inputs.activation,
                inputs.activation_scale,
                inputs.topk_weights,
            )
        else:
            base, offsets = network.symmetric_base, network.peer_offsets_list
            activation, activation_sf, topk_weights = (
                network._transport.activation_rx,
                network._transport.sf_rx,
                network._transport.topk_weight_rx,
            )
        fc1_alpha, fc2_alpha, fc1_norm_const = epilogue_args
        return dict(
            # Dispatch addresses packed bytes; the GEMM builds its logical
            # Float4 view from the dispatched local buffer.
            activation=self._to_cute(activation.view(torch.uint8)),
            activation_sf=self._to_cute(activation_sf),
            topk_idx=self._to_cute(inputs.topk_ids),
            topk_weights=self._to_cute(topk_weights),
            fc1_weight=self._to_cute(inputs.fc1_weight),
            fc1_weight_sf=self._to_cute(inputs.fc1_weight_scale),
            fc2_weight=self._to_cute(inputs.fc2_weight),
            fc2_weight_sf=self._to_cute(inputs.fc2_weight_scale),
            fc1_alpha=self._to_cute(fc1_alpha, assumed_align=4),
            fc2_alpha=self._to_cute(fc2_alpha, assumed_align=4),
            fc1_norm_const=self._to_cute(fc1_norm_const, assumed_align=4),
            combine_output=self._to_cute(combine_output),
            combine_ready_flags=(
                self._to_cute(rank_combine_ready, assumed_align=4)
                if rank_combine_ready is not None
                else None
            ),
            fc2_block_done_counter=None,
            local_workspace=self._to_cute(local_workspace, static_layout=True),
            shared_workspace=self._to_cute(shared_workspace),
            green_trace=(
                self._to_cute(green_trace, static_layout=True)
                if green_trace is not None
                else None
            ),
            peer_rank_ptr_mapper_host=SymBufferHost(
                base_addr=base,
                offsets=offsets,
                rank_idx=self.config.rank,
                num_max_ranks=self.config.world_size,
            ),
            stream=stream,
        )

    def _ensure_plan(self, bucket: int) -> tuple[Any, Any]:
        plan = self.workspace._execution_plans.get(bucket)
        if plan is not None:
            return plan
        from moe_sm120_nvfp4_split.api import build_split_kernels

        spec = self._select_spec(bucket)
        if os.environ.get("FLASHINFER_MEGAMOE_LOG_COMPILE_SPEC") == "1":
            kernel = spec.kernel
            print(
                "[FlashInfer MegaMoE compile] "
                f"rank={self.config.rank} "
                f"capacity={self.config.max_tokens_per_rank} "
                f"bucket={bucket} K1={kernel.k1_tile} "
                f"K2={kernel.k2_tile}/stage{kernel.k2_stages} "
                f"bundle={kernel.ready_queue_bundle} "
                f"tail_reclaim={getattr(kernel, 'k2_tail_reclaim', False)} "
                f"rank_cache={kernel.dispatch_rank_cache} "
                f"rank_combine={kernel.rank_local_combine} "
                f"dispatch_warps={kernel.dispatch_warps} "
                f"k1_ctas_per_sm={kernel.k1_ctas_per_sm} "
                f"k2_launch_factor={kernel.k2_launch_factor} "
                f"prefetch_ahead={kernel.weight_prefetch_ahead} "
                f"backend={'p2p_split' if self._is_p2p_split(bucket) else kernel.comm_backend} "
                f"green={kernel.k1_sms}/{kernel.k2_sms}",
                flush=True,
            )
        bundle = build_split_kernels(spec)
        if self._is_p2p_split(bucket):
            # Peer-store barriers wait only for same-NUMA ranks; cross-NUMA
            # sources are delivered by the xnuma transport.
            same_numa_mask = ((1 << self.config.world_size) - 1) & ~int(
                self.workspace._topology.force_ibgda_peer_mask
            )
            for kernel in (
                bundle.k1,
                bundle.k2,
                getattr(bundle, "k2_drain", None),
                getattr(bundle, "k2_finalizer", None),
            ):
                if (
                    kernel is not None
                    and getattr(kernel, "token_comm", None) is not None
                ):
                    kernel.token_comm.barrier_peer_mask = same_numa_mask
        plan = (spec, bundle)
        self.workspace._execution_plans[bucket] = plan
        return plan

    def _xnuma_owner_combine_on(self) -> bool:
        modes = self.workspace._xnuma_modes.get(self.compile_bucket)
        return bool(modes and modes[2])

    def _create_xnuma(
        self, spec, bundle, combine_output, shared_workspace=None, rank_combine_ready=None
    ):
        from types import SimpleNamespace

        workspace, cfg, bucket = self.workspace, self.config, self.compile_bucket
        if self._use_xnuma_bridge(spec):
            from moe_sm120_nvfp4_split.transport.xnuma_bridge import (
                XnumaBridgeLayout,
                XnumaBridgeTransport,
            )

            session = workspace._comm_session
            fused = bool(
                getattr(spec.kernel, "fused_single_kernel", False)
                and bundle.k2 is None
                and getattr(bundle, "fused_launch_ctas", None) is not None
            )
            stream_env = os.environ.get("MEGAMOE_XNUMA_BRIDGE_STREAM", "").strip()
            stream_ret = False if fused else (stream_env == "1")
            b_layout = XnumaBridgeLayout(
                world=cfg.world_size,
                n_cross=session.shadow.num_cross,
                experts_per_rank=cfg.local_experts,
                tokens_per_rank=bucket,
                topk=cfg.num_topk,
                hidden=cfg.hidden,
                stream_return=stream_ret,
            )
            inputs = (
                workspace.x[:bucket],
                workspace.x_scale[:bucket],
                workspace.topk_ids[:bucket],
                workspace.topk_weights[:bucket],
            )
            k2_target = bundle.k1 if fused else bundle.k2
            view = SimpleNamespace(
                rank=cfg.rank,
                _kernel_k2=k2_target,
                jit_config=spec.jit,
                kernel_config=spec.kernel,
                my_activation=inputs[0],
                my_activation_sf=inputs[1],
                my_topk_idx=inputs[2],
                my_topk_weights=inputs[3],
                combine_output=combine_output,
            )
            transport = XnumaBridgeTransport(
                view,
                session,
                b_layout,
                reserved_base_offset=workspace._xnuma_bridge_offsets[bucket],
                input_regions=inputs,
                zero_reserved=False,
            )
            bundle.k1.token_comm.xnuma = transport.k1_config()
            tile_fwd_cfg = transport.k2_tile_fwd_config()
            for kernel in (k2_target, getattr(bundle, "k2_drain", None)):
                if kernel is not None:
                    kernel.xnuma_tile_fwd = tile_fwd_cfg
                    kernel.xnuma_progress_addr = None
            return transport

        from moe_sm120_nvfp4_split.heuristic import select_xnuma_compact_rec
        from moe_sm120_nvfp4_split.transport.xnuma import XnumaTransport
        from moe_sm120_nvfp4_split.transport.xnuma_layout import (
            XnumaLayout,
            select_xnuma_tile_fwd,
        )
        region = workspace._xnuma_region
        pack, chunks, ocomb = workspace._xnuma_modes[bucket]
        rlc = bool(spec.kernel.rank_local_combine)
        if rlc:
            ocomb = False
        tile_fwd = select_xnuma_tile_fwd(
            cfg.world_size, bucket, rlc=rlc, ocomb=ocomb
        )
        compact_rec = select_xnuma_compact_rec(
            bucket,
            cfg.world_size,
            chunks=chunks,
            rflags=False,
            owner_combine=ocomb,
        )
        fused = bool(
            getattr(spec.kernel, "fused_single_kernel", False)
            and bundle.k2 is None
            and getattr(bundle, "fused_launch_ctas", None) is not None
        )
        k2_target = bundle.k1 if fused else bundle.k2
        layout = XnumaLayout(
            fsplit=workspace._xnuma_fsplit,
            world=cfg.world_size,
            n_cross=region.n_cross,
            experts_per_rank=cfg.local_experts,
            tokens_per_rank=bucket,
            topk=cfg.num_topk,
            hidden=cfg.hidden,
            pack=pack,
            chunks=chunks,
            rlc=rlc,
            ocomb=ocomb,
            tile_fwd=tile_fwd,
            direct_ret=region.direct_ret,
            compact_rec=compact_rec,
            fp8_combine=(
                _xnuma_fp8_combine_enabled()
                and rlc
                and (not region.direct_ret)
                and (cfg.hidden % 32 == 0)
            ),
        )
        inputs = (
            workspace.x[:bucket],
            workspace.x_scale[:bucket],
            workspace.topk_ids[:bucket],
            workspace.topk_weights[:bucket],
        )
        view = SimpleNamespace(
            rank=cfg.rank,
            _kernel_k2=k2_target,
            jit_config=spec.jit,
            kernel_config=spec.kernel,
            my_activation=inputs[0],
            my_activation_sf=inputs[1],
            my_topk_idx=inputs[2],
            my_topk_weights=inputs[3],
            combine_output=combine_output,
            rank_combine_ready=rank_combine_ready,
        )
        transport = XnumaTransport(
            view,
            workspace._comm_session,
            layout,
            region=region,
            epoch=workspace._xnuma_epoch,
            input_regions=inputs,
            zero_reserved=False,
            allow_fused_k3=False,
        )
        # Compile-time hooks; set before K1/K2 are compiled for this bucket.
        bundle.k1.token_comm.xnuma = transport.k1_config()
        tile_fwd = transport.k2_tile_fwd_config()
        rlc_cfg = transport.k2_rlc_config()
        for kernel in (k2_target, getattr(bundle, "k2_drain", None)):
            if kernel is not None:
                kernel.xnuma_tile_fwd = tile_fwd
                kernel.xnuma_progress_addr = (
                    None
                    if (tile_fwd is not None or layout.rlc)
                    else transport.k2_progress_addr
                )
                kernel.xnuma_rlc = rlc_cfg
        if rlc and shared_workspace is not None:
            transport.set_rlc_counts(
                int(shared_workspace.data_ptr())
                + bundle.k1._shared_offsets["rank_combine_route_count"]
            )
        return transport

    def _ensure_execution(self) -> _ExecutionBuffers:
        execution = self.workspace._executions.get(self.compile_bucket)
        if execution is not None:
            return execution
        ensure_not_capturing("NVFP4 shared execution-buffer allocation")

        spec, bundle = self._ensure_plan(self.compile_bucket)
        storage = self.workspace._storages.get(self.compile_bucket)
        if storage is None:
            # NCCL workspace allocation is not ordered on every peer caller
            # stream. Drain in-flight peer-dependent graphs before entering it.
            torch.cuda.synchronize()
            p2p_split = self._is_p2p_split(self.compile_bucket)
            split_bufs = getattr(self.workspace, "_split_buffers", None) or {}
            shared_co = getattr(self.workspace, "_shared_combine_output", None)
            prealloc = split_bufs.get(self.compile_bucket)
            if prealloc is not None:
                combine_output, split_shared, split_rcr = prealloc
            elif shared_co is not None:
                combine_output = shared_co[: self.compile_bucket]
                split_shared = None
                split_rcr = None
            else:
                combine_output, root = sym_byte_view(
                    (self.compile_bucket, self.config.num_topk, self.config.hidden),
                    torch.bfloat16,
                    session=self.workspace._comm_session,
                )
                self.workspace._sym_roots.append(root)
                split_shared = None
                split_rcr = None

            def _get_shared_local_ws() -> torch.Tensor:
                plans_map = getattr(self.workspace, "_execution_plans", None) or {}
                needed_local = max(
                    bundle.local_workspace_bytes,
                    max(
                        (
                            b.local_workspace_bytes
                            for b_tok, (s_tok, b) in plans_map.items()
                            if (
                                self._is_p2p_split(b_tok)
                                or s_tok.kernel.comm_backend != "gin"
                            )
                        ),
                        default=0,
                    ),
                )
                cur_local = getattr(self.workspace, "_shared_local_workspace", None)
                if cur_local is None or cur_local.numel() < needed_local:
                    cur_local = torch.zeros(
                        (needed_local,), dtype=torch.uint8, device="cuda"
                    )
                    self.workspace._shared_local_workspace = cur_local
                return cur_local[: bundle.local_workspace_bytes]

            network = None
            xnuma = None
            if p2p_split:
                local_workspace = _get_shared_local_ws()
                shared_workspace = split_shared
                rank_combine_ready = split_rcr
                xnuma = self._create_xnuma(
                    spec,
                    bundle,
                    combine_output,
                    shared_workspace=shared_workspace,
                    rank_combine_ready=rank_combine_ready,
                )
            elif spec.kernel.comm_backend == "gin":
                from .network_runtime import create_network_runtime

                network = create_network_runtime(
                    self.workspace, self.compile_bucket, spec, bundle, combine_output
                )
                local_workspace, shared_workspace = (
                    network.local_workspace,
                    network.shared_workspace,
                )
                rank_combine_ready = network.rank_combine_ready
                self.workspace._sym_roots.append(shared_workspace)
                if rank_combine_ready is not None:
                    self.workspace._sym_roots.append(rank_combine_ready)
            else:
                local_workspace = _get_shared_local_ws()
                if split_shared is not None:
                    shared_workspace = split_shared
                    rank_combine_ready = split_rcr
                else:
                    shared_workspace = sym_zeros(
                        (bundle.shared_workspace_bytes,),
                        torch.uint8,
                        session=self.workspace._comm_session,
                    )
                    self.workspace._sym_roots.append(shared_workspace)
                    rank_combine_ready = None
                    if spec.kernel.rank_local_combine:
                        rank_combine_ready = sym_zeros(
                            (self.compile_bucket + 1, self.config.world_size),
                            torch.int32,
                            session=self.workspace._comm_session,
                        )
                        self.workspace._sym_roots.append(rank_combine_ready)
            epilogue_args = (
                self.workspace.fc1_alpha,
                self.workspace.fc2_alpha,
                self.workspace.fc1_norm_const,
            )
            green_trace = None
            if (
                os.environ.get("MEGA_SPLIT_GLOBALTIMER") == "1"
                or os.environ.get("MEGA_SPLIT_K2_TILE_TRACE") == "1"
            ):
                from moe_sm120_nvfp4_split.split_timestamp import (
                    K2_TILE_TRACE_WORDS,
                    TRACE_BASE_WORDS,
                )

                trace_words = TRACE_BASE_WORDS
                if os.environ.get("MEGA_SPLIT_K2_TILE_TRACE") == "1":
                    trace_words += K2_TILE_TRACE_WORDS
                green_trace = torch.zeros(
                    (trace_words,), dtype=torch.int64, device="cuda"
                )
            storage = _ExecutionStorage(
                local_workspace=local_workspace,
                shared_workspace=shared_workspace,
                combine_output=combine_output,
                epilogue_args=epilogue_args,
                rank_combine_ready=rank_combine_ready,
                green_trace=green_trace,
                network=network,
                xnuma=xnuma,
            )
            self.workspace._storages[self.compile_bucket] = storage
        execution = _ExecutionBuffers(
            bundle=bundle,
            spec=spec,
            local_workspace=storage.local_workspace,
            shared_workspace=storage.shared_workspace,
            combine_output=storage.combine_output,
            epilogue_args=storage.epilogue_args,
            rank_combine_ready=storage.rank_combine_ready,
            green_trace=storage.green_trace,
            network=storage.network,
            xnuma=storage.xnuma,
        )
        self.workspace._executions[self.compile_bucket] = execution
        return execution

    def _ensure_compiled(self, inputs: MegaMoESm120Nvfp4Inputs) -> _CompiledSplit:
        if self._compiled is not None:
            return self._compiled
        ensure_not_capturing("CuTeDSL compile and Green Context graph creation")

        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from moe_sm120_nvfp4_split.api import (
            compile_combine_reduce,
            compile_rank_local_combine,
        )
        from moe_sm120_nvfp4_split.runtime.green_context import (
            NativeGreenContextGraph,
        )

        profile_start = time.monotonic()
        execution = self._ensure_execution()
        bundle = execution.bundle
        spec = execution.spec
        local_workspace = execution.local_workspace
        shared_workspace = execution.shared_workspace
        combine_output = execution.combine_output
        epilogue_args = execution.epilogue_args
        green_trace = execution.green_trace

        # Layers sharing this workspace execute serially. Reuse capture
        # streams instead of allocating three persistent streams per layer.
        # Excess streams can alias hardware queues used by persistent waiters.
        if self.workspace._capture_streams is None:
            self.workspace._capture_streams = (
                torch.cuda.Stream(priority=0),
                torch.cuda.Stream(priority=-1),
                torch.cuda.Stream(priority=0),
            )
        root_stream, k1_stream, k2_stream = self.workspace._capture_streams
        root_cuda = cuda.CUstream(root_stream.cuda_stream)
        k1_cuda = cuda.CUstream(k1_stream.cuda_stream)
        k2_cuda = cuda.CUstream(k2_stream.cuda_stream)
        base_runtime = self._runtime_tensors(
            inputs,
            local_workspace,
            shared_workspace,
            combine_output,
            epilogue_args,
            execution.rank_combine_ready,
            green_trace,
            root_cuda,
        )
        runtime_k1 = dict(base_runtime, stream=k1_cuda)
        runtime_k2 = dict(base_runtime, stream=k2_cuda)
        fused_single_kernel = bool(
            getattr(spec.kernel, "fused_single_kernel", False)
            and bundle.k2 is None
            and getattr(bundle, "fused_launch_ctas", None) is not None
        )
        # Residency knobs multiply the launch grids on unchanged physical
        # Green partitions (k1_ctas_per_sm: two K1 CTAs per K1 SM;
        # k2_launch_factor: two 8-warp K2 CTAs per K2 SM).
        k1_launch_clusters = (
            int(bundle.fused_launch_ctas)
            if fused_single_kernel
            else spec.kernel.k1_sms * spec.kernel.k1_ctas_per_sm
        )
        compile_k1 = dict(runtime_k1, max_active_clusters=k1_launch_clusters)
        k2_ctas_per_sm = (
            2 if (spec.kernel.k2_warps == 12 and spec.kernel.k2_tile[1] == 16) else 1
        )
        k2_launch_clusters = (
            0
            if fused_single_kernel
            else spec.kernel.k2_sms * k2_ctas_per_sm * spec.kernel.k2_launch_factor
        )
        compile_k2 = dict(
            runtime_k2,
            max_active_clusters=k2_launch_clusters,
        )
        compiled_pair = self.workspace._compiled_k12.get(self.compile_bucket)
        if compiled_pair is None:
            compiled_pair = (
                cute.compile(bundle.k1, **compile_k1),
                None if fused_single_kernel else cute.compile(bundle.k2, **compile_k2),
            )
            self.workspace._compiled_k12[self.compile_bucket] = compiled_pair
        compiled_k1, compiled_k2 = compiled_pair
        kernels_compiled = time.monotonic()

        runtime_drain = None
        runtime_finalizer = None
        # Like K1/K2, these kernels take runtime tensor/stream arguments.
        # Reuse code per workspace bucket, while each graph binds its own
        # arguments. Recompiling the persistent drain per output grows the
        # CuTe compiler state for no specialization benefit.
        compiled_aux = self.workspace._compiled_aux.get(self.compile_bucket)
        compiled_drain, compiled_finalizer = compiled_aux or (None, None)
        k2_drain_launch_clusters = 0
        k2_drain = getattr(bundle, "k2_drain", None)
        k2_finalizer = getattr(bundle, "k2_finalizer", None)
        if k2_drain is not None:
            runtime_drain = dict(base_runtime, stream=k1_cuda)
            # The dual-N8 specialization is verified at two resident CTAs/SM.
            # Use both slots on the SMs released by K1 during the drain phase.
            drain_ctas_per_sm = (
                2
                if (spec.kernel.k2_warps == 12 and spec.kernel.k2_tile[1] == 16)
                else 1
            )
            k2_drain_launch_clusters = spec.kernel.k1_sms * drain_ctas_per_sm
            if compiled_aux is None:
                compiled_drain = cute.compile(
                    k2_drain,
                    **dict(
                        runtime_drain,
                        max_active_clusters=k2_drain_launch_clusters,
                    ),
                )

        if k2_finalizer is not None:
            runtime_finalizer = dict(base_runtime, stream=root_cuda)
            if compiled_aux is None:
                compiled_finalizer = cute.compile(
                    k2_finalizer,
                    **dict(runtime_finalizer, max_active_clusters=1),
                )

        if compiled_aux is None:
            self.workspace._compiled_aux[self.compile_bucket] = (
                compiled_drain,
                compiled_finalizer,
            )

        combine_bucket = combine_output[: self.compile_bucket]
        output_bucket = inputs.output[: self.compile_bucket]
        xnuma_fused_k3_out_addr = 0
        compiled_k3 = None
        runtime_k3 = None
        if spec.kernel.rank_local_combine:
            if execution.rank_combine_ready is None:
                raise RuntimeError("NVFP4 rank-local combine ready storage is missing")
            compiled_k3, runtime_k3 = compile_rank_local_combine(
                combine_bucket,
                execution.rank_combine_ready,
                output_bucket,
                inputs.topk_ids,
                world_size=self.config.world_size,
                num_experts_per_rank=self.config.local_experts,
                stream=root_cuda,
                scattered_owner_mask=(
                    sum(1 << p for p in execution.xnuma.cross)
                    if execution.xnuma is not None
                    else 0
                ),
            )
        elif (
            execution.xnuma is not None
            and getattr(execution.xnuma, "is_bridge", False)
            and execution.xnuma.can_fuse_k3
            and output_bucket.is_contiguous()
            and output_bucket.dtype == torch.bfloat16
        ):
            xnuma_fused_k3_out_addr = int(output_bucket.data_ptr())
        elif execution.xnuma is not None and self._xnuma_owner_combine_on():
            # p2p_split forwarder-side owner combine: the scatter (stream-ordered
            # before K3) wrote the cross-NUMA owners' BF16 partials; K3 forms the
            # same-NUMA owners' partials from their route rows with the same
            # rounding and sums owners in ascending order (owner_bf16).
            world = self.config.world_size
            cross = sum(1 << peer for peer in execution.xnuma.cross)
            compiled_k3, runtime_k3 = compile_rank_local_combine(
                combine_bucket,
                None,
                output_bucket,
                inputs.topk_ids,
                world_size=world,
                num_experts_per_rank=self.config.local_experts,
                stream=root_cuda,
                scattered_owner_mask=cross,
                local_partial_owner_mask=((1 << world) - 1) & ~cross,
            )
        else:
            # Unrouted (negative) slots of a valid token have no K2 row in
            # combine_output; K3 must skip them rather than read stale rows.
            k3_plan = compile_combine_reduce(
                combine_bucket,
                output_bucket,
                None,
                topk_idx=inputs.topk_ids,
                stream=root_cuda,
            )
            compiled_k3, combine_cute, output_cute, score_cute, k3_stream, idx_cute = (
                k3_plan
            )
            runtime_k3 = dict(
                combine_cute=combine_cute,
                reduced_cute=output_cute,
                topk_score_cute=score_cute,
                stream=k3_stream,
                topk_idx_cute=idx_cute,
            )

        k1_executor = compiled_k1.to(None)
        k2_executor = compiled_k2.to(None) if compiled_k2 is not None else None
        drain_executor = compiled_drain.to(None) if compiled_drain else None
        finalizer_executor = compiled_finalizer.to(None) if compiled_finalizer else None
        k3_executor = compiled_k3.to(None) if compiled_k3 is not None else None
        all_kernels_ready = time.monotonic()
        # Preserve per-layer graph/weight bindings; only the device/SM partition
        # is shared by sequential calls on this pooled workspace.
        green_resources = (
            None if fused_single_kernel else self._green_resources_for(spec)
        )
        network = execution.network
        transport_roles = network.compiled_roles() if network is not None else {}
        transport_kernels = tuple(
            k for group in transport_roles.values() for k in group
        )
        if network is not None:
            transport_kernels += (network._transport.compiled_dispatch_route_builder,)
        from moe_sm120_nvfp4_split.heuristic import FUSED_SINGLE_KERNEL_CO_RESERVE_SMS

        _xnuma_fwd_ctas = (
            int(execution.xnuma.layout.n_cross) * int(execution.xnuma.layout.fsplit)
            if (
                execution.xnuma is not None
                and not getattr(execution.xnuma, "is_bridge", False)
            )
            else 0
        )
        early_forwarder = bool(
            execution.xnuma is not None
            and getattr(execution.xnuma, "compiled_forwarder", None) is not None
            and (
                (
                    fused_single_kernel
                    and _xnuma_fwd_ctas <= FUSED_SINGLE_KERNEL_CO_RESERVE_SMS
                )
                or getattr(execution.xnuma, "is_bridge", False)
            )
        )
        early_fwd_compiled = (
            execution.xnuma.compiled_forwarder if early_forwarder else None
        )
        _xnuma_is_bridge = bool(
            execution.xnuma is not None
            and getattr(execution.xnuma, "is_bridge", False)
        )
        overlap_sender_default = not (
            execution.xnuma is not None
            and not _xnuma_is_bridge
            and int(execution.xnuma.layout.n_cross) >= 8
            and self.compile_bucket < 512
        )
        overlap_sender_env = os.environ.get("MEGAMOE_XNUMA_OVERLAP_SENDER", "").strip()
        overlap_sender = bool(
            execution.xnuma is not None
            and not _xnuma_is_bridge
            and execution.xnuma.layout.chunks > 0
            and not fused_single_kernel
            and (
                overlap_sender_default
                if not overlap_sender_env
                else overlap_sender_env != "0"
            )
        )
        overlap_sender_kernel = (
            execution.xnuma.compiled_sender
            if overlap_sender and execution.xnuma is not None
            else None
        )
        has_split_sender = bool(
            overlap_sender
            and execution.xnuma is not None
            and getattr(execution.xnuma, "has_split_sender", False)
        )
        overlap_sender_stage_kernel = (
            execution.xnuma.compiled_sender_stage
            if has_split_sender and execution.xnuma is not None
            else None
        )
        overlap_sender_pace_kernel = (
            execution.xnuma.compiled_sender_pace
            if has_split_sender and execution.xnuma is not None
            else None
        )
        xnuma_t0_pf = (
            (
                int(inputs.fc1_weight.data_ptr()),
                int(inputs.fc1_weight.numel() * inputs.fc1_weight.element_size()),
            )
            if execution.xnuma is not None
            else None
        )
        graph = NativeGreenContextGraph.capture(
            xnuma=execution.xnuma,
            early_forwarder=early_forwarder,
            overlap_sender=overlap_sender,
            xnuma_t0_pf=xnuma_t0_pf,
            xnuma_fused_k3_out_addr=xnuma_fused_k3_out_addr,
            skip_green_binding=fused_single_kernel,
            green_resources=green_resources,
            root_stream=root_stream,
            k1_stream=k1_stream,
            k2_stream=k2_stream,
            k1_executor=k1_executor,
            k2_executor=k2_executor,
            k2_drain_executor=drain_executor,
            k2_finalizer_executor=finalizer_executor,
            k3_executor=k3_executor,
            compiled_kernels=transport_kernels
            + tuple(
                k
                for k in (
                    compiled_k1,
                    compiled_k2,
                    compiled_drain,
                    compiled_finalizer,
                    compiled_k3,
                    early_fwd_compiled,
                    overlap_sender_kernel,
                    overlap_sender_stage_kernel,
                    overlap_sender_pace_kernel,
                )
                if k is not None
            ),
            compiled_role_owners={
                0: (compiled_k1, compiled_drain),
                1: (
                    compiled_k2,
                    early_fwd_compiled,
                    overlap_sender_kernel,
                    overlap_sender_stage_kernel,
                    overlap_sender_pace_kernel,
                ),
                **transport_roles,
            },
            launch_reset=network.begin if network is not None else None,
            launch_transport_end=network.end if network is not None else None,
            launch_k1=lambda: k1_executor(**runtime_k1),
            launch_k2=(
                (lambda: k2_executor(**runtime_k2))
                if k2_executor is not None
                else None
            ),
            launch_k2_drain=(
                (lambda: drain_executor(**runtime_drain))
                if drain_executor is not None
                else None
            ),
            launch_k2_finalizer=(
                (
                    lambda: finalizer_executor(
                        **dict(
                            runtime_finalizer,
                            stream=cuda.CUstream(
                                torch.cuda.current_stream().cuda_stream
                            ),
                        )
                    )
                )
                if finalizer_executor is not None
                else None
            ),
            # Used both for normal replay and insertion into an outer graph.
            launch_k3=(
                (
                    lambda: k3_executor(
                        **dict(
                            runtime_k3,
                            stream=cuda.CUstream(
                                torch.cuda.current_stream().cuda_stream
                            ),
                        )
                    )
                )
                if k3_executor is not None
                else None
            ),
            k1_sm_count=spec.kernel.k1_sms,
            k1_grid_clusters=k1_launch_clusters,
            k2_grid_clusters=k2_launch_clusters,
            k2_drain_grid_clusters=(
                k2_drain_launch_clusters if k2_drain_launch_clusters > 0 else None
            ),
        )
        graph_captured = time.monotonic()
        if os.environ.get("FLASHINFER_MEGAMOE_LOG_COMPILE_SPEC") == "1":
            print(
                "[FlashInfer MegaMoE frontend] "
                f"rank={self.config.rank} "
                f"bucket={self.compile_bucket} "
                f"k2_launch_ctas={k2_launch_clusters} "
                f"k2_drain_launch_ctas={k2_drain_launch_clusters} "
                f"layer={len(self.workspace._frontends)} "
                f"k12_compile={kernels_compiled - profile_start:.3f}s "
                f"k3_compile={all_kernels_ready - kernels_compiled:.3f}s "
                f"graph={graph_captured - all_kernels_ready:.3f}s "
                f"total={graph_captured - profile_start:.3f}s",
                flush=True,
            )
        self._barrier()
        self._compiled = _CompiledSplit(
            execution=execution,
            k1=compiled_k1,
            k2=compiled_k2,
            k2_drain=compiled_drain,
            k2_finalizer=compiled_finalizer,
            k3=compiled_k3,
            streams=(root_stream, k1_stream, k2_stream),
            graph=graph,
            runtime_k1=runtime_k1,
            runtime_k2=runtime_k2,
            runtime_k2_drain=runtime_drain,
            runtime_k2_finalizer=runtime_finalizer,
        )
        return self._compiled

    def _reset_execution(self, execution: _ExecutionBuffers) -> None:
        from moe_sm120_nvfp4_split.runtime import fused_fill

        kernel = execution.bundle.k1
        # MEGA_SPLIT_FUSED_RESET (default on): one fill kernel instead of one
        # memset node per region in front of K1.
        ops = []
        for name in self._LOCAL_RESET_REGIONS:
            if name not in kernel._local_offsets:
                continue
            offset = int(kernel._local_offsets[name])
            size = int(kernel._local_region_by_name[name].nbytes)
            ops.append((execution.local_workspace[offset : offset + size], 0))
        if "rank_combine_route_map" in kernel._local_offsets:
            name = "rank_combine_route_map"
            offset = int(kernel._local_offsets[name])
            size = int(kernel._local_region_by_name[name].nbytes)
            ops.append(
                (
                    execution.local_workspace[offset : offset + size].view(torch.int32),
                    -1,
                )
            )
        if ops and ops[0][0].is_cuda and fused_fill.enabled():
            fused_fill.launch_fused_fill(ops, torch.cuda.current_stream())
        else:
            for tensor, value in ops:
                tensor.fill_(value)
        if execution.rank_combine_ready is not None:
            # Shared by all layers using this bucket. A device increment also
            # advances on every outer-graph replay, unlike a captured fill_(n).
            execution.rank_combine_ready[-1, 0].add_(1)
        # The graph finalizer owns peer-written expert_recv_count and its
        # published sum. It clears both between two rank barriers; clearing
        # either here can erase an early peer's next-epoch dispatch write.
        if execution.green_trace is not None:
            execution.green_trace.zero_()

    def run(self, inputs: MegaMoESm120Nvfp4Inputs) -> torch.Tensor:
        compiled = self._ensure_compiled(inputs)
        # Caller reset -> launch_ready -> Green K1/K2/K3 -> launch_done. Keep
        # cache admission outside the Green graph's kernel-node rebinding.
        if compiled.execution.network is None:
            self._reset_execution(compiled.execution)
        compiled.graph.launch(torch.cuda.current_stream())
        return inputs.output

    def release(self) -> None:
        compiled = self._compiled
        if compiled is None:
            return
        ensure_not_capturing("NVFP4 workspace release")
        compiled.graph.close()
        self._compiled = None


def set_compile_tokens_per_rank(
    workspace: MegaMoESm120Nvfp4Workspace,
    compile_tokens_per_rank: int | None,
) -> None:
    workspace._compile_bucket = select_graph_compile_bucket(
        compile_tokens_per_rank,
        workspace.config.max_tokens_per_rank,
    )


def allocate_workspace(
    config: MegaMoESm120Nvfp4Config,
    *,
    control_group: Any = None,
) -> MegaMoESm120Nvfp4Workspace:
    config.validate()
    ensure_not_capturing("NVFP4 workspace allocation")
    # Plan every supported bucket before allocating the symmetric arena.
    # This preserves one offset table across tensors and avoids registration
    # or allocation during graph capture. Layers share this workspace.
    from types import SimpleNamespace

    from moe_sm120_nvfp4_split.runtime.gpu_topology import (
        discover_gpu_topology,
        gather_ep_transport_topology,
    )

    if _no_dist():
        topology = SimpleNamespace(
            same_numa_peer_count=0, cross_numa_peer_count=0, force_ibgda_peer_mask=0
        )
    else:
        topology = gather_ep_transport_topology(
            discover_gpu_topology(torch.cuda.current_device(), config.rank),
            ep_rank=config.rank,
            ep_control_group=control_group,
        )
    buckets = sorted(
        {
            config.max_tokens_per_rank,
            *(
                n
                for n in DECODE_GRAPH_COMPILE_BUCKETS
                if n <= config.max_tokens_per_rank
            ),
        }
    )
    from moe_sm120_nvfp4_split.runtime.green_context import query_sm_resource_info
    from flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl.knob_cache import (
        current_device_name,
        resolve_bucket_knobs,
        topology_key,
    )

    num_sms, sm_min_partition, sm_partition_alignment = query_sm_resource_info()
    topo_key = topology_key(
        world_size=config.world_size,
        same_numa_peers=int(getattr(topology, "same_numa_peer_count", 0)),
        cross_numa_peers=int(getattr(topology, "cross_numa_peer_count", 0)),
        num_sms=int(num_sms),
        sm_min_partition=int(sm_min_partition),
        sm_partition_alignment=int(sm_partition_alignment),
    )
    cached_knobs = resolve_bucket_knobs(
        buckets=buckets,
        device=current_device_name(),
        world_size=config.world_size,
        hidden=config.hidden,
        intermediate=config.intermediate,
        num_experts=config.num_total_experts,
        topk=config.num_topk,
        topology=topo_key,
        control_group=control_group,
        rank=config.rank,
    )
    split_buckets = plan_p2p_split_buckets(
        config, topology, buckets, cached_knobs=cached_knobs
    )
    planned = SimpleNamespace(
        config=config,
        _execution_plans={},
        _topology=topology,
        _green_resources={},
        _bucket_backends={bucket: "p2p_split" for bucket in split_buckets},
        _cached_knobs=cached_knobs,
    )
    from dataclasses import replace as _dc_replace

    size = config.max_tokens_per_rank
    scale_columns = round_up(ceil_div(config.hidden, 16), 4)
    input4_sizes = [
        size * config.hidden // 2,
        size * scale_columns,
        size * config.num_topk * 8,
        size * config.num_topk * 4,
    ]
    output_size = size * config.hidden * 2
    shared_co_bytes = size * config.num_topk * config.hidden * 2
    split_fsplits: list[int] = []
    split_modes: dict[int, tuple[bool, int, bool]] = {}
    push_buckets: list[int] = []
    non_gin_buckets: list[int] = []
    gin_buckets: list[int] = []
    for bucket in buckets:
        # Planning runs the frontend selection on a namespace that carries the
        # workspace fields it reads (config, topology, plans, backends).
        frontend = MegaMoESm120Nvfp4Frontend(
            cast(MegaMoESm120Nvfp4Workspace, planned),
            compile_bucket=bucket,
            control_group=control_group,
        )
        spec, bundle = frontend._ensure_plan(bucket)
        if bucket in split_buckets and not _p2p_split_plan_supported(spec, bundle):
            # The xnuma forwarder needs the 8-warp K2 and per-slot combine.
            split_buckets.discard(bucket)
            del planned._bucket_backends[bucket]
            del planned._execution_plans[bucket]
            spec, bundle = frontend._ensure_plan(bucket)
        if bucket in split_buckets:
            split_fsplits.append(spec.kernel.xnuma_fsplit)
            split_modes[bucket] = (
                _xnuma_pack(spec.kernel),
                _xnuma_chunks(spec.kernel),
                _xnuma_owner_combine(config, spec.kernel, bucket),
            )
            non_gin_buckets.append(bucket)
        elif spec.kernel.comm_backend == "gin":
            gin_buckets.append(bucket)
        else:
            non_gin_buckets.append(bucket)
        if (
            getattr(spec.kernel, "push_dispatch", False)
            and spec.kernel.kernel_comm_backend == "p2p_direct"
            and not _no_dist()
        ):
            push_buckets.append(bucket)

    # Reserve a uniform prefix for rank_combine_route_count across all non-gin
    # buckets sharing one shared_workspace so src_token_topk_idx of non-RLC or
    # smaller buckets never overlaps any RLC bucket's rank_combine_route_count.
    max_rc_bytes = max(
        (
            planned._execution_plans[b][1].k1._shared_region_by_name[
                "rank_combine_route_count"
            ].nbytes
            for b in non_gin_buckets
            if "rank_combine_route_count"
            in planned._execution_plans[b][1].k1._shared_region_by_name
        ),
        default=0,
    )
    if max_rc_bytes > 0:
        for b in non_gin_buckets:
            spec, bundle = planned._execution_plans[b]
            for kern in (
                bundle.k1,
                bundle.k2,
                getattr(bundle, "k2_drain", None),
                getattr(bundle, "k2_finalizer", None),
            ):
                if kern is not None and hasattr(
                    kern, "reserve_shared_route_count_bytes"
                ):
                    kern.reserve_shared_route_count_bytes(max_rc_bytes)
            new_shared_bytes = bundle.k1.get_workspace_sizes()[1]
            if new_shared_bytes != bundle.shared_workspace_bytes:
                planned._execution_plans[b] = (
                    spec,
                    _dc_replace(bundle, shared_workspace_bytes=new_shared_bytes),
                )

    def page(n):
        return (n + 4095) // 4096 * 4096

    # Push dispatch: world shadows of the input span (x | x_scale | topk ids |
    # topk weights) right after it, each with the span's layout; source s's
    # rows land at x + (s + 1) * stride on the owner.
    push_stride = sum(page(n) for n in input4_sizes) if push_buckets else 0
    max_shared_ws_bytes = max(
        (planned._execution_plans[b][1].shared_workspace_bytes for b in non_gin_buckets),
        default=0,
    )
    # Segment 0 allocation order:
    #   [x, x_scale, topk_ids, topk_weights, (push_shadow), shared_combine_output] <-- shadowed prefix
    #   [output, shared_shared_workspace, per-bucket rcr (non-gin), gin lazy buffers] <-- unshadowed tail
    prefix_sizes = list(input4_sizes)
    if push_buckets:
        prefix_sizes.append(config.world_size * push_stride)
    inputs_and_push_bytes = sum(page(n) for n in prefix_sizes)
    sizes = list(prefix_sizes) + [shared_co_bytes, output_size]
    if max_shared_ws_bytes > 0:
        sizes.append(max_shared_ws_bytes)
    for b in sorted(non_gin_buckets):
        if planned._execution_plans[b][0].kernel.rank_local_combine:
            sizes.append((b + 1) * config.world_size * 4)
    for b in sorted(gin_buckets):
        spec, bundle = planned._execution_plans[b]
        sizes.append(bundle.shared_workspace_bytes)
        if spec.kernel.rank_local_combine:
            sizes.append((b + 1) * config.world_size * 4)
    capacity = sum(page(n) for n in sizes)
    shadow = region = None
    shadow_bytes = reserved_bytes = 0
    bridge_p2p = False
    bridge_probe = False
    bridge_offsets: dict[int, int] = {}
    if split_buckets:
        from moe_sm120_nvfp4_split.transport.shadow import ShadowLayout
        from moe_sm120_nvfp4_split.transport.xnuma_layout import (
            XnumaLayout,
            select_xnuma_compact_shadow_co,
            select_xnuma_direct_ret,
            select_xnuma_tile_fwd,
        )

        shadow = ShadowLayout.from_topology(topology, config.rank)
        xnuma_fsplit = _uniform_xnuma_fsplit(split_fsplits)
        # One control-region placement for every p2p_split bucket: commit
        # words are cumulative signal-adds keyed by address.
        split_modes = _uniform_xnuma_modes(
            {b: split_modes[b] for b in split_buckets},
            shadow.num_cross,
            config.local_experts,
        )
        any_rlc = any(
            bool(planned._execution_plans[b][0].kernel.rank_local_combine)
            for b in split_buckets
        )
        if any_rlc:
            # XnumaLayout rlc and ocomb regions are mutually exclusive on one
            # shared control region; suppress ocomb when any bucket uses RLC.
            split_modes = {
                b: (p, c, False) for b, (p, c, _o) in split_modes.items()
            }
        any_pack = any(mode[0] for mode in split_modes.values())
        any_ocomb = any(mode[2] for mode in split_modes.values())
        bucket_tile_fwd = {
            b: select_xnuma_tile_fwd(
                config.world_size,
                b,
                rlc=bool(planned._execution_plans[b][0].kernel.rank_local_combine),
                ocomb=split_modes[b][2],
            )
            for b in split_buckets
        }
        all_tile_fwd = all(bucket_tile_fwd.values())
        any_non_ocomb_tile_fwd = any(
            bucket_tile_fwd[b] for b in split_buckets if not split_modes[b][2]
        )
        any_plain = any(
            not bucket_tile_fwd[b] and not split_modes[b][2] for b in split_buckets
        )
        region_tile_fwd = (all_tile_fwd or any_non_ocomb_tile_fwd) and not any_plain
        region_direct_ret = select_xnuma_direct_ret(
            tile_fwd=all_tile_fwd, rlc=any_rlc, ocomb=any_ocomb, pack=any_pack
        )
        region_fp8_combine = (
            _xnuma_fp8_combine_enabled()
            and any_rlc
            and (not region_direct_ret)
            and (config.hidden % 32 == 0)
        )
        min_ret_stride = 0
        min_stage_stride = 0
        if any_rlc and not region_direct_ret:
            for b in split_buckets:
                if planned._execution_plans[b][0].kernel.rank_local_combine:
                    continue
                if region_direct_ret:
                    continue
                b_pack, b_chunks, b_oc = split_modes[b]
                b_layout = XnumaLayout(
                    fsplit=xnuma_fsplit,
                    world=config.world_size,
                    n_cross=shadow.num_cross,
                    experts_per_rank=config.local_experts,
                    tokens_per_rank=b,
                    topk=config.num_topk,
                    hidden=config.hidden,
                    pack=b_pack,
                    chunks=b_chunks,
                    rlc=False,
                    ocomb=b_oc,
                    tile_fwd=bucket_tile_fwd[b],
                    direct_ret=False,
                    fp8_combine=False,
                )
                if b_layout.ret_stride > min_ret_stride:
                    min_ret_stride = b_layout.ret_stride
                if b_layout.stage_stride > min_stage_stride:
                    min_stage_stride = b_layout.stage_stride
        region = XnumaLayout(
            fsplit=xnuma_fsplit,
            world=config.world_size,
            n_cross=shadow.num_cross,
            experts_per_rank=config.local_experts,
            tokens_per_rank=max(split_buckets),
            topk=config.num_topk,
            hidden=config.hidden,
            pack=any_pack,
            chunks=max(mode[1] for mode in split_modes.values()),
            rlc=any_rlc,
            ocomb=any_ocomb,
            tile_fwd=region_tile_fwd,
            direct_ret=region_direct_ret,
            fp8_combine=region_fp8_combine,
            min_ret_stride=min_ret_stride,
            min_stage_stride=min_stage_stride,
        )
        bridge_mode = _xnuma_bridge_p2p_mode(True)
        bridge_eligible = _is_single_node_symmetric_2numa(topology, shadow)
        if bridge_mode == "force":
            from moe_sm120_nvfp4_split.transport.xnuma_bridge import XnumaBridgeLayout

            bridge_p2p = True
            bridge_cursor = 0
            for bucket in sorted(split_buckets):
                spec, _ = planned._execution_plans[bucket]
                if spec.kernel.rank_local_combine:
                    continue
                b_layout = XnumaBridgeLayout(
                    world=config.world_size,
                    n_cross=shadow.num_cross,
                    experts_per_rank=config.local_experts,
                    tokens_per_rank=bucket,
                    topk=config.num_topk,
                    hidden=config.hidden,
                )
                bridge_offsets[bucket] = bridge_cursor
                bridge_cursor += page(b_layout.reserved_bytes)
            reserved_bytes = bridge_cursor
        else:
            reserved_bytes = region.reserved_bytes
            if bridge_mode == "auto" and bridge_eligible:
                from moe_sm120_nvfp4_split.transport.xnuma_bridge import (
                    XnumaBridgeLayout,
                )

                bridge_max_tokens = _xnuma_bridge_max_tokens()
                bridge_cursor = page(reserved_bytes)
                for bucket in sorted(split_buckets):
                    spec, _ = planned._execution_plans[bucket]
                    if (
                        bucket <= bridge_max_tokens
                        and not spec.kernel.rank_local_combine
                    ):
                        b_layout = XnumaBridgeLayout(
                            world=config.world_size,
                            n_cross=shadow.num_cross,
                            experts_per_rank=config.local_experts,
                            tokens_per_rank=bucket,
                            topk=config.num_topk,
                            hidden=config.hidden,
                        )
                        bridge_offsets[bucket] = bridge_cursor
                        bridge_cursor += page(b_layout.reserved_bytes)
                if bridge_offsets:
                    reserved_bytes = bridge_cursor
                    bridge_probe = True
        # P0-2 compact shadow segment: cover ONLY staged inputs, optional
        # push_shadow, and the cross-NUMA combine_output prefix ([T, 1, H] for
        # compact RLC, [T, K, H] for non-RLC); output, shared_workspace, and
        # rank_combine_ready remain unshadowed.
        compact_shadow_co = select_xnuma_compact_shadow_co(rlc=any_rlc) and not bridge_p2p
        max_rlc_T = max(
            (
                b
                for b in split_buckets
                if planned._execution_plans[b][0].kernel.rank_local_combine
            ),
            default=0,
        )
        max_non_rlc_T = max(
            (
                b
                for b in split_buckets
                if not planned._execution_plans[b][0].kernel.rank_local_combine
            ),
            default=0,
        )
        shadow_co_bytes = max(
            max_rlc_T * (1 if compact_shadow_co else config.num_topk) * config.hidden * 2,
            max_non_rlc_T * config.num_topk * config.hidden * 2,
        )
        shadow_bytes = page(inputs_and_push_bytes + shadow_co_bytes)
    session = (
        None
        if _no_dist()
        else PeerMemorySession(
            config.rank,
            config.world_size,
            capacity,
            control_group,
            network_peer_mask=topology.force_ibgda_peer_mask,
            shadow=shadow,
            shadow_bytes=shadow_bytes,
            reserved_bytes=reserved_bytes,
            bridge_p2p=bridge_p2p,
            bridge_probe=bridge_probe,
        )
    )
    roots: list[torch.Tensor] = []
    x, root = sym_byte_view(
        (config.max_tokens_per_rank, config.hidden // 2),
        ACTIVATION_DTYPE,
        session=session,
    )
    roots.append(root)
    scale_columns = round_up(ceil_div(config.hidden, 16), 4)
    x_scale, root = sym_byte_view(
        (config.max_tokens_per_rank, scale_columns), SCALE_DTYPE, session=session
    )
    roots.append(root)
    topk_ids = sym_zeros(
        (config.max_tokens_per_rank, config.num_topk), torch.int64, session=session
    )
    topk_ids.fill_(-1)
    roots.append(topk_ids)
    topk_weights = sym_zeros(
        (config.max_tokens_per_rank, config.num_topk), torch.float32, session=session
    )
    roots.append(topk_weights)
    push_shadow = None
    if push_buckets:
        push_shadow = sym_zeros(
            (config.world_size * push_stride,), torch.uint8, session=session
        )
        roots.append(push_shadow)
        stride = int(push_shadow.data_ptr()) - int(x.data_ptr())
        span_end = int(topk_weights.data_ptr()) + topk_weights.numel() * 4
        if stride != push_stride or span_end - int(x.data_ptr()) > stride:
            raise RuntimeError("push dispatch shadow must follow the input span")
        from moe_sm120_nvfp4_split.token_comm import PushDispatchConfig

        for bucket in push_buckets:
            tc = planned._execution_plans[bucket][1].k1.token_comm
            mask = tc.barrier_peer_mask & ~(1 << config.rank)
            peers = tuple(r for r in range(config.world_size) if (mask >> r) & 1)
            if peers:
                tc.push = PushDispatchConfig(stride=stride, peers=peers, peer_mask=mask)
    # Shared combine_output inside the shadowed prefix, followed by unshadowed
    # output, shared_workspace, and per-bucket rank_combine_ready.
    shared_co, co_root = sym_byte_view(
        (config.max_tokens_per_rank, config.num_topk, config.hidden),
        torch.bfloat16,
        session=session,
    )
    roots.append(co_root)
    if split_buckets and session is not None:
        co_off = int(shared_co.data_ptr()) - int(session.arena.data_ptr())
        if co_off + shadow_co_bytes > session.shadow_limit:
            raise RuntimeError(
                f"p2p_split shadow combine prefix exceeds shadow_limit "
                f"({co_off + shadow_co_bytes} > {session.shadow_limit})"
            )
    output, root = sym_byte_view(
        (config.max_tokens_per_rank, config.hidden), torch.bfloat16, session=session
    )
    roots.append(root)
    shared_sw = (
        sym_zeros((max_shared_ws_bytes,), torch.uint8, session=session)
        if max_shared_ws_bytes > 0
        else None
    )
    if shared_sw is not None:
        roots.append(shared_sw)
    split_buffers = {}
    for bucket in sorted(non_gin_buckets):
        spec, bundle = planned._execution_plans[bucket]
        rank_combine_ready = None
        if spec.kernel.rank_local_combine:
            rank_combine_ready = sym_zeros(
                (bucket + 1, config.world_size), torch.int32, session=session
            )
            roots.append(rank_combine_ready)
        b_co = shared_co[:bucket]
        b_sw = (
            shared_sw[: bundle.shared_workspace_bytes]
            if shared_sw is not None
            else sym_zeros((0,), torch.uint8, session=None)
        )
        if session is not None:
            b_co._mega_peer_session = session
            b_sw._mega_peer_session = session
        split_buffers[bucket] = (b_co, b_sw, rank_combine_ready)
    epilogue_args = tuple(
        torch.ones((config.local_experts,), dtype=torch.float32, device="cuda")
        for _ in range(3)
    )
    workspace = MegaMoESm120Nvfp4Workspace(
        config=config,
        x=x,
        x_scale=x_scale,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output=output,
        fc1_alpha=epilogue_args[0],
        fc2_alpha=epilogue_args[1],
        fc1_norm_const=epilogue_args[2],
        _sym_roots=roots,
        _comm_session=session,
        _execution_plans=planned._execution_plans,
        _green_resources=planned._green_resources,
        _topology=topology,
        _control_group=control_group,
        _compile_bucket=config.max_tokens_per_rank,
        _bucket_backends=planned._bucket_backends,
        _split_buffers=split_buffers,
        _shared_combine_output=shared_co,
        _shared_shared_workspace=shared_sw,
        _xnuma_region=region,
        _xnuma_epoch=(
            torch.zeros((1,), dtype=torch.int64, device="cuda")
            if split_buckets
            else None
        ),
        _xnuma_fsplit=xnuma_fsplit if split_buckets else 2,
        _xnuma_modes=dict(split_modes) if split_buckets else {},
        _xnuma_bridge_offsets=bridge_offsets,
        _cached_knobs=cached_knobs,
    )
    return workspace


def _xnuma_pack(kernel_config) -> bool:
    """p2p_split packed dispatch (MEGAMOE_XNUMA_PACK=0|1 overrides the config)."""
    env = os.environ.get("MEGAMOE_XNUMA_PACK", "")
    if env in ("0", "1"):
        return env == "1"
    return bool(getattr(kernel_config, "xnuma_pack", False))


def _xnuma_chunks(kernel_config) -> int:
    """p2p_split chunked dispatch chunk count (0 = off): MEGAMOE_XNUMA_CHUNKS
    overrides the selected config (table knob / heuristic default)."""
    env = os.environ.get("MEGAMOE_XNUMA_CHUNKS", "").strip()
    chunks = int(env) if env else int(getattr(kernel_config, "xnuma_chunks", 0) or 0)
    return max(chunks, 0)


def _xnuma_owner_combine(config, kernel_config, bucket: int) -> bool:
    """p2p_split forwarder-side owner combine: MEGAMOE_XNUMA_OWNER_COMBINE=0|1,
    else ``heuristic.select_xnuma_owner_combine`` (owner_bf16, TP1 and no
    rank-local combine, as in the standalone runner)."""
    from moe_sm120_nvfp4_split.heuristic import select_xnuma_owner_combine
    from moe_sm120_nvfp4_split.runtime.green_context import query_sm_resource_info

    eligible = (
        config.tensor_parallel_size == 1
        and not kernel_config.rank_local_combine
    )
    env = os.environ.get("MEGAMOE_XNUMA_OWNER_COMBINE", "")
    if env in ("0", "1"):
        if env == "1" and not eligible:
            raise ValueError(
                "MEGAMOE_XNUMA_OWNER_COMBINE=1 needs TP1 and rank_local_combine off"
            )
        return env == "1"
    if not eligible:
        return False
    num_sms = query_sm_resource_info()[0]
    return select_xnuma_owner_combine(
        bucket,
        config.world_size,
        signature=(
            config.hidden,
            2 * config.intermediate // config.tensor_parallel_size,
            config.num_topk,
            config.num_total_experts,
        ),
        num_sms=num_sms,
    )


def _uniform_xnuma_modes(modes, n_cross: int, experts_per_rank: int):
    """Make the p2p_split buckets' dispatch modes fit one shared control region.

    All buckets of a workspace share one region placement (commit words keep
    fixed addresses), so packed and chunked dispatch cannot both appear, and
    every chunked bucket must use the same chunk count. On a conflict the
    chunked dispatch is dropped (span / packed dispatch, the previous
    behaviour); owner combine composes with either."""
    from moe_sm120_nvfp4_split.transport.xnuma_layout import max_chunks

    limit = max_chunks(n_cross, experts_per_rank)
    modes = {b: (p, min(c, limit) if c else 0, o) for b, (p, c, o) in modes.items()}
    chunk_counts = {c for _, c, _ in modes.values() if c}
    if len(chunk_counts) > 1 or (chunk_counts and any(p for p, _, _ in modes.values())):
        modes = {b: (p, 0, o) for b, (p, _, o) in modes.items()}
    return {b: (p and not c, c, o) for b, (p, c, o) in modes.items()}


def _uniform_xnuma_fsplit(selected: list[int]) -> int:
    """One forwarder split for all p2p_split buckets of a workspace.

    The buckets share one epoch and cumulative commit words, and the scatter
    waits for ``fsplit * epoch`` commits, so every call must commit the same
    number of forwarder CTAs. Take the value most buckets selected (ties: the
    larger); ``MEGAMOE_XNUMA_FSPLIT`` overrides it (diagnostics).
    """
    override = os.environ.get("MEGAMOE_XNUMA_FSPLIT")
    if override is not None:
        return int(override)
    if not selected:
        return 2
    return max(set(selected), key=lambda value: (selected.count(value), value))


def _frontend_graph_cache_key(transformed_weights, output, bucket):
    return tuple(
        tensor.data_ptr() for pair in transformed_weights for tensor in pair
    ) + (output.data_ptr(), bucket)


def run_split_mega_moe(
    workspace: MegaMoESm120Nvfp4Workspace,
    transformed_weights: TransformedWeights,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if workspace._destroyed:
        raise RuntimeError("NVFP4 workspace has been destroyed")
    (fc1_weight, fc1_scale), (fc2_weight, fc2_scale) = transformed_weights
    graph_output = workspace.output if output is None else output
    weight_key = _frontend_graph_cache_key(
        transformed_weights, graph_output, workspace._compile_bucket
    )
    frontend = workspace._frontends.get(weight_key)
    if frontend is None:
        frontend = MegaMoESm120Nvfp4Frontend(
            workspace,
            compile_bucket=workspace._compile_bucket,
            control_group=workspace._control_group,
        )
        workspace._frontends[weight_key] = frontend
    inputs = MegaMoESm120Nvfp4Inputs(
        activation=workspace.x[: workspace._compile_bucket],
        activation_scale=workspace.x_scale[: workspace._compile_bucket],
        topk_ids=workspace.topk_ids[: workspace._compile_bucket],
        topk_weights=workspace.topk_weights[: workspace._compile_bucket],
        fc1_weight=fc1_weight,
        fc1_weight_scale=fc1_scale,
        fc2_weight=fc2_weight,
        fc2_weight_scale=fc2_scale,
        output=graph_output[: workspace._compile_bucket],
    )
    return frontend.run(inputs)


__all__ = [
    "DECODE_GRAPH_COMPILE_BUCKETS",
    "MegaMoESm120Nvfp4Config",
    "MegaMoESm120Nvfp4Inputs",
    "MegaMoESm120Nvfp4Workspace",
    "allocate_workspace",
    "run_split_mega_moe",
    "select_graph_compile_bucket",
    "set_compile_tokens_per_rank",
]
