"""Framework runtime for the SM120 MXFP4 x MXFP8 split MegaMoE kernels."""

from __future__ import annotations

import dataclasses
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch

from flashinfer.moe_ep.shims.sm120.split_cutedsl.comm import (
    _no_dist,
    close_session,
    compute_peer_offsets,
    create_session,
    ensure_not_capturing,
    page_bytes,
    sym_byte_view,
    sym_zeros,
)
from flashinfer.moe_ep.shims.sm120.split_cutedsl.staging import ACTIVATION_DTYPE
from flashinfer.moe_ep.shims.sm120.split_cutedsl.weights import (
    SCALE_DTYPE,
    TransformedWeights,
    ceil_div,
    round_up,
)

DECODE_GRAPH_COMPILE_BUCKETS = (
    7,
    16,
    32,
    64,
    128,
    168,
    256,
    320,
    384,
    512,
    1024,
    2048,
    4096,
)
_WARNED_DECODE_CAPACITY_FALLBACKS: set[int] = set()

COMM_BACKENDS = ("p2p_direct", "p2p_split")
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


def workspace_compile_buckets(workspace_capacity: int) -> tuple[int, ...]:
    """Every compile bucket a workspace of this capacity can select."""

    return tuple(
        sorted(
            {
                workspace_capacity,
                *(b for b in DECODE_GRAPH_COMPILE_BUCKETS if b <= workspace_capacity),
            }
        )
    )


def local_ep_topology(world_size: int) -> Any:
    """Topology of a single-process EP world (no peers)."""

    return SimpleNamespace(
        peers=(),
        same_numa_peer_count=world_size - 1,
        cross_numa_peer_count=0,
        force_ibgda_peer_mask=0,
    )


def discover_ep_topology(rank: int, world_size: int, control_group: Any) -> Any:
    """Gather every EP rank's PCI/NUMA identity (collective for EP > 1)."""

    if _no_dist() or world_size == 1:
        return local_ep_topology(world_size)
    from moe_sm120_mxfp4mxfp8_split.runtime.gpu_topology import (
        discover_gpu_topology,
        gather_ep_transport_topology,
    )

    topology = gather_ep_transport_topology(
        discover_gpu_topology(torch.cuda.current_device(), rank),
        ep_rank=rank,
        ep_control_group=control_group,
    )
    if len(topology.peers) != world_size:
        raise RuntimeError(
            f"EP topology has {len(topology.peers)} ranks, expected {world_size}"
        )
    return topology


def select_comm_backend(config: "MegaMoESm120W4A8Config", topology: Any) -> str:
    """Transport for an EP world: ``p2p_direct`` or ``p2p_split``.

    Same-NUMA worlds use direct P2P (NCCL LSA). A world spanning NUMA nodes
    has no P2P mapping between them, so it uses ``p2p_split``: same-NUMA peers
    stay direct and every cross-NUMA peer is served through a local shadow
    segment synchronized over NCCL GIN. The optional ``comm_backend`` knob may
    only confirm the backend that the discovered topology admits.

    Hosts whose cross-socket P2P stays fast with every GPU storing at once can
    run one P2P domain per host: ``MEGAMOE_P2P_DOMAIN=host`` (same value on
    every rank) makes the discovered topology a single domain, so such a world
    has no cross-NUMA peers and uses ``p2p_direct`` over all of them (the
    session then maps every pair through NCCL LSA). Not a default: on RTX 6000D
    hosts measured so far concurrent cross-switch stores collapse to ~1 GB/s
    and EP8 p2p_direct over both sockets is slower than ``p2p_split``.
    """

    requested = (config.knobs or {}).get("comm_backend")
    if requested is not None and requested not in COMM_BACKENDS:
        raise ValueError(
            f"unsupported SM120 W4A8 comm_backend {requested!r}; "
            f"expected one of {COMM_BACKENDS}"
        )
    if not topology.cross_numa_peer_count:
        if requested == "p2p_split":
            raise ValueError("p2p_split needs cross-NUMA EP peers")
        return "p2p_direct"
    if requested == "p2p_direct":
        raise ValueError(
            "this EP world spans NUMA nodes without P2P between them; "
            "use comm_backend='p2p_split' (the default for this topology), or "
            "set MEGAMOE_P2P_DOMAIN=host on every rank when every cross-socket "
            "pair is P2P-mapped and fast (one P2P domain per host)"
        )
    from moe_sm120_mxfp4mxfp8_split.transport.nccl.shadow import ShadowLayout
    from moe_sm120_mxfp4mxfp8_split.tuned_table import SPLIT_MAX_EXPERTS_PER_RANK

    if config.local_experts > SPLIT_MAX_EXPERTS_PER_RANK:
        raise ValueError(
            "p2p_split supports at most "
            f"{SPLIT_MAX_EXPERTS_PER_RANK} experts per rank, got "
            f"{config.local_experts}"
        )
    ShadowLayout.from_topology(topology, config.rank)
    return "p2p_split"


def _env_switch(name: str) -> bool | None:
    """``name=0|1`` (diagnostic override, same value on every rank) or None."""

    value = os.environ.get(name, "").strip()
    if value in ("", "auto"):
        return None
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: expected 0 or 1")
    return value == "1"


def select_xnuma_options(
    config: "MegaMoESm120W4A8Config",
    bucket: int,
    spec: Any,
    bundle: Any,
    n_cross: int,
    num_sms: int,
) -> tuple[int, bool]:
    """``p2p_split`` cross-NUMA options of one compile bucket:
    ``(chunks, owner_combine)``.

    * ``chunks``: chunked dispatch (records first with their own commit, then
      the routed rows in expert-ordered chunks); vendored default
      ``heuristic.select_xnuma_chunks`` (EP8 128..256 tokens per rank;
      larger buckets keep the span dispatch, see
      ``heuristic.XNUMA_CHUNKS_MAX_TOKENS``),
      ``MEGAMOE_XNUMA_CHUNKS=N`` overrides (0 = off). Needs the token-strided
      K1 pull and ``hidden % 1024 == 0``; otherwise the span dispatch is kept.
    * ``owner_combine``: forwarder-side owner combine (one BF16 partial per
      (token, cross-NUMA owner); owner-grouped BF16 output, the same contract
      as ``rank_local_combine``); vendored default
      ``heuristic.select_xnuma_owner_combine`` (gated 110-SM DSv4.1 / GLM-5.3
      decode anchors), ``MEGAMOE_XNUMA_OWNER_COMBINE=0|1`` overrides. Needs
      TP1, no K2-side rank-local combine and ``hidden % 512 == 0``.

    Every rank derives the same options from the same inputs (the control
    region and its commit words are planned from them).
    """

    from moe_sm120_mxfp4mxfp8_split.heuristic import (
        select_xnuma_chunks,
        select_xnuma_owner_combine,
    )
    from moe_sm120_mxfp4mxfp8_split.transport.xnuma_layout import (
        SENDER_THREADS,
        max_chunks,
    )

    experts = config.local_experts
    forced = os.environ.get("MEGAMOE_XNUMA_CHUNKS", "").strip()
    if forced:
        chunks = int(forced)
        chunks = min(chunks, max_chunks(n_cross, experts)) if chunks > 0 else 0
    else:
        chunks = select_xnuma_chunks(bucket, config.world_size, n_cross, experts)
    if chunks and (
        bundle.k1.token_comm.dispatch_pull_mode != "token_strided"
        or (config.hidden // 8) % SENDER_THREADS
    ):
        if forced:
            raise ValueError(
                "MEGAMOE_XNUMA_CHUNKS needs the token-strided K1 pull and "
                f"hidden % {8 * SENDER_THREADS} == 0 (bucket {bucket})"
            )
        chunks = 0

    problem = spec.problem
    owner_combine = _env_switch("MEGAMOE_XNUMA_OWNER_COMBINE")
    forced_combine = owner_combine is not None
    if owner_combine is None:
        owner_combine = select_xnuma_owner_combine(
            bucket,
            config.world_size,
            signature=(
                problem.hidden,
                problem.intermediate,
                problem.num_topk,
                problem.num_total_experts,
            ),
            num_sms=num_sms,
        )
    if owner_combine and (
        spec.kernel.rank_local_combine
        or config.tensor_parallel_size != 1
        or (config.hidden * 2 // 8) % 128
    ):
        if forced_combine:
            raise ValueError(
                "MEGAMOE_XNUMA_OWNER_COMBINE=1 needs TP1, rank_local_combine off "
                f"and hidden % 512 == 0 (bucket {bucket})"
            )
        owner_combine = False
    return chunks, bool(owner_combine)


def select_xnuma_record_flags(
    config: Any,
    bucket: int,
    chunks: int,
    n_cross: int | None = None,
) -> bool:
    """``p2p_split`` flagged dispatch records (``XnumaLayout.rflags``):
    follows vendored ``heuristic.select_xnuma_record_flags`` by default.
    ``MEGAMOE_XNUMA_RECORD_FLAGS=0|1`` overrides."""

    override = _env_switch("MEGAMOE_XNUMA_RECORD_FLAGS")
    if override is not None:
        return bool(override)
    from moe_sm120_mxfp4mxfp8_split.heuristic import (
        select_xnuma_record_flags as select,
    )

    return bool(select(bucket, config.world_size, chunks, n_cross=n_cross))


def select_xnuma_early_forwarder(
    kernel_config: Any,
    tokens_per_rank: int | None = None,
    n_cross: int | None = None,
) -> bool:
    """``p2p_split`` forwarder placement: forked at graph start on K2's Green
    Context (vendored ``heuristic.select_xnuma_early_forwarder``) instead of
    after K1. ``MEGAMOE_XNUMA_FWD_CTX=k2|after_k1`` overrides (diagnostic)."""

    env = os.environ.get("MEGAMOE_XNUMA_FWD_CTX", "").strip()
    if env:
        if env not in ("k2", "after_k1"):
            raise ValueError(f"MEGAMOE_XNUMA_FWD_CTX={env!r}: expected k2 or after_k1")
        return env == "k2"
    from moe_sm120_mxfp4mxfp8_split.heuristic import (
        select_xnuma_early_forwarder as select,
    )

    return bool(select(kernel_config, tokens_per_rank=tokens_per_rank, n_cross=n_cross))


def select_graph_compile_bucket(
    requested_tokens_per_rank: int | None,
    workspace_capacity: int,
) -> int:
    """Map a collective graph row count to a kernel specialization.

    Keep fine-grained decode buckets and sparse medium/prefill buckets. The
    workspace capacity remains the final fallback and is never exceeded.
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
        and requested_tokens_per_rank < workspace_capacity
        and requested_tokens_per_rank > DECODE_GRAPH_COMPILE_BUCKETS[-1]
        and workspace_capacity not in _WARNED_DECODE_CAPACITY_FALLBACKS
    ):
        _WARNED_DECODE_CAPACITY_FALLBACKS.add(workspace_capacity)
        warnings.warn(
            "SM120 W4A8 MegaMoE compile request "
            f"({requested_tokens_per_rank} rows) exceeds the largest dedicated "
            f"graph bucket ({DECODE_GRAPH_COMPILE_BUCKETS[-1]}); "
            f"falling back to workspace capacity ({workspace_capacity}). "
            "Padding and the selected kernel heuristic may affect performance.",
            RuntimeWarning,
            stacklevel=2,
        )
    return selected


@dataclass(frozen=True)
class MegaMoESm120W4A8Config:
    rank: int
    world_size: int
    max_tokens_per_rank: int
    num_topk: int
    num_total_experts: int
    hidden: int
    intermediate: int
    gate_up_clamp: float | None = None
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


@dataclass
class MegaMoESm120W4A8Inputs:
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
    rank_combine_ready: torch.Tensor | None
    epilogue_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    green_trace: torch.Tensor | None = None
    xnuma: Any = None


@dataclass
class _ExecutionBuffers:
    bundle: Any
    spec: Any
    local_workspace: torch.Tensor
    shared_workspace: torch.Tensor
    combine_output: torch.Tensor
    rank_combine_ready: torch.Tensor | None
    epilogue_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    green_trace: torch.Tensor | None = None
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
    graph_owns_epoch_reset: bool


@dataclass
class MegaMoESm120W4A8Workspace:
    config: MegaMoESm120W4A8Config
    x: torch.Tensor
    x_scale: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    output: torch.Tensor
    _sym_roots: list[torch.Tensor] = field(default_factory=list)
    _control_group: Any = None
    # NCCL symmetric-memory session (None for single-rank workspaces) and
    # the EP transport derived from the discovered PCI/NUMA topology.
    _comm_session: Any = None
    _topology: Any = None
    _comm_backend: str = "p2p_direct"
    _cached_knobs: dict[int, dict[str, Any]] = field(default_factory=dict)
    # bucket -> (combine_output, shared_workspace, rank_combine_ready),
    # suballocated from the session arena in one collective order.
    _symmetric_buffers: dict[int, tuple[Any, Any, Any]] = field(default_factory=dict)
    # p2p_split: control-region layout and device epoch shared by every
    # bucket's cross-NUMA transport, and each bucket's (chunks, owner_combine).
    _xnuma_region: Any = None
    _xnuma_epoch: Any = None
    _xnuma_options: dict[int, tuple[int, bool]] = field(default_factory=dict)
    _xnuma_rflags: dict[int, bool] = field(default_factory=dict)
    _xnuma_bridge_offsets: dict[int, int] = field(default_factory=dict)
    _capture_streams: Any = None
    _shared_local_workspace: torch.Tensor | None = None
    _shared_combine_output: torch.Tensor | None = None
    _shared_shared_workspace: torch.Tensor | None = None
    _storages: dict[int, _ExecutionStorage] = field(default_factory=dict)
    _execution_plans: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    _compiled_k12: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    _executions: dict[int, _ExecutionBuffers] = field(default_factory=dict)
    _compile_bucket: int = 0
    _frontends: dict[tuple[int, ...], "MegaMoESm120W4A8Frontend"] = field(
        default_factory=dict
    )
    _staged_tokens: int = 0
    _destroyed: bool = False

    def _has_prepared_frontend(
        self,
        transformed_weights: TransformedWeights,
        output: torch.Tensor,
    ) -> bool:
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
        self._executions.clear()
        self._compiled_k12.clear()
        self._execution_plans.clear()
        self._storages.clear()
        self._shared_local_workspace = None
        self._shared_combine_output = None
        self._shared_shared_workspace = None
        self._symmetric_buffers.clear()
        self._sym_roots.clear()
        # Suballocations share one arena. Closing the session deregisters it
        # and destroys the EP communicator; PyTorch storage ownership controls
        # the final deallocation.
        close_session(self._comm_session)
        self._destroyed = True


class MegaMoESm120W4A8Frontend:
    """Lazy JIT + native Green Context graph session for one layer and bucket.

    ``p2p_direct`` EP worlds reach every peer through NCCL LSA. ``p2p_split``
    EP worlds (NUMA-split, e.g. EP8 on 2 x 4 GPUs) run the same kernels with
    cross-NUMA peers mapped to local shadow segments that the cross-NUMA
    transport keeps in sync over NCCL GIN.
    """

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
        "rank_combine_tile_done",
    )

    _DISPATCH_CACHE_RESET_REGIONS = (
        "dispatch_rank_cache_state",
        "dispatch_rank_cache_debug",
    )

    # ``nvlink_barrier_counter`` is deliberately not reset by graph replay.
    # It carries the phase/sign paired with the persistent two-slot
    # ``nvlink_barrier_signal`` allocation. Resetting only the counter can make
    # a later replay observe a stale target value and leave the rank barrier
    # before every peer has entered the current invocation.

    def __init__(
        self,
        workspace: MegaMoESm120W4A8Workspace,
        *,
        compile_bucket: int,
        control_group: Any = None,
    ) -> None:
        self.workspace = workspace
        self.config = workspace.config
        self.compile_bucket = compile_bucket
        self.control_group = control_group
        self._compiled: _CompiledSplit | None = None
        self._rank_combine_epoch = 0
        if compile_bucket not in (
            *DECODE_GRAPH_COMPILE_BUCKETS,
            self.config.max_tokens_per_rank,
        ):
            raise ValueError(f"unsupported W4A8 compile bucket {compile_bucket}")

    @staticmethod
    def _to_cute(
        tensor: torch.Tensor,
        assumed_align: int = 16,
        *,
        static_layout: bool = False,
    ):
        import cutlass.torch as cutlass_torch

        result = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
        if static_layout:
            return result
        return result.mark_layout_dynamic(
            leading_dim=cutlass_torch.get_leading_dim(tensor)
        )

    def _barrier(self) -> None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier(group=self.control_group)

    @property
    def _p2p_split(self) -> bool:
        return getattr(self.workspace, "_comm_backend", "p2p_direct") == "p2p_split"

    def _use_xnuma_bridge(self, spec: Any = None) -> bool:
        if not self._p2p_split:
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

    def _heuristic_overrides(
        self,
        *,
        split_compatible: bool = False,
        tokens_per_rank: int | None = None,
    ):
        from moe_sm120_mxfp4mxfp8_split.heuristic import MegaMoEHeuristicOverrides

        fields = {field.name for field in dataclasses.fields(MegaMoEHeuristicOverrides)}
        cached_map = getattr(self.workspace, "_cached_knobs", None) or {}
        bucket = self.compile_bucket if tokens_per_rank is None else tokens_per_rank
        cached = dict(cached_map.get(bucket) or {})
        stale = sorted(set(cached) - fields)
        if stale:
            warnings.warn(
                f"[moe_ep-knob-cache] ignoring unknown SM120 W4A8 cached knobs: {stale}",
                RuntimeWarning,
                stacklevel=2,
            )
            for key in stale:
                cached.pop(key, None)
        explicit = dict(self.config.knobs or {})
        unknown = sorted(set(explicit) - fields)
        if unknown:
            raise ValueError(f"unknown SM120 W4A8 tuning knobs: {unknown}")
        # Precedence: explicit config.knobs > FLASHINFER_MOE_EP_KNOB_CACHE > tuned_table > heuristic.
        values = {**cached, **explicit}
        requested = values.get("comm_backend")
        if requested is not None and requested not in COMM_BACKENDS:
            raise ValueError(f"unsupported SM120 W4A8 comm_backend {requested!r}")
        # Both transports run the p2p_direct kernels; p2p_split folds the
        # cross-NUMA peers into one P2P group of shadow segments.
        values["comm_backend"] = "p2p_direct"
        if split_compatible:
            # Fall back to standard combine when rank_local_combine cannot pair
            # with the resolved K2 kernel (e.g. 12-warp dual-N8 or fused B3).
            if explicit.get("rank_local_combine"):
                raise ValueError(
                    "p2p_split rank_local_combine requires 8-warp K2 and non-fused execution"
                )
            values["rank_local_combine"] = False
        return MegaMoEHeuristicOverrides(**values)

    @staticmethod
    def _split_compatible(spec) -> bool:
        if not spec.kernel.rank_local_combine:
            return True
        return (not spec.kernel.fused_single_kernel) and spec.kernel.k2_warps == 8

    def _select_spec(self, tokens_per_rank: int):
        from moe_sm120_mxfp4mxfp8_split.api import (
            MegaMoEProblemSpec,
            SplitKernelBuildOptions,
            select_compile_spec,
        )
        from moe_sm120_mxfp4mxfp8_split.runtime.green_context import (
            query_green_context_sm_counts,
            query_sm_resource_info,
        )

        cfg = self.config
        topology = getattr(self.workspace, "_topology", None) or local_ep_topology(
            cfg.world_size
        )
        same_numa = topology.same_numa_peer_count
        cross_numa = topology.cross_numa_peer_count
        # GPUs per real P2P domain (before folding): selects the tuned-table
        # topology of a p2p_split world (4: 2 x 4 NUMA, 8: host domains).
        split_domain_size = same_numa + 1
        p2p_split = self._p2p_split
        if p2p_split:
            # Same folded view as the standalone runner: one P2P group.
            same_numa, cross_numa = same_numa + cross_numa, 0
        jit = None
        if (
            os.environ.get("MEGA_SPLIT_GLOBALTIMER") == "1"
            or os.environ.get("MEGA_SPLIT_K2_TILE_TRACE") == "1"
        ):
            from moe_sm120_mxfp4mxfp8_split.jit_config import Sm120JitConfig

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

        def select(split_compatible: bool):
            return select_compile_spec(
                problem=problem,
                ep_same_numa_peer_count=same_numa,
                ep_cross_numa_peer_count=cross_numa,
                num_sms=num_sms,
                sm_min_partition=minimum,
                sm_partition_alignment=alignment,
                overrides=self._heuristic_overrides(
                    split_compatible=split_compatible, tokens_per_rank=tokens_per_rank
                ),
                jit=jit,
                ep_numa_split=p2p_split,
                ep_split_domain_size=split_domain_size,
            )

        spec = select(False)
        if p2p_split and not self._split_compatible(spec):
            spec = select(True)
        actual_k1, actual_k2 = query_green_context_sm_counts(
            k1_sm_count=spec.kernel.k1_sms
        )
        if (actual_k1, actual_k2) != (spec.kernel.k1_sms, spec.kernel.k2_sms):
            raise RuntimeError(
                "Green Context partition differs from the heuristic: "
                f"actual={(actual_k1, actual_k2)}, "
                f"expected={(spec.kernel.k1_sms, spec.kernel.k2_sms)}"
            )
        # Residency knobs multiply the launch grids on unchanged physical
        # Green partitions (two K1 CTAs per K1 SM; two K2 CTAs per K2 SM).
        return dataclasses.replace(
            spec,
            build=SplitKernelBuildOptions(
                concurrent_k1_k2=True,
                k1_active_clusters=actual_k1 * spec.kernel.k1_ctas_per_sm,
                k2_active_clusters=actual_k2 * spec.kernel.k2_launch_factor,
                ep_numa_split=p2p_split,
            ),
        )

    def _runtime_tensors(
        self,
        inputs: MegaMoESm120W4A8Inputs,
        local_workspace: torch.Tensor,
        shared_workspace: torch.Tensor,
        combine_output: torch.Tensor,
        rank_combine_ready: torch.Tensor | None,
        epilogue_args: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        green_trace: torch.Tensor | None,
        stream,
    ) -> dict[str, Any]:
        from src.sym_buffer import SymBufferHost

        base, offsets = compute_peer_offsets(
            shared_workspace,
            self.config.world_size,
            getattr(self.workspace, "_comm_session", None),
            bridge=self._use_xnuma_bridge(),
        )
        fc1_alpha, fc2_alpha, fc1_norm_const = epilogue_args
        return dict(
            activation=self._to_cute(inputs.activation),
            activation_sf=self._to_cute(inputs.activation_scale),
            topk_idx=self._to_cute(inputs.topk_ids),
            topk_weights=self._to_cute(inputs.topk_weights),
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
        from moe_sm120_mxfp4mxfp8_split.api import build_split_kernels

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
                f"tail_reclaim={kernel.k2_tail_reclaim} "
                f"rank_cache={kernel.dispatch_rank_cache} "
                f"rank_combine={kernel.rank_local_combine} "
                f"dispatch_warps={spec.jit.dispatch_warp_count} "
                f"k1_ctas_per_sm={kernel.k1_ctas_per_sm} "
                f"k2_launch_factor={kernel.k2_launch_factor} "
                f"mainloop_opt={spec.jit.mainloop_opt} "
                f"backend={'p2p_split' if self._p2p_split else kernel.comm_backend} "
                f"fused={kernel.fused_single_kernel} green={kernel.k1_sms}/{kernel.k2_sms}",
                flush=True,
            )
        bundle = build_split_kernels(spec)
        if self._p2p_split:
            if spec.kernel.fused_single_kernel:
                if bundle.k2 is not None or bundle.fused_launch_ctas is None:
                    raise RuntimeError(
                        "p2p_split fused_single_kernel bundle is malformed for "
                        f"bucket {bucket}"
                    )
            else:
                from moe_sm120_mxfp4mxfp8_split.kernel_fc2_combine import (
                    Sm120Fc2CombineKernel,
                )
                from moe_sm120_mxfp4mxfp8_split.kernel_fc2_combine_n16_dual import (
                    Sm120Fc2CombineN16DualGroupKernel,
                )

                if type(bundle.k2) not in (
                    Sm120Fc2CombineKernel,
                    Sm120Fc2CombineN16DualGroupKernel,
                ):
                    raise RuntimeError(
                        "p2p_split needs Sm120Fc2CombineKernel or "
                        "Sm120Fc2CombineN16DualGroupKernel; "
                        f"bucket {bucket} selected {type(bundle.k2).__name__}"
                    )
            # Peer-store barriers wait only for same-NUMA ranks; cross-NUMA
            # sources are delivered by the cross-NUMA transport.
            same_numa_mask = ((1 << self.config.world_size) - 1) & ~int(
                self.workspace._topology.force_ibgda_peer_mask
            )
            for kernel in (
                bundle.k1,
                bundle.k2,
                bundle.k2_drain,
                bundle.k2_finalizer,
            ):
                if (
                    kernel is not None
                    and getattr(kernel, "token_comm", None) is not None
                ):
                    kernel.token_comm.barrier_peer_mask = same_numa_mask
        if spec.kernel.push_dispatch and self.config.world_size > 1 and not _no_dist():
            from moe_sm120_mxfp4mxfp8_split.token_comm import PushDispatchConfig

            # Sources push routed input rows into a local shadow on each
            # same-NUMA peer (allocated right after the staged inputs).
            token_comm = bundle.k1.token_comm
            mask = token_comm.barrier_peer_mask & ~(1 << self.config.rank)
            peers = tuple(r for r in range(self.config.world_size) if (mask >> r) & 1)
            if peers:
                token_comm.push = PushDispatchConfig(
                    stride=_push_stride(self.config), peers=peers, peer_mask=mask
                )
        plan = (spec, bundle)
        self.workspace._execution_plans[bucket] = plan
        return plan

    def _create_xnuma(
        self,
        spec,
        bundle,
        combine_output: torch.Tensor,
        shared_workspace: torch.Tensor,
        rank_combine_ready: torch.Tensor | None,
    ):
        """Cross-NUMA transport of this bucket (shared by its layers)."""

        workspace, cfg, bucket = self.workspace, self.config, self.compile_bucket
        if self._use_xnuma_bridge(spec):
            from moe_sm120_mxfp4mxfp8_split.transport.xnuma_bridge import (
                XnumaBridgeLayout,
                XnumaBridgeTransport,
            )

            session = workspace._comm_session
            stream_env = os.environ.get("MEGAMOE_XNUMA_BRIDGE_STREAM", "").strip()
            is_fused = bool(
                getattr(spec.kernel, "fused_single_kernel", False)
                and bundle.k2 is None
                and getattr(bundle, "fused_launch_ctas", None) is not None
            )
            stream_ret = False if is_fused else (stream_env == "1")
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
            k2_target = bundle.k2 if bundle.k2 is not None else bundle.k1
            view = SimpleNamespace(
                rank=cfg.rank,
                _kernel_k2=k2_target,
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
            for kernel in (k2_target, bundle.k2_drain):
                if kernel is not None:
                    kernel.xnuma_tile_fwd = tile_fwd_cfg
                    kernel.xnuma_progress_addr = None
            return transport

        from moe_sm120_mxfp4mxfp8_split.heuristic import select_xnuma_compact_rec
        from moe_sm120_mxfp4mxfp8_split.transport.xnuma import XnumaTransport
        from moe_sm120_mxfp4mxfp8_split.transport.xnuma_layout import (
            XnumaLayout,
            select_xnuma_direct_ret,
            select_xnuma_tile_fwd,
        )
        region = workspace._xnuma_region
        chunks, owner_combine = workspace._xnuma_options.get(bucket, (0, False))
        rlc = bool(spec.kernel.rank_local_combine)
        if rlc:
            owner_combine = False
        rflags = workspace._xnuma_rflags.get(bucket, False)
        tile_fwd = select_xnuma_tile_fwd(
            cfg.world_size, bucket, rlc=rlc, ocomb=owner_combine
        )
        direct_ret = select_xnuma_direct_ret(
            tile_fwd=tile_fwd, rlc=rlc, ocomb=owner_combine, pack=False
        )
        compact_rec = select_xnuma_compact_rec(
            bucket, cfg.world_size, chunks, rflags, owner_combine
        )
        layout = XnumaLayout(
            world=cfg.world_size,
            n_cross=region.n_cross,
            experts_per_rank=cfg.local_experts,
            tokens_per_rank=bucket,
            topk=cfg.num_topk,
            hidden=cfg.hidden,
            fsplit=region.fsplit,
            chunks=chunks,
            rlc=rlc,
            ocomb=owner_combine,
            rflags=rflags,
            compact_rec=compact_rec,
            tile_fwd=tile_fwd,
            direct_ret=direct_ret,
            fp8_combine=(
                _xnuma_fp8_combine_enabled()
                and rlc
                and (not direct_ret)
                and (cfg.hidden % 32 == 0)
            ),
        )
        inputs = (
            workspace.x[:bucket],
            workspace.x_scale[:bucket],
            workspace.topk_ids[:bucket],
            workspace.topk_weights[:bucket],
        )
        k2_target = bundle.k2 if bundle.k2 is not None else bundle.k1
        view = SimpleNamespace(
            rank=cfg.rank,
            _kernel_k2=k2_target,
            kernel_config=spec.kernel,
            my_activation=inputs[0],
            my_activation_sf=inputs[1],
            my_topk_idx=inputs[2],
            my_topk_weights=inputs[3],
            combine_output=combine_output,
            rank_combine_ready=rank_combine_ready,
        )
        # The session zeroed the control region once at creation; signal and
        # commit words are cumulative across buckets and must not be cleared.
        transport = XnumaTransport(
            view,
            workspace._comm_session,
            layout,
            region=region,
            epoch=workspace._xnuma_epoch,
            input_regions=inputs,
            zero_reserved=False,
        )
        # Compile-time hooks; set before K1/K2 (or fused K12) are compiled for
        # this bucket (the K1 pull waits for chunk commits when chunked).
        bundle.k1.token_comm.xnuma = transport.k1_config()
        tile_fwd_cfg = transport.k2_tile_fwd_config()
        rlc_cfg = transport.k2_rlc_config()
        for kernel in (k2_target, bundle.k2_drain):
            if kernel is not None:
                kernel.xnuma_tile_fwd = tile_fwd_cfg
                kernel.xnuma_progress_addr = (
                    None
                    if (tile_fwd_cfg is not None or layout.rlc)
                    else transport.k2_progress_addr
                )
                kernel.xnuma_rlc = rlc_cfg
        if rlc:
            transport.set_rlc_counts(
                int(shared_workspace.data_ptr())
                + bundle.k1._shared_offsets["rank_combine_route_count"]
            )
        return transport

    def _ensure_execution(self) -> _ExecutionBuffers:
        execution = self.workspace._executions.get(self.compile_bucket)
        if execution is not None:
            return execution
        ensure_not_capturing("W4A8 shared execution-buffer allocation")

        spec, bundle = self._ensure_plan(self.compile_bucket)
        storage = self.workspace._storages.get(self.compile_bucket)
        if storage is None:
            plans_map = getattr(self.workspace, "_execution_plans", None) or {}
            needed_local = max(
                bundle.local_workspace_bytes,
                max(
                    (b.local_workspace_bytes for _, b in plans_map.values()),
                    default=0,
                ),
            )
            cur_local = getattr(self.workspace, "_shared_local_workspace", None)
            if cur_local is None or cur_local.numel() < needed_local:
                cur_local = torch.zeros(
                    (needed_local,),
                    dtype=torch.uint8,
                    device="cuda",
                )
                self.workspace._shared_local_workspace = cur_local
            local_workspace = cur_local[: bundle.local_workspace_bytes]
            symmetric = self.workspace._symmetric_buffers.get(self.compile_bucket)
            if symmetric is None:
                if getattr(self.workspace, "_comm_session", None) is not None:
                    raise RuntimeError(
                        f"W4A8 bucket {self.compile_bucket} was not planned at "
                        "workspace allocation"
                    )
                symmetric = _allocate_bucket_buffers(
                    self.config, self.compile_bucket, spec, bundle, session=None
                )
                self.workspace._symmetric_buffers[self.compile_bucket] = symmetric
            combine_output, shared_workspace, rank_combine_ready = symmetric
            xnuma = (
                self._create_xnuma(
                    spec, bundle, combine_output, shared_workspace, rank_combine_ready
                )
                if self._p2p_split
                else None
            )
            epilogue_args = tuple(
                torch.ones(
                    (self.config.local_experts,),
                    dtype=torch.float32,
                    device="cuda",
                )
                for _ in range(3)
            )
            green_trace = None
            if (
                os.environ.get("MEGA_SPLIT_GLOBALTIMER") == "1"
                or os.environ.get("MEGA_SPLIT_K2_TILE_TRACE") == "1"
            ):
                from moe_sm120_mxfp4mxfp8_split.split_timestamp import (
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
                rank_combine_ready=rank_combine_ready,
                epilogue_args=epilogue_args,
                green_trace=green_trace,
                xnuma=xnuma,
            )
            self.workspace._storages[self.compile_bucket] = storage
            if os.environ.get("FLASHINFER_MEGAMOE_LOG_COMPILE_SPEC") == "1":
                # Logical buffer bytes include NCCL arena views; CUDA allocator
                # counters alone do not account for the symmetric arena.
                seen_ptrs: dict[int, int] = {}
                for item in self.workspace._storages.values():
                    for tensor in (
                        item.local_workspace,
                        item.shared_workspace,
                        item.combine_output,
                        item.rank_combine_ready,
                        item.green_trace,
                        *item.epilogue_args,
                    ):
                        if tensor is not None:
                            ptr = int(tensor.data_ptr())
                            nbytes = tensor.numel() * tensor.element_size()
                            if nbytes > seen_ptrs.get(ptr, 0):
                                seen_ptrs[ptr] = nbytes
                storage_bytes = sum(seen_ptrs.values())
                print(
                    "[FlashInfer MegaMoE buffers] "
                    f"rank={self.config.rank} bucket={self.compile_bucket} "
                    f"capacity={self.config.max_tokens_per_rank} "
                    f"prepared_buckets={sorted(self.workspace._storages)} "
                    f"logical_execution_bytes={storage_bytes} "
                    f"torch_allocated={torch.cuda.memory_allocated()} "
                    f"torch_reserved={torch.cuda.memory_reserved()}",
                    flush=True,
                )
        execution = _ExecutionBuffers(
            bundle=bundle,
            spec=spec,
            local_workspace=storage.local_workspace,
            shared_workspace=storage.shared_workspace,
            combine_output=storage.combine_output,
            rank_combine_ready=storage.rank_combine_ready,
            epilogue_args=storage.epilogue_args,
            green_trace=storage.green_trace,
            xnuma=storage.xnuma,
        )
        self.workspace._executions[self.compile_bucket] = execution
        return execution

    def _ensure_compiled(self, inputs: MegaMoESm120W4A8Inputs) -> _CompiledSplit:
        if self._compiled is not None:
            return self._compiled
        ensure_not_capturing("CuTeDSL compile and Green Context graph creation")

        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from moe_sm120_mxfp4mxfp8_split.api import (
            compile_combine_reduce,
            compile_rank_local_combine,
        )
        from moe_sm120_mxfp4mxfp8_split.runtime.green_context import (
            NativeGreenContextGraph,
        )

        profile_start = time.monotonic()
        execution = self._ensure_execution()
        bundle = execution.bundle
        spec = execution.spec
        local_workspace = execution.local_workspace
        shared_workspace = execution.shared_workspace
        combine_output = execution.combine_output
        rank_combine_ready = execution.rank_combine_ready
        epilogue_args = execution.epilogue_args
        green_trace = execution.green_trace

        # Layers sharing this workspace execute serially; reuse the capture
        # streams instead of allocating three persistent streams per layer.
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
            rank_combine_ready,
            epilogue_args,
            green_trace,
            root_cuda,
        )
        runtime_k1 = dict(base_runtime, stream=k1_cuda)
        runtime_k2 = dict(base_runtime, stream=k2_cuda)
        is_fused = bool(
            spec.kernel.fused_single_kernel
            and bundle.k2 is None
            and bundle.fused_launch_ctas is not None
        )
        # Residency knobs multiply the launch grids on unchanged physical
        # Green partitions (k1_ctas_per_sm: two K1 CTAs per K1 SM;
        # k2_launch_factor: two 8-warp K2 CTAs per K2 SM). Fused single-kernel
        # decode co-schedules on (total_sms - 4) CTAs alongside the forwarder.
        k1_launch_clusters = (
            int(bundle.fused_launch_ctas)
            if is_fused
            else spec.kernel.k1_sms * spec.kernel.k1_ctas_per_sm
        )
        compile_k1 = dict(runtime_k1, max_active_clusters=k1_launch_clusters)
        k2_ctas_per_sm = 2 if spec.kernel.k2_warps == 12 else 1
        xnuma_preview = execution.xnuma
        early_fwd_enabled = bool(
            xnuma_preview is not None
            and getattr(xnuma_preview, "compiled_forwarder", None) is not None
            and (
                is_fused
                or getattr(xnuma_preview, "is_bridge", False)
                or select_xnuma_early_forwarder(
                    spec.kernel,
                    tokens_per_rank=self.compile_bucket,
                    n_cross=xnuma_preview.layout.n_cross,
                )
            )
        )
        pack_fwd_default = bool(
            xnuma_preview is not None
            and early_fwd_enabled
            and xnuma_preview.layout.rlc
            and (
                (
                    int(xnuma_preview.layout.n_cross)
                    * int(xnuma_preview.layout.fsplit)
                    + 2
                )
                // 3
                <= max(6, spec.kernel.k2_sms // 3)
            )
            and spec.kernel.k2_sms >= 16
            and not is_fused
        )
        pack_fwd_env = os.environ.get("MEGAMOE_XNUMA_PACK_FWD_SM", "").strip().lower()
        pack_fwd_sm = (
            pack_fwd_default
            if not pack_fwd_env
            else (pack_fwd_env not in ("0", "false", "off"))
        )
        res_env = os.environ.get("MEGAMOE_K2_RESERVE_FWD_SMS", "").strip()
        if res_env:
            k2_res_fwd = int(res_env)
        elif pack_fwd_sm and xnuma_preview is not None:
            # Reserve ceil(fwd_ctas / fwd_ctas_per_sm) SMs so all forwarder CTAs
            # co-reside without starving behind persistent K2 (e.g. 2 SMs for
            # packed 4-CTA forwarder at 2 CTAs/SM, or 3 SMs for 7-CTA at 3 CTAs/SM).
            fwd_ctas = int(
                getattr(
                    xnuma_preview,
                    "forwarder_ctas",
                    int(xnuma_preview.layout.n_cross)
                    * int(xnuma_preview.layout.fsplit),
                )
            )
            fwd_per_sm = int(getattr(xnuma_preview, "forwarder_ctas_per_sm", 3))
            k2_res_fwd = max(1, (fwd_ctas + fwd_per_sm - 1) // fwd_per_sm)
        else:
            k2_res_fwd = 0
        k2_launch_clusters = (
            0
            if is_fused
            else max(
                1,
                (spec.kernel.k2_sms - k2_res_fwd)
                * k2_ctas_per_sm
                * spec.kernel.k2_launch_factor,
            )
        )
        compile_k2 = (
            None
            if is_fused
            else dict(runtime_k2, max_active_clusters=k2_launch_clusters)
        )
        compiled_pair = self.workspace._compiled_k12.get(self.compile_bucket)
        if compiled_pair is None:
            compiled_pair = (
                cute.compile(bundle.k1, **compile_k1),
                None if is_fused else cute.compile(bundle.k2, **compile_k2),
            )
            self.workspace._compiled_k12[self.compile_bucket] = compiled_pair
        compiled_k1, compiled_k2 = compiled_pair
        kernels_compiled = time.monotonic()

        runtime_drain = None
        runtime_finalizer = None
        compiled_drain = None
        compiled_finalizer = None
        k2_drain_launch_clusters = 0
        if bundle.k2_drain is not None:
            runtime_drain = dict(base_runtime, stream=k1_cuda)
            # The dual-N8 specialization is verified at two resident CTAs/SM.
            # Use both slots on the SMs released by K1 during the drain phase.
            drain_ctas_per_sm = 2 if spec.kernel.k2_warps == 12 else 1
            k2_drain_launch_clusters = spec.kernel.k1_sms * drain_ctas_per_sm
            compiled_drain = cute.compile(
                bundle.k2_drain,
                **dict(
                    runtime_drain,
                    max_active_clusters=k2_drain_launch_clusters,
                ),
            )
        k1_graph_grid_blocks = [k1_launch_clusters]
        if k2_drain_launch_clusters > 0:
            k1_graph_grid_blocks.append(k2_drain_launch_clusters)

        if bundle.k2_finalizer is not None:
            runtime_finalizer = dict(base_runtime, stream=root_cuda)
            compiled_finalizer = cute.compile(
                bundle.k2_finalizer,
                **dict(runtime_finalizer, max_active_clusters=1),
            )

        combine_bucket = combine_output[: self.compile_bucket]
        output_bucket = inputs.output[: self.compile_bucket]
        xnuma = execution.xnuma
        xnuma_fused_k3_out_addr = 0
        compiled_k3 = None
        runtime_k3 = None
        if (
            xnuma is not None
            and xnuma.can_fuse_k3
            and output_bucket.is_contiguous()
            and output_bucket.dtype == torch.bfloat16
            and (not spec.kernel.rank_local_combine or rank_combine_ready is not None)
        ):
            # p2p_split zero-copy scatter_index + pure-CuTeDSL scatter_k3
            # (Opt 2c): skips the ret -> combine_output BF16 copy and fuses the
            # k2cnt reset + epoch bump into K3 epilogue (supports both standard
            # and rank-local combine). Passes the per-graph output address
            # without mutating the shared XnumaTransport.
            xnuma_fused_k3_out_addr = int(output_bucket.data_ptr())
        elif spec.kernel.rank_local_combine:
            if rank_combine_ready is None:
                raise RuntimeError("rank-local combine ready storage is missing")
            if combine_bucket.shape[1] != self.config.num_topk:
                raise RuntimeError(
                    "compact same-NUMA combine_output requires fused scatter_k3; "
                    "set MEGAMOE_XNUMA_COMPACT_SAME_NUMA_CO=0 for standalone K3"
                )
            compiled_k3, runtime_k3 = compile_rank_local_combine(
                combine_bucket,
                rank_combine_ready,
                output_bucket,
                inputs.topk_ids,
                world_size=self.config.world_size,
                num_experts_per_rank=self.config.local_experts,
                stream=root_cuda,
                scattered_owner_mask=(
                    sum(1 << p for p in xnuma.cross) if xnuma is not None else 0
                ),
            )
        elif xnuma is not None and xnuma.layout.ocomb:
            # p2p_split forwarder-side owner combine: the scatter (stream
            # ordered before K3) writes each cross-NUMA owner's BF16 partial at
            # the token's first top-k slot routed to it; K3 forms the same-NUMA
            # owners' partials from their route rows with the same rounding and
            # sums owner partials in ascending owner order (no ready flags).
            cross_mask = sum(1 << peer for peer in xnuma.cross)
            compiled_k3, runtime_k3 = compile_rank_local_combine(
                combine_bucket,
                None,
                output_bucket,
                inputs.topk_ids,
                world_size=self.config.world_size,
                num_experts_per_rank=self.config.local_experts,
                stream=root_cuda,
                scattered_owner_mask=cross_mask,
                local_partial_owner_mask=((1 << self.config.world_size) - 1)
                & ~cross_mask,
            )
        else:
            # Negative (unrouted or padded) top-k slots get no K2 row this
            # call; K3 skips them instead of summing stale combine rows.
            k3_plan = compile_combine_reduce(
                combine_bucket,
                output_bucket,
                None,
                topk_idx=inputs.topk_ids,
                stream=root_cuda,
            )
            (
                compiled_k3,
                combine_cute,
                output_cute,
                score_cute,
                k3_stream,
                topk_idx_cute,
            ) = k3_plan
            runtime_k3 = dict(
                combine_cute=combine_cute,
                reduced_cute=output_cute,
                topk_score_cute=score_cute,
                stream=k3_stream,
                topk_idx_cute=topk_idx_cute,
            )
        if bundle.k2_finalizer is not None:
            # The one-CTA finalizer runs after both worker streams retire.
            k1_graph_grid_blocks.append(1)

        k1_executor = compiled_k1.to(None)
        k2_executor = compiled_k2.to(None) if compiled_k2 is not None else None
        drain_executor = compiled_drain.to(None) if compiled_drain else None
        finalizer_executor = compiled_finalizer.to(None) if compiled_finalizer else None
        k3_executor = compiled_k3.to(None) if compiled_k3 is not None else None
        graph_owns_epoch_reset = (
            spec.kernel.k2_tail_reclaim or finalizer_executor is not None or is_fused
        )
        all_kernels_ready = time.monotonic()
        from moe_sm120_mxfp4mxfp8_split.runtime import fused_fill

        fused_reset = fused_fill.enabled()
        if graph_owns_epoch_reset and fused_reset:
            # Compile the fused reset outside the capture (the same reset
            # every replay starts with).
            with torch.cuda.stream(root_stream):
                self._reset_execution(
                    execution, reset_dispatch_rank_cache=False, fused=True
                )
            torch.cuda.synchronize()
        # p2p_split early forwarder (K2 tail reclaim + N128): forked at graph
        # start and bound to K2's Green Context beside the K2 workers.
        early_forwarder = (
            xnuma.compiled_forwarder
            if xnuma is not None and early_fwd_enabled
            else None
        )
        overlap_sender_default = not (
            xnuma is not None
            and int(xnuma.layout.n_cross) >= 8
            and self.compile_bucket < 512
        )
        overlap_sender_env = os.environ.get("MEGAMOE_XNUMA_OVERLAP_SENDER", "").strip()
        overlap_sender = bool(
            xnuma is not None
            and xnuma.layout.chunks > 0
            and not is_fused
            and (
                overlap_sender_default
                if not overlap_sender_env
                else overlap_sender_env != "0"
            )
        )
        overlap_sender_kernel = (
            xnuma.compiled_sender
            if overlap_sender and xnuma is not None
            else None
        )
        has_split_sender = bool(
            overlap_sender
            and xnuma is not None
            and getattr(xnuma, "has_split_sender", False)
        )
        overlap_sender_stage_kernel = (
            xnuma.compiled_sender_stage
            if has_split_sender and xnuma is not None
            else None
        )
        overlap_sender_pace_kernel = (
            xnuma.compiled_sender_pace
            if has_split_sender and xnuma is not None
            else None
        )
        graph = NativeGreenContextGraph.capture(
            root_stream=root_stream,
            k1_stream=k1_stream,
            k2_stream=k2_stream,
            k1_executor=k1_executor,
            k2_executor=k2_executor,
            k2_drain_executor=drain_executor,
            k3_executor=k3_executor,
            compiled_kernels=tuple(
                k
                for k in (
                    compiled_k1,
                    compiled_k2,
                    compiled_drain,
                    compiled_k3,
                    early_forwarder,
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
                    early_forwarder,
                    overlap_sender_kernel,
                    overlap_sender_stage_kernel,
                    overlap_sender_pace_kernel,
                ),
            },
            launch_k1=lambda: k1_executor(**runtime_k1),
            launch_k2=(
                (lambda: k2_executor(**runtime_k2)) if k2_executor is not None else None
            ),
            launch_k2_drain=(
                (lambda: drain_executor(**runtime_drain))
                if drain_executor is not None
                else None
            ),
            launch_rank_barrier=None,
            launch_k2_finalizer=(
                (lambda: finalizer_executor(**runtime_finalizer))
                if finalizer_executor is not None
                else None
            ),
            # Non-streaming K3 runs after the graph, on the root stream for
            # eager replay or the caller stream under an outer capture.
            # When Opt 2c fused scatter+K3 is active, before_k3() runs it.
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
            launch_reset=(
                (
                    lambda: self._reset_execution(
                        execution, reset_dispatch_rank_cache=False, fused=fused_reset
                    )
                )
                if graph_owns_epoch_reset
                else None
            ),
            streaming_k3=False,
            k1_sm_count=spec.kernel.k1_sms,
            k1_grid_blocks=tuple(k1_graph_grid_blocks),
            k2_grid_blocks=k2_launch_clusters,
            xnuma=xnuma,
            early_forwarder=early_forwarder is not None,
            overlap_sender=overlap_sender,
            pack_fwd_sm=pack_fwd_sm,
            xnuma_t0_pf=(
                (
                    int(inputs.fc1_weight.data_ptr()),
                    int(inputs.fc1_weight.numel() * inputs.fc1_weight.element_size()),
                )
                if xnuma is not None
                else None
            ),
            xnuma_fused_k3_out_addr=xnuma_fused_k3_out_addr,
            skip_green_binding=is_fused,
        )
        graph_captured = time.monotonic()
        if os.environ.get("FLASHINFER_MEGAMOE_LOG_COMPILE_SPEC") == "1":
            print(
                "[FlashInfer MegaMoE frontend] "
                f"rank={self.config.rank} "
                f"bucket={self.compile_bucket} "
                f"fused={is_fused} k1_launch_ctas={k1_launch_clusters} k2_launch_ctas={k2_launch_clusters} "
                f"k2_drain_launch_ctas={k2_drain_launch_clusters} "
                f"reset_barrier_elided="
                f"{bundle.k1.token_comm.reset_barrier_elided} "
                + (
                    f"xnuma_chunks={xnuma.layout.chunks} "
                    f"owner_combine={xnuma.layout.ocomb} "
                    f"rflags={xnuma.layout.rflags} "
                    f"fsplit={xnuma.layout.fsplit} "
                    f"early_forwarder={early_forwarder is not None} "
                    if xnuma is not None
                    else ""
                )
                + f"layer={len(self.workspace._frontends)} "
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
            graph_owns_epoch_reset=graph_owns_epoch_reset,
        )
        return self._compiled

    def _reset_execution(
        self,
        execution: _ExecutionBuffers,
        *,
        reset_dispatch_rank_cache: bool = True,
        fused: bool = False,
    ) -> None:
        # fused=True (graph-owned reset, default on; MEGA_SPLIT_FUSED_RESET=0 off): one
        # fill kernel instead of a chain of per-region fill nodes in front of K1.
        fills: list[tuple[torch.Tensor, int]] = []
        kernel = execution.bundle.k1
        reset_regions = list(self._LOCAL_RESET_REGIONS)
        if reset_dispatch_rank_cache:
            reset_regions.extend(self._DISPATCH_CACHE_RESET_REGIONS)
        for name in reset_regions:
            if name not in kernel._local_offsets:
                continue
            offset = int(kernel._local_offsets[name])
            size = int(kernel._local_region_by_name[name].nbytes)
            fills.append((execution.local_workspace[offset : offset + size], 0))
        if "rank_combine_route_map" in kernel._local_offsets:
            name = "rank_combine_route_map"
            offset = int(kernel._local_offsets[name])
            size = int(kernel._local_region_by_name[name].nbytes)
            fills.append(
                (
                    execution.local_workspace[offset : offset + size].view(torch.int32),
                    -1,
                )
            )
        if execution.rank_combine_ready is not None:
            self._rank_combine_epoch += 1
            fills.append(
                (execution.rank_combine_ready[-1, 0], self._rank_combine_epoch)
            )
        # The graph finalizer owns peer-written expert_recv_count and its
        # published sum. It clears both between two rank barriers; clearing
        # either here can erase an early peer's next-epoch dispatch write.
        if execution.green_trace is not None:
            fills.append((execution.green_trace, 0))
        if fused:
            from moe_sm120_mxfp4mxfp8_split.runtime.fused_fill import launch_fused_fill

            launch_fused_fill(fills, torch.cuda.current_stream())
        else:
            for tensor, value in fills:
                tensor.fill_(value)

    def run(self, inputs: MegaMoESm120W4A8Inputs) -> torch.Tensor:
        compiled = self._ensure_compiled(inputs)
        if compiled.graph_owns_epoch_reset:
            if compiled.execution.spec.kernel.dispatch_rank_cache:
                self._reset_dispatch_rank_cache(compiled.execution)
        else:
            self._reset_execution(compiled.execution)
        compiled.graph.launch(torch.cuda.current_stream())
        return inputs.output

    def _reset_dispatch_rank_cache(self, execution: _ExecutionBuffers) -> None:
        kernel = execution.bundle.k1
        for name in self._DISPATCH_CACHE_RESET_REGIONS:
            if name not in kernel._local_offsets:
                continue
            offset = int(kernel._local_offsets[name])
            size = int(kernel._local_region_by_name[name].nbytes)
            execution.local_workspace[offset : offset + size].zero_()

    def release(self) -> None:
        compiled = self._compiled
        if compiled is None:
            return
        ensure_not_capturing("W4A8 workspace release")
        compiled.graph.close()
        self._compiled = None


def set_compile_tokens_per_rank(
    workspace: MegaMoESm120W4A8Workspace,
    compile_tokens_per_rank: int | None,
) -> None:
    workspace._compile_bucket = select_graph_compile_bucket(
        compile_tokens_per_rank,
        workspace.config.max_tokens_per_rank,
    )


def _input_shapes(config: MegaMoESm120W4A8Config) -> tuple:
    """(shape, dtype) of the staged inputs and output, in arena order."""

    capacity = config.max_tokens_per_rank
    scale_columns = round_up(ceil_div(config.hidden, 32), 4)
    return (
        ((capacity, config.hidden), ACTIVATION_DTYPE),
        ((capacity, scale_columns), SCALE_DTYPE),
        ((capacity, config.num_topk), torch.int64),
        ((capacity, config.num_topk), torch.float32),
        ((capacity, config.hidden), torch.bfloat16),
    )


def _push_stride(config: MegaMoESm120W4A8Config) -> int:
    """Arena bytes of the staged input span (activation .. top-k weights):
    the push-dispatch shadow of source ``s`` starts ``(s + 1) * stride`` after
    the activation buffer."""
    return sum(
        page_bytes(math.prod(shape) * dtype.itemsize)
        for shape, dtype in _input_shapes(config)[:4]
    )


def _bucket_buffer_bytes(config: MegaMoESm120W4A8Config, bucket: int, spec, bundle):
    sizes = [
        bucket * config.num_topk * config.hidden * 2,
        bundle.shared_workspace_bytes,
    ]
    if spec.kernel.rank_local_combine:
        sizes.append((bucket + 1) * config.world_size * 4)
    return sizes


def _allocate_bucket_buffers(
    config: MegaMoESm120W4A8Config, bucket: int, spec, bundle, *, session
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Peer-visible buffers of one compile bucket, in the planned order."""

    combine_output, _root = sym_byte_view(
        (bucket, config.num_topk, config.hidden), torch.bfloat16, session=session
    )
    shared_workspace = sym_zeros(
        (bundle.shared_workspace_bytes,), torch.uint8, session=session
    )
    rank_combine_ready = None
    if spec.kernel.rank_local_combine:
        rank_combine_ready = sym_zeros(
            (bucket + 1, config.world_size), torch.int32, session=session
        )
    return combine_output, shared_workspace, rank_combine_ready


def allocate_workspace(
    config: MegaMoESm120W4A8Config,
    *,
    control_group: Any = None,
) -> MegaMoESm120W4A8Workspace:
    """Allocate the staged inputs and, for EP > 1, the NCCL symmetric arena.

    Multi-rank workspaces discover the EP PCI/NUMA topology, select
    ``p2p_direct`` or ``p2p_split``, and plan every compile bucket up front:
    NCCL windows cannot grow after peers are mapped, and one peer-offset table
    serves every suballocation only if all ranks allocate identical sizes in
    the same order. Collective on every EP rank; not allowed during capture.
    """
    config.validate()
    ensure_not_capturing("W4A8 workspace allocation")
    multi_rank = config.world_size > 1 and not _no_dist()
    topology = (
        discover_ep_topology(config.rank, config.world_size, control_group)
        if multi_rank
        else local_ep_topology(config.world_size)
    )
    comm_backend = select_comm_backend(config, topology)
    workspace = MegaMoESm120W4A8Workspace(
        config=config,
        x=None,
        x_scale=None,
        topk_ids=None,
        topk_weights=None,
        output=None,
        _control_group=control_group,
        _topology=topology,
        _comm_backend=comm_backend,
        _compile_bucket=config.max_tokens_per_rank,
    )
    session = None
    buckets = workspace_compile_buckets(config.max_tokens_per_rank)
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cutedsl.knob_cache import (
        resolve_bucket_knobs,
        topology_key,
    )
    from moe_sm120_mxfp4mxfp8_split.runtime.green_context import (
        query_sm_resource_info,
    )

    num_sms_cache, sm_min_cache, sm_align_cache = query_sm_resource_info()
    workspace._cached_knobs = resolve_bucket_knobs(
        buckets,
        control_group=control_group if multi_rank else None,
        rank=config.rank,
        world_size=config.world_size if multi_rank else 1,
        variant="default",
        hidden=config.hidden,
        intermediate=config.intermediate,
        num_experts=config.num_total_experts,
        topk=config.num_topk,
        topology=topology_key(
            world_size=config.world_size,
            same_numa_peers=topology.same_numa_peer_count,
            cross_numa_peers=topology.cross_numa_peer_count,
            num_sms=num_sms_cache,
            sm_min_partition=sm_min_cache,
            sm_partition_alignment=sm_align_cache,
        ),
    )
    plans = {}
    push_dispatch = False
    if multi_rank:
        from dataclasses import replace as _dc_replace

        input_shapes = _input_shapes(config)
        input4_sizes = [
            math.prod(shape) * dtype.itemsize for shape, dtype in input_shapes[:4]
        ]
        output_size = math.prod(input_shapes[4][0]) * input_shapes[4][1].itemsize
        for bucket in buckets:
            frontend = MegaMoESm120W4A8Frontend(
                workspace, compile_bucket=bucket, control_group=control_group
            )
            spec, bundle = frontend._ensure_plan(bucket)
            plans[bucket] = (spec, bundle)
        # Reserve a uniform prefix for rank_combine_route_count across all buckets
        # sharing one shared_workspace so src_token_topk_idx of non-RLC / smaller
        # buckets never overlaps any RLC bucket's rank_combine_route_count.
        max_rc_bytes = max(
            (
                bundle.k1._shared_region_by_name["rank_combine_route_count"].nbytes
                for _, bundle in plans.values()
                if "rank_combine_route_count" in bundle.k1._shared_region_by_name
            ),
            default=0,
        )
        if max_rc_bytes > 0:
            for bucket, (spec, bundle) in list(plans.items()):
                for kern in (
                    bundle.k1,
                    bundle.k2,
                    bundle.k2_drain,
                    bundle.k2_finalizer,
                ):
                    if kern is not None and hasattr(
                        kern, "reserve_shared_route_count_bytes"
                    ):
                        kern.reserve_shared_route_count_bytes(max_rc_bytes)
                new_shared_bytes = bundle.k1.get_workspace_sizes()[1]
                if new_shared_bytes != bundle.shared_workspace_bytes:
                    bundle = _dc_replace(bundle, shared_workspace_bytes=new_shared_bytes)
                    plans[bucket] = (spec, bundle)
                    workspace._execution_plans[bucket] = (spec, bundle)
        push_dispatch = any(
            getattr(bundle.k1.token_comm, "push", None) is not None
            for _, bundle in plans.values()
        )
        max_shared_ws_bytes = max(
            (bundle.shared_workspace_bytes for _, bundle in plans.values()),
            default=0,
        )
        bucket_combine_k = {bucket: config.num_topk for bucket in plans}
        # Segment 0 allocation order:
        #   [inputs[:4] | (push_shadow) | shared_combine_output]  <-- shadowed prefix
        #   [output | shared_shared_workspace | per-bucket rank_combine_ready] <-- unshadowed tail
        prefix_sizes = list(input4_sizes)
        if push_dispatch:
            prefix_sizes.append(config.world_size * _push_stride(config))
        inputs_and_push_bytes = sum(page_bytes(n) for n in prefix_sizes)
        shadow = None
        reserved_bytes = 0
        shadow_segment_bytes = None
        bridge_p2p = False
        bridge_probe = False
        if comm_backend == "p2p_split":
            from moe_sm120_mxfp4mxfp8_split.heuristic import select_xnuma_compact_rec
            from moe_sm120_mxfp4mxfp8_split.transport.nccl.shadow import ShadowLayout
            from moe_sm120_mxfp4mxfp8_split.transport.xnuma_layout import (
                XnumaLayout,
                select_xnuma_combine_k,
                select_xnuma_compact_shadow_co,
                select_xnuma_direct_ret,
                select_xnuma_fuse_scatter_k3,
                select_xnuma_tile_fwd,
            )

            from moe_sm120_mxfp4mxfp8_split.runtime.green_context import (
                query_sm_resource_info,
            )

            shadow = ShadowLayout.from_topology(topology, config.rank)
            num_sms = query_sm_resource_info()[0]
            workspace._xnuma_options = {
                bucket: select_xnuma_options(
                    config, bucket, spec, bundle, shadow.num_cross, num_sms
                )
                for bucket, (spec, bundle) in plans.items()
            }
            chunk_counts = {c for c, _ in workspace._xnuma_options.values() if c}
            if len(chunk_counts) > 1:
                raise RuntimeError(
                    f"p2p_split buckets select different chunk counts {chunk_counts}"
                )
            workspace._xnuma_rflags = {
                bucket: select_xnuma_record_flags(
                    config, bucket, chunks, n_cross=shadow.num_cross
                )
                for bucket, (chunks, _) in workspace._xnuma_options.items()
            }
            if chunk_counts and any(
                rf and not workspace._xnuma_options[bucket][0]
                for bucket, rf in workspace._xnuma_rflags.items()
            ):
                raise ValueError(
                    "p2p_split cannot mix span rflags and chunked buckets on one workspace"
                )
            fsplit_env = os.environ.get("MEGAMOE_XNUMA_FSPLIT", "").strip()
            fsplit = (
                int(fsplit_env)
                if fsplit_env
                else (
                    1
                    if (
                        max(buckets) <= 4
                        or min(buckets) >= 512
                        or (shadow.num_cross >= 8 and max(buckets) <= 64)
                    )
                    else 2
                )
            )
            any_rlc = any(
                bool(spec.kernel.rank_local_combine) for spec, _ in plans.values()
            )
            if any_rlc:
                # XnumaLayout rlc and ocomb regions are mutually exclusive on
                # one shared control region; suppress ocomb when any bucket
                # selects K2-side rank_local_combine.
                workspace._xnuma_options = {
                    bucket: (chunks, False)
                    for bucket, (chunks, _oc) in workspace._xnuma_options.items()
                }
            tile_fwd_vals = [
                select_xnuma_tile_fwd(
                    config.world_size,
                    bucket,
                    rlc=bool(plans[bucket][0].kernel.rank_local_combine),
                    ocomb=oc,
                )
                for bucket, (_, oc) in workspace._xnuma_options.items()
            ]
            direct_ret_vals = [
                select_xnuma_direct_ret(
                    tile_fwd=tf,
                    rlc=bool(plans[bucket][0].kernel.rank_local_combine),
                    ocomb=oc,
                    pack=False,
                )
                for tf, (bucket, (_, oc)) in zip(
                    tile_fwd_vals, workspace._xnuma_options.items(), strict=True
                )
            ]
            compact_rec_vals = [
                select_xnuma_compact_rec(
                    bucket,
                    config.world_size,
                    chunks,
                    workspace._xnuma_rflags[bucket],
                    oc,
                )
                for bucket, (chunks, oc) in workspace._xnuma_options.items()
            ]
            region_direct_ret = bool(direct_ret_vals) and all(direct_ret_vals)
            region_fp8_combine = (
                _xnuma_fp8_combine_enabled()
                and any_rlc
                and (not region_direct_ret)
                and (config.hidden % 32 == 0)
            )
            # P0-3 mixed-bucket prefill FP8C: when RLC prefill buckets use FP8
            # combine while smaller non-RLC decode buckets still use BF16 ret,
            # ensure region.ret_stride covers the largest non-RLC bucket too.
            min_ret_stride = 0
            min_stage_stride = 0
            if any_rlc and not region_direct_ret:
                for bucket, (spec, _bundle) in plans.items():
                    if spec.kernel.rank_local_combine:
                        continue
                    b_chunks, b_oc = workspace._xnuma_options[bucket]
                    b_rf = workspace._xnuma_rflags[bucket]
                    b_tf = select_xnuma_tile_fwd(
                        config.world_size, bucket, rlc=False, ocomb=b_oc
                    )
                    b_dr = select_xnuma_direct_ret(
                        tile_fwd=b_tf, rlc=False, ocomb=b_oc, pack=False
                    )
                    if b_dr:
                        continue
                    b_layout = XnumaLayout(
                        world=config.world_size,
                        n_cross=shadow.num_cross,
                        experts_per_rank=config.local_experts,
                        tokens_per_rank=bucket,
                        topk=config.num_topk,
                        hidden=config.hidden,
                        fsplit=fsplit,
                        chunks=b_chunks,
                        rlc=False,
                        ocomb=b_oc,
                        rflags=b_rf,
                        compact_rec=select_xnuma_compact_rec(
                            bucket, config.world_size, b_chunks, b_rf, b_oc
                        ),
                        tile_fwd=b_tf,
                        direct_ret=False,
                        fp8_combine=False,
                    )
                    if b_layout.ret_stride > min_ret_stride:
                        min_ret_stride = b_layout.ret_stride
                    if b_layout.stage_stride > min_stage_stride:
                        min_stage_stride = b_layout.stage_stride
            # One control-region placement for every bucket: commit words are
            # cumulative signal-adds keyed by address (done[j] expects a uniform
            # fsplit across every bucket sharing this epoch). It carries the
            # chunk, rlc/owner-combine, and flagged-record regions if any bucket
            # uses them.
            workspace._xnuma_region = XnumaLayout(
                world=config.world_size,
                n_cross=shadow.num_cross,
                experts_per_rank=config.local_experts,
                tokens_per_rank=max(buckets),
                topk=config.num_topk,
                hidden=config.hidden,
                fsplit=fsplit,
                chunks=max(chunk_counts, default=0),
                rlc=any_rlc,
                ocomb=any(oc for _, oc in workspace._xnuma_options.values()),
                rflags=any(workspace._xnuma_rflags.values()),
                compact_rec=bool(compact_rec_vals) and all(compact_rec_vals),
                tile_fwd=region_direct_ret or (not any_rlc and any(tile_fwd_vals)),
                direct_ret=region_direct_ret,
                fp8_combine=region_fp8_combine,
                min_ret_stride=min_ret_stride,
                min_stage_stride=min_stage_stride,
            )
            bridge_mode = _xnuma_bridge_p2p_mode(True)
            bridge_eligible = _is_single_node_symmetric_2numa(topology, shadow)
            if bridge_mode == "force":
                from moe_sm120_mxfp4mxfp8_split.transport.xnuma_bridge import (
                    XnumaBridgeLayout,
                )

                bridge_p2p = True
                bridge_cursor = 0
                for bucket in sorted(plans):
                    spec, _ = plans[bucket]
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
                    workspace._xnuma_bridge_offsets[bucket] = bridge_cursor
                    bridge_cursor += page_bytes(b_layout.reserved_bytes)
                reserved_bytes = bridge_cursor
            else:
                reserved_bytes = workspace._xnuma_region.reserved_bytes
                if bridge_mode == "auto" and bridge_eligible:
                    from moe_sm120_mxfp4mxfp8_split.transport.xnuma_bridge import (
                        XnumaBridgeLayout,
                    )

                    bridge_max_tokens = _xnuma_bridge_max_tokens()
                    bridge_cursor = page_bytes(reserved_bytes)
                    for bucket in sorted(plans):
                        spec, _ = plans[bucket]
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
                            workspace._xnuma_bridge_offsets[bucket] = bridge_cursor
                            bridge_cursor += page_bytes(b_layout.reserved_bytes)
                    if workspace._xnuma_bridge_offsets:
                        reserved_bytes = bridge_cursor
                        bridge_probe = True
            # P0-2 compact shadow segment sizing: mirror ONLY staged inputs,
            # optional push_shadow, and the cross-NUMA combine_output prefix
            # ([T, 1, H] for compact RLC, [T, K, H] for non-RLC); output,
            # shared_workspace, and rank_combine_ready remain unshadowed.
            compact_shadow_co = select_xnuma_compact_shadow_co(rlc=any_rlc) and not bridge_p2p
            max_rlc_T = max(
                (b for b, (spec, _) in plans.items() if spec.kernel.rank_local_combine),
                default=0,
            )
            max_non_rlc_T = max(
                (b for b, (spec, _) in plans.items() if not spec.kernel.rank_local_combine),
                default=0,
            )
            shadow_co_bytes = max(
                max_rlc_T * (1 if compact_shadow_co else config.num_topk) * config.hidden * 2,
                max_non_rlc_T * config.num_topk * config.hidden * 2,
            )
            shadow_segment_bytes = page_bytes(inputs_and_push_bytes + shadow_co_bytes)
            # before_compute skips the standalone bump kernel and scatter
            # increments epoch at call end, so the shared epoch starts at 1.
            init_epoch = 1
            workspace._xnuma_epoch = torch.full(
                (1,), init_epoch, dtype=torch.int64, device="cuda"
            )
            # P1-4: shrink same-NUMA segment-0 combine_output to [T, n_same, H]
            # on non-bridge RLC buckets that fuse scatter+K3.
            for bucket, (spec, _bundle) in plans.items():
                b_rlc = bool(spec.kernel.rank_local_combine)
                b_oc = workspace._xnuma_options[bucket][1]
                b_tf = select_xnuma_tile_fwd(
                    config.world_size, bucket, rlc=b_rlc, ocomb=b_oc
                )
                b_dr = select_xnuma_direct_ret(
                    tile_fwd=b_tf, rlc=b_rlc, ocomb=b_oc, pack=False
                )
                b_bridge = bridge_p2p or (bucket in workspace._xnuma_bridge_offsets)
                b_fuse = (not b_bridge) and select_xnuma_fuse_scatter_k3(
                    bucket, config.world_size, config.hidden, ocomb=b_oc
                )
                b_compact_sh = select_xnuma_compact_shadow_co(rlc=b_rlc) and not b_bridge
                bucket_combine_k[bucket] = select_xnuma_combine_k(
                    rlc=b_rlc,
                    ocomb=b_oc,
                    direct_ret=b_dr,
                    fuse_scatter_k3=b_fuse,
                    compact_shadow_co=b_compact_sh,
                    world=config.world_size,
                    n_cross=shadow.num_cross,
                    topk=config.num_topk,
                )
        max_co_rows = max(
            (b * bucket_combine_k[b] for b in plans),
            default=config.max_tokens_per_rank * config.num_topk,
        )
        shared_co_bytes = max_co_rows * config.hidden * 2
        sizes = list(prefix_sizes)
        sizes.append(shared_co_bytes)
        sizes.append(output_size)
        if max_shared_ws_bytes > 0:
            sizes.append(max_shared_ws_bytes)
        for bucket, (spec, _bundle) in plans.items():
            if spec.kernel.rank_local_combine:
                sizes.append((bucket + 1) * config.world_size * 4)
        session = create_session(
            rank=config.rank,
            world_size=config.world_size,
            control_group=control_group,
            topology=topology,
            p2p_bytes=sum(page_bytes(n) for n in sizes),
            shadow=shadow,
            reserved_bytes=reserved_bytes,
            shadow_segment_bytes=shadow_segment_bytes,
            bridge_p2p=bridge_p2p,
            bridge_probe=bridge_probe,
        )
        workspace._comm_session = session
    try:
        roots: list[torch.Tensor] = []
        views = []
        push_shadow = None
        input_shapes = _input_shapes(config)
        for shape, dtype in input_shapes[:4]:
            view, root = sym_byte_view(shape, dtype, session=session)
            views.append(view)
            roots.append(root)
        if push_dispatch:
            # Push dispatch: one shadow input span per EP rank, written by
            # that rank's K1, right after this rank's own span.
            push_shadow = sym_zeros(
                (config.world_size * _push_stride(config),),
                torch.uint8,
                session=session,
            )
            roots.append(push_shadow)
        workspace.x, workspace.x_scale, workspace.topk_ids, workspace.topk_weights = views
        if push_shadow is not None and (
            int(push_shadow.data_ptr()) - int(workspace.x.data_ptr())
            != _push_stride(config)
        ):
            raise RuntimeError("push-dispatch shadow must follow the staged inputs")
        workspace.topk_ids.fill_(-1)
        if multi_rank:
            # Allocate ONE shared combine_output inside the shadowed prefix,
            # followed by UNSHADOWED output, shared_workspace, and per-bucket
            # rank_combine_ready.
            shared_co, co_root = sym_byte_view(
                (max_co_rows, config.hidden),
                torch.bfloat16,
                session=session,
            )
            roots.append(co_root)
            workspace._shared_combine_output = shared_co
        out_view, out_root = sym_byte_view(
            input_shapes[4][0], input_shapes[4][1], session=session
        )
        workspace.output = out_view
        roots.append(out_root)
        if multi_rank:
            shared_sw = (
                sym_zeros((max_shared_ws_bytes,), torch.uint8, session=session)
                if max_shared_ws_bytes > 0
                else None
            )
            if shared_sw is not None:
                roots.append(shared_sw)
            workspace._shared_shared_workspace = shared_sw
            for bucket, (spec, bundle) in plans.items():
                rcr = None
                if spec.kernel.rank_local_combine:
                    rcr = sym_zeros(
                        (bucket + 1, config.world_size),
                        torch.int32,
                        session=session,
                    )
                    roots.append(rcr)
                b_ck = bucket_combine_k[bucket]
                workspace._symmetric_buffers[bucket] = (
                    shared_co[: bucket * b_ck].view(bucket, b_ck, config.hidden),
                    shared_sw[: bundle.shared_workspace_bytes]
                    if shared_sw is not None
                    else sym_zeros((0,), torch.uint8, session=None),
                    rcr,
                )
        if session is not None:
            # One offset table serves every suballocation only if all ranks
            # allocated identical sizes in identical order.
            session.verify_symmetric()
        workspace._sym_roots = roots
    except BaseException:
        close_session(session)
        raise
    return workspace


def _frontend_graph_cache_key(
    transformed_weights: TransformedWeights,
    graph_output: torch.Tensor,
    compile_bucket: int,
) -> tuple[int, ...]:
    (fc1_weight, fc1_scale), (fc2_weight, fc2_scale) = transformed_weights
    return tuple(
        tensor.data_ptr() for tensor in (fc1_weight, fc1_scale, fc2_weight, fc2_scale)
    ) + (graph_output.data_ptr(), compile_bucket)


def run_split_mega_moe(
    workspace: MegaMoESm120W4A8Workspace,
    transformed_weights: TransformedWeights,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if workspace._destroyed:
        raise RuntimeError("W4A8 workspace has been destroyed")
    (fc1_weight, fc1_scale), (fc2_weight, fc2_scale) = transformed_weights
    graph_output = workspace.output if output is None else output
    weight_key = _frontend_graph_cache_key(
        transformed_weights, graph_output, workspace._compile_bucket
    )
    frontend = workspace._frontends.get(weight_key)
    if frontend is None:
        frontend = MegaMoESm120W4A8Frontend(
            workspace,
            compile_bucket=workspace._compile_bucket,
            control_group=workspace._control_group,
        )
        workspace._frontends[weight_key] = frontend
    inputs = MegaMoESm120W4A8Inputs(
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
    "COMM_BACKENDS",
    "DECODE_GRAPH_COMPILE_BUCKETS",
    "MegaMoESm120W4A8Config",
    "MegaMoESm120W4A8Inputs",
    "MegaMoESm120W4A8Workspace",
    "allocate_workspace",
    "discover_ep_topology",
    "run_split_mega_moe",
    "select_comm_backend",
    "select_graph_compile_bucket",
    "select_xnuma_early_forwarder",
    "select_xnuma_options",
    "select_xnuma_record_flags",
    "set_compile_tokens_per_rank",
    "workspace_compile_buckets",
]
