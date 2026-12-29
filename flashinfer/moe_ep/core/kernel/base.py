"""Kernel backend ABCs and per-iteration context."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar

if TYPE_CHECKING:
    import torch

    from ....fused_moe.api import QuantFormat

    from ...config import BootstrapConfig, FleetParams
    from ...tensors import EplbRouting, MoEEpTensors
    from ...weights import MoEWeightPack

_T = TypeVar("_T")


@dataclass(frozen=True)
class SplitKernelContext:
    """Per-iteration inputs for a split-path inner kernel."""

    expert_tensors: "torch.Tensor"
    num_tokens: int
    fleet_params: "FleetParams"
    recv_topk_idx: Optional["torch.Tensor"] = None
    recv_topk_weights: Optional["torch.Tensor"] = None
    # Id space of ``recv_topk_idx``. True: GLOBAL expert ids, as the
    # MoEEpCommunication transports deliver them; picks outside this rank's
    # local expert range (another rank's experts, ``invalid_expert_id``) are
    # for the kernel to skip. False: ids local to this rank, with -1 for picks
    # it does not own, as the Fleet/Handle transports deliver them.
    recv_topk_idx_global: bool = False
    recv_count: Optional["torch.Tensor"] = None
    # Per-token scale factors of ``expert_tensors`` when the tokens were
    # quantized before dispatch (see SplitKernelBackend.dispatch_format), one
    # row per received token; None when ``expert_tensors`` is unquantized.
    expert_tensors_scale: Optional["torch.Tensor"] = None
    # [num_tokens, hidden] bfloat16 buffer the kernel may write its output
    # into, such as the communication's combine input region
    # (MoEEpCommunication.get_combine_input_buffer), which the combine then
    # reads in place; None lets the kernel allocate. The kernel returns the
    # tensor it wrote, which need not be this one.
    output: Optional["torch.Tensor"] = None
    # Whether the kernel must write zeros into the ``output`` rows of received
    # tokens without an expert on this rank; False when the combine never
    # reads them (MoEEpCommunication.combine_reads_only_local_expert_rows).
    zero_rows_without_local_expert: bool = True


class SplitKernelBackend(ABC):
    """Compute backend invoked after dispatch on the split EP path."""

    def __init__(self, config: object) -> None:
        self._config = config
        self._transformed_weights: Any = None

    @classmethod
    @abstractmethod
    def kernel_name(cls) -> str: ...

    @classmethod
    def requires_weights(cls) -> bool:
        return True

    def validate_init(  # noqa: B027 - intentional no-op default
        self,
        bootstrap: "BootstrapConfig",
        fleet_params: "FleetParams",
    ) -> None:
        """Optional init-time validation beyond shared checks."""

    def preprocess_weights(
        self,
        weights: "MoEWeightPack",
        fleet_params: "FleetParams",
    ) -> Any:
        """Transform canonical weights into the layout this kernel expects."""
        self._transformed_weights = weights
        return weights

    def pack_dispatch_payload(self, x: "torch.Tensor") -> "torch.Tensor":
        """Optionally transform the token payload before EP dispatch.

        Default: identity (BF16 tokens on the wire). A backend that quantizes
        activations may override this to send a packed quantized payload and
        unpack it in :meth:`compute`. ``FleetParams`` keeps describing the
        LOGICAL bf16 token; the packed row's byte width must not exceed
        ``token_hidden_size * dtype_bytes`` (the transport's per-token byte
        budget)."""
        return x

    @property
    def packs_dispatch_payload(self) -> bool:
        """Whether :meth:`pack_dispatch_payload` sends other bytes than the BF16
        tokens, which the transport must then carry byte for byte."""
        return False

    def dispatch_format(self) -> "Optional[QuantFormat]":
        """Activation format to quantize tokens to before a rank-major dispatch.

        Applies only to the MoEEpCommunication path, whose transports carry
        quantized rows plus a row-aligned scale payload. ``None`` (the default)
        dispatches the unquantized tokens. A backend that returns a format
        implements :meth:`quantize_for_dispatch` and accepts the received
        values with ``SplitKernelContext.expert_tensors_scale`` in
        :meth:`compute`.
        """
        return None

    def quantize_for_dispatch(
        self, x: "torch.Tensor"
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Quantize ``[num_tokens, hidden]`` tokens to :meth:`dispatch_format`.

        Returns ``(values, scales)``, each a 2D tensor with one row per token.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not quantize tokens before dispatch"
        )

    @abstractmethod
    def compute(self, ctx: SplitKernelContext) -> "torch.Tensor": ...

    def destroy(self) -> None:  # noqa: B027 - intentional no-op default
        """Drop per-forward state, which may reference the transport's
        receive buffers. The layer calls this before it destroys the
        transport, whose buffers must not outlive it."""


class MegaKernelBackend(ABC):
    """Fused kernel backend that owns comm + local MoE on the mega EP path."""

    # Backends opt in to returning a workspace-backed output view by setting
    # this capability during backend registration.  Keep the default false so
    # existing backends retain the materializing output path.
    supports_output_view: bool = False
    # The final reduction can write a caller-owned ``t.output`` itself
    # (``forward(direct_output=True)``) and add ``output_addend`` to it.
    supports_direct_output: bool = False
    supports_output_addend: bool = False
    supports_unfinalized_output: bool = False
    supports_live_token_tuning: bool = False
    # Opt-out adapters must support use_cache=False in their knob resolver.
    _default_knobs_from_cache: bool = True
    supports_auto_workspaces: bool = False
    supports_variant_tuning: bool = False
    _knob_cache_module: str

    def __init__(self, config: object) -> None:
        self._config = config
        self._transformed_weights: Any = None
        self._ep_bootstrap: BootstrapConfig | None = None
        self._ep_comm_group: Any = None
        self._ep_rank: int = 0
        self._ep_world_size: int = 0
        # A rank-local session (``MoEEpLocalExperts``) keeps its one-rank
        # bootstrap even where torch.distributed is initialized, and stages
        # only the routes to its global experts ``[begin, end)``.
        self._rank_local: bool = False
        self._local_expert_range: tuple[int, int] | None = None
        self._profile_knobs: dict[tuple[int, int | None], dict] = {}
        self._autotune_winner: dict[str, Any] | None = None

    @classmethod
    def create(cls, config: Any) -> MegaKernelBackend:
        """Construct a backend, including an opt-in variant selector."""
        return cls(config)

    def workspace_override_config(self, config: Any, overrides: dict[str, Any]) -> Any:
        """Apply a workspace's kernel_variant and knobs overrides to the layer config."""
        import dataclasses

        return dataclasses.replace(config, **overrides)

    def workspace_tuning_backend(
        self, config: Any, kernel_variant: str
    ) -> MegaKernelBackend:
        """Build the selector used to prepare a workspace plan."""
        import dataclasses

        from .registry import create_mega_kernel

        return create_mega_kernel(
            dataclasses.replace(config, kernel_variant="auto", knobs="auto")
        )

    def ep_weight_pack(self, weights):
        """Convert the selector's [up, gate] FC1 rows to the backend's input order."""
        return weights

    def batch_invariant_fingerprint(self, fleet_params: FleetParams) -> str | None:
        """Arithmetic receipt when the backend implements a specified BI class."""
        return None

    def ep_selected_config(self, workspace):
        return self.get_tuned_config(workspace)

    def ep_prepare_fixed(self, workspace, weights):
        """Compile a fixed EP plan locally, before any rank launches it."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support fixed EP preparation"
        )

    def ep_validate_selection(self, fleet_params, selection):
        """Validate a cached fixed configuration before collective allocation."""
        import dataclasses

        from flashinfer.autotuner.autotuner import _json_to_tactic
        from .registry import create_mega_kernel

        expected = (
            {"kernel_variant", "knobs"}
            if hasattr(self._config, "kernel_variant")
            else {"knobs"}
        )
        if set(selection) != expected:
            raise ValueError(
                "cached MegaMoE selection fields do not match its configuration"
            )
        fields = {
            "knobs": {k: _json_to_tactic(v) for k, v in selection["knobs"].items()}
        }
        if "kernel_variant" in selection:
            if not hasattr(self._config, "kernel_variant"):
                raise ValueError("this MegaMoE configuration has no kernel_variant")
            fields["kernel_variant"] = selection["kernel_variant"]
        config = dataclasses.replace(self._config, **fields)
        kernel = create_mega_kernel(config)
        kernel.bind_ep_bootstrap(self._ep_bootstrap)
        kernel.validate_init(self._ep_bootstrap, fleet_params)
        if getattr(self._config, "batch_invariant", False):
            self.validate_init(self._ep_bootstrap, fleet_params)
            if kernel.batch_invariant_fingerprint(
                fleet_params
            ) != self.batch_invariant_fingerprint(fleet_params):
                raise ValueError(
                    "cached MegaMoE selection changes the arithmetic fingerprint"
                )

    def ep_force_tune(self, workspace, tensors, weights, output):
        """Run a fresh inner search for an explicitly forced outer search."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support forced EP tuning"
        )

    def ep_tuning_fallback(self):
        import dataclasses

        return dataclasses.replace(self._config, knobs=None)

    def ep_tuning_contract(self, fleet_params):
        """Describe complete-forward tuning support for an outer EP selector."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support complete-EP selection"
        )

    def get_tuned_config(self, workspace: Any = None) -> Any:
        """Return a fixed kernel config for the selected automatic result."""
        import dataclasses

        if not dataclasses.is_dataclass(self._config) or isinstance(self._config, type):
            raise TypeError("this MegaMoE backend does not expose a dataclass config")
        return dataclasses.replace(self._config, knobs=self.get_tuned_knobs(workspace))

    def get_tuned_knobs(self, workspace: Any = None) -> dict[str, Any]:
        """Return a copy of the last completed automatic tuning result."""
        if self._autotune_winner is None:
            raise RuntimeError(
                "MegaMoE has no completed automatic tuning result; "
                "call warmup() on a layer configured with knobs='auto' first"
            )
        return deepcopy(self._autotune_winner)

    @classmethod
    @abstractmethod
    def kernel_name(cls) -> str: ...

    def runtime_requirements(self, bootstrap: "BootstrapConfig") -> frozenset[str]:
        """Process resources this mega kernel needs (``torch_dist``, ``nvshmem``, …)."""
        from ...core.runtime import TORCH_DIST

        return frozenset({TORCH_DIST})

    def bind_ep_bootstrap(self, bootstrap: "BootstrapConfig") -> None:
        """Resolve EP rank/world once; comm group when dist is available."""
        self._ep_bootstrap = bootstrap
        self._ep_rank = bootstrap.rank
        self._ep_world_size = bootstrap.world_size
        self._ep_comm_group = None
        self._try_resolve_ep_comm_group(bootstrap)

    def _try_resolve_ep_comm_group(self, bootstrap: "BootstrapConfig") -> None:
        import torch.distributed as dist

        from ...core.bootstrap_utils import (
            bootstrap_comm_group,
            bootstrap_ep_rank_world,
        )

        if self._rank_local:
            return
        if bootstrap.process_group is not None or dist.is_initialized():
            self._ep_comm_group = bootstrap_comm_group(bootstrap)
            self._ep_rank, self._ep_world_size = bootstrap_ep_rank_world(bootstrap)

    def _ensure_ep_bootstrap(self, bootstrap: "BootstrapConfig") -> None:
        if self._ep_bootstrap is not bootstrap:
            self.bind_ep_bootstrap(bootstrap)
        elif self._ep_comm_group is None:
            self._try_resolve_ep_comm_group(bootstrap)

    @property
    def ep_comm_group(self) -> "torch.distributed.ProcessGroup":
        if self._ep_comm_group is None and self._ep_bootstrap is not None:
            self._try_resolve_ep_comm_group(self._ep_bootstrap)
        if self._ep_comm_group is None:
            raise RuntimeError(
                "EP comm group is unavailable; initialize torch.distributed "
                "or set BootstrapConfig.process_group before workspace allocation"
            )
        return self._ep_comm_group

    @property
    def ep_rank(self) -> int:
        if self._ep_bootstrap is None:
            raise RuntimeError(
                "EP bootstrap is not bound; call bind_ep_bootstrap() first"
            )
        return self._ep_rank

    @property
    def ep_world_size(self) -> int:
        if self._ep_bootstrap is None:
            raise RuntimeError(
                "EP bootstrap is not bound; call bind_ep_bootstrap() first"
            )
        return self._ep_world_size

    def validate_init(  # noqa: B027 - intentional no-op default
        self,
        bootstrap: "BootstrapConfig",
        fleet_params: "FleetParams",
    ) -> None:
        """Optional init-time validation beyond shared checks."""

    def preprocess_weights(
        self,
        weights: "MoEWeightPack",
        fleet_params: "FleetParams",
    ) -> Any:
        """Transform canonical weights into the layout this kernel expects."""
        return weights

    def prepare_workspace(
        self,
        bootstrap: "BootstrapConfig",
        fleet_params: "FleetParams",
    ) -> Any:
        """Bind EP bootstrap (once) and allocate symmetric-memory workspace.

        Workspaces are shared across layer instances through the process-level
        pool when the backend provides a pool key (see
        :mod:`.workspace_pool`): all MoE layers of a model typically have
        identical EP geometry, and per-layer symm buffers multiply NVSHMEM
        heap use and compiled sessions by the layer count.
        """
        self._ensure_ep_bootstrap(bootstrap)
        request = self._workspace_pool_request(fleet_params)
        if request is None:
            return self._allocate_workspace(fleet_params)
        key, factory = request
        from .workspace_pool import acquire_workspace

        return acquire_workspace(key, factory)

    def _tuning_key(self, fleet_params: "FleetParams") -> dict[str, Any]:
        raise NotImplementedError

    def coordinate_workspace_replacement(
        self,
        workspace: Any,
        *,
        num_tokens: int | None = None,
        output_mode: str | None = None,
    ) -> bool:
        """Agree whether later selection needs new storage for captured graphs.

        Called on every EP rank before input staging. Backends may perform a
        collective here; no rank may allocate replacement storage until it returns.
        The workload describes the upcoming call when it is already known.
        """
        return False

    def _tuning_cache(self) -> Any:
        return importlib.import_module(self._knob_cache_module)

    def live_token_buckets(self, fleet_params: "FleetParams") -> list[int]:
        """Offline workload profiles available at this exact capacity."""
        if not self.supports_live_token_tuning:
            return []
        knobs = getattr(self._config, "knobs", None)
        if isinstance(knobs, dict) or knobs == "auto":
            return []
        if knobs is None and not self._default_knobs_from_cache:
            return []
        return self._tuning_cache().live_token_buckets(**self._tuning_key(fleet_params))

    def _workspace_knobs(self, fleet_params: "FleetParams") -> dict | None:
        knobs = getattr(self._config, "knobs", None)
        if isinstance(knobs, dict):
            return knobs
        if knobs == "auto":
            return None
        key = (fleet_params.max_tokens_per_rank, fleet_params.tuning_live_tokens)
        if key not in self._profile_knobs:
            options = {}
            if knobs is None and not self._default_knobs_from_cache:
                options["use_cache"] = False
            self._profile_knobs[key] = self._tuning_cache().resolve_knobs(
                **self._tuning_key(fleet_params),
                live_tokens=fleet_params.tuning_live_tokens,
                **options,
            )[0]
        return self._profile_knobs[key]

    @abstractmethod
    def _allocate_workspace(self, fleet_params: "FleetParams") -> Any:
        """Backend-specific symmetric-memory / workspace allocation."""

    def _workspace_pool_key(self, fleet_params: "FleetParams") -> Any:
        """Hashable sharing key for the workspace pool, or ``None`` (no pool).

        Must capture EVERYTHING baked into the workspace at allocation:
        geometry, EP identity, dtype/kind, clamp, combine wire, config-level
        epilogue scalars, and knobs. Default is unpooled.
        """
        return None

    def _workspace_pool_request(
        self,
        fleet_params: "FleetParams",
    ) -> Optional[tuple[Any, Callable[[], Any]]]:
        """Return one pool key and its matching allocation factory.

        The default preserves the legacy backend contract. Backends whose
        pool key depends on mutable external state can override this hook to
        resolve that state once and capture the same frozen value in both the
        key and factory.
        """
        key = self._workspace_pool_key(fleet_params)
        if key is None:
            return None
        return key, lambda: self._allocate_workspace(fleet_params)

    def validate_forward(  # noqa: B027 - intentional no-op default
        self,
        t: "MoEEpTensors",
        fleet_params: "FleetParams",
        *,
        quantize_input: bool,
    ) -> None:
        """Optional per-iteration validation before staging/compute."""

    def validate_capture_ready(  # noqa: B027 - intentional no-op default
        self,
        workspace: Any,
        transformed_weights: Any,
    ) -> None:
        """Fail before staging if a selected workspace has lazy capture work."""

    def validate_transformed_weights(  # noqa: B027 - intentional no-op default
        self,
        transformed_weights: Any,
        bootstrap: "BootstrapConfig",
        fleet_params: "FleetParams",
    ) -> None:
        """Optional init-time validation for user-supplied kernel-ready weights."""

    def prepare_transformed_weights(
        self,
        transformed_weights: Any,
        bootstrap: "BootstrapConfig",
        fleet_params: "FleetParams",
    ) -> Any:
        """Validate and return the kernel-ready weights the layer will retain."""
        self.validate_transformed_weights(transformed_weights, bootstrap, fleet_params)
        return transformed_weights

    def release_weights(self) -> None:  # noqa: B027 - intentional no-op default
        """Return memory the backend allocated for prepared weights outside
        PyTorch's allocator, where nothing references it any more. The layer
        calls this from ``destroy()`` (and from a constructor that fails) after
        dropping its own references to the weights; ``destroy()``'s caller
        ensures that no CUDA graph capture is underway on the device, on any
        stream, since releasing may synchronize the device."""

    def agree_on_weights(self, step: Callable[[], _T]) -> _T:
        """Run ``step``, a part of the layer's weight preparation at
        construction (e.g. validating the weight pack), and return its result.
        A backend whose weight preparation is a collective step runs it on
        every rank together, so that a rank whose weights fail does not leave
        the others waiting there: every rank raises. By default, locally."""
        return step()

    def set_compile_tokens_per_rank(  # noqa: B027 - intentional no-op default
        self,
        workspace: Any,
        compile_tokens_per_rank: int | None,
    ) -> None:
        """Select an optional per-invocation graph/compile token bucket.

        The workspace capacity remains fixed by ``FleetParams``. Backends that
        specialize kernels for smaller graph buckets override this hook. A
        caller may only provide a non-``None`` value when every EP rank uses
        the same value for the invocation.
        """
        if compile_tokens_per_rank is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support compile token buckets"
            )

    def stage_inputs(  # noqa: B027 - intentional no-op default
        self,
        t: "MoEEpTensors",
        workspace: Any,
        *,
        quantize_input: bool,
    ) -> None:
        """Copy or quantize activations into workspace buffers."""

    def validate_eplb_routing(
        self,
        t: MoEEpTensors,
        fleet_params: FleetParams,
        eplb_routing: EplbRouting,
        *,
        quantize_input: bool,
    ) -> None:
        from ..validation.common import MoEEpConfigError

        raise MoEEpConfigError(
            "This MegaMoE backend does not support logical EPLB routes"
        )

    def stage_inputs_with_eplb(
        self,
        t: MoEEpTensors,
        workspace: Any,
        eplb_routing: EplbRouting,
        *,
        quantize_input: bool,
    ) -> None:
        raise NotImplementedError

    def workspace_output(self, workspace: Any) -> "torch.Tensor":
        """Return the stable output tensor owned by ``workspace``.

        Backends that support zero-copy framework integration override this
        method. Keeping the accessor on the backend avoids exposing private,
        backend-specific workspace layouts to callers.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose a workspace output"
        )

    @abstractmethod
    def compute(
        self,
        workspace: Any,
        transformed_weights: Any,
        *,
        output: "torch.Tensor | None",
    ) -> "torch.Tensor":
        """Run the fused kernel. ``output=None`` (cutedsl backends) returns a
        zero-copy view of the workspace output, valid under stream ordering
        until the next launch on this session's buffers."""

    def _compute_prepared(
        self,
        workspace: Any,
        transformed_weights: Any,
        *,
        output: "torch.Tensor | None",
        direct_output: bool = False,
        output_addend: "torch.Tensor | None" = None,
        before_reduce: "Callable[[], None] | None" = None,
    ) -> "torch.Tensor":
        """Execute immediately after the layer validates and stages a forward.

        Backends may omit checks already covered by that path. Public staged
        execution continues through ``compute``. The three optional keywords
        are passed on only when set, to backends that support them.
        """
        if not direct_output:
            return self.compute(workspace, transformed_weights, output=output)
        options: dict[str, Any] = {
            "direct_output": True,
            "output_addend": output_addend,
            "before_reduce": before_reduce,
        }
        return self.compute(workspace, transformed_weights, output=output, **options)

    def default_workspace_capacities(
        self, fleet_params: FleetParams
    ) -> "tuple[int, ...] | None":
        """Per-rank token capacities the default tactics of this model shape
        and world size were measured at, ascending; None without such a table."""
        return None

    def eager_flat_plan(self, workspace: Any, transformed_weights: Any) -> Any:
        """Backend state for the layer's flat path behind a completed direct
        forward on ``workspace``, or None (not supported)."""
        return None

    def _compute_eager_flat(
        self,
        plan: Any,
        workspace: Any,
        transformed_weights: Any,
        output: "torch.Tensor",
        output_addend: "torch.Tensor | None" = None,
        before_reduce: "Callable[[], None] | None" = None,
    ) -> "torch.Tensor | None":
        """``_compute_prepared(direct_output=True)`` for a launch ``plan`` covers;
        None = nothing was launched and ``before_reduce`` was not called."""
        return None

    def compute_unfinalized(
        self,
        workspace: Any,
        transformed_weights: Any,
        *,
        zero_masked_routes: bool = True,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
        """Return borrowed GEMM2 rows, remaining weights, and route-to-row indices.

        With ``zero_masked_routes=False`` a backend may leave the rows and weights
        of masked routes unspecified instead of zeroing them.
        """
        raise NotImplementedError("this MegaMoE backend cannot defer top-k reduction")

    def rank_local_allocation(self) -> "AbstractContextManager[None]":
        """Scope in which a ``supports_local_experts`` backend allocates the plain
        CUDA workspaces of a rank-local session."""
        raise NotImplementedError("this MegaMoE backend has no rank-local sessions")

    def destroy(self, workspace: Any) -> None:
        """Release durable workspace resources (pool-aware, refcounted)."""
        if workspace is None:
            return
        import torch

        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "mega workspace release cannot run during CUDA graph capture"
            )
        from .workspace_pool import release_workspace

        # Backend-local launch state belongs to this owner even when the
        # physical workspace is pooled with other backend instances.
        self._forget_local_workspace_state(workspace)
        if release_workspace(workspace):
            self._forget_workspace_state(workspace)
            workspace.destroy()

    def _forget_local_workspace_state(self, workspace: Any) -> None:  # noqa: B027
        """Drop this backend instance's memoized state for ``workspace``.

        Called for every owner release, including non-final pooled releases.
        """

    def _forget_workspace_state(self, workspace: Any) -> None:  # noqa: B027
        """Drop process-global state keyed on this workspace's buffers.

        Called on the last release, just before ``workspace.destroy()`` frees
        the buffers (whose addresses the symmetric heap may reuse). Default is
        a no-op; backends with cross-owner memos override this."""
