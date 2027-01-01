"""MoEEpMegaLayer — fused mega-MoE kernel path."""

from __future__ import annotations

import dataclasses
import warnings
import weakref
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

import torch
import torch.nn as nn

from ..config import BootstrapConfig, FleetParams
from ..core.kernel.registry import create_mega_kernel
from ..core.tuning import select_live_bucket
from ..core.runtime import (
    bootstrap_moe_ep_runtime,
    ensure_moe_ep_cuda_device,
    finalize_moe_ep_runtime,
)
from ..core.validation.common import (
    MoEEpConfigError,
    ensure_bootstrap_dist_validated,
    validate_bootstrap_world_size,
    validate_fleet_weights,
)
from ..weights import MoEWeightPack
from .config import MegaConfig

if TYPE_CHECKING:
    from ..core.kernel.base import MegaKernelBackend
    from ..tensors import EplbRouting, MoEEpTensors


@dataclasses.dataclass(frozen=True)
class _WorkspaceScratchGroup:
    workspaces: tuple[Any, ...]
    kernels: tuple[MegaKernelBackend, ...]


class MoEEpMegaWorkspace:
    """Capacity-profile handle owned by one MegaMoE layer.

    Create handles with :meth:`MoEEpMegaLayer.create_workspace` or
    :meth:`MoEEpMegaLayer.create_workspace_group`. Fixed workspaces keep
    stable addresses until destruction. Automatic selection can replace output and scratch storage
    before capture; reacquire output views after selection. Once captured, an
    explicit handle keeps its configuration and addresses until destruction.
    A stable returned-output address additionally requires
    ``return_workspace_view=True`` on a backend that supports output views.

    Creation and destruction are EP collectives. Before destroying a handle,
    callers must synchronize all work and retire every CUDA graph that uses it.
    """

    def __init__(
        self,
        layer: "MoEEpMegaLayer",
        fleet_params: FleetParams,
        backend_workspace: Any,
        *,
        kernel: MegaKernelBackend | None = None,
        scratch_group: _WorkspaceScratchGroup | None = None,
    ) -> None:
        self._layer_ref = weakref.ref(layer)
        self._fleet_params = fleet_params
        self._backend_workspace = backend_workspace
        self._kernel = kernel if kernel is not None else layer._kernel
        self._scratch_group = scratch_group
        self._destroyed = False

    @property
    def max_tokens_per_rank(self) -> int:
        """Maximum live-token count accepted by this handle."""

        return self._fleet_params.max_tokens_per_rank

    @property
    def live_tokens(self) -> int | None:
        """Offline workload bucket; does not limit accepted input shapes."""
        return self._fleet_params.tuning_live_tokens

    @property
    def is_destroyed(self) -> bool:
        """Whether this handle has released its backing workspace."""

        return self._destroyed

    def destroy(self) -> None:
        """Collectively release this profile; idempotent on every rank."""

        if self._destroyed:
            return
        layer = self._layer_ref()
        if layer is None:
            raise MoEEpConfigError(
                "owning MegaMoE layer no longer exists; collective workspace "
                "destruction cannot be completed"
            )
        layer._destroy_workspace_handle(self)


class MoEEpMegaLayer(nn.Module):
    """Fused EP mega kernel — no separate dispatch/combine transport.

    Memory invariant: the source ``MoEWeightPack`` is released as soon as the
    kernel's transformed weights exist — the transformed tensors own the
    memory. Retaining the pack would hold a per-layer dequant copy (multiple
    GB at large-model geometry) across every MoE layer and OOM at model load.
    When ``backend.transformed_weights`` is supplied, the source pack is never
    stored at all.

    CUDA graphs: call :meth:`warmup` on ALL EP ranks first, then capture
    ``forward``. Under capture the output tensor returned at capture time is
    the one the graph writes on every replay — consume that same tensor
    across replays (standard graph practice). Lazy compile/alloc/autotune
    paths raise if they would fire mid-capture instead of corrupting it.
    """

    def __init__(
        self,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
        weights: MoEWeightPack,
        backend: MegaConfig,
    ) -> None:
        super().__init__()
        self._bootstrap = bootstrap
        self._fleet_params = fleet_params
        self._mega_config = backend
        self._megakernel_config = backend.megakernel

        ensure_moe_ep_cuda_device(bootstrap)

        self._kernel = create_mega_kernel(self._megakernel_config)
        self._kernel.bind_ep_bootstrap(bootstrap)
        # id(workspace handle) -> the backend's flat-path plan, or False.
        self._eager_flat_plans: dict[int, Any] = {}
        self._runtime = None
        self._workspace: Any = None
        # Check backend geometry and compiler capabilities before collective
        # runtime initialization.
        self._kernel.validate_init(bootstrap, fleet_params)
        if bootstrap.auto_bootstrap:
            self._runtime = bootstrap_moe_ep_runtime(
                bootstrap,
                self._kernel.runtime_requirements(bootstrap),
            )

        self._weights: Optional[MoEWeightPack] = (
            weights if backend.transformed_weights is None else None
        )
        self._transformed: Optional[Any] = None
        self._default_workspace_handle: MoEEpMegaWorkspace | None = None
        # Strong tracking is intentional: workspace create/destroy is an EP
        # collective and therefore must never be triggered by rank-local GC.
        # Dict insertion order gives every EP rank the same reverse-allocation
        # collective teardown order. Automatic handles own independent storage.
        self._workspaces: dict[int, MoEEpMegaWorkspace] = {}
        # Offline live-token profiles at the default capacity, read once, and
        # the handles that calls without a workspace selected from them.
        self._live_buckets: tuple[int, ...] | None = None
        self._live_profiles: dict[int, MoEEpMegaWorkspace] = {}
        self._retired_tuning_workspaces: list[Any] = []
        self._preprocessing_count = 0
        self._destroyed = False
        self._bootstrap_validated = False
        self._forward_signatures: dict[int, tuple[Any, ...]] = {}
        self._staged_kernel: MegaKernelBackend | None = None
        self._staged_workspace: Any = None
        self._staged_transformed: Any = None

        try:
            validate_bootstrap_world_size(bootstrap)

            def validate_pack() -> None:
                if backend.transformed_weights is None:
                    if not backend.preprocess_weights:
                        raise MoEEpConfigError(
                            "preprocess_weights=False requires "
                            "MegaConfig.transformed_weights at init"
                        )
                    validate_fleet_weights(
                        weights,
                        fleet_params,
                        bootstrap.world_size,
                        **(
                            {"allow_shared_expert": True}
                            if getattr(self._kernel, "supports_shared_expert", False)
                            else {}
                        ),
                    )

            # With the backend's weight preparation, where that is a collective
            # step: a rank whose pack is rejected (or that has neither weights
            # to preprocess nor kernel-ready ones) then fails every rank instead
            # of leaving them waiting in it. Also with kernel-ready weights
            # (the preparation checks those), so that the ranks issue the same
            # collective steps whichever weight input each has.
            self._kernel.agree_on_weights(validate_pack)

            if backend.transformed_weights is not None:
                self._transformed = self._kernel.prepare_transformed_weights(
                    backend.transformed_weights,
                    self._bootstrap,
                    self._fleet_params,
                )
                # Execution reads only the prepared weights; where the backend
                # copied the caller's tensors (e.g. into a die placement), the
                # caller decides whether to keep them.
                self._mega_config = dataclasses.replace(
                    backend, transformed_weights=None
                )
            elif backend.preprocess_weights:
                self._preprocess_weights()
        except Exception:
            # As destroy() releases them: the weights (and memory the backend
            # placed for them), then the runtime reference this layer took.
            self._transformed = None
            self._weights = None
            try:
                self._kernel.release_weights()
            finally:
                if self._runtime is not None:
                    finalize_moe_ep_runtime(self._runtime)
                    self._runtime = None
                self._destroyed = True
            raise

    @property
    def batch_invariant_fingerprint(self) -> str | None:
        """The arithmetic receipt of a batch-invariant layer; None in ordinary mode.

        Its scope additionally fixes the architecture, compiler/software stack,
        EP topology and expert placement. Batch and workspace capacity do not
        enter it. Routing IDs and weights are supplied by the caller.
        """
        if not getattr(self._megakernel_config, "batch_invariant", False):
            return None
        return self._kernel.batch_invariant_fingerprint(self._fleet_params)

    def _preprocess_weights(self) -> None:
        if self._transformed is not None:
            return
        assert self._weights is not None, (
            "source weight pack was released but no transformed weights exist"
        )
        self._transformed = self._kernel.preprocess_weights(
            self._weights, self._fleet_params
        )
        self._preprocessing_count += 1
        self._weights = None

    def _ensure_workspace(self) -> Any:
        if self._default_workspace_handle is not None:
            return self._default_workspace_handle._backend_workspace
        if self._workspace is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise MoEEpConfigError(
                    "mega workspace allocation (symmetric heap) cannot run "
                    "during CUDA graph capture; call warmup() on all EP ranks "
                    "before capturing"
                )
            self._workspace = self._kernel.prepare_workspace(
                self._bootstrap, self._fleet_params
            )
        return self._workspace

    def live_token_buckets(self, max_tokens_per_rank: int) -> list[int]:
        """Read offline live-token profiles before capture (same cache on all ranks)."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError("Read live-token profiles before CUDA graph capture")
        return self._kernel.live_token_buckets(
            dataclasses.replace(
                self._fleet_params,
                max_tokens_per_rank=max_tokens_per_rank,
                tuning_live_tokens=None,
            )
        )

    def tune_workspace(
        self,
        t: MoEEpTensors,
        max_tokens_per_rank: int,
        *,
        kernel_variant: Literal["auto", "inference", "genphase"] = "auto",
    ) -> Any | None:
        """Select fixed variant and knobs before allocating a serving workspace.

        Call on all EP ranks before capture with the same capacity and a
        representative local batch of physical routes. The active
        autotune_v2 context controls whether a cache miss runs a search.
        Specify ``kernel_variant`` to search only that variant's knobs.
        Cache hits use input metadata without allocating a workspace or
        launching a forward. Trials on a miss may write to t.output.
        Returns None if the backend has no variant tuner, the operation is
        skipped, or replay has no matching result.

        For a returned config ``winner``, allocate the serving workspace with
        ``create_workspace(max_tokens_per_rank, kernel_variant=winner.kernel_variant,
        knobs=winner.knobs)`` and warm it before capture.
        """
        if self._destroyed:
            raise MoEEpConfigError("MegaMoE layer has been destroyed")
        if not self._kernel.supports_variant_tuning:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError("MegaMoE workspace tuning cannot run during capture")

        from ..backends.mega.kernel.variant_selection import VariantBackend
        from ..core.selection import Collective

        def prepare():
            if isinstance(max_tokens_per_rank, bool) or not isinstance(
                max_tokens_per_rank, int
            ):
                raise TypeError("max_tokens_per_rank must be an int")
            if max_tokens_per_rank <= 0:
                raise ValueError("max_tokens_per_rank must be positive")
            if kernel_variant not in ("auto", "inference", "genphase"):
                raise ValueError(
                    "kernel_variant must be 'auto', 'inference', or 'genphase'"
                )
            fleet = dataclasses.replace(
                self._fleet_params,
                max_tokens_per_rank=max_tokens_per_rank,
                tuning_live_tokens=None,
            )
            kernel = self._kernel.workspace_tuning_backend(
                self._megakernel_config, kernel_variant
            )
            assert isinstance(kernel, VariantBackend)
            kernel.bind_ep_bootstrap(self._bootstrap)
            quantize_input = self._resolve_quantize_input(t)
            kernel.validate_forward(t, fleet, quantize_input=quantize_input)
            self._validate_caller_output(t, fleet)
            return kernel, fleet, self.get_transformed_weights(), quantize_input

        kernel, fleet, weights, quantize_input = Collective(self._bootstrap).prepare(
            prepare
        )
        return kernel.tune_workspace(
            fleet,
            t,
            weights,
            quantize_input=quantize_input,
            kernel_variant=kernel_variant,
        )

    def _live_profile(self, t: "MoEEpTensors") -> MoEEpMegaWorkspace | None:
        """Select the offline live-token profile of a call without a workspace.

        ``t.runtime_max_tokens_per_rank`` is the call's largest live token count
        over the EP ranks, the same on every rank. On a layer with offline
        live-token profiles at its capacity it selects one by the cache's
        lookup rule. ``None`` means the default workspace serves the call:
        without a hint, without profiles, or when the default profile is the
        selected one. A profile's first call allocates its workspace
        collectively, so it must run eagerly before CUDA graph capture.
        """
        hint = t.runtime_max_tokens_per_rank
        if hint is None:
            return None
        if self._live_buckets is None:
            self._live_buckets = tuple(
                self._kernel.live_token_buckets(
                    dataclasses.replace(self._fleet_params, tuning_live_tokens=None)
                )
            )
        buckets = self._live_buckets
        if not buckets:
            return None
        capacity = self._fleet_params.max_tokens_per_rank
        if (
            isinstance(hint, bool)
            or not isinstance(hint, int)
            or not max(t.num_tokens, 1) <= hint <= capacity
        ):
            raise MoEEpConfigError(
                "runtime_max_tokens_per_rank must be an int that covers this "
                f"batch within capacity {capacity}, got {hint!r}"
            )
        bucket = select_live_bucket(buckets, hint)
        default = self._fleet_params.tuning_live_tokens
        if bucket == select_live_bucket(
            buckets, capacity if default is None else default
        ):
            return None
        handle = self._live_profiles.get(bucket)
        if handle is None or self._workspaces.get(id(handle)) is not handle:
            # create_workspace refuses a second fixed handle of a (capacity,
            # live_tokens) profile, so the explicit handle of this profile
            # serves the call, including one with its own knobs or
            # kernel_variant.
            handle = next(
                (
                    existing
                    for existing in self._workspaces.values()
                    if (existing.max_tokens_per_rank, existing.live_tokens)
                    == (capacity, bucket)
                ),
                None,
            )
        if handle is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise MoEEpConfigError(
                    f"the live-token profile {bucket} selected by "
                    f"runtime_max_tokens_per_rank={hint} has no workspace; run "
                    "one eager forward with this hint on all EP ranks before "
                    "CUDA graph capture"
                )
            handle = self.create_workspace(capacity, live_tokens=bucket)
        self._live_profiles[bucket] = handle
        return handle

    def create_workspace(
        self,
        max_tokens_per_rank: int,
        *,
        live_tokens: int | None = None,
        knobs: dict[str, Any] | None = None,
        kernel_variant: str | None = None,
    ) -> MoEEpMegaWorkspace:
        """Allocate one reusable capacity profile for this layer.

        The handle reuses this layer's transformed weights. Omit
        ``kernel_variant`` and ``knobs`` to inherit the layer's configuration.
        A dictionary selects fixed knobs and is copied before allocation.
        The default workspace must be unallocated when overriding its profile.

        Fixed configurations allow one handle per capacity/profile. Backends
        supporting automatic handles allocate independent storage on every
        call, with separate tuning state and shared transformed weights.
        ``live_tokens`` selects an offline workload profile without shrinking
        capacity. Explicit knobs take precedence over that profile's cache.
        ``live_tokens=None`` selects full capacity, even when the layer has a
        different default tuning profile. Fixed handles retain compiled tactics
        and stable addresses.
        Automatic handles warn when ``live_tokens`` is supplied because
        selection uses the actual warmup or forward batch size.
        Call collectively with matching arguments on all EP ranks before
        capture.
        """
        fleet_params, kernel, is_default, automatic = self._workspace_request(
            max_tokens_per_rank,
            live_tokens=live_tokens,
            knobs=knobs,
            kernel_variant=kernel_variant,
        )
        kernel.validate_init(self._bootstrap, fleet_params)
        if is_default and self._workspace is not None and not automatic:
            # Transfer the lazy default's pooled reference to the explicit handle.
            backend_workspace = self._workspace
            self._workspace = None
        else:
            backend_workspace = kernel.prepare_workspace(self._bootstrap, fleet_params)
        return self._register_workspace(
            fleet_params, kernel, backend_workspace, is_default
        )

    def create_workspace_group(
        self, profiles: Sequence[dict[str, Any]]
    ) -> tuple[MoEEpMegaWorkspace, ...]:
        """Allocate fixed MegaMoE workspaces with one rank-local scratch allocation.

        Each profile is a dictionary of :meth:`create_workspace` arguments.
        Call on all EP ranks with the same profile order before capture.
        Run forwards and graph replays using the group in order on one stream.
        Retire graphs before destroying their handles.
        """
        if self._destroyed:
            raise MoEEpConfigError("MegaMoE layer has been destroyed")
        requests = []

        def prepare_plans():
            if len(profiles) < 2:
                raise MoEEpConfigError("scratch sharing requires at least two profiles")
            seen = set()
            for profile in profiles:
                request = self._workspace_request(**profile)
                fleet, kernel, is_default, automatic = request
                if automatic:
                    raise MoEEpConfigError("select fixed knobs before sharing scratch")
                if is_default and self._workspace is not None:
                    raise MoEEpConfigError("the default workspace is already allocated")
                key = (fleet.max_tokens_per_rank, fleet.tuning_live_tokens)
                if key in seen:
                    raise MoEEpConfigError("duplicate MegaMoE workspace profile")
                seen.add(key)
                requests.append(request)
            return tuple((kernel, fleet) for fleet, kernel, _, _ in requests)

        workspaces: tuple[Any, ...]
        if torch.cuda.get_device_capability() in ((10, 0), (10, 3)):
            from ..backends.mega.kernel.sm100.shared_scratch import (
                acquire_shared_scratch_group,
            )

            workspaces = acquire_shared_scratch_group(
                self._kernel, self._bootstrap, prepare_plans
            )
        else:
            from ..backends.mega.kernel.sm107.shared_scratch import (
                acquire_shared_scratch_group as acquire_rubin_group,
            )

            workspaces = acquire_rubin_group(
                self._kernel, self._bootstrap, prepare_plans
            )
        scratch_group = _WorkspaceScratchGroup(
            workspaces, tuple(kernel for _, kernel, _, _ in requests)
        )
        return tuple(
            self._register_workspace(
                fleet, kernel, workspace, is_default, scratch_group=scratch_group
            )
            for (fleet, kernel, is_default, _), workspace in zip(
                requests, workspaces, strict=True
            )
        )

    def _workspace_request(
        self,
        max_tokens_per_rank: int,
        *,
        live_tokens: int | None = None,
        knobs: dict[str, Any] | None = None,
        kernel_variant: str | None = None,
    ) -> tuple[FleetParams, MegaKernelBackend, bool, bool]:
        if isinstance(max_tokens_per_rank, bool) or not isinstance(
            max_tokens_per_rank, int
        ):
            raise TypeError("max_tokens_per_rank must be an int")
        if max_tokens_per_rank <= 0:
            raise ValueError("max_tokens_per_rank must be positive")
        if self._destroyed:
            raise MoEEpConfigError("MegaMoE layer has been destroyed")
        automatic = getattr(self._megakernel_config, "knobs", None) == "auto"
        if automatic and not self._kernel.supports_auto_workspaces:
            raise MoEEpConfigError(
                "create_workspace() requires fixed/offline-tuned knobs; "
                "knobs='auto' has mutable per-capacity tuning state"
            )
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError(
                "MegaMoE workspace allocation cannot run during CUDA graph capture"
            )
        automatic = automatic and knobs is None
        if (
            live_tokens is not None
            and not automatic
            and not self._kernel.supports_live_token_tuning
        ):
            raise MoEEpConfigError("This backend does not support live-token tuning")
        if automatic and live_tokens is not None:
            warnings.warn(
                "live_tokens is ignored for automatic tuning; selection uses "
                "the actual warmup or forward batch size",
                UserWarning,
                stacklevel=2,
            )
        profile_key = (max_tokens_per_rank, live_tokens)
        if not automatic and any(
            (handle.max_tokens_per_rank, handle.live_tokens) == profile_key
            for handle in self._workspaces.values()
        ):
            raise MoEEpConfigError(
                "a MegaMoE workspace profile for max_tokens_per_rank="
                f"{max_tokens_per_rank}, live_tokens={live_tokens} already exists on this layer"
            )
        is_default_profile = (
            max_tokens_per_rank == self._fleet_params.max_tokens_per_rank
            and live_tokens == self._fleet_params.tuning_live_tokens
        )
        kernel = self._kernel
        if knobs is not None and not isinstance(knobs, dict):
            raise TypeError("workspace knobs must be a dictionary or None")
        if knobs is not None or kernel_variant is not None:
            if not dataclasses.is_dataclass(self._megakernel_config) or isinstance(
                self._megakernel_config, type
            ):
                raise MoEEpConfigError(
                    "this MegaMoE backend does not support workspace overrides"
                )
            overrides: dict[str, Any] = {}
            if knobs is not None:
                if not hasattr(self._megakernel_config, "knobs"):
                    raise MoEEpConfigError(
                        "this MegaMoE backend does not support knobs"
                    )
                overrides["knobs"] = deepcopy(knobs)
            if kernel_variant is not None:
                if not hasattr(self._megakernel_config, "kernel_variant"):
                    raise MoEEpConfigError(
                        "this MegaMoE backend does not support kernel_variant"
                    )
                overrides["kernel_variant"] = kernel_variant
            if is_default_profile and self._workspace is not None:
                raise MoEEpConfigError(
                    "cannot override an already allocated default workspace"
                )
            kernel = create_mega_kernel(
                self._kernel.workspace_override_config(
                    self._megakernel_config, overrides
                )
            )
            kernel.bind_ep_bootstrap(self._bootstrap)
        fleet_params = dataclasses.replace(
            self._fleet_params,
            max_tokens_per_rank=max_tokens_per_rank,
            tuning_live_tokens=live_tokens,
        )
        return fleet_params, kernel, is_default_profile, automatic

    def _register_workspace(
        self,
        fleet_params: FleetParams,
        kernel: MegaKernelBackend,
        backend_workspace: Any,
        is_default: bool,
        *,
        scratch_group: _WorkspaceScratchGroup | None = None,
    ) -> MoEEpMegaWorkspace:
        handle = MoEEpMegaWorkspace(
            self,
            fleet_params,
            backend_workspace,
            kernel=kernel,
            scratch_group=scratch_group,
        )
        self._workspaces[id(handle)] = handle
        if (
            is_default
            and self._workspace is None
            and self._default_workspace_handle is None
        ):
            self._default_workspace_handle = handle
        return handle

    def _resolve_workspace(
        self,
        workspace: MoEEpMegaWorkspace | None,
    ) -> tuple[FleetParams, Any, MegaKernelBackend]:
        if workspace is None:
            if self._destroyed:
                raise MoEEpConfigError("MegaMoE layer has been destroyed")
            if self._default_workspace_handle is None:
                return self._fleet_params, self._ensure_workspace(), self._kernel
            workspace = self._default_workspace_handle
        if not isinstance(workspace, MoEEpMegaWorkspace):
            raise TypeError(
                "workspace must be created by MoEEpMegaLayer.create_workspace()"
            )
        if workspace._layer_ref() is not self:
            raise MoEEpConfigError("MegaMoE workspace belongs to a different layer")
        if workspace._destroyed or workspace._backend_workspace is None:
            raise MoEEpConfigError("MegaMoE workspace has been destroyed")
        if self._workspaces.get(id(workspace)) is not workspace:
            raise MoEEpConfigError(
                "MegaMoE workspace was not created by this layer or is no longer active"
            )
        return workspace._fleet_params, workspace._backend_workspace, workspace._kernel

    def _destroy_workspace_handle(self, workspace: MoEEpMegaWorkspace) -> None:
        if workspace._destroyed:
            return
        if self._workspaces.get(id(workspace)) is not workspace:
            raise MoEEpConfigError(
                "MegaMoE workspace was not created by this layer or is no longer active"
            )
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError(
                "MegaMoE workspace destruction cannot run during CUDA graph capture"
            )
        backend_workspace = workspace._backend_workspace
        if backend_workspace is not None:
            scratch_group = workspace._scratch_group
            if scratch_group is None:
                workspace._kernel.destroy(backend_workspace)
            else:
                from ..core.kernel.workspace_pool import release_workspace

                workspace._kernel._forget_local_workspace_state(backend_workspace)
                if release_workspace(scratch_group.workspaces):
                    members = zip(
                        scratch_group.kernels, scratch_group.workspaces, strict=True
                    )
                    for kernel, member in reversed(tuple(members)):
                        kernel._forget_workspace_state(member)
                        member.destroy()
                workspace._scratch_group = None
            self._forward_signatures.pop(id(backend_workspace), None)
            if self._staged_workspace is backend_workspace:
                self._staged_kernel = None
                self._staged_workspace = None
                self._staged_transformed = None
        # Commit the closed state only after the collective backend release
        # succeeds.  A failed release remains retryable on every rank.
        workspace._destroyed = True
        workspace._backend_workspace = None
        if self._default_workspace_handle is workspace:
            self._default_workspace_handle = None
        if self._workspaces.get(id(workspace)) is workspace:
            del self._workspaces[id(workspace)]
        self._eager_flat_plans.pop(id(workspace), None)

    @property
    def supports_output_view(self) -> bool:
        """Whether ``forward(return_workspace_view=True)`` is supported."""
        return self._kernel.supports_output_view

    @property
    def default_workspace_capacities(self) -> tuple[int, ...] | None:
        """Per-rank token capacities the backend's default tactics for this
        layer were measured at (create workspaces with these), or None."""
        return self._kernel.default_workspace_capacities(self._fleet_params)

    @property
    def supports_direct_output(self) -> bool:
        """Whether ``forward(direct_output=True)`` is supported."""
        return self._kernel.supports_direct_output

    @property
    def supports_output_addend(self) -> bool:
        """Whether ``forward(direct_output=True, output_addend=...)`` is supported."""
        return self._kernel.supports_output_addend

    @property
    def output_buffer(self) -> torch.Tensor:
        """Zero-copy output owned by the current default workspace.

        Reacquire after automatic selection or default-workspace replacement.
        Captured graphs keep writing to their original workspace's output.
        """
        _, backend_workspace, kernel = self._resolve_workspace(None)
        return kernel.workspace_output(backend_workspace)

    def get_transformed_weights(self) -> Any:
        """Return writable aliases of the prepared tensors used by execution.

        The structure and tensor layouts are backend-specific, matching
        ``MegaConfig.transformed_weights``. No tensors are copied. Callers
        implementing expert migration must move every per-expert tensor and
        any separately supplied per-expert normalization state together.

        In-place updates preserve CUDA graph bindings. Finish previous reads
        and weight transfers before publishing routing for the new placement;
        keep tensor addresses, physical slot capacity, and EP membership fixed.
        """
        if self._destroyed:
            raise MoEEpConfigError("MegaMoE layer has been destroyed")
        if self._transformed is None:
            self._preprocess_weights()
        assert self._transformed is not None
        return self._transformed

    def warmup(
        self,
        t: Optional["MoEEpTensors"] = None,
        *,
        workspace: MoEEpMegaWorkspace | None = None,
        eplb_routing: EplbRouting | None = None,
    ) -> None:
        """Run one full eager forward so ``forward`` becomes graph-capturable.

        Completes lazy allocation, compilation, automatic cache selection and
        any search enabled by the current v2 context, then executes a forward
        and synchronizes the device. Later automatic selection can replace
        a captured default workspace while retaining its
        old storage until layer destruction. Explicit handles remain fixed
        after capture; create another handle when they need further tuning.

        COLLECTIVE: call on ALL EP ranks together before any rank starts
        capturing (the kernel has cross-rank device-side barriers, and the
        lazy steps include collective symmetric-heap allocation).

        ``t`` defaults to a max-shape dummy batch. Pass a real batch when
        ``quantize_input=False`` — pre-quantized activations and scales
        cannot be fabricated here.

        For logical EPLB routes, warm each staging path with a nonempty batch
        and the EPLB buffers on every EP rank. A zero-row batch does not compile
        the packed stager. Disable EPLB recording during warmup.
        """
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError(
                "MegaMoE warmup cannot run during CUDA graph capture"
            )
        uses_dummy_input = t is None
        if t is None:
            if eplb_routing is not None:
                raise MoEEpConfigError("EPLB warmup requires explicit logical routes")
            if not self._mega_config.quantize_input:
                raise MoEEpConfigError(
                    "warmup() cannot build a dummy pre-quantized batch; pass "
                    "MoEEpTensors explicitly when quantize_input=False"
                )
        fleet_params, _backend_workspace, _kernel = self._resolve_workspace(workspace)
        if t is None:
            from ..tensors import MoEEpTensors

            fp = fleet_params
            device = torch.device("cuda", torch.cuda.current_device())
            # Every mega kernel config declares top_k: int; the MegaConfig
            # field is duck-typed `object` (kernel-specific config union).
            top_k = int(self._megakernel_config.top_k)  # type: ignore[attr-defined]
            num_tokens = fp.max_tokens_per_rank
            t = MoEEpTensors(
                hidden_states=torch.zeros(
                    num_tokens,
                    fp.token_hidden_size,
                    dtype=torch.bfloat16,
                    device=device,
                ),
                # Distinct in-range experts per row (top_k <= num_experts is
                # validated at init), spread across all experts.
                topk_ids=(
                    torch.arange(num_tokens * top_k, device=device) % fp.num_experts
                ).view(num_tokens, top_k),
                topk_weights=torch.full(
                    (num_tokens, top_k),
                    1.0 / top_k,
                    dtype=torch.float32,
                    device=device,
                ),
            )
        if self._kernel.supports_unfinalized_output and eplb_routing is None:
            self.forward_unfinalized(t, workspace=workspace)
        else:
            # Output-view-capable backends capture their internal graph against a
            # stable workspace address. Warming that path is what makes a later
            # outer CUDA Graph capture safe.
            self.forward(
                t,
                workspace=workspace,
                return_workspace_view=(
                    self.supports_output_view
                    and t.output is None
                    and getattr(self._megakernel_config, "knobs", None) != "auto"
                ),
                eplb_routing=eplb_routing,
            )
        torch.cuda.synchronize()
        if uses_dummy_input:
            # The synthetic routing ids are int64, but some backends accept
            # multiple input dtypes. Let the first real batch establish the
            # steady-state signature instead of pinning it to the dummy batch.
            _, warmed_workspace, _ = self._resolve_workspace(workspace)
            self._forward_signatures.pop(id(warmed_workspace), None)

    def get_tuned_knobs(
        self, *, workspace: MoEEpMegaWorkspace | None = None
    ) -> dict[str, Any]:
        """Return the selected knobs after a successful ``knobs="auto"`` warmup.

        ``workspace=None`` selects the default workspace. Pass an explicit
        handle to inspect that handle's result independently of other workspaces.
        The returned dictionary is a copy and can be passed as ``knobs`` when
        constructing a fixed layer with the same kernel configuration and
        capacity. This call does not allocate, tune or read a cache file.
        It raises if the layer is destroyed or has no automatic tuning result.
        """
        if self._destroyed:
            raise MoEEpConfigError("MegaMoE layer has been destroyed")
        handle = workspace if workspace is not None else self._default_workspace_handle
        if handle is not None:
            _, backend_workspace, kernel = self._resolve_workspace(handle)
        else:
            # Introspection must not trigger lazy workspace allocation.
            backend_workspace, kernel = self._workspace, self._kernel
        return kernel.get_tuned_knobs(backend_workspace)

    def get_tuned_config(self, *, workspace: MoEEpMegaWorkspace | None = None) -> Any:
        """Return a fixed kernel config, including the selected variant and knobs.

        Pass it as ``MegaConfig(megakernel=...)`` when reconstructing a layer
        with the same geometry and weights. This call does not allocate or tune.
        """
        if self._destroyed:
            raise MoEEpConfigError("MegaMoE layer has been destroyed")
        handle = workspace if workspace is not None else self._default_workspace_handle
        if handle is not None:
            _, backend_workspace, kernel = self._resolve_workspace(handle)
        else:
            backend_workspace, kernel = self._workspace, self._kernel
        return kernel.get_tuned_config(backend_workspace)

    @staticmethod
    def _validate_caller_output(t: MoEEpTensors, fleet_params: FleetParams) -> None:
        caller_output = t.output
        if caller_output is not None and (
            caller_output.dtype != torch.bfloat16
            or caller_output.device != t.hidden_states.device
            or caller_output.ndim != 2
            or caller_output.shape[0] < t.num_tokens
            or caller_output.shape[1] != fleet_params.token_hidden_size
        ):
            raise MoEEpConfigError(
                "MegaMoE caller output must be a bf16 CUDA tensor with shape "
                f"at least ({t.num_tokens}, {fleet_params.token_hidden_size}); "
                f"got shape={tuple(caller_output.shape)}, "
                f"dtype={caller_output.dtype}, device={caller_output.device}"
            )

    def _resolve_quantize_input(self, t: "MoEEpTensors") -> bool:
        if not self._mega_config.quantize_input:
            return False
        if t.hidden_states.dtype != torch.bfloat16:
            raise MoEEpConfigError(
                f"MegaConfig.quantize_input=True expects bf16 hidden_states; "
                f"got {t.hidden_states.dtype}. Set quantize_input=False and provide "
                f"MoEEpTensors.scales for pre-quantized activations."
            )
        return True

    @staticmethod
    def _input_signature(t: "MoEEpTensors") -> tuple[Any, ...]:
        signature = (
            t.hidden_states.device,
            t.hidden_states.dtype,
            t.hidden_states.ndim,
            t.hidden_states.shape[1] if t.hidden_states.ndim > 1 else None,
            t.topk_ids.device,
            t.topk_ids.dtype,
            t.topk_ids.ndim,
            t.topk_ids.shape[1] if t.topk_ids.ndim > 1 else None,
            t.topk_weights.device,
            t.topk_weights.dtype,
            t.topk_weights.ndim,
            t.topk_weights.shape[1] if t.topk_weights.ndim > 1 else None,
        )

        if (
            getattr(t, "shared_hidden_states", None) is not None
            or getattr(t, "shared_scales", None) is not None
        ):
            signature += tuple(
                None
                if value is None
                else (value.device, value.dtype, value.ndim, tuple(value.shape[1:]))
                for value in (
                    getattr(t, "shared_hidden_states", None),
                    getattr(t, "shared_scales", None),
                )
            )
        return signature

    def _prepare_inputs(
        self,
        t: "MoEEpTensors",
        *,
        workspace: MoEEpMegaWorkspace | None = None,
        compile_tokens_per_rank: int | None = None,
        eplb_routing: EplbRouting | None = None,
        output_mode: str | None = None,
    ) -> tuple[FleetParams, Any, MegaKernelBackend, bool, Any]:
        if (
            compile_tokens_per_rank is not None
            and compile_tokens_per_rank < t.num_tokens
        ):
            raise MoEEpConfigError(
                "compile_tokens_per_rank cannot be smaller than the live token count"
            )
        if not self._bootstrap_validated:
            ensure_bootstrap_dist_validated(self._bootstrap)
            self._bootstrap_validated = True

        if workspace is None:
            if self._destroyed:
                raise MoEEpConfigError("MegaMoE layer has been destroyed")
            workspace = self._live_profile(t)
        if workspace is None:
            fleet_params = self._fleet_params
            if self._default_workspace_handle is None:
                backend_workspace = self._workspace
                kernel = self._kernel
            else:
                backend_workspace = self._default_workspace_handle._backend_workspace
                kernel = self._default_workspace_handle._kernel
        else:
            fleet_params, backend_workspace, kernel = self._resolve_workspace(workspace)
        quantize_input = self._resolve_quantize_input(t)
        if eplb_routing is not None:
            kernel.validate_eplb_routing(
                t, fleet_params, eplb_routing, quantize_input=quantize_input
            )
        signature = self._input_signature(t)
        validation_key = None if backend_workspace is None else id(backend_workspace)
        previous_signature = (
            None
            if validation_key is None
            else self._forward_signatures.get(validation_key)
        )
        if previous_signature is None:
            kernel.validate_forward(
                t,
                fleet_params,
                quantize_input=quantize_input,
            )
        elif signature != previous_signature:
            raise MoEEpConfigError(
                "MegaMoE steady-state input signature changed; the backend "
                "requires stable device, dtype, rank, hidden size, and top-k"
            )
        elif t.num_tokens > fleet_params.max_tokens_per_rank:
            raise MoEEpConfigError(
                f"{t.num_tokens} tokens exceed max_tokens_per_rank="
                f"{fleet_params.max_tokens_per_rank}"
            )

        if backend_workspace is None:
            backend_workspace = self._ensure_workspace()
            validation_key = id(backend_workspace)
        if workspace is None and kernel.coordinate_workspace_replacement(
            backend_workspace, num_tokens=t.num_tokens, output_mode=output_mode
        ):
            replacement = kernel.prepare_workspace(self._bootstrap, fleet_params)
            if self._default_workspace_handle is None:
                self._retired_tuning_workspaces.append(backend_workspace)
            # Explicit handles keep their original storage and destruction API.
            self._default_workspace_handle = None
            self._workspace = backend_workspace = replacement
            validation_key = id(backend_workspace)
            previous_signature = None
        if previous_signature is None:
            assert validation_key is not None
            self._forward_signatures[validation_key] = signature

        transformed_weights = self.get_transformed_weights()
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            kernel.validate_capture_ready(
                backend_workspace,
                transformed_weights,
            )

        self._validate_caller_output(t, fleet_params)

        kernel.set_compile_tokens_per_rank(
            backend_workspace,
            compile_tokens_per_rank,
        )
        return (
            fleet_params,
            backend_workspace,
            kernel,
            quantize_input,
            transformed_weights,
        )

    def _note_eager_flat(
        self,
        t: "MoEEpTensors",
        workspace: MoEEpMegaWorkspace,
        backend_workspace: Any,
        kernel: MegaKernelBackend,
        transformed_weights: Any,
    ) -> None:
        """Keep what the direct forward that just returned established."""
        plans = self._eager_flat_plans
        if (
            id(workspace) in plans
            or t.num_tokens < 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        plans[id(workspace)] = (
            self._mega_config.quantize_input
            and kernel.eager_flat_plan(backend_workspace, transformed_weights)
        ) or False

    def _forward_eager_flat(
        self,
        plan: Any,
        t: "MoEEpTensors",
        workspace: MoEEpMegaWorkspace,
        output_addend: torch.Tensor | None = None,
        before_reduce: Callable[[], None] | None = None,
    ) -> torch.Tensor | None:
        """``forward(t, workspace=workspace, direct_output=True)`` for a call that
        repeats the forward ``plan`` was made from; None = not taken, nothing
        was staged or launched.

        Every test of ``forward`` and ``_prepare_inputs`` for this call form is
        made again or holds for the life of the handle.
        """
        if output_addend is not None and not self._kernel.supports_output_addend:
            return None
        backend_workspace = workspace._backend_workspace
        kernel = workspace._kernel
        fleet_params = workspace._fleet_params
        transformed_weights = self._transformed
        output = t.output
        if (
            transformed_weights is None
            or output is None
            or not self._mega_config.quantize_input
            or self._input_signature(t)
            != self._forward_signatures.get(id(backend_workspace))
        ):
            return None
        hidden_states = t.hidden_states
        num_tokens = hidden_states.shape[0]
        if (
            num_tokens < 1
            or num_tokens > fleet_params.max_tokens_per_rank
            or output.ndim != 2
            or output.shape[0] != num_tokens
            or output.shape[1] != fleet_params.token_hidden_size
            or output.dtype != torch.bfloat16
            or output.device != hidden_states.device
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        kernel.stage_inputs(t, backend_workspace, quantize_input=True)
        if self._staged_kernel is not kernel:
            self._staged_kernel = kernel
        if self._staged_workspace is not backend_workspace:
            self._staged_workspace = backend_workspace
        if self._staged_transformed is not transformed_weights:
            self._staged_transformed = transformed_weights
        result = kernel._compute_eager_flat(
            plan,
            backend_workspace,
            transformed_weights,
            output,
            output_addend,
            before_reduce,
        )
        if result is None:
            result = kernel._compute_prepared(
                backend_workspace,
                transformed_weights,
                output=output,
                direct_output=True,
                output_addend=output_addend,
                before_reduce=before_reduce,
            )
        return result

    def stage_inputs(
        self,
        t: "MoEEpTensors",
        *,
        workspace: MoEEpMegaWorkspace | None = None,
        compile_tokens_per_rank: int | None = None,
    ) -> None:
        """Validate and stage one invocation without launching the kernel.

        ``compile_tokens_per_rank`` selects a collective graph/kernel bucket
        without changing the selected workspace capacity. Every EP rank must
        use the same bucket for an invocation.
        """

        (
            _,
            backend_workspace,
            kernel,
            quantize_input,
            transformed_weights,
        ) = self._prepare_inputs(
            t,
            workspace=workspace,
            compile_tokens_per_rank=compile_tokens_per_rank,
        )
        kernel.stage_inputs(
            t,
            backend_workspace,
            quantize_input=quantize_input,
        )
        self._staged_kernel = kernel
        self._staged_workspace = backend_workspace
        self._staged_transformed = transformed_weights

    def compute_staged(self, *, output: torch.Tensor | None) -> torch.Tensor:
        """Launch the kernel using inputs staged by :meth:`stage_inputs`."""

        if (
            self._staged_kernel is None
            or self._staged_workspace is None
            or self._staged_transformed is None
        ):
            raise MoEEpConfigError(
                "compute_staged() requires a prior warmup/stage_inputs() call"
            )
        return self._staged_kernel.compute(
            self._staged_workspace,
            self._staged_transformed,
            output=output,
        )

    def forward(
        self,
        t: "MoEEpTensors",
        *,
        workspace: MoEEpMegaWorkspace | None = None,
        return_workspace_view: bool = False,
        eplb_routing: EplbRouting | None = None,
        direct_output: bool = False,
        output_addend: torch.Tensor | None = None,
        before_reduce: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Run MegaMoE and return either an owned tensor or a workspace view.

        Passing ``workspace`` selects its capacity and fixed knobs; it does not
        change output ownership. The default always returns an owned output.
        ``return_workspace_view=True`` explicitly opts into a borrowed view on
        backends that support one. A view remains valid under stream ordering
        until the next launch reuses the pooled physical workspace.

        Pass ``eplb_routing`` to interpret ``t.topk_ids`` as logical expert IDs.
        Block-scaled CuTeDSL backends on SM100, SM103, and SM107 support
        fused mapping with BF16 inputs or packed activations and scales. Use
        fixed knobs with fused staging enabled and batch invariance disabled.
        EPLB requires finalized output. On SM107, disable route-value checks.
        Warm up with the same routing mode before capture and keep the
        buffers alive until graph retirement.

        ``direct_output=True`` (with ``t.output``, on backends that support it)
        lets the final reduction write ``t.output`` itself instead of reducing
        into the workspace and copying; the values are the same.

        ``output_addend`` (with ``direct_output=True``, on backends that
        support it) is a BF16 tensor of the shape of ``t.output`` that the
        final reduction adds, with the bits of a separate BF16 add.
        ``before_reduce`` (with ``output_addend``) is called once between the
        fused kernel's launch and the first kernel that reads the addend.

        Without ``workspace``, ``t.runtime_max_tokens_per_rank`` selects an
        offline live-token profile. It is the call's largest live token count
        over the EP ranks and must be the same on every rank. On a layer that
        reads offline tuning (``knobs="cache"``) with profiles at its capacity
        (:meth:`live_token_buckets`), the call runs the profile the cache lookup
        selects for that count, instead of the default capacity profile. A
        profile's first call collectively allocates its workspace, which equal
        tactics share; make it eagerly on all EP ranks before graph capture.
        Calls without the hint, and layers without profiles, keep the default.
        """
        if (
            direct_output
            and workspace is not None
            and eplb_routing is None
            and (output_addend is not None or before_reduce is None)
            and not return_workspace_view
        ):
            flat_plan = self._eager_flat_plans.get(id(workspace))
            if flat_plan:
                result = self._forward_eager_flat(
                    flat_plan, t, workspace, output_addend, before_reduce
                )
                if result is not None:
                    return result
        if self._kernel.supports_unfinalized_output:
            if eplb_routing is not None:
                raise MoEEpConfigError(
                    "EPLB routing is not supported with finalize_mode=NONE"
                )
            raise MoEEpConfigError("finalize_mode=NONE requires forward_unfinalized()")
        if return_workspace_view and t.output is not None:
            raise MoEEpConfigError(
                "return_workspace_view=True cannot be combined with t.output"
            )
        if return_workspace_view and not self.supports_output_view:
            raise MoEEpConfigError(
                "return_workspace_view=True is not supported by this MegaMoE backend"
            )
        if direct_output and t.output is None:
            raise MoEEpConfigError("direct_output=True requires t.output")
        if direct_output and not self.supports_direct_output:
            raise MoEEpConfigError(
                "direct_output=True is not supported by this MegaMoE backend"
            )
        if output_addend is not None or before_reduce is not None:
            if output_addend is None:
                raise MoEEpConfigError("before_reduce requires output_addend")
            if not direct_output:
                raise MoEEpConfigError("output_addend requires direct_output=True")
            if not self.supports_output_addend:
                raise MoEEpConfigError(
                    "output_addend is not supported by this MegaMoE backend"
                )

        if workspace is None:
            if self._destroyed:
                raise MoEEpConfigError("MegaMoE layer has been destroyed")
            fleet_params = self._fleet_params
        else:
            fleet_params, _, _ = self._resolve_workspace(workspace)
        if t.num_tokens > fleet_params.max_tokens_per_rank:
            raise MoEEpConfigError(
                f"{t.num_tokens} tokens exceed max_tokens_per_rank="
                f"{fleet_params.max_tokens_per_rank}"
            )
        (
            fleet_params,
            backend_workspace,
            kernel,
            quantize_input,
            transformed_weights,
        ) = self._prepare_inputs(
            t,
            workspace=workspace,
            eplb_routing=eplb_routing,
            output_mode="view" if return_workspace_view else "copy",
        )
        output = t.output
        if output is None and not return_workspace_view:
            # Owned-output allocation must stay ahead of the staging round
            # (allocator work between stage and compute can sync the device
            # mid-round).
            output = torch.empty(
                t.num_tokens,
                fleet_params.token_hidden_size,
                dtype=torch.bfloat16,
                device=t.hidden_states.device,
            )
        if eplb_routing is None:
            kernel.stage_inputs(t, backend_workspace, quantize_input=quantize_input)
        else:
            kernel.stage_inputs_with_eplb(
                t, backend_workspace, eplb_routing, quantize_input=quantize_input
            )
        self._staged_kernel = kernel
        self._staged_workspace = backend_workspace
        self._staged_transformed = transformed_weights
        if not direct_output:
            return kernel._compute_prepared(
                backend_workspace, transformed_weights, output=output
            )
        result = kernel._compute_prepared(
            backend_workspace,
            transformed_weights,
            output=output,
            direct_output=True,
            output_addend=output_addend,
            before_reduce=before_reduce,
        )
        if workspace is not None and eplb_routing is None:
            self._note_eager_flat(
                t, workspace, backend_workspace, kernel, transformed_weights
            )
        return result

    def forward_unfinalized(
        self,
        t: "MoEEpTensors",
        *,
        workspace: MoEEpMegaWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return GEMM2 rows, remaining routing weights, and a route-to-row map.

        Requires ``finalize_mode=FinalizeMode.NONE``. Results are contiguous BF16
        ``[T * top_k, hidden]`` rows, FP32 ``[T, top_k]`` weights, and an int32
        ``[T, top_k]`` identity map whose entries index the first result.
        Weights are one when ``apply_routing_weights_before_fc2=True`` already
        applied routing.
        These tensors match the unfinalized TRTLLM MoE output layout.

        All results borrow pooled workspace storage: consume them on the current
        stream before any layer reuses that workspace. EP communication completes
        before caller finalization; zero-token ranks still participate in the
        full collective launch. Warm up on all ranks before capture.
        """
        if not self._kernel.supports_unfinalized_output:
            raise MoEEpConfigError(
                "forward_unfinalized() requires finalize_mode=FinalizeMode.NONE"
            )
        _, backend_workspace, kernel, quantize_input, transformed_weights = (
            self._prepare_inputs(t, workspace=workspace)
        )
        kernel.stage_inputs(t, backend_workspace, quantize_input=quantize_input)
        return kernel.compute_unfinalized(backend_workspace, transformed_weights)

    def destroy(self) -> None:
        """Collectively release all profiles and runtime resources.

        Call this explicitly, in the same order on every EP rank, after all
        CUDA work and captured graphs that reference the layer have retired,
        and while no CUDA graph capture is underway on the layer's device, on
        any stream: memory a backend allocated outside PyTorch (e.g. die-aware
        weights) is released after a device synchronize, which would break
        such a capture.
        """

        if self._destroyed:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise MoEEpConfigError(
                "MegaMoE layer destruction cannot run during CUDA graph capture"
            )
        for workspace in reversed(tuple(self._workspaces.values())):
            self._destroy_workspace_handle(workspace)
        self._live_profiles.clear()
        if self._workspace is not None:
            self._kernel.destroy(self._workspace)
            self._workspace = None
        for workspace in reversed(self._retired_tuning_workspaces):
            self._kernel.destroy(workspace)
        self._retired_tuning_workspaces.clear()
        self._staged_kernel = None
        self._staged_workspace = None
        self._staged_transformed = None
        # The layer's own weight references; aliases a caller took with
        # get_transformed_weights() stay valid. Then the backend returns memory
        # it allocated outside PyTorch that only these references held.
        self._transformed = None
        self._weights = None
        self._kernel.release_weights()
        if self._runtime is not None:
            finalize_moe_ep_runtime(self._runtime)
            self._runtime = None
        self._destroyed = True

    def __del__(self) -> None:
        if not getattr(self, "_destroyed", True):
            warnings.warn(
                "MoEEpMegaLayer owns collective resources and was not explicitly "
                "destroyed; call layer.destroy() collectively on all EP ranks",
                ResourceWarning,
                stacklevel=2,
            )
