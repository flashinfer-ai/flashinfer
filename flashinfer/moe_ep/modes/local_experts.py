"""MoEEpLocalExperts: one rank's experts of an EP layer, without EP traffic.

All-reduce expert parallelism (AR-EP) keeps every token on every rank. Each
rank computes the routes to its own experts and the host framework sums the
ranks' partial outputs with one all-reduce. For a few tokens per step this
replaces the dispatch and combine of the EP megakernel, and the cross-rank
barriers inside it, with a collective the framework already runs.

The session is a one-rank MegaMoE launch over the rank's experts: plain CUDA
workspaces, no symmetric heap, no cross-rank wait. Staging maps the global
expert ids in ``expert_range`` to local ones and masks every other route, so
callers pass the router's ``topk_ids`` unchanged. The session can share the
kernel-ready weights of the rank's :class:`MoEEpMegaLayer`::

    MegaConfig(
        megakernel=config,
        preprocess_weights=False,
        transformed_weights=mega_layer.get_transformed_weights(),
    )

Only ``finalize_mode=FinalizeMode.NONE`` backends that declare
``supports_local_experts`` (SM90 MXFP4) run here: the caller reduces the
per-route rows and adds the all-reduce.
"""

from __future__ import annotations

import contextlib
import dataclasses
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn

from ..config import BootstrapConfig, FleetParams
from ..core.kernel.registry import create_mega_kernel
from ..core.validation.common import MoEEpConfigError, validate_fleet_weights
from ..weights import MoEWeightPack
from .config import MegaConfig

if TYPE_CHECKING:
    from ..core.kernel.base import MegaKernelBackend
    from ..tensors import MoEEpTensors


@dataclasses.dataclass(eq=False)
class MoEEpLocalWorkspace:
    """One capacity profile of a :class:`MoEEpLocalExperts` session."""

    max_tokens_per_rank: int
    _fleet_params: FleetParams
    _kernel: "MegaKernelBackend"
    _backend_workspace: Any
    _validated: bool = False


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class MoEEpLocalExperts(nn.Module):
    """Rank-local MegaMoE over the global experts ``expert_range = (begin, end)``.

    ``fleet_params`` describes the session: ``num_experts`` is the local
    count ``end - begin`` and ``max_tokens_per_rank`` the default capacity.
    ``weights`` holds those experts only, or is None when ``backend`` brings
    kernel-ready ``transformed_weights``.

    Nothing here is collective: create, warm up, run and destroy on each rank
    on its own. Warm up every workspace before CUDA graph capture.
    """

    def __init__(
        self,
        fleet_params: FleetParams,
        weights: Optional[MoEWeightPack],
        backend: MegaConfig,
        *,
        expert_range: tuple[int, int],
        device: int | None = None,
    ) -> None:
        super().__init__()
        begin, end = (int(value) for value in expert_range)
        if not 0 <= begin < end:
            raise MoEEpConfigError(
                f"expert_range must satisfy 0 <= begin < end; got {expert_range}"
            )
        if fleet_params.num_experts != end - begin:
            raise MoEEpConfigError(
                f"FleetParams.num_experts ({fleet_params.num_experts}) must be "
                f"the local expert count {end - begin} of expert_range "
                f"{expert_range}"
            )
        self._expert_range = (begin, end)
        self._fleet_params = fleet_params
        self._mega_config = backend
        # One-rank bootstrap that never joins torch.distributed.
        self._bootstrap = BootstrapConfig(
            world_size=1,
            rank=0,
            auto_bootstrap=False,
            device=torch.cuda.current_device() if device is None else device,
        )
        self._kernel = self._create_kernel(backend.megakernel)
        if not self._kernel.supports_unfinalized_output:
            raise MoEEpConfigError(
                "MoEEpLocalExperts requires finalize_mode=FinalizeMode.NONE"
            )
        self._kernel.validate_init(self._bootstrap, fleet_params)
        if backend.transformed_weights is not None:
            self._transformed = self._kernel.prepare_transformed_weights(
                backend.transformed_weights, self._bootstrap, fleet_params
            )
        else:
            if weights is None or not backend.preprocess_weights:
                raise MoEEpConfigError(
                    "MoEEpLocalExperts needs weights to preprocess or "
                    "MegaConfig.transformed_weights"
                )
            validate_fleet_weights(
                weights,
                fleet_params,
                1,
                **(
                    {"allow_shared_expert": True}
                    if getattr(self._kernel, "supports_shared_expert", False)
                    else {}
                ),
            )
            with self._kernel.rank_local_allocation():
                self._transformed = self._kernel.preprocess_weights(
                    weights, fleet_params
                )
        self._workspaces: list[MoEEpLocalWorkspace] = []
        self._destroyed = False

    def _create_kernel(self, config: object) -> "MegaKernelBackend":
        kernel = create_mega_kernel(config)
        if not getattr(kernel, "supports_local_experts", False):
            raise MoEEpConfigError(
                f"{type(kernel).__name__} does not support rank-local experts"
            )
        kernel._rank_local = True
        kernel._local_expert_range = self._expert_range
        kernel.bind_ep_bootstrap(self._bootstrap)
        return kernel

    @property
    def expert_range(self) -> tuple[int, int]:
        return self._expert_range

    def get_transformed_weights(self) -> Any:
        return self._transformed

    def create_workspace(
        self,
        max_tokens_per_rank: int,
        *,
        knobs: dict[str, Any] | None = None,
    ) -> MoEEpLocalWorkspace:
        """Allocate one capacity profile; ``knobs`` overrides the kernel tactic.

        Profiles with the same resolved configuration share storage with
        every other rank-local session of this process (the workspace pool),
        so consume each result before the next launch on that profile.
        """
        if self._destroyed:
            raise MoEEpConfigError("MoEEpLocalExperts has been destroyed")
        if _capturing():
            raise MoEEpConfigError(
                "local workspace allocation cannot run during CUDA graph capture"
            )
        if isinstance(max_tokens_per_rank, bool) or not isinstance(
            max_tokens_per_rank, int
        ):
            raise TypeError("max_tokens_per_rank must be an int")
        if max_tokens_per_rank <= 0:
            raise ValueError("max_tokens_per_rank must be positive")
        fleet_params = dataclasses.replace(
            self._fleet_params,
            max_tokens_per_rank=max_tokens_per_rank,
            tuning_live_tokens=None,
        )
        kernel = self._kernel
        if knobs is not None:
            kernel = self._create_kernel(
                dataclasses.replace(self._mega_config.megakernel, knobs=deepcopy(knobs))  # type: ignore[type-var]
            )
        kernel.validate_init(self._bootstrap, fleet_params)
        with kernel.rank_local_allocation():
            backend_workspace = kernel.prepare_workspace(self._bootstrap, fleet_params)
        handle = MoEEpLocalWorkspace(
            max_tokens_per_rank, fleet_params, kernel, backend_workspace
        )
        self._workspaces.append(handle)
        return handle

    def _default_workspace(self) -> MoEEpLocalWorkspace:
        capacity = self._fleet_params.max_tokens_per_rank
        for handle in self._workspaces:
            if handle.max_tokens_per_rank == capacity and (
                handle._kernel is self._kernel
            ):
                return handle
        return self.create_workspace(capacity)

    def forward_unfinalized(
        self,
        t: "MoEEpTensors",
        *,
        workspace: MoEEpLocalWorkspace | None = None,
        zero_masked_routes: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """This rank's GEMM2 rows, routing weights and route-to-row map.

        ``t.topk_ids`` holds global int64 expert ids. Results are BF16
        ``[T * top_k, hidden]`` rows (row ``t * top_k + k`` for route
        ``(t, k)``), FP32 ``[T, top_k]`` weights and the int32 identity map.
        Routes outside ``expert_range`` are masked: zero rows and weights, or
        unspecified ones without masking kernels when ``zero_masked_routes``
        is False (the caller then skips them). All results borrow workspace
        storage until the next launch on that workspace.
        """
        if self._destroyed:
            raise MoEEpConfigError("MoEEpLocalExperts has been destroyed")
        handle = workspace if workspace is not None else self._default_workspace()
        if not any(handle is owned for owned in self._workspaces):
            raise MoEEpConfigError("workspace belongs to another session")
        quantize_input = self._mega_config.quantize_input
        if quantize_input and t.hidden_states.dtype != torch.bfloat16:
            raise MoEEpConfigError(
                "MegaConfig.quantize_input=True expects bf16 hidden_states; "
                f"got {t.hidden_states.dtype}"
            )
        if t.num_tokens > handle.max_tokens_per_rank:
            raise MoEEpConfigError(
                f"{t.num_tokens} tokens exceed the workspace capacity "
                f"{handle.max_tokens_per_rank}"
            )
        kernel, backend_workspace = handle._kernel, handle._backend_workspace
        if not handle._validated:
            kernel.validate_forward(
                t, handle._fleet_params, quantize_input=quantize_input
            )
            handle._validated = True
        if _capturing():
            kernel.validate_capture_ready(backend_workspace, self._transformed)
        kernel.set_compile_tokens_per_rank(backend_workspace, None)
        kernel.stage_inputs(t, backend_workspace, quantize_input=quantize_input)
        with kernel.rank_local_allocation():
            return kernel.compute_unfinalized(
                backend_workspace,
                self._transformed,
                zero_masked_routes=zero_masked_routes,
            )

    def warmup(self, *, workspace: MoEEpLocalWorkspace | None = None) -> None:
        """Compile and run one full-capacity batch, then synchronize.

        Half of the dummy routes are local and half masked, so both staging
        branches are built. Call for every workspace before graph capture.
        """
        if _capturing():
            raise MoEEpConfigError(
                "MoEEpLocalExperts warmup cannot run during CUDA graph capture"
            )
        if not self._mega_config.quantize_input:
            raise MoEEpConfigError(
                "warmup() builds BF16 dummy inputs; it needs quantize_input=True"
            )
        from ..tensors import MoEEpTensors

        handle = workspace if workspace is not None else self._default_workspace()
        num_tokens = handle.max_tokens_per_rank
        top_k = int(self._mega_config.megakernel.top_k)  # type: ignore[attr-defined]
        begin, end = self._expert_range
        device = torch.device("cuda", torch.cuda.current_device())
        route = torch.arange(num_tokens * top_k, device=device)
        topk_ids = torch.where(
            route % 2 == 0, begin + route % (end - begin), torch.full_like(route, -1)
        ).view(num_tokens, top_k)
        t = MoEEpTensors(
            hidden_states=torch.zeros(
                num_tokens,
                self._fleet_params.token_hidden_size,
                dtype=torch.bfloat16,
                device=device,
            ),
            topk_ids=topk_ids,
            topk_weights=torch.full(
                (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
            ),
        )
        self.forward_unfinalized(t, workspace=handle)
        torch.cuda.synchronize()

    def destroy(self) -> None:
        """Release this session's workspaces (rank-local, not collective)."""
        if self._destroyed:
            return
        if _capturing():
            raise MoEEpConfigError(
                "MoEEpLocalExperts destruction cannot run during CUDA graph capture"
            )
        for handle in reversed(self._workspaces):
            handle._kernel.destroy(handle._backend_workspace)
        self._workspaces.clear()
        self._transformed = None
        self._destroyed = True

    def __del__(self) -> None:
        if not getattr(self, "_destroyed", True):
            with contextlib.suppress(Exception):
                self.destroy()


__all__ = ["MoEEpLocalExperts", "MoEEpLocalWorkspace"]
