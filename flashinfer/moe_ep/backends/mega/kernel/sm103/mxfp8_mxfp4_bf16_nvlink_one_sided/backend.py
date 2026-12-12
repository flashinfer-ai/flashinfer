"""SM100 / SM103 NVLinkOneSided MegaMoE: MXFP8 activations, MXFP4 weights.

Wraps ``flashinfer.moe_ep.kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided``. The
workspace capacity, ``FleetParams.max_tokens_per_rank``, sizes the memory; each
call's tactic follows its largest token count over the EP ranks,
``MoEEpTensors.runtime_max_tokens_per_rank`` (or ``compile_tokens_per_rank`` of
``MoEEpMegaLayer.stage_inputs``). A workspace holds one tactic per capacity of
``tactic_capacities``, whose engine configuration ``nvlink_one_sided_tiling``
picks from that capacity, the EP size, the routing shape and ``sync_protocol``,
with ``knobs`` overriding any of those fields but the protocols; a call runs the
first tactic whose capacity reaches its count, and a call without one the
workspace capacity's own. Every EP rank must give each call the same count, call
after call in the same order. On an SM100 or SM103
device ``validate_init`` builds the engines of those configurations (no
allocation, no compile; the CuTe DSL targets the device's own architecture),
so their geometry and shared-memory checks run at layer construction. The SM107
backend (``sm107_mxfp8_mxfp4_bf16_nvlink_one_sided``) is this class with Rubin's
capabilities and engine config.
Workspaces are torch symmetric-memory allocations on the EP process group,
shared by every layer with the same engine configuration. The first launch on a
workspace compiles every tactic's kernels, so a workspace is captured into a
CUDA graph, of any count, only after an eager launch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ......config import BootstrapConfig, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.validation.common import (
    MoEEpArchError,
    MoEEpConfigError,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from .config import (
    KERNEL_NAME,
    Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig,
)
from .staging import stage_inputs, validate_forward_inputs
from .weights import (
    TransformedMegaWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from ......tensors import MoEEpTensors

# Landing rows move in warp-wide runs of 32 lanes x 16 bytes of E4M3 data with
# one 16-byte vector of UE8M0 scales per lane: so the Sentinel dispatch verifies
# them and the end-of-round kernel resets them, and the pull dispatch moves
# whole scale vectors too. The landing-row reset also checks one route per lane
# of a warp.
_HIDDEN_ALIGNMENT = 32 * 16
_MAX_TOP_K = 32

# Engine configurations whose engine has been built on this process.
_BUILT_ENGINE_CONFIGS: set = set()

# Device capabilities the engine runs on: Blackwell (B200) and Blackwell Ultra
# (B300), which share the block-scaled tcgen05 atoms and the TMEM capacity.
_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))


def _frontend():
    from ......kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided import frontend

    return frontend


def _build_engine(config) -> None:
    """Construct the engine for ``config`` without allocating or compiling.

    Runs the engine's geometry and shared-memory plan checks; imports the CuTe
    DSL and needs a device of the config's architecture. Each configuration is
    built once per process.
    """
    if config in _BUILT_ENGINE_CONFIGS:
        return
    buffer_type = _frontend().genphase_symm_buffer_type(config)
    buffer_type._configure_dsl()
    try:
        buffer_type._build_kernel(config)
    except (ValueError, NotImplementedError) as exc:
        raise MoEEpConfigError(
            f"The NVLinkOneSided MegaMoE cannot build its engine for hidden {config.hidden}, "
            f"intermediate {config.intermediate}, top_k {config.num_topk}, "
            f"{config.max_tokens_per_rank} tokens per rank and tile "
            f"{config.resolved_mma_tiler_mnk}: {exc}"
        ) from exc
    _BUILT_ENGINE_CONFIGS.add(config)


def _distributed() -> bool:
    """Whether workspaces are symmetric allocations (not ``MEGA_NO_DIST=1``)."""
    from ......kernels.flashinfer.mxfp8_mxfp4_nvlink_one_sided.frontend import comm

    return not comm._no_dist()


@register_mega_kernel(KERNEL_NAME)
class Sm103Mxfp8Mxfp4NVLinkOneSidedMegaKernelBackend(MegaKernelBackend):
    supports_output_view = True
    # The device capabilities this backend admits, as its errors name them.
    supported_capabilities: tuple[tuple[int, int], ...] = _SUPPORTED_CAPABILITIES
    supported_devices = "sm_100 or sm_103 (Blackwell)"

    def __init__(
        self, config: Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig
    ) -> None:
        super().__init__(config)
        self._kernel_config = config
        self._engine_configs: dict[tuple, Any] = {}
        self._knob_overrides()

    @property
    def supports_staging_buffers(self) -> bool:
        return self._kernel_config.shared_expert is None

    @classmethod
    def kernel_name(cls) -> str:
        return KERNEL_NAME

    @staticmethod
    def _engine_config_type() -> type:
        """The frontend's engine config class of this backend's architecture."""
        return _frontend().Sm100GenphaseMoeConfig

    def _knob_overrides(self) -> dict[str, Any]:
        """Validated engine overrides; lists (from JSON) become tuples."""
        knobs = self._kernel_config.knobs
        if knobs is None:
            return {}
        if not isinstance(knobs, dict):
            raise MoEEpConfigError(
                f"{self.kernel_name()} knobs must be None or a dictionary (no autotuner)"
            )
        unknown = set(knobs) - _frontend().TUNING_FIELDS
        if unknown:
            raise MoEEpConfigError(
                f"unknown {self.kernel_name()} knobs {sorted(unknown)}; "
                f"allowed: {sorted(_frontend().TUNING_FIELDS)}"
            )
        return {
            name: tuple(value) if isinstance(value, list) else value
            for name, value in knobs.items()
        }

    def _engine_config(self, fleet_params: FleetParams):
        """Engine config for one capacity: ``nvlink_one_sided_tiling`` merged with ``knobs``."""
        key = (
            fleet_params.num_experts,
            fleet_params.max_tokens_per_rank,
            fleet_params.token_hidden_size,
            self.ep_rank,
            self.ep_world_size,
        )
        config = self._engine_configs.get(key)
        if config is not None:
            return config
        k = self._kernel_config
        if fleet_params.token_hidden_size % _HIDDEN_ALIGNMENT:
            raise MoEEpConfigError(
                f"{self.kernel_name()} requires token_hidden_size to be a multiple of "
                f"{_HIDDEN_ALIGNMENT}, got {fleet_params.token_hidden_size}"
            )
        if k.top_k > _MAX_TOP_K:
            raise MoEEpConfigError(
                f"{self.kernel_name()} supports top_k up to {_MAX_TOP_K}, got {k.top_k}"
            )
        frontend = _frontend()
        engine_cls = self._engine_config_type()
        arch = "sm_107" if engine_cls is frontend.Sm107GenphaseMoeConfig else "sm_100"
        fields = frontend.nvlink_one_sided_tiling(
            fleet_params.max_tokens_per_rank,
            self.ep_world_size,
            fleet_params.num_experts,
            k.top_k,
            fleet_params.token_hidden_size,
            sync_protocol=k.sync_protocol,
            architecture=arch,
        )
        overrides = self._knob_overrides()
        if "mma_tiler_mnk" in overrides and "fc2_tma_stages" not in overrides:
            fields["fc2_tma_stages"] = None
        fields.update(overrides)
        try:
            config = self._engine_config_type()(
                num_total_experts=fleet_params.num_experts,
                max_tokens_per_rank=fleet_params.max_tokens_per_rank,
                num_topk=k.top_k,
                hidden=fleet_params.token_hidden_size,
                intermediate=k.intermediate_size,
                rank=self.ep_rank,
                world_size=self.ep_world_size,
                quant_kind="mxfp4_mxfp8",
                gate_up_clamp=k.resolved_gate_up_clamp,
                activation=k.activation,
                situ_beta=k.situ_beta,
                situ_linear_beta=k.situ_linear_beta,
                die_local_weights=k.die_local_weights,
                # The Fence combine's tail signals publish the in-kernel adds;
                # the Sentinel combine keeps its slots and the separate reduce.
                reduce_topk_in_kernel=(
                    k.reduce_topk_in_kernel and fields["combine_protocol"] == "counter"
                ),
                fc1_token_pool_capacity=k.fc1_token_pool_capacity,
                shared_expert=k.shared_expert,
                shared_gate_up_clamp=k.shared_gate_up_clamp,
                shared_bf16_rounding=k.shared_bf16_rounding,
                apply_routing_weights_before_fc2=not k.routing_weights_after_fc2,
                **fields,
            )
        except (TypeError, ValueError) as exc:
            raise MoEEpConfigError(str(exc)) from exc
        self._engine_configs[key] = config
        return config

    def _tactic_configs(self, fleet_params: FleetParams) -> tuple:
        """Engine configs of the workspace's tactics, in rising capacity, the last the capacity's own."""
        import dataclasses

        return tuple(
            self._engine_config(
                dataclasses.replace(fleet_params, max_tokens_per_rank=capacity)
            )
            for capacity in _frontend().tactic_capacities(
                fleet_params.max_tokens_per_rank,
                self._kernel_config.top_k,
                fleet_params.token_hidden_size,
                sync_protocol=self._kernel_config.sync_protocol,
            )
        )

    def validate_init(
        self,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        on_device = torch.cuda.is_available()
        if on_device:
            cc = torch.cuda.get_device_capability()
            if cc not in self.supported_capabilities:
                raise MoEEpArchError(
                    f"{self.kernel_name()} requires {self.supported_devices}; host has "
                    f"sm_{cc[0]}{cc[1]}"
                )
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=self._kernel_config.intermediate_size,
            top_k=self._kernel_config.top_k,
            alignment=128,
        )
        # The capacity's own engine config is the last tactic's.
        tactics = self._tactic_configs(fleet_params)
        if on_device:
            try:
                for tactic in tactics:
                    _build_engine(tactic)
            except MoEEpConfigError as exc:
                if not self._forces_sentinel(fleet_params):
                    raise
                raise MoEEpConfigError(
                    f"{exc}. sync_protocol='sentinel' runs the Sentinel protocols "
                    "at every capacity, and their dispatch stages a rank's whole "
                    "top-k plane in one CTA's shared memory; sync_protocol='auto' "
                    "runs the Fence protocols at this capacity"
                ) from exc

    def _forces_sentinel(self, fleet_params: FleetParams) -> bool:
        """Whether ``sync_protocol="sentinel"`` runs the Sentinel protocols where ``"auto"`` would not."""
        return self._kernel_config.sync_protocol == "sentinel" and (
            _frontend().dispatch_protocol(
                fleet_params.max_tokens_per_rank,
                self._kernel_config.top_k,
                fleet_params.token_hidden_size,
            )
            != "sentinel"
        )

    def _check_selection(self, config, tactics=()) -> None:
        """Require the same engine and tactic configurations on every EP rank."""
        if self.ep_world_size > 1 and _distributed():
            import dataclasses

            import torch.distributed as dist

            def _without_rank(cfg) -> dict[str, Any]:
                data = dataclasses.asdict(cfg)
                data.pop("rank")
                return data

            proposal = (
                _without_rank(config),
                tuple(_without_rank(tactic) for tactic in tactics),
            )
            proposals = [None] * self.ep_world_size
            dist.all_gather_object(proposals, proposal, group=self.ep_comm_group)
            if any(p != proposal for p in proposals):
                raise MoEEpConfigError(
                    f"{self.kernel_name()} engine configuration differs across EP ranks"
                )

    def _create_workspace(self, config, tactics) -> Any:
        try:
            return _frontend().genphase_symm_buffer_type(config)(
                config, process_group=self._ep_comm_group, tactics=tactics
            )
        except ValueError as exc:
            raise MoEEpConfigError(str(exc)) from exc

    def _workspace_pool_request(self, fleet_params: FleetParams):
        config = self._engine_config(fleet_params)
        tactics = self._tactic_configs(fleet_params)
        self._check_selection(config, tactics)
        key = (
            self.kernel_name(),
            torch.cuda.current_device(),
            id(self._ep_comm_group),
            config,
            tactics,
        )
        return key, lambda: self._create_workspace(config, tactics)

    def _allocate_workspace(self, fleet_params: FleetParams) -> Any:
        config = self._engine_config(fleet_params)
        tactics = self._tactic_configs(fleet_params)
        self._check_selection(config, tactics)
        return self._create_workspace(config, tactics)

    def preprocess_weights(
        self,
        weights: MoEWeightPack,
        fleet_params: FleetParams,
    ) -> TransformedMegaWeights:
        config = self._engine_config(fleet_params)
        return preprocess_mega_weights(
            weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            weight_layout=config.resolved_weight_layout,
            die_local_weights=config.resolved_die_local_weights,
            shared_expert=self._kernel_config.shared_expert,
        )

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        validate_transformed_mega_weights(
            transformed_weights, self._engine_config(fleet_params)
        )

    def validate_forward(
        self,
        t: "MoEEpTensors",
        fleet_params: FleetParams,
        *,
        quantize_input: bool,
    ) -> None:
        validate_forward_inputs(
            t,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
        )

    def set_compile_tokens_per_rank(
        self,
        workspace: Any,
        compile_tokens_per_rank: int | None,
    ) -> None:
        """Take the next call's largest token count over the EP ranks from ``compile_tokens_per_rank``.

        ``MoEEpMegaLayer`` sets it on every call (``None`` on ``forward``); a
        call without it takes ``MoEEpTensors.runtime_max_tokens_per_rank``.
        """
        if compile_tokens_per_rank is not None and not (
            0 <= int(compile_tokens_per_rank) <= workspace.config.max_tokens_per_rank
        ):
            raise MoEEpConfigError(
                f"compile_tokens_per_rank={compile_tokens_per_rank} must be in "
                f"[0, {workspace.config.max_tokens_per_rank}] (the workspace capacity)"
            )
        workspace.compile_tokens_per_rank = compile_tokens_per_rank

    def staging_buffers(
        self,
        workspace: Any,
        num_tokens: int,
        runtime_max_tokens_per_rank: int | None = None,
    ) -> "MoEEpTensors":
        """Return writable views of ``workspace``'s staging planes for zero-copy caller staging.

        Resolves the tactic for ``runtime_max_tokens_per_rank`` (``None`` uses
        the workspace capacity) without changing the workspace's selected tactic
        so ``topk_ids`` spans the exact row count the tactic reads
        (``selected_rows``); rows ``[num_tokens, selected_rows)`` must hold
        ``-1`` expert IDs, and ``hidden_states`` / ``scales`` must contain no
        ``0xFF`` bytes under the Sentinel dispatch (E4M3 ``0xFF -> 0x7F``,
        UE8M0 ``0xFF -> 0xFE``). Passing the returned bundle back to
        ``MoEEpMegaLayer.forward`` skips the backend's staging kernel.
        """
        from ......tensors import MoEEpTensors

        if workspace._destroyed:
            raise MoEEpConfigError(f"{self.kernel_name()} workspace has been destroyed")
        if self._kernel_config.shared_expert is not None:
            raise MoEEpConfigError(
                f"{self.kernel_name()} staging_buffers() is not supported with "
                "shared_expert='fp8_in_kernel'"
            )
        tactic = workspace.resolve_tactic(runtime_max_tokens_per_rank)
        rows = tactic.padded_tokens_per_rank
        t = MoEEpTensors(
            hidden_states=workspace.x[:num_tokens],
            scales=workspace.x_sf[:num_tokens],
            topk_ids=workspace.topk_idx[:rows],
            topk_weights=workspace.topk_weights[:num_tokens],
            runtime_max_tokens_per_rank=runtime_max_tokens_per_rank,
        )
        t._prestaged_workspace = workspace
        t._prestaged_rows = rows
        t._prestaged_protocol = tactic.dispatch_protocol
        return t

    def _validate_prestaged_inputs(
        self, t: "MoEEpTensors", workspace: Any, tactic: Any
    ) -> None:
        if t._prestaged_workspace is not workspace:
            raise MoEEpConfigError(
                "prestaged MoEEpTensors belong to a different workspace"
            )
        if self._kernel_config.shared_expert is not None:
            raise MoEEpConfigError(
                f"{self.kernel_name()} prestaged inputs are not supported with "
                "shared_expert='fp8_in_kernel'"
            )
        num_tokens = t.num_tokens
        expected_rows = tactic.padded_tokens_per_rank
        if t._prestaged_rows != expected_rows:
            raise MoEEpConfigError(
                f"prestaged MoEEpTensors were sized for {t._prestaged_rows} tactic "
                f"rows, but this call selected {expected_rows} rows"
            )
        if t._prestaged_protocol != tactic.dispatch_protocol:
            raise MoEEpConfigError(
                f"prestaged MoEEpTensors were prepared for dispatch protocol "
                f"{t._prestaged_protocol!r}, but this call selected "
                f"{tactic.dispatch_protocol!r}"
            )
        expected_views = (
            ("hidden_states", t.hidden_states, workspace.x[:num_tokens]),
            ("scales", t.scales, workspace.x_sf[:num_tokens]),
            ("topk_ids", t.topk_ids, workspace.topk_idx[:expected_rows]),
            ("topk_weights", t.topk_weights, workspace.topk_weights[:num_tokens]),
        )
        for name, actual, expected in expected_views:
            if (
                actual is None
                or actual.data_ptr() != expected.data_ptr()
                or actual.shape != expected.shape
                or actual.stride() != expected.stride()
                or actual.dtype != expected.dtype
                or actual.device != expected.device
            ):
                raise MoEEpConfigError(
                    f"prestaged MoEEpTensors.{name} no longer matches the workspace "
                    "staging buffer; write into the views returned by "
                    "staging_buffers() in place instead of reassigning fields"
                )

    def stage_inputs(
        self,
        t: "MoEEpTensors",
        workspace: Any,
        *,
        quantize_input: bool,
    ) -> None:
        """Select the call's tactic from its largest token count over the EP ranks, then stage.

        The count is ``compile_tokens_per_rank`` where the layer set one, else
        ``t.runtime_max_tokens_per_rank``; ``None`` runs the workspace
        capacity's tactic. It must be the same on every EP rank, at least this
        rank's token count and at most the capacity. When ``t`` was obtained from
        ``staging_buffers()`` for ``workspace``, skips the staging launch after
        verifying the buffer views remain intact.
        """
        bound = getattr(workspace, "compile_tokens_per_rank", None)
        if bound is None:
            bound = t.runtime_max_tokens_per_rank
        if bound is not None and not (
            t.num_tokens <= int(bound) <= workspace.config.max_tokens_per_rank
        ):
            raise MoEEpConfigError(
                f"runtime_max_tokens_per_rank={bound} must be at least this rank's "
                f"{t.num_tokens} tokens and at most max_tokens_per_rank="
                f"{workspace.config.max_tokens_per_rank}"
            )
        tactic = workspace.resolve_tactic(bound)
        if getattr(t, "_prestaged_workspace", None) is not None:
            self._validate_prestaged_inputs(t, workspace, tactic)
            workspace.select_tactic(bound)
            workspace.note_staged_tokens(t.num_tokens)
            return
        workspace.select_tactic(bound)
        stage_inputs(t, workspace, quantize_input=quantize_input)

    def workspace_output(self, workspace: Any) -> torch.Tensor:
        return workspace.output_activation

    def validate_capture_ready(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
    ) -> None:
        """Reject capture before staging unless the workspace's kernels are compiled.

        Compilation of every tactic runs on a workspace's first launch and
        cannot run during capture; rebinding a compiled kernel to other weights
        or another stream is host-only and stays legal.
        """
        if workspace._destroyed:
            raise MoEEpConfigError(f"{self.kernel_name()} workspace has been destroyed")
        if not workspace.compiled:
            raise MoEEpConfigError(
                f"{self.kernel_name()} workspace is not compiled for CUDA graph capture; "
                "run layer.warmup(...) (with workspace= for an explicit handle) "
                "on every EP rank first"
            )

    def compute(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        *,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        """Launch on the staged rows; ``output=None`` returns a workspace view."""
        view = _frontend().sm100_genphase_mega_moe(
            output,
            transformed_weights[0],
            transformed_weights[1],
            workspace,
            num_tokens=workspace.staged_tokens(),
            shared_weights=tuple(transformed_weights[2:]) or None,
        )
        return output if output is not None else view

    def _forget_workspace_state(self, workspace: Any) -> None:
        """Drain every EP rank before the last release frees symmetric storage.

        Peers push into this rank's landing buffers, so no rank may free its
        copy while a peer's launch can still write to it.
        """
        torch.cuda.synchronize()
        if self.ep_world_size > 1 and _distributed():
            import torch.distributed as dist

            dist.barrier(group=self._ep_comm_group)
