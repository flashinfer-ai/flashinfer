"""Blackwell block-scaled inference from the sources-backed provider export."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, cast

import torch

from .....config import FinalizeMode
from .....core.kernel.base import MegaKernelBackend
from .....core.kernel.registry import register_mega_kernel
from .....shims.cutedsl_internal_wiring import internal_kernels, snapshot_revision
from .....shims.cutedsl_provider import provider_from_kernel_name
from .....core.runtime import (
    mxfp8_cutedsl_runtime_requirements,
    nvfp4_cutedsl_runtime_requirements,
)
from .....core.validation.common import (
    MoEEpConfigError,
    validate_mega_arch,
    validate_mega_fleet_params,
)
from .....weights import PrequantizedMoEWeights
from ..shared_expert import validate_shared_inputs
from ..weight_validation import check_transformed_mega_weights_structure
from .genphase_config import GenphaseConfigMixin
from .shared_expert import (
    Sm100SharedExpertWeights,
    bind_shared_weights,
    prepare_shared_weights,
    split_shared_weights,
    stage_shared_inputs,
)

from .common.activation_batch_invariant import batch_invariant_numerical_metadata

if TYPE_CHECKING:
    from .....config import FleetParams
    from .....tensors import EplbRouting, MoEEpTensors
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100BlockScaledMoeConfig,
    )

    from .mxfp8_mxfp4_bf16_cutedsl.config import (
        Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    )
    from .mxfp8_mxfp8_bf16_cutedsl.config import (
        Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )
    from .nvfp4_nvfp4_bf16_cutedsl.config import (
        Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    )


class _StandardBlockScaledBackend(GenphaseConfigMixin, MegaKernelBackend):
    _config: (
        Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
        | Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        | Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
    )
    supports_output_view = True
    supports_shared_expert = True
    supports_auto_workspaces = True
    supports_variant_tuning = True
    supports_live_token_tuning = True
    _workspace_mismatch = "Standard configuration differs across EP ranks"
    quant_kind: str | None = None

    @classmethod
    def create(cls, config):
        if config.kernel_variant == "auto":
            from .variant_selection import BlackwellVariantBackend

            return BlackwellVariantBackend(config, cls)
        return cls(config)

    def workspace_override_config(self, config, overrides):
        if (
            config.kernel_variant == "genphase"
            and overrides.get("kernel_variant") == "inference"
        ):
            # Standard takes its geometry from knobs, so clear the layer's
            # GenPhase pins instead of carrying them over.
            pins = dict.fromkeys(self._genphase_constraints())
            if isinstance(config.knobs, dict):
                # A GenPhase knob dictionary holds only those pins. Knobs the
                # caller passes for this workspace replace the default below.
                defaults = {f.name: f.default for f in dataclasses.fields(config)}
                pins["knobs"] = defaults["knobs"]
            overrides = {**pins, **overrides}
        return super().workspace_override_config(config, overrides)

    def workspace_tuning_backend(self, config, kernel_variant):
        from .variant_selection import BlackwellVariantBackend

        if config.kernel_variant == "genphase":
            constraints = self._genphase_constraints()
            if kernel_variant == "inference":
                config = self.workspace_override_config(
                    config, {"kernel_variant": kernel_variant}
                )
            elif kernel_variant == "auto" and constraints:
                # Search both variants: the pins constrain the GenPhase
                # candidates and are left out of the Standard search.
                return BlackwellVariantBackend(
                    dataclasses.replace(
                        config,
                        **dict.fromkeys(constraints),
                        kernel_variant="auto",
                        knobs="auto",
                    ),
                    type(self),
                    genphase_pins=constraints,
                )
            elif constraints:
                config = dataclasses.replace(config, **constraints)
        if kernel_variant != "genphase":
            return super().workspace_tuning_backend(config, kernel_variant)

        return BlackwellVariantBackend(
            dataclasses.replace(config, kernel_variant="genphase", knobs="auto"),
            type(self),
        )

    def __init__(self, config):
        """Validate selector constraints and initialize output capabilities."""
        super().__init__(config)
        if getattr(config, "batch_invariant", False):
            from .common.nvfp4_batch_invariant import nvfp4_batch_invariant_arch

            self._arithmetic_arch = nvfp4_batch_invariant_arch()
        if config.kernel_variant not in ("inference", "genphase"):
            raise MoEEpConfigError(
                f"unsupported kernel_variant {config.kernel_variant!r}"
            )
        if config.kernel_variant == "genphase":
            self._init_genphase_config()
        self._standard_profiles: dict[tuple, Sm100BlockScaledMoeConfig] = {}
        if config.knobs not in (None, "cache", "auto") and not isinstance(
            config.knobs, dict
        ):
            raise MoEEpConfigError(
                "knobs must be a dictionary, 'cache', 'auto', or None."
            )
        self.supports_unfinalized_output = config.finalize_mode is FinalizeMode.NONE
        if config.kernel_variant == "inference" and any(
            getattr(config, name, None) is not None
            for name in ("mma_tiler_mnk", "cluster_shape_mn", "schedule_policy")
        ):
            raise MoEEpConfigError("Use knobs for standard inference geometry.")

    def coordinate_workspace_replacement(
        self, workspace, *, num_tokens=None, output_mode=None
    ):
        from .automatic import coordinate_workspace_replacement

        return coordinate_workspace_replacement(self, workspace)

    def get_tuned_knobs(self, workspace=None):
        from .automatic import get_tuned_knobs

        return get_tuned_knobs(workspace)

    def live_token_buckets(self, fleet_params):
        if self._config.knobs != "cache" or not torch.cuda.is_available():
            return []
        if self._config.kernel_variant == "genphase":
            if self._genphase_constraints():
                return []
            from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
                genphase_live_token_buckets,
            )

            return genphase_live_token_buckets(self._genphase_base_config(fleet_params))
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            knob_cache,
        )

        config = self._standard_base_config(fleet_params)
        return knob_cache.live_token_buckets(
            config, constraints=self._standard_cache_constraints(config, fleet_params)
        )

    def _standard_cache_constraints(self, config, fleet):
        if not self._config.enable_in_kernel_fc2_reduce:
            return {"reduce_topk_in_kernel": False}
        # Turning off in-kernel reduction would require a different finalizer
        # and therefore a different cache key for a persistent request.
        if (
            config.reduce_topk_in_kernel
            and self._finalize_mode(fleet) is FinalizeMode.PERSISTENT
        ):
            return {"reduce_topk_in_kernel": True}
        return None

    def _finalize_mode(self, fleet):
        """Resolve AUTO for inference; GenPhase requires default finalization."""
        if (
            self._config.kernel_variant == "genphase"
            or self._config.shared_expert is not None
        ):
            return FinalizeMode.DEFAULT
        mode = self._config.finalize_mode
        if mode is not FinalizeMode.AUTO:
            return mode
        if self._cake_reducer_supported(fleet):
            return FinalizeMode.CAKE
        if self._config.num_valid_tokens_tensor is not None:
            return FinalizeMode.PERSISTENT
        return FinalizeMode.DEFAULT

    def _cake_reducer_supported(self, fleet):
        from .nvfp4_nvfp4_bf16_cutedsl.backend import _cake_reducer_supported

        return self._kind() == "nvfp4" and _cake_reducer_supported(self._config, fleet)

    def _kind(self):
        return self.quant_kind or self._config.kind

    def ep_tuning_contract(self, fleet_params):
        if self._config.shared_expert is not None:
            raise NotImplementedError(
                "Mega versus Split tuning requires routed-only experts"
            )
        contract = super().ep_tuning_contract(fleet_params)
        if self._config.knobs == "auto" and self._config.enable_in_kernel_fc2_reduce:
            contract["revision"] = "blackwell-complete-ep-ikr-v2"
        if provider_from_kernel_name(self._config.kernel_name) == "cutedsl_internal":
            # Tuning made with an older snapshot must not match a refreshed one.
            contract["revision"] += "-internal-" + snapshot_revision()
        return contract

    def runtime_requirements(self, bootstrap):
        require = (
            nvfp4_cutedsl_runtime_requirements
            if self._kind() == "nvfp4"
            else mxfp8_cutedsl_runtime_requirements
        )
        return require(bootstrap)

    def validate_init(self, bootstrap, fleet_params):
        self._validate_init_local(bootstrap, fleet_params)
        self._workspace_config(fleet_params)

    def _validate_init_local(self, bootstrap, fleet_params):
        validate_mega_arch()
        if getattr(self._config, "batch_invariant", False):
            from .common.block_scaled_batch_invariant import (
                validate_block_scaled_batch_invariant,
            )

            from .common.nvfp4_batch_invariant import nvfp4_batch_invariant_arch

            self._arithmetic_arch = nvfp4_batch_invariant_arch()
            validate_block_scaled_batch_invariant(
                self._config, arch=self._arithmetic_arch
            )
        self._ensure_ep_bootstrap(bootstrap)
        if (
            self._config.shared_expert is not None
            and fleet_params.token_hidden_size % 128
        ):
            raise MoEEpConfigError(
                "Blackwell shared_expert requires hidden size divisible by 128"
            )
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=self._config.intermediate_size,
            top_k=self._config.top_k,
            alignment=64,
        )

    def _gather_workspace_proposals(self, error, proposal=None):
        """Share preparation errors before returning the ranks' proposals."""
        import torch.distributed as dist

        reports = [None] * self.ep_world_size
        dist.all_gather_object(reports, (error, proposal), group=self.ep_comm_group)
        failures = [
            f"rank {rank}: {error}"
            for rank, (error, _) in enumerate(reports)
            if error is not None
        ]
        if failures:
            raise MoEEpConfigError(
                "Workspace preparation failed on EP ranks: " + "; ".join(failures)
            )
        return [proposal for _, proposal in reports]

    def _workspace_proposal(self, fleet_params, *, config=None):
        if config is None:
            config = self._workspace_config(fleet_params)
        return dataclasses.replace(config, rank=0)

    def _workspace_pool_request(self, fleet_params):
        """Agree on tuning mode and geometry before any rank checks the pool."""
        if self._config.kernel_variant == "inference" and self.ep_world_size > 1:
            error, proposal = None, None
            try:
                knobs = self._config.knobs
                mode = "explicit" if isinstance(knobs, dict) else knobs
                proposal = mode, self._workspace_proposal(fleet_params)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            proposals = self._gather_workspace_proposals(error, proposal)
            if any(p != proposal for p in proposals):
                raise MoEEpConfigError(self._workspace_mismatch)
        return super()._workspace_pool_request(fleet_params)

    def _default_knobs(self, fleet):
        """Return the inherited block-scaled profile for this buffer capacity."""
        if getattr(self._config, "batch_invariant", False):
            from .common.block_scaled_batch_invariant import (
                block_scaled_batch_invariant_default_knobs,
            )

            return block_scaled_batch_invariant_default_knobs(
                self._config, "standard", arch=self._arithmetic_arch
            )
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            default_knobs,
        )

        return default_knobs(
            fleet.max_tokens_per_rank,
            dtype="nvfp4" if self._kind() == "nvfp4" else "mxfp8",
            combine_dtype=getattr(self._config, "combine_dtype", "bf16"),
            enable_in_kernel_fc2_reduce=self._config.enable_in_kernel_fc2_reduce,
        )

    def _workspace_config(self, fleet):
        config = self._resolve_workspace_config(fleet)
        if self._config.kernel_variant == "genphase":
            self._check_genphase_selection(config)
        return config

    def _resolve_workspace_config(self, fleet):
        """Resolve a profile without communication so a group can agree on it."""
        if self._config.kernel_variant == "genphase":
            return self._genphase_config(fleet)
        config = self._standard_base_config(fleet)
        if self._config.knobs != "cache" or not torch.cuda.is_available():
            return config
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            knob_cache,
        )

        key = (config, fleet.tuning_live_tokens, torch.cuda.current_device())
        # Workspace pooling and allocation must use the same selection even if
        # another process updates the cache after this profile is resolved.
        if key not in self._standard_profiles:
            knobs = knob_cache.lookup_knobs(
                config,
                live_tokens=fleet.tuning_live_tokens,
                constraints=self._standard_cache_constraints(config, fleet),
                allow_replay_fallback=True,
            )
            self._standard_profiles[key] = (
                dataclasses.replace(config, **knobs) if knobs is not None else config
            )
        return self._standard_profiles[key]

    def _standard_base_config(self, fleet):
        """Translate fixed overrides or capacity defaults to native options."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            Sm100BlockScaledMoeConfig,
        )

        k = self._config
        if getattr(k, "batch_invariant", False):
            from .common.block_scaled_batch_invariant import (
                block_scaled_batch_invariant_default_knobs,
                block_scaled_batch_invariant_metadata,
                validate_block_scaled_batch_invariant,
            )

            knobs = block_scaled_batch_invariant_default_knobs(
                self._config, "standard", arch=self._arithmetic_arch
            )
            if isinstance(k.knobs, dict):
                knobs.update(k.knobs)
            validate_block_scaled_batch_invariant(
                k, knobs, implementation="standard", arch=self._arithmetic_arch
            )
            return Sm100BlockScaledMoeConfig(
                num_total_experts=fleet.num_experts,
                max_tokens_per_rank=fleet.max_tokens_per_rank,
                num_topk=k.top_k,
                hidden=fleet.token_hidden_size,
                intermediate=k.intermediate_size,
                rank=self.ep_rank,
                world_size=self.ep_world_size,
                quant_kind=self._kind(),
                provider=provider_from_kernel_name(k.kernel_name),
                gate_up_clamp=k.gate_up_clamp
                if k.gate_up_clamp is not None
                else k.activation_clamp,
                apply_routing_weights_before_fc2=k.apply_routing_weights_before_fc2,
                use_persistent_finalize_kernel=self._finalize_mode(fleet)
                is FinalizeMode.PERSISTENT,
                use_custom_finalize=self._finalize_mode(fleet)
                in (FinalizeMode.NONE, FinalizeMode.CAKE),
                batch_invariant_cake_finalize=self._finalize_mode(fleet)
                is FinalizeMode.CAKE,
                combine_dtype=getattr(k, "combine_dtype", "bf16"),
                **block_scaled_batch_invariant_metadata(k),
                **batch_invariant_numerical_metadata(k),
                **knobs,
            )
        mode = self._finalize_mode(fleet)
        if mode is FinalizeMode.CAKE and not self._cake_reducer_supported(fleet):
            raise MoEEpConfigError(
                "CAKE finalization is unsupported for this workspace."
            )
        kind = self._kind()
        wire = getattr(k, "combine_dtype", "bf16")
        knobs = self._default_knobs(fleet)
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning import (
            STANDARD_KNOB_KEYS,
        )

        native = isinstance(k.knobs, dict) and bool(
            set(k.knobs)
            & (set(STANDARD_KNOB_KEYS) - {"mma_tiler_mnk", "token_back_mode"})
        )
        # Legacy FP4 permits N256/K256; standard inference requires K128 at N256.
        if kind == "nvfp4" and knobs.get("mma_tiler_mnk") == (256, 256, 256):
            knobs["mma_tiler_mnk"] = (256, 256, 128)
        if k.shared_expert is not None:
            # The fused shared tiles return through the epilogue warps.
            knobs["token_back_mode"] = "epi_warps"
            knobs.pop("token_back_by_dispatch", None)
        if isinstance(k.knobs, dict) and not native:
            knobs.update(k.knobs)
        if not knobs.pop("force_static_sched", True):
            raise MoEEpConfigError(
                "force_static_sched=False has no standard-kernel mapping."
            )
        if knobs.pop("enable_iket", False):
            raise MoEEpConfigError("The standard adapter does not expose IKET capture.")
        if knobs.pop("num_sched_stages", None) not in (None, 2):
            raise MoEEpConfigError("The standard scheduler has two stages.")
        if knobs.pop("clc_bundle_size", None) is not None:
            raise MoEEpConfigError("clc_bundle_size has no standard-kernel mapping.")
        allowed = {
            "mma_tiler_mnk",
            "cluster_shape_mnk",
            "use_2cta_instrs",
            "group_hint",
            "schedule_mode",
            "flag_batch",
            "epi_flag_batch",
            "token_back_mode",
            "token_back_by_dispatch",
            "load_balance_mode",
            "non_ubulk_fc2_store",
            "in_kernel_fc2_reduce",
        }
        if unknown := set(knobs) - allowed:
            raise MoEEpConfigError(
                f"Unsupported standard-kernel knobs: {sorted(unknown)}"
            )
        tile = tuple(knobs.get("mma_tiler_mnk", (256, 128, 128)))
        cluster = tuple(knobs.get("cluster_shape_mnk", (2, 1, 1)))
        if len(cluster) != 3 or cluster[2] != 1:
            raise MoEEpConfigError("Standard inference requires cluster K=1.")
        if knobs.get("use_2cta_instrs", tile[0] == 256) != (tile[0] == 256):
            raise MoEEpConfigError("use_2cta_instrs must match tile M.")
        token_back = knobs.get("token_back_mode", "epi_warps")
        if knobs.get("token_back_by_dispatch", False):
            token_back = "reuse_dispatch_warps"
        balance = knobs.get("load_balance_mode", "static")
        if balance not in ("static", "atomic_counter"):
            raise MoEEpConfigError(f"Unsupported load_balance_mode {balance!r}.")
        schedule = knobs.get("schedule_mode", "grouped")
        if schedule not in ("grouped", "phase_interleave"):
            raise MoEEpConfigError(f"Unsupported schedule_mode {schedule!r}.")
        if schedule == "phase_interleave" and balance != "atomic_counter":
            raise MoEEpConfigError(
                "schedule_mode='phase_interleave' requires "
                "load_balance_mode='atomic_counter'."
            )
        reduce = bool(knobs.get("in_kernel_fc2_reduce", False))
        if native:
            if unknown := set(k.knobs) - set(STANDARD_KNOB_KEYS):
                raise MoEEpConfigError(
                    f"unknown Blackwell standard knob keys: {sorted(unknown)}"
                )
            reduce = k.knobs.get("reduce_topk_in_kernel", reduce)
        if reduce and not k.enable_in_kernel_fc2_reduce:
            raise MoEEpConfigError("In-kernel reduction must be enabled in the config.")
        options = dict(
            num_total_experts=fleet.num_experts,
            max_tokens_per_rank=fleet.max_tokens_per_rank,
            num_topk=k.top_k,
            hidden=fleet.token_hidden_size,
            intermediate=k.intermediate_size,
            rank=self.ep_rank,
            world_size=self.ep_world_size,
            quant_kind=kind,
            shared_expert=k.shared_expert,
            provider=provider_from_kernel_name(k.kernel_name),
            mma_tiler_mnk=tile,
            cluster_shape_mn=cluster[:2],
            schedule_policy=(schedule, knobs.get("group_hint")),
            work_id_mode="grid_stride" if balance == "static" else "atomic_counter",
            token_in_flag_batch=knobs.get("flag_batch", 1),
            epi_flag_batches=tuple(knobs.get("epi_flag_batch", (1, 1))),
            token_back_mode=token_back,
            fc2_use_bulk=not knobs.get("non_ubulk_fc2_store", True),
            gate_up_clamp=(
                k.gate_up_clamp if k.gate_up_clamp is not None else k.activation_clamp
            ),
            activation=getattr(k, "activation", "swiglu"),
            situ_beta=getattr(k, "situ_beta", None),
            situ_linear_beta=getattr(k, "situ_linear_beta", None),
            swiglu_alpha=getattr(k, "swiglu_alpha", None),
            swiglu_beta=getattr(k, "swiglu_beta", None),
            use_custom_finalize=mode in (FinalizeMode.NONE, FinalizeMode.CAKE),
            use_persistent_finalize_kernel=mode is FinalizeMode.PERSISTENT
            and not reduce,
            apply_routing_weights_before_fc2=getattr(
                k, "apply_routing_weights_before_fc2", True
            ),
            combine_dtype=wire,
            reduce_topk_in_kernel=reduce,
            enable_fc1_activation_per_token_scale=getattr(
                k, "enable_fc1_activation_per_token_scale", False
            ),
        )
        if native:
            options.update(k.knobs)
            try:
                return Sm100BlockScaledMoeConfig(**options)
            except (TypeError, ValueError) as exc:
                raise MoEEpConfigError("Invalid native standard tuning knobs.") from exc
        return Sm100BlockScaledMoeConfig(**options)

    def preprocess_weights(self, weights, fleet_params):
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            preprocess_block_scaled_weights,
            preprocess_prequantized_block_scaled_weights,
        )

        kwargs = dict(
            quant_kind=self._kind(), intermediate_size=self._config.intermediate_size
        )
        if isinstance(weights, PrequantizedMoEWeights):
            scale_dtype = (
                torch.float8_e4m3fn if self._kind() == "nvfp4" else torch.float8_e8m0fnu
            )

            def typed_scale(scale):
                return scale.view(scale_dtype) if scale.dtype == torch.uint8 else scale

            routed = preprocess_prequantized_block_scaled_weights(
                weights.w13,
                weights.w2,
                typed_scale(weights.w13_scale),
                typed_scale(weights.w2_scale),
                hidden_size=fleet_params.token_hidden_size,
                **kwargs,
            )
        else:
            routed = preprocess_block_scaled_weights(weights.w13, weights.w2, **kwargs)
        return prepare_shared_weights(self._config, weights, routed, fleet_params)

    def validate_transformed_weights(
        self, transformed_weights, bootstrap, fleet_params
    ):
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            validate_standard_weights,
        )
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.block_scaled import (
            validate_shared_weights,
        )

        routed, shared = split_shared_weights(self._config, transformed_weights)
        cfg = self._workspace_config(fleet_params)
        device = torch.device("cuda", torch.cuda.current_device())
        validate_standard_weights(routed, cfg, device)
        validate_shared_weights(shared, cfg, device)

    def _allocate_workspace(self, fleet_params):
        """Allocate variant-specific buffers and initialize expert scale tensors."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            Sm100BlockScaledSymmBuffer,
            Sm100GenphaseSymmBuffer,
        )

        cfg = self._workspace_config(fleet_params)
        process_group = self.ep_comm_group if self.ep_world_size > 1 else None
        if cfg.kernel_variant == "genphase":
            workspace = Sm100GenphaseSymmBuffer(cfg, process_group=process_group)
        else:
            workspace = Sm100BlockScaledSymmBuffer(
                cfg,
                process_group=process_group,
                num_valid_tokens_tensor=(
                    self._config.num_valid_tokens_tensor
                    if cfg.use_persistent_finalize_kernel
                    else None
                ),
            )

        self._prepare_workspace_outputs(workspace, process_group)
        return workspace

    def _prepare_workspace_outputs(self, workspace, process_group) -> None:
        cfg = workspace.config

        def prepare_outputs():
            if self.supports_unfinalized_output:
                workspace._unfinalized_route_map = torch.arange(
                    cfg.max_tokens_per_rank * cfg.num_topk,
                    dtype=torch.int32,
                    device=workspace.device,
                ).view(cfg.max_tokens_per_rank, cfg.num_topk)
                workspace._unfinalized_weights = torch.ones_like(workspace.topk_weights)
            if self._kind() == "nvfp4":
                for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
                    value = getattr(self._config, name)
                    if isinstance(value, (int, float)):
                        getattr(workspace, name).fill_(value)
                    elif value is not None:
                        getattr(workspace, name).copy_(value)

        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import comm

        comm.prepare_local(
            prepare_outputs,
            cfg.world_size,
            process_group,
            phase="backend output preparation",
        )

    def _workspace_pool_key(self, fleet_params, *, config=None):
        """Key fixed workspaces by geometry, finalization and borrowed tensors."""
        if self._config.knobs == "auto":
            return None
        from .....core.kernel.workspace_pool import epilogue_pool_key

        if config is None:
            config = self._workspace_config(fleet_params)
        return (
            self.kernel_name(),
            torch.cuda.current_device(),
            self.ep_rank,
            id(self._ep_comm_group),
            config,
            self.batch_invariant_fingerprint(fleet_params, config=config),
            self._finalize_mode(fleet_params),
            (
                epilogue_pool_key(self._config.num_valid_tokens_tensor)
                if getattr(config, "use_persistent_finalize_kernel", False)
                else None
            ),
            tuple(
                epilogue_pool_key(getattr(self._config, name, None))
                for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const")
            ),
        )

    def batch_invariant_fingerprint(self, fleet_params, *, config=None):
        if not getattr(self._config, "batch_invariant", False):
            return None
        from .common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_fingerprint,
        )

        # Resolve and validate the actual pinned/cached plan before issuing a receipt.
        if config is None:
            config = self._workspace_config(fleet_params)
        return block_scaled_batch_invariant_fingerprint(
            config, arch=self._arithmetic_arch
        )

    def _staging(self):
        if self._kind() == "nvfp4":
            from .nvfp4_nvfp4_bf16_cutedsl import staging
        else:
            from .mxfp8_mxfp8_bf16_cutedsl import staging
        return staging

    def validate_forward(self, t, fleet_params, *, quantize_input):
        validate_shared_inputs(
            self._config, t, fleet_params, quantize_input=quantize_input
        )
        staging = self._staging()
        if self._kind() == "nvfp4":
            staging.validate_nvfp4_forward_inputs(
                t.hidden_states,
                t.topk_ids,
                t.topk_weights,
                fleet_params,
                top_k=self._config.top_k,
                quantize_input=quantize_input,
                scales=t.scales,
            )
            staging.validate_fc1_activation_per_token_scale(
                t.fc1_activation_per_token_scale,
                num_tokens=t.hidden_states.shape[0],
                enabled=self._config.enable_fc1_activation_per_token_scale,
            )
        else:
            staging.validate_mxfp8_forward_inputs(
                t.hidden_states,
                t.topk_ids,
                t.topk_weights,
                fleet_params,
                top_k=self._config.top_k,
                quantize_input=quantize_input,
                scales=t.scales,
                kind=self._kind(),
            )
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            value = getattr(t, name)
            if value is not None and (
                self._kind() != "nvfp4"
                or value.dtype != torch.float32
                or tuple(value.shape)
                != (fleet_params.num_experts // self.ep_world_size,)
                or value.device != t.hidden_states.device
            ):
                raise MoEEpConfigError(
                    f"{name} requires one FP32 value per local NVFP4 expert."
                )

    def validate_eplb_routing(
        self,
        t: MoEEpTensors,
        fleet_params: FleetParams,
        eplb_routing: EplbRouting,
        *,
        quantize_input: bool,
    ) -> None:
        from flashinfer.moe_ep.backends.mega.kernel.quant_stage import (
            fused_quant_stage_supported,
        )

        kind = self._kind()
        if (
            kind not in ("mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2", "nvfp4")
            or self._config.knobs == "auto"
            or self._config.batch_invariant
            or not self._staging()._use_fused_stage()
        ):
            raise MoEEpConfigError(
                "EPLB routing requires fixed Blackwell fused block-scaled "
                "staging with batch invariance disabled"
            )
        if quantize_input and kind == "nvfp4":
            config = cast("Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig", self._config)
            if (
                not math.isfinite(config.input_norm_const)
                or config.input_norm_const <= 0
            ):
                raise MoEEpConfigError(
                    "NVFP4 EPLB staging requires a finite positive input_norm_const"
                )
        x, ids, scores = t.hidden_states, t.topk_ids, t.topk_weights
        input_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,)
        if not quantize_input:
            if kind == "nvfp4":
                input_dtypes = (
                    torch.uint8,
                    getattr(torch, "float4_e2m1fn_x2", torch.uint8),
                )
            else:
                input_dtypes = (self._staging()._mxfp8_data_dtype(kind),)
        input_width = fleet_params.token_hidden_size // (
            2 if kind == "nvfp4" and not quantize_input else 1
        )
        if (
            x.ndim != 2
            or not x.is_cuda
            or x.dtype not in input_dtypes
            or x.shape[1] != input_width
            or ids.shape != (x.shape[0], self._config.top_k)
            or scores.shape != ids.shape
            or ids.device != x.device
            or scores.device != x.device
            or ids.dtype not in (torch.int32, torch.int64)
            or scores.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise MoEEpConfigError(
                "Blackwell EPLB requires matching activation and routing tensors"
            )
        if quantize_input and (
            not x.is_contiguous()
            or not fused_quant_stage_supported(x, quant_type=kind)
            or ids.shape[1] > 128
            or any(
                not value.is_contiguous() or value.data_ptr() % 16
                for value in (ids, scores)
            )
        ):
            raise MoEEpConfigError(
                "Blackwell EPLB requires the fused BF16 staging layout"
            )
        if not quantize_input:
            scales = t.scales
            scale_dtypes = (
                (torch.float8_e4m3fn, torch.uint8)
                if kind == "nvfp4"
                else (torch.float8_e8m0fnu,)
            )
            scale_width = fleet_params.token_hidden_size // (
                16 if kind == "nvfp4" else 32
            )
            if (
                scales is None
                or scales.ndim != 2
                or scales.shape[0] != x.shape[0]
                or scales.shape[1] < scale_width
                or scales.dtype not in scale_dtypes
                or scales.device != x.device
            ):
                raise MoEEpConfigError(
                    "Prequantized Blackwell EPLB requires matching activation scales"
                )
        if (
            eplb_routing.expert_load.numel() != fleet_params.num_experts
            or eplb_routing.expert_load.device != x.device
        ):
            raise MoEEpConfigError(
                "EPLB routing requires one load counter per physical expert "
                "on the input CUDA device"
            )

    def stage_inputs_with_eplb(
        self,
        t: MoEEpTensors,
        workspace,
        eplb_routing: EplbRouting,
        *,
        quantize_input: bool,
    ) -> None:
        self.stage_inputs(
            t, workspace, quantize_input=quantize_input, eplb_routing=eplb_routing
        )

    def stage_inputs(self, t, workspace, *, quantize_input, eplb_routing=None):
        """Stage quantized activations, mask padded routes and refresh live scales."""
        n = t.hidden_states.shape[0]
        cfg = workspace.config
        if self._kind() == "nvfp4":
            self._staging().validate_fc1_activation_per_token_scale(
                t.fc1_activation_per_token_scale,
                num_tokens=n,
                enabled=getattr(cfg, "enable_fc1_activation_per_token_scale", False),
            )
        if quantize_input:
            kwargs = (
                dict(
                    norm_const=self._config.input_norm_const,
                    batch_invariant=self._config.batch_invariant,
                )
                if self._kind() == "nvfp4"
                else dict(
                    kind=self._kind(),
                    **(
                        {"batch_invariant": True}
                        if getattr(self._config, "batch_invariant", False)
                        else {}
                    ),
                )
            )
            if eplb_routing is not None:
                kwargs["eplb_tables"] = eplb_routing._tensors()
            # The shared stager rounds scale columns to four; the native
            # workspace keeps a wider row stride for its TMA alignment.
            self._staging().stage_mega_moe_inputs(
                t.hidden_states,
                t.topk_weights,
                t.topk_ids,
                workspace.x,
                workspace.x_sf[:, : ((cfg.hidden // cfg.sf_vec_size + 3) // 4) * 4],
                workspace.topk_idx,
                workspace.topk_weights,
                **kwargs,
            )
        else:
            from ..routing_staging import stage_packed_inputs

            width = cfg.hidden // cfg.sf_vec_size
            if not stage_packed_inputs(
                t,
                workspace,
                scale_cols=width,
                zero_masked_scores=self._kind() == "mxfp4_mxfp8",
                eplb_routing=eplb_routing,
            ):
                workspace.x[:n].view(torch.uint8).copy_(
                    t.hidden_states.view(torch.uint8)
                )
                workspace.x_sf[:n].view(torch.uint8).zero_()
                workspace.x_sf[:n, :width].view(torch.uint8).copy_(
                    t.scales[:, :width].view(torch.uint8)
                )
                if self._kind() == "mxfp4_mxfp8" or eplb_routing is not None:
                    from ..routing_staging import stage_routes

                    stage_routes(
                        t.topk_ids,
                        t.topk_weights,
                        workspace.topk_idx,
                        workspace.topk_weights,
                        workspace=workspace,
                        zero_masked_scores=self._kind() == "mxfp4_mxfp8",
                        eplb_routing=eplb_routing,
                    )
                else:
                    workspace.topk_idx[:n].copy_(t.topk_ids)
                    workspace.topk_weights[:n].copy_(t.topk_weights)
                workspace.topk_idx[n:].fill_(-1)
            from flashinfer.moe_ep.backends.mega.kernel.quant_stage import (
                note_staged_tokens,
            )

            note_staged_tokens(workspace.topk_idx, n)
        stage_shared_inputs(t, workspace, quantize_input=quantize_input)
        workspace.note_staged_tokens(n)
        if (
            self.supports_unfinalized_output
            and not cfg.apply_routing_weights_before_fc2
        ):
            weights = workspace._unfinalized_weights[:n]
            weights.copy_(workspace.topk_weights[:n])
            weights.masked_fill_(
                (workspace.topk_idx[:n] < 0)
                | (workspace.topk_idx[:n] >= cfg.num_total_experts),
                0,
            )
        if getattr(cfg, "enable_fc1_activation_per_token_scale", False):
            workspace.fc1_activation_per_token_scale[:n].copy_(
                t.fc1_activation_per_token_scale
            )
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            value = getattr(t, name)
            target = getattr(workspace, name)
            if target is None:
                continue
            if value is None:
                value = getattr(self._config, name, None)
            if value is None or isinstance(value, (int, float)):
                target.fill_(1.0 if value is None else value)
            else:
                target.copy_(value)

        if self._config.knobs == "auto" and not self.supports_unfinalized_output:
            workspace._tuning_inputs = (t, quantize_input)

    def validate_capture_ready(self, workspace, transformed_weights):
        """Require the workspace and any terminal reducer to be warmed up."""
        if workspace._compiled is None:
            if self._config.kernel_variant == "genphase":
                raise MoEEpConfigError("Warm up GenPhase before CUDA graph capture")
            raise RuntimeError("Warm up the standard workspace before graph capture.")
        if (
            getattr(workspace.config, "use_custom_finalize", False)
            and not self.supports_unfinalized_output
        ):
            from flashinfer.jit.cake_megamoe_topk_reduce import (
                is_cake_megamoe_topk_reduce_module_loaded,
            )

            if not is_cake_megamoe_topk_reduce_module_loaded():
                raise RuntimeError("Warm up the terminal reducer before graph capture.")

    def compute(self, workspace, transformed_weights, *, output):
        """Launch the prepared MoE and its selected BF16 finalization path."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            sm100_block_scaled_mega_launch_thunk,
            sm100_block_scaled_mega_moe,
        )

        from .automatic import prepare_auto_configuration

        bind_shared_weights(workspace, transformed_weights)
        if self._config.knobs == "auto":
            prepare_auto_configuration(
                self, workspace, transformed_weights, output, workspace.staged_tokens()
            )
        if self.supports_unfinalized_output:
            raise ValueError("finalize_mode=NONE requires compute_unfinalized()")
        n = workspace.staged_tokens()
        if n is None:
            raise ValueError("compute() requires stage_inputs() first")
        if not getattr(workspace.config, "use_custom_finalize", False):
            view = sm100_block_scaled_mega_moe(
                output,
                *transformed_weights,
                workspace,
                num_tokens=n,
                fast_math=self._config.fast_math,
            )
            return output if output is not None else view
        from flashinfer.jit.cake_megamoe_topk_reduce import (
            get_cake_megamoe_topk_reduce_module,
        )

        partials = workspace.custom_finalize_workspace()
        thunk = sm100_block_scaled_mega_launch_thunk(*transformed_weights, workspace)
        reducer = get_cake_megamoe_topk_reduce_module(workspace.device)
        stream = torch.cuda.current_stream().cuda_stream
        thunk()
        if getattr(workspace.config, "batch_invariant", False):
            reducer.run_batch_invariant(
                partials,
                workspace.topk_idx,
                workspace.output_activation,
                n,
                workspace.config.num_total_experts,
                stream,
            )
        else:
            reducer.run(partials, workspace.output_activation, n, stream)
        if output is None:
            return workspace.output_activation[:n]
        output[:n].copy_(workspace.output_activation[:n])
        return output

    def compute_unfinalized(self, workspace, transformed_weights):
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            sm100_block_scaled_mega_launch_thunk,
        )

        if not self.supports_unfinalized_output:
            raise ValueError("compute_unfinalized() requires finalize_mode=NONE")
        if self._config.knobs == "auto":
            from .automatic import prepare_auto_configuration

            prepare_auto_configuration(
                self, workspace, transformed_weights, None, workspace.staged_tokens()
            )
        n = workspace.staged_tokens()
        if n is None:
            raise ValueError("compute_unfinalized() requires stage_inputs() first")
        partials = workspace.custom_finalize_workspace()
        rows = partials[:n].view(n * workspace.config.num_topk, workspace.config.hidden)
        weights = workspace._unfinalized_weights[:n]
        if workspace.config.batch_invariant:
            if workspace.config.apply_routing_weights_before_fc2:
                weights.fill_(1.0)
            else:
                weights.copy_(workspace.topk_weights[:n])
            weights.masked_fill_(
                (workspace.topk_idx[:n] < 0)
                | (workspace.topk_idx[:n] >= workspace.config.num_total_experts),
                0,
            )
        route_map = workspace._unfinalized_route_map[:n]
        thunk = sm100_block_scaled_mega_launch_thunk(*transformed_weights, workspace)
        thunk()
        return rows, weights, route_map


@register_mega_kernel("sm100_nvfp4_nvfp4_bf16_cutedsl")
class StandardNvfp4Backend(_StandardBlockScaledBackend):
    quant_kind = "nvfp4"

    def prepare_transformed_weights(self, transformed_weights, bootstrap, fleet_params):
        routed, shared = split_shared_weights(self._config, transformed_weights)
        check_transformed_mega_weights_structure(routed)
        prepared = []
        for leg in routed:
            weight, scale = leg
            # Older callers supplied E4M3 scales as byte views.
            if isinstance(scale, torch.Tensor) and scale.dtype == torch.uint8:
                leg = (weight, scale.view(torch.float8_e4m3fn))
            prepared.append(leg)
        fc1, fc2 = prepared
        if fc1 is not routed[0] or fc2 is not routed[1]:
            routed = (fc1, fc2)
            transformed_weights = (
                routed if shared is None else Sm100SharedExpertWeights(routed, shared)
            )
        return super().prepare_transformed_weights(
            transformed_weights, bootstrap, fleet_params
        )

    @classmethod
    def kernel_name(cls):
        return "sm100_nvfp4_nvfp4_bf16_cutedsl"


@register_mega_kernel("sm100_mxfp8_mxfp8_bf16_cutedsl")
class StandardMxfp8Backend(_StandardBlockScaledBackend):
    @classmethod
    def kernel_name(cls):
        return "sm100_mxfp8_mxfp8_bf16_cutedsl"


@register_mega_kernel("sm100_mxfp8_mxfp4_bf16_cutedsl")
class StandardMxfp8Mxfp4Backend(_StandardBlockScaledBackend):
    quant_kind = "mxfp4_mxfp8"
    _workspace_mismatch = (
        "MXFP4 configuration or active cluster count differs across EP ranks"
    )

    # Expected rows per expert = world_size * capacity * top_k / num_experts.
    # Capacity determines the profile, including underfilled graph replays.
    _N64_MAX_ROWS = 64
    _PHASE_INTERLEAVE_MIN_ROWS = 128
    # Empirical FC1 depth needed to amortize the phase-interleave prologue.
    _PHASE_INTERLEAVE_MIN_TILES_PER_CLUSTER = 7

    def _active_clusters(self, cluster_size):
        """Query cached cluster occupancy on the bound EP device."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            max_active_clusters,
        )

        if not torch.cuda.is_available():
            raise MoEEpConfigError(
                "Automatic MXFP4 schedule selection requires CUDA; "
                "set knobs={'schedule_mode': 'grouped'} for CPU-only configuration."
            )
        device = self._ep_bootstrap.device if self._ep_bootstrap else None
        with torch.cuda.device(device):
            # Initialize the CUDA context before the driver's occupancy probe.
            torch.cuda.current_stream()
            return max_active_clusters(cluster_size)

    def validate_init(self, bootstrap, fleet_params):
        """Coordinate validation failures when the EP group is available."""
        self._ensure_ep_bootstrap(bootstrap)
        # Initial construction validates before runtime bootstrap. Explicit
        # workspace creation has an EP group and must fail collectively.
        if (
            self._config.kernel_variant != "inference"
            or self.ep_world_size == 1
            or self._ep_comm_group is None
        ):
            return super().validate_init(bootstrap, fleet_params)
        error = None
        try:
            super().validate_init(bootstrap, fleet_params)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._gather_workspace_proposals(error)

    def _workspace_proposal(self, fleet_params, *, config=None):
        config = super()._workspace_proposal(fleet_params, config=config)
        m, n = config.cluster_shape_mn
        return config, self._active_clusters(m * n)

    def _default_knobs(self, fleet):
        """Choose MXFP4 defaults by expert fill and FC1 work per cluster."""
        if getattr(self._config, "batch_invariant", False):
            return super()._default_knobs(fleet)
        # Deliberately retain the validated epi flag batches (2, 4) and
        # the token-back switch at capacity 2048 from the MXFP8 profile.
        knobs = super()._default_knobs(fleet)
        routes = self.ep_world_size * fleet.max_tokens_per_rank * self._config.top_k
        rows = routes / fleet.num_experts
        small = rows < self._N64_MAX_ROWS
        tile = (256, 64 if small else 128, 128)
        knobs.update(
            mma_tiler_mnk=tile,
            group_hint=4096,
            flag_batch=1,
            load_balance_mode="atomic_counter" if small else "static",
        )
        overrides = self._config.knobs
        if isinstance(overrides, dict) and set(overrides) & {
            "mma_tiler_mnk",
            "cluster_shape_mnk",
            "cluster_shape_mn",
            "fallback_cluster_shape_mn",
            "max_sm_count",
            "schedule_mode",
            "schedule_policy",
            "group_hint",
            "load_balance_mode",
            "work_id_mode",
        }:
            policy = overrides.get("schedule_policy")
            if overrides.get("schedule_mode") == "phase_interleave" or (
                isinstance(policy, (tuple, list))
                and len(policy) == 2
                and policy[0] == "phase_interleave"
            ):
                # Phase scheduling needs atomic claims and derives its own hint.
                knobs["load_balance_mode"] = "atomic_counter"
                knobs["group_hint"] = None
            # Custom geometry/claims are outside the measured depth heuristic.
            # Keep grouped as the compatible default; explicit schedules win later.
            return knobs
        if rows >= self._PHASE_INTERLEAVE_MIN_ROWS:
            # The FC1 prologue leaves little to interleave in shallow workloads.
            cluster = knobs.get("cluster_shape_mnk", (2, 1, 1))
            clusters = self._active_clusters(cluster[0] * cluster[1])
            token_tile_routes = fleet.num_experts * tile[1]
            token_tiles = (routes + token_tile_routes - 1) // token_tile_routes
            weight_tiles = (2 * self._config.intermediate_size + tile[0] - 1) // tile[0]
            fc1_tiles = (
                (fleet.num_experts // self.ep_world_size) * token_tiles * weight_tiles
            )
            if fc1_tiles >= clusters * self._PHASE_INTERLEAVE_MIN_TILES_PER_CLUSTER:
                knobs.update(
                    schedule_mode="phase_interleave",
                    group_hint=None,
                    load_balance_mode="atomic_counter",
                )
        return knobs

    @classmethod
    def kernel_name(cls):
        return "sm100_mxfp8_mxfp4_bf16_cutedsl"

    def validate_forward(self, t, fleet_params, *, quantize_input):
        if t.hidden_states.ndim != 2 or t.topk_ids.ndim != 2:
            raise MoEEpConfigError("Activations and expert IDs must be 2D.")
        if quantize_input and t.hidden_states.dtype != torch.bfloat16:
            raise MoEEpConfigError(
                "MXFP4/MXFP8 quantize_input=True requires BF16 inputs."
            )
        if t.topk_ids.dtype not in (torch.int32, torch.int64):
            raise MoEEpConfigError("Expert IDs must be int32 or int64.")
        if t.topk_weights.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise MoEEpConfigError("Routing scores must be FP16, BF16 or FP32.")
        device = torch.device("cuda", torch.cuda.current_device())
        inputs = (t.hidden_states, t.topk_ids, t.topk_weights)
        if t.scales is not None:
            inputs += (t.scales,)
        if any(tensor.device != device for tensor in inputs):
            raise MoEEpConfigError("Inputs must be on the current CUDA device.")
        super().validate_forward(t, fleet_params, quantize_input=quantize_input)


# The internal provider runs the same backends. Its kernel names come from the
# wiring table, which the snapshot refresh keeps in step with the snapshot.
_STANDARD_BACKENDS = {
    backend.kernel_name(): backend
    for backend in (
        StandardNvfp4Backend,
        StandardMxfp8Backend,
        StandardMxfp8Mxfp4Backend,
    )
}
for _kernel in internal_kernels("sm100"):
    register_mega_kernel(_kernel.name)(_STANDARD_BACKENDS[_kernel.public_name])
