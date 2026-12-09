"""Rank-local scratch reuse for fixed Blackwell MegaMoE plans."""

from collections.abc import Callable

import torch

from .....config import BootstrapConfig, FinalizeMode, FleetParams
from .....core.kernel.base import MegaKernelBackend
from .....core.kernel.workspace_pool import acquire_workspace_group
from .....core.runtime.bootstrap import _resolve_local_device
from .....core.validation.common import MoEEpConfigError
from .....shims.sm100.cutedsl_megamoe.sources import (
    Sm100BlockScaledSymmBuffer,
    Sm100GenphaseMoeConfig,
    Sm100GenphaseSymmBuffer,
    comm,
)
from .....shims.sm100.cutedsl_megamoe.sources.block_scaled import BlockScaledSymmBuffer
from .standard_cutedsl import _StandardBlockScaledBackend


def acquire_shared_scratch_group(
    owner: MegaKernelBackend,
    bootstrap: BootstrapConfig,
    prepare_plans: Callable[[], tuple[tuple[MegaKernelBackend, FleetParams], ...]],
) -> tuple[BlockScaledSymmBuffer, ...]:
    comm.ensure_not_capturing("MegaMoE shared scratch preparation")
    owner._ensure_ep_bootstrap(bootstrap)
    world_size = owner.ep_world_size
    group = owner.ep_comm_group if world_size > 1 else None

    def prepare():
        plans = prepare_plans()
        if _resolve_local_device(bootstrap) != torch.cuda.current_device():
            raise MoEEpConfigError("scratch sharing requires the current device")
        configs = []
        signatures = []
        bindings = []
        for kernel, fleet in plans:
            if not isinstance(kernel, _StandardBlockScaledBackend):
                raise MoEEpConfigError(
                    "scratch sharing requires unified Blackwell CuTeDSL"
                )
            kernel._validate_init_local(bootstrap, fleet)
            config = kernel._resolve_workspace_config(fleet)
            key = kernel._workspace_pool_key(fleet, config=config)
            if key is None:
                raise MoEEpConfigError("select fixed knobs before sharing scratch")
            if (
                kernel._finalize_mode(fleet) is not FinalizeMode.DEFAULT
                or config.reduce_topk_in_kernel
            ):
                raise MoEEpConfigError(
                    "Blackwell scratch sharing requires default separate finalization"
                )
            configs.append(config)
            signatures.append(kernel._workspace_proposal(fleet, config=config))
            bindings.append(key)
        # The fixed workspace keys include the identities of bound scalar tensors.
        key = ("sm100_shared_scratch", bootstrap.auto_bootstrap, tuple(bindings))
        return key, plans, tuple(configs), tuple(signatures)

    key, plans, configs, signatures = comm.prepare_local(
        prepare, world_size, group, phase="shared scratch plan validation"
    )

    def allocate():
        prepared = Sm100BlockScaledSymmBuffer._prepare_shared_scratch_group(
            configs, group
        )
        workspaces = []
        try:
            for (kernel, _), config, local in zip(
                plans, configs, prepared, strict=True
            ):
                assert isinstance(kernel, _StandardBlockScaledBackend)
                workspace: BlockScaledSymmBuffer
                if config.kernel_variant == "genphase":
                    assert isinstance(config, Sm100GenphaseMoeConfig)
                    workspace = Sm100GenphaseSymmBuffer(
                        config, process_group=group, _prepared=local
                    )
                else:
                    workspace = Sm100BlockScaledSymmBuffer(
                        config, process_group=group, _prepared=local
                    )
                workspaces.append(workspace)
                kernel._prepare_workspace_outputs(workspace, group)
        except Exception:
            for workspace in reversed(workspaces):
                workspace.destroy()
            raise
        return tuple(workspaces)

    return acquire_workspace_group(
        key,
        allocate,
        signature=(signatures, bootstrap.auto_bootstrap),
        world_size=world_size,
        process_group=group,
    )
