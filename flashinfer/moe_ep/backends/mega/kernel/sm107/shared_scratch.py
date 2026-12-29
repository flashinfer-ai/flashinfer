"""Rank-local scratch reuse for fixed Rubin MegaMoE plans."""

import dataclasses
import json
from collections.abc import Callable

import torch

from .....config import BootstrapConfig, FleetParams
from .....core.kernel.base import MegaKernelBackend
from .....core.kernel.workspace_pool import acquire_workspace_group
from .....core.runtime.bootstrap import _resolve_local_device
from .....core.validation.common import MoEEpConfigError
from .....shims.sm107.cutedsl_megamoe import comm
from .....shims.sm107.cutedsl_megamoe.block_scaled import Sm107BlockScaledSymmBuffer
from .mxfp8_mxfp8_bf16_cutedsl.backend import Sm107Mxfp8BlockScaledMegaKernelBackend
from .nvfp4_nvfp4_bf16_cutedsl.backend import Sm107Nvfp4BlockScaledMegaKernelBackend


def acquire_shared_scratch_group(
    owner: MegaKernelBackend,
    bootstrap: BootstrapConfig,
    prepare_plans: Callable[[], tuple[tuple[MegaKernelBackend, FleetParams], ...]],
) -> tuple[Sm107BlockScaledSymmBuffer, ...]:
    supported = (
        Sm107Mxfp8BlockScaledMegaKernelBackend,
        Sm107Nvfp4BlockScaledMegaKernelBackend,
    )
    comm.ensure_not_capturing("MegaMoE shared scratch preparation")
    owner._ensure_ep_bootstrap(bootstrap)
    world_size = owner.ep_world_size
    group = owner.ep_comm_group if world_size > 1 else None

    def prepare():
        plans = prepare_plans()
        if any(not isinstance(kernel, supported) for kernel, _ in plans):
            raise MoEEpConfigError("scratch sharing requires fixed Rubin CuTeDSL plans")
        device = torch.cuda.current_device()
        if _resolve_local_device(bootstrap) != device:
            raise MoEEpConfigError("scratch sharing requires the current device")
        for kernel, fleet in plans:
            kernel.validate_init(bootstrap, fleet)
        configs = tuple(kernel._resolved_config(fleet) for kernel, fleet in plans)
        # Reuse the same allocation for equivalent resolved plans even if the
        # layers reached them through different local knob settings.
        signatures = []
        for config in configs:
            fields = dataclasses.asdict(config)
            del fields["rank"]
            signatures.append(json.dumps(fields, sort_keys=True))
        signature = tuple(signatures)
        key = (
            "sm107_shared_scratch",
            device,
            owner.ep_rank,
            id(group),
            bootstrap.auto_bootstrap,
            signature,
        )
        return key, configs, signature

    key, configs, signature = comm.prepare_local(
        prepare, world_size, group, phase="shared scratch plan validation"
    )

    def allocate():
        return Sm107BlockScaledSymmBuffer._allocate_shared_scratch_group(configs, group)

    return acquire_workspace_group(
        key,
        allocate,
        signature=(signature, bootstrap.auto_bootstrap),
        world_size=world_size,
        process_group=group,
    )
