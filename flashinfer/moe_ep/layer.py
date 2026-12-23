"""MoEEpLayer — factory for split (dispatch/combine) and mega (fused) EP paths."""

from __future__ import annotations

import warnings
from typing import Sequence, Union

from .algo_knobs import AlgoKnob
from .config import BootstrapConfig, FleetParams
from .core.kernel.registry import is_mega_kernel_config, is_split_kernel_config
from .modes.config import AutoConfig, MegaConfig, SplitConfig
from .modes.auto_layer import MoEEpAutoLayer
from .modes.mega_layer import MoEEpMegaLayer, MoEEpMegaWorkspace
from .modes.nosync_layer import (
    MoEEpNosyncLayer,
    NosyncOptions,
    _validate_nosync_backend,
)
from .modes.split_layer import MoEEpSplitLayer
from .weights import MoEWeightPack

__all__ = [
    "MoEEpLayer",
    "MoEEpMegaLayer",
    "MoEEpMegaWorkspace",
    "MoEEpNosyncLayer",
    "MoEEpSplitLayer",
    "MoEEpAutoLayer",
    "NosyncOptions",
]


def MoEEpLayer(
    bootstrap: BootstrapConfig,
    fleet_params: FleetParams,
    weights: MoEWeightPack,
    fleet_knobs: Sequence[AlgoKnob] = (),
    backend: Union[str, SplitConfig, MegaConfig, AutoConfig, object] = "nccl_ep",
    nosync: NosyncOptions | None = None,
) -> Union[MoEEpSplitLayer, MoEEpMegaLayer, MoEEpAutoLayer, MoEEpNosyncLayer]:
    """Construct the appropriate EP layer for ``backend``.

    - ``SplitConfig`` or a comm string/config → :class:`MoEEpSplitLayer`
    - ``MegaConfig`` → :class:`MoEEpMegaLayer`
    - ``AutoConfig`` → :class:`MoEEpAutoLayer`

    ``weights`` is the canonical :class:`~flashinfer.moe_ep.weights.MoEWeightPack`
    holding this rank's expert weights; it is validated and (depending on the
    kernel) preprocessed at construction. The layer does not retain the pack
    afterwards — the kernel's transformed/retained tensors own the memory, so
    callers can drop their reference to reclaim the source copy.

    ``nosync`` (optional, SM120 MXFP4): also build the nosync kernel and run every call of at
    most ``nosync.max_tokens_per_rank`` tokens per rank that averages at most
    ``nosync.max_tokens_per_expert`` tokens per expert on it, every other call on the layer
    ``backend`` configures (:class:`MoEEpNosyncLayer`). ``backend`` is configured as without
    the option. Batch-invariant backends cannot use this option.
    """
    if nosync is not None:
        # Reject incompatible combinations before allocating the base layer.
        _validate_nosync_backend(backend)
        base = MoEEpLayer(bootstrap, fleet_params, weights, fleet_knobs, backend)
        return MoEEpNosyncLayer(base, bootstrap, fleet_params, weights, backend, nosync)
    if isinstance(backend, AutoConfig):
        return MoEEpAutoLayer(bootstrap, fleet_params, weights, backend, fleet_knobs)

    if isinstance(backend, MegaConfig):
        if fleet_knobs:
            warnings.warn(
                "fleet_knobs are ignored for MegaConfig; the mega path does not "
                "use EP transport backends",
                UserWarning,
                stacklevel=2,
            )
        return MoEEpMegaLayer(bootstrap, fleet_params, weights, backend)

    if is_mega_kernel_config(backend):
        raise TypeError(
            f"Wrap {type(backend).__name__} in MegaConfig(megakernel=...); "
            "raw megakernel configs cannot be passed as backend=."
        )

    if is_split_kernel_config(backend):
        raise TypeError(
            f"Pass split inner kernels via SplitConfig(kernel={type(backend).__name__}(...)); "
            f"got raw {type(backend).__name__} as backend=."
        )

    return MoEEpSplitLayer(
        bootstrap, fleet_params, weights, fleet_knobs, backend=backend
    )
