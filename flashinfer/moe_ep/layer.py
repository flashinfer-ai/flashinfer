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
from .modes.nosync_layer import MoEEpNosyncLayer, NosyncOptions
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
    """Create an expert-parallel layer for the selected ``backend``.

    Pass a :class:`SplitConfig`, :class:`MegaConfig`, or :class:`AutoConfig`
    as ``backend``. A communication backend name or configuration also
    selects :class:`MoEEpSplitLayer`.

    :class:`BootstrapConfig` identifies the EP group. :class:`FleetParams`
    describes the layer dimensions and token capacity. The layer validates
    this rank's :class:`MoEWeightPack` and preprocesses the weights as needed.
    The caller can release the pack after construction.

    For SM120 MXFP4, the optional ``nosync`` argument wraps the selected
    layer in ``MoEEpNosyncLayer``. It runs the nosync kernel when both the
    per-rank token count and the average tokens per expert are within
    ``nosync.max_tokens_per_rank`` and ``nosync.max_tokens_per_expert``,
    respectively. Other batches use the selected layer.
    """
    if nosync is not None:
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
