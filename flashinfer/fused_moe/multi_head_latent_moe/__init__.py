# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Multi-head latent MoE with per-head routing and local expert computation on
SM90, SM100 and SM120.
"""

from ._layer import (
    MultiHeadLatentMoELayer as MultiHeadLatentMoELayer,
    MultiHeadLatentMoELayerWeights as MultiHeadLatentMoELayerWeights,
    compute_modality_runs as compute_modality_runs,
)
from .api import MultiHeadLatentMoEWeights as MultiHeadLatentMoEWeights
from .api import multi_head_latent_moe as multi_head_latent_moe
from .api import prepare_weights as prepare_multi_head_latent_moe_weights


def release_localized_scratch(device=None) -> int:
    """Release cached SM100 locality-domain scratch buffers on ``device`` (or all devices)."""
    from ._sm100_locality import release_localized_scratch as _release

    return _release(device)


__all__ = [
    "MultiHeadLatentMoELayer",
    "MultiHeadLatentMoELayerWeights",
    "MultiHeadLatentMoEWeights",
    "compute_modality_runs",
    "multi_head_latent_moe",
    "prepare_multi_head_latent_moe_weights",
    "release_localized_scratch",
]
