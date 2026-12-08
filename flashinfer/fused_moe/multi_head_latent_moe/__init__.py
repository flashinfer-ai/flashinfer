# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Multi-head latent MoE with per-head routing and local expert computation on
SM90, SM100 and SM120, and optional single-node head expert parallelism.
"""

from .api import MultiHeadLatentMoEWeights as MultiHeadLatentMoEWeights
from .api import multi_head_latent_moe as multi_head_latent_moe
from .api import prepare_weights as prepare_multi_head_latent_moe_weights

from .ep import MultiHeadLatentMoEEP as MultiHeadLatentMoEEP

__all__ = [
    "MultiHeadLatentMoEEP",
    "MultiHeadLatentMoEWeights",
    "multi_head_latent_moe",
    "prepare_multi_head_latent_moe_weights",
]
