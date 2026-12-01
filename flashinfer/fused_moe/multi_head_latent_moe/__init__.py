# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Multi-Head Latent MoE (MAGI-2): each token's latent is split into heads, every head has its own fp32 sigmoid router and
expert pool (one head is a plain latent MoE). CuTe DSL kernels: router, routing plan, fused expert MLP (SM100,
SM120), combine."""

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
