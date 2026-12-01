# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Multi-Head Latent MoE (MAGI-2): each token's latent is split into heads, every head has its own fp32 sigmoid router and
expert pool (one head is a plain latent MoE). CuTe DSL kernels: router, routing plan, fused expert MLP (SM120), combine."""
