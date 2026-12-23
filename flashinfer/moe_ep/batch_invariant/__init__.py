# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Device-free arithmetic models for the MegaMoE specifications and Lean proofs.

These models preserve historical fingerprints. The runtime uses cuDNN MoeEp
and reports its own fingerprint via MoEEpMegaLayer.batch_invariant_fingerprint.
"""

from .spec import (
    ALLOWED_PLANS,
    OrderedTermAlgebra,
    component_terms,
    fc1_activation,
    fc1_activation_accumulator,
    spec_fingerprint,
)

__all__ = [
    "ALLOWED_PLANS",
    "OrderedTermAlgebra",
    "component_terms",
    "fc1_activation",
    "fc1_activation_accumulator",
    "spec_fingerprint",
]
