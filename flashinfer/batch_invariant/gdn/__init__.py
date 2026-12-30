# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer's batch-invariant GDN class and training checkpoint layout.

cuDNN Frontend owns the prefill, step kernels and per-pool state. Keep imports
light so the CPU layout helpers work without initializing cuDNN.
"""

from .train import training_state_rows, training_state_slots

__all__ = ["training_state_rows", "training_state_slots"]
