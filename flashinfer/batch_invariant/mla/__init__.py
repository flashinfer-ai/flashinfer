# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The sparse MLA classes ``mla.sparse.<dtype>.d<576|512>`` behind ``batch_invariant=True`` on SM100 / SM103 / SM107:
the constants and fingerprint (:mod:`.spec`), cuDNN plan and launch (:mod:`.engine`), stable MLA delegate
(:mod:`.api`) and recorded cases and digests (:mod:`.cases`)."""

from .engine import SparseMLAPlan, clear_plans, plan

__all__ = ["SparseMLAPlan", "clear_plans", "plan"]
