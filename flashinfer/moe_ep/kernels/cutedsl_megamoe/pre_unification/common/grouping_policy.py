# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Constants for the optional load-aware scheduler grouping.

``MoEFusedFc12SchedulerParams(adaptive_grouping=True)`` makes one GPU-side
decision from the actual expert counts: balanced, moderately loaded ranks put
every expert into one group (``WHOLE_GROUP_HINT``); skewed or heavy ranks keep
the static ``group_hint``. The mode is its own parameter, so every
``group_hint`` value keeps its static meaning.
"""
WHOLE_GROUP_HINT = 1 << 20
BALANCED_GROUP_MAX_MEAN = 1280
