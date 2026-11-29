# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host-only encoding for an optional load-aware scheduler group hint.

The low bits retain the ordinary tile budget used for skewed loads. The
reserved tag requests one GPU-side decision from actual expert counts;
untagged hints keep their existing static meaning.
"""
BALANCED_GROUP_TAG = 1 << 29
WHOLE_GROUP_HINT = 1 << 20
BALANCED_GROUP_MAX_MEAN = 1280


def balanced_group_hint(fallback: int) -> int:
    if not 0 < fallback < BALANCED_GROUP_TAG:
        raise ValueError("fallback group hint is outside the encodable range")
    return BALANCED_GROUP_TAG | fallback


def decode_group_hint(hint: int):
    adaptive = BALANCED_GROUP_TAG < hint < 2 * BALANCED_GROUP_TAG
    return (hint - BALANCED_GROUP_TAG if adaptive else hint), adaptive
