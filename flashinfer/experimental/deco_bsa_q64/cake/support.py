# SPDX-License-Identifier: Apache-2.0
"""Input limits of the Cake Q64 kernels and the choice between Cake and CuTe DSL."""

import torch

ATTENTION_SMEM_BYTES = 37504
MAX_MHA_CAPACITY = 908
MAX_GQA_CAPACITY = 400
MAX_GQA_KV_TILES = 1 << 15


def mha_unsupported_reason(q, indices, counts, valid_tokens, sinks, sorted_unique):
    """Return why Cake MHA cannot run these inputs, or None when it can."""
    batch, seq, heads, _ = q.shape
    tiles = seq // 64
    valid = seq if valid_tokens is None else valid_tokens
    if (
        batch != 1
        or seq < 128
        or seq % 128
        or not 0 < valid <= seq
        or seq - valid >= 128
    ):
        return "Cake requires one document and fewer than 128 padding tokens"
    if not sorted_unique or indices.ndim != 4:
        return "Cake requires 4-D indices with strictly increasing active prefixes"
    capacity = indices.shape[-1]
    if not 1 <= capacity <= min(MAX_MHA_CAPACITY, tiles):
        return f"Cake supports at most {MAX_MHA_CAPACITY} selected KV blocks per query tile"
    grid = (batch, heads, tiles)
    if indices.shape[:3] != grid or counts.shape != grid:
        return "invalid Cake block-sparse metadata shapes"
    if any(
        x.device != q.device or x.dtype != torch.int32 or not x.is_contiguous()
        for x in (indices, counts)
    ):
        return "indices and counts must be contiguous int32 on the input device"
    if (
        sinks is None
        or sinks.shape != (heads,)
        or sinks.device != q.device
        or sinks.dtype != torch.bfloat16
        or not sinks.is_contiguous()
    ):
        return "Cake requires a contiguous BF16 sink logit for each head"
    limit = torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin
    if limit < ATTENTION_SMEM_BYTES:
        return (
            f"Cake attention requires {ATTENTION_SMEM_BYTES} bytes of per-block "
            f"shared memory but the device limit is {limit} bytes"
        )
    return None


def gqa_unsupported_reason(kv_tokens, capacity):
    """Return why Cake GQA cannot run this shape, or None when it can."""
    kv_tiles = (kv_tokens + 127) // 128 * 2
    if capacity > MAX_GQA_CAPACITY or kv_tiles > MAX_GQA_KV_TILES:
        return (
            f"Cake GQA requires capacity <= {MAX_GQA_CAPACITY} and at most "
            f"{MAX_GQA_KV_TILES} padded KV tiles"
        )
    return None


def use_cake(backend, unsupported_reason, *args):
    """Resolve backend. "auto" falls back to CuTe DSL, "cake" raises if unsupported."""
    if backend == "cute_dsl":
        return False
    reason = unsupported_reason(*args)
    if reason is not None and backend == "cake":
        raise ValueError(reason)
    return reason is None
