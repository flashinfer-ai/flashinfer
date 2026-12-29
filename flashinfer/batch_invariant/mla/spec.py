# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The sparse MLA classes ``mla.sparse.<dtype>.d<576|512>``: constants, list contract and fingerprint.

cuDNN Frontend runs the two-CTA kernel with one 128-row query tile per query row and no KV split.
A query row's output depends only on its query, its ordered list of selected keys, the cache bytes at
those indices and the two scales.
The row is folded over its own list in whole 128-key tiles in list order; the two CTAs of its cluster each take 64 of
the tile's query rows, and no partial result is rounded and merged, which is what the planned-extent schedules of the
default path do. Prefill, chunked prefill, decode and multi-token (MTP) rows are placements of the same row term.
"""

from __future__ import annotations

import functools
import hashlib
from typing import List, Tuple

FAMILY = "mla.sparse"
#: SM100, SM103 and SM107 give one set of bits for the same inputs.
MLA_ARCHS = ((10, 0), (10, 3), (10, 7))
LATENT_DIM = 512
ROPE_DIM = 64
#: Query / key widths of the two layouts: 512 latent + 64 RoPE, and latent only.
HEAD_DIMS = (LATENT_DIM + ROPE_DIM, LATENT_DIM)
DTYPES = ("e4m3", "bf16")
MAX_HEADS = 128
#: Keys per online-softmax step: the running maximum is updated once per tile, tiles run in list order.
KEY_TILE = 128
#: Query rows of one work tile (the heads of one query row, padded); a tile never mixes query rows.
QUERY_TILE = 128
#: CTAs that serve one query row (one cluster).
CTAS_PER_ROW = 2
SPLIT_KV = 1


def dtype_name(dtype) -> str:
    """``torch.float8_e4m3fn`` / ``"e4m3"`` / ``"fp8"`` -> ``"e4m3"``; ``torch.bfloat16`` / ``"bf16"`` -> ``"bf16"``."""
    name = str(dtype).removeprefix("torch.")
    names = {"float8_e4m3fn": "e4m3", "e4m3": "e4m3", "fp8": "e4m3"}
    names.update({"bfloat16": "bf16", "bf16": "bf16"})
    if name not in names:
        raise ValueError(
            f"the {FAMILY} classes take Q / KV dtype torch.float8_e4m3fn or torch.bfloat16, not {dtype!r}"
        )
    return names[name]


def class_name(dtype, head_dim: int) -> str:
    """The class of a Q / KV dtype and a query width: ``mla.sparse.e4m3.d576`` (GLM-5.3 RoPE rows, FP8 cache),
    ``mla.sparse.e4m3.d512`` (NoPE rows), and the two ``bf16`` ones."""
    if head_dim not in HEAD_DIMS:
        raise ValueError(
            f"the {FAMILY} classes take head_dim 576 or 512, not {head_dim!r}"
        )
    return f"{FAMILY}.{dtype_name(dtype)}.d{int(head_dim)}"


def class_names() -> List[str]:
    return [class_name(d, h) for d in DTYPES for h in HEAD_DIMS]


def list_is_packed(indices, length: int) -> bool:
    """The list contract of one row: the first ``length`` entries are live (non-negative), ``-1`` only after them."""
    return all(int(i) >= 0 for i in list(indices)[:length])


def key_tiles(length: int) -> int:
    """Whole 128-key tiles the row's fold visits; a zero-length row visits none and returns zeros."""
    return -(-length // KEY_TILE)


def tile_bounds(length: int) -> List[Tuple[int, int]]:
    """``[start, stop)`` list positions of each tile in fold order; positions at or after ``length`` are masked."""
    return [(t * KEY_TILE, (t + 1) * KEY_TILE) for t in range(key_tiles(length))]


@functools.lru_cache(maxsize=None)
def spec_fingerprint(dtype, head_dim: int) -> str:
    """Identify the numerical class and the provider and compiler versions that implement it."""
    from .. import _dist_version

    name = class_name(dtype, head_dim)
    parts = [
        f"class={name}",
        f"latent={LATENT_DIM}",
        f"rope={int(head_dim) - LATENT_DIM}",
        f"key_tile={KEY_TILE}",
        f"query_tile={QUERY_TILE}",
        f"ctas_per_row={CTAS_PER_ROW}",
        "out=bf16",
        "lse=f32.ln",
        f"split_kv={SPLIT_KV}",
        f"cudnn.ops.sparse_mla_forward={_dist_version('nvidia-cudnn-frontend')}",
        f"cute_dsl={_dist_version('nvidia-cutlass-dsl')}",
    ]
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return f"{name.replace('.', '-')}-{digest}"
