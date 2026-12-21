"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Cake kernels for SDSA core attention over an NVFP4 KV cache
(:func:`flashinfer.sdsa.core_attention_nvfp4`) or an FP8 KV cache on SM90
(:func:`flashinfer.sdsa.core_attention_fp8`).

They serve the geometry of nemotron-shortcut: an FP8 E4M3 query of 32 heads,
head dimension 256, one NVFP4 KV head in 64-token pages, Top-K 2048 keys per
query row, BF16 output. Each target has the kernels tuned on one GPU:

* ``sm90`` (compute capability 9.0, tuned on H100): ``small`` (CUDA), ``large``
  and ``prefill`` for NVFP4, plus ``small_fp8`` and ``prefill_fp8`` for FP8;
* ``sm100`` (compute capability 10.0, tuned on GB200): ``mtp0``, ``small`` and
  ``large``;
* ``sm103`` (compute capability 10.3, tuned on GB300): ``mtp0``, ``large`` and
  ``prefill``;
* ``sm107`` (compute capability 10.7, VR200): the sm103 kernels built for sm_107a. Every
  decode call runs ``mtp0`` (this differs from the sm103 decode routing); prefill chunks
  take the sm103 route, ``prefill``.

The SM90 kernels take 1 to 32 query heads. The SM100 and SM103 kernels
take exactly 32 heads.

A call's choice is a function of its rows per request and requests
(:func:`select_kernel`, tables in :data:`ROUTING`): a kernel, or trtllm-gen
for GB200 prefill chunks. Hopper and GB300 prefill chunks run on ``prefill``.
The sm100, sm103 and sm107 kernels need the CUDA 13.4 assembler; without it, and when a
module fails to build, :func:`module` returns ``None`` and the caller runs
trtllm-gen instead (which Hopper does not have).
"""

import functools
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .utils import get_compute_capability

logger = logging.getLogger(__name__)

# The sm100 and sm103 kernels dequantize NVFP4 with
# mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4, which older assemblers reject.
REQUIRED_CUDA_TOOLKIT = {"sm100": "13.4", "sm103": "13.4", "sm107": "13.4"}

MTP0 = "mtp0"
SMALL = "small"
LARGE = "large"
PREFILL = "prefill"
# The sm90 kernels over an FP8 E4M3 KV cache (flashinfer.sdsa.core_attention_fp8).
SMALL_FP8 = "small_fp8"
PREFILL_FP8 = "prefill_fp8"
KERNEL_IDS = {MTP0: 0, SMALL: 1, LARGE: 2, PREFILL: 3, SMALL_FP8: 4, PREFILL_FP8: 5}
# A routing choice that is not a Cake kernel: the call runs on trtllm-gen.
TRTLLM_GEN = "trtllm-gen"

# Query rows of up to this many per request are decode rows (1 + MTP drafts);
# more are a prefill chunk.
MAX_DECODE_ROWS = 8

# Tiers over one count (query rows of a call, or rows per request): (from,
# choice) pairs in increasing order, the first from 1. A count takes the choice
# of the last tier it reaches.
Tiers = Tuple[Tuple[int, str], ...]


def _tier(tiers: Tiers, count: int) -> str:
    return [choice for start, choice in tiers if count >= start][-1]


@dataclass(frozen=True)
class Routing:
    """The choices of one target: a Cake kernel, or :data:`TRTLLM_GEN`."""

    # Decode: rows per request -> tiers over the call's query rows (rows per
    # request x requests). A call takes the tiers of the smallest listed row
    # count at or above its rows per request.
    decode: Dict[int, Tiers]
    # Prefill chunks (more than MAX_DECODE_ROWS rows per request): tiers over
    # rows per request.
    chunk: Tiers


# Measured by timing every choice on every 32-head shape (the target's kernels
# and trtllm-gen): decode at 1-256 requests of 1, 2, 4
# or 8 rows after 8K or 128K tokens, prefill chunks of 16-16K rows after 0, 32K
# or 128K cached tokens, key overlap between a request's rows of 0, 0.5 and 1;
# then finer steps around each change of choice. Prefill chunks take one choice
# per target, set for long chunks, where prefill time is spent. The overlap and the cached
# length are unknown at dispatch, so each tier takes the choice whose slowdown
# against the fastest is smallest in the worst case over them.
#
# The decode choice follows the call's query rows rather than its requests:
# each kernel sizes its grid (key splits, cluster size, rows per CTA) from them,
# so the fastest kernel changes where a grid stops filling the GPU's SMs in
# whole waves. On GB200 that alternates mtp0 and small up to 160 rows; large
# (4 rows per CTA) fills one wave up to 592 rows.
ROUTING: Dict[str, Routing] = {
    # On H100 the decode choice alternates where each kernel's grid stops
    # filling the 132 SMs in whole waves. large wins up to 8 query rows (a
    # thread block cluster per row), from 34 rows (2-CTA clusters, then row
    # pairs from 256 rows); small wins between, as its key splits fill the SMs.
    # Measured on H100 SXM.
    "sm90": Routing(
        decode={
            1: ((1, LARGE), (17, SMALL), (36, LARGE)),
            2: ((1, LARGE), (10, SMALL), (34, LARGE), (144, SMALL), (256, LARGE)),
            4: (
                (1, LARGE),
                (8, SMALL),
                (36, LARGE),
                (136, SMALL),
                (256, LARGE),
                (272, SMALL),
                (544, LARGE),
                (800, SMALL),
            ),
            8: ((1, LARGE), (16, SMALL), (40, LARGE)),
        },
        # Prefill chunks run on the prefill kernel.
        chunk=((1, PREFILL),),
    ),
    "sm100": Routing(
        decode={
            8: (
                (1, MTP0),
                (16, SMALL),
                (17, MTP0),
                (32, SMALL),
                (38, MTP0),
                (65, SMALL),
                (160, LARGE),
            ),
        },
        # Prefill chunks run on trtllm-gen.
        chunk=((1, TRTLLM_GEN),),
    ),
    "sm103": Routing(
        decode={
            2: ((1, MTP0),),
            8: ((1, MTP0), (80, LARGE)),
        },
        # Prefill chunks run on the prefill kernel.
        chunk=((1, PREFILL),),
    ),
}
# VR200 (212 SMs, no hardware NVFP4 dequantize instruction): measured at 8K and 128K tokens,
# 1-220 requests of 1-8 rows. mtp0 wins nearly every cell. large is about 10% faster only at 8K
# tokens (4 rows with 160-208 requests, 8 rows with 80-104 and 192-208 requests); at 128K it is
# 1.5-2x slower from 64 requests on (e.g. 269 vs 133 us at 220 requests of 4 rows). So every
# decode call takes mtp0, unlike sm103 (e.g. 3 rows x 27 requests: sm103 picks large);
# prefill chunks take prefill, the same route as sm103.
ROUTING["sm107"] = Routing(decode={8: ((1, MTP0),)}, chunk=((1, PREFILL),))


# The sm90 large kernel forms gather offsets in 32 bits: caches of more pages run
# on small.
SM90_LARGE_MAX_PAGES = 3728270


def select_kernel(
    target: str, rows_per_request: int, batch_size: int, pages: int = 0
) -> str:
    """The choice for a 32-head call with ``batch_size`` requests of
    ``rows_per_request`` query rows each over a cache of ``pages`` pages on
    ``target`` (``"sm90"``, ``"sm100"``, ``"sm103"`` or ``"sm107"``): a kernel, or
    :data:`TRTLLM_GEN` for a call that runs on trtllm-gen."""
    if rows_per_request < 1 or batch_size < 1:
        raise ValueError(
            f"a call needs rows and requests, got {rows_per_request} rows per request "
            f"and {batch_size} requests"
        )
    routing = ROUTING[target]
    if rows_per_request > MAX_DECODE_ROWS:
        return _tier(routing.chunk, rows_per_request)
    rows = min(r for r in routing.decode if r >= rows_per_request)
    kernel = _tier(routing.decode[rows], rows_per_request * batch_size)
    if target == "sm90" and kernel == LARGE and pages > SM90_LARGE_MAX_PAGES:
        return SMALL
    return kernel


def select_fp8_kernel(rows_per_request: int) -> str:
    """The sm90 kernel of a call over an FP8 KV cache: decode rows (up to
    :data:`MAX_DECODE_ROWS` per request) on ``small_fp8``, prefill chunks on
    ``prefill_fp8``."""
    if rows_per_request < 1:
        raise ValueError(f"a call needs rows, got {rows_per_request} rows per request")
    return SMALL_FP8 if rows_per_request <= MAX_DECODE_ROWS else PREFILL_FP8


def target_of(device: torch.device) -> Optional[str]:
    """The kernels' target for a device, or ``None`` when no kernels serve it."""
    if device.type != "cuda":
        return None
    return {(9, 0): "sm90", (10, 0): "sm100", (10, 3): "sm103", (10, 7): "sm107"}.get(
        get_compute_capability(device)
    )


@functools.cache
def module(target: str):
    """The kernel module of a target, or ``None`` when it cannot be built."""
    from .jit.cake_sdsa_nvfp4 import load_cake_sdsa_nvfp4_module
    from .jit.cpp_ext import get_cuda_version, is_cuda_version_at_least

    required = REQUIRED_CUDA_TOOLKIT.get(target)
    if required is not None and not is_cuda_version_at_least(required):
        logger.warning(
            "The Cake SDSA NVFP4 kernels for %s need CUDA %s or newer, found %s: "
            "core_attention_nvfp4 runs every call on trtllm-gen.",
            target,
            required,
            get_cuda_version(),
        )
        return None
    try:
        return load_cake_sdsa_nvfp4_module(target)
    except (RuntimeError, OSError) as error:  # a failed JIT build
        logger.error(
            "The Cake SDSA kernels for %s failed to build: %s",
            target,
            error,
        )
        return None


def _check_aligned(query, kv_cache, workspace, out) -> None:
    if any(t.data_ptr() % 32 for t in (query, kv_cache, workspace, out)):
        raise ValueError(
            "query, kv_cache, workspace and out must start at 32-byte aligned addresses"
        )


def run(
    target: str,
    kernel: str,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    workspace: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor,
) -> None:
    """Launch one kernel on the current stream. ``query`` and ``out`` have 32
    heads (1 to 32 for the sm90 kernels); ``kv_cache`` is NVFP4, or FP8 for the
    ``*_fp8`` kernels; ``workspace`` holds at
    least the kernel's ``workspace_bytes`` (sm103 and sm90 ``prefill`` use more
    of it when it is larger). ``query``, ``kv_cache``, ``workspace`` and ``out`` start
    at 32-byte aligned addresses (the kernels' widest vector accesses).
    On sm90, the wrapper copies contiguous ``positions`` with an unaligned
    address to a buffer aligned to 16 bytes."""
    _check_aligned(query, kv_cache, workspace, out)
    if target == "sm90" and positions.data_ptr() % 16 and positions.is_contiguous():
        positions = positions.clone()
    module(target).run(
        KERNEL_IDS[kernel],
        query,
        kv_cache,
        positions,
        block_table,
        workspace,
        float(bmm1_scale),
        float(bmm2_scale),
        out,
    )


def run_lse(
    target: str,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    workspace: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor,
    lse: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
) -> None:
    """``mtp0`` (sm103 and sm107) with the base-2 LSE of every (row, head) written to ``lse``
    (float32 ``[rows, 32]``; ``-inf`` for a row without keys, whose output is zero), the
    quantity decode context parallelism combines ranks with. ``lengths`` (int32 ``[rows]``,
    optional) is each row's count of valid keys (they come first in ``positions``).
    Splitting only the valid tiles can change the local maxima used to round
    probabilities to FP8 and the partial outputs rounded to BF16."""
    _check_aligned(query, kv_cache, workspace, out)
    empty = torch.empty(0, dtype=torch.int32, device=query.device)
    module(target).run_lse(
        query,
        kv_cache,
        positions,
        block_table,
        workspace,
        float(bmm1_scale),
        float(bmm2_scale),
        out,
        lse,
        empty if lengths is None else lengths,
    )


def run_prefill_lse(
    target: str,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    workspace: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> bool:
    """sm103 and sm107 ``prefill`` with the base-2 LSE of every (row, head) written to ``lse``
    (float32 ``[rows, 32]``; ``-inf`` for a row without keys, whose output is zero).
    Returns ``False`` without running when the block table is wider than the workspace's
    key capacity (the caller runs another route)."""
    _check_aligned(query, kv_cache, workspace, out)
    return module(target).run_prefill_lse(
        query,
        kv_cache,
        positions,
        block_table,
        workspace,
        float(bmm1_scale),
        float(bmm2_scale),
        out,
        lse,
    )
