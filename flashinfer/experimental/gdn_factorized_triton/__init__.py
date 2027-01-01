# SPDX-License-Identifier: Apache-2.0
"""Explicit single-sequence GDN backend. No kernel imports on the native path."""

import math

import torch

_INDEX = (torch.int32, torch.int64)


def _eligible(
    q,
    k,
    v,
    g,
    beta,
    seq,
    pool,
    dest,
    read,
    write,
    out,
    checks,
    starts,
    slots,
    *,
    capability,
    scale,
    every,
    prefix_lens,
    normalize,
    use_cp,
    linear,
):
    if (
        capability not in ((8, 9), (12, 0))
        or use_cp is not False
        or normalize
        or not linear
        or prefix_lens is not None
        or q.ndim != 3
        or pool is None
        or dest is not pool
        or scale not in (128**-0.5, 1 / math.sqrt(128))
    ):
        return False
    n, hk, d = q.shape
    hv = 2 * hk
    if hk not in (8, 16) or d != 128 or not 2048 <= n <= 16384:
        return False

    def dense(x, shape, types):
        return (
            x is not None
            and x.device == q.device
            and x.shape == shape
            and x.dtype in types
            and x.is_contiguous()
        )

    def state(x):
        # Pool rows may be padded, but each [Hv, V, K] row must be dense.
        return (
            x is not None
            and x.ndim == 4
            and x.shape[0] > 0
            and x.shape[1:] == (hv, 128, 128)
            and x.device == q.device
            and x.dtype == torch.bfloat16
            and x.stride()[1:] == (16384, 128, 1)
            and x.stride(0) >= hv * 16384
        )

    if not (
        state(pool)
        and dense(seq, (2,), _INDEX)
        and dense(read, (1,), _INDEX)
        and dense(write, (1,), _INDEX)
        and all(dense(x, (n, hk, d), (torch.bfloat16,)) for x in (q, k))
        and all(dense(x, (n, hv, d), (torch.bfloat16,)) for x in (v, out))
        and all(dense(x, (n, hv), (torch.float32,)) for x in (g, beta))
    ):
        return False
    if every == 0:
        return checks is None and starts is None and slots is None
    return (
        capability == (12, 0)
        and 64 <= every <= n
        and every % 64 == 0
        and state(checks)
        and starts is not None
        and starts.numel() in (1, 2)
        and dense(starts, (starts.numel(),), _INDEX)
        and slots is not None
        and slots.numel() >= n // every
        and dense(slots, (slots.numel(),), _INDEX)
    )


def try_prefill(
    q,
    k,
    v,
    g,
    beta,
    seq,
    pool,
    dest,
    read,
    write,
    out,
    checks,
    starts,
    slots,
    *,
    capability,
    scale,
    every,
    prefix_lens,
    normalize,
    use_cp,
    linear,
):
    """Return False only before launching or modifying any caller-owned buffers."""
    if not q.is_cuda or torch.version.hip or not _eligible(**locals()):
        return False
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            from .kernel import consume, produce
        except ModuleNotFoundError as exc:
            if exc.name == "triton":
                return False
            raise
        n, hk, _ = q.shape
        chunks = (n + 31) // 32
        rows = chunks * 32 * 2 * hk
        # PyTorch's allocator owns these per-call, current-stream buffers.
        # No global cache, locks or outstanding references after launch.
        # Each (chunk, head) packs two 32x32 BF16 tiles = 64 elements per row.
        work = torch.empty(rows * 64, dtype=torch.bfloat16, device=q.device)
        logs = torch.empty(rows, dtype=torch.float32, device=q.device)
        produce[(chunks, hk)](
            q, k, g, beta, seq, n, work, logs, hk, num_warps=4, num_stages=1
        )
        consume[(2 * hk, 4)](
            q,
            k,
            v,
            pool,
            seq,
            pool.stride(0),
            pool.size(0),
            read,
            write,
            out,
            checks,
            slots,
            starts,
            slots.numel() if every else 0,
            checks.stride(0) if every else 0,
            checks.size(0) if every else 0,
            work,
            logs,
            n,
            hk,
            every,
            32,
            num_warps=4,
            num_stages=2,
        )
    return True
