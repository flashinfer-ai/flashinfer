# SPDX-License-Identifier: Apache-2.0
"""Split a page-one GQA decode across CTAs on H200."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, Ind, Pages, X, Z, scale, SPLITS: tl.constexpr):
    # Co-schedule all eight KV heads for a segment. One CTA reuses each
    # gathered K/V tile across four query heads.
    pid = tl.program_id(0)
    h = pid % 8
    b = pid // (8 * SPLITS)
    part = pid // 8 % SPLITS
    lo = tl.load(Ind + b) + part * 512
    end = tl.load(Ind + b + 1)
    if lo >= end:
        return
    hi = tl.minimum(end, lo + 512)
    d = tl.arange(0, 128)
    i = tl.arange(0, 16)
    head = (b * 8 + h) * 4 + i
    q = tl.load(Q + head[:, None] * 128 + d[None, :], i[:, None] < 4, 0.0)
    acc = tl.full([16, 128], 0.0, tl.float32)
    peak = tl.full([16], -float("inf"), tl.float32)
    mass = tl.full([16], 0.0, tl.float32)
    for start in range(lo, hi, 32):
        j = start + tl.arange(0, 32)
        # Pad with a valid page. An unused cache page can contain NaNs,
        # which survive multiplication by a zero attention weight.
        page = tl.load(Pages + tl.minimum(j, hi - 1))
        offsets = (page[:, None] * 8 + h) * 128 + d[None, :]
        k = tl.load(K + offsets)
        v = tl.load(V + offsets)
        score = tl.dot(q, tl.trans(k)) * scale
        score = tl.where(j[None, :] < hi, score, -float("inf"))
        nxt = tl.maximum(peak, tl.max(score, 1))
        p = tl.exp2(score - nxt[:, None])
        gain = tl.exp2(peak - nxt)
        mass = mass * gain + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * gain[:, None])
        peak = nxt
    pos = head * SPLITS + part
    tl.store(X + pos[:, None] * 128 + d[None, :], acc / mass[:, None], i[:, None] < 4)
    tl.store(Z + pos, peak + tl.log2(mass), i < 4)


@triton.jit
def _merge(Ind, X, Z, Y, L, SPLITS: tl.constexpr):
    # Empty splits returned without writing scratch. Mask them out of both
    # the normalizer and the value reduction, including on graph replay.
    row = tl.program_id(0)
    b = row // 32
    count = tl.cdiv(tl.load(Ind + b + 1) - tl.load(Ind + b), 512)
    d = tl.arange(0, 128)
    s = tl.arange(0, 8)
    pos = row * SPLITS + s
    z = tl.load(Z + pos, s < count, -float("inf"))
    x = tl.load(X + pos[:, None] * 128 + d[None, :], s[:, None] < count, 0.0)
    m = tl.max(z, 0)
    w = tl.exp2(z - m)
    norm = tl.sum(w, 0)
    tl.store(Y + row * 128 + d, tl.sum(x * w[:, None], 0) / norm)
    tl.store(L + row, m + tl.log2(norm))


def try_paged_gqa_decode(q, k, v, indptr, indices, workspace, out, lse, sm_scale):
    """Return False to let the existing FA2 plan handle other layouts."""
    splits = 7
    slots = 64 * 32 * splits
    if (
        q.shape != (64, 32, 128)
        or k.shape[1:] != (1, 8, 128)
        or k.shape != v.shape
        or k.numel() >= 2**31
        or out.shape != q.shape
        or lse.shape != (64, 32)
        or lse.dtype != torch.float32
        or not isinstance(sm_scale, float)
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, out))
        or any(
            t.device != q.device or not t.is_contiguous()
            for t in (k, v, q, out, lse, workspace, indptr, indices)
        )
        or workspace.dtype != torch.uint8
        or workspace.ndim != 1
        or workspace.storage_offset() % 4
        or workspace.numel() < slots * 129 * 4
    ):
        return False
    scratch = workspace[: slots * 129 * 4].view(torch.float32)
    x, z = scratch[: slots * 128], scratch[slots * 128 :]
    with torch.cuda.device(q.device):
        _partial[(64 * 8 * splits,)](
            q,
            k,
            v,
            indptr,
            indices,
            x,
            z,
            sm_scale * 1.4426950408889634,
            splits,
            num_warps=2,
            num_stages=3,
        )
        _merge[(64 * 32,)](indptr, x, z, out, lse, splits, num_warps=1)
    return True
