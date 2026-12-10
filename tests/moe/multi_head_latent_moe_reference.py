# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Independent single-GPU/CPU reference for the MAGI-2 multi-head MoE (no import of the model package or of the kernels).

Semantics follow the published MAGI-2 preview reference: per MoE head, an fp32 sigmoid router whose bias steers selection
only, L1-normalised weights times ``route_scale``, clamped SwiGLU (alpha 1.702, limit 7, ``(up + 1)``), a down projection and a
weighted sum over the selected experts. Three numerics modes:

- ``oracle``: everything in float64, no intermediate rounding (the error yardstick).
- ``accurate``: bf16 operands, fp32 accumulation and fp32 activation math; the only intermediate rounding is the swiglu output
  (the FC2 operand); fp32 slot rows summed in fixed slot order; one final rounding to bf16.
- ``reference``: the bf16 torch pipeline of the model (gate/up/y rounded to bf16, bf16 ``index_add_`` over experts).

Top-k ties are resolved toward the lower expert index (stable sort), which is the contract the kernels implement.

Every function runs on the device of its inputs (CPU or CUDA; fp64 on the GPU keeps the oracle cheap for large tests). The plan
helpers (:func:`sorted_plan`, :func:`slot_rows_accurate`) are plain-torch definitions of the kernels' work layout.
"""

import contextlib

import torch

PREVIEW = dict(head_dim=256, intermediate=1280, experts=256, top_k=6, route_scale=4.9)


@contextlib.contextmanager
def full_fp32_matmul():
    """fp32 matmuls without TF32 (the ``accurate`` numerics on a GPU)."""
    prev_mm, prev_cudnn = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
            prev_mm,
            prev_cudnn,
        )


def swiglu7(
    gate: torch.Tensor, up: torch.Tensor, alpha: float = 1.702, limit: float = 7.0
) -> torch.Tensor:
    """Clamped SwiGLU in the dtype of the inputs (callers pass fp32 or fp64)."""
    g = gate.clamp(max=limit)
    u = up.clamp(min=-limit, max=limit)
    return g * torch.sigmoid(alpha * g) * (u + 1.0)


def route_keys(x, gate, bias, dtype=torch.float32):
    """Raw sigmoid scores and selection keys (score + bias), both [H, T, E] in ``dtype``."""
    with full_fp32_matmul():
        logits = torch.einsum(
            "htd,hed->hte", x.transpose(0, 1).to(dtype), gate.to(dtype)
        )
    scores = torch.sigmoid(logits)
    return scores, scores + bias.to(dtype)[:, None, :]


def route(x, gate, bias, top_k, route_scale, norm_eps=1e-12, dtype=torch.float32):
    """x [T,H,D] bf16, gate [H,E,D] fp32, bias [H,E] fp32 -> probs [H,T,K] (scaled), idx [H,T,K] int64 in selection order."""
    scores, selection = route_keys(x, gate, bias, dtype)
    idx = torch.sort(selection, dim=-1, descending=True, stable=True).indices[
        ..., :top_k
    ]
    probs = scores.gather(-1, idx)
    probs = probs / probs.abs().sum(-1, keepdim=True).clamp_min(norm_eps)
    return probs * route_scale, idx


def topk_margin(x, gate, bias, top_k, dtype=torch.float64):
    """Per (head, token) gap between the K-th and the (K+1)-th selection key [H, T] (inf when K == E): rows with a small gap are
    near-ties whose selection may legitimately differ between fp32 routers."""
    _, selection = route_keys(x, gate, bias, dtype)
    if top_k >= selection.shape[-1]:
        return torch.full(
            selection.shape[:2], float("inf"), dtype=dtype, device=selection.device
        )
    top = torch.topk(selection, top_k + 1, dim=-1).values
    return top[..., top_k - 1] - top[..., top_k]


def _slot_groups(idx, experts):
    """Flattened slots of idx [H, T, K] grouped by (head, expert): (counts list, t, h, k) sorted by group (stable), one host
    sync."""
    heads, tokens, top_k = idx.shape
    dev = idx.device
    h_of = (
        torch.arange(heads, device=dev)[:, None, None]
        .expand(heads, tokens, top_k)
        .reshape(-1)
    )
    t_of = (
        torch.arange(tokens, device=dev)[None, :, None]
        .expand(heads, tokens, top_k)
        .reshape(-1)
    )
    k_of = (
        torch.arange(top_k, device=dev)[None, None, :]
        .expand(heads, tokens, top_k)
        .reshape(-1)
    )
    g = h_of * experts + idx.reshape(-1).long()
    order = torch.argsort(g, stable=True)
    counts = torch.bincount(g, minlength=heads * experts).tolist()
    return counts, t_of[order], h_of[order], k_of[order]


def experts_forward(
    x, idx, probs, w_gate, w_up, w_down, numerics="accurate", alpha=1.702, limit=7.0
):
    """x [T,H,D] bf16; idx/probs [H,T,K]; w_gate/w_up [H*E,D,I]; w_down [H*E,I,D] -> out [T,H,D] bf16."""
    tokens, heads, dim = x.shape
    top_k = idx.shape[-1]
    experts = w_gate.shape[0] // heads
    if numerics == "reference":
        out = torch.zeros_like(x)
        for h in range(heads):
            for e in range(experts):
                t, k = (idx[h] == e).nonzero(as_tuple=True)
                if t.numel() == 0:
                    continue
                f = h * experts + e
                xin = x[t, h]
                hidden = swiglu7(
                    (xin @ w_gate[f]).float(), (xin @ w_up[f]).float(), alpha, limit
                ).to(x.dtype)
                y = hidden @ w_down[f] * probs[h, t, k, None].to(x.dtype)
                out[:, h].index_add_(0, t, y)
        return out
    acc = torch.float64 if numerics == "oracle" else torch.float32
    slots = torch.zeros(tokens, heads, top_k, dim, dtype=acc, device=x.device)
    if tokens == 0:
        return slots[:, :, 0].to(torch.bfloat16)
    counts, ts, hs, ks = _slot_groups(idx, experts)
    start = 0
    with full_fp32_matmul():
        for f, c in enumerate(counts):
            if c == 0:
                continue
            t, h, k = (
                ts[start : start + c],
                hs[start : start + c],
                ks[start : start + c],
            )
            start += c
            xin = x[t, h].to(acc)
            hidden = swiglu7(
                xin @ w_gate[f].to(acc), xin @ w_up[f].to(acc), alpha, limit
            )
            if numerics == "accurate":
                hidden = hidden.to(torch.bfloat16).to(acc)
            slots[t, h, k] = (hidden @ w_down[f].to(acc)) * probs[h, t, k, None].to(acc)
    out = slots[:, :, 0]
    for k in range(1, top_k):  # fixed slot order: the kernels' deterministic combine
        out = out + slots[:, :, k]
    return out.to(torch.bfloat16)


def forward(
    x,
    gate,
    bias,
    w_gate,
    w_up,
    w_down,
    *,
    top_k,
    route_scale,
    numerics="accurate",
    norm_eps=1e-12,
    alpha=1.702,
    limit=7.0,
):
    dtype = torch.float64 if numerics == "oracle" else torch.float32
    probs, idx = route(
        x, gate, bias, top_k, route_scale, norm_eps=norm_eps, dtype=dtype
    )
    return (
        experts_forward(
            x, idx, probs, w_gate, w_up, w_down, numerics, alpha=alpha, limit=limit
        ),
        idx,
        probs,
    )


def make_problem(
    heads, tokens, dim, inter, experts, seed=0, bias_scale=0.01, device="cpu"
):
    """Random problem with unit-scale pre-activations; ``bias_scale`` skews the expert load. Generated on the CPU (bitwise
    reproducible everywhere) and moved to ``device``; see :func:`make_problem_on` for large problems."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=g) * scale).to(dtype).to(device)

    x = randn(tokens, heads, dim, dtype=torch.bfloat16)
    gate = randn(heads, experts, dim, scale=dim**-0.5)
    bias = randn(heads, experts, scale=bias_scale)
    w_gate = randn(heads * experts, dim, inter, scale=dim**-0.5, dtype=torch.bfloat16)
    w_up = randn(heads * experts, dim, inter, scale=dim**-0.5, dtype=torch.bfloat16)
    w_down = randn(heads * experts, inter, dim, scale=inter**-0.5, dtype=torch.bfloat16)
    return x, gate, bias, w_gate, w_up, w_down


def make_problem_on(
    device, heads, tokens, dim, inter, experts, seed=0, bias_scale=0.01
):
    """:func:`make_problem` with the same distributions, generated directly on ``device`` (fast for GB-sized weights)."""
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(dtype)

    x = randn(tokens, heads, dim, dtype=torch.bfloat16)
    gate = randn(heads, experts, dim, scale=dim**-0.5)
    bias = randn(heads, experts, scale=bias_scale)
    w_gate = randn(heads * experts, dim, inter, scale=dim**-0.5, dtype=torch.bfloat16)
    w_up = randn(heads * experts, dim, inter, scale=dim**-0.5, dtype=torch.bfloat16)
    w_down = randn(heads * experts, inter, dim, scale=inter**-0.5, dtype=torch.bfloat16)
    return x, gate, bias, w_gate, w_up, w_down


def token_major(idx, probs):
    """[H, T, K] routing -> the kernels' token-major ``idx`` int32 / ``probs`` fp32 [T*H, K] (contiguous)."""
    heads, tokens, top_k = idx.shape
    idx_r = idx.permute(1, 0, 2).reshape(tokens * heads, top_k).int().contiguous()
    probs_r = probs.permute(1, 0, 2).reshape(tokens * heads, top_k).float().contiguous()
    return idx_r, probs_r


def head_major(t, tokens, heads):
    """Token-major [T*H, K] (or [T, H, K]) -> [H, T, K]."""
    return t.reshape(tokens, heads, -1).permute(1, 0, 2)


def sorted_plan(idx, heads, experts, bm):
    """Plain-torch plan of ``idx`` [T*H, K] (expert within its head) with slot-order ranks (stable sort):
    ``((pos, blk_e, m_max, nvb, src), counts, ranks)``, the definition the CuTe DSL plan is tested against."""
    rows, top_k = idx.shape
    groups, n = heads * experts, rows * top_k
    g = (
        (torch.arange(rows, device=idx.device) % heads)[:, None] * experts + idx.long()
    ).reshape(-1)
    order = torch.argsort(g, stable=True)
    counts = torch.bincount(g, minlength=groups)
    starts = torch.cumsum(counts, 0) - counts
    ranks = torch.empty(n, dtype=torch.long, device=idx.device)
    ranks[order] = torch.arange(n, device=idx.device) - starts[g[order]]
    nb = (counts + bm - 1) // bm
    ends = torch.cumsum(nb, 0)
    pos = (ends - nb)[g] * bm + ranks
    m_max = (n + min(groups, n) * (bm - 1) + bm - 1) // bm * bm
    blk_e = torch.searchsorted(
        ends, torch.arange(m_max // bm, device=idx.device), right=True
    )
    src = torch.full((m_max,), -1, dtype=torch.int32, device=idx.device)
    src[pos] = (torch.arange(n, device=idx.device) // top_k).int()
    plan = (pos.int(), blk_e.int(), m_max, ends[-1:].int(), src)
    return plan, counts.int(), ranks.int()


def slot_rows_accurate(
    x_rows, src, blk_e, bm, w_gate, w_up, w_down, alpha=1.702, limit=7.0
):
    """Unweighted expert outputs of every planned row in ``accurate`` numerics: fp32 [m_max, D], zero at padding rows. Row r
    belongs to (head, expert) group ``blk_e[r // bm]`` and token row ``src[r]`` (-1 for padding)."""
    m_max, dim = src.numel(), x_rows.shape[1]
    y = torch.zeros(m_max, dim, dtype=torch.float32, device=x_rows.device)
    rows = (src >= 0).nonzero().squeeze(1)
    if rows.numel() == 0:
        return y
    grp = blk_e.long()[rows // bm]
    order = torch.argsort(grp, stable=True)
    rows, grp = rows[order], grp[order]
    counts = torch.bincount(grp, minlength=w_gate.shape[0]).tolist()
    start = 0
    with full_fp32_matmul():
        for f, c in enumerate(counts):
            if c == 0:
                continue
            r = rows[start : start + c]
            start += c
            xin = x_rows[src[r].long()].float()
            hidden = (
                swiglu7(xin @ w_gate[f].float(), xin @ w_up[f].float(), alpha, limit)
                .bfloat16()
                .float()
            )
            y[r] = hidden @ w_down[f].float()
    return y


def rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    a, ref = a.double(), ref.double()
    den = ref.norm()
    return float((a - ref).norm() / den) if den > 0 else float((a - ref).norm())


def max_abs(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.double() - ref.double()).abs().max())


def topk_set_agreement(idx_a: torch.Tensor, idx_b: torch.Tensor) -> float:
    """Fraction of (head, token) pairs whose selected expert sets are identical (1.0 for an empty batch)."""
    if idx_a.numel() == 0:
        return 1.0
    a = torch.sort(idx_a.long(), dim=-1).values
    b = torch.sort(idx_b.long(), dim=-1).values
    return float((a == b).all(dim=-1).double().mean())
