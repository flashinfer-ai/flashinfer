# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Plain-torch reference of the DDTree round's tree build and greedy accept
(``flashinfer.cake_ddtree_round``), for the GPU tests.

Tree build: Stage A ranks, per proposal row ``d`` and parent state ``i``, the
16 candidates ``(token, logp, child state)`` by score ``unary + q . k``
(``q`` the predecessor's ``pred_codebook`` row times ``selector_z[d]``, ``k``
the candidate's ``succ_codebook`` row), descending, ties to the smaller id;
an id outside the vocabulary or repeated in its row is invalid.  Stage B grows
a best-first tree of at most ``n_tree`` nodes, at most ``k_children`` children
per node and depth 7 from the anchor, each step taking the frontier entry of
the largest prefix log-probability (ties to the smaller node, then slot).  The
dot products accumulate in float64 and round once to float32; the rest is
float32, as the kernel's arithmetic.  The kernel accumulates the dots in
float32, so scores move by about 1e-6 and the integer outputs follow the
reference only where no decision is closer than that:
:func:`tree_build` reports the smallest Stage A rank gap and Stage B choice
gap, and a test draws inputs again while either is below :data:`GAP`.

Greedy accept: the walk from the root follows the child whose token equals the
current node's argmax (the smaller node on a tie), at most 16 rows; it then
copies the accepted rows' K / V into the committed cache at ``base_len``,
replays the gated delta rule over the accepted rows' stash per GDN layer
(float64 dots rounded once to float32), shifts the conv windows, copies the
taps and advances ``base_len``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

NMAX = 64  # node-indexed buffer rows
AMAX = 16  # accepted rows at most
ROWS = 7  # proposal rows = tree depth limit
TOPS = 16  # candidates per proposal row
RANK = 256  # codebook width
FLT_MAX = 3.4028234663852886e38
GAP = 1e-4

# Model state widths (Qwen3.8-27B).
ATTN_LAYERS, GDN_LAYERS = 16, 48
KV_HEADS, HEAD_DIM = 4, 256
NK, NV, DK, DV = 16, 48, 128, 128
CONV_DIM = 2 * NK * DK + NV * DV
CONV_WIDTH = 4
HIDDEN = 5120
TAP_DIM = 5 * HIDDEN


def fl32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32)


def _py_fl32(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Tree build
# ---------------------------------------------------------------------------


@dataclass
class Tree:
    node_token: torch.Tensor  # int32 [64]
    node_parent: torch.Tensor  # int32 [64]
    node_depth: torch.Tensor  # int32 [64]
    verify_pos: torch.Tensor  # int32 [64]
    node_score: torch.Tensor  # float32 [64]
    anc_mask: torch.Tensor  # int32 [64, 2], the uint32 bit patterns
    valid_count: int
    rank_gap: float = math.inf
    choice_gap: float = math.inf


def _u32_to_i32(w: int) -> int:
    return w - (1 << 32) if w >= (1 << 31) else w


def make_tree(tokens, parents, base_len: int, scores=None, device="cpu") -> Tree:
    """A tree's node buffers from explicit node lists (parents precede
    children, node 0 the root), padded to 64 rows as the tree build pads."""
    n = len(tokens)
    depth = [0] * n
    bits = [1] + [0] * (n - 1)
    for c in range(1, n):
        depth[c] = depth[parents[c]] + 1
        bits[c] = bits[parents[c]] | (1 << c)
    pad = NMAX - n
    i32 = dict(dtype=torch.int32, device=device)
    anc = [[_u32_to_i32(b & 0xFFFFFFFF), _u32_to_i32(b >> 32)] for b in bits]
    return Tree(
        node_token=torch.tensor([int(t) for t in tokens] + [0] * pad, **i32),
        node_parent=torch.tensor([int(p) for p in parents] + [-1] * pad, **i32),
        node_depth=torch.tensor(depth + [0] * pad, **i32),
        verify_pos=torch.tensor([base_len + d for d in depth] + [0] * pad, **i32),
        node_score=torch.tensor(
            [float(s) for s in (scores if scores is not None else [0.0] * n)]
            + [-math.inf] * pad,
            dtype=torch.float32,
            device=device,
        ),
        anc_mask=torch.tensor(anc + [[0, 0]] * pad, **i32),
        valid_count=n,
    )


def stage_a(support_ids, unary_values, selector_z, anchor_token: int, pred, succ):
    """Per row and parent state, the 16 ranked entries ``(token, logp,
    child_state)``; invalid or unused entries are ``(0, -inf, 0)``.  Also the
    ranked valid scores per state (for the rank gap)."""
    V, rows, T = pred.shape[0], support_ids.shape[0], support_ids.shape[1]
    dev = pred.device
    sup = support_ids.to(dev).long()
    unary = unary_values.to(dev).float()
    z = selector_z.to(dev)
    empty = [(0, -math.inf, 0)] * T
    table, ranked = [], []
    for d in range(rows):
        ids = sup[d]
        id_l = ids.tolist()
        valid = [0 <= t < V and t not in id_l[:c] for c, t in enumerate(id_l)]
        valid_t = torch.tensor(valid, device=dev)
        preds = torch.tensor([anchor_token], device=dev) if d == 0 else sup[d - 1]
        pvalid = (preds >= 0) & (preds < V)
        q = pred[preds.clamp(0, V - 1)].float() * pvalid[:, None] * z[d].float()[None]
        k = succ[ids.clamp(0, V - 1)].float()
        dot = fl32(q.double() @ k.double().T)
        s = torch.where(
            valid_t[None], unary[d][None] + dot, torch.full_like(dot, -math.inf)
        )
        M = s.amax(-1, keepdim=True)
        e = torch.exp(s - torch.where(torch.isinf(M), torch.zeros_like(M), M))
        logp = s - (M + torch.log(fl32(e.double().sum(-1, keepdim=True))))
        rows_d, s_l, lp_l = [], s.tolist(), logp.tolist()
        for i in range(s.shape[0]):
            if M[i, 0] == -math.inf:
                rows_d.append(list(empty))
                ranked.append([])
                continue
            order = sorted(range(T), key=lambda c: (-s_l[i][c], id_l[c], c))
            rows_d.append(
                [
                    (id_l[c], lp_l[i][c], c) if valid[c] else (0, -math.inf, 0)
                    for c in order
                ]
            )
            ranked.append([s_l[i][c] for c in order if valid[c]])
        rows_d += [list(empty)] * (T - len(rows_d))
        table.append(rows_d)
    return table, ranked


def tree_build(support_ids, unary_values, selector_z, anchor_token: int, base_len: int,
               pred, succ, n_tree: int, k_children: int) -> Tree:  # fmt: skip
    T, depth_limit = support_ids.shape[1], support_ids.shape[0]
    if not (2 <= n_tree <= NMAX and 1 <= k_children <= T and k_children < n_tree):
        raise ValueError(f"bad n_tree={n_tree}, k_children={k_children}")
    table, ranked = stage_a(
        support_ids, unary_values, selector_z, anchor_token, pred, succ
    )
    rank_gap = min(
        (r[j] - r[j + 1] for r in ranked for j in range(min(k_children, len(r) - 1))),
        default=math.inf,
    )
    tokens, parents, depth, score, state, next_slot = (
        [anchor_token],
        [-1],
        [0],
        [0.0],
        [0],
        [0],
    )
    choice_gap = math.inf
    for _ in range(1, n_tree):
        cands = []
        for p in range(len(tokens)):
            if depth[p] >= depth_limit or next_slot[p] >= k_children:
                continue
            tok, lp, child = table[depth[p]][state[p]][next_slot[p]]
            if lp > -FLT_MAX / 2:
                cands.append(((-_py_fl32(score[p] + lp), p, next_slot[p], tok), child))
        if not cands:
            break
        cands.sort()
        if len(cands) > 1:
            choice_gap = min(choice_gap, cands[1][0][0] - cands[0][0][0])
        (neg_prefix, p, _, tok), child = cands[0]
        tokens.append(tok)
        parents.append(p)
        depth.append(depth[p] + 1)
        score.append(-neg_prefix)
        state.append(child)
        next_slot[p] += 1
        next_slot.append(0)
    tree = make_tree(tokens, parents, base_len, score, device=support_ids.device)
    tree.rank_gap, tree.choice_gap = rank_gap, choice_gap
    return tree


def draw_build_inputs(vocab: int, seed: int, n_tree: int, k_children: int, base_len: int,
                      device="cuda", max_draws: int = 64):  # fmt: skip
    """Random proposals (each row with one repeated id and one id outside the
    vocabulary) whose reference trace has every decision gap at least
    :data:`GAP`, with random codebooks ``N(0, 0.25^2)`` of ``vocab`` rows."""
    g_dev = torch.Generator(device=device).manual_seed(seed)
    pred = (torch.randn((vocab, RANK), generator=g_dev, device=device) * 0.25).half()
    succ = (torch.randn((vocab, RANK), generator=g_dev, device=device) * 0.25).half()
    g = torch.Generator(device="cpu").manual_seed(seed)
    oov = (-1, -7, vocab, vocab + 5, 2**31 - 1)
    for _ in range(max_draws):
        ids = torch.randint(0, vocab, (ROWS, TOPS), generator=g, dtype=torch.int64)
        for d in range(ROWS):
            dup = int(torch.randint(1, TOPS, (1,), generator=g))
            src = int(torch.randint(0, dup, (1,), generator=g))
            ids[d, dup] = ids[d, src]
            # The id outside the vocabulary goes to neither slot of the pair.
            free = [j for j in range(TOPS) if j not in (src, dup)]
            c = free[int(torch.randint(0, len(free), (1,), generator=g))]
            ids[d, c] = oov[int(torch.randint(0, len(oov), (1,), generator=g))]
        ids = ids.to(torch.int32)
        unary = torch.randn((ROWS, TOPS), generator=g, dtype=torch.float32) * 2.0
        z = torch.randn((ROWS, RANK), generator=g, dtype=torch.float32).half()
        anchor = int(torch.randint(0, vocab, (1,), generator=g))
        ref = tree_build(ids.to(device), unary.to(device), z.to(device), anchor, base_len,
                         pred, succ, n_tree, k_children)  # fmt: skip
        if ref.rank_gap >= GAP and ref.choice_gap >= GAP:
            return dict(support_ids=ids.to(device), unary_values=unary.to(device),
                        selector_z=z.to(device), anchor_token=anchor, pred=pred, succ=succ), ref  # fmt: skip
    raise RuntimeError(f"no draw of seed {seed} has every gap >= {GAP}")


# ---------------------------------------------------------------------------
# Greedy accept and commit
# ---------------------------------------------------------------------------


def greedy_walk(node_token, node_parent, node_argmax, valid_count: int):
    n = int(valid_count)
    par, tok, arg = (
        node_parent[:n].tolist(),
        node_token[:n].tolist(),
        node_argmax[:n].tolist(),
    )
    idx, out, cur = [], [], 0
    while len(out) < AMAX and cur < n:
        t = arg[cur]
        out.append(t)
        idx.append(cur)
        cur = next((c for c in range(1, n) if par[c] == cur and tok[c] == t), None)
        if cur is None:
            break
    return idx, out


def gdn_step(S, kn, v, gamma, beta):
    """``S = gamma S``; ``w = fl32(S^T kn)`` (float64 dots); ``S += kn (x) (v - w) beta``."""
    S = gamma[..., None, None] * S
    w = fl32(torch.einsum("...hkv,...hk->...hv", S.double(), kn.double()))
    return S + kn[..., :, None] * ((v - w) * beta[..., None])[..., None, :]


def pack_gdn_stash(stash: dict) -> torch.Tensor:
    """Per cell ``kNorm f32 [nk][dk] | gamma f32 [nv] | beta f32 [nv] | v f16
    [nv][dv]``, the stride rounded up to 64 bytes (20,864 bytes)."""
    lead = stash["gamma"].shape[:-1]
    parts = [
        stash["kNorm"].float().reshape(*lead, -1),
        stash["gamma"].float(),
        stash["beta"].float(),
        stash["v"].to(torch.float16).reshape(*lead, -1),
    ]
    cell = torch.cat([p.contiguous().view(torch.uint8) for p in parts], dim=-1)
    return torch.nn.functional.pad(
        cell, (0, -(-cell.shape[-1] // 64) * 64 - cell.shape[-1])
    )


def tree_accept(node_token, node_parent, node_argmax, valid_count: int, tap_tree, kv_tree,
                stash: dict, conv_x_tree, kv_cache, gdn_state, conv_state, tap_hidden,
                base_len: int) -> dict:  # fmt: skip
    """The accept walk and the commit on copies of the state (inputs unchanged)."""
    idx, out = greedy_walk(node_token, node_parent, node_argmax, valid_count)
    A, dev = len(idx), kv_cache.device
    sel = torch.tensor(idx, dtype=torch.int64, device=dev)
    kv = kv_cache.clone()
    kv[:, :, :, base_len : base_len + A] = kv_tree[:, :, :, sel]
    S_all = gdn_state.clone()
    rep = gdn_state.shape[1] // stash["kNorm"].shape[2]
    for g in range(gdn_state.shape[0]):
        S = gdn_state[g]
        for p in idx:
            S = gdn_step(S, stash["kNorm"][g, p].float().repeat_interleave(rep, 0),
                         stash["v"][g, p].float(), stash["gamma"][g, p].float(),
                         stash["beta"][g, p].float())  # fmt: skip
        S_all[g] = S
    width = conv_state.shape[-1]
    conv = (
        torch.cat([conv_state.transpose(1, 2), conv_x_tree[:, sel]], dim=1)[:, -width:]
        .transpose(1, 2)
        .contiguous()
    )
    taps = tap_hidden.clone()
    taps[:A] = tap_tree[sel]
    i32 = dict(dtype=torch.int32, device=dev)
    return dict(
        kv_cache=kv,
        gdn_state=S_all,
        conv_state=conv,
        tap_hidden=taps,
        accept_idx=torch.tensor(idx + [-1] * (AMAX - A), **i32),
        out_tokens=torch.tensor(out + [0] * (AMAX + 1 - A), **i32),
        accepted_count=torch.tensor([A], **i32),
        anchor_token=torch.tensor([out[-1]], **i32),
        base_len=torch.tensor([base_len + A], **i32),
    )


def forced_tree(
    nodes: int, accept: int, seed: int, base_len: int, vocab: int, device="cuda"
):
    """A tree of ``nodes`` nodes and a ``node_argmax`` whose greedy walk accepts
    exactly ``accept`` rows (siblings carry distinct tokens)."""
    r = random.Random(seed)
    tokens, parents, depth, kids, path = [r.randrange(vocab)], [-1], [0], [set()], [0]
    for c in range(1, nodes):
        missing = accept - len(path)
        if missing > 0 and (r.random() < 0.35 or nodes - c <= missing):
            parent, extend = path[-1], True
        else:
            parent, extend = r.choice([n for n in range(c) if depth[n] < ROWS]), False
        token = r.randrange(vocab)
        while token in kids[parent]:
            token = r.randrange(vocab)
        kids[parent].add(token)
        tokens.append(token)
        parents.append(parent)
        depth.append(depth[parent] + 1)
        kids.append(set())
        if extend:
            path.append(c)
    argmax = [r.randrange(vocab) for _ in range(nodes)]
    for a, b in zip(path, path[1:], strict=False):
        argmax[a] = tokens[b]
    for n in set(range(nodes)) - set(path[:-1]):
        while argmax[n] in kids[n]:
            argmax[n] = r.randrange(vocab)
    tree = make_tree(tokens, parents, base_len, device=device)
    node_argmax = torch.tensor(
        argmax + [0] * (NMAX - nodes), dtype=torch.int32, device=device
    )
    return tree, node_argmax


# ---------------------------------------------------------------------------
# NVFP4 (E2M1 values, E4M3 block scales of 16, one float32 tensor scale)
# ---------------------------------------------------------------------------

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
EPS = 1e-6
WINDOW = 2048  # draft KV ring slots


def _e2m1_codes(y: torch.Tensor) -> torch.Tensor:
    m = y.abs()
    mag = torch.zeros(m.shape, dtype=torch.int32, device=y.device)
    for code, (above, inclusive) in enumerate(
        (
            (0.25, False),
            (0.75, True),
            (1.25, False),
            (1.75, True),
            (2.5, False),
            (3.5, True),
            (5.0, False),
        ),
        start=1,
    ):
        mag = torch.where(m >= above if inclusive else m > above, code, mag)
    return (mag | (torch.signbit(y).to(torch.int32) << 3)).to(torch.uint8)


def _e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(
        E2M1 + tuple(-v for v in E2M1), dtype=torch.float32, device=codes.device
    )
    return table[codes.long()]


def _e4m3_values(bits: torch.Tensor) -> torch.Tensor:
    return bits.view(torch.float8_e4m3fn).to(torch.float32)


def quantize(x: torch.Tensor, g: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpacked E2M1 codes ``[..., K]`` and E4M3 scale bytes ``[..., K/16]`` of
    ``x`` under the tensor scale ``g``: ``sf = e4m3(amax / (6 g))``, codes of
    ``x / (sf g)`` rounded to nearest (ties per the E2M1 grid)."""
    g = torch.tensor(g, dtype=torch.float32, device=x.device)
    blocks = x.to(torch.float32).unflatten(-1, (-1, 16))
    sf = (
        torch.clamp(blocks.abs().amax(-1) / (6.0 * g), max=448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    r = 1.0 / (_e4m3_values(sf) * g)
    codes = _e2m1_codes(blocks * r.unsqueeze(-1))
    codes = torch.where((sf == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
    return codes.flatten(-2), sf


def pack(codes: torch.Tensor) -> torch.Tensor:
    c = codes.to(torch.uint8).unflatten(-1, (-1, 2))
    return c[..., 0] | (c[..., 1] << 4)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack([packed & 0x0F, packed >> 4], dim=-1).flatten(-2)


def blocks_f32(codes: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """``e2m1(code) * sf`` per element, without the tensor scale (exact)."""
    return (
        _e2m1_values(codes).unflatten(-1, (-1, 16)) * _e4m3_values(sf).unsqueeze(-1)
    ).flatten(-2)


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """A float weight ``[N, K]`` as packed codes ``[N, K/2]``, scales ``[N, K/16]``
    and the tensor scale ``g_w = amax / 2688``."""
    g_w = _py_fl32(_py_fl32(float(w.abs().amax())) / 2688.0)
    codes, sf = [], []
    for r0 in range(0, w.shape[0], 8192):
        c, s = quantize(w[r0 : r0 + 8192].float(), g_w)
        codes.append(pack(c))
        sf.append(s)
    return torch.cat(codes), torch.cat(sf), g_w


# ---------------------------------------------------------------------------
# Float32 model reference (dequantized weights, float32 accumulation)
# ---------------------------------------------------------------------------


def fl16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).to(torch.float16)


def w4a4(
    x: torch.Tensor,
    W: torch.Tensor,
    SW: torch.Tensor,
    g_x: float,
    g_w: float,
    out=torch.float16,
):
    """``R(fl32(g_x g_w) * (Q(x, g_x) . W))``: the activation quantized with its
    tensor scale, both operands dequantized to float32 per block."""
    xc, xs = quantize(fl16(x), g_x)
    xd = blocks_f32(xc, xs)
    y = torch.empty((x.shape[0], W.shape[0]), dtype=torch.float32, device=x.device)
    for r0 in range(0, W.shape[0], 16384):
        wd = blocks_f32(unpack(W[r0 : r0 + 16384]), SW[r0 : r0 + 16384])
        y[:, r0 : r0 + 16384] = xd @ wd.T
    y = y * _py_fl32(g_x * g_w)
    return fl16(y) if out == torch.float16 else y


def f16_linear(x: torch.Tensor, W: torch.Tensor, out=torch.float16):
    y = x.float() @ W.float().T
    return fl16(y) if out == torch.float16 else y


def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x.float()))


def silu(x):
    x = x.float()
    return x * sigmoid(x)


def softplus(x):
    x = x.float()
    return torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))


def _rms_r(x):
    xf = x.float()
    return torch.sqrt((xf * xf).sum(-1, keepdim=True) / x.shape[-1] + EPS)


def rms_u(x, w_eff):
    """Base norm, the unit offset folded into the weight: ``fl16((x / r) w)``."""
    return fl16((x.float() / _rms_r(x)) * w_eff.float())


def rms_p(x, w):
    """Plain norm: ``fl16(fl16(x / r) w)``."""
    return fl16(fl16(x.float() / _rms_r(x)).float() * w.float())


def apply_rope(x, tab):
    R = tab.shape[-1]
    h = R // 2
    c, s = tab[..., :h], tab[..., h:]
    x1, x2 = x[..., :h].float(), x[..., h:R].float()
    return torch.cat([fl16(x1 * c - x2 * s), fl16(x2 * c + x1 * s), x[..., R:]], dim=-1)


def rope_table(C: int, R: int, theta: float, device="cuda") -> torch.Tensor:
    """float32 ``[C][R] = [cos | sin]`` of ``p / theta^(2i/R)``."""
    i = torch.arange(R // 2, dtype=torch.float64)
    denom = (torch.tensor(theta, dtype=torch.float64) ** (2.0 * i / R)).float()
    t = (torch.arange(C, dtype=torch.float32)[:, None] / denom[None, :]).double()
    return torch.cat([torch.cos(t).float(), torch.sin(t).float()], dim=-1).to(device)


def attention(q, k, v, mask, scale):
    """q f16 [M, Hq, D]; k, v f16 [T, Hkv, D]; mask bool [M, T]."""
    M, Hq, D = q.shape
    T, Hkv, _ = k.shape
    grp = Hq // Hkv
    qa = q.reshape(M, Hkv, grp, D).float()
    s = torch.einsum("mkgd,tkd->kgmt", qa, k.float()) * _py_fl32(scale)
    s = s.masked_fill(~mask[None, None], float("-inf"))
    p = torch.exp(s - s.amax(-1, keepdim=True))
    o = torch.einsum("kgmt,tkd->kgmd", p, v.float()) / p.sum(-1, keepdim=True)
    return fl16(o.permute(2, 0, 1, 3).reshape(M, Hq, D))


def _paths(parents: list) -> list:
    out = []
    for n in range(len(parents)):
        p, c = [], n
        while c >= 0:
            p.append(c)
            c = parents[c]
        out.append(p[::-1])
    return out


def _gdn_step32(S, kn, v, gamma, beta):
    S = gamma[..., None, None] * S
    w = torch.einsum("...hkv,...hk->...hv", S, kn)
    return S + kn[..., :, None] * ((v - w) * beta[..., None])[..., None, :]


def verify_reference(base: dict, state: dict, tree: dict, valid: int) -> dict:
    """The tree verify on the first ``valid`` tree rows: the base layers
    (``layer_kind`` 0 GDN, 1 attention, weights of slot ``layer_slot``), the
    final norm and the greedy argmax of the lm_head logits, in float32.  Keys of
    ``base`` / ``state`` / ``tree`` are the binding's argument names; f16
    buffers are given as float16 tensors.  Returns ``node_argmax``,
    ``margin`` (top-1 minus top-2 logit), ``tap_tree``, ``kv_tree``,
    ``conv_x_tree`` and the stash fields over the valid rows."""
    M = valid
    tok = tree["node_token"][:M].long()
    parents = tree["node_parent"][:M].tolist()
    pos = tree["verify_pos"][:M].long()
    bl = int(state["base_len"][0])
    paths = _paths(parents)
    anc = torch.zeros((M, M), dtype=torch.bool, device=tok.device)
    for n, p in enumerate(paths):
        anc[n, p] = True
    conv_idx = []
    for n in range(M):
        walked, c = [], n
        while c >= 0 and len(walked) < CONV_WIDTH:
            walked.append(CONV_WIDTH + c)
            c = parents[c]
        walked = walked[::-1]
        need = CONV_WIDTH - len(walked)
        conv_idx.append(list(range(CONV_WIDTH - need, CONV_WIDTH)) + walked)
    conv_idx = torch.tensor(conv_idx, dtype=torch.int64, device=tok.device)
    kind, slot = base["layer_kind"].tolist(), base["layer_slot"].tolist()
    gx, gw = base["layer_gx"].tolist(), base["layer_gw"].tolist()
    masks = base["tap_mask"].tolist()
    LB = len(kind)
    tab = base["rope_base"][pos][:, None, :]
    x = base["embedding"][tok]
    taps = torch.zeros((M, TAP_DIM), dtype=torch.float16, device=x.device)
    kv_tree, conv_x, stash = {}, {}, {}
    for layer in range(LB):
        y = rms_u(x, base["norm_in"][layer])
        g, s = gx[layer], gw[layer]
        if kind[layer] == 1:
            a = slot[layer]
            qg = w4a4(y, base["q_W"][a], base["q_SW"][a], g[0], s[0]).view(
                M, -1, 2 * HEAD_DIM
            )
            q, gate = qg[..., :HEAD_DIM], qg[..., HEAD_DIM:]
            k = w4a4(y, base["k_W"][a], base["k_SW"][a], g[1], s[1]).view(
                M, KV_HEADS, HEAD_DIM
            )
            v = w4a4(y, base["v_W"][a], base["v_SW"][a], g[2], s[2]).view(
                M, KV_HEADS, HEAD_DIM
            )
            q = apply_rope(rms_u(q, base["q_norm"][a]), tab)
            k = apply_rope(rms_u(k, base["k_norm"][a]), tab)
            cache = state["kv_cache"][a]
            keys = torch.cat([cache[0, :, :bl].transpose(0, 1), k], dim=0)
            vals = torch.cat([cache[1, :, :bl].transpose(0, 1), v], dim=0)
            mask = torch.cat(
                [torch.ones((M, bl), dtype=torch.bool, device=x.device), anc], dim=1
            )
            o = attention(q, keys, vals, mask, HEAD_DIM**-0.5)
            mx = fl16(o.float() * fl16(sigmoid(gate)).float()).reshape(M, -1)
            kv_tree[a] = (k, v)
        else:
            gs = slot[layer]
            qkv = w4a4(y, base["qkv_W"][gs], base["qkv_SW"][gs], g[0], s[0])
            z = w4a4(y, base["z_W"][gs], base["z_SW"][gs], g[1], s[1]).view(M, NV, DV)
            av = f16_linear(y, base["a_W"][gs])
            bv = f16_linear(y, base["b_W"][gs])
            src = torch.cat([state["conv_state"][gs].T, qkv], dim=0)
            win = src[conv_idx]
            c = fl16((win.float() * base["conv_w"][gs].T[None].float()).sum(1))
            u = fl16(silu(c))
            qh = u[:, : NK * DK].view(M, NK, DK)
            kh = u[:, NK * DK : 2 * NK * DK].view(M, NK, DK)
            vh = u[:, 2 * NK * DK :].view(M, NV, DV)
            kn = kh.float() / torch.sqrt((kh.float() ** 2).sum(-1, keepdim=True) + EPS)
            qn = (
                qh.float()
                / torch.sqrt((qh.float() ** 2).sum(-1, keepdim=True) + EPS)
                * _py_fl32(DK**-0.5)
            )
            logG = (-torch.exp(base["a_log"][gs].float())) * softplus(
                av.float() + base["dt_bias"][gs].float()
            )
            gamma, beta = torch.exp(logG), sigmoid(bv)
            rep = NV // NK
            knv, qnv = kn.repeat_interleave(rep, 1), qn.repeat_interleave(rep, 1)
            S0 = state["gdn_state"][gs].float()
            o = torch.empty((M, NV, DV), dtype=torch.float32, device=x.device)
            for n, path in enumerate(paths):
                S = S0
                for p in path:
                    S = _gdn_step32(S, knv[p], vh[p].float(), gamma[p], beta[p])
                o[n] = torch.einsum("hkv,hk->hv", S, qnv[n])
            gated = fl16(rms_p(fl16(o), base["gdn_norm"][gs]).float() * silu(z))
            mx = gated.reshape(M, -1)
            conv_x[gs] = qkv
            stash[gs] = dict(kNorm=kn, gamma=gamma, beta=beta, v=vh)
        mix = w4a4(mx, base["mix_W"][layer], base["mix_SW"][layer], g[3], s[3])
        x = fl16(x.float() + mix.float())
        y2 = rms_u(x, base["norm_post"][layer])
        hgate = w4a4(y2, base["gate_W"][layer], base["gate_SW"][layer], g[4], s[4])
        hup = w4a4(y2, base["up_W"][layer], base["up_SW"][layer], g[5], s[5])
        h = fl16(fl16(silu(hgate)).float() * hup.float())
        down = w4a4(h, base["down_W"][layer], base["down_SW"][layer], g[6], s[6])
        x = fl16(x.float() + down.float())
        for t in range(5):
            if masks[layer] >> t & 1:
                taps[:, t * HIDDEN : (t + 1) * HIDDEN] = x
    hn = rms_u(x, base["final_norm"])
    logits = w4a4(
        hn, base["lm_W"], base["lm_SW"], gx[LB][0], gw[LB][0], out=torch.float32
    )
    top2 = torch.topk(logits, 2, dim=-1).values
    mxv = logits.amax(-1, keepdim=True)
    ids = torch.arange(logits.shape[-1], device=x.device)
    argmax = torch.where(logits == mxv, ids, logits.shape[-1]).amin(-1)
    return dict(
        node_argmax=argmax.to(torch.int32),
        margin=top2[:, 0] - top2[:, 1],
        logits=logits,
        tap_tree=taps,
        kv_tree=kv_tree,
        conv_x_tree=conv_x,
        stash=stash,
    )


def draft_reference(draft: dict, state: dict, *, mask_token: int, logit_mult: float,
                    logit_softcap: float) -> dict:  # fmt: skip
    """The draft round in float32: the delta rows ``RMS_P(fc(taps), hidden_norm)``
    and their K / V appended to the ring, the five draft layers over the block
    (anchor and seven mask tokens; grouped dynamic convolutions around the
    attention and the MLP), the final norm of the seven proposal rows, the
    selector projection ``z16`` and the top-16 of the head's logits (value
    descending, id ascending) with the logit transform.  Returns
    ``support_ids``, ``unary_values``, ``logits_top17`` (for the gap rule),
    ``z16`` and the new ``draft_kv``."""
    A = min(int(state["accepted_count"][0]), AMAX)
    bl = int(state["base_len"][0])
    gx, gw = draft["layer_gx"].tolist(), draft["layer_gw"].tolist()
    LB = draft["q_W"].shape[0]
    rope = draft["rope_draft"]
    kv = state["draft_kv"].clone()
    dev = kv.device
    heads, kv_heads, hd = 32, 8, 128
    taps_k, G = 2, HIDDEN // 16
    fc = draft["fc_W"].float()
    delta = rms_p(state["tap_hidden"][:A].float() @ fc.T, draft["hidden_norm"])
    dpos = torch.arange(bl - A, bl, device=dev)
    dslots = dpos % WINDOW
    dtab = rope[dpos][:, None, :]
    for layer in range(LB):
        g, s = gx[layer], gw[layer]
        kd = w4a4(delta, draft["k_W"][layer], draft["k_SW"][layer], g[2], s[2]).view(
            A, kv_heads, hd
        )
        kd = apply_rope(rms_p(kd, draft["k_norm"][layer]), dtab)
        vd = w4a4(delta, draft["v_W"][layer], draft["v_SW"][layer], g[3], s[3]).view(
            A, kv_heads, hd
        )
        kv[layer, 0][:, dslots] = kd.transpose(0, 1)
        kv[layer, 1][:, dslots] = vd.transpose(0, 1)
    anchor = int(state["anchor_token"][0])
    blk = torch.tensor([anchor] + [mask_token] * 7, device=dev)
    h = draft["embedding"][blk].float()
    bpos = torch.arange(bl, bl + 8, device=dev)
    btab = rope[bpos][:, None, :]
    wslots = torch.arange(max(0, bl - WINDOW), bl, device=dev) % WINDOW

    def conv(x, coef, base_side):
        w = base_side.float()[None] + coef.float().repeat_interleave(16, dim=-1)
        xf = x.float()
        acc = torch.zeros_like(xf)
        for tap in range(taps_k):
            acc[tap:] = w[tap:, tap] * xf[: xf.shape[0] - tap] + acc[tap:]
        return acc

    def split(c):
        half = taps_k * G
        return c[:, :half].view(-1, taps_k, G), c[:, half:].view(-1, taps_k, G)

    for layer in range(LB):
        g, s = gx[layer], gw[layer]
        a = rms_p(h, draft["norm_in"][layer])
        pre, post = split(
            w4a4(a, draft["akp_W"][layer], draft["akp_SW"][layer], g[0], s[0])
        )
        a2 = fl16(
            torch.clamp(conv(a, pre, draft["attn_base"][layer][0]), -65504.0, 65504.0)
        )
        q = w4a4(a2, draft["q_W"][layer], draft["q_SW"][layer], g[1], s[1]).view(
            8, heads, hd
        )
        q = apply_rope(rms_p(q, draft["q_norm"][layer]), btab)
        kb = w4a4(a2, draft["k_W"][layer], draft["k_SW"][layer], g[2], s[2]).view(
            8, kv_heads, hd
        )
        kb = apply_rope(rms_p(kb, draft["k_norm"][layer]), btab)
        vb = w4a4(a2, draft["v_W"][layer], draft["v_SW"][layer], g[3], s[3]).view(
            8, kv_heads, hd
        )
        keys = torch.cat([kv[layer, 0][:, wslots].transpose(0, 1), kb], dim=0)
        vals = torch.cat([kv[layer, 1][:, wslots].transpose(0, 1), vb], dim=0)
        mask = torch.ones((8, keys.shape[0]), dtype=torch.bool, device=dev)
        o = attention(q, keys, vals, mask, hd**-0.5)
        ao = w4a4(
            o.reshape(8, -1), draft["o_W"][layer], draft["o_SW"][layer], g[4], s[4]
        )
        h = conv(ao, post, draft["attn_base"][layer][1]) + h
        m = rms_p(h, draft["norm_post"][layer])
        pre2, post2 = split(
            w4a4(m, draft["mkp_W"][layer], draft["mkp_SW"][layer], g[5], s[5])
        )
        m2 = fl16(
            torch.clamp(conv(m, pre2, draft["mlp_base"][layer][0]), -65504.0, 65504.0)
        )
        hg = w4a4(m2, draft["gate_W"][layer], draft["gate_SW"][layer], g[6], s[6])
        hu = w4a4(m2, draft["up_W"][layer], draft["up_SW"][layer], g[7], s[7])
        ff = w4a4(fl16(fl16(silu(hg)).float() * hu.float()), draft["down_W"][layer], draft["down_SW"][layer],
                  g[8], s[8])  # fmt: skip
        h = conv(ff, post2, draft["mlp_base"][layer][1]) + h
    hn = rms_p(h[1:], draft["final_norm"])
    z16 = f16_linear(hn, draft["sel_W"])
    logits = w4a4(
        hn, draft["lm_W"], draft["lm_SW"], gx[LB][0], gw[LB][0], out=torch.float32
    )
    vals, ids = torch.sort(logits, dim=-1, descending=True, stable=True)
    unary = vals[:, :TOPS]
    if logit_mult != 1.0:
        unary = unary * _py_fl32(logit_mult)
    if logit_softcap > 0.0:
        c = _py_fl32(logit_softcap)
        unary = torch.tanh(unary / c) * c
    return dict(support_ids=ids[:, :TOPS].to(torch.int32), unary_values=unary,
                logits_top17=vals[:, : TOPS + 1], logits=logits, z16=z16, draft_kv=kv,
                delta_slots=dslots)  # fmt: skip


# ---------------------------------------------------------------------------
# Random full-size models and states
# ---------------------------------------------------------------------------

RANDOM_G_X = _py_fl32(16.0 / 2688.0)  # activations O(1), amax about 16 at most
HEAD_VOCAB = 248320
MASK_TOKEN = 248070
TAPS = (5, 19, 33, 47, 61)
DRAFT_GX = (1.0, 1.0, 0.5, 2.0, 1.0, 0.5, 0.5, 1.0, 2.0)  # akp q k v o mkp gate up down
BASE_GX = (1.0, 0.5, 2.0)  # the input projections' activation scales
BASE_LATER_GX = (1.0, 0.5, 1.0, 2.0)  # mix gate up down


def _normal(gen, shape, std, mean=0.0):
    """BF16-rounded normal values (a BF16 checkpoint's), as float32."""
    x = (
        torch.randn(shape, generator=gen, device=gen.device, dtype=torch.float32) * std
        + mean
    )
    return x.to(torch.bfloat16).to(torch.float32)


def _stack_nvfp4(gen, layers: int, n: int, k: int, std=None):
    W = torch.empty((layers, n, k // 2), dtype=torch.uint8, device=gen.device)
    SW = torch.empty((layers, n, k // 16), dtype=torch.uint8, device=gen.device)
    gws = []
    for i in range(layers):
        W[i], SW[i], g_w = quantize_weight(
            _normal(gen, (n, k), std if std is not None else k**-0.5)
        )
        gws.append(g_w)
    return W, SW, gws


def _head(gen, rows: int, hidden: int, std: float):
    W = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=gen.device)
    SW = torch.empty((rows, hidden // 16), dtype=torch.uint8, device=gen.device)
    g_w = _py_fl32(_py_fl32(7.0 * std) / 2688.0)  # amax 7 standard deviations
    for r0 in range(0, rows, 8192):
        x = _normal(gen, (min(8192, rows - r0), hidden), std)
        c, s = quantize(x, g_w)
        W[r0 : r0 + x.shape[0]], SW[r0 : r0 + x.shape[0]] = pack(c), s
    return W, SW, g_w


def make_model(
    device="cuda",
    *,
    vocab: int = HEAD_VOCAB,
    capacity: int = 9216,
    seed: int = 0,
    gx_width=(9, 8),
    writing_base_layers: int | None = None,
    writing_draft_layers: int | None = None,
):
    """Random draft and base models at the full widths (64 base layers, 5 draft
    layers), the codebooks and the RoPE tables, keyed by the binding's argument
    names.  Each NVFP4 linear quantizes N(0, 1/K) BF16 weights with its own
    ``g_w`` and has its own activation scale ``g_x`` (``RANDOM_G_X`` times a
    power of two of the linear and the layer).  With ``writing_base_layers``
    ``k``, the base layers from ``k`` on have all-zero output projections
    (``mix`` and ``down`` codes 0): they compute and store their tree rows'
    K / V, conv inputs and GDN stash but leave the residual stream as it is,
    so the error of a float32 reference does not compound over 64 layers.
    ``writing_draft_layers`` does the same for the draft layers (``o`` and
    ``down`` codes 0).  A W4A4 network amplifies one rounding difference: a
    flipped E2M1 code of an activation changes the next layer's inputs, whose
    codes flip in turn, so a float32 reference and the kernels drift apart
    with depth (see the GPU tests)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    H, f16 = HIDDEN, torch.float16
    d: dict = {}
    for name, (n, k, std) in {
        "akp": (1280, H, 0.1 * H**-0.5), "q": (4096, H, None), "k": (1024, H, None), "v": (1024, H, None),
        "o": (H, 4096, None), "mkp": (1280, H, 0.1 * H**-0.5), "gate": (17408, H, None),
        "up": (17408, H, None), "down": (H, 17408, None),
    }.items():  # fmt: skip
        d[f"{name}_W"], d[f"{name}_SW"], d[f"_{name}_gw"] = _stack_nvfp4(
            gen, 5, n, k, std
        )
    gx = [
        [RANDOM_G_X * DRAFT_GX[j] * 2.0 ** -(i % 3) for j in range(9)] for i in range(5)
    ]
    gw = [
        [
            d[f"_{name}_gw"][i]
            for name in ("akp", "q", "k", "v", "o", "mkp", "gate", "up", "down")
        ]
        for i in range(5)
    ]
    d["lm_W"], d["lm_SW"], head_gw = _head(gen, HEAD_VOCAB, H, 4.0 * H**-0.5)
    pad = gx_width[0] - 9
    gx = [row + [1.0] * pad for row in gx] + [[RANDOM_G_X] + [1.0] * (gx_width[0] - 1)]
    gw = [row + [1.0] * pad for row in gw] + [[head_gw] + [1.0] * (gx_width[0] - 1)]
    d["layer_gx"] = torch.tensor(gx, dtype=torch.float32, device=device)
    d["layer_gw"] = torch.tensor(gw, dtype=torch.float32, device=device)
    d["fc_W"] = _normal(gen, (H, TAP_DIM), TAP_DIM**-0.5).to(f16)
    d["sel_W"] = _normal(gen, (RANK, H), H**-0.5).to(f16)
    d["embedding"] = _normal(gen, (vocab, H), 1.0).to(f16)
    d["hidden_norm"] = _normal(gen, (H,), 0.1, 1.0).to(f16)
    d["final_norm"] = _normal(gen, (H,), 0.1, 1.0).to(f16)
    d["norm_in"] = _normal(gen, (5, H), 0.1, 1.0).to(f16)
    d["norm_post"] = _normal(gen, (5, H), 0.1, 1.0).to(f16)
    d["q_norm"] = _normal(gen, (5, 128), 0.1, 1.0).to(f16)
    d["k_norm"] = _normal(gen, (5, 128), 0.1, 1.0).to(f16)
    d["attn_base"] = _normal(gen, (5, 2, 2, H), 0.5).to(f16)
    d["mlp_base"] = _normal(gen, (5, 2, 2, H), 0.5).to(f16)
    d["rope_draft"] = rope_table(capacity, 128, 1e7, device)
    draft = {k: v for k, v in d.items() if not k.startswith("_")}

    b: dict = {}
    L = 64
    kinds = [1 if i % 4 == 3 else 0 for i in range(L)]
    slots = [kinds[:i].count(kinds[i]) for i in range(L)]
    b["qkv_W"], b["qkv_SW"], qkv_gw = _stack_nvfp4(gen, GDN_LAYERS, CONV_DIM, H)
    b["z_W"], b["z_SW"], z_gw = _stack_nvfp4(gen, GDN_LAYERS, NV * DV, H)
    b["a_W"] = _normal(gen, (GDN_LAYERS, NV, H), 0.3 * H**-0.5).to(f16)
    b["b_W"] = _normal(gen, (GDN_LAYERS, NV, H), H**-0.5).to(f16)
    b["q_W"], b["q_SW"], q_gw = _stack_nvfp4(gen, ATTN_LAYERS, 24 * 2 * HEAD_DIM, H)
    b["k_W"], b["k_SW"], k_gw = _stack_nvfp4(gen, ATTN_LAYERS, KV_HEADS * HEAD_DIM, H)
    b["v_W"], b["v_SW"], v_gw = _stack_nvfp4(gen, ATTN_LAYERS, KV_HEADS * HEAD_DIM, H)
    b["mix_W"], b["mix_SW"], mix_gw = _stack_nvfp4(gen, L, H, NV * DV)
    b["gate_W"], b["gate_SW"], gate_gw = _stack_nvfp4(gen, L, 17408, H)
    b["up_W"], b["up_SW"], up_gw = _stack_nvfp4(gen, L, 17408, H)
    b["down_W"], b["down_SW"], down_gw = _stack_nvfp4(gen, L, H, 17408)
    b["lm_W"], b["lm_SW"], base_head_gw = _head(gen, HEAD_VOCAB, H, 4.0 * H**-0.5)
    b["embedding"] = draft["embedding"]
    b["norm_in"] = (1.0 + _normal(gen, (L, H), 0.05)).to(f16)
    b["norm_post"] = (1.0 + _normal(gen, (L, H), 0.05)).to(f16)
    b["final_norm"] = (1.0 + _normal(gen, (H,), 0.05)).to(f16)
    b["layer_kind"] = torch.tensor(kinds, dtype=torch.int32, device=device)
    b["layer_slot"] = torch.tensor(slots, dtype=torch.int32, device=device)
    gx, gw = [], []
    for i in range(L):
        scale = 2.0 ** -(i % 3)
        s = slots[i]
        n1 = (q_gw[s], k_gw[s], v_gw[s]) if kinds[i] else (qkv_gw[s], z_gw[s], 1.0)
        gx.append([RANDOM_G_X * BASE_GX[v] * scale for v in range(3)]
                  + [RANDOM_G_X * BASE_LATER_GX[j] * scale for j in range(4)] + [1.0] * (gx_width[1] - 7))  # fmt: skip
        gw.append(
            list(n1)
            + [mix_gw[i], gate_gw[i], up_gw[i], down_gw[i]]
            + [1.0] * (gx_width[1] - 7)
        )
    gx.append([RANDOM_G_X] + [1.0] * (gx_width[1] - 1))
    gw.append([base_head_gw] + [1.0] * (gx_width[1] - 1))
    b["layer_gx"] = torch.tensor(gx, dtype=torch.float32, device=device)
    b["layer_gw"] = torch.tensor(gw, dtype=torch.float32, device=device)
    b["tap_mask"] = torch.tensor([sum(1 << t for t, l in enumerate(TAPS) if l == i) for i in range(L)],
                                 dtype=torch.int32, device=device)  # fmt: skip
    b["conv_w"] = _normal(gen, (GDN_LAYERS, CONV_DIM, CONV_WIDTH), 0.5).to(f16)
    b["a_log"] = (
        torch.log(
            torch.rand((GDN_LAYERS, NV), generator=gen, device=device) * 15.0 + 1.0
        )
        .to(torch.bfloat16)
        .float()
    )
    dt = (
        torch.rand((GDN_LAYERS, NV), generator=gen, device=device) * (1e-1 - 1e-3)
        + 1e-3
    )
    b["dt_bias"] = torch.log(torch.expm1(dt)).to(f16)
    b["gdn_norm"] = _normal(gen, (GDN_LAYERS, DV), 0.1, 1.0).to(f16)
    b["q_norm"] = (1.0 + _normal(gen, (ATTN_LAYERS, HEAD_DIM), 0.05)).to(f16)
    b["k_norm"] = (1.0 + _normal(gen, (ATTN_LAYERS, HEAD_DIM), 0.05)).to(f16)
    b["rope_base"] = rope_table(capacity, 64, 1e7, device)
    codebooks = {
        "pred_codebook": (
            torch.randn((HEAD_VOCAB, RANK), generator=gen, device=device) * 0.25
        ).half(),
        "succ_codebook": (
            torch.randn((HEAD_VOCAB, RANK), generator=gen, device=device) * 0.25
        ).half(),
    }
    if writing_base_layers is not None:
        for name in ("mix_W", "down_W"):
            b[name][writing_base_layers:] = 0
    if writing_draft_layers is not None:
        for name in ("o_W", "down_W"):
            draft[name][writing_draft_layers:] = 0
    return draft, b, codebooks


def make_state(*, capacity: int, base_len: int, accepted: int, vocab: int = HEAD_VOCAB, seed: int = 0,
               device="cuda") -> dict:  # fmt: skip
    """A committed state of ``base_len`` positions whose last round accepted
    ``accepted`` rows: random K / V below ``base_len`` (NaN past it), random
    GDN states and conv windows, the draft ring's slots of the committed
    positions before the accepted rows random (NaN elsewhere), the accepted
    rows' taps random (NaN past them) and a random anchor."""
    gen = torch.Generator(device=device).manual_seed(1000 + seed)
    nan = torch.tensor(0x7E00, dtype=torch.int16).view(torch.float16).item()
    kv = torch.full(
        (ATTN_LAYERS, 2, KV_HEADS, capacity, HEAD_DIM),
        nan,
        dtype=torch.float16,
        device=device,
    )
    kv[:, :, :, :base_len] = torch.randn(
        (ATTN_LAYERS, 2, KV_HEADS, base_len, HEAD_DIM), generator=gen, device=device
    ).half()
    ring = torch.full((5, 2, 8, WINDOW, 128), nan, dtype=torch.float16, device=device)
    slots = (
        torch.arange(max(0, base_len - WINDOW), base_len - accepted, device=device)
        % WINDOW
    )
    ring[:, :, :, slots] = torch.randn(
        (5, 2, 8, slots.numel(), 128), generator=gen, device=device
    ).half()
    taps = torch.full((AMAX, TAP_DIM), nan, dtype=torch.float16, device=device)
    taps[:accepted] = torch.randn(
        (accepted, TAP_DIM), generator=gen, device=device
    ).half()
    i32 = dict(dtype=torch.int32, device=device)
    return {
        "kv_cache": kv,
        "gdn_state": torch.rand((GDN_LAYERS, NV, DK, DV), generator=gen, device=device)
        * 2.0
        - 1.0,
        "conv_state": torch.randn(
            (GDN_LAYERS, CONV_DIM, CONV_WIDTH), generator=gen, device=device
        ).half(),
        "draft_kv": ring,
        "tap_hidden": taps,
        "base_len": torch.tensor([base_len], **i32),
        "accepted_count": torch.tensor([accepted], **i32),
        "anchor_token": torch.randint(
            0, vocab, (1,), generator=gen, device=device, dtype=torch.int32
        ),
    }


# ---------------------------------------------------------------------------
# Prefill and whole reference rounds
# ---------------------------------------------------------------------------


def causal_attention(q, k, v, scale, rows: int = 256):
    """Causal self-attention of a chain: row ``n`` sees keys ``[0, n]``.  ``q``
    f16 ``[P, Hq, D]``; ``k``, ``v`` f16 ``[P, Hkv, D]``.  Blocks of ``rows``
    query rows through :func:`attention` (each row's softmax is independent)."""
    P = q.shape[0]
    out = torch.empty_like(q)
    pos = torch.arange(P, device=q.device)
    for r0 in range(0, P, rows):
        r1 = min(P, r0 + rows)
        mask = pos[None, :r1] <= pos[r0:r1, None]
        out[r0:r1] = attention(q[r0:r1], k[:r1], v[:r1], mask, scale)
    return out


def gdn_scan(S, kn, qn, v, gamma, beta):
    """The gated delta rule over a chain from the float32 state ``S [nv, dk,
    dv]``: per row ``S = gamma S``, ``w = fl32(S^T kn)``, ``S += kn (x) (v - w)
    beta``, ``o = S^T qn`` (float64 dots rounded once).  ``kn``, ``qn`` f32
    ``[P, nv, dk]``, ``v`` f32 ``[P, nv, dv]``, ``gamma``, ``beta`` f32 ``[P,
    nv]``.  Returns ``o`` f32 ``[P, nv, dv]`` and the final state."""
    o = torch.empty(
        (kn.shape[0],) + S.shape[:1] + S.shape[2:], dtype=torch.float32, device=S.device
    )
    for n in range(kn.shape[0]):
        S = gdn_step(S, kn[n], v[n], gamma[n], beta[n])
        o[n] = fl32(torch.einsum("hkv,hk->hv", S.double(), qn[n].double()))
    return o, S


def prefill_reference(
    base: dict, draft: dict, state: dict, prompt_ids, capture: dict | None = None
) -> dict:
    """The prefill of ``prompt_ids`` (``P`` tokens) on the round's buffers, in
    place: the base layers over the prompt as one causal chain at positions
    ``0 .. P-1`` from zero GDN states and conv windows, then the draft's ring.

    ``base`` / ``draft`` are keyed as :func:`flashinfer.cake_ddtree_round.base_spec`
    / ``draft_spec`` (f16 buffers as float16 tensors), ``state`` as
    ``state_spec``; ``1 <= P <= capacity - 8``.  Writes:

    - ``kv_cache[a, :, :, :P]``: K after the q/k norm and RoPE, V raw;
    - ``gdn_state``: every GDN slot's final state (float32 ``[hv][k][v]``);
    - ``conv_state``: every GDN slot's last four raw ``qkv`` rows, the oldest in
      column 0, zeros in front when ``P < 4``;
    - ``base_len = P``, ``anchor_token`` = greedy argmax of row ``P - 1``'s
      logits (ties to the smaller id);
    - with ``A0 = min(P, 16)``: ``tap_hidden[:A0]`` = the taps of rows
      ``[P - A0, P)``, ``accepted_count = A0``, and the draft ring slots ``p %
      2048`` of ``p`` in ``[max(0, P - A0 - 2048), P - A0)``: K / V of the
      delta rows ``RMS_P(fc(taps[p]), hidden_norm)`` per draft layer.

    Every other byte of ``state`` is left as it is.  Float32 arithmetic as
    :func:`verify_reference` (the GDN dots in float64, rounded once; the draft
    fc in float32).  Returns ``taps`` (all ``P`` rows), ``logits`` (row ``P -
    1``), ``margin`` (top-1 minus top-2 logit), ``A0``, ``lo`` and the written
    ring ``slots``.  With ``capture`` (a dict keyed by layer
    indices), each listed layer's mixer output (the gated attention or GDN
    output, the ``mix`` projection's input, f16 ``[P, 6144]``) is stored there."""
    kv = state["kv_cache"]
    dev = kv.device
    C = kv.shape[3]
    tok = torch.as_tensor(prompt_ids, device=dev).long().flatten()
    P = int(tok.numel())
    if not 1 <= P <= C - 8:
        raise ValueError(f"need 1 <= P <= capacity - 8, got P={P}, capacity={C}")
    kind, slot = base["layer_kind"].tolist(), base["layer_slot"].tolist()
    gx, gw = base["layer_gx"].tolist(), base["layer_gw"].tolist()
    masks = base["tap_mask"].tolist()
    LB = len(kind)
    state["gdn_state"].zero_()
    state["conv_state"].zero_()
    tab = base["rope_base"][:P][:, None, :]
    x = base["embedding"][tok]
    taps = torch.zeros((P, TAP_DIM), dtype=torch.float16, device=dev)
    rep = NV // NK
    for layer in range(LB):
        y = rms_u(x, base["norm_in"][layer])
        g, s = gx[layer], gw[layer]
        if kind[layer] == 1:
            a = slot[layer]
            qg = w4a4(y, base["q_W"][a], base["q_SW"][a], g[0], s[0]).view(
                P, -1, 2 * HEAD_DIM
            )
            q, gate = qg[..., :HEAD_DIM], qg[..., HEAD_DIM:]
            k = w4a4(y, base["k_W"][a], base["k_SW"][a], g[1], s[1]).view(
                P, KV_HEADS, HEAD_DIM
            )
            v = w4a4(y, base["v_W"][a], base["v_SW"][a], g[2], s[2]).view(
                P, KV_HEADS, HEAD_DIM
            )
            q = apply_rope(rms_u(q, base["q_norm"][a]), tab)
            k = apply_rope(rms_u(k, base["k_norm"][a]), tab)
            kv[a, 0, :, :P] = k.transpose(0, 1)
            kv[a, 1, :, :P] = v.transpose(0, 1)
            o = causal_attention(q, k, v, HEAD_DIM**-0.5)
            mx = fl16(o.float() * fl16(sigmoid(gate)).float()).reshape(P, -1)
            del qg, q, gate, k, v, o
        else:
            gs = slot[layer]
            qkv = w4a4(y, base["qkv_W"][gs], base["qkv_SW"][gs], g[0], s[0])
            z = w4a4(y, base["z_W"][gs], base["z_SW"][gs], g[1], s[1]).view(P, NV, DV)
            av = f16_linear(y, base["a_W"][gs])
            bv = f16_linear(y, base["b_W"][gs])
            src = torch.cat([state["conv_state"][gs].T, qkv], dim=0)  # zeros in front
            win = src.unfold(0, CONV_WIDTH, 1)[1:]  # [P, conv_dim, 4]: rows n-3 .. n
            c = fl16((win.float() * base["conv_w"][gs][None].float()).sum(-1))
            state["conv_state"][gs] = src[-CONV_WIDTH:].T
            u = fl16(silu(c))
            qh = u[:, : NK * DK].view(P, NK, DK)
            kh = u[:, NK * DK : 2 * NK * DK].view(P, NK, DK)
            vh = u[:, 2 * NK * DK :].view(P, NV, DV)
            kn = kh.float() / torch.sqrt((kh.float() ** 2).sum(-1, keepdim=True) + EPS)
            qn = (qh.float() / torch.sqrt((qh.float() ** 2).sum(-1, keepdim=True) + EPS)
                  * _py_fl32(DK**-0.5))  # fmt: skip
            logG = (-torch.exp(base["a_log"][gs].float())) * softplus(
                av.float() + base["dt_bias"][gs].float()
            )
            gamma, beta = torch.exp(logG), sigmoid(bv)
            o, S = gdn_scan(state["gdn_state"][gs].float(), kn.repeat_interleave(rep, 1),
                            qn.repeat_interleave(rep, 1), vh.float(), gamma, beta)  # fmt: skip
            state["gdn_state"][gs] = S
            mx = fl16(rms_p(fl16(o), base["gdn_norm"][gs]).float() * silu(z)).reshape(
                P, -1
            )
            del qkv, z, av, bv, src, win, c, u, kn, qn, o, S
        if capture is not None and layer in capture:
            capture[layer] = mx.clone()
        mix = w4a4(mx, base["mix_W"][layer], base["mix_SW"][layer], g[3], s[3])
        x = fl16(x.float() + mix.float())
        y2 = rms_u(x, base["norm_post"][layer])
        hgate = w4a4(y2, base["gate_W"][layer], base["gate_SW"][layer], g[4], s[4])
        hup = w4a4(y2, base["up_W"][layer], base["up_SW"][layer], g[5], s[5])
        h = fl16(fl16(silu(hgate)).float() * hup.float())
        del hgate, hup
        down = w4a4(h, base["down_W"][layer], base["down_SW"][layer], g[6], s[6])
        x = fl16(x.float() + down.float())
        for t in range(5):
            if masks[layer] >> t & 1:
                taps[:, t * HIDDEN : (t + 1) * HIDDEN] = x
    hn = rms_u(x[-1:], base["final_norm"])
    logits = w4a4(
        hn, base["lm_W"], base["lm_SW"], gx[LB][0], gw[LB][0], out=torch.float32
    )[0]
    ids = torch.arange(logits.shape[-1], device=dev)
    anchor = int(torch.where(logits == logits.max(), ids, logits.shape[-1]).min())
    top2 = torch.topk(logits, 2).values
    i32 = dict(dtype=torch.int32, device=dev)
    state["base_len"].copy_(torch.tensor([P], **i32))
    state["anchor_token"].copy_(torch.tensor([anchor], **i32))
    # Draft ring and taps.
    A0 = min(P, AMAX)
    lo = max(0, P - A0 - WINDOW)
    slots = torch.arange(lo, P - A0, device=dev) % WINDOW
    if lo < P - A0:
        dgx, dgw = draft["layer_gx"].tolist(), draft["layer_gw"].tolist()
        n = P - A0 - lo
        delta = rms_p(
            taps[lo : P - A0].float() @ draft["fc_W"].float().T, draft["hidden_norm"]
        )
        dtab = draft["rope_draft"][lo : P - A0][:, None, :]
        for layer in range(draft["k_W"].shape[0]):
            g, s = dgx[layer], dgw[layer]
            kd = w4a4(
                delta, draft["k_W"][layer], draft["k_SW"][layer], g[2], s[2]
            ).view(n, 8, 128)
            kd = apply_rope(rms_p(kd, draft["k_norm"][layer]), dtab)
            vd = w4a4(
                delta, draft["v_W"][layer], draft["v_SW"][layer], g[3], s[3]
            ).view(n, 8, 128)
            state["draft_kv"][layer, 0][:, slots] = kd.transpose(0, 1)
            state["draft_kv"][layer, 1][:, slots] = vd.transpose(0, 1)
    state["tap_hidden"][:A0] = taps[P - A0 : P]
    state["accepted_count"].copy_(torch.tensor([A0], **i32))
    return dict(taps=taps, logits=logits, margin=float(top2[0] - top2[1]), A0=A0, lo=lo,
                slots=slots, anchor=anchor)  # fmt: skip


def reference_round(draft: dict, base: dict, codebooks: dict, state: dict, *, n_tree: int,
                    mask_token: int, logit_mult: float = 1.0, logit_softcap: float = 0.0) -> dict:  # fmt: skip
    """One whole round in the float32 reference, in place on ``state``: the
    draft (:func:`draft_reference`), the tree build of its outputs, the verify
    of that tree and the greedy accept / commit.  Returns the emitted
    ``tokens`` (the accepted rows' argmax, the last one the next anchor), the
    reference ``margin`` (top-1 minus top-2 logit) of each accepted row and
    the tree size."""
    d = draft_reference(draft, state, mask_token=mask_token, logit_mult=logit_mult,
                        logit_softcap=logit_softcap)  # fmt: skip
    bl = int(state["base_len"][0])
    t = tree_build(d["support_ids"], d["unary_values"], d["z16"], int(state["anchor_token"][0]), bl,
                   codebooks["pred_codebook"], codebooks["succ_codebook"], n_tree, 4)  # fmt: skip
    vc = t.valid_count
    tree = dict(
        node_token=t.node_token, node_parent=t.node_parent, verify_pos=t.verify_pos
    )
    v = verify_reference(base, state, tree, vc)
    dev = state["kv_cache"].device
    f16 = dict(dtype=torch.float16, device=dev)
    kv_tree = torch.zeros((ATTN_LAYERS, 2, KV_HEADS, NMAX, HEAD_DIM), **f16)
    for a, (k, vv) in v["kv_tree"].items():
        kv_tree[a, 0, :, :vc] = k.transpose(0, 1)
        kv_tree[a, 1, :, :vc] = vv.transpose(0, 1)
    conv_x = torch.zeros((GDN_LAYERS, NMAX, CONV_DIM), **f16)
    for gs, qkv in v["conv_x_tree"].items():
        conv_x[gs, :vc] = qkv
    stash = dict(
        kNorm=torch.zeros((GDN_LAYERS, NMAX, NK, DK), dtype=torch.float32, device=dev),
        gamma=torch.zeros((GDN_LAYERS, NMAX, NV), dtype=torch.float32, device=dev),
        beta=torch.zeros((GDN_LAYERS, NMAX, NV), dtype=torch.float32, device=dev),
        v=torch.zeros((GDN_LAYERS, NMAX, NV, DV), **f16),
    )
    for gs, st in v["stash"].items():
        for f in stash:
            stash[f][gs, :vc] = st[f].to(stash[f].dtype)
    tap_tree = torch.zeros((NMAX, TAP_DIM), **f16)
    tap_tree[:vc] = v["tap_tree"]
    argmax = torch.zeros((NMAX,), dtype=torch.int32, device=dev)
    argmax[:vc] = v["node_argmax"]
    c = tree_accept(t.node_token, t.node_parent, argmax, vc, tap_tree, kv_tree, stash, conv_x,
                    state["kv_cache"], state["gdn_state"], state["conv_state"], state["tap_hidden"], bl)  # fmt: skip
    A = int(c["accepted_count"][0])
    for k in (
        "kv_cache",
        "gdn_state",
        "conv_state",
        "tap_hidden",
        "base_len",
        "accepted_count",
        "anchor_token",
    ):
        state[k].copy_(c[k])
    state["draft_kv"].copy_(d["draft_kv"])
    idx = c["accept_idx"][:A].long()
    return dict(
        tokens=c["out_tokens"][:A].tolist(),
        margin=v["margin"][idx].tolist(),
        valid_count=vc,
    )


def unpack_stash(cells: torch.Tensor) -> dict:
    o1, o2, o3 = 4 * NK * DK, 4 * NK * DK + 4 * NV, 4 * NK * DK + 8 * NV
    lead = cells.shape[:-1]
    c = cells.contiguous()
    return dict(
        kNorm=c[..., :o1].contiguous().view(torch.float32).reshape(*lead, NK, DK),
        gamma=c[..., o1:o2].contiguous().view(torch.float32),
        beta=c[..., o2:o3].contiguous().view(torch.float32),
        v=c[..., o3 : o3 + 2 * NV * DV]
        .contiguous()
        .view(torch.float16)
        .reshape(*lead, NV, DV),
    )


def rel_err(y: torch.Tensor, r: torch.Tensor) -> float:
    """``max |y - r| / max |r|`` over finite reference values."""
    y, r = y.float(), r.float()
    ok = torch.isfinite(r)
    den = float(r[ok].abs().max()) if bool(ok.any()) else 1.0
    return (
        float((y[ok] - r[ok]).abs().max()) / max(den, 1e-30) if bool(ok.any()) else 0.0
    )


def rms_rel_err(y: torch.Tensor, r: torch.Tensor) -> float:
    """``||y - r|| / ||r||`` over finite reference values."""
    y, r = y.float(), r.float()
    ok = torch.isfinite(r)
    return float((y[ok] - r[ok]).norm() / r[ok].norm().clamp_min(1e-30))
