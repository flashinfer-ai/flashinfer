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

"""Self-contained Triton kernels for the experimental SM12x GDP prefill.

Chunked Gated DeltaProduct (GDP) forward over packed varlen (THD) sequences.
The chunked formulation and the 64-row chunking follow the flash-linear-attention
(FLA, MIT) gated delta product algorithm; nothing here imports FLA.

Layouts (no batch dimension: packed THD):
  q          [T, H, K]        bf16/fp16, real-token rows
  k, v       [T*n, H, K/V]    bf16/fp16, expanded sub-token rows
  g          [T, H]           base-2 chunk-local cumsum of log(alpha), fp32
  g_sub      [T*n, H]         base-2 chunk-local cumsum of the interleaved gate
  beta       [T*n, H]         fp32 update gate
  A          [T*n, H, 64]     strictly-lower intra-chunk beta*K*K^T*decay, fp32
  M          [T*n, H, 64]     (I + A)^{-1}, fp32
  w, u       [T*n, H, K/V]    WY factors, fp32
  h          [NT_real, H, K, V] chunk-start state (real-token chunks), fp32
  v_new      [T*n, H, V]      chunk-local corrected values, fp32
  ht         [N, H, K, V]     final state, fp32
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BT = 64
RCP_LN2 = tl.constexpr(1.4426950408889634)
L2NORM_EPS = tl.constexpr(1e-6)


@triton.jit
def _exp2(x):
    return tl.math.exp2(x.to(tl.float32))


# ---------------------------------------------------------------------------
# 1. per-chunk cumulative log2 decay over the real tokens
# ---------------------------------------------------------------------------
@triton.jit
def _local_cumsum_kernel(
    g_ptr,
    o_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    o_t = i_c * BT + tl.arange(0, BT)
    m_t = o_t < (eos - bos)
    base = (bos + o_t) * H + i_h
    b_s = tl.load(g_ptr + base, mask=m_t, other=0.0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0) * RCP_LN2
    tl.store(o_ptr + base, b_o, mask=m_t)


def local_cumsum(g, cu_seqlens, chunk_indices, H):
    """[T, H] log decay -> [T, H] float32 base-2 per-chunk cumsum."""
    out = torch.empty((g.shape[0], H), dtype=torch.float32, device=g.device)
    if chunk_indices.shape[0] > 0:
        _local_cumsum_kernel[(chunk_indices.shape[0], H)](
            g, out, cu_seqlens, chunk_indices, H=H, BT=BT, num_warps=4
        )
    return out


# ---------------------------------------------------------------------------
# 2. A = tril(beta * K K^T * exp2(g_i - g_j), -1) per 64-row sub-token chunk
# ---------------------------------------------------------------------------
@triton.jit
def _kkt_kernel(
    k_ptr,
    g_ptr,
    beta_ptr,
    A_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    T = eos - bos
    o_t = i_c * BT + tl.arange(0, BT)
    m_t = o_t < T
    row1 = (bos + o_t) * H + i_h
    row = row1[:, None]
    b_beta = tl.load(beta_ptr + row1, mask=m_t, other=0.0).to(tl.float32)
    b_g = tl.load(g_ptr + row1, mask=m_t, other=0.0).to(tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        b_k = tl.load(
            k_ptr + row * K + o_k[None, :],
            mask=m_t[:, None] & (o_k[None, :] < K),
            other=0.0,
        )
        b_A = tl.dot(b_k, tl.trans(b_k), b_A)
    b_A = b_A * _exp2(b_g[:, None] - b_g[None, :])
    b_A = b_A * b_beta[:, None]
    m_A = (o_t[:, None] > o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_A = tl.where(m_A, b_A, 0.0)
    p_A = A_ptr + row * BT + tl.arange(0, BT)[None, :]
    tl.store(p_A, b_A, mask=m_t[:, None])


def scaled_dot_kkt(k, g_sub, beta, cu_seqlens_sub, chunk_indices_sub, H, K):
    T = k.shape[0]
    A = torch.empty((T, H, BT), dtype=torch.float32, device=k.device)
    if chunk_indices_sub.shape[0] > 0:
        _kkt_kernel[(chunk_indices_sub.shape[0], H)](
            k,
            g_sub,
            beta,
            A,
            cu_seqlens_sub,
            chunk_indices_sub,
            H=H,
            K=K,
            BT=BT,
            BK=64,
            num_warps=4,
        )
    return A


# ---------------------------------------------------------------------------
# 3. Invert the two diagonal halves of I + A, then form the lower left block.
# ---------------------------------------------------------------------------
@triton.jit
def _inv32(neg_a):
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 32)[None, :]
    inv = tl.where(r == c, 1.0, 0.0) + tl.where(
        ((r >> 1) == (c >> 1)) & (r > c), neg_a, 0.0
    )
    for level in tl.static_range(1, 5):
        diagonal = (r >> (level + 1)) == (c >> (level + 1))
        lower = ((r >> level) & 1) == 1
        left = ((c >> level) & 1) == 0
        edge = tl.where(diagonal & lower & left, neg_a, 0.0)
        inv = tl.dot(
            tl.dot(inv, edge, input_precision="tf32x3"),
            inv,
            inv,
            input_precision="tf32x3",
        )
    return inv


@triton.jit
def _solve_tril_kernel(
    A_ptr,
    M_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    rows = bos + i_c * 64 + tl.arange(0, 32)
    first = rows[:, None] < eos
    second = rows[:, None] + 32 < eos
    top = ((rows * H + i_h) * 64)[:, None] + tl.arange(0, 32)[None, :]
    bottom = top + (32 * H * 64)
    a00 = -tl.load(A_ptr + top, mask=first, other=0.0).to(tl.float32)
    a11 = -tl.load(A_ptr + bottom + 32, mask=second, other=0.0).to(tl.float32)
    a10 = -tl.load(A_ptr + bottom, mask=second, other=0.0).to(tl.float32)
    # For [[L, 0], [B, R]], the inverse has a single off-diagonal
    # block -R^{-1} B L^{-1}. Keep the original order of the two dots.
    m00 = _inv32(a00)
    m11 = _inv32(a11)
    m10 = tl.dot(
        tl.dot(m11, a10, input_precision="tf32x3"), m00, input_precision="tf32x3"
    )
    tl.store(M_ptr + top, m00, mask=first)
    tl.store(M_ptr + top + 32, tl.full((32, 32), 0.0, tl.float32), mask=first)
    tl.store(M_ptr + bottom, m10, mask=second)
    tl.store(M_ptr + bottom + 32, m11, mask=second)


def solve_tril(A, cu_seqlens_sub, chunk_indices_sub, H, out_dtype):
    M = torch.empty(A.shape, dtype=out_dtype, device=A.device)
    if chunk_indices_sub.shape[0] > 0:
        _solve_tril_kernel[(chunk_indices_sub.shape[0], H)](
            A, M, cu_seqlens_sub, chunk_indices_sub, H=H, num_warps=2
        )
    return M


# ---------------------------------------------------------------------------
# 4. WY factors: u = M @ (beta * v), w = M @ (beta * k * exp2(g_sub))
# ---------------------------------------------------------------------------
@triton.jit
def _wy_kernel(
    k_ptr,
    v_ptr,
    beta_ptr,
    g_ptr,
    M_ptr,
    w_ptr,
    u_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    T = eos - bos
    o_t = i_c * BT + tl.arange(0, BT)
    m_t = o_t < T
    row1 = (bos + o_t) * H + i_h
    row = row1[:, None]
    b_beta = tl.load(beta_ptr + row1, mask=m_t, other=0.0).to(tl.float32)
    p_M = M_ptr + row * BT + tl.arange(0, BT)[None, :]
    b_M = tl.load(p_M, mask=m_t[:, None], other=0.0).to(tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        b_v = tl.load(v_ptr + row * V + o_v[None, :], mask=m_v, other=0.0)
        b_vb = b_v.to(tl.float32) * b_beta[:, None]
        b_u = tl.dot(b_M, b_vb, input_precision="tf32x3")
        p_u = u_ptr + row * V + o_v[None, :]
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)
    b_g = _exp2(tl.load(g_ptr + row1, mask=m_t, other=0.0).to(tl.float32))
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        b_k = tl.load(k_ptr + row * K + o_k[None, :], mask=m_k, other=0.0)
        b_kb = b_k.to(tl.float32) * (b_beta * b_g)[:, None]
        b_w = tl.dot(b_M, b_kb, input_precision="tf32x3")
        p_w = w_ptr + row * K + o_k[None, :]
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def compute_wy(k, v, beta, g_sub, M, cu_seqlens_sub, chunk_indices_sub, H, K, V):
    w = torch.empty((k.shape[0], H, K), dtype=torch.float32, device=k.device)
    u = torch.empty((v.shape[0], H, V), dtype=torch.float32, device=v.device)
    if chunk_indices_sub.shape[0] > 0:
        _wy_kernel[(chunk_indices_sub.shape[0], H)](
            k,
            v,
            beta,
            g_sub,
            M,
            w,
            u,
            cu_seqlens_sub,
            chunk_indices_sub,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=64,
            BV=64,
            num_warps=4,
            num_stages=1,
        )
    return w, u


# ---------------------------------------------------------------------------
# 5. inter-chunk state recurrence over sub-token chunks; h stored at every
#    real-token chunk boundary (i_t % n == 0)
# ---------------------------------------------------------------------------
@triton.jit
def _fwd_h_kernel(
    k_ptr,
    w_ptr,
    u_ptr,
    g_ptr,
    v_new_ptr,
    h_ptr,
    h0_ptr,
    ht_ptr,
    cu_seqlens_ptr,
    chunk_offsets_ptr,
    chunk_offsets_sub_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NH: tl.constexpr,
    HAS_H0: tl.constexpr,
    HAS_HT: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_n = i_nh // H
    i_h = i_nh % H
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    T = eos - bos
    # Bound the loop by the host-derived sub-chunk offsets that also size ``h``.
    NT = tl.load(chunk_offsets_sub_ptr + i_n + 1).to(tl.int64) - tl.load(
        chunk_offsets_sub_ptr + i_n
    ).to(tl.int64)
    boh = tl.load(chunk_offsets_ptr + i_n).to(tl.int64)
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_h = m_k[:, None] & m_v[None, :]
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if HAS_H0:
        p0 = h0_ptr + ((i_n * H + i_h) * K * V) + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p0, mask=m_h, other=0.0).to(tl.float32)
    for i_t in range(NT):
        if i_t % NH == 0:
            p_h = (
                h_ptr
                + ((boh + i_t // NH) * H + i_h) * K * V
                + o_k[:, None] * V
                + o_v[None, :]
            )
            tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=m_h)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        row1 = (bos + o_t) * H + i_h
        row = row1[:, None]
        p_w = w_ptr + row * K + o_k[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_vn = tl.dot(b_w, b_h, input_precision="tf32x3")
        p_u = u_ptr + row * V + o_v[None, :]
        b_u = tl.load(p_u, mask=m_t[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        b_vn = b_u - b_vn
        p_vn = v_new_ptr + row * V + o_v[None, :]
        tl.store(
            p_vn,
            b_vn.to(p_vn.dtype.element_ty),
            mask=m_t[:, None] & m_v[None, :],
        )
        last = tl.minimum((i_t + 1) * BT, T) - 1
        b_gl = tl.load(g_ptr + (bos + last) * H + i_h).to(tl.float32)
        b_g = tl.load(g_ptr + row1, mask=m_t, other=0.0).to(tl.float32)
        b_vn = b_vn * tl.where(m_t, _exp2(b_gl - b_g), 0.0)[:, None]
        b_h = b_h * _exp2(b_gl)
        p_k = k_ptr + row * K + o_k[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_h = tl.dot(tl.trans(b_k.to(tl.float32)), b_vn, b_h, input_precision="tf32x3")
    if HAS_HT:
        p_ht = ht_ptr + ((i_n * H + i_h) * K * V) + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h, mask=m_h)


def fwd_h(
    k,
    w,
    u,
    g_sub,
    cu_seqlens_sub,
    chunk_offsets,
    chunk_offsets_sub,
    num_chunks,
    num_seqs,
    H,
    K,
    V,
    num_householder,
    h0=None,
    output_final_state=False,
):
    h = torch.empty((num_chunks, H, K, V), dtype=torch.float32, device=k.device)
    v_new = torch.empty_like(u)
    ht = (
        torch.empty((num_seqs, H, K, V), dtype=torch.float32, device=k.device)
        if output_final_state
        else None
    )
    BK = max(16, triton.next_power_of_2(K))
    BV, warps, stages = 32, 4, 1
    # A narrower value tile shortens the serial recurrence for long sequences.
    # Keep the wider tile if the extra programs would need another wave.
    if (
        K == 128
        and V == 64
        and num_householder == 3
        and k.dtype == torch.bfloat16
        and num_seqs > 0
        and num_chunks >= 4 * num_seqs
    ):
        props = torch.cuda.get_device_properties(k.device)
        if props.minor == 0 and num_seqs * H * 4 <= props.multi_processor_count:
            BV, warps, stages = 16, 8, 2
    if num_seqs > 0:
        grid = (num_seqs * H, triton.cdiv(V, BV))
        _fwd_h_kernel[grid](
            k,
            w,
            u,
            g_sub,
            v_new,
            h,
            h0 if h0 is not None else k,
            ht if ht is not None else k,
            cu_seqlens_sub,
            chunk_offsets,
            chunk_offsets_sub,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
            NH=num_householder,
            HAS_H0=h0 is not None,
            HAS_HT=output_final_state,
            num_warps=warps,
            num_stages=stages,
        )
    return h, v_new, ht


# ---------------------------------------------------------------------------
# 6. output over real-token chunks: o = scale * (q @ h * exp2(g))
#    + sum_dp scale * (q @ k_dp^T * causal_mask * exp2(g_i - g_j)) @ v_new_dp
# ---------------------------------------------------------------------------
@triton.jit
def _fwd_o_kernel(
    q_ptr,
    k_ptr,
    v_new_ptr,
    h_ptr,
    g_ptr,
    o_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    chunk_offsets_ptr,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NH: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_v = tl.program_id(2).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    L = eos - bos
    o_t = i_c * BT + tl.arange(0, BT)
    m_t = o_t < L
    row1 = (bos + o_t) * H + i_h
    row = row1[:, None]
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    boh = tl.load(chunk_offsets_ptr + i_n).to(tl.int64)
    h_base = ((boh + i_c) * H + i_h) * K * V
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        kk = i_k * BK + o_k
        m_k = kk < K
        b_q = tl.load(
            q_ptr + row * K + kk[None, :],
            mask=m_t[:, None] & m_k[None, :],
            other=0.0,
        )
        b_h = tl.load(
            h_ptr + h_base + kk[:, None] * V + o_v[None, :],
            mask=m_k[:, None] & m_v[None, :],
            other=0.0,
        )
        b_o = tl.dot(b_q.to(tl.float32), b_h, b_o, input_precision="tf32x3")
    b_g = tl.load(g_ptr + row1, mask=m_t, other=0.0).to(tl.float32)
    m_causal = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_m = tl.where(m_causal, _exp2(b_g[:, None] - b_g[None, :]), 0.0) * scale
    # A finite incoming state can overflow q @ h. On reset, discard that
    # contribution (inf * 0 is NaN) before adding the current chunk's updates.
    b_decay = _exp2(b_g)
    b_o = tl.where(b_decay[:, None] == 0.0, 0.0, b_o * (b_decay * scale)[:, None])
    sub_bos = bos * NH
    for i_dp in range(NH):
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            kk = i_k * BK + o_k
            m_k = kk < K
            b_q = tl.load(
                q_ptr + row * K + kk[None, :],
                mask=m_t[:, None] & m_k[None, :],
                other=0.0,
            )
            krow = sub_bos + o_t * NH + i_dp
            b_k = tl.load(
                k_ptr + (krow[None, :] * H + i_h) * K + kk[:, None],
                mask=m_k[:, None] & m_t[None, :],
                other=0.0,
            )
            b_A = tl.dot(b_q, b_k, b_A)
        b_A = b_A * b_m
        vrow = sub_bos + o_t * NH + i_dp
        b_v = tl.load(
            v_new_ptr + ((vrow * H + i_h)[:, None]) * V + o_v[None, :],
            mask=m_t[:, None] & m_v[None, :],
            other=0.0,
        )
        b_o = tl.dot(b_A, b_v.to(tl.float32), b_o, input_precision="tf32x3")
    p_o = o_ptr + row * V + o_v[None, :]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def fwd_o(
    q,
    k,
    v_new,
    h,
    g_real,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    scale,
    H,
    K,
    V,
    num_householder,
    out=None,
):
    if out is None:
        out = torch.empty((q.shape[0], H, V), dtype=v_new.dtype, device=v_new.device)
    if chunk_indices.shape[0] > 0:
        BV = 64
        grid = (chunk_indices.shape[0], H, triton.cdiv(V, BV))
        _fwd_o_kernel[grid](
            q,
            k,
            v_new,
            h,
            g_real,
            out,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            scale,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=64,
            BV=BV,
            NH=num_householder,
            num_warps=4,
            num_stages=1,
        )
    return out


# ---------------------------------------------------------------------------
# 7. row-wise q/k L2 normalization (same eps as FLA's reference)
# ---------------------------------------------------------------------------
@triton.jit
def _l2norm_kernel(
    x_ptr,
    y_ptr,
    K: tl.constexpr,
    BK: tl.constexpr,
):
    i_r = tl.program_id(0).to(tl.int64)
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    b_x = tl.load(x_ptr + i_r * K + o_k, mask=m_k, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(b_x * b_x) + L2NORM_EPS)
    p_y = y_ptr + i_r * K + o_k
    tl.store(p_y, (b_x * rstd).to(p_y.dtype.element_ty), mask=m_k)


def l2norm_rows(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    n_rows = x.numel() // x.shape[-1]
    if n_rows > 0:
        BK = max(16, triton.next_power_of_2(x.shape[-1]))
        _l2norm_kernel[(n_rows,)](x, y, K=x.shape[-1], BK=BK, num_warps=4)
    return y


# ---------------------------------------------------------------------------
# 8. state-pool scatter (final state [N,H,K,V] fp32 -> pool [P,H,V,K] dtype)
# ---------------------------------------------------------------------------
@triton.jit
def _scatter_state_kernel(
    src_ptr,
    dst_ptr,
    slots_ptr,
    pool_size,
    ss0,
    ss1,
    ss2,
    ss3,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    i_b = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + i_n).to(tl.int64)
    o = i_b * BLOCK + tl.arange(0, BLOCK)
    M = H * K * V
    m_o = o < M
    b_s = tl.load(src_ptr + i_n * M + o, mask=m_o, other=0.0)
    h = o // (K * V)
    rem = o % (K * V)
    kk = rem // V
    vv = rem % V
    dst_idx = slot * ss0 + h * ss1 + vv * ss2 + kk * ss3
    p_dst = dst_ptr + dst_idx
    tl.store(
        p_dst,
        b_s.to(p_dst.dtype.element_ty),
        mask=m_o & (slot >= 0) & (slot < pool_size),
    )


def scatter_state(src, dst, slots, H, K, V):
    """Write ``src`` [N, H, K, V] fp32 into ``dst`` [P, H, V, K] pool slots."""
    n = src.shape[0]
    if n == 0:
        return
    pool_size = dst.shape[0]
    BLOCK = 1024
    grid = (n, triton.cdiv(H * K * V, BLOCK))
    _scatter_state_kernel[grid](
        src,
        dst,
        slots,
        pool_size,
        dst.stride(0),
        dst.stride(1),
        dst.stride(2),
        dst.stride(3),
        H=H,
        K=K,
        V=V,
        BLOCK=BLOCK,
        num_warps=4,
    )
