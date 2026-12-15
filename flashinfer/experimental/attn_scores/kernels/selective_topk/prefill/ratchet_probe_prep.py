# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Milestone M1: Zero-spill GPU Q_probe preparation, k_norm precompute, and W2 online
auto-gate for SMEM-Compact K2 exact pruning in RatchetTopK (Blackwell SM100).

All runtime stages are 100% device-side (zero host synchronization) and CUDA Graph
capturable. Every constructed upper bound is strictly certified with outward FP32
rounding and defensive NaN/Inf/negative-scale fallbacks (0 silent error).
"""

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


# Device-side gate mode codes stored in d_gate_mode[0] (Int32).
GATE_DENSE = 0
GATE_PRUNE_S16 = 1
GATE_PRUNE_S20 = 2
GATE_PRUNE_S8 = 3
GATE_PRUNE_S12 = 4
GATE_PRUNE_S24 = 5
GATE_PRUNE_S28 = 6
GATE_PRUNE_S32 = 7

# Size of device-side gate stats buffer (Int32):
#   [0]: W2 gate surviving subgroup-keys
#   [1]: W2 gate visible subgroup-keys
#   [2]: n_pos sampled positive weights
#   [3]: n_pos sampled total weights
GATE_STATS_LEN = 8


def exact_stage1_umma_shape(num_slots: int, group_size: int = 4) -> Tuple[int, int, float]:
    """Return (block_q_macro, umma_n, umma_eff) aligned to group_size and <= 256."""
    if num_slots <= 0 or group_size <= 0 or num_slots * group_size > 256:
        raise ValueError(f"Invalid SM100 Stage-1 shape: S={num_slots}, g={group_size}")
    max_subgroups = 256 // (num_slots * group_size)
    block_q = max_subgroups * group_size
    umma_n = block_q * num_slots
    return block_q, umma_n, umma_n / 256.0


def stage1_cost_ratio(heads: int, num_slots: int, group_size: int = 4) -> float:
    """Calibrated B200 SM100 Stage-1 cost fraction relative to dense K2."""
    _, _, umma_eff = exact_stage1_umma_shape(num_slots, group_size)
    return (num_slots / float(heads)) / umma_eff * 1.12


def default_gate_mode_id(heads: int, num_slots: int) -> int:
    """Map (heads, num_slots) to canonical device gate-mode ID."""
    if heads == 64:
        if num_slots == 16:
            return GATE_PRUNE_S16
        if num_slots == 20:
            return GATE_PRUNE_S20
        if num_slots == 24:
            return GATE_PRUNE_S24
        if num_slots == 28:
            return GATE_PRUNE_S28
        if num_slots == 32:
            return GATE_PRUNE_S32
    elif heads == 32:
        if num_slots == 8:
            return GATE_PRUNE_S8
        if num_slots == 12:
            return GATE_PRUNE_S12
        if num_slots == 16:
            return GATE_PRUNE_S16
    raise ValueError(f"Unsupported (heads={heads}, num_slots={num_slots}) for SMEM-Compact K2")


def validate_probe_config(heads: int, num_slots: int, num_neg_dirs: int) -> int:
    """Validate (heads, num_slots, num_neg_dirs) and return m_raw (raw positive singletons).

    num_neg_dirs:
      - 1: fixed L=1 negative direction (m_raw = num_slots - 3)
      - 2: fixed L=2 negative directions (m_raw = num_slots - 5)
      - 0: per-row adaptive L in {1, 2} (requires num_slots - 5 >= 1; returns m_raw_l1 = num_slots - 3)
    """
    if heads not in (32, 64):
        raise ValueError(f"SMEM-Compact K2 supports heads in (32, 64); got {heads}")
    if num_neg_dirs not in (0, 1, 2):
        raise ValueError(f"num_neg_dirs must be 0 (auto), 1, or 2; got {num_neg_dirs}")
    eff_l = 1 if num_neg_dirs == 0 else num_neg_dirs
    m_raw = num_slots - 1 - 2 * eff_l
    min_raw_check = (num_slots - 5) if num_neg_dirs == 0 else m_raw
    if min_raw_check < 1 or num_slots >= heads:
        raise ValueError(
            f"Invalid slot allocation: heads={heads}, num_slots={num_slots}, "
            f"num_neg_dirs={num_neg_dirs} -> m_raw={m_raw}"
        )
    return m_raw


if _HAS_TRITON:

    @triton.jit
    def _retained_prefix_samples_kernel(Bank, Starts, Ends, Prefix, Uniform, Gate, Out,
                                        M, N, ROW_STRIDE: tl.constexpr, BANK_SPAN: tl.constexpr,
                                        TOP: tl.constexpr, BANKS: tl.constexpr, BLOCK_ROWS: tl.constexpr):
        if tl.load(Gate) == 0:
            return
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        j = tl.arange(0, 16)
        rank = (j * TOP) // 16 + TOP // 32
        take = TOP // BANKS
        offset = 8 + (rank // take) * BANK_SPAN + rank % take
        packed = tl.load(Bank + rows[:, None].to(tl.int64) * ROW_STRIDE + offset[None, :],
                         mask=rows[:, None] < M, other=-1)
        key = (packed & 0xffffffff).to(tl.int64)
        start = tl.load(Starts + rows, mask=rows < M, other=0)
        end = tl.load(Ends + rows, mask=rows < M, other=0)
        valid = (key < N) & (key >= start[:, None]) & (key < end[:, None])
        seen = tl.load(Prefix + key // 256, mask=valid, other=0)
        even = tl.load(Uniform + 2 * j)
        fallback = tl.load(Uniform + 2 * j + 1)
        dest = Out + rows[:, None] * 32 + 2 * j[None, :]
        tl.store(dest, even[None, :], mask=rows[:, None] < M)
        tl.store(dest + 1, tl.where(valid & (seen != 0), key.to(tl.int32), fallback[None, :]),
                 mask=rows[:, None] < M)

    @triton.jit
    def _pack_h32_probe_slots(Q, W, P, V, G1, G2, M: tl.constexpr, S: tl.constexpr):
        # Both S16 gates are zero when the width selector chooses S8 or dense.
        if (tl.load(G1) | tl.load(G2)) != 0:
            group = tl.program_id(0)
            first = tl.program_id(1) * 4
            item = tl.arange(0, 16)
            row = group * 4 + (item & 3)
            slot = first + (item >> 2)
            source = row * S + slot
            dest = group * (4 * S) + first * 4 + item
            col = tl.arange(0, 128)
            key = tl.load(Q + source[:, None] * 128 + col[None, :], row[:, None] < M, 0)
            tl.store(P + dest[:, None] * 128 + col[None, :], key)
            tl.store(V + dest, tl.load(W + source, row < M, 0))


    @triton.jit
    def _select_h32_width_kernel(
        SmallMode, SmallL1, SmallL2, SmallStats, Mode, L1, L2, Stats, F32Mode, W2Mode,
        LargeOnly, SMALL_COST: tl.constexpr, S2_COST: tl.constexpr,
    ):
        small_mode = tl.load(SmallMode)
        large_mode = tl.load(Mode)
        # Either arm can be bypassed independently. Preserve a previously prepared W2 plane.
        p_small = tl.load(SmallStats).to(tl.float32) / tl.maximum(1,tl.load(SmallStats+1))
        p_large = tl.load(Stats).to(tl.float32) / tl.maximum(1,tl.load(Stats+1))
        prefer = (small_mode != 0) & (tl.load(W2Mode) == 0) & (
            (large_mode == 0) | (SMALL_COST + S2_COST*p_small < 0.56 + S2_COST*p_large))
        tl.store(LargeOnly,tl.where(prefer,0,large_mode))
        if prefer:
            tl.store(L1,0)
            tl.store(L2,0)
            tl.store(Mode,small_mode)
            tl.store(F32Mode,small_mode.to(tl.float32))
            tl.store(Stats,tl.load(SmallStats))
            tl.store(Stats+1,tl.load(SmallStats+1))
        else:
            tl.store(SmallMode,0)
            tl.store(SmallL1,0)
            tl.store(SmallL2,0)

    @triton.jit
    def _k_norm_fp8_kernel(
        K_ptr,      # [N, 128] float8_e4m3fn
        Out_ptr,    # [N] float32 (outward-rounded Euclidean norm ||k_x||_2)
        N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, 128)
        mask_n = offs_n < N
        k_val = tl.load(
            K_ptr + offs_n[:, None] * 128 + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32).to(tl.float64)
        norm_f64 = tl.sqrt(tl.sum(k_val * k_val, axis=1))
        norm_up = (norm_f64 * (1.0 + 1.0e-6) + tl.where(norm_f64 > 0.0, 1.0e-30, 0.0)).to(
            tl.float32
        )
        tl.store(Out_ptr + offs_n, norm_up, mask=mask_n)

    @triton.jit
    def _k_scale_norm_fp8_kernel(
        K_ptr,        # [N, 128] float8_e4m3fn
        KScale_ptr,   # [N] float32
        KNorm_ptr,    # [N] float32
        KSN_ptr,      # [N, 2] float32 ([k_scale, k_norm])
        Gate_ptr,
        N,
        BLOCK_N: tl.constexpr,
        GATED: tl.constexpr,
    ):
        if GATED:
            if tl.load(Gate_ptr) == 0:
                return
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, 128)
        mask_n = offs_n < N
        k_val = tl.load(
            K_ptr + offs_n[:, None] * 128 + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32).to(tl.float64)
        norm_f64 = tl.sqrt(tl.sum(k_val * k_val, axis=1))
        norm_up = (norm_f64 * (1.0 + 1.0e-6) + tl.where(norm_f64 > 0.0, 1.0e-30, 0.0)).to(
            tl.float32
        )
        scale_val = tl.load(KScale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        bad_k = (
            (scale_val != scale_val)
            | (norm_up != norm_up)
            | (scale_val < 0.0)
            | (scale_val > 1.0e38)
            | (norm_up > 1.0e38)
        )
        # Bake bad_k into packed k_sn[:, 1] = +inf so Pass-1 Probe skips per-tile bad_k branches!
        norm_sn = tl.where(bad_k, float("inf"), norm_up)
        scale_sn = tl.where(bad_k, 1.0, scale_val)
        tl.store(KNorm_ptr + offs_n, norm_up, mask=mask_n)
        tl.store(KSN_ptr + offs_n * 2 + 0, scale_sn, mask=mask_n)
        tl.store(KSN_ptr + offs_n * 2 + 1, norm_sn, mask=mask_n)

    @triton.jit
    def _npos_stratified_1cta_kernel(
        W_ptr,          # [M, H] float32 (or bf16)
        Gate_ptr,       # [1] int32
        Stats_ptr,      # [>=4] int32 (writes sampled_pos to Stats[2], sampled_total to Stats[3])
        M,
        ROW_STRIDE,
        H: tl.constexpr,
        MAX_POS_NUM: tl.constexpr,
        MAX_POS_DEN: tl.constexpr,
        INIT_PRUNE_MODE: tl.constexpr,
        SAMPLE_ROWS: tl.constexpr,
    ):
        """1-CTA atomic-free stratified n_pos gate (~4-6 us): samples 16,384 weights across [0, M).

        For M <= SAMPLE_ROWS, ROW_STRIDE == 1 so 100% of rows are counted exactly.
        For M = 8192, samples 256 (H=64) or 512 (H=32) uniformly strided rows (std err +/- 0.39%),
        reading only 64 KiB in a single lock-free launch with zero global atomics or fences!
        """
        offs_r = tl.arange(0, SAMPLE_ROWS)
        rows = offs_r * ROW_STRIDE
        mask_r = rows < M
        offs_h = tl.arange(0, H)
        w = tl.load(
            W_ptr + rows[:, None] * H + offs_h[None, :],
            mask=mask_r[:, None],
            other=0.0,
        ).to(tl.float32)
        pos_cnt = tl.sum((w > 0.0).to(tl.int32))
        n_valid_rows = tl.sum(mask_r.to(tl.int32))
        total_w = n_valid_rows * H
        bypass = (pos_cnt.to(tl.int64) * MAX_POS_DEN) > (total_w.to(tl.int64) * MAX_POS_NUM)
        mode_val = tl.where(bypass, 0, INIT_PRUNE_MODE).to(tl.int32)
        tl.store(Gate_ptr, mode_val)
        tl.store(Stats_ptr + 2, pos_cnt)
        tl.store(Stats_ptr + 3, total_w)

    @triton.jit
    def _encode_fp8_single_f32(v_f32):
        """Pure-FP32 1D [128] E4M3 encoder (zero FP64 pipe stalls on Blackwell SM100!)."""
        amax = tl.max(tl.abs(v_f32), axis=0)
        unit_f32 = amax / 448.0
        safe_unit = tl.where(unit_f32 > 0.0, unit_f32, 1.0)
        scaled = tl.minimum(448.0, tl.maximum(-448.0, v_f32 / safe_unit))
        q_fp8 = scaled.to(tl.float8e4nv)
        v_hat_f32 = tl.where(unit_f32 > 0.0, q_fp8.to(tl.float32) * unit_f32, 0.0)
        return q_fp8, unit_f32, v_hat_f32

    @triton.jit
    def _compute_merged_pos_bound(q_f32, w_f32, merge_mask, h):
        """Merge positive heads under merge_mask into u + exact TF32/Weyl rho_pos bound."""
        w_merge = tl.where(merge_mask, w_f32, 0.0)
        Q_m = w_merge[:, None] * q_f32
        u_f32 = tl.sum(Q_m, axis=0)

        u_sq = tl.maximum(tl.sum(u_f32 * u_f32, axis=0), 1.0e-30)
        proj = tl.sum(Q_m * u_f32[None, :], axis=1) / u_sq
        proj_pos = tl.where(merge_mask, tl.minimum(1.0, tl.maximum(0.0, proj)), 0.0)
        proj_sum = tl.sum(proj_pos, axis=0)
        m_norms = tl.sqrt(tl.sum(Q_m * Q_m, axis=1))
        m_norm_sum = tl.maximum(tl.sum(m_norms, axis=0), 1.0e-30)
        beta = tl.where(
            proj_sum > 1.0e-6,
            proj_pos / tl.maximum(proj_sum, 1.0e-6),
            tl.where(merge_mask, m_norms / m_norm_sum, 0.0),
        )
        R_f32 = Q_m - beta[:, None] * u_f32[None, :]

        r_norms = tl.sqrt(tl.sum(R_f32 * R_f32, axis=1))
        b_l1 = tl.sum(r_norms, axis=0)

        amax = tl.max(tl.max(tl.abs(R_f32), axis=1), axis=0)
        a_scale = amax / 127.0
        safe_a = tl.where(a_scale > 0.0, a_scale, 1.0)
        scaled = R_f32 / safe_a
        e_i8 = tl.maximum(
            -127.0, tl.minimum(127.0, scaled + tl.where(scaled >= 0.0, 0.5, -0.5))
        ).to(tl.int8)
        dR = R_f32 - a_scale * e_i8.to(tl.float32)
        rem = tl.sum(tl.sqrt(tl.sum(dR * dR, axis=1)), axis=0)

        ee_t = tl.dot(e_i8, tl.trans(e_i8), out_dtype=tl.int32).to(tl.float32)
        b_abs_gram = a_scale * tl.sqrt(tl.sum(tl.sum(tl.abs(ee_t), axis=1), axis=0)) + rem

        e_diag = tl.sum(tl.where(h[:, None] == h[None, :], ee_t, 0.0), axis=1)
        e_norms = tl.sqrt(tl.maximum(e_diag, 0.0))
        e_norm_sum = tl.sum(e_norms, axis=0)
        inv_sqrt_e = tl.where(e_norms > 1.0e-20, tl.rsqrt(tl.maximum(e_norms, 1.0e-20)), 0.0)
        gw = ee_t * (inv_sqrt_e[:, None] * inv_sqrt_e[None, :])

        # Native SM100 TF32 Tensor Core G_w^2 + exact Weyl perturbation bound (<= 2^-10 * ||G_w||_F)
        frob_gw = tl.sqrt(tl.sum(tl.sum(gw * gw, axis=1), axis=0))
        gw2 = tl.dot(gw, gw, input_precision="tf32")
        frob_gw2 = tl.sqrt(tl.sum(tl.sum(gw2 * gw2, axis=1), axis=0))
        lam_ub = tl.sqrt(frob_gw2) * (1.0 + 2.0e-4) + 0.0009765625 * frob_gw
        b_wspec = a_scale * tl.sqrt(tl.maximum(e_norm_sum * lam_ub, 0.0)) + rem

        rho_pos = 0.5 * tl.minimum(tl.minimum(b_l1, b_abs_gram), b_wspec) * (1.0 + 2.0e-4)

        u_q_fp8, u_unit_f32, u_hat_f32 = _encode_fp8_single_f32(u_f32)
        u_res = u_f32 - u_hat_f32
        u_rem = tl.sqrt(tl.sum(u_res * u_res, axis=0)) * (1.0 + 1.0e-4)
        u_amp = tl.sqrt(tl.sum(u_hat_f32 * u_hat_f32, axis=0))
        pos_err = rho_pos + u_rem
        return u_q_fp8, u_unit_f32, u_amp, pos_err

    @triton.jit
    def _prep_mode(Gate, L2Gate, Skip, DUAL_L: tl.constexpr, HAS_SKIP: tl.constexpr):
        mode = (tl.load(Gate) != 0).to(tl.int32)
        if DUAL_L:
            mode = tl.where(tl.load(L2Gate) != 0, 2, mode)
        if HAS_SKIP:
            mode = tl.where(tl.load(Skip) != 0, 0, mode)
        return mode

    @triton.jit
    def _prep_pos_and_gram_row(
        row, dst,
        Q_ptr,          # [M, H, 128] float8_e4m3fn
        W_ptr,          # [M, H] float32 (or bf16)
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn
        WProbe_ptr,     # [M, S] float32
        Scratch_ptr,    # [M, SCRATCH_COLS] float32
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        ADAPTIVE_L: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
    ):
        h = tl.arange(0, H)
        d = tl.arange(0, 128)

        q_fp8 = tl.load(Q_ptr + row * (H * 128) + h[:, None] * 128 + d[None, :])
        q_f32 = q_fp8.to(tl.float32)
        w_f32 = tl.load(W_ptr + row * H + h).to(tl.float32)

        bad_w = tl.sum(((w_f32 != w_f32) | (tl.abs(w_f32) > 1.0e20)).to(tl.int32), axis=0) > 0
        bad_q = tl.sum(tl.sum(((q_f32 != q_f32) | (tl.abs(q_f32) > 1.0e30)).to(tl.int32), axis=1), axis=0) > 0

        q_norms = tl.sqrt(tl.sum(q_f32 * q_f32, axis=1))
        total_abs_mass = tl.sum(tl.abs(w_f32) * q_norms, axis=0)
        w_abs_sum = tl.sum(tl.abs(w_f32), axis=0)

        pos_mask = w_f32 > 0.0
        pos_mass = tl.where(pos_mask, w_f32 * q_norms, -1.0)
        rank = tl.sum(
            (
                (pos_mass[None, :] > pos_mass[:, None])
                | ((pos_mass[None, :] == pos_mass[:, None]) & (h[None, :] < h[:, None]))
            ).to(tl.int32),
            axis=1,
        )
        n_pos = tl.sum(pos_mask.to(tl.int32), axis=0)
        is_raw = pos_mask & (rank < M_RAW)

        if n_pos < M_RAW:
            zero_d = tl.zeros((128,), dtype=tl.float32).to(tl.float8e4nv)
            for s_idx in range(n_pos, M_RAW):
                tl.store(QProbe_ptr + dst * (S * 128) + s_idx * 128 + d, zero_d)
                tl.store(WProbe_ptr + dst * S + s_idx, 0.0)

        w_raw_store = (w_f32 * 0.5) if USE_RELU_TRICK else w_f32
        tl.store(
            QProbe_ptr + dst * (S * 128) + rank[:, None] * 128 + d[None, :],
            q_fp8,
            mask=is_raw[:, None],
        )
        tl.store(WProbe_ptr + dst * S + rank, w_raw_store, mask=is_raw)

        # Primary merged positive bound (L=1 when ADAPTIVE_L, else fixed L)
        merge_mask = pos_mask & (~is_raw)
        u_q_fp8, u_unit_f32, u_amp, pos_err = _compute_merged_pos_bound(q_f32, w_f32, merge_mask, h)

        tl.store(QProbe_ptr + dst * (S * 128) + M_RAW * 128 + d, u_q_fp8)
        u_w_store = (u_unit_f32 * 0.5) if USE_RELU_TRICK else u_unit_f32
        tl.store(WProbe_ptr + dst * S + M_RAW, u_w_store)

        bad_flag = tl.where(bad_w | bad_q | (pos_err != pos_err), 1.0, 0.0)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 0, pos_err)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 1, total_abs_mass + u_amp)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 2, w_abs_sum)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 3, bad_flag)

        if ADAPTIVE_L:
            # Also compute exact L=2 aggregate (merging ranks >= M_RAW - 2) and stash u_l2 in slot S-2!
            merge_mask_l2 = pos_mask & (rank >= (M_RAW - 2))
            u2_q_fp8, u2_unit_f32, u2_amp, pos_err_l2 = _compute_merged_pos_bound(
                q_f32, w_f32, merge_mask_l2, h
            )
            tl.store(QProbe_ptr + dst * (S * 128) + (S - 2) * 128 + d, u2_q_fp8)
            u2_w_store = (u2_unit_f32 * 0.5) if USE_RELU_TRICK else u2_unit_f32
            tl.store(WProbe_ptr + dst * S + (S - 2), u2_w_store)
            bad_flag_l2 = tl.where(bad_w | bad_q | (pos_err_l2 != pos_err_l2), 1.0, 0.0)
            tl.store(Scratch_ptr + dst * SCRATCH_COLS + 4, pos_err_l2)
            tl.store(Scratch_ptr + dst * SCRATCH_COLS + 5, total_abs_mass + u2_amp)
            tl.store(Scratch_ptr + dst * SCRATCH_COLS + 6, bad_flag_l2)
            tl.store(Scratch_ptr + dst * SCRATCH_COLS + 7, 0.0)

    @triton.jit
    def _prep_pos_and_gram_kernel(
        Q_ptr,          # [M, H, 128] float8_e4m3fn
        W_ptr,          # [M, H] float32 (or bf16)
        Gate_ptr,       # [1] int32 (early-return if already DENSE)
        SkipGate_ptr,   # [1] int32 (early-return if != 0 when HAS_SKIP_GATE)
        RowIds_ptr,     # [grid_n] int32 (optional row subset when HAS_ROW_IDS)
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn
        WProbe_ptr,     # [M, S] float32
        Scratch_ptr,    # [M, SCRATCH_COLS] float32
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        ADAPTIVE_L: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        L2Gate_ptr=None,
        DUAL_L: tl.constexpr = False,
        PACK_BOTH: tl.constexpr = False,
        ROWS_PER_CTA: tl.constexpr = 1,
    ):
        """Kernel A: positive scatter + merged u + TF32/Weyl spectral bound (supports adaptive L in {1,2})."""
        mode = _prep_mode(Gate_ptr, L2Gate_ptr, SkipGate_ptr, DUAL_L and not PACK_BOTH, HAS_SKIP_GATE)
        if mode == 0:
            return
        for i in range(ROWS_PER_CTA):
            index = tl.program_id(0) + i * tl.num_programs(0)
            row = tl.load(RowIds_ptr + index).to(tl.int32) if HAS_ROW_IDS else index
            dst = row
            if PACK_BOTH:
                plane = tl.program_id(1)
                mode = plane + 1
                dst = plane * tl.num_programs(0) + index
            if DUAL_L and mode == 2:
                _prep_pos_and_gram_row(
                    row, dst, Q_ptr, W_ptr, QProbe_ptr, WProbe_ptr, Scratch_ptr, H, S, M_RAW - 2,
                    USE_RELU_TRICK, ADAPTIVE_L, SCRATCH_COLS,
                )
            else:
                _prep_pos_and_gram_row(
                    row, dst, Q_ptr, W_ptr, QProbe_ptr, WProbe_ptr, Scratch_ptr, H, S, M_RAW,
                    USE_RELU_TRICK, ADAPTIVE_L, SCRATCH_COLS,
                )

    @triton.jit
    def _prep_neg_fit_row(
        row, dst,
        Q_ptr,          # [M, H, 128] float8_e4m3fn
        W_ptr,          # [M, H] float32
        Tau_ptr,        # [M] float32
        K_ptr,          # [N, 128] float8_e4m3fn
        KScale_ptr,     # [N] float32
        SampIds_ptr,    # [N_SAMP] int32 (32 stratified prefix keys)
        Coeff_ptr,      # [M, 1 or 2, H] float32 (scaled c_l = a_l * neg_w, strictly a_l in [0,1])
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn (read only when NUM_NEG_DIRS == 0)
        WProbe_ptr,     # [M, S] float32 (read only when NUM_NEG_DIRS == 0)
        Scratch_ptr,    # [M, SCRATCH_COLS] float32 (read/write only when NUM_NEG_DIRS == 0)
        H: tl.constexpr,
        S: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        N_SAMP: tl.constexpr,
        EM_ITERS: tl.constexpr,
        PGD_STEPS: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
    ):
        h = tl.arange(0, H)
        d = tl.arange(0, 128)
        j = tl.arange(0, N_SAMP)

        w_f32 = tl.load(W_ptr + row * H + h).to(tl.float32)
        tau_f32 = tl.load(Tau_ptr + row).to(tl.float32)

        samp_ids = tl.load(SampIds_ptr + j).to(tl.int64)
        k_samp_f32 = tl.load(K_ptr + samp_ids[:, None] * 128 + d[None, :]).to(tl.float32)
        k_samp_f16 = k_samp_f32.to(tl.float16)

        # Compute adaptive-L positive sample bounds BEFORE loading Q / running EM+PGD
        # so the 16 KiB k_samp_f32 [32, 128] register tile dies immediately (0 spill!).
        if NUM_NEG_DIRS == 0:
            w_mult = 2.0 if USE_RELU_TRICK else 1.0
            q_e0 = tl.load(QProbe_ptr + dst * (S * 128) + (S - 5) * 128 + d).to(tl.float32)
            q_e1 = tl.load(QProbe_ptr + dst * (S * 128) + (S - 4) * 128 + d).to(tl.float32)
            u_l1 = tl.load(QProbe_ptr + dst * (S * 128) + (S - 3) * 128 + d).to(tl.float32)
            u_l2 = tl.load(QProbe_ptr + dst * (S * 128) + (S - 2) * 128 + d).to(tl.float32)
            w_e0 = tl.load(WProbe_ptr + dst * S + (S - 5)).to(tl.float32) * w_mult
            w_e1 = tl.load(WProbe_ptr + dst * S + (S - 4)).to(tl.float32) * w_mult
            w_u1 = tl.load(WProbe_ptr + dst * S + (S - 3)).to(tl.float32) * w_mult
            w_u2 = tl.load(WProbe_ptr + dst * S + (S - 2)).to(tl.float32) * w_mult
            d_e0 = tl.sum(k_samp_f32 * q_e0[None, :], axis=1)
            d_e1 = tl.sum(k_samp_f32 * q_e1[None, :], axis=1)
            d_u1 = tl.sum(k_samp_f32 * u_l1[None, :], axis=1)
            d_u2 = tl.sum(k_samp_f32 * u_l2[None, :], axis=1)
            k_norm_s = tl.sqrt(tl.sum(k_samp_f32 * k_samp_f32, axis=1))
            pos_err_l1 = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 0).to(tl.float32)
            pos_err_l2 = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 4).to(tl.float32)
            p_l1 = (
                w_e0 * tl.maximum(d_e0, 0.0)
                + w_e1 * tl.maximum(d_e1, 0.0)
                + w_u1 * tl.maximum(d_u1, 0.0)
                + pos_err_l1 * k_norm_s
            )
            p_l2 = w_u2 * tl.maximum(d_u2, 0.0) + pos_err_l2 * k_norm_s
            p_l2_minus_l1 = p_l2 - p_l1
            pos_err_k_l1 = pos_err_l1 * k_norm_s

        alpha_samp_raw = tl.load(KScale_ptr + samp_ids).to(tl.float32)
        alpha_samp = tl.where(
            (alpha_samp_raw == alpha_samp_raw) & (alpha_samp_raw > 1.0e-6) & (alpha_samp_raw < 1.0e30),
            alpha_samp_raw,
            1.0,
        )

        q_f16 = tl.load(Q_ptr + row * (H * 128) + h[:, None] * 128 + d[None, :]).to(tl.float32).to(tl.float16)
        dots = tl.dot(q_f16, tl.trans(k_samp_f16), out_dtype=tl.float32)  # [H, 32]

        neg_w_f32 = tl.maximum(-w_f32, 0.0)
        pos_w_f32 = tl.maximum(w_f32, 0.0)
        true_pos = tl.sum(tl.maximum(dots, 0.0) * pos_w_f32[:, None], axis=0)
        true_neg = tl.sum(tl.maximum(dots, 0.0) * neg_w_f32[:, None], axis=0)
        true_score = (true_pos - true_neg) * alpha_samp

        gap = tl.maximum((tau_f32 - true_score) / tl.maximum(alpha_samp, 1.0e-6), 0.0)
        mean_gap = tl.maximum(tl.sum(gap, axis=0) / N_SAMP, 1.0e-3)
        sample_wt = tl.where(true_score < tau_f32, 1.0 / (1.0 + gap / mean_gap), 0.05)

        w_neg_dots = dots * neg_w_f32[:, None]
        row_scale = tl.maximum(tl.sum(tl.sum(tl.abs(w_neg_dots), axis=1), axis=0) / (H * N_SAMP), 1.0e-6)
        w_norm = w_neg_dots / row_scale
        true_neg_norm = true_neg / row_scale

        neg_mask_f32 = (w_f32 < 0.0).to(tl.float32)
        a0_init = ((tl.sum(w_norm * sample_wt[None, :], axis=1) > 0.0).to(tl.float32)) * neg_mask_f32

        if NUM_NEG_DIRS == 1:
            a0 = a0_init
            for step in tl.static_range(PGD_STEPS):
                p0 = tl.sum(a0[:, None] * w_norm, axis=0)
                beta_t = 4.0 + step * 0.5
                z0 = tl.minimum(40.0, tl.maximum(-40.0, p0 * beta_t))
                resp0 = (1.0 / (1.0 + tl.exp(-z0))) * sample_wt
                g0 = tl.sum(w_norm * resp0[None, :], axis=1)
                g0_n = tl.maximum(tl.max(tl.abs(g0), axis=0), 1.0e-12)
                lr = 0.25 * (0.88 ** step)
                a0 = tl.minimum(1.0, tl.maximum(0.0, a0 + lr * (g0 / g0_n))) * neg_mask_f32

            c0 = tl.minimum(1.0, tl.maximum(0.0, a0)) * neg_w_f32
            tl.store(Coeff_ptr + dst * H + h, c0)
        elif NUM_NEG_DIRS == 2:
            a0 = a0_init
            pred0 = tl.maximum(tl.sum(a0[:, None] * w_norm, axis=0), 0.0)
            deficit = (true_neg_norm - pred0) * sample_wt
            worst_idx = tl.argmax(deficit, axis=0)
            worst_col = tl.sum(tl.where(j[None, :] == worst_idx, w_norm, 0.0), axis=1)
            a1 = ((worst_col > 0.0).to(tl.float32)) * neg_mask_f32

            for _ in tl.static_range(EM_ITERS):
                p0 = tl.sum(a0[:, None] * w_norm, axis=0)
                p1 = tl.sum(a1[:, None] * w_norm, axis=0)
                m0 = (p0 >= p1) & (p0 > 0.0)
                m1 = (p1 > p0) & (p1 > 0.0)
                has0 = tl.sum(m0.to(tl.int32), axis=0) > 0
                has1 = tl.sum(m1.to(tl.int32), axis=0) > 0
                wt0 = tl.where(m0, sample_wt, 0.0)
                wt1 = tl.where(m1, sample_wt, 0.0)
                new_a0 = ((tl.sum(w_norm * wt0[None, :], axis=1) > 0.0).to(tl.float32)) * neg_mask_f32
                new_a1 = ((tl.sum(w_norm * wt1[None, :], axis=1) > 0.0).to(tl.float32)) * neg_mask_f32
                a0 = tl.where(has0, new_a0, a0)
                a1 = tl.where(has1, new_a1, a1)

            for step in tl.static_range(PGD_STEPS):
                p0 = tl.sum(a0[:, None] * w_norm, axis=0)
                p1 = tl.sum(a1[:, None] * w_norm, axis=0)
                beta_t = 4.0 + step * 0.5
                z0 = p0 * beta_t
                z1 = p1 * beta_t
                zmax = tl.maximum(0.0, tl.maximum(z0, z1))
                ez_zero = tl.exp(-zmax)
                ez0 = tl.exp(z0 - zmax)
                ez1 = tl.exp(z1 - zmax)
                inv_z = 1.0 / (ez_zero + ez0 + ez1)
                r0 = ez0 * inv_z * sample_wt
                r1 = ez1 * inv_z * sample_wt
                g0 = tl.sum(w_norm * r0[None, :], axis=1)
                g1 = tl.sum(w_norm * r1[None, :], axis=1)
                g0_n = tl.maximum(tl.max(tl.abs(g0), axis=0), 1.0e-12)
                g1_n = tl.maximum(tl.max(tl.abs(g1), axis=0), 1.0e-12)
                lr = 0.25 * (0.88 ** step)
                a0 = tl.minimum(1.0, tl.maximum(0.0, a0 + lr * (g0 / g0_n))) * neg_mask_f32
                a1 = tl.minimum(1.0, tl.maximum(0.0, a1 + lr * (g1 / g1_n))) * neg_mask_f32

            c0 = tl.minimum(1.0, tl.maximum(0.0, a0)) * neg_w_f32
            c1 = tl.minimum(1.0, tl.maximum(0.0, a1)) * neg_w_f32
            tl.store(Coeff_ptr + (dst * 2 + 0) * H + h, c0)
            tl.store(Coeff_ptr + (dst * 2 + 1) * H + h, c1)
        else:
            # Adaptive per-row L in {1, 2}: fit BOTH L=1 and L=2 and pick tighter sample UB!
            a0_s = a0_init
            for step in tl.static_range(PGD_STEPS):
                p0 = tl.sum(a0_s[:, None] * w_norm, axis=0)
                beta_t = 4.0 + step * 0.5
                z0 = tl.minimum(40.0, tl.maximum(-40.0, p0 * beta_t))
                resp0 = (1.0 / (1.0 + tl.exp(-z0))) * sample_wt
                g0 = tl.sum(w_norm * resp0[None, :], axis=1)
                g0_n = tl.maximum(tl.max(tl.abs(g0), axis=0), 1.0e-12)
                lr = 0.25 * (0.88 ** step)
                a0_s = tl.minimum(1.0, tl.maximum(0.0, a0_s + lr * (g0 / g0_n))) * neg_mask_f32
            c0_l1 = tl.minimum(1.0, tl.maximum(0.0, a0_s)) * neg_w_f32

            a0 = a0_init
            pred0 = tl.maximum(tl.sum(a0[:, None] * w_norm, axis=0), 0.0)
            deficit = (true_neg_norm - pred0) * sample_wt
            worst_idx = tl.argmax(deficit, axis=0)
            worst_col = tl.sum(tl.where(j[None, :] == worst_idx, w_norm, 0.0), axis=1)
            a1 = ((worst_col > 0.0).to(tl.float32)) * neg_mask_f32

            for _ in tl.static_range(EM_ITERS):
                p0 = tl.sum(a0[:, None] * w_norm, axis=0)
                p1 = tl.sum(a1[:, None] * w_norm, axis=0)
                m0 = (p0 >= p1) & (p0 > 0.0)
                m1 = (p1 > p0) & (p1 > 0.0)
                has0 = tl.sum(m0.to(tl.int32), axis=0) > 0
                has1 = tl.sum(m1.to(tl.int32), axis=0) > 0
                wt0 = tl.where(m0, sample_wt, 0.0)
                wt1 = tl.where(m1, sample_wt, 0.0)
                new_a0 = ((tl.sum(w_norm * wt0[None, :], axis=1) > 0.0).to(tl.float32)) * neg_mask_f32
                new_a1 = ((tl.sum(w_norm * wt1[None, :], axis=1) > 0.0).to(tl.float32)) * neg_mask_f32
                a0 = tl.where(has0, new_a0, a0)
                a1 = tl.where(has1, new_a1, a1)

            for step in tl.static_range(PGD_STEPS):
                p0 = tl.sum(a0[:, None] * w_norm, axis=0)
                p1 = tl.sum(a1[:, None] * w_norm, axis=0)
                beta_t = 4.0 + step * 0.5
                z0 = p0 * beta_t
                z1 = p1 * beta_t
                zmax = tl.maximum(0.0, tl.maximum(z0, z1))
                ez_zero = tl.exp(-zmax)
                ez0 = tl.exp(z0 - zmax)
                ez1 = tl.exp(z1 - zmax)
                inv_z = 1.0 / (ez_zero + ez0 + ez1)
                r0 = ez0 * inv_z * sample_wt
                r1 = ez1 * inv_z * sample_wt
                g0 = tl.sum(w_norm * r0[None, :], axis=1)
                g1 = tl.sum(w_norm * r1[None, :], axis=1)
                g0_n = tl.maximum(tl.max(tl.abs(g0), axis=0), 1.0e-12)
                g1_n = tl.maximum(tl.max(tl.abs(g1), axis=0), 1.0e-12)
                lr = 0.25 * (0.88 ** step)
                a0 = tl.minimum(1.0, tl.maximum(0.0, a0 + lr * (g0 / g0_n))) * neg_mask_f32
                a1 = tl.minimum(1.0, tl.maximum(0.0, a1 + lr * (g1 / g1_n))) * neg_mask_f32

            c0_l2 = tl.minimum(1.0, tl.maximum(0.0, a0)) * neg_w_f32
            c1_l2 = tl.minimum(1.0, tl.maximum(0.0, a1)) * neg_w_f32

            neg_l1 = tl.maximum(tl.sum(c0_l1[:, None] * dots, axis=0), 0.0)
            neg_l2 = tl.maximum(
                0.0,
                tl.maximum(
                    tl.sum(c0_l2[:, None] * dots, axis=0),
                    tl.sum(c1_l2[:, None] * dots, axis=0),
                ),
            )
            # Boundary-calibrated expected survival comparison directly around tau:
            # ignores easy keys already pruned by L=1 (sigmoid ~ 0) and accounts for
            # L=2's extra second-direction FP8 quantization guard overhead.
            tau_finite = (tau_f32 == tau_f32) & (tl.abs(tau_f32) < 1.0e30)
            tau_safe = tl.where(tau_finite, tau_f32, 0.0)
            ub1_est = true_score + (pos_err_k_l1 + (true_neg - neg_l1)) * alpha_samp
            ub2_est = ub1_est + (p_l2_minus_l1 - (neg_l2 - neg_l1)) * alpha_samp
            slack_scale = tl.maximum(tl.sum(tl.abs(ub1_est - tau_safe), axis=0) / N_SAMP, 1.0e-3)
            l2_quant_pad = 0.04 * slack_scale
            z_l1 = tl.minimum(20.0, tl.maximum(-20.0, 6.0 * (ub1_est - tau_safe) / slack_scale))
            z_l2 = tl.minimum(
                20.0, tl.maximum(-20.0, 6.0 * (ub2_est + l2_quant_pad - tau_safe) / slack_scale)
            )
            surv_l1 = 1.0 / (1.0 + tl.exp(-z_l1))
            surv_l2 = 1.0 / (1.0 + tl.exp(-z_l2))
            prunable = (tau_finite & (true_score < tau_safe)).to(tl.float32)
            n_prunable = tl.sum(prunable, axis=0)
            exp_surv_l1 = tl.sum(prunable * surv_l1, axis=0)
            exp_surv_l2 = tl.sum(prunable * surv_l2, axis=0)
            adv_l2_raw = tl.sum(sample_wt * ((neg_l2 - neg_l1) - p_l2_minus_l1), axis=0) > 0.0
            use_l2 = tl.where(n_prunable >= 4.0, (exp_surv_l2 + 0.15) < exp_surv_l1, adv_l2_raw)

            c0_out = tl.where(use_l2, c0_l2, c0_l1)
            tl.store(Coeff_ptr + (dst * 2 + 0) * H + h, c0_out)
            tl.store(Coeff_ptr + (dst * 2 + 1) * H + h, c1_l2)
            tl.store(Scratch_ptr + dst * SCRATCH_COLS + 7, tl.where(use_l2, 1.0, 0.0))

    @triton.jit
    def _prep_neg_fit_kernel(
        Q_ptr,          # [M, H, 128] float8_e4m3fn
        W_ptr,          # [M, H] float32
        Tau_ptr,        # [M] float32
        K_ptr,          # [N, 128] float8_e4m3fn
        KScale_ptr,     # [N] float32
        SampIds_ptr,    # [N_SAMP] int32 (32 stratified prefix keys)
        Gate_ptr,       # [1] int32
        SkipGate_ptr,   # [1] int32
        RowIds_ptr,     # [grid_n] int32
        Coeff_ptr,      # [M, 1 or 2, H] float32 (scaled c_l = a_l * neg_w, strictly a_l in [0,1])
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn (read only when NUM_NEG_DIRS == 0)
        WProbe_ptr,     # [M, S] float32 (read only when NUM_NEG_DIRS == 0)
        Scratch_ptr,    # [M, SCRATCH_COLS] float32 (read/write only when NUM_NEG_DIRS == 0)
        H: tl.constexpr,
        S: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        N_SAMP: tl.constexpr,
        EM_ITERS: tl.constexpr,
        PGD_STEPS: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        L2Gate_ptr=None,
        DUAL_L: tl.constexpr = False,
        PACK_BOTH: tl.constexpr = False,
        ROWS_PER_CTA: tl.constexpr = 1,
        SAMPLE_ROW_STRIDE: tl.constexpr = 0,
    ):
        """Kernel B1 (Zero-Spill): Fit continuous convex negative weights a in [0,1]^H on N_SAMP=32 keys.

        When NUM_NEG_DIRS == 0 (adaptive), fits both L=1 and L=2 and selects the strictly tighter
        mode per query row using borderline survival probability around threshold tau.
        """
        mode = _prep_mode(Gate_ptr, L2Gate_ptr, SkipGate_ptr, DUAL_L and not PACK_BOTH, HAS_SKIP_GATE)
        if mode == 0:
            return
        for i in range(ROWS_PER_CTA):
            index = tl.program_id(0) + i * tl.num_programs(0)
            row = tl.load(RowIds_ptr + index).to(tl.int32) if HAS_ROW_IDS else index
            sample_row = SampIds_ptr + row * SAMPLE_ROW_STRIDE
            dst = row
            if PACK_BOTH:
                plane = tl.program_id(1)
                mode = plane + 1
                dst = plane * tl.num_programs(0) + index
            if DUAL_L and mode == 2:
                _prep_neg_fit_row(
                    row, dst, Q_ptr, W_ptr, Tau_ptr, K_ptr, KScale_ptr, sample_row, Coeff_ptr,
                    QProbe_ptr, WProbe_ptr, Scratch_ptr, H, S, 2, N_SAMP, EM_ITERS, PGD_STEPS,
                    USE_RELU_TRICK, SCRATCH_COLS,
                )
            else:
                _prep_neg_fit_row(
                    row, dst, Q_ptr, W_ptr, Tau_ptr, K_ptr, KScale_ptr, sample_row, Coeff_ptr,
                    QProbe_ptr, WProbe_ptr, Scratch_ptr, H, S, NUM_NEG_DIRS, N_SAMP, EM_ITERS,
                    PGD_STEPS, USE_RELU_TRICK, SCRATCH_COLS,
                )

    @triton.jit
    def _prep_neg_encode_row(
        row, dst,
        Q_ptr,          # [M, H, 128] float8_e4m3fn (hot in B200 L2!)
        Tau_ptr,        # [M] float32
        Scratch_ptr,    # [M, SCRATCH_COLS] float32 from Kernel A
        Coeff_ptr,      # [M, 1 or 2, H] float32 from Kernel B1
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn
        WProbe_ptr,     # [M, S] float32
        Guard_ptr,      # [M, 2] float32
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
    ):
        h = tl.arange(0, H)
        d = tl.arange(0, 128)

        q_f32 = tl.load(Q_ptr + row * (H * 128) + h[:, None] * 128 + d[None, :]).to(tl.float32)

        if NUM_NEG_DIRS == 1:
            c0 = tl.load(Coeff_ptr + dst * H + h).to(tl.float32)
            v0 = tl.sum(c0[:, None] * q_f32, axis=0)
            v0_hi_q, v0_hi_u, v0_hi_hat = _encode_fp8_single_f32(v0)
            v0_lo_q, v0_lo_u, v0_lo_hat = _encode_fp8_single_f32(v0 - v0_hi_hat)
            v0_res = v0 - v0_hi_hat - v0_lo_hat
            v_rem_max = tl.sqrt(tl.sum(v0_res * v0_res, axis=0)) * (1.0 + 1.0e-4)
            v_amp_max = (
                tl.sqrt(tl.sum(v0_hi_hat * v0_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v0_lo_hat * v0_lo_hat, axis=0))
            )
            tl.store(QProbe_ptr + dst * (S * 128) + (M_RAW + 1) * 128 + d, v0_hi_q)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 1), v0_hi_u)
            tl.store(QProbe_ptr + dst * (S * 128) + (M_RAW + 2) * 128 + d, v0_lo_q)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 2), v0_lo_u)
            pos_err = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 0).to(tl.float32)
            mass_plus_uamp = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 1).to(tl.float32)
            bad_a = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 3) > 0.5
        elif NUM_NEG_DIRS == 2:
            c0 = tl.load(Coeff_ptr + (dst * 2 + 0) * H + h).to(tl.float32)
            c1 = tl.load(Coeff_ptr + (dst * 2 + 1) * H + h).to(tl.float32)
            v0 = tl.sum(c0[:, None] * q_f32, axis=0)
            v1 = tl.sum(c1[:, None] * q_f32, axis=0)

            v0_hi_q, v0_hi_u, v0_hi_hat = _encode_fp8_single_f32(v0)
            v0_lo_q, v0_lo_u, v0_lo_hat = _encode_fp8_single_f32(v0 - v0_hi_hat)
            v0_res = v0 - v0_hi_hat - v0_lo_hat
            v0_rem = tl.sqrt(tl.sum(v0_res * v0_res, axis=0)) * (1.0 + 1.0e-4)
            v0_amp = (
                tl.sqrt(tl.sum(v0_hi_hat * v0_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v0_lo_hat * v0_lo_hat, axis=0))
            )

            v1_hi_q, v1_hi_u, v1_hi_hat = _encode_fp8_single_f32(v1)
            v1_lo_q, v1_lo_u, v1_lo_hat = _encode_fp8_single_f32(v1 - v1_hi_hat)
            v1_res = v1 - v1_hi_hat - v1_lo_hat
            v1_rem = tl.sqrt(tl.sum(v1_res * v1_res, axis=0)) * (1.0 + 1.0e-4)
            v1_amp = (
                tl.sqrt(tl.sum(v1_hi_hat * v1_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v1_lo_hat * v1_lo_hat, axis=0))
            )

            v_rem_max = tl.maximum(v0_rem, v1_rem)
            v_amp_max = tl.maximum(v0_amp, v1_amp)

            tl.store(QProbe_ptr + dst * (S * 128) + (M_RAW + 1) * 128 + d, v0_hi_q)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 1), v0_hi_u)
            tl.store(QProbe_ptr + dst * (S * 128) + (M_RAW + 2) * 128 + d, v0_lo_q)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 2), v0_lo_u)
            tl.store(QProbe_ptr + dst * (S * 128) + (M_RAW + 3) * 128 + d, v1_hi_q)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 3), v1_hi_u)
            tl.store(QProbe_ptr + dst * (S * 128) + (M_RAW + 4) * 128 + d, v1_lo_q)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 4), v1_lo_u)
            pos_err = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 0).to(tl.float32)
            mass_plus_uamp = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 1).to(tl.float32)
            bad_a = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 3) > 0.5
        else:
            # Adaptive per-row L in {1, 2}: sign of WProbe[row, S-4] (< 0.0 => L=2, >= 0.0 => L=1)
            use_l2_flag = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 7) > 0.5
            u2_q_fp8 = tl.load(QProbe_ptr + dst * (S * 128) + (S - 2) * 128 + d)
            u2_w = tl.load(WProbe_ptr + dst * S + (S - 2)).to(tl.float32)

            c0 = tl.load(Coeff_ptr + (dst * 2 + 0) * H + h).to(tl.float32)
            v0 = tl.sum(c0[:, None] * q_f32, axis=0)
            v0_hi_q, v0_hi_u, v0_hi_hat = _encode_fp8_single_f32(v0)
            v0_lo_q, v0_lo_u, v0_lo_hat = _encode_fp8_single_f32(v0 - v0_hi_hat)
            v0_res = v0 - v0_hi_hat - v0_lo_hat
            v0_rem = tl.sqrt(tl.sum(v0_res * v0_res, axis=0)) * (1.0 + 1.0e-4)
            v0_amp = (
                tl.sqrt(tl.sum(v0_hi_hat * v0_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v0_lo_hat * v0_lo_hat, axis=0))
            )

            use_l2_eff = use_l2_flag & (v0_hi_u > 0.0)
            if use_l2_eff:
                c1 = tl.load(Coeff_ptr + (dst * 2 + 1) * H + h).to(tl.float32)
                v1 = tl.sum(c1[:, None] * q_f32, axis=0)
                v1_hi_q, v1_hi_u, v1_hi_hat = _encode_fp8_single_f32(v1)
                v1_lo_q, v1_lo_u, v1_lo_hat = _encode_fp8_single_f32(v1 - v1_hi_hat)
                v1_res = v1 - v1_hi_hat - v1_lo_hat
                v1_rem = tl.sqrt(tl.sum(v1_res * v1_res, axis=0)) * (1.0 + 1.0e-4)
                v1_amp = (
                    tl.sqrt(tl.sum(v1_hi_hat * v1_hi_hat, axis=0))
                    + tl.sqrt(tl.sum(v1_lo_hat * v1_lo_hat, axis=0))
                )
                v_rem_max = tl.maximum(v0_rem, v1_rem)
                v_amp_max = tl.maximum(v0_amp, v1_amp)

                tl.store(QProbe_ptr + dst * (S * 128) + (S - 5) * 128 + d, u2_q_fp8)
                tl.store(WProbe_ptr + dst * S + (S - 5), u2_w)
                # Negative sign on S-4 / S-3 encodes L=2 mode with zero extra metadata!
                tl.store(QProbe_ptr + dst * (S * 128) + (S - 4) * 128 + d, v0_hi_q)
                tl.store(WProbe_ptr + dst * S + (S - 4), -v0_hi_u)
                tl.store(QProbe_ptr + dst * (S * 128) + (S - 3) * 128 + d, v0_lo_q)
                tl.store(WProbe_ptr + dst * S + (S - 3), -v0_lo_u)
                tl.store(QProbe_ptr + dst * (S * 128) + (S - 2) * 128 + d, v1_hi_q)
                tl.store(WProbe_ptr + dst * S + (S - 2), v1_hi_u)
                tl.store(QProbe_ptr + dst * (S * 128) + (S - 1) * 128 + d, v1_lo_q)
                tl.store(WProbe_ptr + dst * S + (S - 1), v1_lo_u)
                pos_err = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 4).to(tl.float32)
                mass_plus_uamp = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 5).to(tl.float32)
                bad_a = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 6) > 0.5
            else:
                v_rem_max = v0_rem
                v_amp_max = v0_amp
                tl.store(QProbe_ptr + dst * (S * 128) + (S - 2) * 128 + d, v0_hi_q)
                tl.store(WProbe_ptr + dst * S + (S - 2), v0_hi_u)
                tl.store(QProbe_ptr + dst * (S * 128) + (S - 1) * 128 + d, v0_lo_q)
                tl.store(WProbe_ptr + dst * S + (S - 1), v0_lo_u)
                pos_err = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 0).to(tl.float32)
                mass_plus_uamp = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 1).to(tl.float32)
                bad_a = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 3) > 0.5

        tau_f32 = tl.load(Tau_ptr + row).to(tl.float32)
        w_abs_sum = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 2).to(tl.float32)
        bad_tau = (tau_f32 != tau_f32) | (tau_f32 > 1.0e30)

        arith_guard = 0.00055 * (mass_plus_uamp + v_amp_max)
        c_guard_raw = pos_err + v_rem_max + arith_guard
        eta_raw = 1.0e-7 * (1.0 + w_abs_sum)

        bad_guard = (c_guard_raw != c_guard_raw) | (c_guard_raw > 1.0e30)
        is_bad = bad_a | bad_tau | bad_guard
        c_guard_f32 = tl.where(is_bad, float("inf"), c_guard_raw * (1.0 + 1.0e-4) + 1.0e-30)
        eta_f32 = tl.where(is_bad, float("inf"), eta_raw * (1.0 + 1.0e-4) + 1.0e-30)
        tl.store(Guard_ptr + dst * 2 + 0, c_guard_f32)
        tl.store(Guard_ptr + dst * 2 + 1, eta_f32)

    @triton.jit
    def _prep_neg_encode_kernel(
        Q_ptr,          # [M, H, 128] float8_e4m3fn (hot in B200 L2!)
        Tau_ptr,        # [M] float32
        Gate_ptr,       # [1] int32
        SkipGate_ptr,   # [1] int32
        RowIds_ptr,     # [grid_n] int32
        Scratch_ptr,    # [M, SCRATCH_COLS] float32 from Kernel A
        Coeff_ptr,      # [M, 1 or 2, H] float32 from Kernel B1
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn
        WProbe_ptr,     # [M, S] float32
        Guard_ptr,      # [M, 2] float32
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        L2Gate_ptr=None,
        DUAL_L: tl.constexpr = False,
        PACK_BOTH: tl.constexpr = False,
        ROWS_PER_CTA: tl.constexpr = 1,
    ):
        """Kernel B2 (Zero-Spill, ~0.08 ms): v_l = c_l @ Q -> hi+lo FP8 encode + final Guard."""
        mode = _prep_mode(Gate_ptr, L2Gate_ptr, SkipGate_ptr, DUAL_L and not PACK_BOTH, HAS_SKIP_GATE)
        if mode == 0:
            return
        for i in range(ROWS_PER_CTA):
            index = tl.program_id(0) + i * tl.num_programs(0)
            row = tl.load(RowIds_ptr + index).to(tl.int32) if HAS_ROW_IDS else index
            dst = row
            if PACK_BOTH:
                plane = tl.program_id(1)
                mode = plane + 1
                dst = plane * tl.num_programs(0) + index
            if DUAL_L and mode == 2:
                _prep_neg_encode_row(
                    row, dst, Q_ptr, Tau_ptr, Scratch_ptr, Coeff_ptr, QProbe_ptr, WProbe_ptr,
                    Guard_ptr, H, S, M_RAW - 2, 2, SCRATCH_COLS,
                )
            else:
                _prep_neg_encode_row(
                    row, dst, Q_ptr, Tau_ptr, Scratch_ptr, Coeff_ptr, QProbe_ptr, WProbe_ptr,
                    Guard_ptr, H, S, M_RAW, NUM_NEG_DIRS, SCRATCH_COLS,
                )

    @triton.jit
    def _w2_online_gate_count_kernel(
        QProbe_ptr,     # [M, S, 128] float8_e4m3fn
        WProbe_ptr,     # [M, S] float32
        Guard_ptr,      # [M, 2] float32
        Tau_ptr,        # [M] float32
        Starts_ptr,     # [M] int32
        Ends_ptr,       # [M] int32
        K_ptr,          # [N, 128] float8_e4m3fn
        KScale_ptr,     # [N] float32
        KNorm_ptr,      # [N] float32
        W2Tiles_ptr,    # [n_w2_tiles] int32 (256-key tile IDs)
        Gate_ptr,       # [1] int32
        SkipGate_ptr,   # [1] int32 (early-return if != 0 when HAS_SKIP_GATE)
        Stats_ptr,      # [>=4] int32 (Stats[0]=surv_cnt, Stats[1]=total_cnt)
        M,
        N,
        n_w2_tiles,
        num_sample_groups,
        num_sample_blocks128,
        S: tl.constexpr,
        S_PAD: tl.constexpr,
        M_RAW: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        PACKED_ROWS: tl.constexpr = False,
        DUAL_PLANES: tl.constexpr = False,
    ):
        """Sampled W2 online gate (~35 us): evaluates EXACT Stage-1 UB on W2 tiles."""
        m_raw = M_RAW
        if DUAL_PLANES:
            plane = tl.program_id(2)
            packed_rows = num_sample_groups * GROUP_SIZE
            QProbe_ptr += plane * packed_rows * S * 128
            WProbe_ptr += plane * packed_rows * S
            Guard_ptr += plane * packed_rows * 2
            m_raw = S - 3 - 2 * plane
            part = (plane * num_sample_groups + tl.program_id(0)) * num_sample_blocks128 + tl.program_id(1)
            Stats_ptr += part * 2
            # Every CTA owns a pair, including a CTA that exits on a gate or tail.
            tl.store(Stats_ptr, 0)
            tl.store(Stats_ptr + 1, 0)
        if tl.load(Gate_ptr) == 0:
            return
        if HAS_SKIP_GATE:
            if tl.load(SkipGate_ptr) != 0:
                return

        grp_slot = tl.program_id(0)
        blk_slot = tl.program_id(1)

        total_groups = M // GROUP_SIZE
        g_stride = tl.maximum(1, total_groups // num_sample_groups)
        g_idx = grp_slot * g_stride
        row_base = g_idx * GROUP_SIZE
        if row_base + GROUP_SIZE > M:
            return

        tile_slot = blk_slot >> 1
        half_in_tile = blk_slot & 1
        n_tiles_use = tl.maximum(1, num_sample_blocks128 >> 1)
        t_stride = tl.maximum(1, n_w2_tiles // n_tiles_use)
        t_pos = tile_slot * t_stride
        if t_pos >= n_w2_tiles:
            return
        phys_tile = tl.load(W2Tiles_ptr + t_pos).to(tl.int32)
        kv_base = phys_tile * 256 + half_in_tile * 128
        offs_k = tl.arange(0, 128)
        kv_pos = kv_base + offs_k
        mask_k = kv_pos < N

        offs_d = tl.arange(0, 128)
        k_fp8 = tl.load(
            K_ptr + kv_pos[:, None] * 128 + offs_d[None, :],
            mask=mask_k[:, None],
            other=0.0,
        )
        k_f16 = k_fp8.to(tl.float32).to(tl.float16)
        alpha = tl.load(KScale_ptr + kv_pos, mask=mask_k, other=0.0).to(tl.float32)
        knorm = tl.load(KNorm_ptr + kv_pos, mask=mask_k, other=0.0).to(tl.float32)
        bad_k = (
            (alpha != alpha)
            | (knorm != knorm)
            | (alpha < 0.0)
            | (alpha > 1.0e38)
            | (knorm > 1.0e38)
        )

        offs_s = tl.arange(0, S_PAD)
        mask_s = offs_s < S
        pos_slot_mask = offs_s <= m_raw
        w_scale_mult = 2.0 if USE_RELU_TRICK else 1.0

        surv_union = tl.zeros((128,), dtype=tl.int32)
        any_vis_union = tl.zeros((128,), dtype=tl.int32)

        for q_off in tl.static_range(GROUP_SIZE):
            row = row_base + q_off
            probe_row = grp_slot * GROUP_SIZE + q_off if PACKED_ROWS else row
            q_s_fp8 = tl.load(
                QProbe_ptr + probe_row * (S * 128) + offs_s[:, None] * 128 + offs_d[None, :],
                mask=mask_s[:, None],
                other=0.0,
            )
            w_s = tl.load(WProbe_ptr + probe_row * S + offs_s, mask=mask_s, other=0.0).to(tl.float32)
            c_g = tl.load(Guard_ptr + probe_row * 2 + 0).to(tl.float32)
            eta = tl.load(Guard_ptr + probe_row * 2 + 1).to(tl.float32)
            tau = tl.load(Tau_ptr + row).to(tl.float32)
            k_start = tl.load(Starts_ptr + row).to(tl.int32)
            k_end = tl.load(Ends_ptr + row).to(tl.int32)
            vis = mask_k & (kv_pos >= k_start) & (kv_pos < k_end)

            dots = tl.dot(k_f16, tl.trans(q_s_fp8.to(tl.float32).to(tl.float16)), out_dtype=tl.float32)
            if NUM_NEG_DIRS == 0:
                row_is_l2 = tl.sum(
                    tl.where(offs_s == (S - 4), (w_s < 0.0).to(tl.int32), 0), axis=0
                ) > 0
                pos_mask_row = tl.where(row_is_l2, offs_s <= (S - 5), offs_s <= (S - 3))
                pos_w = tl.where(pos_mask_row, w_s * w_scale_mult, 0.0)
                pos_sum = tl.sum(tl.maximum(dots, 0.0) * pos_w[None, :], axis=1)
                neg_s43 = tl.sum(
                    tl.where((offs_s == (S - 4)) | (offs_s == (S - 3)), dots * (-w_s[None, :]), 0.0),
                    axis=1,
                )
                neg_s21 = tl.sum(
                    tl.where((offs_s == (S - 2)) | (offs_s == (S - 1)), dots * w_s[None, :], 0.0),
                    axis=1,
                )
                neg_ded = tl.where(
                    row_is_l2,
                    tl.maximum(0.0, tl.maximum(neg_s43, neg_s21)),
                    tl.maximum(0.0, neg_s21),
                )
            else:
                pos_w = tl.where(pos_slot_mask, w_s * w_scale_mult, 0.0)
                pos_sum = tl.sum(tl.maximum(dots, 0.0) * pos_w[None, :], axis=1)

                neg0 = tl.sum(
                    tl.where((offs_s == (m_raw + 1)) | (offs_s == (m_raw + 2)), dots * w_s[None, :], 0.0),
                    axis=1,
                )
                if NUM_NEG_DIRS == 1:
                    neg_ded = tl.maximum(neg0, 0.0)
                else:
                    neg1 = tl.sum(
                        tl.where((offs_s == (S - 2)) | (offs_s == (S - 1)), dots * w_s[None, :], 0.0),
                        axis=1,
                    )
                    neg_ded = tl.maximum(0.0, tl.maximum(neg0, neg1))

            ub = (pos_sum - neg_ded + c_g * knorm + eta) * alpha
            keep_q = vis & ((~(ub < tau)) | bad_k)
            surv_union = surv_union | keep_q.to(tl.int32)
            any_vis_union = any_vis_union | vis.to(tl.int32)

        n_surv = tl.sum(surv_union, axis=0)
        n_vis = tl.sum(any_vis_union, axis=0)
        if DUAL_PLANES:
            tl.store(Stats_ptr, n_surv)
            tl.store(Stats_ptr + 1, n_vis)
        else:
            tl.atomic_add(Stats_ptr, n_surv)
            tl.atomic_add(Stats_ptr + 1, n_vis)

    @triton.jit
    def _w2_online_gate_decide_kernel(
        SrcGate_ptr,    # [1] int32 (input gate from n_pos)
        DstGate_ptr,    # [1] int32 (output gate decision; may alias SrcGate_ptr)
        Stats_ptr,      # [>=4] int32
        GateF32_ptr,    # [1] float32 (optional mirror for dense K2 early-exit)
        STAGE1_COST: tl.constexpr,
        STAGE2_MULT: tl.constexpr,
        MARGIN: tl.constexpr,
        BYPASS_THRESH: tl.constexpr,
        PRUNE_MODE_ID: tl.constexpr,
        HAS_GATE_F32: tl.constexpr,
    ):
        """1-thread device decision kernel (zero host sync, CUDA Graph safe)."""
        cur = tl.load(SrcGate_ptr)
        if cur == 0:
            tl.store(DstGate_ptr, 0)
            if HAS_GATE_F32:
                tl.store(GateF32_ptr, 0.0)
            return
        n_surv = tl.load(Stats_ptr + 0).to(tl.float32)
        n_vis = tl.load(Stats_ptr + 1).to(tl.float32)
        p_hat = tl.where(n_vis > 0.0, n_surv / tl.maximum(n_vis, 1.0), 1.0)
        pred_cost = STAGE1_COST + STAGE2_MULT * p_hat + MARGIN
        decision = tl.where(pred_cost < BYPASS_THRESH, PRUNE_MODE_ID, 0).to(tl.int32)
        tl.store(DstGate_ptr, decision)
        if HAS_GATE_F32:
            tl.store(GateF32_ptr, decision.to(tl.float32))

    @triton.jit
    def _w2_online_gate_decide_dual_l_kernel(
        SrcGate_ptr,        # [1] int32 (input gate from n_pos)
        StatsL1_ptr,        # [>=2] int32 (surv_l1, vis_l1)
        StatsL2_ptr,        # [>=2] int32 (surv_l2, vis_l2)
        DstGateL1_ptr,      # [1] int32 (mode_id if L=1 wins, else 0)
        DstGateL2_ptr,      # [1] int32 (mode_id if L=2 wins, else 0)
        DstGateAny_ptr,     # [1] int32 (mode_id if either wins, else 0)
        DstStats_ptr,       # [>=4] int32 (winning surv, vis)
        GateF32_ptr,        # [1] float32 (mirror of DstGateAny for dense_fb early exit)
        InheritAny_ptr,     # [1] int32 (optional W2 gate; if !=0 inherit W2's winning L!)
        InheritL1_ptr,      # [1] int32
        InheritL2_ptr,      # [1] int32
        InheritStats_ptr,   # [>=2] int32
        Partials_ptr,
        NUM_PARTS: tl.constexpr,
        BLOCK_PARTS: tl.constexpr,
        S1_COST_L1: tl.constexpr,
        S1_COST_L2: tl.constexpr,
        STAGE2_MULT: tl.constexpr,
        MARGIN: tl.constexpr,
        BYPASS_THRESH: tl.constexpr,
        PRUNE_MODE_ID: tl.constexpr,
        HAS_GATE_F32: tl.constexpr,
        HAS_INHERIT: tl.constexpr,
    ):
        """1-thread device decision kernel selecting best of {dense, L=1, L=2} (0 host sync)."""
        if NUM_PARTS:
            idx = tl.arange(0, BLOCK_PARTS)
            first = Partials_ptr + 2 * idx
            second = first + 2 * NUM_PARTS
            s1 = tl.sum(tl.load(first, idx < NUM_PARTS, 0), 0)
            v1 = tl.sum(tl.load(first + 1, idx < NUM_PARTS, 0), 0)
            s2 = tl.sum(tl.load(second, idx < NUM_PARTS, 0), 0)
            v2 = tl.sum(tl.load(second + 1, idx < NUM_PARTS, 0), 0)
            tl.store(StatsL1_ptr, s1)
            tl.store(StatsL1_ptr + 1, v1)
            tl.store(StatsL2_ptr, s2)
            tl.store(StatsL2_ptr + 1, v2)
        if HAS_INHERIT:
            inh = tl.load(InheritAny_ptr)
            if inh != 0:
                l1 = tl.load(InheritL1_ptr)
                l2 = tl.load(InheritL2_ptr)
                tl.store(DstGateL1_ptr, l1)
                tl.store(DstGateL2_ptr, l2)
                tl.store(DstGateAny_ptr, inh)
                tl.store(DstStats_ptr + 0, tl.load(InheritStats_ptr + 0))
                tl.store(DstStats_ptr + 1, tl.load(InheritStats_ptr + 1))
                if HAS_GATE_F32:
                    tl.store(GateF32_ptr, inh.to(tl.float32))
                return

        cur = tl.load(SrcGate_ptr)
        if cur == 0:
            tl.store(DstGateL1_ptr, 0)
            tl.store(DstGateL2_ptr, 0)
            tl.store(DstGateAny_ptr, 0)
            if HAS_GATE_F32:
                tl.store(GateF32_ptr, 0.0)
            return

        if not NUM_PARTS:
            s1 = tl.load(StatsL1_ptr + 0)
            v1 = tl.load(StatsL1_ptr + 1)
            s2 = tl.load(StatsL2_ptr + 0)
            v2 = tl.load(StatsL2_ptr + 1)
        p1 = tl.where(v1 > 0, s1.to(tl.float32) / tl.maximum(v1.to(tl.float32), 1.0), 1.0)
        p2 = tl.where(v2 > 0, s2.to(tl.float32) / tl.maximum(v2.to(tl.float32), 1.0), 1.0)
        c1 = S1_COST_L1 + STAGE2_MULT * p1 + MARGIN
        c2 = S1_COST_L2 + STAGE2_MULT * p2 + MARGIN

        pick_l1 = (c1 < BYPASS_THRESH) & (c1 <= c2)
        pick_l2 = (c2 < BYPASS_THRESH) & (c2 < c1)
        pick_any = pick_l1 | pick_l2
        g_l1 = tl.where(pick_l1, PRUNE_MODE_ID, 0).to(tl.int32)
        g_l2 = tl.where(pick_l2, PRUNE_MODE_ID, 0).to(tl.int32)
        g_any = tl.where(pick_any, PRUNE_MODE_ID, 0).to(tl.int32)
        tl.store(DstGateL1_ptr, g_l1)
        tl.store(DstGateL2_ptr, g_l2)
        tl.store(DstGateAny_ptr, g_any)
        # Report winning (or lower-cost) p_hat into DstStats[0..1]
        use_l1_stat = c1 <= c2
        tl.store(DstStats_ptr + 0, tl.where(use_l1_stat, s1, s2))
        tl.store(DstStats_ptr + 1, tl.where(use_l1_stat, v1, v2))
        if HAS_GATE_F32:
            tl.store(GateF32_ptr, g_any.to(tl.float32))


# ---------------------------------------------------------------------------
# Public Python API (CUDA Graph Safe, Zero Host Sync)
# ---------------------------------------------------------------------------


def compute_k_norm(k: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Precompute outward-rounded FP32 Euclidean norms ||k_x||_2 for FP8 K [N, 128]."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for compute_k_norm")
    if k.ndim != 2 or k.shape[1] != 128:
        raise ValueError(f"Expected K shape [N, 128]; got {tuple(k.shape)}")
    n = k.shape[0]
    if out is None:
        out = torch.empty((n,), device=k.device, dtype=torch.float32)
    block_n = 128
    grid = ((n + block_n - 1) // block_n,)
    _k_norm_fp8_kernel[grid](
        k,
        out,
        n,
        BLOCK_N=block_n,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return out


def compute_k_scale_norm(
    k: torch.Tensor,
    k_scale: torch.Tensor,
    *,
    k_norm_out: Optional[torch.Tensor] = None,
    k_sn_out: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute both 1D k_norm [N] and packed float2 k_sn [N, 2] = [k_scale, k_norm] in one pass."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for compute_k_scale_norm")
    if k.ndim != 2 or k.shape[1] != 128:
        raise ValueError(f"Expected K shape [N, 128]; got {tuple(k.shape)}")
    n = k.shape[0]
    if k_norm_out is None:
        k_norm_out = torch.empty((n,), device=k.device, dtype=torch.float32)
    if k_sn_out is None:
        k_sn_out = torch.empty((n, 2), device=k.device, dtype=torch.float32)
    block_n = 128
    grid = ((n + block_n - 1) // block_n,)
    _k_scale_norm_fp8_kernel[grid](
        k,
        k_scale,
        k_norm_out,
        k_sn_out,
        gate if gate is not None else k_norm_out,
        n,
        BLOCK_N=block_n,
        GATED=gate is not None,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return k_norm_out, k_sn_out


def check_npos_shortcircuit(
    weights: torch.Tensor,
    d_gate_mode: torch.Tensor,
    d_gate_stats: torch.Tensor,
    *,
    heads: int,
    num_slots: int,
    max_pos_frac: float = 0.65,
) -> None:
    """1-CTA atomic-free stratified pre-check (~4-6 us): bypass if >65% of sampled weights > 0."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for check_npos_shortcircuit")
    m = weights.shape[0]
    mode_id = default_gate_mode_id(heads, num_slots)
    max_num = int(round(max_pos_frac * 100.0))
    # Sample 8,192 weights (128 rows for H64, 256 rows for H32 -> 32 KiB single-CTA read, ~8 us!)
    sample_rows = 128 if heads == 64 else 256
    row_stride = max(1, m // sample_rows)
    _npos_stratified_1cta_kernel[(1,)](
        weights,
        d_gate_mode,
        d_gate_stats,
        m,
        row_stride,
        H=heads,
        MAX_POS_NUM=max_num,
        MAX_POS_DEN=100,
        INIT_PRUNE_MODE=mode_id,
        SAMPLE_ROWS=sample_rows,
        num_warps=4,
    )


def prepare_retained_prefix_samples(bank, starts, ends, prefix_mask, uniform, gate, out,
                                    *, num_keys, top_k, banks, bank_span):
    """Interleave 16 stratified prefix keys and 16 visible keys from the previous K3."""
    m = starts.numel()
    if (top_k % banks or top_k < 32 or out.shape != (m, 32)
            or uniform.numel() != 32 or prefix_mask.numel() != (num_keys + 255) // 256):
        raise ValueError("Invalid retained-prefix sampling shape")
    _retained_prefix_samples_kernel[(triton.cdiv(m, 16),)](
        bank, starts, ends, prefix_mask, uniform, gate, out, m, num_keys,
        ROW_STRIDE=bank.stride(0), BANK_SPAN=bank_span, TOP=top_k, BANKS=banks,
        BLOCK_ROWS=16, num_warps=4,
    )


def make_w02_sample_key_ids(
    prefix_wave_tiles: torch.Tensor, *, num_samples: int = 32
) -> torch.Tensor:
    """Deterministically pick stratified physical key IDs (default 32) from W0..W2 256-key tiles."""
    tiles = prefix_wave_tiles.reshape(-1)
    nt = tiles.numel()
    idx = torch.linspace(0, max(0, nt - 1), steps=num_samples, device=tiles.device).long()
    picked_tiles = tiles[idx].to(torch.int32)
    in_tile = ((torch.arange(num_samples, device=tiles.device, dtype=torch.int32) * 37 + 13) & 255)
    return picked_tiles * 256 + in_tile


def build_gate_sample_row_ids(
    m: int,
    *,
    group_size: int = 4,
    num_sample_groups: int = 32,
    device: torch.device,
) -> torch.Tensor:
    """Return exact query row indices read by eval_w2_online_gate (default 128 rows for M=8192)."""
    total_groups = m // group_size
    eff_groups = min(num_sample_groups, max(1, total_groups))
    g_stride = max(1, total_groups // eff_groups)
    rows = [
        grp * g_stride * group_size + q_off
        for grp in range(eff_groups)
        if grp * g_stride * group_size + group_size <= m
        for q_off in range(group_size)
    ]
    if not rows:
        rows = list(range(min(m, group_size)))
    return torch.tensor(rows, device=device, dtype=torch.int32)


def prepare_q_probe(
    q: torch.Tensor,
    weights: torch.Tensor,
    thresholds: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    samp_ids: torch.Tensor,
    d_gate_mode: torch.Tensor,
    *,
    num_slots: int,
    num_neg_dirs: int = 2,
    use_relu_trick: bool = False,
    em_iters: int = 2,
    pgd_steps: int = 2,
    q_probe_out: Optional[torch.Tensor] = None,
    w_probe_out: Optional[torch.Tensor] = None,
    guard_out: Optional[torch.Tensor] = None,
    scratch_out: Optional[torch.Tensor] = None,
    coeff_out: Optional[torch.Tensor] = None,
    row_ids: Optional[torch.Tensor] = None,
    skip_if_gate_nonzero: Optional[torch.Tensor] = None,
    alternate_l2_gate: Optional[torch.Tensor] = None,
    _pack_both: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly certified Q_probe [M, S, 128] FP8, W_probe [M, S] FP32, Guard [M, 2] FP32.

    Decomposed into three zero-spill Triton micro-kernels sharing Q in hot B200 L2 cache:
      - Kernel A  (`_prep_pos_and_gram_kernel`) : positive scatter + merged u + TF32/Weyl spectral bound
      - Kernel B1 (`_prep_neg_fit_kernel`)      : continuous a in [0,1]^H on N_SAMP=32 W0..W2 keys
      - Kernel B2 (`_prep_neg_encode_kernel`)   : v_l = c_l @ Q -> 1D FP32 hi+lo FP8 encode + Guard
    Supports optional `row_ids` subset (e.g., 128 gate sample rows in ~35 us before gating) and
    `skip_if_gate_nonzero` (to avoid re-running full prep when W2 already prepared all M rows).
    Zero host sync; 100% CUDA Graph safe when outputs + scratch_out + coeff_out are preallocated.
    """
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for prepare_q_probe")
    if q.ndim != 3 or q.shape[2] != 128:
        raise ValueError(f"Expected Q shape [M, H, 128]; got {tuple(q.shape)}")
    m, heads, _ = q.shape
    m_raw = validate_probe_config(heads, num_slots, num_neg_dirs)
    dual = alternate_l2_gate is not None or _pack_both
    if _pack_both and (row_ids is None or num_neg_dirs != 1 or
                       any(b is None for b in (q_probe_out, w_probe_out, guard_out, scratch_out, coeff_out))):
        raise ValueError("packed gate preparation requires sample rows and both output planes")
    if alternate_l2_gate is not None and (num_neg_dirs != 1 or row_ids is not None):
        raise ValueError("alternate_l2_gate requires a full L=1/L=2 preparation")
    if samp_ids.ndim == 2:
        if samp_ids.shape[0] != m or samp_ids.stride(1) != 1:
            raise ValueError("Per-row sample IDs must have M rows and contiguous columns")
        n_samp = samp_ids.shape[1]
        sample_row_stride = samp_ids.stride(0)
    elif samp_ids.ndim == 1:
        n_samp = samp_ids.numel()
        sample_row_stride = 0
    else:
        raise ValueError("Expected a vector or an [M, samples] table of sample IDs")
    if n_samp not in (16, 32, 64):
        raise ValueError(f"Expected samp_ids length in (16, 32, 64); got {n_samp}")

    scratch_cols = 8 if num_neg_dirs == 0 else 4
    coeff_dirs = 2 if dual or num_neg_dirs == 0 else num_neg_dirs
    if q_probe_out is None:
        q_probe_out = torch.empty((m, num_slots, 128), device=q.device, dtype=torch.float8_e4m3fn)
    if w_probe_out is None:
        w_probe_out = torch.empty((m, num_slots), device=q.device, dtype=torch.float32)
    if guard_out is None:
        guard_out = torch.empty((m, 2), device=q.device, dtype=torch.float32)
    if scratch_out is None:
        scratch_out = torch.empty((m, scratch_cols), device=q.device, dtype=torch.float32)
    if coeff_out is None:
        coeff_out = torch.empty((m, coeff_dirs, heads), device=q.device, dtype=torch.float32)

    has_row_ids = row_ids is not None
    row_ids_ptr = row_ids if has_row_ids else d_gate_mode
    grid_n = int(row_ids.numel()) if has_row_ids else m
    has_skip_gate = skip_if_gate_nonzero is not None
    skip_ptr = skip_if_gate_nonzero if has_skip_gate else d_gate_mode

    # Gate once per CTA. A full inactive prep otherwise schedules M empty CTAs
    # per stage and direction. Keep small or irregular subsets one row per CTA.
    rows_per_cta = 4 if dual and not has_row_ids and m >= 1024 and m % 4 == 0 else 1
    planes = 2 if _pack_both else 1
    grid = (grid_n // rows_per_cta, planes)
    nw_a = 8 if heads == 64 else 4
    nw_b1 = 4
    nw_b2 = 4
    _prep_pos_and_gram_kernel[(grid_n, planes)](
        q,
        weights,
        d_gate_mode,
        skip_ptr,
        row_ids_ptr,
        q_probe_out,
        w_probe_out,
        scratch_out,
        H=heads,
        S=num_slots,
        M_RAW=m_raw,
        USE_RELU_TRICK=use_relu_trick,
        ADAPTIVE_L=(num_neg_dirs == 0),
        SCRATCH_COLS=scratch_cols,
        HAS_ROW_IDS=has_row_ids,
        HAS_SKIP_GATE=has_skip_gate,
        L2Gate_ptr=alternate_l2_gate, DUAL_L=dual, PACK_BOTH=_pack_both,
        num_warps=nw_a,
    )
    _prep_neg_fit_kernel[grid](
        q,
        weights,
        thresholds,
        k,
        k_scale,
        samp_ids,
        d_gate_mode,
        skip_ptr,
        row_ids_ptr,
        coeff_out,
        q_probe_out,
        w_probe_out,
        scratch_out,
        H=heads,
        S=num_slots,
        NUM_NEG_DIRS=num_neg_dirs,
        N_SAMP=n_samp,
        EM_ITERS=em_iters,
        PGD_STEPS=pgd_steps,
        USE_RELU_TRICK=use_relu_trick,
        SCRATCH_COLS=scratch_cols,
        HAS_ROW_IDS=has_row_ids,
        HAS_SKIP_GATE=has_skip_gate,
        L2Gate_ptr=alternate_l2_gate, DUAL_L=dual, PACK_BOTH=_pack_both,
        ROWS_PER_CTA=rows_per_cta, SAMPLE_ROW_STRIDE=sample_row_stride,
        num_warps=nw_b1,
    )
    _prep_neg_encode_kernel[grid](
        q,
        thresholds,
        d_gate_mode,
        skip_ptr,
        row_ids_ptr,
        scratch_out,
        coeff_out,
        q_probe_out,
        w_probe_out,
        guard_out,
        H=heads,
        S=num_slots,
        M_RAW=m_raw,
        NUM_NEG_DIRS=num_neg_dirs,
        SCRATCH_COLS=scratch_cols,
        HAS_ROW_IDS=has_row_ids,
        HAS_SKIP_GATE=has_skip_gate,
        L2Gate_ptr=alternate_l2_gate, DUAL_L=dual, PACK_BOTH=_pack_both,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=nw_b2,
    )
    return q_probe_out, w_probe_out, guard_out


def eval_w2_online_gate(
    q_probe: torch.Tensor,
    w_probe: torch.Tensor,
    guard: torch.Tensor,
    thresholds: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    k_norm: torch.Tensor,
    w2_tiles: torch.Tensor,
    d_gate_mode: torch.Tensor,
    d_gate_stats: torch.Tensor,
    *,
    heads: int,
    num_slots: int,
    num_neg_dirs: int = 2,
    group_size: int = 4,
    use_relu_trick: bool = False,
    num_sample_groups: int = 32,
    num_sample_tiles: int = 32,
    margin: float = 0.06,
    bypass_thresh: float = 0.94,
    gate_f32_out: Optional[torch.Tensor] = None,
    s1_cost_override: Optional[float] = None,
    s2_mult_override: Optional[float] = None,
    dst_gate_mode: Optional[torch.Tensor] = None,
) -> None:
    """Device-side W2 online auto-gate (~35 us, 0 host sync, CUDA Graph compatible)."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for eval_w2_online_gate")
    m = q_probe.shape[0]
    n = k.shape[0]
    m_raw = validate_probe_config(heads, num_slots, num_neg_dirs)
    mode_id = default_gate_mode_id(heads, num_slots)

    w2_flat = w2_tiles.reshape(-1)
    n_w2_tiles = w2_flat.numel()
    eff_groups = min(num_sample_groups, max(1, m // group_size))
    eff_tiles = min(num_sample_tiles, max(1, n_w2_tiles))
    eff_blocks128 = eff_tiles * 2
    s_pad = 16 if num_slots <= 16 else 32

    d_gate_stats[:2].zero_()

    _w2_online_gate_count_kernel[(eff_groups, eff_blocks128)](
        q_probe,
        w_probe,
        guard,
        thresholds,
        starts,
        ends,
        k,
        k_scale,
        k_norm,
        w2_flat,
        d_gate_mode,
        d_gate_mode,
        d_gate_stats,
        m,
        n,
        n_w2_tiles,
        eff_groups,
        eff_blocks128,
        S=num_slots,
        S_PAD=s_pad,
        M_RAW=m_raw,
        NUM_NEG_DIRS=num_neg_dirs,
        GROUP_SIZE=group_size,
        USE_RELU_TRICK=use_relu_trick,
        HAS_SKIP_GATE=False,
        num_warps=4,
    )

    s1_cost = (
        float(s1_cost_override)
        if s1_cost_override is not None
        else stage1_cost_ratio(heads, num_slots, group_size)
    )
    s2_mult = (
        float(s2_mult_override)
        if s2_mult_override is not None
        else (1.12 if (heads == 32 and group_size == 4) else 1.08)
    )
    has_gate_f32 = gate_f32_out is not None
    gate_f32_ptr = gate_f32_out if has_gate_f32 else k_scale
    out_gate = dst_gate_mode if dst_gate_mode is not None else d_gate_mode
    _w2_online_gate_decide_kernel[(1,)](
        d_gate_mode,
        out_gate,
        d_gate_stats,
        gate_f32_ptr,
        STAGE1_COST=s1_cost,
        STAGE2_MULT=s2_mult,
        MARGIN=margin,
        BYPASS_THRESH=bypass_thresh,
        PRUNE_MODE_ID=mode_id,
        HAS_GATE_F32=has_gate_f32,
        num_warps=1,
    )


def eval_w2_online_gate_dual_l(
    q: torch.Tensor,
    weights: torch.Tensor,
    thresholds: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    k_norm: torch.Tensor,
    samp_ids: torch.Tensor,
    row_ids: torch.Tensor,
    w2_tiles: torch.Tensor,
    q_probe_buf: torch.Tensor,
    w_probe_buf: torch.Tensor,
    guard_buf: torch.Tensor,
    scratch_buf: torch.Tensor,
    coeff_buf: torch.Tensor,
    src_gate_mode: torch.Tensor,
    dst_gate_l1: torch.Tensor,
    dst_gate_l2: torch.Tensor,
    dst_gate_any: torch.Tensor,
    dst_stats: torch.Tensor,
    tmp_stats_l1: torch.Tensor,
    tmp_stats_l2: torch.Tensor,
    *,
    heads: int,
    num_slots: int,
    group_size: int = 4,
    use_relu_trick: bool = False,
    num_sample_groups: int = 32,
    num_sample_tiles: int = 32,
    margin: float = 0.04,
    bypass_thresh: float = 0.96,
    s1_cost_l1: float = 0.40,
    s1_cost_l2: float = 0.40,
    s2_mult: float = 3.85,
    gate_f32_out: Optional[torch.Tensor] = None,
    inherit_any: Optional[torch.Tensor] = None,
    inherit_l1: Optional[torch.Tensor] = None,
    inherit_l2: Optional[torch.Tensor] = None,
    inherit_stats: Optional[torch.Tensor] = None,
    sampled_planes: Optional[Tuple[torch.Tensor, ...]] = None,
    reuse_samples: bool = False,
    count_partials: Optional[torch.Tensor] = None,
) -> None:
    """Select dense, L=1 or L=2 using sampled rows on the device.

    With sampled_planes, fit both directions in parallel into disjoint compact buffers.
    A later gate can reuse these fits with its own key tiles and thresholds.
    When inherit_any is nonzero, preserve the previous wave's full fit and mode.
    """
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for eval_w2_online_gate_dual_l")
    m = q.shape[0]
    n = k.shape[0]
    mode_id = default_gate_mode_id(heads, num_slots)
    w2_flat = w2_tiles.reshape(-1)
    n_w2_tiles = w2_flat.numel()
    eff_groups = min(num_sample_groups, max(1, m // group_size))
    eff_tiles = min(num_sample_tiles, max(1, n_w2_tiles))
    eff_blocks128 = eff_tiles * 2
    s_pad = 16 if num_slots <= 16 else 32
    has_inherit = inherit_any is not None
    skip_ptr = inherit_any if has_inherit else src_gate_mode

    num_parts = eff_groups * eff_blocks128 if count_partials is not None else 0
    if count_partials is not None:
        if sampled_planes is None or count_partials.numel() < 4 * num_parts:
            raise ValueError("dual gate needs both sampled planes and four integers per count tile")
    if not num_parts:
        tmp_stats_l1[:2].zero_()
        tmp_stats_l2[:2].zero_()

    if reuse_samples and sampled_planes is None:
        raise ValueError("reusing gate samples requires saved probe planes")
    packed = sampled_planes is not None
    if packed and not reuse_samples:
        qp, wp, guards, scratch, coeff = sampled_planes
        prepare_q_probe(
            q, weights, thresholds, k, k_scale, samp_ids, src_gate_mode,
            num_slots=num_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
            q_probe_out=qp, w_probe_out=wp, guard_out=guards,
            scratch_out=scratch, coeff_out=coeff, row_ids=row_ids,
            skip_if_gate_nonzero=inherit_any, _pack_both=True,
        )
    # A single 3D launch evaluates both directions. For L=1 the last negative
    # pair is also its first pair, so the same max reduction serves both planes.
    passes = ((2, count_partials),) if num_parts else ((1, tmp_stats_l1), (2, tmp_stats_l2))
    for nd, stats in passes:
        if num_parts:
            q_eval, w_eval, g_eval = sampled_planes[:3]
        elif packed:
            q_eval, w_eval, g_eval = (buf[nd - 1] for buf in sampled_planes[:3])
        else:
            q_eval, w_eval, g_eval = prepare_q_probe(
                q, weights, thresholds, k, k_scale, samp_ids, src_gate_mode,
                num_slots=num_slots, num_neg_dirs=nd, use_relu_trick=use_relu_trick,
                q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                scratch_out=scratch_buf, coeff_out=coeff_buf, row_ids=row_ids,
                skip_if_gate_nonzero=inherit_any,
            )
        _w2_online_gate_count_kernel[(eff_groups, eff_blocks128, 2 if num_parts else 1)](
            q_eval, w_eval, g_eval, thresholds, starts, ends, k, k_scale, k_norm,
            w2_flat, src_gate_mode, skip_ptr, stats, m, n, n_w2_tiles,
            eff_groups, eff_blocks128, S=num_slots, S_PAD=s_pad,
            M_RAW=num_slots - 1 - 2 * nd, NUM_NEG_DIRS=nd, GROUP_SIZE=group_size,
            USE_RELU_TRICK=use_relu_trick, HAS_SKIP_GATE=has_inherit,
            PACKED_ROWS=packed, DUAL_PLANES=bool(num_parts), num_warps=4,
        )

    # 3) 1-thread on-device winner selection
    has_gate_f32 = gate_f32_out is not None
    gate_f32_ptr = gate_f32_out if has_gate_f32 else k_scale
    inh_any_ptr = inherit_any if has_inherit else src_gate_mode
    inh_l1_ptr = inherit_l1 if has_inherit else src_gate_mode
    inh_l2_ptr = inherit_l2 if has_inherit else src_gate_mode
    inh_st_ptr = inherit_stats if has_inherit else dst_stats
    _w2_online_gate_decide_dual_l_kernel[(1,)](
        src_gate_mode,
        tmp_stats_l1,
        tmp_stats_l2,
        dst_gate_l1,
        dst_gate_l2,
        dst_gate_any,
        dst_stats,
        gate_f32_ptr,
        inh_any_ptr,
        inh_l1_ptr,
        inh_l2_ptr,
        inh_st_ptr,
        count_partials,
        NUM_PARTS=num_parts, BLOCK_PARTS=triton.next_power_of_2(max(1, num_parts)),
        S1_COST_L1=float(s1_cost_l1),
        S1_COST_L2=float(s1_cost_l2),
        STAGE2_MULT=float(s2_mult),
        MARGIN=float(margin),
        BYPASS_THRESH=float(bypass_thresh),
        PRUNE_MODE_ID=mode_id,
        HAS_GATE_F32=has_gate_f32,
        HAS_INHERIT=has_inherit,
        num_warps=1,
    )


# ---------------------------------------------------------------------------
# Reference Exact Upper-Bound Evaluator (For Unit Tests & 0-Violation Audits)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_probe_ub_reference(
    q_probe: torch.Tensor,     # [B, S, 128] float8_e4m3fn
    w_probe: torch.Tensor,     # [B, S] float32
    guard: torch.Tensor,       # [B, 2] float32
    k: torch.Tensor,           # [N_sub, 128] float8_e4m3fn
    k_scale: torch.Tensor,     # [N_sub] float32
    k_norm: torch.Tensor,      # [N_sub] float32
    *,
    num_neg_dirs: int = 2,
    use_relu_trick: bool = False,
) -> torch.Tensor:
    """Reference FP32 evaluator matching the exact Stage-1 SMEM-Compact K2 UB formula."""
    s = q_probe.shape[1]
    m_raw = s - 1 - 2 * num_neg_dirs
    qf = q_probe.float()
    kf = k.float()
    wf = w_probe.float()
    alpha = k_scale.float().reshape(-1)
    kn = k_norm.float().reshape(-1)

    dots = torch.einsum("bsd,nd->bsn", qf, kf)  # [B, S, N_sub]
    pos_mult = 2.0 if use_relu_trick else 1.0
    pos_sum = (dots[:, : m_raw + 1, :].clamp_min(0.0) * (wf[:, : m_raw + 1] * pos_mult).unsqueeze(-1)).sum(dim=1)

    neg0 = (
        dots[:, m_raw + 1, :] * wf[:, m_raw + 1].unsqueeze(-1)
        + dots[:, m_raw + 2, :] * wf[:, m_raw + 2].unsqueeze(-1)
    )
    if num_neg_dirs == 1:
        neg_ded = neg0.clamp_min(0.0)
    else:
        neg1 = (
            dots[:, m_raw + 3, :] * wf[:, m_raw + 3].unsqueeze(-1)
            + dots[:, m_raw + 4, :] * wf[:, m_raw + 4].unsqueeze(-1)
        )
        neg_ded = torch.maximum(neg0, neg1).clamp_min(0.0)

    c_g = guard[:, 0].unsqueeze(1)
    eta = guard[:, 1].unsqueeze(1)
    ub = (pos_sum - neg_ded + c_g * kn.unsqueeze(0) + eta) * alpha.unsqueeze(0)
    bad_row = (~torch.isfinite(c_g)) | (~torch.isfinite(eta))
    if bad_row.any():
        ub[bad_row.squeeze(1), :] = float("inf")
    bad_k = (~torch.isfinite(alpha)) | (~torch.isfinite(kn)) | (alpha < 0.0)
    if bad_k.any():
        ub[:, bad_k] = float("inf")
    return ub


def pack_h32_probe_slots(q, w, packed_q, packed_w, gate_l1, gate_l2):
    """Transpose (query, slot) within four rows; zero-pad the last group."""
    m, slots, dim = q.shape
    assert dim == 128 and slots == 16
    _pack_h32_probe_slots[(triton.cdiv(m, 4), slots // 4)](
        q.view(torch.uint8), w, packed_q, packed_w, gate_l1, gate_l2, m, slots,
        num_warps=4,
    )


def select_h32_width(small_mode, small_l1, small_l2, small_stats, mode, l1, l2, stats, f32_mode, w2_mode, large_only, small_slots):
    _select_h32_width_kernel[(1,)](small_mode, small_l1, small_l2, small_stats, mode, l1, l2, stats,
                                  f32_mode,w2_mode,large_only,SMALL_COST=0.40 if small_slots==8 else 0.48,
                                  S2_COST=6.5,num_warps=1)
