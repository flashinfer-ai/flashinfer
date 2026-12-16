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
"""RatchetTopK Phase 4A for SM100 MXFP4 (H=32, E2M1 + UE8M0): Exact Metric-Aware Pruning.

All runtime kernels are 100% device-side (zero host sync / `.item()`), CUDA Graph capturable,
and strictly certified to 0.0 ULP (zero false prunes on valid keys, `+inf` on any `ue8m0 == 255`
or non-finite inputs):
  - Exact PyTorch & in-register Triton MXFP4 (E2M1FN + UE8M0FNU) decode/encode & `mxfp4_hilo`.
  - `fit_geom_mean_metric_mxfp4_device`: prefix metric fit via `jacobi_eigh_128` + FP64 polish
    + Neumann-series 0.0 ULP certificate (`delta < 0.05`) + 2-component BF16 splits.
  - `compute_k_norm_metric_mxfp4`: BF16-TC (`BLOCK_N=128, BLOCKS_PER_CTA=4`) certified key norms.
  - `prepare_q_probe_mxfp4_phase4a`: raw packed positive head copy (zero re-quantization loss),
    per-row `min(ProdMerge_mxfp4, DropIn_CoupledRho)` in `M*` metric, negative EM+PGD fit on
    dequantized prefix keys, 2-slot `mxfp4_hilo` (`w_hi = w_lo = 1.0`), preloaded `[16, 128]`
    BF16-TC `||u_res||_{M^{-1}}` / `||v_res||_{M^{-1}}` certification, `gamma_mma = 0.0011`,
    and direct emission of `sf_q_probe` in `[N_padded, num_macro_blocks]` (`stride=(1, N_padded)`)
    layout expected by `fp4_probe_filter.py`.
  - `check_npos_shortcircuit_mxfp4`, `eval_w2_online_gate_dual_l_mxfp4`, `select_mxfp4_width`:
    zero-host-sync blind prefix auto-router between `L=1`/`L=2`, `S=20`/`S=24`, and Dense K2.
"""

from typing import Optional, Tuple

import torch

from .ratchet_phase4a import _spd_sqrt_invsqrt_fp64_addmm
from .ratchet_probe_prep import (
    GATE_DENSE,
    GATE_PRUNE_S16,
    GATE_PRUNE_S20,
    GATE_PRUNE_S24,
    GATE_STATS_LEN,
    _HAS_TRITON,
    _npos_stratified_1cta_kernel,
    _prep_mode,
    _w2_online_gate_decide_dual_l_kernel,
    build_gate_sample_row_ids,
    make_w02_sample_key_ids,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl
    from .ratchet_phase4a import _maxcut_and_subset_bounds_fast


# SM100 tcgen05 kind::mxf4 arithmetic rounding guard (> 2^-10)
MXFP4_GAMMA_MMA = 0.0011

_E2M1_LUT_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def mxfp4_probe_macro_geometry(probe_slots: int) -> Tuple[int, int, int, int, int]:
    """Return SM100 TMEM-safe (block_q_macro, num_subgroups, N, N_padded, num_math_warps).

    Matches `fp4_probe_filter.mxfp4_probe_macro_geometry` identically without requiring `cutlass`.
    """
    if probe_slots == 16:
        return 8, 2, 128, 128, 8
    if probe_slots == 20:
        return 8, 2, 160, 256, 8
    if probe_slots == 24:
        return 8, 2, 192, 256, 8
    raise ValueError(f"Unsupported MXFP4 probe width {probe_slots}; expected one of (16, 20, 24)")


def mxfp4_gate_mode_id(num_slots: int) -> int:
    """Map MXFP4 H=32 probe width S in (16, 20, 24) to canonical device gate-mode ID."""
    if num_slots == 16:
        return GATE_PRUNE_S16
    if num_slots == 20:
        return GATE_PRUNE_S20
    if num_slots == 24:
        return GATE_PRUNE_S24
    raise ValueError(f"Unsupported MXFP4 probe width {num_slots}; expected one of (16, 20, 24)")


def validate_mxfp4_probe_config(heads: int, num_slots: int, num_neg_dirs: int) -> int:
    """Validate (heads=32, num_slots in {16,20,24}, num_neg_dirs in {1,2}) and return m_raw."""
    if heads != 32:
        raise ValueError(f"MXFP4 Phase 4A requires heads=32; got {heads}")
    if num_slots not in (16, 20, 24):
        raise ValueError(f"MXFP4 Phase 4A requires num_slots in (16, 20, 24); got {num_slots}")
    if num_neg_dirs not in (1, 2):
        raise ValueError(f"MXFP4 Phase 4A requires num_neg_dirs in (1, 2); got {num_neg_dirs}")
    m_raw = num_slots - 1 - 2 * num_neg_dirs
    if m_raw < 1:
        raise ValueError(
            f"Invalid MXFP4 slot allocation: heads={heads}, num_slots={num_slots}, "
            f"num_neg_dirs={num_neg_dirs} -> m_raw={m_raw}"
        )
    return m_raw


def alloc_sf_q_probe(m: int, num_slots: int, device: torch.device) -> torch.Tensor:
    """Allocate `sf_q_probe` in exact `fp4_probe_filter` layout: [N_padded, num_macro_blocks] int32,
    stride=(1, N_padded), with padding slots zeroed (2^-127, never NaN 0xFF).
    """
    block_q_macro, _, _, n_padded, _ = mxfp4_probe_macro_geometry(num_slots)
    num_macro_blocks = (m + block_q_macro - 1) // block_q_macro
    storage = torch.zeros((num_macro_blocks, n_padded), device=device, dtype=torch.int32)
    return storage.t()


def _as_uint8_packed(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _as_sf_int32(sf: torch.Tensor, expected_shape: Tuple[int, ...]) -> torch.Tensor:
    if sf.dtype == torch.uint8:
        return sf.contiguous().view(torch.int32).reshape(expected_shape)
    return sf.contiguous().view(torch.int32).reshape(expected_shape)


# ---------------------------------------------------------------------------
# 1. Exact PyTorch MXFP4 (E2M1FN + UE8M0FNU) Decode / Encode Helpers
# ---------------------------------------------------------------------------


def _ue8m0_u8_to_f32_torch(u8: torch.Tensor) -> torch.Tensor:
    """Exact OCP UE8M0FNU decode: 0 -> 2^-127 (0x00400000), 1..254 -> 2^(u-127), 255 -> NaN."""
    u = u8.to(torch.int32)
    bits = torch.where(
        u == 255,
        torch.full_like(u, 0x7FC00000),
        torch.where(u == 0, torch.full_like(u, 0x00400000), u << 23),
    )
    return bits.view(torch.float32)


def has_nan_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """Return bool tensor flagging any row containing an `ue8m0 == 255` (NaN) scale byte."""
    if scale.dtype == torch.uint8:
        u8 = scale
    else:
        u8 = scale.contiguous().view(torch.uint8).reshape(*scale.shape, 4)
    return (u8 == 255).any(dim=-1)


@torch.no_grad()
def _e2m1_nib_to_f32_torch(nib_i32: torch.Tensor) -> torch.Tensor:
    """Pure-GPU bit-exact E2M1 nibble [0..15] -> FP32 decode (zero CPU->GPU copies, CUDA Graph safe)."""
    mag = nib_i32 & 7
    norm_bits = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
    mag_f32 = torch.where(mag <= 1, mag.float() * 0.5, norm_bits.view(torch.float32))
    return torch.where((nib_i32 & 8) != 0, -mag_f32, mag_f32)


@torch.no_grad()
def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact OCP MXFP4 decode: packed `[..., 64]` uint8 + scale `[...]` int32 (or `[..., 4]` uint8)
    -> `[..., 128]` float32. Handles `ue8m0 == 0` (2^-127) and `ue8m0 == 255` (NaN) bit-exactly.
    """
    p_u8 = _as_uint8_packed(packed)
    if p_u8.shape[-1] != 64:
        raise ValueError(f"Expected packed MXFP4 last dim 64; got {tuple(p_u8.shape)}")
    lead = p_u8.shape[:-1]

    lo = (p_u8 & 0x0F).to(torch.int32)
    hi = ((p_u8 >> 4) & 0x0F).to(torch.int32)
    raw = torch.empty((*lead, 128), device=p_u8.device, dtype=torch.float32)
    raw[..., 0::2] = _e2m1_nib_to_f32_torch(lo)
    raw[..., 1::2] = _e2m1_nib_to_f32_torch(hi)

    if scale.dtype == torch.uint8:
        u8 = scale.reshape(*lead, 4)
    else:
        u8 = scale.contiguous().view(torch.uint8).reshape(*lead, 4)
    sf_f32 = _ue8m0_u8_to_f32_torch(u8)  # [..., 4]
    return (raw.view(*lead, 4, 32) * sf_f32.unsqueeze(-1)).reshape(*lead, 128)


@torch.no_grad()
def encode_mxfp4_single(
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact OCP MXFP4 RNE encoder: `v` `[..., 128]` float32 -> `(packed_u8 [..., 64], sf_i32 [...], v_hat [..., 128])`.

    Matches Triton `_encode_mxfp4_single_f32` bit-for-bit across all normal, subnormal, and zero blocks.
    """
    if v.shape[-1] != 128:
        raise ValueError(f"Expected last dim 128; got {tuple(v.shape)}")
    lead = v.shape[:-1]
    v_f32 = v.float().reshape(*lead, 4, 32)
    v_clean = torch.where(torch.isfinite(v_f32) & (v_f32.abs() < 1.0e38), v_f32, torch.zeros_like(v_f32))

    amax = v_clean.abs().amax(dim=-1)  # [..., 4]
    ratio = amax / 6.0
    rbits = ratio.view(torch.int32)
    exp_raw = (rbits >> 23) & 0xFF
    mant = rbits & 0x7FFFFF

    u_sub = torch.where(mant <= 0x400000, torch.zeros_like(exp_raw), torch.ones_like(exp_raw))
    u_norm = (exp_raw + (mant > 0).to(torch.int32)).clamp_max(254)
    u = torch.where(
        amax == 0.0,
        torch.full_like(exp_raw, 127),
        torch.where(exp_raw == 0, u_sub, u_norm),
    ).to(torch.uint8)  # [..., 4] in 0..254

    sf_f32 = _ue8m0_u8_to_f32_torch(u)  # [..., 4]
    v_scaled = torch.where(amax.unsqueeze(-1) > 0.0, v_clean / sf_f32.unsqueeze(-1), torch.zeros_like(v_clean))

    z = v_scaled.abs().clamp_max(6.0)
    code = (z > 0.25).to(torch.uint8)
    code = code + (z >= 0.75).to(torch.uint8)
    code = code + (z > 1.25).to(torch.uint8)
    code = code + (z >= 1.75).to(torch.uint8)
    code = code + (z > 2.5).to(torch.uint8)
    code = code + (z >= 3.5).to(torch.uint8)
    code = code + (z > 5.0).to(torch.uint8)
    neg = (v_scaled < 0.0) & (code != 0)
    nib = code | (neg.to(torch.uint8) << 3)  # [..., 4, 32]

    v_hat = (_e2m1_nib_to_f32_torch(nib.to(torch.int32)) * sf_f32.unsqueeze(-1)).reshape(*lead, 128)

    nib_flat = nib.reshape(*lead, 64, 2)
    packed_u8 = (nib_flat[..., 0] | (nib_flat[..., 1] << 4)).contiguous()
    sf_i32 = u.contiguous().view(torch.int32).reshape(*lead)
    return packed_u8, sf_i32, v_hat


@torch.no_grad()
def encode_mxfp4_hilo(
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-slot residual MXFP4 encoder (`mxfp4_hilo`, `w_hi = w_lo = 1.0`).

    Returns `(hi_u8, hi_sf, v_hi_hat, lo_u8, lo_sf, v_lo_hat)`.
    """
    hi_u8, hi_sf, v_hi_hat = encode_mxfp4_single(v)
    lo_u8, lo_sf, v_lo_hat = encode_mxfp4_single(v.float() - v_hi_hat)
    return hi_u8, hi_sf, v_hi_hat, lo_u8, lo_sf, v_lo_hat


def unpack_sf_q_probe(sf_q_probe: torch.Tensor, m: int, num_slots: int) -> torch.Tensor:
    """Extract logical `[M, S]` int32 scales from `[N_padded, num_macro_blocks]` (`stride=(1, N_padded)`)."""
    if sf_q_probe.ndim == 2 and sf_q_probe.shape == (m, num_slots):
        return sf_q_probe
    block_q_macro, _, n_cols, n_padded, _ = mxfp4_probe_macro_geometry(num_slots)
    num_macro = (m + block_q_macro - 1) // block_q_macro
    if sf_q_probe.shape != (n_padded, num_macro):
        raise ValueError(
            f"Expected sf_q_probe shape ({n_padded}, {num_macro}) or ({m}, {num_slots}); "
            f"got {tuple(sf_q_probe.shape)}"
        )
    # sf_q_probe.t() is [num_macro, N_padded] contiguous
    blocks = sf_q_probe.t()[:, :n_cols].reshape(num_macro * block_q_macro, num_slots)
    return blocks[:m].contiguous()


# ---------------------------------------------------------------------------
# 2. In-Register Triton MXFP4 Decode / Encode Primitives
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _e2m1_nibble_to_f32(nib):
        """Exact branch-free E2M1FN nibble (int32 in 0..15) -> float32 (zero LUT loads)."""
        code = nib & 7
        norm_bits = ((126 + (code >> 1)) << 23) | ((code & 1) << 22)
        sub_bits = tl.where(code == 1, 0x3F000000, 0)
        mag_bits = tl.where(code >= 2, norm_bits, sub_bits)
        mag_f32 = mag_bits.to(tl.float32, bitcast=True)
        return tl.where((nib & 8) != 0, -mag_f32, mag_f32)

    @triton.jit
    def _ue8m0_byte_to_f32(u_i32):
        """Exact OCP UE8M0FNU byte (int32 in 0..255) -> float32:
          0      -> 2^-127 (0x00400000, subnormal float32)
          1..254 -> 2^(u - 127) (u << 23)
          255    -> quiet NaN (0x7FC00000)
        """
        u = u_i32.to(tl.int32)
        bits = tl.where(u == 255, 0x7FC00000, tl.where(u == 0, 0x00400000, u << 23))
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _pow2_scale_inv(amax_f32):
        """Return exact power-of-2 `(scale, inv_scale)` from finite non-negative `amax_f32`.

        Preserves MXFP4 1-bit mantissa exactly under BF16 conversion and eliminates
        overflow/underflow across the entire UE8M0 exponent range [2^-127, 2^127].
        """
        bits = amax_f32.to(tl.int32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        is_zero_or_bad = (amax_f32 <= 0.0) | (exp == 255)
        is_sub = (exp == 0) & (~is_zero_or_bad)

        sc_norm = exp << 23
        inv_norm = tl.where(exp == 254, 0x00400000, (254 - exp) << 23)

        sc_bits = tl.where(is_zero_or_bad, 0x3F800000, tl.where(is_sub, 0x00400000, sc_norm))
        inv_bits = tl.where(is_zero_or_bad, 0x3F800000, tl.where(is_sub, 254 << 23, inv_norm))
        return sc_bits.to(tl.float32, bitcast=True), inv_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _dequant_mxfp4_128(packed_u8, sf_i32, ROWS: tl.constexpr):
        """In-register MXFP4 dequant: `[ROWS, 64]` uint8 + `[ROWS]` int32 -> (`[ROWS, 128]` f32, `[ROWS]` bool)."""
        p_i32 = packed_u8.to(tl.int32)
        lo_f32 = _e2m1_nibble_to_f32(p_i32 & 0x0F)
        hi_f32 = _e2m1_nibble_to_f32((p_i32 >> 4) & 0x0F)
        raw_f32 = tl.reshape(tl.join(lo_f32, hi_f32), (ROWS, 128))

        sf_u32 = sf_i32.to(tl.uint32, bitcast=True)
        blk_shift = ((tl.arange(0, 128) >> 5) << 3).to(tl.uint32)
        sf_bytes = ((sf_u32[:, None] >> blk_shift[None, :]) & 0xFF).to(tl.int32)
        sf_f32 = _ue8m0_byte_to_f32(sf_bytes)

        g4 = (tl.arange(0, 4) * 8).to(tl.uint32)
        b4 = ((sf_u32[:, None] >> g4[None, :]) & 0xFF).to(tl.int32)
        has_nan_sf = tl.sum((b4 == 255).to(tl.int32), axis=1) > 0
        return raw_f32 * sf_f32, has_nan_sf

    @triton.jit
    def _encode_mxfp4_single_f32(v_f32):
        """In-register 1D `[128]` float32 -> `(packed_u8 [64], sf_i32 scalar, v_hat_f32 [128])`."""
        v_blk = tl.reshape(v_f32, (4, 32))
        v_clean = tl.where((v_blk == v_blk) & (tl.abs(v_blk) < 1.0e38), v_blk, 0.0)
        amax_4 = tl.max(tl.abs(v_clean), axis=1)  # [4]

        ratio = amax_4 / 6.0
        rbits = ratio.to(tl.int32, bitcast=True)
        exp_raw = (rbits >> 23) & 0xFF
        mant = rbits & 0x7FFFFF

        u_sub = tl.where(mant <= 0x400000, 0, 1)
        u_norm = tl.minimum(exp_raw + tl.where(mant > 0, 1, 0), 254)
        u_4 = tl.where(amax_4 == 0.0, 127, tl.where(exp_raw == 0, u_sub, u_norm))

        scale_4 = _ue8m0_byte_to_f32(u_4)
        v_scaled = tl.where(amax_4[:, None] > 0.0, v_clean / scale_4[:, None], 0.0)

        z = tl.minimum(tl.abs(v_scaled), 6.0)
        code = (z > 0.25).to(tl.int32)
        code = code + (z >= 0.75).to(tl.int32)
        code = code + (z > 1.25).to(tl.int32)
        code = code + (z >= 1.75).to(tl.int32)
        code = code + (z > 2.5).to(tl.int32)
        code = code + (z >= 3.5).to(tl.int32)
        code = code + (z > 5.0).to(tl.int32)
        nib = code | tl.where((v_scaled < 0.0) & (code != 0), 8, 0)

        q_val = _e2m1_nibble_to_f32(nib)
        v_hat_f32 = tl.reshape(q_val * scale_4[:, None], (128,))

        pair = tl.reshape(nib.to(tl.uint8), (64, 2))
        lo, hi = tl.split(pair)
        packed_u8 = lo | (hi << 4)

        g_shifts = tl.arange(0, 4) * 8
        sf_i32 = tl.sum(u_4 << g_shifts, axis=0)
        return packed_u8, sf_i32, v_hat_f32


# ---------------------------------------------------------------------------
# 3. Device-Side Geometric-Mean Metric Fitting (`jacobi_eigh_128` + FP64 Polish)
# ---------------------------------------------------------------------------


@torch.no_grad()
def fit_geom_mean_metric_mxfp4_device(
    k_mxfp4: torch.Tensor,         # [N, 64] uint8 (packed E2M1)
    sfk_raw: torch.Tensor,         # [N] int32 (RAW un-transposed UE8M0) or [N, 4] uint8
    q_mxfp4: torch.Tensor,         # [M, H, 64] uint8 (packed E2M1)
    q_scale: torch.Tensor,         # [M, H] int32 (or [M, H, 4] uint8)
    w_2d: torch.Tensor,            # [M, H] float32 or bf16
    prefix_key_ids: torch.Tensor,  # [N_cal <= 2048] int32 (strictly from prefix waves!)
    metric_row_ids: torch.Tensor,  # [R_cal <= 128] int32 (stratified query rows)
    *,
    m_raw_ref: int = 20,
    shrink: float = 3.0e-3,
    mode: str = "geom_mean_res",   # "geom_mean_res", "geom_mean", "sqrt_whiten", "euclid"
    c_hi_out: Optional[torch.Tensor] = None,
    c_lo_out: Optional[torch.Tensor] = None,
    cinv_hi_t_out: Optional[torch.Tensor] = None,
    cinv_lo_t_out: Optional[torch.Tensor] = None,
    cinv_f32_out: Optional[torch.Tensor] = None,
    metric_meta_out: Optional[torch.Tensor] = None,
    eye_buf: Optional[torch.Tensor] = None,
    eigh_scratch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit & 0.0-ULP-certify MXFP4 metric C_T = (M*)^{1/2}, C_inv_cert = (M*)^{-1/2} / (1 - delta).

    Uses `jacobi_eigh_128` (1-CTA SMEM Householder+QL, ~0.20 ms), 1-step FP64 inverse polish,
    and FP64 Neumann-series certificate (`delta < 0.05`). Zero host sync; 100% CUDA Graph safe.
    """
    dev = k_mxfp4.device
    d = 128
    if eye_buf is None:
        eye_buf = torch.eye(d, device=dev, dtype=torch.float32)
    if c_hi_out is None:
        c_hi_out = torch.empty((d, d), device=dev, dtype=torch.bfloat16)
    if c_lo_out is None:
        c_lo_out = torch.empty((d, d), device=dev, dtype=torch.bfloat16)
    if cinv_hi_t_out is None:
        cinv_hi_t_out = torch.empty((d, d), device=dev, dtype=torch.bfloat16)
    if cinv_lo_t_out is None:
        cinv_lo_t_out = torch.empty((d, d), device=dev, dtype=torch.bfloat16)
    if cinv_f32_out is None:
        cinv_f32_out = torch.empty((d, d), device=dev, dtype=torch.float32)
    if metric_meta_out is None:
        metric_meta_out = torch.empty((4,), device=dev, dtype=torch.float32)

    if mode == "euclid":
        c_hi_out.copy_(eye_buf.to(torch.bfloat16))
        c_lo_out.zero_()
        cinv_hi_t_out.copy_(eye_buf.to(torch.bfloat16))
        cinv_lo_t_out.zero_()
        cinv_f32_out.copy_(eye_buf)
        metric_meta_out.zero_()
        metric_meta_out[2:3].fill_(1.0)
        return c_hi_out, c_lo_out, cinv_hi_t_out, cinv_lo_t_out, cinv_f32_out, metric_meta_out

    if eigh_scratch is None:
        ev_k_buf = torch.empty((d,), device=dev, dtype=torch.float32)
        uk_buf = torch.empty((d, d), device=dev, dtype=torch.float32)
        ev_b_buf = torch.empty((d,), device=dev, dtype=torch.float32)
        ub_buf = torch.empty((d, d), device=dev, dtype=torch.float32)
    else:
        ev_k_buf, uk_buf, ev_b_buf, ub_buf = eigh_scratch

    k_u8 = _as_uint8_packed(k_mxfp4)
    sfk_i32 = _as_sf_int32(sfk_raw, (k_u8.shape[0],))
    q_u8 = _as_uint8_packed(q_mxfp4)
    sfq_i32 = _as_sf_int32(q_scale, (q_u8.shape[0], q_u8.shape[1]))

    eye64 = eye_buf.double()
    eye15 = 1.5 * eye64
    k_ids = prefix_key_ids.long()
    ks = dequant_mxfp4(k_u8.index_select(0, k_ids), sfk_i32.index_select(0, k_ids))
    ks = torch.where(torch.isfinite(ks), ks, torch.zeros_like(ks))

    cov_k = (ks.T @ ks).double() * (1.0 / float(max(1, ks.shape[0])))
    cov_k = 0.5 * (cov_k + cov_k.T)
    tr_k = torch.diagonal(cov_k).mean().clamp_min(1e-12)
    cov_k_norm = (cov_k / tr_k) + shrink * eye64

    sk_h_n, sk_ih_n = _spd_sqrt_invsqrt_fp64_addmm(cov_k_norm, eye15, eye64, n_iters=18)

    if mode == "sqrt_whiten":
        C_T_raw64, C_inv_raw64 = _spd_sqrt_invsqrt_fp64_addmm(sk_ih_n, eye15, eye64, n_iters=12)
    else:
        sk_h64 = sk_h_n * tr_k.sqrt()
        sk_ih64 = sk_ih_n * tr_k.rsqrt()

        r_ids = metric_row_ids.long()
        q_sub = dequant_mxfp4(q_u8.index_select(0, r_ids), sfq_i32.index_select(0, r_ids))
        w_sub = w_2d.index_select(0, r_ids).float()
        q_sub = torch.where(torch.isfinite(q_sub), q_sub, torch.zeros_like(q_sub))
        w_sub = torch.where(torch.isfinite(w_sub), w_sub, torch.zeros_like(w_sub))
        pos_w = w_sub.clamp_min(0.0)
        X_pos = pos_w.unsqueeze(-1) * q_sub

        if mode == "geom_mean_res" and 0 < m_raw_ref < q_sub.shape[1]:
            x_norms = X_pos.norm(dim=-1)
            ranks = (x_norms.unsqueeze(1) > x_norms.unsqueeze(2)).sum(dim=2)
            row_w = torch.where(ranks >= m_raw_ref, 1.0, 0.05) * (pos_w > 0.0).float()
            X_fit = (X_pos * row_w.unsqueeze(-1)).reshape(-1, d)
            denom = row_w.sum().clamp_min(1.0).double()
        else:
            X_fit = X_pos.reshape(-1, d)
            denom = (pos_w > 0.0).float().sum().clamp_min(1.0).double()

        cov_r = (X_fit.T @ X_fit).double() / denom
        cov_r = 0.5 * (cov_r + cov_r.T)
        tr_r = torch.diagonal(cov_r).mean().clamp_min(1e-12)
        cov_r_reg = cov_r + (tr_r * shrink) * eye64

        B64 = sk_h64 @ cov_r_reg @ sk_h64
        B64 = 0.5 * (B64 + B64.T)
        tr_b = torch.diagonal(B64).mean().clamp_min(1e-12)
        B_norm = (B64 / tr_b) + 5.0e-5 * eye64

        b_h64, _ = _spd_sqrt_invsqrt_fp64_addmm(B_norm, eye15, eye64, n_iters=22)
        b_q64, b_iq64 = _spd_sqrt_invsqrt_fp64_addmm(b_h64, eye15, eye64, n_iters=12)

        tr_b_q = tr_b.pow(0.25)
        C_T_raw64 = torch.mm(sk_ih64, b_q64) * tr_b_q
        C_inv_raw64 = torch.mm(b_iq64, sk_h64) / tr_b_q

    # 1-step FP64 Newton-Schulz inverse polish: ||I - C_inv @ C_T||_F -> < 1e-12
    C_inv_raw64 = torch.mm(C_inv_raw64, 2.0 * eye64 - torch.mm(C_T_raw64, C_inv_raw64))

    scale_c = (C_T_raw64 * C_T_raw64).mean().sqrt().clamp_min(1e-12)
    C_T = (C_T_raw64 / scale_c).float()
    C_inv_T = (C_inv_raw64 * scale_c).float()

    # Exact FP64 Neumann-series 0.0 ULP certificate (delta < 0.05)
    E64 = eye64 - (C_inv_T.double() @ C_T.double())
    delta = torch.linalg.matrix_norm(E64, ord="fro").float()
    all_ok = (
        torch.isfinite(delta)
        & (delta < 0.05)
        & torch.isfinite(C_T).all()
        & torch.isfinite(C_inv_T).all()
    )
    C_T_safe = torch.where(all_ok, C_T, eye_buf)
    neumann_mult = torch.where(
        all_ok, 1.0 / (1.0 - delta.clamp(0.0, 0.05)), torch.ones_like(delta)
    )
    C_inv_cert = torch.where(all_ok, C_inv_T * neumann_mult, eye_buf)

    # Certified spectral upper bound ||C_T^{-1}||_2 <= ||C_inv_cert||_2 <= ||P^4||_F^{1/8}
    gram64 = C_inv_cert.double().T @ C_inv_cert.double()
    gram_pow2 = gram64 @ gram64
    gram_pow4 = gram_pow2 @ gram_pow2
    c_inv_spec_ub = (
        torch.linalg.matrix_norm(gram_pow4, ord="fro").clamp_min(1e-30).pow(0.125) * (1.0 + 1e-4)
    ).float()
    c_inv_spec_ub = torch.where(
        all_ok & torch.isfinite(c_inv_spec_ub), c_inv_spec_ub, torch.ones_like(delta)
    )

    # 2-component BF16 splits with exact FP64 residual Frobenius error norms
    c_hi = C_T_safe.to(torch.bfloat16)
    c_lo = (C_T_safe - c_hi.float()).to(torch.bfloat16)
    c_err = torch.linalg.matrix_norm(
        C_T_safe.double() - c_hi.double() - c_lo.double(), ord="fro"
    ).float()

    C_inv_cert_T = C_inv_cert.T.contiguous()
    ci_hi_t = C_inv_cert_T.to(torch.bfloat16)
    ci_lo_t = (C_inv_cert_T - ci_hi_t.float()).to(torch.bfloat16)
    ci_err = torch.linalg.matrix_norm(
        C_inv_cert_T.double() - ci_hi_t.double() - ci_lo_t.double(), ord="fro"
    ).float()

    c_hi_out.copy_(c_hi)
    c_lo_out.copy_(c_lo)
    cinv_hi_t_out.copy_(ci_hi_t)
    cinv_lo_t_out.copy_(ci_lo_t)
    cinv_f32_out.copy_(C_inv_cert)
    metric_meta_out[0] = c_err
    metric_meta_out[1] = ci_err
    metric_meta_out[2] = c_inv_spec_ub
    metric_meta_out[3] = torch.where(all_ok, delta, torch.zeros_like(delta))
    return c_hi_out, c_lo_out, cinv_hi_t_out, cinv_lo_t_out, cinv_f32_out, metric_meta_out


# ---------------------------------------------------------------------------
# 4. Triton Kernels: Metric Key Norm, Q_probe Prep (A / B1 / B2), W2 Gate & Router
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _e2m1_nib_sq(nib):
        """Square of 4-bit E2M1 nibble (sign ignored): code in 0..7 -> {0, 0.25, 1, 2.25, 4, 9, 16, 36}."""
        code = nib & 7
        norm_bits = ((126 + (code >> 1)) << 23) | ((code & 1) << 22)
        sub_bits = tl.where(code == 1, 0x3F000000, 0)
        mag = tl.where(code >= 2, norm_bits, sub_bits).to(tl.float32, bitcast=True)
        return mag * mag

    @triton.jit
    def _k_norm_euclid_mxfp4_kernel(
        K_ptr,          # [N, 64] uint8 (packed E2M1)
        SFK_ptr,        # [N] int32 (RAW un-transposed UE8M0)
        KNorm_ptr,      # [N] float32
        Gate_ptr,       # [1] int32 (optional)
        N,
        BLOCK_N: tl.constexpr,
        GATED: tl.constexpr,
    ):
        """Ultra-fast pure-Euclidean MXFP4 key norm (BLOCK_N=32, 0 spills, ~0.068ms at 1M, 0-bit diff)."""
        if GATED:
            if tl.load(Gate_ptr) == 0:
                return
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_b = tl.arange(0, 64)
        k_u8 = tl.load(
            K_ptr + offs_n[:, None] * 64 + offs_b[None, :],
            mask=mask_n[:, None],
            other=0,
        ).to(tl.int32)
        sfk_u32 = tl.load(
            SFK_ptr + offs_n, mask=mask_n, other=0x7F7F7F7F
        ).to(tl.uint32, bitcast=True)

        sq_pair = _e2m1_nib_sq(k_u8 & 0x0F) + _e2m1_nib_sq((k_u8 >> 4) & 0x0F)
        sq_4 = tl.sum(tl.reshape(sq_pair, (BLOCK_N, 4, 16)), axis=2)

        g4 = (tl.arange(0, 4) * 8).to(tl.uint32)
        u4 = ((sfk_u32[:, None] >> g4[None, :]) & 0xFF).to(tl.int32)
        has_nan = tl.sum((u4 == 255).to(tl.int32), axis=1) > 0

        # Take max exponent strictly over non-zero finite blocks so zero blocks with huge UE8M0 never mask active blocks!
        eff_exp = tl.where((u4 == 255) | (sq_4 == 0.0), 0, u4)
        eff_max = tl.max(eff_exp, axis=1)
        diff = eff_max[:, None] - eff_exp
        rel_sq_bits = tl.where(diff < 63, (127 - 2 * diff) << 23, 0)
        rel_sq = rel_sq_bits.to(tl.float32, bitcast=True)

        sum_rel = tl.sum(sq_4 * rel_sq, axis=1)
        max_sc = _ue8m0_byte_to_f32(eff_max)
        norm_m = tl.sqrt(sum_rel) * max_sc
        norm_up = norm_m * (1.0 + 1.0e-4) + tl.where(sum_rel > 0.0, 1.0e-30, 0.0)
        bad = has_nan | (norm_up != norm_up) | (norm_up > 1.0e38)
        tl.store(KNorm_ptr + offs_n, tl.where(bad, float("inf"), norm_up), mask=mask_n)

    @triton.jit
    def _k_norm_metric_mxfp4_kernel(
        K_ptr,          # [N, 64] uint8 (packed E2M1)
        SFK_ptr,        # [N] int32 (RAW un-transposed UE8M0)
        CHi_ptr,        # [128, 128] bfloat16
        CLo_ptr,        # [128, 128] bfloat16
        Meta_ptr,       # [4] float32 (Meta[0] = c_err_frob)
        KNorm_ptr,      # [N] float32
        Gate_ptr,       # [1] int32 (optional)
        N,
        BLOCK_N: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
        GATED: tl.constexpr,
        EUCLID: tl.constexpr = False,
    ):
        """Amortized 512-key/CTA certified MXFP4 key norm (pure Euclidean fast path ~0.06ms; BF16-TC metric ~0.28ms)."""
        if GATED:
            if tl.load(Gate_ptr) == 0:
                return
        pid = tl.program_id(0)
        offs_b = tl.arange(0, 64)
        if not EUCLID:
            offs_d = tl.arange(0, 128)
            c_hi = tl.load(CHi_ptr + offs_d[:, None] * 128 + offs_d[None, :])
            c_lo = tl.load(CLo_ptr + offs_d[:, None] * 128 + offs_d[None, :])
            c_err = tl.load(Meta_ptr + 0).to(tl.float32)

        base_n = pid * (BLOCK_N * BLOCKS_PER_CTA)
        for bi in range(BLOCKS_PER_CTA):
            offs_n = base_n + bi * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N

            k_u8 = tl.load(
                K_ptr + offs_n[:, None] * 64 + offs_b[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            sfk_i32 = tl.load(SFK_ptr + offs_n, mask=mask_n, other=0x7F7F7F7F).to(tl.int32)
            k_f32, k_nan_sf = _dequant_mxfp4_128(k_u8, sfk_i32, BLOCK_N)

            bad_val = tl.sum(
                ((k_f32 != k_f32) | (tl.abs(k_f32) > 1.0e38)).to(tl.int32), axis=1
            ) > 0
            k_safe = tl.where((k_f32 == k_f32) & (tl.abs(k_f32) <= 1.0e38), k_f32, 0.0)

            k_amax = tl.max(tl.abs(k_safe), axis=1)
            row_sc, row_inv_sc = _pow2_scale_inv(k_amax)
            k_n = k_safe * row_inv_sc[:, None]
            k_euc_n = tl.sqrt(tl.sum(k_n * k_n, axis=1))

            if EUCLID:
                norm_m = k_euc_n * row_sc
            else:
                k_n_bf16 = k_n.to(tl.bfloat16)
                k_w_n = tl.dot(k_n_bf16, c_hi, out_dtype=tl.float32) + tl.dot(
                    k_n_bf16, c_lo, out_dtype=tl.float32
                )
                norm_m = (tl.sqrt(tl.sum(k_w_n * k_w_n, axis=1)) + c_err * k_euc_n) * row_sc
            norm_up = norm_m * (1.0 + 1.0e-4) + tl.where(k_amax > 0.0, 1.0e-30, 0.0)

            bad_k = k_nan_sf | bad_val | (norm_up != norm_up) | (norm_up > 1.0e38)
            norm_out = tl.where(bad_k, float("inf"), norm_up)
            tl.store(KNorm_ptr + offs_n, norm_out, mask=mask_n)

    @triton.jit
    def _prep_pos_mxfp4_row(
        row, dst, sfq_row_base,
        Q_ptr,          # [M, H, 64] uint8
        QS_ptr,         # [M, H] int32
        W_ptr,          # [M, H] fp32/bf16
        ci_hi,          # Preloaded [128, 128] bf16
        ci_lo,          # Preloaded [128, 128] bf16
        cinv_err,       # Preloaded scalar Meta[1]
        c_inv_spec_ub,  # Preloaded scalar Meta[2]
        QProbe_ptr,     # [..., S, 64] uint8
        SFQProbe_ptr,   # [num_macro * N_PADDED] int32
        WProbe_ptr,     # [..., S] float32
        Scratch_ptr,    # [..., 4] float32
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        ALLOW_NO_MERGE: tl.constexpr,
        EUCLID: tl.constexpr = False,
    ):
        """Kernel A (MXFP4): zero-loss raw packed positive scatter + min(ProdMerge_mxfp4, DropIn_CoupledRho)."""
        h = tl.arange(0, H)
        b64 = tl.arange(0, 64)

        q_u8 = tl.load(Q_ptr + row * (H * 64) + h[:, None] * 64 + b64[None, :])
        q_sf_i32 = tl.load(QS_ptr + row * H + h).to(tl.int32)
        w_f32 = tl.load(W_ptr + row * H + h).to(tl.float32)

        q_f32, q_nan_sf = _dequant_mxfp4_128(q_u8, q_sf_i32, H)

        bad_w = tl.sum(((w_f32 != w_f32) | (tl.abs(w_f32) > 1.0e20)).to(tl.int32), axis=0) > 0
        bad_q_val = tl.sum(
            tl.sum(((q_f32 != q_f32) | (tl.abs(q_f32) > 1.0e30)).to(tl.int32), axis=1), axis=0
        ) > 0
        bad_q = bad_q_val | (tl.sum(q_nan_sf.to(tl.int32), axis=0) > 0)

        q_safe = tl.where((q_f32 == q_f32) & (tl.abs(q_f32) <= 1.0e30), q_f32, 0.0)
        w_safe = tl.where((w_f32 == w_f32) & (tl.abs(w_f32) <= 1.0e20), w_f32, 0.0)

        q_amax = tl.max(tl.abs(q_safe), axis=1)
        q_sc, q_inv_sc = _pow2_scale_inv(q_amax)
        q_n = q_safe * q_inv_sc[:, None]
        q_euc_norms = tl.sqrt(tl.sum(q_n * q_n, axis=1)) * q_sc

        total_abs_mass = tl.sum(tl.abs(w_safe) * q_euc_norms, axis=0)
        w_abs_sum = tl.sum(tl.abs(w_safe), axis=0)

        if EUCLID:
            q_w = q_safe
            q_w_norms = q_euc_norms
        else:
            q_n_bf16 = q_n.to(tl.bfloat16)
            q_w = (
                tl.dot(q_n_bf16, ci_hi, out_dtype=tl.float32)
                + tl.dot(q_n_bf16, ci_lo, out_dtype=tl.float32)
            ) * q_sc[:, None]
            q_w_norms = tl.sqrt(tl.sum(q_w * q_w, axis=1)) + cinv_err * q_euc_norms

        pos_mask = w_safe > 0.0
        pos_mass = tl.where(pos_mask, w_safe * q_w_norms, -1.0)
        rank = tl.sum(
            (
                (pos_mass[None, :] > pos_mass[:, None])
                | ((pos_mass[None, :] == pos_mass[:, None]) & (h[None, :] < h[:, None]))
            ).to(tl.int32),
            axis=1,
        )
        n_pos = tl.sum(pos_mask.to(tl.int32), axis=0)
        is_raw = pos_mask & (rank < M_RAW)
        w_raw_store = (w_safe * 0.5) if USE_RELU_TRICK else w_safe

        # Zero-fill any unused raw slots when n_pos < M_RAW (scale = 0x7F7F7F7F = 1.0, never NaN)
        if n_pos < M_RAW:
            zero_b64 = tl.zeros((64,), dtype=tl.uint8)
            for s_idx in range(n_pos, M_RAW):
                tl.store(QProbe_ptr + dst * (S * 64) + s_idx * 64 + b64, zero_b64)
                tl.store(SFQProbe_ptr + sfq_row_base + s_idx, 0x7F7F7F7F)
                tl.store(WProbe_ptr + dst * S + s_idx, 0.0)

        # Copy raw positive heads 0..m_raw-1 directly in packed MXFP4 (ZERO re-quantization loss!)
        tl.store(
            QProbe_ptr + dst * (S * 64) + rank[:, None] * 64 + b64[None, :],
            q_u8,
            mask=is_raw[:, None],
        )
        tl.store(SFQProbe_ptr + sfq_row_base + rank, q_sf_i32, mask=is_raw)
        tl.store(WProbe_ptr + dst * S + rank, w_raw_store, mask=is_raw)

        # Slot M_RAW: per-row optimal min(ProdMerge_mxfp4, DropIn_CoupledRho) in M* metric
        is_slot_m = pos_mask & (rank == M_RAW)
        raw_m_u8 = tl.sum(tl.where(is_slot_m[:, None], q_u8.to(tl.int32), 0), axis=0).to(tl.uint8)
        raw_m_sf = tl.where(
            n_pos > M_RAW,
            tl.sum(tl.where(is_slot_m, q_sf_i32, 0), axis=0),
            0x7F7F7F7F,
        )
        raw_m_w = tl.sum(tl.where(is_slot_m, w_safe, 0.0), axis=0)

        slot_q_u8 = raw_m_u8
        slot_sf_i32 = raw_m_sf
        slot_w_raw = raw_m_w
        pos_err = 0.0
        u_amp_out = 0.0

        if ALLOW_NO_MERGE:
            if n_pos > M_RAW + 1:
                # Option A: ProdMerge_mxfp4 with exact [16, 128] BF16-TC ||u_res||_{M^{-1}} certificate
                merge_mask = pos_mask & (~is_raw)
                w_merge = tl.where(merge_mask, w_safe, 0.0)
                u_orig = tl.sum(w_merge[:, None] * q_safe, axis=0)
                u_u8, u_sf_i32, u_hat_orig = _encode_mxfp4_single_f32(u_orig)
                u_res_orig = u_orig - u_hat_orig
                u_res_euc = tl.sqrt(tl.sum(u_res_orig * u_res_orig, axis=0))
                u_amp_orig = tl.sqrt(tl.sum(u_hat_orig * u_hat_orig, axis=0))

                if EUCLID:
                    u_rem_M = u_res_euc * (1.0 + 1.0e-4)
                else:
                    u_res_sc = tl.maximum(tl.max(tl.abs(u_res_orig), axis=0), 1.0e-30)
                    u_res_n = u_res_orig / u_res_sc
                    r16 = tl.arange(0, 16)
                    u_pad = tl.where(r16[:, None] == 0, u_res_n[None, :], 0.0).to(tl.bfloat16)
                    u_rw_pad = tl.dot(u_pad, ci_hi, out_dtype=tl.float32) + tl.dot(
                        u_pad, ci_lo, out_dtype=tl.float32
                    )
                    u_rw = tl.sum(u_rw_pad, axis=0) * u_res_sc
                    u_rem_M = (
                        tl.sqrt(tl.sum(u_rw * u_rw, axis=0))
                        + (cinv_err + 0.008 * c_inv_spec_ub) * u_res_euc
                    ) * (1.0 + 1.0e-4)

                Q_mw = w_merge[:, None] * q_w
                u_w = tl.sum(Q_mw, axis=0)
                u_w_sq = tl.maximum(tl.sum(u_w * u_w, axis=0), 1.0e-30)
                proj = tl.sum(Q_mw * u_w[None, :], axis=1) / u_w_sq
                proj_pos = tl.where(merge_mask, tl.minimum(1.0, tl.maximum(0.0, proj)), 0.0)
                proj_sum = tl.sum(proj_pos, axis=0)
                mw_norms = tl.sqrt(tl.sum(Q_mw * Q_mw, axis=1))
                mw_norm_sum = tl.maximum(tl.sum(mw_norms, axis=0), 1.0e-30)
                beta = tl.where(
                    proj_sum > 1.0e-6,
                    proj_pos / tl.maximum(proj_sum, 1.0e-6),
                    tl.where(merge_mask, mw_norms / mw_norm_sum, 0.0),
                )
                R_mw = Q_mw - beta[:, None] * u_w[None, :]
                rho_pos_M = _maxcut_and_subset_bounds_fast(R_mw, h, COMPUTE_SUBSET=False)
                merge_euc_mass = tl.sum(w_merge * q_euc_norms, axis=0)
                u_orig_euc = tl.sqrt(tl.sum(u_orig * u_orig, axis=0))
                pos_err_merge = rho_pos_M + u_rem_M + 0.5 * cinv_err * (merge_euc_mass + u_orig_euc)
                u_w_raw = tl.where(u_amp_orig > 0.0, 1.0, 0.0)

                # Option B: DropIn_CoupledRho in M* metric (head rank == M_RAW stays raw MXFP4!)
                unobs_mask = pos_mask & (rank > M_RAW)
                w_unobs = tl.where(unobs_mask, w_safe, 0.0)
                X_uw = w_unobs[:, None] * q_w
                rho_u_M = _maxcut_and_subset_bounds_fast(X_uw, h, COMPUTE_SUBSET=True)
                unobs_euc_mass = tl.sum(w_unobs * q_euc_norms, axis=0)
                pos_err_nomerge = rho_u_M + cinv_err * unobs_euc_mass

                use_nomerge = pos_err_nomerge <= pos_err_merge
                slot_q_u8 = tl.where(use_nomerge, raw_m_u8, u_u8)
                slot_sf_i32 = tl.where(use_nomerge, raw_m_sf, u_sf_i32)
                slot_w_raw = tl.where(use_nomerge, raw_m_w, u_w_raw)
                pos_err = tl.where(use_nomerge, pos_err_nomerge, pos_err_merge)
                u_amp_out = tl.where(use_nomerge, 0.0, u_amp_orig)
        else:
            merge_mask = pos_mask & (~is_raw)
            w_merge = tl.where(merge_mask, w_safe, 0.0)
            u_orig = tl.sum(w_merge[:, None] * q_safe, axis=0)
            u_u8, u_sf_i32, u_hat_orig = _encode_mxfp4_single_f32(u_orig)
            u_res_orig = u_orig - u_hat_orig
            u_res_euc = tl.sqrt(tl.sum(u_res_orig * u_res_orig, axis=0))
            u_amp_orig = tl.sqrt(tl.sum(u_hat_orig * u_hat_orig, axis=0))

            if EUCLID:
                u_rem_M = u_res_euc * (1.0 + 1.0e-4)
            else:
                u_res_sc = tl.maximum(tl.max(tl.abs(u_res_orig), axis=0), 1.0e-30)
                u_res_n = u_res_orig / u_res_sc
                r16 = tl.arange(0, 16)
                u_pad = tl.where(r16[:, None] == 0, u_res_n[None, :], 0.0).to(tl.bfloat16)
                u_rw_pad = tl.dot(u_pad, ci_hi, out_dtype=tl.float32) + tl.dot(
                    u_pad, ci_lo, out_dtype=tl.float32
                )
                u_rw = tl.sum(u_rw_pad, axis=0) * u_res_sc
                u_rem_M = (
                    tl.sqrt(tl.sum(u_rw * u_rw, axis=0))
                    + (cinv_err + 0.008 * c_inv_spec_ub) * u_res_euc
                ) * (1.0 + 1.0e-4)

            Q_mw = w_merge[:, None] * q_w
            u_w = tl.sum(Q_mw, axis=0)
            u_w_sq = tl.maximum(tl.sum(u_w * u_w, axis=0), 1.0e-30)
            proj = tl.sum(Q_mw * u_w[None, :], axis=1) / u_w_sq
            proj_pos = tl.where(merge_mask, tl.minimum(1.0, tl.maximum(0.0, proj)), 0.0)
            proj_sum = tl.sum(proj_pos, axis=0)
            mw_norms = tl.sqrt(tl.sum(Q_mw * Q_mw, axis=1))
            mw_norm_sum = tl.maximum(tl.sum(mw_norms, axis=0), 1.0e-30)
            beta = tl.where(
                proj_sum > 1.0e-6,
                proj_pos / tl.maximum(proj_sum, 1.0e-6),
                tl.where(merge_mask, mw_norms / mw_norm_sum, 0.0),
            )
            R_mw = Q_mw - beta[:, None] * u_w[None, :]
            rho_pos_M = _maxcut_and_subset_bounds_fast(R_mw, h, COMPUTE_SUBSET=False)
            merge_euc_mass = tl.sum(w_merge * q_euc_norms, axis=0)
            u_orig_euc = tl.sqrt(tl.sum(u_orig * u_orig, axis=0))
            pos_err = rho_pos_M + u_rem_M + 0.5 * cinv_err * (merge_euc_mass + u_orig_euc)
            slot_q_u8 = u_u8
            slot_sf_i32 = u_sf_i32
            slot_w_raw = tl.where(u_amp_orig > 0.0, 1.0, 0.0)
            u_amp_out = u_amp_orig

        slot_w_store = (slot_w_raw * 0.5) if USE_RELU_TRICK else slot_w_raw
        tl.store(QProbe_ptr + dst * (S * 64) + M_RAW * 64 + b64, slot_q_u8)
        tl.store(SFQProbe_ptr + sfq_row_base + M_RAW, slot_sf_i32)
        tl.store(WProbe_ptr + dst * S + M_RAW, slot_w_store)

        bad_flag = tl.where(bad_w | bad_q | (pos_err != pos_err), 1.0, 0.0)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 0, pos_err)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 1, total_abs_mass + u_amp_out)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 2, w_abs_sum)
        tl.store(Scratch_ptr + dst * SCRATCH_COLS + 3, bad_flag)

    @triton.jit
    def _prep_pos_mxfp4_phase4a_kernel(
        Q_ptr,
        QS_ptr,
        W_ptr,
        CInvHiT_ptr,
        CInvLoT_ptr,
        Meta_ptr,
        Gate_ptr,
        SkipGate_ptr,
        RowIds_ptr,
        QProbe_ptr,
        SFQProbe_ptr,
        WProbe_ptr,
        Scratch_ptr,
        SFQ_PLANE_STRIDE,
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        BLOCK_Q_MACRO: tl.constexpr,
        N_PADDED: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        ALLOW_NO_MERGE: tl.constexpr,
        L2Gate_ptr=None,
        DUAL_L: tl.constexpr = False,
        PACK_BOTH: tl.constexpr = False,
        ROWS_PER_CTA: tl.constexpr = 1,
        EUCLID: tl.constexpr = False,
    ):
        mode = _prep_mode(Gate_ptr, L2Gate_ptr, SkipGate_ptr, DUAL_L and not PACK_BOTH, HAS_SKIP_GATE)
        if mode == 0:
            return
        if EUCLID:
            ci_hi = 0
            ci_lo = 0
            cinv_err = 0.0
            c_inv_spec_ub = 1.0
        else:
            d = tl.arange(0, 128)
            ci_hi = tl.load(CInvHiT_ptr + d[:, None] * 128 + d[None, :])
            ci_lo = tl.load(CInvLoT_ptr + d[:, None] * 128 + d[None, :])
            cinv_err = tl.load(Meta_ptr + 1).to(tl.float32)
            c_inv_spec_ub = tl.load(Meta_ptr + 2).to(tl.float32)

        for i in range(ROWS_PER_CTA):
            index = tl.program_id(0) + i * tl.num_programs(0)
            row = tl.load(RowIds_ptr + index).to(tl.int32) if HAS_ROW_IDS else index
            dst = row
            row_in_plane = row
            sfq_plane_off = 0
            if PACK_BOTH:
                plane = tl.program_id(1)
                mode = plane + 1
                dst = plane * (tl.num_programs(0) * ROWS_PER_CTA) + index
                row_in_plane = index
                sfq_plane_off = plane * SFQ_PLANE_STRIDE
            sfq_row_base = (
                sfq_plane_off
                + (row_in_plane // BLOCK_Q_MACRO) * N_PADDED
                + (row_in_plane % BLOCK_Q_MACRO) * S
            )
            if DUAL_L and mode == 2:
                _prep_pos_mxfp4_row(
                    row, dst, sfq_row_base, Q_ptr, QS_ptr, W_ptr,
                    ci_hi, ci_lo, cinv_err, c_inv_spec_ub,
                    QProbe_ptr, SFQProbe_ptr, WProbe_ptr, Scratch_ptr,
                    H, S, M_RAW - 2, USE_RELU_TRICK, SCRATCH_COLS, ALLOW_NO_MERGE, EUCLID,
                )
            else:
                _prep_pos_mxfp4_row(
                    row, dst, sfq_row_base, Q_ptr, QS_ptr, W_ptr,
                    ci_hi, ci_lo, cinv_err, c_inv_spec_ub,
                    QProbe_ptr, SFQProbe_ptr, WProbe_ptr, Scratch_ptr,
                    H, S, M_RAW, USE_RELU_TRICK, SCRATCH_COLS, ALLOW_NO_MERGE, EUCLID,
                )

    @triton.jit
    def _prep_neg_fit_mxfp4_row(
        row, dst,
        Q_ptr,          # [M, H, 64] uint8
        QS_ptr,         # [M, H] int32
        W_ptr,          # [M, H] fp32/bf16
        Tau_ptr,        # [M] fp32
        K_ptr,          # [N, 64] uint8
        SFK_ptr,        # [N] int32
        SampIds_ptr,    # [N_SAMP] int32
        Coeff_ptr,      # [..., 1 or 2, H] fp32
        H: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        N_SAMP: tl.constexpr,
        EM_ITERS: tl.constexpr,
        PGD_STEPS: tl.constexpr,
    ):
        """Kernel B1 (MXFP4): EM + PGD fit of convex negative coefficients a_l in [0, 1]^H on prefix keys."""
        h = tl.arange(0, H)
        b64 = tl.arange(0, 64)
        j = tl.arange(0, N_SAMP)

        w_f32 = tl.load(W_ptr + row * H + h).to(tl.float32)
        w_safe = tl.where((w_f32 == w_f32) & (tl.abs(w_f32) <= 1.0e20), w_f32, 0.0)
        tau_f32 = tl.load(Tau_ptr + row).to(tl.float32)
        tau_safe = tl.where((tau_f32 == tau_f32) & (tl.abs(tau_f32) < 1.0e30), tau_f32, 0.0)

        samp_ids = tl.load(SampIds_ptr + j).to(tl.int64)
        k_u8 = tl.load(K_ptr + samp_ids[:, None] * 64 + b64[None, :])
        sfk_i32 = tl.load(SFK_ptr + samp_ids).to(tl.int32)
        k_f32, _ = _dequant_mxfp4_128(k_u8, sfk_i32, N_SAMP)
        k_safe = tl.where((k_f32 == k_f32) & (tl.abs(k_f32) <= 1.0e30), k_f32, 0.0)
        k_bf16 = k_safe.to(tl.bfloat16)

        q_u8 = tl.load(Q_ptr + row * (H * 64) + h[:, None] * 64 + b64[None, :])
        q_sf_i32 = tl.load(QS_ptr + row * H + h).to(tl.int32)
        q_f32, _ = _dequant_mxfp4_128(q_u8, q_sf_i32, H)
        q_safe = tl.where((q_f32 == q_f32) & (tl.abs(q_f32) <= 1.0e30), q_f32, 0.0)
        q_bf16 = q_safe.to(tl.bfloat16)

        dots = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)  # [H, N_SAMP]

        neg_w_f32 = tl.maximum(-w_safe, 0.0)
        pos_w_f32 = tl.maximum(w_safe, 0.0)
        true_pos = tl.sum(tl.maximum(dots, 0.0) * pos_w_f32[:, None], axis=0)
        true_neg = tl.sum(tl.maximum(dots, 0.0) * neg_w_f32[:, None], axis=0)
        true_score = true_pos - true_neg

        gap = tl.maximum(tau_safe - true_score, 0.0)
        mean_gap = tl.maximum(tl.sum(gap, axis=0) / N_SAMP, 1.0e-3)
        sample_wt = tl.where(true_score < tau_safe, 1.0 / (1.0 + gap / mean_gap), 0.05)

        w_neg_dots = dots * neg_w_f32[:, None]
        row_scale = tl.maximum(
            tl.sum(tl.sum(tl.abs(w_neg_dots), axis=1), axis=0) / (H * N_SAMP), 1.0e-6
        )
        w_norm = w_neg_dots / row_scale
        true_neg_norm = true_neg / row_scale

        neg_mask_f32 = (w_safe < 0.0).to(tl.float32)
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
            c0 = tl.where((c0 == c0) & (c0 >= 0.0), tl.minimum(c0, neg_w_f32), 0.0)
            tl.store(Coeff_ptr + dst * H + h, c0)
        else:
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
                z0 = tl.minimum(40.0, tl.maximum(-40.0, p0 * beta_t))
                z1 = tl.minimum(40.0, tl.maximum(-40.0, p1 * beta_t))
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
            c0 = tl.where((c0 == c0) & (c0 >= 0.0), tl.minimum(c0, neg_w_f32), 0.0)
            c1 = tl.where((c1 == c1) & (c1 >= 0.0), tl.minimum(c1, neg_w_f32), 0.0)
            tl.store(Coeff_ptr + (dst * 2 + 0) * H + h, c0)
            tl.store(Coeff_ptr + (dst * 2 + 1) * H + h, c1)

    @triton.jit
    def _prep_neg_fit_mxfp4_kernel(
        Q_ptr,
        QS_ptr,
        W_ptr,
        Tau_ptr,
        K_ptr,
        SFK_ptr,
        SampIds_ptr,
        Gate_ptr,
        SkipGate_ptr,
        RowIds_ptr,
        Coeff_ptr,
        H: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        N_SAMP: tl.constexpr,
        EM_ITERS: tl.constexpr,
        PGD_STEPS: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        L2Gate_ptr=None,
        DUAL_L: tl.constexpr = False,
        PACK_BOTH: tl.constexpr = False,
        ROWS_PER_CTA: tl.constexpr = 1,
        SAMPLE_ROW_STRIDE: tl.constexpr = 0,
    ):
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
                dst = plane * (tl.num_programs(0) * ROWS_PER_CTA) + index
            if DUAL_L and mode == 2:
                _prep_neg_fit_mxfp4_row(
                    row, dst, Q_ptr, QS_ptr, W_ptr, Tau_ptr, K_ptr, SFK_ptr, sample_row,
                    Coeff_ptr, H, 2, N_SAMP, EM_ITERS, PGD_STEPS,
                )
            else:
                _prep_neg_fit_mxfp4_row(
                    row, dst, Q_ptr, QS_ptr, W_ptr, Tau_ptr, K_ptr, SFK_ptr, sample_row,
                    Coeff_ptr, H, NUM_NEG_DIRS, N_SAMP, EM_ITERS, PGD_STEPS,
                )

    @triton.jit
    def _prep_neg_encode_mxfp4_row(
        row, dst, sfq_row_base,
        Q_ptr,
        QS_ptr,
        Tau_ptr,
        ci_hi,          # Preloaded [128, 128] bf16
        ci_lo,          # Preloaded [128, 128] bf16
        cinv_err,       # Preloaded scalar Meta[1]
        c_inv_spec_ub,  # Preloaded scalar Meta[2]
        Scratch_ptr,
        Coeff_ptr,
        QProbe_ptr,
        SFQProbe_ptr,
        WProbe_ptr,
        Guard_ptr,
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        GAMMA_MMA: tl.constexpr,
        EUCLID: tl.constexpr = False,
    ):
        """Kernel B2 (MXFP4): 2-slot `mxfp4_hilo` (`w_hi = w_lo = 1.0`) + certified `||v_res||` + Guard."""
        h = tl.arange(0, H)
        b64 = tl.arange(0, 64)
        r16 = tl.arange(0, 16)

        q_u8 = tl.load(Q_ptr + row * (H * 64) + h[:, None] * 64 + b64[None, :])
        q_sf_i32 = tl.load(QS_ptr + row * H + h).to(tl.int32)
        q_f32, _ = _dequant_mxfp4_128(q_u8, q_sf_i32, H)
        q_safe = tl.where((q_f32 == q_f32) & (tl.abs(q_f32) <= 1.0e30), q_f32, 0.0)

        if NUM_NEG_DIRS == 1:
            c0 = tl.load(Coeff_ptr + dst * H + h).to(tl.float32)
            v0 = tl.sum(c0[:, None] * q_safe, axis=0)
            bad_v = tl.sum(((v0 != v0) | (tl.abs(v0) > 1.0e30)).to(tl.int32), axis=0) > 0
            v0_safe = tl.where((v0 == v0) & (tl.abs(v0) <= 1.0e30), v0, 0.0)

            v0_hi_u8, v0_hi_sf, v0_hi_hat = _encode_mxfp4_single_f32(v0_safe)
            v0_lo_u8, v0_lo_sf, v0_lo_hat = _encode_mxfp4_single_f32(v0_safe - v0_hi_hat)
            v0_res = v0_safe - v0_hi_hat - v0_lo_hat
            v0_res_euc = tl.sqrt(tl.sum(v0_res * v0_res, axis=0))

            if EUCLID:
                v_rem_max = v0_res_euc * (1.0 + 1.0e-4)
            else:
                v0_res_sc = tl.maximum(tl.max(tl.abs(v0_res), axis=0), 1.0e-30)
                v0_res_n = v0_res / v0_res_sc
                v_pad = tl.where(r16[:, None] == 0, v0_res_n[None, :], 0.0).to(tl.bfloat16)
                v_rw_pad = tl.dot(v_pad, ci_hi, out_dtype=tl.float32) + tl.dot(
                    v_pad, ci_lo, out_dtype=tl.float32
                )
                v0_rw = tl.sum(v_rw_pad, axis=0) * v0_res_sc
                v_rem_max = (
                    tl.sqrt(tl.sum(v0_rw * v0_rw, axis=0))
                    + (cinv_err + 0.008 * c_inv_spec_ub) * v0_res_euc
                ) * (1.0 + 1.0e-4)
            v_amp_max = (
                tl.sqrt(tl.sum(v0_hi_hat * v0_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v0_lo_hat * v0_lo_hat, axis=0))
            )

            tl.store(QProbe_ptr + dst * (S * 64) + (M_RAW + 1) * 64 + b64, v0_hi_u8)
            tl.store(SFQProbe_ptr + sfq_row_base + (M_RAW + 1), v0_hi_sf)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 1), 1.0)
            tl.store(QProbe_ptr + dst * (S * 64) + (M_RAW + 2) * 64 + b64, v0_lo_u8)
            tl.store(SFQProbe_ptr + sfq_row_base + (M_RAW + 2), v0_lo_sf)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 2), 1.0)
        else:
            c0 = tl.load(Coeff_ptr + (dst * 2 + 0) * H + h).to(tl.float32)
            c1 = tl.load(Coeff_ptr + (dst * 2 + 1) * H + h).to(tl.float32)
            v0 = tl.sum(c0[:, None] * q_safe, axis=0)
            v1 = tl.sum(c1[:, None] * q_safe, axis=0)
            bad_v = (
                (tl.sum(((v0 != v0) | (tl.abs(v0) > 1.0e30)).to(tl.int32), axis=0) > 0)
                | (tl.sum(((v1 != v1) | (tl.abs(v1) > 1.0e30)).to(tl.int32), axis=0) > 0)
            )
            v0_safe = tl.where((v0 == v0) & (tl.abs(v0) <= 1.0e30), v0, 0.0)
            v1_safe = tl.where((v1 == v1) & (tl.abs(v1) <= 1.0e30), v1, 0.0)

            v0_hi_u8, v0_hi_sf, v0_hi_hat = _encode_mxfp4_single_f32(v0_safe)
            v0_lo_u8, v0_lo_sf, v0_lo_hat = _encode_mxfp4_single_f32(v0_safe - v0_hi_hat)
            v0_res = v0_safe - v0_hi_hat - v0_lo_hat
            v0_res_euc = tl.sqrt(tl.sum(v0_res * v0_res, axis=0))
            v0_res_sc = tl.maximum(tl.max(tl.abs(v0_res), axis=0), 1.0e-30)
            v0_res_n = v0_res / v0_res_sc
            v0_amp = (
                tl.sqrt(tl.sum(v0_hi_hat * v0_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v0_lo_hat * v0_lo_hat, axis=0))
            )

            v1_hi_u8, v1_hi_sf, v1_hi_hat = _encode_mxfp4_single_f32(v1_safe)
            v1_lo_u8, v1_lo_sf, v1_lo_hat = _encode_mxfp4_single_f32(v1_safe - v1_hi_hat)
            v1_res = v1_safe - v1_hi_hat - v1_lo_hat
            v1_res_euc = tl.sqrt(tl.sum(v1_res * v1_res, axis=0))
            v1_res_sc = tl.maximum(tl.max(tl.abs(v1_res), axis=0), 1.0e-30)
            v1_res_n = v1_res / v1_res_sc
            v1_amp = (
                tl.sqrt(tl.sum(v1_hi_hat * v1_hi_hat, axis=0))
                + tl.sqrt(tl.sum(v1_lo_hat * v1_lo_hat, axis=0))
            )

            if EUCLID:
                v0_rem = v0_res_euc * (1.0 + 1.0e-4)
                v1_rem = v1_res_euc * (1.0 + 1.0e-4)
            else:
                # Certify BOTH ||v0_res||_{M^{-1}} and ||v1_res||_{M^{-1}} in a single [16, 128] BF16-TC dot!
                v_pad = tl.where(
                    r16[:, None] == 0,
                    v0_res_n[None, :],
                    tl.where(r16[:, None] == 1, v1_res_n[None, :], 0.0),
                ).to(tl.bfloat16)
                v_rw_pad = tl.dot(v_pad, ci_hi, out_dtype=tl.float32) + tl.dot(
                    v_pad, ci_lo, out_dtype=tl.float32
                )
                v0_rw = tl.sum(tl.where(r16[:, None] == 0, v_rw_pad, 0.0), axis=0) * v0_res_sc
                v1_rw = tl.sum(tl.where(r16[:, None] == 1, v_rw_pad, 0.0), axis=0) * v1_res_sc
                v0_rem = (
                    tl.sqrt(tl.sum(v0_rw * v0_rw, axis=0))
                    + (cinv_err + 0.008 * c_inv_spec_ub) * v0_res_euc
                ) * (1.0 + 1.0e-4)
                v1_rem = (
                    tl.sqrt(tl.sum(v1_rw * v1_rw, axis=0))
                    + (cinv_err + 0.008 * c_inv_spec_ub) * v1_res_euc
                ) * (1.0 + 1.0e-4)

            v_rem_max = tl.maximum(v0_rem, v1_rem)
            v_amp_max = tl.maximum(v0_amp, v1_amp)

            tl.store(QProbe_ptr + dst * (S * 64) + (M_RAW + 1) * 64 + b64, v0_hi_u8)
            tl.store(SFQProbe_ptr + sfq_row_base + (M_RAW + 1), v0_hi_sf)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 1), 1.0)
            tl.store(QProbe_ptr + dst * (S * 64) + (M_RAW + 2) * 64 + b64, v0_lo_u8)
            tl.store(SFQProbe_ptr + sfq_row_base + (M_RAW + 2), v0_lo_sf)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 2), 1.0)
            tl.store(QProbe_ptr + dst * (S * 64) + (M_RAW + 3) * 64 + b64, v1_hi_u8)
            tl.store(SFQProbe_ptr + sfq_row_base + (M_RAW + 3), v1_hi_sf)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 3), 1.0)
            tl.store(QProbe_ptr + dst * (S * 64) + (M_RAW + 4) * 64 + b64, v1_lo_u8)
            tl.store(SFQProbe_ptr + sfq_row_base + (M_RAW + 4), v1_lo_sf)
            tl.store(WProbe_ptr + dst * S + (M_RAW + 4), 1.0)

        pos_err = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 0).to(tl.float32)
        mass_plus_uamp = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 1).to(tl.float32)
        w_abs_sum = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 2).to(tl.float32)
        bad_a = tl.load(Scratch_ptr + dst * SCRATCH_COLS + 3) > 0.5

        tau_f32 = tl.load(Tau_ptr + row).to(tl.float32)
        bad_tau = (tau_f32 != tau_f32) | (tau_f32 > 1.0e30)

        arith_guard_M = GAMMA_MMA * (mass_plus_uamp + v_amp_max) * c_inv_spec_ub
        c_guard_raw = pos_err + v_rem_max + arith_guard_M
        eta_raw = 1.0e-7 * (1.0 + w_abs_sum)

        bad_guard = (c_guard_raw != c_guard_raw) | (c_guard_raw > 1.0e30)
        is_bad = bad_a | bad_v | bad_tau | bad_guard
        c_guard_f32 = tl.where(is_bad, float("inf"), c_guard_raw * (1.0 + 1.0e-4) + 1.0e-30)
        eta_f32 = tl.where(is_bad, float("inf"), eta_raw * (1.0 + 1.0e-4) + 1.0e-30)
        tl.store(Guard_ptr + dst * 2 + 0, c_guard_f32)
        tl.store(Guard_ptr + dst * 2 + 1, eta_f32)

    @triton.jit
    def _prep_neg_encode_mxfp4_phase4a_kernel(
        Q_ptr,
        QS_ptr,
        Tau_ptr,
        CInvHiT_ptr,
        CInvLoT_ptr,
        Meta_ptr,
        Gate_ptr,
        SkipGate_ptr,
        RowIds_ptr,
        Scratch_ptr,
        Coeff_ptr,
        QProbe_ptr,
        SFQProbe_ptr,
        WProbe_ptr,
        Guard_ptr,
        SFQ_PLANE_STRIDE,
        H: tl.constexpr,
        S: tl.constexpr,
        M_RAW: tl.constexpr,
        BLOCK_Q_MACRO: tl.constexpr,
        N_PADDED: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        SCRATCH_COLS: tl.constexpr,
        HAS_ROW_IDS: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        GAMMA_MMA: tl.constexpr,
        L2Gate_ptr=None,
        DUAL_L: tl.constexpr = False,
        PACK_BOTH: tl.constexpr = False,
        ROWS_PER_CTA: tl.constexpr = 1,
        EUCLID: tl.constexpr = False,
    ):
        mode = _prep_mode(Gate_ptr, L2Gate_ptr, SkipGate_ptr, DUAL_L and not PACK_BOTH, HAS_SKIP_GATE)
        if mode == 0:
            return
        if EUCLID:
            ci_hi = 0
            ci_lo = 0
            cinv_err = 0.0
            c_inv_spec_ub = 1.0
        else:
            d = tl.arange(0, 128)
            ci_hi = tl.load(CInvHiT_ptr + d[:, None] * 128 + d[None, :])
            ci_lo = tl.load(CInvLoT_ptr + d[:, None] * 128 + d[None, :])
            cinv_err = tl.load(Meta_ptr + 1).to(tl.float32)
            c_inv_spec_ub = tl.load(Meta_ptr + 2).to(tl.float32)

        for i in range(ROWS_PER_CTA):
            index = tl.program_id(0) + i * tl.num_programs(0)
            row = tl.load(RowIds_ptr + index).to(tl.int32) if HAS_ROW_IDS else index
            dst = row
            row_in_plane = row
            sfq_plane_off = 0
            if PACK_BOTH:
                plane = tl.program_id(1)
                mode = plane + 1
                dst = plane * (tl.num_programs(0) * ROWS_PER_CTA) + index
                row_in_plane = index
                sfq_plane_off = plane * SFQ_PLANE_STRIDE
            sfq_row_base = (
                sfq_plane_off
                + (row_in_plane // BLOCK_Q_MACRO) * N_PADDED
                + (row_in_plane % BLOCK_Q_MACRO) * S
            )
            if DUAL_L and mode == 2:
                _prep_neg_encode_mxfp4_row(
                    row, dst, sfq_row_base, Q_ptr, QS_ptr, Tau_ptr,
                    ci_hi, ci_lo, cinv_err, c_inv_spec_ub,
                    Scratch_ptr, Coeff_ptr, QProbe_ptr, SFQProbe_ptr, WProbe_ptr, Guard_ptr,
                    H, S, M_RAW - 2, 2, SCRATCH_COLS, GAMMA_MMA, EUCLID,
                )
            else:
                _prep_neg_encode_mxfp4_row(
                    row, dst, sfq_row_base, Q_ptr, QS_ptr, Tau_ptr,
                    ci_hi, ci_lo, cinv_err, c_inv_spec_ub,
                    Scratch_ptr, Coeff_ptr, QProbe_ptr, SFQProbe_ptr, WProbe_ptr, Guard_ptr,
                    H, S, M_RAW, NUM_NEG_DIRS, SCRATCH_COLS, GAMMA_MMA, EUCLID,
                )

    @triton.jit
    def _w2_online_gate_count_mxfp4_kernel(
        QProbe_ptr,     # [..., S, 64] uint8
        SFQProbe_ptr,   # [num_macro * N_PADDED] int32 (or 2 * plane_stride for DUAL_PLANES)
        WProbe_ptr,     # [..., S] float32
        Guard_ptr,      # [..., 2] float32
        Tau_ptr,        # [M] float32
        Starts_ptr,     # [M] int32
        Ends_ptr,       # [M] int32
        K_ptr,          # [N, 64] uint8
        SFK_ptr,        # [N] int32
        KNorm_ptr,      # [N] float32
        W2Tiles_ptr,    # [n_w2_tiles] int32
        Gate_ptr,       # [1] int32
        SkipGate_ptr,   # [1] int32
        Stats_ptr,      # [>=2] int32 (or partials for DUAL_PLANES)
        M,
        N,
        n_w2_tiles,
        num_sample_groups,
        num_sample_blocks128,
        SFQ_PLANE_STRIDE,
        S: tl.constexpr,
        S_PAD: tl.constexpr,
        M_RAW: tl.constexpr,
        NUM_NEG_DIRS: tl.constexpr,
        BLOCK_Q_MACRO: tl.constexpr,
        N_PADDED: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_RELU_TRICK: tl.constexpr,
        HAS_SKIP_GATE: tl.constexpr,
        PACKED_ROWS: tl.constexpr = False,
        DUAL_PLANES: tl.constexpr = False,
        COMPUTE_EUCLID_KNORM: tl.constexpr = False,
    ):
        """Sampled MXFP4 W2 online gate: evaluates exact Pass-1 UB on prefix W2 tiles."""
        m_raw = M_RAW
        if DUAL_PLANES:
            plane = tl.program_id(2)
            packed_rows = num_sample_groups * GROUP_SIZE
            QProbe_ptr += plane * packed_rows * S * 64
            SFQProbe_ptr += plane * SFQ_PLANE_STRIDE
            WProbe_ptr += plane * packed_rows * S
            Guard_ptr += plane * packed_rows * 2
            m_raw = S - 3 - 2 * plane
            part = (plane * num_sample_groups + tl.program_id(0)) * num_sample_blocks128 + tl.program_id(1)
            Stats_ptr += part * 2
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

        offs_b = tl.arange(0, 64)
        k_u8 = tl.load(
            K_ptr + kv_pos[:, None] * 64 + offs_b[None, :],
            mask=mask_k[:, None],
            other=0,
        )
        sfk_i32 = tl.load(SFK_ptr + kv_pos, mask=mask_k, other=0x7F7F7F7F).to(tl.int32)
        k_f32, k_nan_sf = _dequant_mxfp4_128(k_u8, sfk_i32, 128)
        k_f32_safe = tl.where((k_f32 == k_f32) & (tl.abs(k_f32) <= 1.0e38), k_f32, 0.0)
        k_bf16 = k_f32_safe.to(tl.bfloat16)

        if COMPUTE_EUCLID_KNORM:
            knorm = tl.sqrt(tl.sum(k_f32_safe * k_f32_safe, axis=1))
        else:
            knorm = tl.load(KNorm_ptr + kv_pos, mask=mask_k, other=0.0).to(tl.float32)
        bad_k = k_nan_sf | (knorm != knorm) | (knorm > 1.0e38)

        offs_s = tl.arange(0, S_PAD)
        mask_s = offs_s < S
        pos_slot_mask = offs_s <= m_raw
        w_scale_mult = 2.0 if USE_RELU_TRICK else 1.0

        surv_union = tl.zeros((128,), dtype=tl.int32)
        any_vis_union = tl.zeros((128,), dtype=tl.int32)

        for q_off in tl.static_range(GROUP_SIZE):
            row = row_base + q_off
            probe_row = grp_slot * GROUP_SIZE + q_off if PACKED_ROWS else row
            sfq_row_base = (
                (probe_row // BLOCK_Q_MACRO) * N_PADDED
                + (probe_row % BLOCK_Q_MACRO) * S
            )
            q_s_u8 = tl.load(
                QProbe_ptr + probe_row * (S * 64) + offs_s[:, None] * 64 + offs_b[None, :],
                mask=mask_s[:, None],
                other=0,
            )
            sf_q_s = tl.load(
                SFQProbe_ptr + sfq_row_base + offs_s, mask=mask_s, other=0x7F7F7F7F
            ).to(tl.int32)
            q_s_f32, q_s_nan = _dequant_mxfp4_128(q_s_u8, sf_q_s, S_PAD)
            q_s_bf16 = tl.where(
                (q_s_f32 == q_s_f32) & (tl.abs(q_s_f32) <= 1.0e38), q_s_f32, 0.0
            ).to(tl.bfloat16)

            w_s = tl.load(WProbe_ptr + probe_row * S + offs_s, mask=mask_s, other=0.0).to(tl.float32)
            c_g = tl.load(Guard_ptr + probe_row * 2 + 0).to(tl.float32)
            eta = tl.load(Guard_ptr + probe_row * 2 + 1).to(tl.float32)
            tau = tl.load(Tau_ptr + row).to(tl.float32)
            k_start = tl.load(Starts_ptr + row).to(tl.int32)
            k_end = tl.load(Ends_ptr + row).to(tl.int32)
            vis = mask_k & (kv_pos >= k_start) & (kv_pos < k_end)

            dots = tl.dot(k_bf16, tl.trans(q_s_bf16), out_dtype=tl.float32)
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

            ub = pos_sum - neg_ded + c_g * knorm + eta
            bad_row = (
                (tl.sum((q_s_nan & mask_s).to(tl.int32), axis=0) > 0)
                | (c_g != c_g)
                | (eta != eta)
            )
            keep_q = vis & ((~(ub < tau)) | bad_k | bad_row)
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
    def _select_mxfp4_width_kernel(
        PrimMode, PrimL1, PrimL2, PrimStats,
        WideMode, WideL1, WideL2, WideStats,
        F32Mode, W2Mode,
        PRIM_COST: tl.constexpr,
        WIDE_COST: tl.constexpr,
        S2_COST: tl.constexpr,
        HAS_F32_MODE: tl.constexpr,
        HAS_W2_MODE: tl.constexpr,
    ):
        """1-thread on-device blind prefix router between MXFP4 Primary (S=20) and Wide (S=24) / Dense."""
        if HAS_W2_MODE:
            if tl.load(W2Mode) != 0:
                return
        p_mode = tl.load(PrimMode)
        w_mode = tl.load(WideMode)
        p_surv = tl.load(PrimStats).to(tl.float32) / tl.maximum(1, tl.load(PrimStats + 1)).to(tl.float32)
        w_surv = tl.load(WideStats).to(tl.float32) / tl.maximum(1, tl.load(WideStats + 1)).to(tl.float32)
        prefer_wide = (w_mode != 0) & (
            (p_mode == 0) | ((WIDE_COST + S2_COST * w_surv) < (PRIM_COST + S2_COST * p_surv))
        )
        if prefer_wide:
            tl.store(PrimL1, 0)
            tl.store(PrimL2, 0)
            tl.store(PrimMode, w_mode)
            if HAS_F32_MODE:
                tl.store(F32Mode, w_mode.to(tl.float32))
            tl.store(PrimStats, tl.load(WideStats))
            tl.store(PrimStats + 1, tl.load(WideStats + 1))
        else:
            tl.store(WideMode, 0)
            tl.store(WideL1, 0)
            tl.store(WideL2, 0)
            if HAS_F32_MODE:
                tl.store(F32Mode, p_mode.to(tl.float32))


# ---------------------------------------------------------------------------
# 5. Public Python Launchers (Zero Host Sync, 100% CUDA Graph Safe)
# ---------------------------------------------------------------------------


def compute_k_norm_metric_mxfp4(
    k: torch.Tensor,            # [N, 64] uint8 (packed E2M1)
    sfk_raw: torch.Tensor,      # [N] int32 (RAW un-transposed UE8M0) or [N, 4] uint8
    c_hi: torch.Tensor,         # [128, 128] bfloat16
    c_lo: torch.Tensor,         # [128, 128] bfloat16
    metric_meta: torch.Tensor,  # [4] float32
    *,
    k_norm_out: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    is_euclid: bool = False,
) -> torch.Tensor:
    """Compute strictly certified MXFP4 key norms `[N]` fp32 (`+inf` on `ue8m0 == 255`)."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for compute_k_norm_metric_mxfp4")
    k_u8 = _as_uint8_packed(k)
    if k_u8.ndim != 2 or k_u8.shape[1] != 64:
        raise ValueError(f"Expected packed MXFP4 K shape [N, 64]; got {tuple(k_u8.shape)}")
    n = k_u8.shape[0]
    sfk_i32 = _as_sf_int32(sfk_raw, (n,))
    if k_norm_out is None:
        k_norm_out = torch.empty((n,), device=k_u8.device, dtype=torch.float32)
    if is_euclid:
        block_n = 32
        grid = ((n + block_n - 1) // block_n,)
        _k_norm_euclid_mxfp4_kernel[grid](
            k_u8, sfk_i32, k_norm_out,
            gate if gate is not None else k_norm_out,
            n, BLOCK_N=block_n, GATED=gate is not None,
            enable_fp_fusion=False, num_warps=4, num_stages=3,
        )
        return k_norm_out
    block_n = 128
    blocks_per_cta = 4
    grid = ((n + block_n * blocks_per_cta - 1) // (block_n * blocks_per_cta),)
    _k_norm_metric_mxfp4_kernel[grid](
        k_u8, sfk_i32, c_hi, c_lo, metric_meta, k_norm_out,
        gate if gate is not None else k_norm_out,
        n, BLOCK_N=block_n, BLOCKS_PER_CTA=blocks_per_cta, GATED=gate is not None,
        EUCLID=False,
        enable_fp_fusion=False, num_warps=4, num_stages=1,
    )
    return k_norm_out


def prepare_q_probe_mxfp4_phase4a(
    q: torch.Tensor,               # [M, 32, 64] uint8 (packed E2M1)
    q_scale: torch.Tensor,         # [M, 32] int32 (or [M, 32, 4] uint8)
    weights: torch.Tensor,         # [M, 32] fp32/bf16
    thresholds: torch.Tensor,      # [M] fp32
    k: torch.Tensor,               # [N, 64] uint8 (packed E2M1)
    sfk_raw: torch.Tensor,         # [N] int32 (or [N, 4] uint8)
    samp_ids: torch.Tensor,        # [N_samp] or [M, N_samp] int32
    d_gate_mode: torch.Tensor,     # [1] int32
    cinv_hi_t: torch.Tensor,       # [128, 128] bf16
    cinv_lo_t: torch.Tensor,       # [128, 128] bf16
    cinv_f32: torch.Tensor,        # [128, 128] fp32 (retained for API parity with FP8 Phase 4A)
    metric_meta: torch.Tensor,     # [4] fp32
    *,
    num_slots: int = 20,
    num_neg_dirs: int = 2,
    use_relu_trick: bool = True,
    em_iters: int = 2,
    pgd_steps: int = 2,
    allow_no_merge: bool = True,
    gamma_mma: float = MXFP4_GAMMA_MMA,
    q_probe_out: Optional[torch.Tensor] = None,
    sf_q_probe_out: Optional[torch.Tensor] = None,
    w_probe_out: Optional[torch.Tensor] = None,
    guard_out: Optional[torch.Tensor] = None,
    scratch_out: Optional[torch.Tensor] = None,
    coeff_out: Optional[torch.Tensor] = None,
    row_ids: Optional[torch.Tensor] = None,
    skip_if_gate_nonzero: Optional[torch.Tensor] = None,
    alternate_l2_gate: Optional[torch.Tensor] = None,
    _pack_both: bool = False,
    is_euclid: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly certified MXFP4 Q_probe (`[M, S, 64]` uint8), SF_Q_probe (`[N_padded, num_macro]`
    int32, `stride=(1, N_padded)`), W_probe (`[M, S]` fp32), and Guard (`[M, 2]` fp32).

    Zero host sync; 100% CUDA Graph safe when output/scratch/coeff buffers are preallocated.
    """
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for prepare_q_probe_mxfp4_phase4a")
    del cinv_f32  # Kernel A & B2 use preloaded [128, 128] BF16-TC ci_hi/ci_lo directly
    q_u8 = _as_uint8_packed(q)
    if q_u8.ndim != 3 or q_u8.shape[2] != 64:
        raise ValueError(f"Expected packed MXFP4 Q shape [M, 32, 64]; got {tuple(q_u8.shape)}")
    m, heads, _ = q_u8.shape
    m_raw = validate_mxfp4_probe_config(heads, num_slots, num_neg_dirs)
    block_q_macro, _, _, n_padded, _ = mxfp4_probe_macro_geometry(num_slots)

    k_u8 = _as_uint8_packed(k)
    n = k_u8.shape[0]
    sfq_i32 = _as_sf_int32(q_scale, (m, heads))
    sfk_i32 = _as_sf_int32(sfk_raw, (n,))

    dual = alternate_l2_gate is not None or _pack_both
    if _pack_both and (
        row_ids is None
        or num_neg_dirs != 1
        or any(
            b is None
            for b in (q_probe_out, sf_q_probe_out, w_probe_out, guard_out, scratch_out, coeff_out)
        )
    ):
        raise ValueError("Packed MXFP4 dual-L gate prep requires row_ids and preallocated plane buffers")
    if alternate_l2_gate is not None and (num_neg_dirs != 1 or row_ids is not None):
        raise ValueError("alternate_l2_gate requires full-M L=1/L=2 preparation")

    if samp_ids.ndim == 2:
        if samp_ids.shape[0] != m or samp_ids.stride(1) != 1:
            raise ValueError("Per-row sample IDs must have M rows and contiguous columns")
        n_samp = samp_ids.shape[1]
        sample_row_stride = samp_ids.stride(0)
    elif samp_ids.ndim == 1:
        n_samp = samp_ids.numel()
        sample_row_stride = 0
    else:
        raise ValueError("Expected 1D or [M, N_samp] samp_ids tensor")
    if n_samp not in (16, 32, 64):
        raise ValueError(f"Expected samp_ids length in (16, 32, 64); got {n_samp}")

    scratch_cols = 4
    coeff_dirs = 2 if dual else num_neg_dirs
    if q_probe_out is None:
        q_probe_out = torch.empty((m, num_slots, 64), device=q_u8.device, dtype=torch.uint8)
    if sf_q_probe_out is None:
        sf_q_probe_out = alloc_sf_q_probe(m, num_slots, q_u8.device)
    if w_probe_out is None:
        w_probe_out = torch.empty((m, num_slots), device=q_u8.device, dtype=torch.float32)
    if guard_out is None:
        guard_out = torch.empty((m, 2), device=q_u8.device, dtype=torch.float32)
    if scratch_out is None:
        scratch_out = torch.empty((m, scratch_cols), device=q_u8.device, dtype=torch.float32)
    if coeff_out is None:
        coeff_out = torch.empty((m, coeff_dirs, heads), device=q_u8.device, dtype=torch.float32)

    has_row_ids = row_ids is not None
    row_ids_ptr = row_ids if has_row_ids else d_gate_mode
    grid_n = int(row_ids.numel()) if has_row_ids else m
    has_skip_gate = skip_if_gate_nonzero is not None
    skip_ptr = skip_if_gate_nonzero if has_skip_gate else d_gate_mode

    if _pack_both:
        num_macro_plane = (grid_n + block_q_macro - 1) // block_q_macro
        sfq_plane_stride = num_macro_plane * n_padded
    else:
        num_macro_full = (m + block_q_macro - 1) // block_q_macro
        if sf_q_probe_out.shape != (n_padded, num_macro_full):
            raise ValueError(
                f"Expected sf_q_probe_out shape ({n_padded}, {num_macro_full}); "
                f"got {tuple(sf_q_probe_out.shape)}"
            )
        if sf_q_probe_out.stride(0) != 1 or (num_macro_full > 1 and sf_q_probe_out.stride(1) != n_padded):
            raise ValueError(
                f"Expected sf_q_probe_out stride (1, {n_padded}); got {sf_q_probe_out.stride()}"
            )
        sfq_plane_stride = 0

    # Amortize [128,128] C_inv load across 4 rows/CTA only when non-Euclidean; pure Euclid uses 1 row/CTA (4x parallelism!)
    rows_per_cta = 4 if ((not is_euclid) and (not has_row_ids) and m >= 1024 and m % 4 == 0) else 1
    planes = 2 if _pack_both else 1
    grid = (grid_n // rows_per_cta, planes)

    _prep_pos_mxfp4_phase4a_kernel[grid](
        q_u8, sfq_i32, weights, cinv_hi_t, cinv_lo_t, metric_meta,
        d_gate_mode, skip_ptr, row_ids_ptr,
        q_probe_out, sf_q_probe_out, w_probe_out, scratch_out,
        sfq_plane_stride,
        H=heads, S=num_slots, M_RAW=m_raw,
        BLOCK_Q_MACRO=block_q_macro, N_PADDED=n_padded,
        USE_RELU_TRICK=use_relu_trick, SCRATCH_COLS=scratch_cols,
        HAS_ROW_IDS=has_row_ids, HAS_SKIP_GATE=has_skip_gate,
        ALLOW_NO_MERGE=allow_no_merge,
        L2Gate_ptr=alternate_l2_gate, DUAL_L=dual, PACK_BOTH=_pack_both,
        ROWS_PER_CTA=rows_per_cta, EUCLID=bool(is_euclid), num_warps=4, num_stages=1,
    )
    _prep_neg_fit_mxfp4_kernel[grid](
        q_u8, sfq_i32, weights, thresholds, k_u8, sfk_i32, samp_ids,
        d_gate_mode, skip_ptr, row_ids_ptr, coeff_out,
        H=heads, NUM_NEG_DIRS=num_neg_dirs,
        N_SAMP=n_samp, EM_ITERS=em_iters, PGD_STEPS=pgd_steps,
        HAS_ROW_IDS=has_row_ids, HAS_SKIP_GATE=has_skip_gate,
        L2Gate_ptr=alternate_l2_gate, DUAL_L=dual, PACK_BOTH=_pack_both,
        ROWS_PER_CTA=rows_per_cta, SAMPLE_ROW_STRIDE=sample_row_stride,
        num_warps=4,
    )
    _prep_neg_encode_mxfp4_phase4a_kernel[grid](
        q_u8, sfq_i32, thresholds, cinv_hi_t, cinv_lo_t, metric_meta,
        d_gate_mode, skip_ptr, row_ids_ptr,
        scratch_out, coeff_out, q_probe_out, sf_q_probe_out, w_probe_out, guard_out,
        sfq_plane_stride,
        H=heads, S=num_slots, M_RAW=m_raw,
        BLOCK_Q_MACRO=block_q_macro, N_PADDED=n_padded,
        NUM_NEG_DIRS=num_neg_dirs, SCRATCH_COLS=scratch_cols,
        HAS_ROW_IDS=has_row_ids, HAS_SKIP_GATE=has_skip_gate,
        GAMMA_MMA=float(gamma_mma),
        L2Gate_ptr=alternate_l2_gate, DUAL_L=dual, PACK_BOTH=_pack_both,
        ROWS_PER_CTA=rows_per_cta, EUCLID=bool(is_euclid), num_warps=4, num_stages=1,
    )
    return q_probe_out, sf_q_probe_out, w_probe_out, guard_out


def check_npos_shortcircuit_mxfp4(
    weights: torch.Tensor,
    d_gate_mode: torch.Tensor,
    d_gate_stats: torch.Tensor,
    *,
    num_slots: int = 20,
    max_pos_frac: float = 0.90,
    heads: int = 32,
) -> None:
    """1-CTA atomic-free stratified n_pos gate for H=32 MXFP4 (default `max_pos_frac=0.90`
    so DS-V4.1-Flash `n_pos ~ 21..25/32` always passes).
    """
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for check_npos_shortcircuit_mxfp4")
    if heads != 32:
        raise ValueError(f"MXFP4 n_pos shortcircuit requires heads=32; got {heads}")
    m = weights.shape[0]
    mode_id = mxfp4_gate_mode_id(num_slots)
    max_num = int(round(max_pos_frac * 100.0))
    sample_rows = 256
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


def alloc_mxfp4_sampled_planes(
    num_sample_rows: int,
    num_slots: int,
    device: torch.device,
    *,
    heads: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preallocate disjoint 2-plane (L=1, L=2) sampled buffers for `eval_w2_online_gate_dual_l_mxfp4`."""
    block_q_macro, _, _, n_padded, _ = mxfp4_probe_macro_geometry(num_slots)
    num_macro_sub = (num_sample_rows + block_q_macro - 1) // block_q_macro
    qp = torch.empty((2, num_sample_rows, num_slots, 64), device=device, dtype=torch.uint8)
    sfq = torch.zeros((2, num_macro_sub, n_padded), device=device, dtype=torch.int32)
    wp = torch.empty((2, num_sample_rows, num_slots), device=device, dtype=torch.float32)
    guards = torch.empty((2, num_sample_rows, 2), device=device, dtype=torch.float32)
    scratch = torch.empty((2, num_sample_rows, 4), device=device, dtype=torch.float32)
    coeff = torch.empty((2, num_sample_rows, 2, heads), device=device, dtype=torch.float32)
    return qp, sfq, wp, guards, scratch, coeff


def eval_w2_online_gate_dual_l_mxfp4(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    thresholds: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    k: torch.Tensor,
    sfk_raw: torch.Tensor,
    k_norm: torch.Tensor,
    samp_ids: torch.Tensor,
    row_ids: torch.Tensor,
    w2_tiles: torch.Tensor,
    q_probe_buf: torch.Tensor,
    sf_q_probe_buf: torch.Tensor,
    w_probe_buf: torch.Tensor,
    guard_buf: torch.Tensor,
    scratch_buf: torch.Tensor,
    coeff_buf: torch.Tensor,
    cinv_hi_t: torch.Tensor,
    cinv_lo_t: torch.Tensor,
    cinv_f32: torch.Tensor,
    metric_meta: torch.Tensor,
    src_gate_mode: torch.Tensor,
    dst_gate_l1: torch.Tensor,
    dst_gate_l2: torch.Tensor,
    dst_gate_any: torch.Tensor,
    dst_stats: torch.Tensor,
    tmp_stats_l1: torch.Tensor,
    tmp_stats_l2: torch.Tensor,
    *,
    num_slots: int = 20,
    heads: int = 32,
    group_size: int = 4,
    use_relu_trick: bool = True,
    allow_no_merge: bool = True,
    num_sample_groups: int = 32,
    num_sample_tiles: int = 16,
    margin: float = 0.04,
    bypass_thresh: float = 0.96,
    s1_cost_l1: Optional[float] = None,
    s1_cost_l2: Optional[float] = None,
    s2_mult: float = 3.20,
    gate_f32_out: Optional[torch.Tensor] = None,
    inherit_any: Optional[torch.Tensor] = None,
    inherit_l1: Optional[torch.Tensor] = None,
    inherit_l2: Optional[torch.Tensor] = None,
    inherit_stats: Optional[torch.Tensor] = None,
    sampled_planes: Optional[Tuple[torch.Tensor, ...]] = None,
    reuse_samples: bool = False,
    count_partials: Optional[torch.Tensor] = None,
    is_euclid: bool = False,
) -> None:
    """Device-side zero-host-sync MXFP4 dual-L (L=1 vs L=2 vs Dense) blind prefix online gate."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for eval_w2_online_gate_dual_l_mxfp4")
    q_u8 = _as_uint8_packed(q)
    k_u8 = _as_uint8_packed(k)
    m = q_u8.shape[0]
    n = k_u8.shape[0]
    sfk_i32 = _as_sf_int32(sfk_raw, (n,))
    mode_id = mxfp4_gate_mode_id(num_slots)
    block_q_macro, _, _, n_padded, _ = mxfp4_probe_macro_geometry(num_slots)

    default_s1 = {16: 0.44, 20: 0.50, 24: 0.62}[num_slots]
    c1_s1 = float(default_s1 if s1_cost_l1 is None else s1_cost_l1)
    c2_s1 = float(default_s1 if s1_cost_l2 is None else s1_cost_l2)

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
            raise ValueError("dual gate needs sampled_planes and 4 int32s per count tile")
    if not num_parts:
        tmp_stats_l1[:2].zero_()
        tmp_stats_l2[:2].zero_()

    packed = sampled_planes is not None
    if reuse_samples and not packed:
        raise ValueError("reuse_samples=True requires sampled_planes")
    num_sample_rows = int(row_ids.numel())
    sfq_plane_stride = ((num_sample_rows + block_q_macro - 1) // block_q_macro) * n_padded

    if packed and not reuse_samples:
        qp, sfq, wp, guards, scratch, coeff = sampled_planes
        prepare_q_probe_mxfp4_phase4a(
            q_u8, q_scale, weights, thresholds, k_u8, sfk_i32, samp_ids, src_gate_mode,
            cinv_hi_t, cinv_lo_t, cinv_f32, metric_meta,
            num_slots=num_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
            allow_no_merge=allow_no_merge,
            q_probe_out=qp, sf_q_probe_out=sfq, w_probe_out=wp, guard_out=guards,
            scratch_out=scratch, coeff_out=coeff, row_ids=row_ids,
            skip_if_gate_nonzero=inherit_any, _pack_both=True, is_euclid=is_euclid,
        )

    passes = ((2, count_partials),) if num_parts else ((1, tmp_stats_l1), (2, tmp_stats_l2))
    for nd, stats in passes:
        if num_parts:
            q_eval, sfq_eval, w_eval, g_eval = sampled_planes[:4]
        elif packed:
            q_eval, sfq_eval, w_eval, g_eval = (buf[nd - 1] for buf in sampled_planes[:4])
        else:
            q_eval, sfq_eval, w_eval, g_eval = prepare_q_probe_mxfp4_phase4a(
                q_u8, q_scale, weights, thresholds, k_u8, sfk_i32, samp_ids, src_gate_mode,
                cinv_hi_t, cinv_lo_t, cinv_f32, metric_meta,
                num_slots=num_slots, num_neg_dirs=nd, use_relu_trick=use_relu_trick,
                allow_no_merge=allow_no_merge,
                q_probe_out=q_probe_buf, sf_q_probe_out=sf_q_probe_buf,
                w_probe_out=w_probe_buf, guard_out=guard_buf,
                scratch_out=scratch_buf, coeff_out=coeff_buf, row_ids=row_ids,
                skip_if_gate_nonzero=inherit_any, is_euclid=is_euclid,
            )
        _w2_online_gate_count_mxfp4_kernel[(eff_groups, eff_blocks128, 2 if num_parts else 1)](
            q_eval, sfq_eval, w_eval, g_eval, thresholds, starts, ends,
            k_u8, sfk_i32, k_norm, w2_flat, src_gate_mode, skip_ptr, stats,
            m, n, n_w2_tiles, eff_groups, eff_blocks128, sfq_plane_stride,
            S=num_slots, S_PAD=s_pad, M_RAW=num_slots - 1 - 2 * nd,
            NUM_NEG_DIRS=nd, BLOCK_Q_MACRO=block_q_macro, N_PADDED=n_padded,
            GROUP_SIZE=group_size, USE_RELU_TRICK=use_relu_trick,
            HAS_SKIP_GATE=has_inherit, PACKED_ROWS=packed, DUAL_PLANES=bool(num_parts),
            COMPUTE_EUCLID_KNORM=bool(is_euclid),
            num_warps=4,
        )

    has_gate_f32 = gate_f32_out is not None
    gate_f32_ptr = gate_f32_out if has_gate_f32 else k_norm
    inh_any_ptr = inherit_any if has_inherit else src_gate_mode
    inh_l1_ptr = inherit_l1 if has_inherit else src_gate_mode
    inh_l2_ptr = inherit_l2 if has_inherit else src_gate_mode
    inh_st_ptr = inherit_stats if has_inherit else dst_stats
    _w2_online_gate_decide_dual_l_kernel[(1,)](
        src_gate_mode, tmp_stats_l1, tmp_stats_l2,
        dst_gate_l1, dst_gate_l2, dst_gate_any, dst_stats,
        gate_f32_ptr, inh_any_ptr, inh_l1_ptr, inh_l2_ptr, inh_st_ptr,
        count_partials if count_partials is not None else tmp_stats_l1,
        NUM_PARTS=num_parts, BLOCK_PARTS=triton.next_power_of_2(max(1, num_parts)),
        S1_COST_L1=c1_s1, S1_COST_L2=c2_s1,
        STAGE2_MULT=float(s2_mult), MARGIN=float(margin),
        BYPASS_THRESH=float(bypass_thresh), PRUNE_MODE_ID=mode_id,
        HAS_GATE_F32=has_gate_f32, HAS_INHERIT=has_inherit, num_warps=1,
    )


def select_mxfp4_width(
    prim_mode: torch.Tensor,
    prim_l1: torch.Tensor,
    prim_l2: torch.Tensor,
    prim_stats: torch.Tensor,
    wide_mode: torch.Tensor,
    wide_l1: torch.Tensor,
    wide_l2: torch.Tensor,
    wide_stats: torch.Tensor,
    *,
    f32_mode: Optional[torch.Tensor] = None,
    w2_mode: Optional[torch.Tensor] = None,
    prim_cost: float = 0.50,
    wide_cost: float = 0.62,
    s2_cost: float = 3.20,
) -> None:
    """1-thread on-device blind prefix router selecting best of {S=20, S=24, Dense K2 1.00x}."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for select_mxfp4_width")
    has_f32 = f32_mode is not None
    has_w2 = w2_mode is not None
    _select_mxfp4_width_kernel[(1,)](
        prim_mode, prim_l1, prim_l2, prim_stats,
        wide_mode, wide_l1, wide_l2, wide_stats,
        f32_mode if has_f32 else prim_stats,
        w2_mode if has_w2 else prim_mode,
        PRIM_COST=float(prim_cost),
        WIDE_COST=float(wide_cost),
        S2_COST=float(s2_cost),
        HAS_F32_MODE=has_f32,
        HAS_W2_MODE=has_w2,
        num_warps=1,
    )


# ---------------------------------------------------------------------------
# 6. Exact Reference Upper-Bound Evaluator (For Unit Tests & 0-Violation Audits)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_probe_ub_reference_mxfp4(
    q_probe: torch.Tensor,     # [M, S, 64] uint8 (or [M*S, 64])
    sf_q_probe: torch.Tensor,  # [N_padded, num_macro_blocks] int32 (or [M, S] int32)
    w_probe: torch.Tensor,     # [M, S] float32 (or [M*S])
    guard: torch.Tensor,       # [M, 2] float32
    k: torch.Tensor,           # [N, 64] uint8
    sfk_raw: torch.Tensor,     # [N] int32 (or [N, 4] uint8)
    k_norm: torch.Tensor,      # [N] float32
    *,
    num_neg_dirs: int = 2,
    use_relu_trick: bool = True,
) -> torch.Tensor:
    """Reference FP32 evaluator matching the exact Pass-1 `fp4_probe_filter.py` UB formula."""
    m = guard.shape[0]
    qp_u8 = _as_uint8_packed(q_probe)
    s = qp_u8.shape[1] if qp_u8.ndim == 3 else qp_u8.shape[0] // m
    qp_u8 = qp_u8.reshape(m, s, 64)
    wp = w_probe.float().reshape(m, s)
    sfq_2d = unpack_sf_q_probe(sf_q_probe, m, s)

    k_u8 = _as_uint8_packed(k)
    n = k_u8.shape[0]
    sfk_i32 = _as_sf_int32(sfk_raw, (n,))
    kn = k_norm.float().reshape(n)

    m_raw = s - 1 - 2 * num_neg_dirs
    qf = dequant_mxfp4(qp_u8, sfq_2d)  # [M, S, 128]
    kf = dequant_mxfp4(k_u8, sfk_i32)  # [N, 128]

    dots = torch.einsum("msd,nd->msn", qf, kf)  # [M, S, N]
    pos_mult = 2.0 if use_relu_trick else 1.0
    pos_sum = (
        dots[:, : m_raw + 1, :].clamp_min(0.0)
        * (wp[:, : m_raw + 1] * pos_mult).unsqueeze(-1)
    ).sum(dim=1)

    neg0 = (
        dots[:, m_raw + 1, :] * wp[:, m_raw + 1].unsqueeze(-1)
        + dots[:, m_raw + 2, :] * wp[:, m_raw + 2].unsqueeze(-1)
    )
    if num_neg_dirs == 1:
        neg_ded = neg0.clamp_min(0.0)
    else:
        neg1 = (
            dots[:, m_raw + 3, :] * wp[:, m_raw + 3].unsqueeze(-1)
            + dots[:, m_raw + 4, :] * wp[:, m_raw + 4].unsqueeze(-1)
        )
        neg_ded = torch.maximum(neg0, neg1).clamp_min(0.0)

    c_g = guard[:, 0].unsqueeze(1)
    eta = guard[:, 1].unsqueeze(1)
    ub = pos_sum - neg_ded + c_g * kn.unsqueeze(0) + eta

    bad_row = (~torch.isfinite(c_g)) | (~torch.isfinite(eta)) | has_nan_ue8m0(sfq_2d).any(dim=1, keepdim=True)
    if bad_row.any():
        ub[bad_row.squeeze(1), :] = float("inf")
    bad_k = (~torch.isfinite(kn)) | has_nan_ue8m0(sfk_i32)
    if bad_k.any():
        ub[:, bad_k] = float("inf")
    return ub


__all__ = [
    "GATE_DENSE",
    "GATE_PRUNE_S16",
    "GATE_PRUNE_S20",
    "GATE_PRUNE_S24",
    "GATE_STATS_LEN",
    "MXFP4_GAMMA_MMA",
    "alloc_mxfp4_sampled_planes",
    "alloc_sf_q_probe",
    "build_gate_sample_row_ids",
    "check_npos_shortcircuit_mxfp4",
    "compute_k_norm_metric_mxfp4",
    "dequant_mxfp4",
    "encode_mxfp4_hilo",
    "encode_mxfp4_single",
    "eval_probe_ub_reference_mxfp4",
    "eval_w2_online_gate_dual_l_mxfp4",
    "fit_geom_mean_metric_mxfp4_device",
    "has_nan_ue8m0",
    "make_w02_sample_key_ids",
    "mxfp4_gate_mode_id",
    "mxfp4_probe_macro_geometry",
    "prepare_q_probe_mxfp4_phase4a",
    "select_mxfp4_width",
    "unpack_sf_q_probe",
    "validate_mxfp4_probe_config",
]
