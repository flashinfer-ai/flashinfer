"""MoEMicroKernelBackend — compact routed NVFP4 MoE kernel for SM120."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Uint32, Uint64

from cutlass.cutlass_dsl import Int32, Int64

from b12x._lib.utils import (
    current_cuda_stream,
    get_num_sm,
    get_max_active_clusters,
    make_ptr,
)
from b12x._lib.intrinsics import (
    atomic_add_global_i32,
    bfloat2_to_float2_scaled,
    cvt_e4m3_to_f32_via_f16,
    cvt_e4m3x4_to_f32x4,
    cvt_e8m0_to_f32,
    cvt_e8m0x4_to_f32x4,
    cvt_f32_to_e4m3,
    cvt_w4a16_packed_e4m3_scale_to_f32,
    fmax_f32,
    f32_to_raw_bits,
    u32_as_f32,
    f16x2_to_f32x2,
    fp4_decode_4bytes,
    fp4_dot4_sum_f32acc,
    fp4_dot8_sum_f32acc,
    get_ptr_as_int64,
    ld_global_acquire_i32,
    ld_global_cg_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    mx_scale_from_amax32,
    nvfp4_scale_from_amax,
    nrv2_fp4_word,
    quant_dequant_e4m3_2,
    pack_f32x2_to_f16x2,
    prefetch_global_l2,
    quant_dequant_2,
    quantize_block_fp4,
    pack_f32x2_to_bfloat2,
    red_add_global_f32,
    spin_wait_global_eq_i32,
    st_global_f32,
    st_global_i32,
    st_global_release_i32,
    threadfence,
    warp_reduce,
)
from b12x._lib.intrinsics import (
    _f16x2_dot_sum_f32acc,
    _f16x2_dot_sum_f32acc_packed,
    fp8x4_e4m3_to_half2x2,
    packed_decode_lut_e4m3_to_e4m3x8,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_trellis_lane_geom,
)
from b12x.moe._shared.kernels.activations import (
    GELU_TANH,
    GELU_TANH_CUBIC,
    GELU_TANH_SIGMOID_SCALE,
    NRV2_A4_ACTIVATIONS,
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
    SWIGLUOAI_UNINTERLEAVE,
    is_gated_moe_activation,
    normalize_moe_activation,
    normalize_swiglu_alpha_for_activation,
    normalize_swiglu_beta_for_activation,
    normalize_swiglu_limit_for_activation,
)


_BLOCK_SIZE = 16
# MX-FP6 block scales use 32 elements per vector (see b12x._lib.fp6).
MXFP6_BLOCK_SIZE = 32
_FP8_E4M3_MAX = 448.0
_FC2_TILE_RECIP_GS_NUM = 6.0 * _FP8_E4M3_MAX
_NUM_WARPS = 16
_BLOCK_DIM = _NUM_WARPS * 32
_K_PER_CTA = 16
_MAX_DIRECT_K_SEGMENTS = 12
_W4A16_PACKED_E4M3_SCALE_CACHE_VERSION = 1


def _direct_k_segments_supported(k_segments: int) -> bool:
    return 1 <= int(k_segments) <= _MAX_DIRECT_K_SEGMENTS


def _align_up(value: int, align: int) -> int:
    return ((int(value) + int(align) - 1) // int(align)) * int(align)


def _direct_k_segments_for_k(k: int) -> int:
    return _align_up(k, 32 * _BLOCK_SIZE) // (32 * _BLOCK_SIZE)


def _fc1_chunks_for_m(m: int, n: int) -> int:
    rows_per_warp = max(1, int(m))
    rows_per_chunk = max(_BLOCK_SIZE, _NUM_WARPS * rows_per_warp)
    chunks = max(1, int(n) // rows_per_chunk)
    while chunks > 1:
        i_chunk = int(n) // chunks
        if int(n) % chunks == 0 and i_chunk % _BLOCK_SIZE == 0:
            return chunks
        chunks -= 1
    return 1


# --- MX-FP6 (w6a8_mx) decode micro path ------------------------------------
# MX-FP6 weights use 32-element UE8M0 block scales (vs FP4's 16-element E4M3),
# and are stored 3:4-packed (3 bytes per 4 codes). The decode micro path
# mirrors the FP4 micro GEMV but resolves codes through the shared decode LUT
# primitive (b12x._lib.fp6) instead of the FP4 software dot.
_MXFP6_ELEMS_PER_SEGMENT = 32 * MXFP6_BLOCK_SIZE  # 32 scale blocks per K segment


def _fp6_micro_enabled() -> bool:
    """Opt-in gate for the MX-FP6 decode micro path (default off).

    Keeps the validated dynamic FP6 fused path as the only FP6 backend until
    the micro kernel is wired into dispatch and numerically proven.
    """
    return os.environ.get("B12X_ENABLE_FP6_MICRO", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _mxfp6_micro_k_segments_for_k(k: int) -> int:
    return _align_up(k, _MXFP6_ELEMS_PER_SEGMENT) // _MXFP6_ELEMS_PER_SEGMENT


def _mxfp6_micro_shapes_ok(
    m: int, k: int, n: int, num_topk: int, weight_E: int
) -> bool:
    """Format-fundamental shape predicate for the MX-FP6 decode micro path.

    Mirrors ``MoEMicroKernelBackend.is_supported`` but at the FP6 32-element
    block granularity. FC1-chunk feasibility for a specific ``(m, n)`` is
    validated by ``configure`` once the kernel geometry is built; this gate
    covers the constraints that hold independent of the kernel inner-loop
    tiling.
    """
    if m not in (1, 2, 4, 8):
        return False
    if k <= 0 or k % MXFP6_BLOCK_SIZE != 0 or k % 128 != 0:
        return False
    if _mxfp6_micro_k_segments_for_k(k) > _MAX_DIRECT_K_SEGMENTS:
        return False
    if n <= 0 or n % MXFP6_BLOCK_SIZE != 0:
        return False
    return 0 < num_topk <= 32 and weight_E > 0


@dataclass(frozen=True)
class _ShapeConfig:
    """Compile-time shape constants."""

    k_dim: int
    n: int
    two_n: int
    weight_E: int
    num_topk: int
    k_half: int
    n_half: int
    w1_sf_rows: int
    w1_sf_cols: int
    w2_sf_rows: int
    w2_sf_cols: int
    k_blocks: int
    k_segments: int
    k_segments_aligned: bool
    fc1_chunks: int
    fc1_chunks_per_block: int
    i_chunk: int
    rows_per_warp_fc1: int
    smem_xh_stride: int
    smem_xh_size: int
    inter_blocks: int
    inter_u32: int
    fc2_n_chunks: int


def _make_shape_config(
    *,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    weight_E: int,
    is_gated: bool = True,
) -> _ShapeConfig:
    k_half = k // 2
    n_half = n // 2
    two_n = 2 * n if is_gated else n
    w1_sf_rows = _align_up(two_n, 128)
    w1_sf_cols = _align_up(k // _BLOCK_SIZE, 4)
    w2_sf_rows = _align_up(k, 128)
    w2_sf_cols = _align_up(n // _BLOCK_SIZE, 4)
    k_blocks = k // _BLOCK_SIZE
    k_segments = _direct_k_segments_for_k(k)
    k_segments_aligned = k_blocks == k_segments * 32
    fc1_chunks = _fc1_chunks_for_m(m, n)
    fc1_chunks_per_block = 16  # chunks per 128-wide swizzle block
    i_chunk = n // fc1_chunks
    rows_per_warp_fc1 = i_chunk // _NUM_WARPS
    smem_xh_stride = k_segments * (_BLOCK_SIZE // 2) + 1
    smem_xh_size = k_half + (k // (_BLOCK_SIZE * 8))
    inter_blocks = i_chunk // _BLOCK_SIZE
    fc2_n_chunks = (n // 2 + 127) // 128
    inter_u32 = fc2_n_chunks * 128 * num_topk
    return _ShapeConfig(
        k_dim=k,
        n=n,
        two_n=two_n,
        weight_E=weight_E,
        num_topk=num_topk,
        k_half=k_half,
        n_half=n_half,
        w1_sf_rows=w1_sf_rows,
        w1_sf_cols=w1_sf_cols,
        w2_sf_rows=w2_sf_rows,
        w2_sf_cols=w2_sf_cols,
        k_blocks=k_blocks,
        k_segments=k_segments,
        k_segments_aligned=k_segments_aligned,
        fc1_chunks=fc1_chunks,
        fc1_chunks_per_block=fc1_chunks_per_block,
        i_chunk=i_chunk,
        rows_per_warp_fc1=rows_per_warp_fc1,
        smem_xh_stride=smem_xh_stride,
        smem_xh_size=smem_xh_size,
        inter_blocks=inter_blocks,
        inter_u32=inter_u32,
        fc2_n_chunks=fc2_n_chunks,
    )


def _remake_shape_config_fc1(cfg: _ShapeConfig, fc1_chunks: int) -> _ShapeConfig:
    i_chunk = cfg.n // fc1_chunks
    rows_per_warp_fc1 = i_chunk // _NUM_WARPS
    smem_xh_stride = cfg.k_segments * (_BLOCK_SIZE // 2) + 1
    smem_xh_size = cfg.k_half + (cfg.k_dim // (_BLOCK_SIZE * 8))
    inter_blocks = i_chunk // _BLOCK_SIZE
    fc2_n_chunks = (cfg.n // 2 + 127) // 128
    inter_u32 = fc2_n_chunks * 128 * cfg.num_topk
    return _ShapeConfig(
        k_dim=cfg.k_dim,
        n=cfg.n,
        two_n=cfg.two_n,
        weight_E=cfg.weight_E,
        num_topk=cfg.num_topk,
        k_half=cfg.k_half,
        n_half=cfg.n_half,
        w1_sf_rows=cfg.w1_sf_rows,
        w1_sf_cols=cfg.w1_sf_cols,
        w2_sf_rows=cfg.w2_sf_rows,
        w2_sf_cols=cfg.w2_sf_cols,
        k_blocks=cfg.k_blocks,
        k_segments=cfg.k_segments,
        k_segments_aligned=cfg.k_segments_aligned,
        fc1_chunks=fc1_chunks,
        fc1_chunks_per_block=cfg.fc1_chunks_per_block,
        i_chunk=i_chunk,
        rows_per_warp_fc1=rows_per_warp_fc1,
        smem_xh_stride=smem_xh_stride,
        smem_xh_size=smem_xh_size,
        inter_blocks=inter_blocks,
        inter_u32=inter_u32,
        fc2_n_chunks=fc2_n_chunks,
    )


@cute.jit
def _block_dot_hfma2_f32acc(
    u_a: Uint32,
    u_b: Uint32,
    smem_xh: cute.Tensor,
    xh_base: Int32,
) -> Float32:
    xh0 = Uint32(smem_xh[xh_base + Int32(0)])
    xh1 = Uint32(smem_xh[xh_base + Int32(1)])
    xh2 = Uint32(smem_xh[xh_base + Int32(2)])
    xh3 = Uint32(smem_xh[xh_base + Int32(3)])
    xh4 = Uint32(smem_xh[xh_base + Int32(4)])
    xh5 = Uint32(smem_xh[xh_base + Int32(5)])
    xh6 = Uint32(smem_xh[xh_base + Int32(6)])
    xh7 = Uint32(smem_xh[xh_base + Int32(7)])
    return fp4_dot8_sum_f32acc(u_a, u_b, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7)


@cute.jit
def _block_dot_hfma2_pair_f32acc(
    up_a: Uint32,
    up_b: Uint32,
    gate_a: Uint32,
    gate_b: Uint32,
    smem_xh: cute.Tensor,
    xh_base: Int32,
) -> Tuple[Float32, Float32]:
    xh0 = Uint32(smem_xh[xh_base + Int32(0)])
    xh1 = Uint32(smem_xh[xh_base + Int32(1)])
    xh2 = Uint32(smem_xh[xh_base + Int32(2)])
    xh3 = Uint32(smem_xh[xh_base + Int32(3)])
    xh4 = Uint32(smem_xh[xh_base + Int32(4)])
    xh5 = Uint32(smem_xh[xh_base + Int32(5)])
    xh6 = Uint32(smem_xh[xh_base + Int32(6)])
    xh7 = Uint32(smem_xh[xh_base + Int32(7)])
    up = fp4_dot8_sum_f32acc(up_a, up_b, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7)
    gate = fp4_dot8_sum_f32acc(gate_a, gate_b, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7)
    return up, gate


@cute.jit
def _block_dot4_f32acc(
    u_val: Uint32,
    smem_xh: cute.Tensor,
    xh_base: Int32,
) -> Float32:
    xh0 = Uint32(smem_xh[xh_base + Int32(0)])
    xh1 = Uint32(smem_xh[xh_base + Int32(1)])
    xh2 = Uint32(smem_xh[xh_base + Int32(2)])
    xh3 = Uint32(smem_xh[xh_base + Int32(3)])
    return fp4_dot4_sum_f32acc(u_val, xh0, xh1, xh2, xh3)


@cute.jit
def _block_dot4_pair_f32acc(
    up_val: Uint32,
    gate_val: Uint32,
    smem_xh: cute.Tensor,
    xh_base: Int32,
) -> Tuple[Float32, Float32]:
    xh0 = Uint32(smem_xh[xh_base + Int32(0)])
    xh1 = Uint32(smem_xh[xh_base + Int32(1)])
    xh2 = Uint32(smem_xh[xh_base + Int32(2)])
    xh3 = Uint32(smem_xh[xh_base + Int32(3)])
    up = fp4_dot4_sum_f32acc(up_val, xh0, xh1, xh2, xh3)
    gate = fp4_dot4_sum_f32acc(gate_val, xh0, xh1, xh2, xh3)
    return up, gate


@cute.jit
def _token_publish_fc1_ready(
    barrier_count: cute.Tensor,
    barrier_epoch: cute.Tensor,
    token_idx: Int32,
    expected_epoch: Int32,
    chunks_per_token: Int32,
    is_cta_leader: Int32,
):
    if is_cta_leader > Int32(0):
        count_addr = get_ptr_as_int64(barrier_count, token_idx)
        epoch_addr = get_ptr_as_int64(barrier_epoch, token_idx)
        arrived = atomic_add_global_i32(count_addr, Int32(1))
        if arrived == chunks_per_token - Int32(1):
            st_global_i32(count_addr, Int32(0))
            st_global_release_i32(epoch_addr, expected_epoch + Int32(1))


@cute.jit
def _token_wait_fc1_ready(
    barrier_epoch: cute.Tensor,
    token_idx: Int32,
    expected_epoch: Int32,
    is_cta_leader: Int32,
):
    cute.arch.sync_threads()
    if is_cta_leader > Int32(0):
        epoch_addr = get_ptr_as_int64(barrier_epoch, token_idx)
        spin_wait_global_eq_i32(epoch_addr, expected_epoch)
    cute.arch.sync_threads()


class MoEMicroKernelBackend:
    """Decode-focused compact MoE kernel for SM120."""

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        output_tile_count_n: int,
        *,
        fast_math: bool = False,
        activation: str = "silu",
        share_input_across_experts: bool = False,
        share_expert_scales: bool = False,
        single_token: bool = False,
        dynamic_down_scale: bool = False,
        compile_time_phase: int = 0,
        w4a16_mode: bool = False,
        a8_mx_mode: bool = False,
        scale_format: str = "e4m3_k16",
        e4m3_scale_layout: str = "packed",
        e8m0_scale_layout: str = "packed",
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        w13_layout: str = "w13",
        weight_layout: str = "modelopt",
        trellis_bits: int | None = None,
        trellis_intermediate_hadamard: bool = False,
        _native_packed_m1: bool = False,
    ):
        activation = normalize_moe_activation(activation)
        if int(compile_time_phase) not in {0, 1, 2}:
            raise ValueError(f"unsupported direct micro phase {compile_time_phase!r}")
        if scale_format not in {"e4m3_k16", "e8m0_k32"}:
            raise ValueError(f"unsupported micro scale_format {scale_format!r}")
        if w4a16_mode and a8_mx_mode:
            raise ValueError("w4a16_mode and a8_mx_mode are mutually exclusive")
        if scale_format == "e8m0_k32" and not (w4a16_mode or a8_mx_mode):
            raise ValueError("e8m0_k32 scales require the W4A16 or a8_mx micro mode")
        if e8m0_scale_layout not in {"packed", "logical"}:
            raise ValueError(
                f"unsupported micro e8m0_scale_layout {e8m0_scale_layout!r}"
            )
        if e4m3_scale_layout not in {"packed", "modelopt"}:
            raise ValueError(
                f"unsupported micro e4m3_scale_layout {e4m3_scale_layout!r}"
            )
        swiglu_limit = normalize_swiglu_limit_for_activation(activation, swiglu_limit)
        swiglu_alpha = normalize_swiglu_alpha_for_activation(activation, swiglu_alpha)
        swiglu_beta = normalize_swiglu_beta_for_activation(activation, swiglu_beta)
        if w13_layout not in {"w13", "w31"}:
            raise ValueError(f"unsupported micro w13_layout {w13_layout!r}")
        if weight_layout not in {"modelopt", "trellis_t256", "nrv2"}:
            raise ValueError(f"unsupported micro weight_layout {weight_layout!r}")
        if weight_layout == "nrv2" and (
            activation not in NRV2_A4_ACTIVATIONS or w4a16_mode or a8_mx_mode
        ):
            raise ValueError(
                "NRV2 micro weights require A4 with ReLU², SiLU, or GELU-tanh"
            )
        if activation == GELU_TANH and (
            w4a16_mode or a8_mx_mode or weight_layout not in {"modelopt", "nrv2"}
        ):
            raise ValueError("GELU-tanh micro requires NVFP4 A4 weights")
        if weight_layout == "trellis_t256":
            if trellis_bits not in (2, 3, 4):
                raise ValueError(
                    "trellis_t256 micro weights require trellis_bits in "
                    f"{{2, 3, 4}}, got {trellis_bits!r}"
                )
            if not is_gated_moe_activation(activation):
                raise ValueError(
                    "trellis_t256 micro weights require a gated activation"
                )
        elif trellis_bits is not None or trellis_intermediate_hadamard:
            raise ValueError(
                "trellis_bits/trellis_intermediate_hadamard require weight_layout 'trellis_t256'"
            )
        self.scale_format = scale_format
        self.scale_format_e8m0_k32 = scale_format == "e8m0_k32"
        self.e8m0_scale_layout = e8m0_scale_layout
        self.e8m0_scale_layout_logical = e8m0_scale_layout == "logical"
        self.w13_layout = w13_layout
        # "w31" (gate_up) keeps the gate half first; "w13" (up_gate) keeps up first.
        self.w13_gate_first = w13_layout == "w31"
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.swiglu_alpha = float(swiglu_alpha)
        self.swiglu_beta = float(swiglu_beta)
        self.sf_vec_size = sf_vec_size
        del fast_math
        self.activation = activation
        self.is_gated = is_gated_moe_activation(activation)
        self.is_situ = activation == SITU
        self.is_swigluoai = activation == SWIGLUOAI_UNINTERLEAVE
        self.is_gelu_tanh = activation == GELU_TANH
        self.share_input_across_experts = share_input_across_experts
        self.share_expert_scales = share_expert_scales
        self.single_token = single_token
        self.dynamic_down_scale = dynamic_down_scale
        self.compile_time_phase = int(compile_time_phase)
        self.w4a16_mode = w4a16_mode
        self.w4a16_packed_scales = w4a16_mode and e4m3_scale_layout == "packed"
        # a8_mx: quantize-dequantize activations through E4M3 with per-32
        # UE8M0 block scales (no global scale) so decode numerics track the
        # w4a8 prefill recipe. Same f16 dot-product math and weights.
        self.a8_mx_mode = a8_mx_mode
        self.nrv2 = weight_layout == "nrv2"
        self.weight_layout = weight_layout
        self.weight_layout_trellis256 = weight_layout == "trellis_t256"
        self.trellis_bits = 0 if trellis_bits is None else int(trellis_bits)
        self.trellis_intermediate_hadamard = bool(trellis_intermediate_hadamard)
        self.trellis_ksplit = 1
        self.trellis_scratch_u32 = 0
        self._native_packed_m1 = bool(_native_packed_m1)
        if self._native_packed_m1 and not (
            self.nrv2
            and activation == "relu2"
            and single_token
            and share_input_across_experts
            and not dynamic_down_scale
            and compile_time_phase == 0
            and not w4a16_mode
            and not a8_mx_mode
        ):
            raise ValueError(
                "Experimental packed micro requires shared-input NRV2 A4 M1 ReLU2"
            )
        self._cfg = None
        self.m_const = 0
        self.m1_fc2_onepass = False
        self.m1_fc2_rows_per_cta = _K_PER_CTA * 2
        self.launch_block_dim = _BLOCK_DIM
        self.grid_x = 0

    @property
    def __cache_key__(self):
        return (
            self.sf_vec_size,
            self.activation,
            self.share_input_across_experts,
            self.share_expert_scales,
            self.single_token,
            self.dynamic_down_scale,
            self.compile_time_phase,
            self.w4a16_mode,
            self.w4a16_packed_scales,
            self.a8_mx_mode,
            self.weight_layout,
            self.trellis_bits,
            self.trellis_intermediate_hadamard,
            self.trellis_ksplit,
            self.scale_format,
            self.e8m0_scale_layout,
            self.w13_layout,
            self.has_swiglu_limit,
            self.swiglu_limit,
            self.swiglu_alpha,
            self.swiglu_beta,
            _W4A16_PACKED_E4M3_SCALE_CACHE_VERSION,
            self._cfg,
            self.m_const,
            self.m1_fc2_onepass,
            self.m1_fc2_rows_per_cta,
            self.launch_block_dim,
        ) + (("native_packed_m1_balanced_fc1_v1",) if self._native_packed_m1 else ())

    @cute.jit
    def _fp4_dot4_for_math(
        self,
        u_packed: Uint32,
        x0: Uint32,
        x1: Uint32,
        x2: Uint32,
        x3: Uint32,
    ) -> Float32:
        if cutlass.const_expr(self.compile_time_phase == 2):
            # Fused FC1 stores its internal activation pairs as FP16 bits.
            # The standalone FC2 API intentionally accepts ordinary BF16
            # tensors, so decode the two operands according to their actual
            # formats before accumulating in FP32.
            h0, h1, h2, h3 = fp4_decode_4bytes(u_packed)
            w00, w01 = f16x2_to_f32x2(h0)
            w10, w11 = f16x2_to_f32x2(h1)
            w20, w21 = f16x2_to_f32x2(h2)
            w30, w31 = f16x2_to_f32x2(h3)
            x00, x01 = bfloat2_to_float2_scaled(x0, Float32(1.0))
            x10, x11 = bfloat2_to_float2_scaled(x1, Float32(1.0))
            x20, x21 = bfloat2_to_float2_scaled(x2, Float32(1.0))
            x30, x31 = bfloat2_to_float2_scaled(x3, Float32(1.0))
            return (
                w00 * x00
                + w01 * x01
                + w10 * x10
                + w11 * x11
                + w20 * x20
                + w21 * x21
                + w30 * x30
                + w31 * x31
            )
        if cutlass.const_expr(
            self.nrv2 and self.compile_time_phase == 0 and not self.dynamic_down_scale
        ):
            h0, h1, h2, h3 = fp4_decode_4bytes(u_packed)
            return (
                _f16x2_dot_sum_f32acc_packed(h0, x0)
                + _f16x2_dot_sum_f32acc_packed(h1, x1)
                + _f16x2_dot_sum_f32acc_packed(h2, x2)
                + _f16x2_dot_sum_f32acc_packed(h3, x3)
            )
        return fp4_dot4_sum_f32acc(u_packed, x0, x1, x2, x3)

    @cute.jit
    def _fc2_route(
        self,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        eid_addr: Int32,
        route_expert_limit: Int32,
    ) -> Tuple[Int32, Float32, Int32]:
        """Resolve an FC2 route without addressing absent expert tensors.

        Fused launches compile with the exact resident expert count. The
        FC2-only endpoint compiles against a capacity bucket, so it uses the
        caller's actual tensor extent instead. Route IDs are checked at source
        width before conversion to the 32-bit address arithmetic type.
        """
        raw_expert = Int64(topk_ids[eid_addr])
        expert_limit = Int64(self._cfg.weight_E)
        if cutlass.const_expr(self.compile_time_phase == 2):
            expert_limit = Int64(route_expert_limit)
        expert = Int32(0)
        weight = Float32(0.0)
        route_active = Int32(0)
        if raw_expert >= Int64(0) and raw_expert < expert_limit:
            expert = Int32(raw_expert)
            weight = Float32(topk_weights[eid_addr])
            route_active = Int32(1)
        return expert, weight, route_active

    @cute.jit
    def _scale_byte_to_f32(self, byte: Uint32) -> Float32:
        """Decode one block-scale byte to f32 (E8M0 in MXFP4 mode, else E4M3)."""
        if cutlass.const_expr(self.scale_format_e8m0_k32):
            return cvt_e8m0_to_f32(byte)
        if cutlass.const_expr(self.w4a16_packed_scales):
            return cvt_w4a16_packed_e4m3_scale_to_f32(byte)
        return cvt_e4m3_to_f32_via_f16(byte)

    @cute.jit
    def _load_nrv2_word_scale(
        self, address: Int64, base: Int64, scales: Int64
    ) -> Tuple[Uint32, Uint32]:
        """Return the decoded FP4 word and its signed G128 scale byte."""
        word_index = (address - base) // Int64(4)
        pair = ld_global_nc_u32(base + (word_index // Int64(2)) * Int64(4))
        seed = (pair >> Uint32((word_index & Int64(1)) * Int64(16))) & Uint32(65535)
        scale_address = scales + word_index // Int64(16)
        scale_word = ld_global_nc_u32(scale_address & ~Int64(3))
        scale = (scale_word >> Uint32((scale_address & Int64(3)) * Int64(8))) & Uint32(
            255
        )
        return nrv2_fp4_word(seed, scale), scale

    @cute.jit
    def _load_weight_word(self, address: Int64, base: Int64, scales: Int64) -> Uint32:
        if cutlass.const_expr(self.nrv2):
            word, _ = self._load_nrv2_word_scale(address, base, scales)
            return word
        return ld_global_nc_u32(address)

    @cute.jit
    def _load_nrv2_v4_scale(self, address: Int64, base: Int64, scales: Int64):
        # The ordinary v4 load requires 16-byte alignment. Its four
        # decoded words map to two aligned seed pairs within one G128.
        word_index = (address - base) // Int64(4)
        pair0, pair1 = ld_global_nc_v2_u32(base + (word_index // Int64(2)) * Int64(4))
        scale_address = scales + word_index // Int64(16)
        scale_word = ld_global_nc_u32(scale_address & ~Int64(3))
        scale = (scale_word >> Uint32((scale_address & Int64(3)) * Int64(8))) & Uint32(
            255
        )
        return (
            nrv2_fp4_word(pair0 & Uint32(65535), scale),
            nrv2_fp4_word(pair0 >> Uint32(16), scale),
            nrv2_fp4_word(pair1 & Uint32(65535), scale),
            nrv2_fp4_word(pair1 >> Uint32(16), scale),
            scale,
        )

    @cute.jit
    def _load_weight_v4(self, address: Int64, base: Int64, scales: Int64):
        if cutlass.const_expr(self.nrv2):
            w0, w1, w2, w3, _ = self._load_nrv2_v4_scale(address, base, scales)
            return w0, w1, w2, w3
        return ld_global_nc_v4_u32(address)

    @cute.jit
    def _load_scale_word(
        self, address: Int64, base: Int64, logical_k: Int32, logical_n: Int32
    ) -> Uint32:
        if cutlass.const_expr(self.nrv2):
            offset = address - base
            expert_stride = Int64(logical_n) * Int64(logical_k // Int32(16))
            expert = offset // expert_stride
            within = offset % expert_stride
            slab = within // (Int64(logical_k // Int32(16)) * Int64(128))
            atom = within % (Int64(logical_k // Int32(16)) * Int64(128))
            kgroup = atom // Int64(512) * Int64(4)
            row_fragment = atom % Int64(512)
            row = (
                slab * Int64(128)
                + (row_fragment % Int64(16) // Int64(4)) * Int64(32)
                + row_fragment // Int64(16)
            )
            scale_offset = (expert * Int64(logical_n) + row) * Int64(
                logical_k // Int32(128)
            ) + kgroup // Int64(8)
            scale_address = base + scale_offset
            word = ld_global_nc_u32(scale_address & ~Int64(3))
            byte = (word >> Uint32((scale_address & Int64(3)) * Int64(8))) & Uint32(127)
            return byte * Uint32(0x01010101)
        return ld_global_nc_u32(address)

    @cute.jit
    def _scale_word_to_f32x4(
        self, word: Uint32
    ) -> Tuple[Float32, Float32, Float32, Float32]:
        """Decode 4 packed block-scale bytes to f32x4 (E8M0 in MXFP4 mode)."""
        if cutlass.const_expr(self.scale_format_e8m0_k32):
            return cvt_e8m0x4_to_f32x4(word)
        return cvt_e4m3x4_to_f32x4(word)

    @cute.jit
    def _packed_scale_col(self, n: Int32) -> Int32:
        """Column of size_n row n in the shared _pack_e8m0_k32_scales [K/32, N]
        grid. For N a multiple of 64 the Marlin permute is a per-row column
        permutation (verified): (n & ~63) | ((n&7)<<3) | swap_bits01((n>>3)&7)."""
        hi = (n >> Int32(3)) & Int32(7)
        hi_sw = (
            (hi & Int32(4))
            | ((hi & Int32(1)) << Int32(1))
            | ((hi >> Int32(1)) & Int32(1))
        )
        return (n & ~Int32(63)) | ((n & Int32(7)) << Int32(3)) | hi_sw

    @cute.jit
    def _ld_e8m0_scale(
        self,
        base_addr: Int64,
        ebase: Int64,
        kb32: Int32,
        out_row: Int32,
        n_cols: Int32,
        k32_cols: Int32,
    ) -> Float32:
        """E8M0 scale from either packed [K/32, N] or logical [N, K/32]."""
        if cutlass.const_expr(self.e8m0_scale_layout_logical):
            addr = base_addr + ebase + Int64(out_row) * Int64(k32_cols) + Int64(kb32)
        else:
            col = self._packed_scale_col(out_row)
            addr = base_addr + ebase + Int64(kb32) * Int64(n_cols) + Int64(col)
        word = ld_global_nc_u32(addr & ~Int64(3))
        byte = (word >> Uint32((addr & Int64(3)) * Int64(8))) & Uint32(0xFF)
        return cvt_e8m0_to_f32(byte)

    @cute.jit
    def _packed_e4m3_scale_col(self, n: Int32) -> Int32:
        """Column of row n in _permute_nvfp4_scales' packed E4M3 grid."""
        x = n & Int32(63)
        perm_pos = ((x & Int32(7)) << Int32(3)) + (x >> Int32(3))
        rem = perm_pos & Int32(3)
        rem_swapped = rem
        if rem == Int32(1):
            rem_swapped = Int32(2)
        elif rem == Int32(2):
            rem_swapped = Int32(1)
        return (n & ~Int32(63)) + (perm_pos & ~Int32(3)) + rem_swapped

    @cute.jit
    def _ld_e4m3_packed_scale(
        self,
        base_addr: Int64,
        ebase: Int64,
        kb16: Int32,
        out_row: Int32,
        n_cols: Int32,
    ) -> Float32:
        col = self._packed_e4m3_scale_col(out_row)
        return self._ld_e4m3_packed_scale_col(base_addr, ebase, kb16, col, n_cols)

    @cute.jit
    def _ld_e4m3_packed_scale_col(
        self,
        base_addr: Int64,
        ebase: Int64,
        kb16: Int32,
        col: Int32,
        n_cols: Int32,
    ) -> Float32:
        # ModelOpt's E4M3 scale permutation is tiled in 64 output rows. Direct
        # micro preparation retains the final padded tile so every permuted
        # logical scale remains addressable.
        packed_n_cols = (n_cols + Int32(63)) & ~Int32(63)
        addr = base_addr + ebase + Int64(kb16) * Int64(packed_n_cols) + Int64(col)
        word = ld_global_nc_u32(addr & ~Int64(3))
        byte = (word >> Uint32((addr & Int64(3)) * Int64(8))) & Uint32(0xFF)
        return cvt_w4a16_packed_e4m3_scale_to_f32(byte)

    @cute.jit
    def _native_quantize_g16(
        self,
        source: cute.Tensor,
        start: Int32,
        gs: Float32,
        target: cute.Tensor,
        offset: Int32,
    ):
        values = cute.make_rmem_tensor((16,), Float32)
        peak = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            value = Float32(source[start + Int32(i)])
            values[i] = value
            peak = fmax_f32(peak, fmax_f32(value, -value))
        packed, scale = quantize_block_fp4(values, peak, gs)
        effective = Float32(0.0)
        if gs != Float32(0.0):
            effective = self._scale_byte_to_f32(Uint32(scale)) / gs
        target[offset] = Uint32(packed & Uint64(0xFFFFFFFF))
        target[offset + Int32(1)] = Uint32(packed >> Uint64(32))
        target[offset + Int32(2)] = f32_to_raw_bits(effective)

    @cute.jit
    def _native_dot_g16(
        self, a0: Uint32, a1: Uint32, b0: Uint32, b1: Uint32
    ) -> Float32:
        x0, x1, x2, x3 = fp4_decode_4bytes(a0)
        x4, x5, x6, x7 = fp4_decode_4bytes(a1)
        w0, w1, w2, w3 = fp4_decode_4bytes(b0)
        w4, w5, w6, w7 = fp4_decode_4bytes(b1)
        return (
            _f16x2_dot_sum_f32acc_packed(x0, w0)
            + _f16x2_dot_sum_f32acc_packed(x1, w1)
            + _f16x2_dot_sum_f32acc_packed(x2, w2)
            + _f16x2_dot_sum_f32acc_packed(x3, w3)
            + _f16x2_dot_sum_f32acc_packed(x4, w4)
            + _f16x2_dot_sum_f32acc_packed(x5, w5)
            + _f16x2_dot_sum_f32acc_packed(x6, w6)
            + _f16x2_dot_sum_f32acc_packed(x7, w7)
        )

    @cute.jit
    def _native_weight_g16(self, base: Int64, scales: Int64, logical: Int64):
        # Canonical compact storage: one seed pair per sixteen weights.
        pair = ld_global_nc_u32(base + logical // Int64(16) * Int64(4))
        address = scales + logical // Int64(128)
        word = ld_global_nc_u32(address & ~Int64(3))
        scale = (word >> Uint32((address & Int64(3)) * Int64(8))) & Uint32(255)
        return (
            nrv2_fp4_word(pair & Uint32(65535), scale),
            nrv2_fp4_word(pair >> Uint32(16), scale),
            self._scale_byte_to_f32(scale & Uint32(127)),
        )

    @cute.jit
    def _native_m1_fc2(
        self,
        task: Int32,
        warp: Int32,
        lane: Int32,
        weights: Int64,
        scales: Int64,
        intermediate: cute.Tensor,
        alphas: cute.Tensor,
        ids: cute.Tensor,
        probabilities: cute.Tensor,
        expert_limit: Int32,
        output: cute.Tensor,
    ):
        cfg = self._cfg
        row0 = task * Int32(24) + warp * Int32(2)
        row1 = row0 + Int32(1)
        if warp < Int32(12) and row1 < Int32(cfg.k_dim):
            total0 = Float32(0.0)
            total1 = Float32(0.0)
            slot = Int32(0)
            while slot < Int32(cfg.num_topk):
                expert, probability, active = self._fc2_route(
                    ids, probabilities, Int32(slot), expert_limit
                )
                partial0 = Float32(0.0)
                partial1 = Float32(0.0)
                for step in cutlass.range_constexpr((cfg.n + 511) // 512):
                    group = lane + Int32(step * 32)
                    if group < Int32(cfg.n // 16):
                        offset = slot * Int32(cfg.fc2_n_chunks * 128) + group * Int32(3)
                        a0 = Uint32(intermediate[offset])
                        a1 = Uint32(intermediate[offset + Int32(1)])
                        activation_scale = u32_as_f32(
                            Uint32(intermediate[offset + Int32(2)])
                        )
                        logical0 = (
                            Int64(expert) * Int64(cfg.k_dim) + Int64(row0)
                        ) * Int64(cfg.n) + Int64(group * Int32(16))
                        logical1 = logical0 + Int64(cfg.n)
                        w00, w01, scale0 = self._native_weight_g16(
                            weights, scales, logical0
                        )
                        w10, w11, scale1 = self._native_weight_g16(
                            weights, scales, logical1
                        )
                        if active > Int32(0):
                            partial0 += (
                                self._native_dot_g16(a0, a1, w00, w01)
                                * activation_scale
                                * scale0
                            )
                            partial1 += (
                                self._native_dot_g16(a0, a1, w10, w11)
                                * activation_scale
                                * scale1
                            )
                sum0 = cute.arch.warp_reduction_sum(partial0)
                sum1 = cute.arch.warp_reduction_sum(partial1)
                if lane == Int32(0):
                    factor = alphas[expert] * probability
                    rounded = pack_f32x2_to_bfloat2(sum0 * factor, sum1 * factor)
                    route0, route1 = bfloat2_to_float2_scaled(rounded, Float32(1.0))
                    total0 += route0
                    total1 += route1
                slot += Int32(1)
            if lane == Int32(0):
                output[row0] = BFloat16(total0)
                output[row1] = BFloat16(total1)

    @cute.jit
    def _block_dot_hfma2_for_math(
        self,
        u_a: Uint32,
        u_b: Uint32,
        smem_xh: cute.Tensor,
        xh_base: Int32,
    ) -> Float32:
        if cutlass.const_expr(self._native_packed_m1):
            a0 = Uint32(smem_xh[xh_base])
            a1 = Uint32(smem_xh[xh_base + Int32(1)])
            scale = u32_as_f32(Uint32(smem_xh[xh_base + Int32(2)]))
            return self._native_dot_g16(a0, a1, u_a, u_b) * scale
        if cutlass.const_expr(
            self.nrv2 and self.compile_time_phase == 0 and not self.dynamic_down_scale
        ):
            h0, h1, h2, h3 = fp4_decode_4bytes(u_a)
            h4, h5, h6, h7 = fp4_decode_4bytes(u_b)
            return (
                _f16x2_dot_sum_f32acc_packed(h0, Uint32(smem_xh[xh_base + Int32(0)]))
                + _f16x2_dot_sum_f32acc_packed(h1, Uint32(smem_xh[xh_base + Int32(1)]))
                + _f16x2_dot_sum_f32acc_packed(h2, Uint32(smem_xh[xh_base + Int32(2)]))
                + _f16x2_dot_sum_f32acc_packed(h3, Uint32(smem_xh[xh_base + Int32(3)]))
                + _f16x2_dot_sum_f32acc_packed(h4, Uint32(smem_xh[xh_base + Int32(4)]))
                + _f16x2_dot_sum_f32acc_packed(h5, Uint32(smem_xh[xh_base + Int32(5)]))
                + _f16x2_dot_sum_f32acc_packed(h6, Uint32(smem_xh[xh_base + Int32(6)]))
                + _f16x2_dot_sum_f32acc_packed(h7, Uint32(smem_xh[xh_base + Int32(7)]))
            )
        return _block_dot_hfma2_f32acc(u_a, u_b, smem_xh, xh_base)

    @cute.jit
    def _block_dot_hfma2_pair_for_math(
        self,
        up_a: Uint32,
        up_b: Uint32,
        gate_a: Uint32,
        gate_b: Uint32,
        smem_xh: cute.Tensor,
        xh_base: Int32,
    ) -> Tuple[Float32, Float32]:
        return _block_dot_hfma2_pair_f32acc(
            up_a, up_b, gate_a, gate_b, smem_xh, xh_base
        )

    @cute.jit
    def _block_dot_hfma2_pair_regs_for_math(
        self,
        up_a: Uint32,
        up_b: Uint32,
        gate_a: Uint32,
        gate_b: Uint32,
        xh0: Uint32,
        xh1: Uint32,
        xh2: Uint32,
        xh3: Uint32,
        xh4: Uint32,
        xh5: Uint32,
        xh6: Uint32,
        xh7: Uint32,
    ) -> Tuple[Float32, Float32]:
        """Paired up/gate fp4_dot8 over pre-loaded activation registers."""
        up = fp4_dot8_sum_f32acc(up_a, up_b, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7)
        gate = fp4_dot8_sum_f32acc(
            gate_a, gate_b, xh0, xh1, xh2, xh3, xh4, xh5, xh6, xh7
        )
        return up, gate

    @cute.jit
    def _block_dot4_for_math(
        self,
        u_val: Uint32,
        smem_xh: cute.Tensor,
        xh_base: Int32,
    ) -> Float32:
        return _block_dot4_f32acc(u_val, smem_xh, xh_base)

    @cute.jit
    def _block_dot4_pair_for_math(
        self,
        up_val: Uint32,
        gate_val: Uint32,
        smem_xh: cute.Tensor,
        xh_base: Int32,
    ) -> Tuple[Float32, Float32]:
        return _block_dot4_pair_f32acc(up_val, gate_val, smem_xh, xh_base)

    @classmethod
    def is_supported(
        cls,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
    ) -> bool:
        # Micro keeps the m tokens' activations resident; 8 is the register
        # budget ceiling. The FC1 task decode and FC2 are generic in m, so any
        # 1<=m<=8 is correct (not just powers of two).
        if not (1 <= m <= 8):
            return False
        if k <= 0 or k % _BLOCK_SIZE != 0 or k % 128 != 0:
            return False
        if _direct_k_segments_for_k(k) > _MAX_DIRECT_K_SEGMENTS:
            return False
        if n <= 0 or n % _BLOCK_SIZE != 0:
            return False
        fc1_chunks = _fc1_chunks_for_m(m, n)
        if n % fc1_chunks != 0:
            return False
        i_chunk = n // fc1_chunks
        if i_chunk % _BLOCK_SIZE != 0:
            return False
        k_segments = _direct_k_segments_for_k(k)
        return (
            _direct_k_segments_supported(k_segments)
            and 0 < num_topk <= 32
            and weight_E > 0
        )

    @classmethod
    def is_supported_mxfp6(
        cls,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
    ) -> bool:
        """MX-FP6 (w6a8_mx) decode micro path support.

        Opt-in via ``B12X_ENABLE_FP6_MICRO`` (default off) so the
        validated dynamic FP6 fused path stays the only FP6 backend until the
        micro kernel is wired into dispatch and numerically proven. When
        enabled, returns the format-fundamental shape predicate.
        """
        if not _fp6_micro_enabled():
            return False
        return _mxfp6_micro_shapes_ok(m, k, n, num_topk, weight_E)

    def configure(
        self,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
        *,
        max_active_ctas: int | None = None,
        device: torch.device | None = None,
    ):
        if self._native_packed_m1:
            # Deferred import: fused_moe imports this module.
            from b12x.moe.fused_moe._tuning import _nrv2_m1_packed_geometry

            if not _nrv2_m1_packed_geometry(m, k, num_topk, weight_E, n):
                raise ValueError(
                    "Experimental packed micro requires a known M1 geometry"
                )
        if self.nrv2 and (int(k) % 128 or int(n) % 128):
            # _load_scale_word maps a swizzled ModelOpt scale offset back to the
            # compact G128 scale with unpadded strides: exact only for whole
            # 128-row slabs and whole K128 groups.
            raise ValueError("NRV2 micro needs K and N divisible by 128")
        cfg = _make_shape_config(
            m=m, k=k, n=n, num_topk=num_topk, weight_E=weight_E, is_gated=self.is_gated
        )
        num_fc1_chunks = _fc1_chunks_for_m(m, n)
        if self.w4a16_mode and m == 1 and n <= 2048:
            # The 4-output-rows/warp retile only helps the k_segments==8 aligned
            # gated path (its activation reg-hoist + dual-dot assume 4 rows).
            # K=6144 retains twelve K16 segments per lane; use one output row
            # per warp to keep that working set bounded.
            rows_per_warp_div = 2
            if cfg.k_segments_aligned and cfg.k_segments == 8 and self.is_gated:
                rows_per_warp_div = 4
            elif cfg.k_segments_aligned and cfg.k_segments == 12 and self.is_gated:
                rows_per_warp_div = 1
            num_fc1_chunks = min(
                num_fc1_chunks,
                max(1, n // (rows_per_warp_div * _BLOCK_SIZE)),
            )
            # The retile cap is a floor division, so it can choose a chunk
            # count that no longer partitions a merely 16-aligned native
            # ModelOpt intermediate (for example, n=144 caps 9 chunks at 4,
            # yielding a truncated 36-value chunk). Walk down to the largest
            # valid divisor so every FC1 chunk covers whole 16-value blocks.
            # Aligned production shapes retain their existing geometry.
            while num_fc1_chunks > 1 and (
                n % num_fc1_chunks != 0 or (n // num_fc1_chunks) % _BLOCK_SIZE != 0
            ):
                num_fc1_chunks -= 1
        if self.w4a16_mode and m > 1:
            # Keep W4A16 multi-token FC1 chunks narrow enough to stay within
            # the 512-thread launch register limit. The chunk count must still
            # divide n into whole 16-value blocks: floor(n/32) silently made
            # i_chunk non-integral at shapes such as n=144 (four 36-value
            # chunks), so FC1 wrote only 128 of 144 logical values.
            rows_per_chunk = _BLOCK_SIZE * 2
            if (
                not self.w4a16_packed_scales
                and not self.scale_format_e8m0_k32
                and self.is_gated
                and cfg.k_segments_aligned
                and cfg.k_segments == 12
            ):
                rows_per_chunk = _BLOCK_SIZE
            num_fc1_chunks = max(
                num_fc1_chunks,
                (n + rows_per_chunk - 1) // rows_per_chunk,
            )
            while n % num_fc1_chunks != 0 or (n // num_fc1_chunks) % _BLOCK_SIZE != 0:
                num_fc1_chunks += 1
        if self.weight_layout_trellis256:
            # One FC1 chunk = one 128-wide intermediate window: the H128
            # activation boundary needs the whole block in smem_int, and the
            # warp map covers eight N16 tiles by two K halves per chunk.
            trellis_chunks = max(1, n // 128)
            if n % 128:
                raise ValueError(
                    "trellis_t256 micro weights require intermediate % 128 == 0"
                )
            num_fc1_chunks = trellis_chunks
        elif self.a8_mx_mode:
            # Per-32 self-ranging blocks: chunks must hold whole 32-blocks
            # (the default policy picks i_chunk=16 at m<=2).
            # The standalone FC1 phase only writes the contiguous FP32
            # intermediate; it never forms the FC2 per-32 activation scale.
            # It can therefore use the native 16-row tile, which doubles the
            # decode work grid without changing quantization semantics.
            a8_chunk_rows = 16 if self.compile_time_phase == 1 else 32
            a8_chunks = max(1, min(num_fc1_chunks, n // a8_chunk_rows))
            while a8_chunks > 1 and (
                n % a8_chunks != 0 or (n // a8_chunks) % a8_chunk_rows != 0
            ):
                a8_chunks -= 1
            num_fc1_chunks = a8_chunks
        if self._native_packed_m1:
            num_fc1_chunks = (
                n // {1536: 96, 2048: 128, 2304: 64, 2560: 160, 2688: 96}[n]
            )
        cfg = _remake_shape_config_fc1(cfg, num_fc1_chunks)

        fc1_tasks = m * cfg.num_topk * cfg.fc1_chunks
        w4a16_rowpair_fc2 = bool(self.w4a16_mode and m > 1 and cfg.fc2_n_chunks == 1)
        m1_half_cta_fc2 = bool(self.compile_time_phase == 2 and m == 1)
        m1_fc2_rows = _K_PER_CTA if m1_half_cta_fc2 else _K_PER_CTA * 2
        if self._native_packed_m1:
            m1_fc2_rows = 24
        if self.weight_layout_trellis256:
            fc2_tasks = (m * cfg.k_dim) // 16
        elif m == 1:
            fc2_tasks = (
                (cfg.k_dim + m1_fc2_rows - 1) // m1_fc2_rows
                if self._native_packed_m1
                else cfg.k_dim // m1_fc2_rows
            )
        elif w4a16_rowpair_fc2:
            fc2_tasks = (m * cfg.k_dim) // (_K_PER_CTA * 2)
        else:
            fc2_tasks = (m * cfg.k_dim) // (_K_PER_CTA * 4)
        if max_active_ctas is None:
            max_active_ctas = min(get_num_sm(device), get_max_active_clusters(1))
        self.trellis_ksplit = 1
        self.trellis_scratch_u32 = 0
        if self.weight_layout_trellis256 and self.compile_time_phase != 2:
            # The serial per-warp decode chain over the K16 range dominates
            # FC1 at decode sizes while most of the grid idles. Split each
            # (route, chunk) task's K16 range across several CTAs; partial
            # raw gate/up sums merge through a float scratch region placed
            # behind the intermediate buffer (one 2*i_chunk block plus one
            # arrival counter per base task), and the last-arriving CTA
            # applies alpha and runs the activation boundary.
            self.trellis_ksplit = max(
                1, min(8, int(max_active_ctas) // max(1, fc1_tasks))
            )
            if self.trellis_ksplit > 1:
                self.trellis_scratch_u32 = fc1_tasks * (2 * cfg.i_chunk + 1)
            fc1_tasks = fc1_tasks * self.trellis_ksplit
        if self.compile_time_phase == 1:
            # A standalone FC1 phase has no cooperative-grid requirement.
            grid_x = max(1, fc1_tasks)
        elif self.compile_time_phase == 2:
            # Likewise FC2 can expose every output-row task directly once
            # FC1 has completed in a prior launch.
            grid_x = max(1, fc2_tasks)
        elif m in (1, 2):
            grid_x = max(1, min(int(max_active_ctas), max(fc1_tasks, fc2_tasks)))
        elif num_fc1_chunks < 16:
            grid_x = max(1, min(int(max_active_ctas), fc2_tasks))
        else:
            grid_x = max(1, min(int(max_active_ctas), fc1_tasks, fc2_tasks))
        m1_fc2_onepass = bool(m == 1 and grid_x >= fc2_tasks)

        if self.a8_mx_mode and self.compile_time_phase != 1 and cfg.i_chunk % 32 != 0:
            # The per-32 block scale reads the partner 16-block; the FC2
            # intermediate chunk must hold whole 32-blocks.
            raise ValueError("a8_mx micro mode requires i_chunk % 32 == 0")
        self._cfg = cfg
        self.m_const = m if m in (1, 9) else 0
        self.m1_fc2_onepass = m1_fc2_onepass
        self.m1_fc2_rows_per_cta = m1_fc2_rows
        self.launch_block_dim = _K_PER_CTA * 16 if m1_half_cta_fc2 else _BLOCK_DIM
        self.grid_x = grid_x
        # Required inter_fp32 element count: the per-token intermediate plus
        # the trellis K-split scratch tail. Callers must zero-initialize; the
        # kernel restores the tail to zero after each use.
        self.inter_alloc_u32 = m * cfg.inter_u32 + self.trellis_scratch_u32

    @cute.jit
    def _resident_grid_barrier(
        self,
        barrier_count: cute.Tensor,
        barrier_epoch: cute.Tensor,
        grid_x: Int32,
        is_cta_leader: Int32,
    ):
        cute.arch.sync_threads()
        threadfence()
        if is_cta_leader > Int32(0):
            barrier_count_addr = get_ptr_as_int64(barrier_count, Int32(0))
            barrier_epoch_addr = get_ptr_as_int64(barrier_epoch, Int32(0))
            old_epoch = ld_global_acquire_i32(barrier_epoch_addr)
            arrived = atomic_add_global_i32(barrier_count_addr, Int32(1))
            if arrived == grid_x - Int32(1):
                st_global_i32(barrier_count_addr, Int32(0))
                st_global_release_i32(barrier_epoch_addr, old_epoch + Int32(1))
            else:
                spin_wait_global_eq_i32(barrier_epoch_addr, old_epoch)
        cute.arch.sync_threads()

    @cute.jit
    def _resolve_route_expert(self, route_eid: Int64) -> Tuple[Int32, Int32]:
        """Return an in-range expert id and an integer active-route predicate."""

        cfg = self._cfg
        eid = Int32(0)
        route_active = Int32(0)
        if route_eid >= Int64(0) and route_eid < Int64(cfg.weight_E):
            eid = Int32(route_eid)
            route_active = Int32(1)
        return eid, route_active

    @cute.jit
    def _m1_fc2_rowpair_narrow(
        self,
        fc2_task: Int32,
        warp_id: Int32,
        lane: Int32,
        w2_base_addr: Int64,
        w2s_base_addr: Int64,
        intermediate: cute.Tensor,
        w2_alphas: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        route_expert_limit: Int32,
        scatter_output: cute.Tensor,
    ):
        cfg = self._cfg
        k_chunk_off = fc2_task * Int32(self.m1_fc2_rows_per_cta)
        k_row0 = k_chunk_off + warp_id * Int32(2)
        k_row1 = k_row0 + Int32(1)

        lane_byte_off = Int64(lane) * Int64(4)
        sf_cols = Int32(cfg.w2_sf_cols)
        num_cb = sf_cols >> Int32(2)
        lane_cb = lane >> Int32(3)
        w_valid = Int32(1) if lane_cb < num_cb else Int32(0)
        if cutlass.const_expr(cfg.n % 64 != 0):
            # Source-native rows contain exactly n/8 packed u32 values.
            # w2_sf_cols is padded to four scale columns, so its control-block
            # count overstates the physical W2/packed-scale extent when n is a
            # multiple of 16 but not 64 (for example, n=144).
            w_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
        lane_mode_c = (lane >> Int32(1)) & Int32(3)
        bsf_byte_shift = lane_mode_c * Int32(8)
        out_acc0 = Float32(0.0)
        out_acc1 = Float32(0.0)
        k_col0 = Int32(0)
        k_col1 = Int32(0)
        if cutlass.const_expr(self.w4a16_packed_scales):
            k_col0 = self._packed_e4m3_scale_col(k_row0)
            k_col1 = self._packed_e4m3_scale_col(k_row1)

        for kk in cutlass.range_constexpr(cfg.num_topk):
            eid_addr = Int32(kk)
            eid, router_w, route_active = self._fc2_route(
                topk_ids, topk_weights, eid_addr, route_expert_limit
            )
            if cutlass.const_expr(
                self.w4a16_mode
                and (not self.is_gated)
                and cfg.k_dim == 2688
                and cfg.n == 1856
            ):
                scale_lane = router_w
            else:
                alpha_fc2 = w2_alphas[eid]
                scale_lane = alpha_fc2 * router_w

            ebase_w = Int64(eid) * Int64(cfg.k_dim * cfg.n_half)
            ebase_sf = Int64(eid) * Int64(cfg.w2_sf_rows * cfg.w2_sf_cols)
            ebase_sf_packed_e4m3 = Int64(eid) * Int64((cfg.n // 16) * cfg.k_dim)

            row_rb0 = k_row0 >> Int32(7)
            row_mode_a0 = (k_row0 >> Int32(5)) & Int32(3)
            row_mode_32_0 = k_row0 & Int32(31)
            row_rb1 = k_row1 >> Int32(7)
            row_mode_a1 = (k_row1 >> Int32(5)) & Int32(3)
            row_mode_32_1 = k_row1 & Int32(31)

            kk_off = Int32(kk) * Int32(128)
            if cutlass.const_expr(cfg.n < 256):
                # The 128-u32 swizzle block pads narrow intermediates to 256
                # logical values. FC1 writes only n/8 lanes in each 32-lane
                # plane. Mask the remaining lanes before the dot: their
                # weights are zero, but stale NaN scratch would make 0*NaN
                # contaminate the warp reduction.
                inter_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
                xh0 = (
                    Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh1 = (
                    Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh2 = (
                    Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh3 = (
                    Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
            else:
                xh0 = Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                xh1 = Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                xh2 = Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                xh3 = Uint32(intermediate[kk_off + Int32(3 * 32) + lane])

            u_packed0 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row0) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            if cutlass.const_expr(self.scale_format_e8m0_k32):
                ebase_w2p = Int64(eid) * Int64((cfg.n // 32) * cfg.k_dim)
                kb32_i = lane >> Int32(2)
                bsf_f0 = (
                    self._ld_e8m0_scale(
                        w2s_base_addr,
                        ebase_w2p,
                        kb32_i,
                        k_row0,
                        Int32(cfg.k_dim),
                        Int32(cfg.n // 32),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            elif cutlass.const_expr(self.w4a16_packed_scales):
                kb16_i = lane >> Int32(1)
                bsf_f0 = (
                    self._ld_e4m3_packed_scale_col(
                        w2s_base_addr,
                        ebase_sf_packed_e4m3,
                        kb16_i,
                        k_col0,
                        Int32(cfg.k_dim),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            else:
                bsf_off0 = (
                    Int64(row_rb0) * Int64(sf_cols * 128)
                    + Int64(lane_cb) * Int64(512)
                    + Int64(row_mode_32_0) * Int64(16)
                    + Int64(row_mode_a0) * Int64(4)
                )
                sf_word0 = (
                    self._load_scale_word(
                        w2s_base_addr + ebase_sf + bsf_off0,
                        w2s_base_addr,
                        cfg.n,
                        cfg.k_dim,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                bsf_byte0 = (sf_word0 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                bsf_f0 = (
                    self._scale_byte_to_f32(bsf_byte0)
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            if route_active > Int32(0):
                out_acc0 = (
                    out_acc0
                    + bsf_f0
                    * self._fp4_dot4_for_math(u_packed0, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

            u_packed1 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row1) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            if cutlass.const_expr(self.scale_format_e8m0_k32):
                bsf_f1 = (
                    self._ld_e8m0_scale(
                        w2s_base_addr,
                        ebase_w2p,
                        kb32_i,
                        k_row1,
                        Int32(cfg.k_dim),
                        Int32(cfg.n // 32),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            elif cutlass.const_expr(self.w4a16_packed_scales):
                kb16_i = lane >> Int32(1)
                bsf_f1 = (
                    self._ld_e4m3_packed_scale_col(
                        w2s_base_addr,
                        ebase_sf_packed_e4m3,
                        kb16_i,
                        k_col1,
                        Int32(cfg.k_dim),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            else:
                bsf_off1 = (
                    Int64(row_rb1) * Int64(sf_cols * 128)
                    + Int64(lane_cb) * Int64(512)
                    + Int64(row_mode_32_1) * Int64(16)
                    + Int64(row_mode_a1) * Int64(4)
                )
                sf_word1 = (
                    self._load_scale_word(
                        w2s_base_addr + ebase_sf + bsf_off1,
                        w2s_base_addr,
                        cfg.n,
                        cfg.k_dim,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                bsf_byte1 = (sf_word1 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                bsf_f1 = (
                    self._scale_byte_to_f32(bsf_byte1)
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            if route_active > Int32(0):
                out_acc1 = (
                    out_acc1
                    + bsf_f1
                    * self._fp4_dot4_for_math(u_packed1, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

        sum_warp0 = cute.arch.warp_reduction_sum(out_acc0)
        sum_warp1 = cute.arch.warp_reduction_sum(out_acc1)
        if lane == Int32(0):
            scatter_output[k_row0] = BFloat16(sum_warp0)
            scatter_output[k_row1] = BFloat16(sum_warp1)

    @cute.jit
    def _m1_fc2_rowpair_wide(
        self,
        fc2_task: Int32,
        warp_id: Int32,
        lane: Int32,
        w2_base_addr: Int64,
        w2s_base_addr: Int64,
        intermediate: cute.Tensor,
        w2_alphas: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        route_expert_limit: Int32,
        scatter_output: cute.Tensor,
    ):
        cfg = self._cfg
        k_chunk_off = fc2_task * Int32(self.m1_fc2_rows_per_cta)
        k_row0 = k_chunk_off + warp_id * Int32(2)
        k_row1 = k_row0 + Int32(1)

        lane_byte_off = Int64(lane) * Int64(4)
        n_u32_per_expert = Int32(cfg.fc2_n_chunks * 128)
        sf_cols = Int32(cfg.w2_sf_cols)
        num_cb = sf_cols >> Int32(2)
        lane_cb = lane >> Int32(3)
        w_valid = Int32(1) if lane_cb < num_cb else Int32(0)
        lane_mode_c = (lane >> Int32(1)) & Int32(3)
        bsf_byte_shift = lane_mode_c * Int32(8)
        out_acc0 = Float32(0.0)
        out_acc1 = Float32(0.0)
        k_col0 = Int32(0)
        k_col1 = Int32(0)
        if cutlass.const_expr(self.w4a16_packed_scales):
            k_col0 = self._packed_e4m3_scale_col(k_row0)
            k_col1 = self._packed_e4m3_scale_col(k_row1)

        for kk in cutlass.range_constexpr(cfg.num_topk):
            eid_addr = Int32(kk)
            eid, router_w, route_active = self._fc2_route(
                topk_ids, topk_weights, eid_addr, route_expert_limit
            )
            if cutlass.const_expr(
                self.w4a16_mode
                and (not self.is_gated)
                and cfg.k_dim == 2688
                and cfg.n == 1856
            ):
                scale_lane = router_w
            else:
                alpha_fc2 = w2_alphas[eid]
                scale_lane = alpha_fc2 * router_w

            ebase_w = Int64(eid) * Int64(cfg.k_dim * cfg.n_half)
            ebase_sf = Int64(eid) * Int64(cfg.w2_sf_rows * cfg.w2_sf_cols)
            ebase_sf_packed_e4m3 = Int64(eid) * Int64((cfg.n // 16) * cfg.k_dim)

            row_rb0 = k_row0 >> Int32(7)
            row_mode_a0 = (k_row0 >> Int32(5)) & Int32(3)
            row_mode_32_0 = k_row0 & Int32(31)
            row_rb1 = k_row1 >> Int32(7)
            row_mode_a1 = (k_row1 >> Int32(5)) & Int32(3)
            row_mode_32_1 = k_row1 & Int32(31)

            for nc in cutlass.range_constexpr(cfg.fc2_n_chunks):
                chunk_base = Int32(nc) * Int32(128)
                kk_off = Int32(kk) * n_u32_per_expert + chunk_base
                cb_idx = Int32(nc) * Int32(4) + lane_cb
                w_valid = Int32(1) if cb_idx < num_cb else Int32(0)
                if cutlass.const_expr(cfg.n % 64 != 0):
                    packed_u32 = Int32(nc * 32) + lane
                    w_valid = Int32(1) if packed_u32 < Int32(cfg.n // 8) else Int32(0)
                # If the last 256-value chunk overhangs logical n, lanes past
                # the exact native row read an unwritten intermediate tail.
                # The padded scale grid can look full at widths such as n=496,
                # so its control-block count is not a valid activation bound.
                # The weight is zero there, but 0 * NaN still poisons the sum.
                if cutlass.const_expr(cfg.n % 256 != 0):
                    xh0 = (
                        Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    xh1 = (
                        Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    xh2 = (
                        Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    xh3 = (
                        Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                else:
                    xh0 = Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                    xh1 = Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                    xh2 = Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                    xh3 = Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                u_packed0, nrv2_scale0 = Uint32(0), Uint32(0)
                if w_valid > Int32(0):
                    weight_address0 = (
                        w2_base_addr
                        + ebase_w
                        + Int64(k_row0) * Int64(cfg.n_half)
                        + Int64(chunk_base)
                        + lane_byte_off
                    )
                    if cutlass.const_expr(self.nrv2):
                        u_packed0, nrv2_scale0 = self._load_nrv2_word_scale(
                            weight_address0, w2_base_addr, w2s_base_addr
                        )
                    else:
                        u_packed0 = self._load_weight_word(
                            weight_address0, w2_base_addr, w2s_base_addr
                        )
                if cutlass.const_expr(self.nrv2):
                    # The decoder already loaded this scale for sign folding.
                    bsf_f0 = self._scale_byte_to_f32(nrv2_scale0 & Uint32(127))
                elif cutlass.const_expr(self.scale_format_e8m0_k32):
                    ebase_w2p = Int64(eid) * Int64((cfg.n // 32) * cfg.k_dim)
                    kb32_i = (chunk_base + lane * Int32(4)) >> Int32(4)
                    bsf_f0 = (
                        self._ld_e8m0_scale(
                            w2s_base_addr,
                            ebase_w2p,
                            kb32_i,
                            k_row0,
                            Int32(cfg.k_dim),
                            Int32(cfg.n // 32),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                elif cutlass.const_expr(self.w4a16_packed_scales):
                    kb16_i = (chunk_base + lane * Int32(4)) >> Int32(3)
                    bsf_f0 = (
                        self._ld_e4m3_packed_scale_col(
                            w2s_base_addr,
                            ebase_sf_packed_e4m3,
                            kb16_i,
                            k_col0,
                            Int32(cfg.k_dim),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                else:
                    bsf_off0 = (
                        Int64(row_rb0) * Int64(sf_cols * 128)
                        + Int64(cb_idx) * Int64(512)
                        + Int64(row_mode_32_0) * Int64(16)
                        + Int64(row_mode_a0) * Int64(4)
                    )
                    sf_word0 = (
                        self._load_scale_word(
                            w2s_base_addr + ebase_sf + bsf_off0,
                            w2s_base_addr,
                            cfg.n,
                            cfg.k_dim,
                        )
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    bsf_byte0 = (sf_word0 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                    bsf_f0 = (
                        self._scale_byte_to_f32(bsf_byte0)
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                u_packed1, nrv2_scale1 = Uint32(0), Uint32(0)
                if w_valid > Int32(0):
                    weight_address1 = (
                        w2_base_addr
                        + ebase_w
                        + Int64(k_row1) * Int64(cfg.n_half)
                        + Int64(chunk_base)
                        + lane_byte_off
                    )
                    if cutlass.const_expr(self.nrv2):
                        u_packed1, nrv2_scale1 = self._load_nrv2_word_scale(
                            weight_address1, w2_base_addr, w2s_base_addr
                        )
                    else:
                        u_packed1 = self._load_weight_word(
                            weight_address1, w2_base_addr, w2s_base_addr
                        )
                if cutlass.const_expr(self.nrv2):
                    bsf_f1 = self._scale_byte_to_f32(nrv2_scale1 & Uint32(127))
                elif cutlass.const_expr(self.scale_format_e8m0_k32):
                    bsf_f1 = (
                        self._ld_e8m0_scale(
                            w2s_base_addr,
                            ebase_w2p,
                            kb32_i,
                            k_row1,
                            Int32(cfg.k_dim),
                            Int32(cfg.n // 32),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                elif cutlass.const_expr(self.w4a16_packed_scales):
                    kb16_i = (chunk_base + lane * Int32(4)) >> Int32(3)
                    bsf_f1 = (
                        self._ld_e4m3_packed_scale_col(
                            w2s_base_addr,
                            ebase_sf_packed_e4m3,
                            kb16_i,
                            k_col1,
                            Int32(cfg.k_dim),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                else:
                    bsf_off1 = (
                        Int64(row_rb1) * Int64(sf_cols * 128)
                        + Int64(cb_idx) * Int64(512)
                        + Int64(row_mode_32_1) * Int64(16)
                        + Int64(row_mode_a1) * Int64(4)
                    )
                    sf_word1 = (
                        self._load_scale_word(
                            w2s_base_addr + ebase_sf + bsf_off1,
                            w2s_base_addr,
                            cfg.n,
                            cfg.k_dim,
                        )
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    bsf_byte1 = (sf_word1 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                    bsf_f1 = (
                        self._scale_byte_to_f32(bsf_byte1)
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                # Issue both independent row loads before consuming either
                # value. This preserves each row's accumulation order while
                # exposing sibling-row memory-level parallelism.
                if route_active > Int32(0):
                    out_acc0 = (
                        out_acc0
                        + bsf_f0
                        * self._fp4_dot4_for_math(u_packed0, xh0, xh1, xh2, xh3)
                        * scale_lane
                    )
                if route_active > Int32(0):
                    out_acc1 = (
                        out_acc1
                        + bsf_f1
                        * self._fp4_dot4_for_math(u_packed1, xh0, xh1, xh2, xh3)
                        * scale_lane
                    )

        sum_warp0 = cute.arch.warp_reduction_sum(out_acc0)
        sum_warp1 = cute.arch.warp_reduction_sum(out_acc1)
        if lane == Int32(0):
            scatter_output[k_row0] = BFloat16(sum_warp0)
            scatter_output[k_row1] = BFloat16(sum_warp1)

    @cute.jit
    def _m2_fc2_rowquad_narrow(
        self,
        fc2_task: Int32,
        warp_id: Int32,
        lane: Int32,
        w2_base_addr: Int64,
        w2s_base_addr: Int64,
        intermediate: cute.Tensor,
        w2_alphas: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        route_expert_limit: Int32,
        scatter_output: cute.Tensor,
    ):
        cfg = self._cfg
        rows_per_cta = Int32(_K_PER_CTA * 4)
        linear_row_base = fc2_task * rows_per_cta
        t = linear_row_base // Int32(cfg.k_dim)
        k_chunk_off = linear_row_base - t * Int32(cfg.k_dim)
        k_row0 = k_chunk_off + warp_id * Int32(4)
        k_row1 = k_row0 + Int32(1)
        k_row2 = k_row0 + Int32(2)
        k_row3 = k_row0 + Int32(3)

        lane_byte_off = Int64(lane) * Int64(4)
        token_inter_base = t * Int32(cfg.inter_u32)
        sf_cols = Int32(cfg.w2_sf_cols)
        num_cb = sf_cols >> Int32(2)
        lane_cb = lane >> Int32(3)
        w_valid = Int32(1) if lane_cb < num_cb else Int32(0)
        if cutlass.const_expr(cfg.n % 64 != 0):
            w_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
        lane_mode_c = (lane >> Int32(1)) & Int32(3)
        bsf_byte_shift = lane_mode_c * Int32(8)
        out_acc0 = Float32(0.0)
        out_acc1 = Float32(0.0)
        out_acc2 = Float32(0.0)
        out_acc3 = Float32(0.0)

        row_rb0 = k_row0 >> Int32(7)
        row_mode_a0 = (k_row0 >> Int32(5)) & Int32(3)
        row_mode_32_0 = k_row0 & Int32(31)
        row_rb1 = k_row1 >> Int32(7)
        row_mode_a1 = (k_row1 >> Int32(5)) & Int32(3)
        row_mode_32_1 = k_row1 & Int32(31)
        row_rb2 = k_row2 >> Int32(7)
        row_mode_a2 = (k_row2 >> Int32(5)) & Int32(3)
        row_mode_32_2 = k_row2 & Int32(31)
        row_rb3 = k_row3 >> Int32(7)
        row_mode_a3 = (k_row3 >> Int32(5)) & Int32(3)
        row_mode_32_3 = k_row3 & Int32(31)

        for kk in cutlass.range_constexpr(cfg.num_topk):
            eid_addr = t * Int32(cfg.num_topk) + Int32(kk)
            eid, router_w, route_active = self._fc2_route(
                topk_ids, topk_weights, eid_addr, route_expert_limit
            )
            if cutlass.const_expr(
                self.w4a16_mode
                and (not self.is_gated)
                and cfg.k_dim == 2688
                and cfg.n == 1856
            ):
                scale_lane = router_w
            else:
                alpha_fc2 = w2_alphas[eid]
                scale_lane = alpha_fc2 * router_w

            ebase_w = Int64(eid) * Int64(cfg.k_dim * cfg.n_half)
            ebase_sf = Int64(eid) * Int64(cfg.w2_sf_rows * cfg.w2_sf_cols)

            kk_off = token_inter_base + Int32(kk) * Int32(128)
            if cutlass.const_expr(self.compile_time_phase == 2):
                # The public FC2-only entry receives ordinary contiguous BF16
                # rows.  The fused body instead consumes FC1's internal
                # pair-swizzled layout, where the four adjacent BF16 pairs are
                # split across four 32-word bands.
                inter_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
                xh0 = (
                    Uint32(intermediate[kk_off + lane * Int32(4) + Int32(0)])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh1 = (
                    Uint32(intermediate[kk_off + lane * Int32(4) + Int32(1)])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh2 = (
                    Uint32(intermediate[kk_off + lane * Int32(4) + Int32(2)])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh3 = (
                    Uint32(intermediate[kk_off + lane * Int32(4) + Int32(3)])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
            elif cutlass.const_expr(cfg.n < 256):
                # FC1 writes only n/8 lanes in each padded 32-lane plane.
                # Mask the rest before the dot so stale NaN scratch cannot
                # contaminate a zero-weight lane through 0*NaN.
                inter_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
                xh0 = (
                    Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh1 = (
                    Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh2 = (
                    Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh3 = (
                    Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
            else:
                xh0 = Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                xh1 = Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                xh2 = Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                xh3 = Uint32(intermediate[kk_off + Int32(3 * 32) + lane])

            u_packed0 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row0) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_off0 = (
                Int64(row_rb0) * Int64(sf_cols * 128)
                + Int64(lane_cb) * Int64(512)
                + Int64(row_mode_32_0) * Int64(16)
                + Int64(row_mode_a0) * Int64(4)
            )
            sf_word0 = (
                self._load_scale_word(
                    w2s_base_addr + ebase_sf + bsf_off0, w2s_base_addr, cfg.n, cfg.k_dim
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_byte0 = (sf_word0 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
            bsf_f0 = (
                self._scale_byte_to_f32(bsf_byte0)
                if w_valid > Int32(0)
                else Float32(0.0)
            )
            if route_active > Int32(0):
                out_acc0 = (
                    out_acc0
                    + bsf_f0
                    * self._fp4_dot4_for_math(u_packed0, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

            u_packed1 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row1) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_off1 = (
                Int64(row_rb1) * Int64(sf_cols * 128)
                + Int64(lane_cb) * Int64(512)
                + Int64(row_mode_32_1) * Int64(16)
                + Int64(row_mode_a1) * Int64(4)
            )
            sf_word1 = (
                self._load_scale_word(
                    w2s_base_addr + ebase_sf + bsf_off1, w2s_base_addr, cfg.n, cfg.k_dim
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_byte1 = (sf_word1 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
            bsf_f1 = (
                self._scale_byte_to_f32(bsf_byte1)
                if w_valid > Int32(0)
                else Float32(0.0)
            )
            if route_active > Int32(0):
                out_acc1 = (
                    out_acc1
                    + bsf_f1
                    * self._fp4_dot4_for_math(u_packed1, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

            u_packed2 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row2) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_off2 = (
                Int64(row_rb2) * Int64(sf_cols * 128)
                + Int64(lane_cb) * Int64(512)
                + Int64(row_mode_32_2) * Int64(16)
                + Int64(row_mode_a2) * Int64(4)
            )
            sf_word2 = (
                self._load_scale_word(
                    w2s_base_addr + ebase_sf + bsf_off2, w2s_base_addr, cfg.n, cfg.k_dim
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_byte2 = (sf_word2 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
            bsf_f2 = (
                self._scale_byte_to_f32(bsf_byte2)
                if w_valid > Int32(0)
                else Float32(0.0)
            )
            if route_active > Int32(0):
                out_acc2 = (
                    out_acc2
                    + bsf_f2
                    * self._fp4_dot4_for_math(u_packed2, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

            u_packed3 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row3) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_off3 = (
                Int64(row_rb3) * Int64(sf_cols * 128)
                + Int64(lane_cb) * Int64(512)
                + Int64(row_mode_32_3) * Int64(16)
                + Int64(row_mode_a3) * Int64(4)
            )
            sf_word3 = (
                self._load_scale_word(
                    w2s_base_addr + ebase_sf + bsf_off3, w2s_base_addr, cfg.n, cfg.k_dim
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            bsf_byte3 = (sf_word3 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
            bsf_f3 = (
                self._scale_byte_to_f32(bsf_byte3)
                if w_valid > Int32(0)
                else Float32(0.0)
            )
            if route_active > Int32(0):
                out_acc3 = (
                    out_acc3
                    + bsf_f3
                    * self._fp4_dot4_for_math(u_packed3, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

        sum_warp0 = cute.arch.warp_reduction_sum(out_acc0)
        sum_warp1 = cute.arch.warp_reduction_sum(out_acc1)
        sum_warp2 = cute.arch.warp_reduction_sum(out_acc2)
        sum_warp3 = cute.arch.warp_reduction_sum(out_acc3)
        if lane == Int32(0):
            out_base = t * Int32(cfg.k_dim)
            scatter_output[out_base + k_row0] = BFloat16(sum_warp0)
            scatter_output[out_base + k_row1] = BFloat16(sum_warp1)
            scatter_output[out_base + k_row2] = BFloat16(sum_warp2)
            scatter_output[out_base + k_row3] = BFloat16(sum_warp3)

    @cute.jit
    def _m2_fc2_rowpair_narrow(
        self,
        fc2_task: Int32,
        warp_id: Int32,
        lane: Int32,
        w2_base_addr: Int64,
        w2s_base_addr: Int64,
        intermediate: cute.Tensor,
        w2_alphas: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        route_expert_limit: Int32,
        scatter_output: cute.Tensor,
    ):
        cfg = self._cfg
        rows_per_cta = Int32(_K_PER_CTA * 2)
        linear_row_base = fc2_task * rows_per_cta
        t = linear_row_base // Int32(cfg.k_dim)
        k_chunk_off = linear_row_base - t * Int32(cfg.k_dim)
        k_row0 = k_chunk_off + warp_id * Int32(2)
        k_row1 = k_row0 + Int32(1)

        lane_byte_off = Int64(lane) * Int64(4)
        token_inter_base = t * Int32(cfg.inter_u32)
        sf_cols = Int32(cfg.w2_sf_cols)
        num_cb = sf_cols >> Int32(2)
        lane_cb = lane >> Int32(3)
        w_valid = Int32(1) if lane_cb < num_cb else Int32(0)
        if cutlass.const_expr(cfg.n % 64 != 0):
            w_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
        lane_mode_c = (lane >> Int32(1)) & Int32(3)
        bsf_byte_shift = lane_mode_c * Int32(8)
        out_acc0 = Float32(0.0)
        out_acc1 = Float32(0.0)
        k_col0 = Int32(0)
        k_col1 = Int32(0)
        if cutlass.const_expr(self.w4a16_packed_scales):
            k_col0 = self._packed_e4m3_scale_col(k_row0)
            k_col1 = self._packed_e4m3_scale_col(k_row1)

        row_rb0 = k_row0 >> Int32(7)
        row_mode_a0 = (k_row0 >> Int32(5)) & Int32(3)
        row_mode_32_0 = k_row0 & Int32(31)
        row_rb1 = k_row1 >> Int32(7)
        row_mode_a1 = (k_row1 >> Int32(5)) & Int32(3)
        row_mode_32_1 = k_row1 & Int32(31)

        for kk in cutlass.range_constexpr(cfg.num_topk):
            eid_addr = t * Int32(cfg.num_topk) + Int32(kk)
            eid, router_w, route_active = self._fc2_route(
                topk_ids, topk_weights, eid_addr, route_expert_limit
            )
            if cutlass.const_expr(
                self.w4a16_mode
                and (not self.is_gated)
                and cfg.k_dim == 2688
                and cfg.n == 1856
            ):
                scale_lane = router_w
            else:
                alpha_fc2 = w2_alphas[eid]
                scale_lane = alpha_fc2 * router_w

            ebase_w = Int64(eid) * Int64(cfg.k_dim * cfg.n_half)
            ebase_sf = Int64(eid) * Int64(cfg.w2_sf_rows * cfg.w2_sf_cols)
            ebase_sf_packed_e4m3 = Int64(eid) * Int64((cfg.n // 16) * cfg.k_dim)

            kk_off = token_inter_base + Int32(kk) * Int32(128)
            if cutlass.const_expr(self.compile_time_phase == 2):
                xh0 = Uint32(intermediate[kk_off + lane * Int32(4) + Int32(0)])
                xh1 = Uint32(intermediate[kk_off + lane * Int32(4) + Int32(1)])
                xh2 = Uint32(intermediate[kk_off + lane * Int32(4) + Int32(2)])
                xh3 = Uint32(intermediate[kk_off + lane * Int32(4) + Int32(3)])
            elif cutlass.const_expr(cfg.n < 256):
                # Match the m==1 path above: the packed 128-u32 swizzle has
                # unwritten padding whenever the logical intermediate is
                # narrower than 256 values.
                inter_valid = Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
                xh0 = (
                    Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh1 = (
                    Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh2 = (
                    Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
                xh3 = (
                    Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                    if inter_valid > Int32(0)
                    else Uint32(0)
                )
            else:
                xh0 = Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                xh1 = Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                xh2 = Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                xh3 = Uint32(intermediate[kk_off + Int32(3 * 32) + lane])

            u_packed0 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row0) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            if cutlass.const_expr(self.scale_format_e8m0_k32):
                ebase_w2p = Int64(eid) * Int64((cfg.n // 32) * cfg.k_dim)
                kb32_i = lane >> Int32(2)
                bsf_f0 = (
                    self._ld_e8m0_scale(
                        w2s_base_addr,
                        ebase_w2p,
                        kb32_i,
                        k_row0,
                        Int32(cfg.k_dim),
                        Int32(cfg.n // 32),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            elif cutlass.const_expr(self.w4a16_packed_scales):
                kb16_i = lane >> Int32(1)
                bsf_f0 = (
                    self._ld_e4m3_packed_scale_col(
                        w2s_base_addr,
                        ebase_sf_packed_e4m3,
                        kb16_i,
                        k_col0,
                        Int32(cfg.k_dim),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            else:
                bsf_off0 = (
                    Int64(row_rb0) * Int64(sf_cols * 128)
                    + Int64(lane_cb) * Int64(512)
                    + Int64(row_mode_32_0) * Int64(16)
                    + Int64(row_mode_a0) * Int64(4)
                )
                sf_word0 = (
                    self._load_scale_word(
                        w2s_base_addr + ebase_sf + bsf_off0,
                        w2s_base_addr,
                        cfg.n,
                        cfg.k_dim,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                bsf_byte0 = (sf_word0 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                bsf_f0 = (
                    self._scale_byte_to_f32(bsf_byte0)
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            if route_active > Int32(0):
                out_acc0 = (
                    out_acc0
                    + bsf_f0
                    * self._fp4_dot4_for_math(u_packed0, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

            u_packed1 = (
                self._load_weight_word(
                    w2_base_addr
                    + ebase_w
                    + Int64(k_row1) * Int64(cfg.n_half)
                    + lane_byte_off,
                    w2_base_addr,
                    w2s_base_addr,
                )
                if w_valid > Int32(0)
                else Uint32(0)
            )
            if cutlass.const_expr(self.scale_format_e8m0_k32):
                bsf_f1 = (
                    self._ld_e8m0_scale(
                        w2s_base_addr,
                        ebase_w2p,
                        kb32_i,
                        k_row1,
                        Int32(cfg.k_dim),
                        Int32(cfg.n // 32),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            elif cutlass.const_expr(self.w4a16_packed_scales):
                kb16_i = lane >> Int32(1)
                bsf_f1 = (
                    self._ld_e4m3_packed_scale_col(
                        w2s_base_addr,
                        ebase_sf_packed_e4m3,
                        kb16_i,
                        k_col1,
                        Int32(cfg.k_dim),
                    )
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            else:
                bsf_off1 = (
                    Int64(row_rb1) * Int64(sf_cols * 128)
                    + Int64(lane_cb) * Int64(512)
                    + Int64(row_mode_32_1) * Int64(16)
                    + Int64(row_mode_a1) * Int64(4)
                )
                sf_word1 = (
                    self._load_scale_word(
                        w2s_base_addr + ebase_sf + bsf_off1,
                        w2s_base_addr,
                        cfg.n,
                        cfg.k_dim,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                bsf_byte1 = (sf_word1 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                bsf_f1 = (
                    self._scale_byte_to_f32(bsf_byte1)
                    if w_valid > Int32(0)
                    else Float32(0.0)
                )
            if route_active > Int32(0):
                out_acc1 = (
                    out_acc1
                    + bsf_f1
                    * self._fp4_dot4_for_math(u_packed1, xh0, xh1, xh2, xh3)
                    * scale_lane
                )

        sum_warp0 = cute.arch.warp_reduction_sum(out_acc0)
        sum_warp1 = cute.arch.warp_reduction_sum(out_acc1)
        if lane == Int32(0):
            out_base = t * Int32(cfg.k_dim)
            scatter_output[out_base + k_row0] = BFloat16(sum_warp0)
            scatter_output[out_base + k_row1] = BFloat16(sum_warp1)

    @cute.jit
    def _m2_fc2_rowquad_wide(
        self,
        fc2_task: Int32,
        warp_id: Int32,
        lane: Int32,
        w2_base_addr: Int64,
        w2s_base_addr: Int64,
        intermediate: cute.Tensor,
        w2_alphas: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        route_expert_limit: Int32,
        scatter_output: cute.Tensor,
    ):
        cfg = self._cfg
        rows_per_cta = Int32(_K_PER_CTA * 4)
        linear_row_base = fc2_task * rows_per_cta
        t = linear_row_base // Int32(cfg.k_dim)
        k_chunk_off = linear_row_base - t * Int32(cfg.k_dim)
        k_row0 = k_chunk_off + warp_id * Int32(4)
        k_row1 = k_row0 + Int32(1)
        k_row2 = k_row0 + Int32(2)
        k_row3 = k_row0 + Int32(3)

        lane_byte_off = Int64(lane) * Int64(4)
        n_u32_per_expert = Int32(cfg.fc2_n_chunks * 128)
        token_inter_base = t * Int32(cfg.inter_u32)
        sf_cols = Int32(cfg.w2_sf_cols)
        num_cb = sf_cols >> Int32(2)
        lane_cb = lane >> Int32(3)
        lane_mode_c = (lane >> Int32(1)) & Int32(3)
        bsf_byte_shift = lane_mode_c * Int32(8)
        out_acc0 = Float32(0.0)
        out_acc1 = Float32(0.0)
        out_acc2 = Float32(0.0)
        out_acc3 = Float32(0.0)
        k_col0 = Int32(0)
        k_col1 = Int32(0)
        k_col2 = Int32(0)
        k_col3 = Int32(0)
        if cutlass.const_expr(self.w4a16_packed_scales):
            k_col0 = self._packed_e4m3_scale_col(k_row0)
            k_col1 = self._packed_e4m3_scale_col(k_row1)
            k_col2 = self._packed_e4m3_scale_col(k_row2)
            k_col3 = self._packed_e4m3_scale_col(k_row3)

        row_rb0 = k_row0 >> Int32(7)
        row_mode_a0 = (k_row0 >> Int32(5)) & Int32(3)
        row_mode_32_0 = k_row0 & Int32(31)
        row_rb1 = k_row1 >> Int32(7)
        row_mode_a1 = (k_row1 >> Int32(5)) & Int32(3)
        row_mode_32_1 = k_row1 & Int32(31)
        row_rb2 = k_row2 >> Int32(7)
        row_mode_a2 = (k_row2 >> Int32(5)) & Int32(3)
        row_mode_32_2 = k_row2 & Int32(31)
        row_rb3 = k_row3 >> Int32(7)
        row_mode_a3 = (k_row3 >> Int32(5)) & Int32(3)
        row_mode_32_3 = k_row3 & Int32(31)

        for kk in cutlass.range_constexpr(cfg.num_topk):
            eid_addr = t * Int32(cfg.num_topk) + Int32(kk)
            eid, router_w, route_active = self._fc2_route(
                topk_ids, topk_weights, eid_addr, route_expert_limit
            )
            if cutlass.const_expr(
                self.w4a16_mode
                and (not self.is_gated)
                and cfg.k_dim == 2688
                and cfg.n == 1856
            ):
                scale_lane = router_w
            else:
                alpha_fc2 = w2_alphas[eid]
                scale_lane = alpha_fc2 * router_w

            ebase_w = Int64(eid) * Int64(cfg.k_dim * cfg.n_half)
            ebase_sf = Int64(eid) * Int64(cfg.w2_sf_rows * cfg.w2_sf_cols)
            ebase_sf_packed_e4m3 = Int64(eid) * Int64((cfg.n // 16) * cfg.k_dim)

            for nc in cutlass.range_constexpr(cfg.fc2_n_chunks):
                chunk_base = Int32(nc) * Int32(128)
                cb_idx = Int32(nc) * Int32(4) + lane_cb
                w_valid = Int32(1) if cb_idx < num_cb else Int32(0)
                if cutlass.const_expr(cfg.n % 64 != 0):
                    packed_u32 = Int32(nc * 32) + lane
                    w_valid = Int32(1) if packed_u32 < Int32(cfg.n // 8) else Int32(0)
                if cutlass.const_expr(not self.nrv2 and nc + 1 < cfg.fc2_n_chunks):
                    next_cb_idx = Int32(nc + 1) * Int32(4) + lane_cb
                    next_w_valid = Int32(1) if next_cb_idx < num_cb else Int32(0)
                    if cutlass.const_expr(cfg.n % 64 != 0):
                        next_packed_u32 = Int32((nc + 1) * 32) + lane
                        next_w_valid = (
                            Int32(1)
                            if next_packed_u32 < Int32(cfg.n // 8)
                            else Int32(0)
                        )
                    if next_w_valid > Int32(0):
                        next_chunk_base = Int32(nc + 1) * Int32(128)
                        prefetch_global_l2(
                            w2_base_addr
                            + ebase_w
                            + Int64(k_row0) * Int64(cfg.n_half)
                            + Int64(next_chunk_base)
                            + lane_byte_off,
                        )
                        prefetch_global_l2(
                            w2_base_addr
                            + ebase_w
                            + Int64(k_row1) * Int64(cfg.n_half)
                            + Int64(next_chunk_base)
                            + lane_byte_off,
                        )
                        prefetch_global_l2(
                            w2_base_addr
                            + ebase_w
                            + Int64(k_row2) * Int64(cfg.n_half)
                            + Int64(next_chunk_base)
                            + lane_byte_off,
                        )
                        prefetch_global_l2(
                            w2_base_addr
                            + ebase_w
                            + Int64(k_row3) * Int64(cfg.n_half)
                            + Int64(next_chunk_base)
                            + lane_byte_off,
                        )
                elif cutlass.const_expr(not self.nrv2 and kk + 1 < cfg.num_topk):
                    next_eid_addr = t * Int32(cfg.num_topk) + Int32(kk + 1)
                    next_route_eid = Int64(topk_ids[next_eid_addr])
                    next_eid, _ = self._resolve_route_expert(next_route_eid)
                    next_ebase_w = Int64(next_eid) * Int64(cfg.k_dim * cfg.n_half)
                    next_ebase_sf = Int64(next_eid) * Int64(
                        cfg.w2_sf_rows * cfg.w2_sf_cols
                    )
                    next_cb_idx = lane_cb
                    next_w_valid = Int32(1) if next_cb_idx < num_cb else Int32(0)
                    if cutlass.const_expr(cfg.n % 64 != 0):
                        next_w_valid = (
                            Int32(1) if lane < Int32(cfg.n // 8) else Int32(0)
                        )
                    if next_w_valid > Int32(0):
                        prefetch_global_l2(
                            w2_base_addr
                            + next_ebase_w
                            + Int64(k_row0) * Int64(cfg.n_half)
                            + lane_byte_off,
                        )
                        prefetch_global_l2(
                            w2_base_addr
                            + next_ebase_w
                            + Int64(k_row1) * Int64(cfg.n_half)
                            + lane_byte_off,
                        )
                        prefetch_global_l2(
                            w2_base_addr
                            + next_ebase_w
                            + Int64(k_row2) * Int64(cfg.n_half)
                            + lane_byte_off,
                        )
                        prefetch_global_l2(
                            w2_base_addr
                            + next_ebase_w
                            + Int64(k_row3) * Int64(cfg.n_half)
                            + lane_byte_off,
                        )
                        if cutlass.const_expr(
                            (not self.w4a16_mode) and (not self.scale_format_e8m0_k32)
                        ):
                            next_bsf_off0 = (
                                Int64(row_rb0) * Int64(sf_cols * 128)
                                + Int64(next_cb_idx) * Int64(512)
                                + Int64(row_mode_32_0) * Int64(16)
                                + Int64(row_mode_a0) * Int64(4)
                            )
                            next_bsf_off1 = (
                                Int64(row_rb1) * Int64(sf_cols * 128)
                                + Int64(next_cb_idx) * Int64(512)
                                + Int64(row_mode_32_1) * Int64(16)
                                + Int64(row_mode_a1) * Int64(4)
                            )
                            next_bsf_off2 = (
                                Int64(row_rb2) * Int64(sf_cols * 128)
                                + Int64(next_cb_idx) * Int64(512)
                                + Int64(row_mode_32_2) * Int64(16)
                                + Int64(row_mode_a2) * Int64(4)
                            )
                            next_bsf_off3 = (
                                Int64(row_rb3) * Int64(sf_cols * 128)
                                + Int64(next_cb_idx) * Int64(512)
                                + Int64(row_mode_32_3) * Int64(16)
                                + Int64(row_mode_a3) * Int64(4)
                            )
                            prefetch_global_l2(
                                w2s_base_addr + next_ebase_sf + next_bsf_off0
                            )
                            prefetch_global_l2(
                                w2s_base_addr + next_ebase_sf + next_bsf_off1
                            )
                            prefetch_global_l2(
                                w2s_base_addr + next_ebase_sf + next_bsf_off2
                            )
                            prefetch_global_l2(
                                w2s_base_addr + next_ebase_sf + next_bsf_off3
                            )
                kk_off = token_inter_base + Int32(kk) * n_u32_per_expert + chunk_base
                # See _m1_fc2_rowpair_wide: logical n, not the padded scale
                # grid, determines whether the native intermediate tail is live.
                if cutlass.const_expr(cfg.n % 256 != 0):
                    xh0 = (
                        Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    xh1 = (
                        Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    xh2 = (
                        Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    xh3 = (
                        Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                else:
                    xh0 = Uint32(intermediate[kk_off + Int32(0 * 32) + lane])
                    xh1 = Uint32(intermediate[kk_off + Int32(1 * 32) + lane])
                    xh2 = Uint32(intermediate[kk_off + Int32(2 * 32) + lane])
                    xh3 = Uint32(intermediate[kk_off + Int32(3 * 32) + lane])
                u_packed0 = (
                    self._load_weight_word(
                        w2_base_addr
                        + ebase_w
                        + Int64(k_row0) * Int64(cfg.n_half)
                        + Int64(chunk_base)
                        + lane_byte_off,
                        w2_base_addr,
                        w2s_base_addr,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                if cutlass.const_expr(self.scale_format_e8m0_k32):
                    ebase_w2p = Int64(eid) * Int64((cfg.n // 32) * cfg.k_dim)
                    kb32_i = (chunk_base + lane * Int32(4)) >> Int32(4)
                    bsf_f0 = (
                        self._ld_e8m0_scale(
                            w2s_base_addr,
                            ebase_w2p,
                            kb32_i,
                            k_row0,
                            Int32(cfg.k_dim),
                            Int32(cfg.n // 32),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                elif cutlass.const_expr(self.w4a16_packed_scales):
                    kb16_i = (chunk_base + lane * Int32(4)) >> Int32(3)
                    bsf_f0 = (
                        self._ld_e4m3_packed_scale_col(
                            w2s_base_addr,
                            ebase_sf_packed_e4m3,
                            kb16_i,
                            k_col0,
                            Int32(cfg.k_dim),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                else:
                    bsf_off0 = (
                        Int64(row_rb0) * Int64(sf_cols * 128)
                        + Int64(cb_idx) * Int64(512)
                        + Int64(row_mode_32_0) * Int64(16)
                        + Int64(row_mode_a0) * Int64(4)
                    )
                    sf_word0 = (
                        self._load_scale_word(
                            w2s_base_addr + ebase_sf + bsf_off0,
                            w2s_base_addr,
                            cfg.n,
                            cfg.k_dim,
                        )
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    bsf_byte0 = (sf_word0 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                    bsf_f0 = (
                        self._scale_byte_to_f32(bsf_byte0)
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                if route_active > Int32(0):
                    out_acc0 = (
                        out_acc0
                        + bsf_f0
                        * self._fp4_dot4_for_math(u_packed0, xh0, xh1, xh2, xh3)
                        * scale_lane
                    )

                u_packed1 = (
                    self._load_weight_word(
                        w2_base_addr
                        + ebase_w
                        + Int64(k_row1) * Int64(cfg.n_half)
                        + Int64(chunk_base)
                        + lane_byte_off,
                        w2_base_addr,
                        w2s_base_addr,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                if cutlass.const_expr(self.scale_format_e8m0_k32):
                    bsf_f1 = (
                        self._ld_e8m0_scale(
                            w2s_base_addr,
                            ebase_w2p,
                            kb32_i,
                            k_row1,
                            Int32(cfg.k_dim),
                            Int32(cfg.n // 32),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                elif cutlass.const_expr(self.w4a16_packed_scales):
                    kb16_i = (chunk_base + lane * Int32(4)) >> Int32(3)
                    bsf_f1 = (
                        self._ld_e4m3_packed_scale_col(
                            w2s_base_addr,
                            ebase_sf_packed_e4m3,
                            kb16_i,
                            k_col1,
                            Int32(cfg.k_dim),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                else:
                    bsf_off1 = (
                        Int64(row_rb1) * Int64(sf_cols * 128)
                        + Int64(cb_idx) * Int64(512)
                        + Int64(row_mode_32_1) * Int64(16)
                        + Int64(row_mode_a1) * Int64(4)
                    )
                    sf_word1 = (
                        self._load_scale_word(
                            w2s_base_addr + ebase_sf + bsf_off1,
                            w2s_base_addr,
                            cfg.n,
                            cfg.k_dim,
                        )
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    bsf_byte1 = (sf_word1 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                    bsf_f1 = (
                        self._scale_byte_to_f32(bsf_byte1)
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                if route_active > Int32(0):
                    out_acc1 = (
                        out_acc1
                        + bsf_f1
                        * self._fp4_dot4_for_math(u_packed1, xh0, xh1, xh2, xh3)
                        * scale_lane
                    )

                u_packed2 = (
                    self._load_weight_word(
                        w2_base_addr
                        + ebase_w
                        + Int64(k_row2) * Int64(cfg.n_half)
                        + Int64(chunk_base)
                        + lane_byte_off,
                        w2_base_addr,
                        w2s_base_addr,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                if cutlass.const_expr(self.scale_format_e8m0_k32):
                    bsf_f2 = (
                        self._ld_e8m0_scale(
                            w2s_base_addr,
                            ebase_w2p,
                            kb32_i,
                            k_row2,
                            Int32(cfg.k_dim),
                            Int32(cfg.n // 32),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                elif cutlass.const_expr(self.w4a16_packed_scales):
                    kb16_i = (chunk_base + lane * Int32(4)) >> Int32(3)
                    bsf_f2 = (
                        self._ld_e4m3_packed_scale_col(
                            w2s_base_addr,
                            ebase_sf_packed_e4m3,
                            kb16_i,
                            k_col2,
                            Int32(cfg.k_dim),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                else:
                    bsf_off2 = (
                        Int64(row_rb2) * Int64(sf_cols * 128)
                        + Int64(cb_idx) * Int64(512)
                        + Int64(row_mode_32_2) * Int64(16)
                        + Int64(row_mode_a2) * Int64(4)
                    )
                    sf_word2 = (
                        self._load_scale_word(
                            w2s_base_addr + ebase_sf + bsf_off2,
                            w2s_base_addr,
                            cfg.n,
                            cfg.k_dim,
                        )
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    bsf_byte2 = (sf_word2 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                    bsf_f2 = (
                        self._scale_byte_to_f32(bsf_byte2)
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                if route_active > Int32(0):
                    out_acc2 = (
                        out_acc2
                        + bsf_f2
                        * self._fp4_dot4_for_math(u_packed2, xh0, xh1, xh2, xh3)
                        * scale_lane
                    )

                u_packed3 = (
                    self._load_weight_word(
                        w2_base_addr
                        + ebase_w
                        + Int64(k_row3) * Int64(cfg.n_half)
                        + Int64(chunk_base)
                        + lane_byte_off,
                        w2_base_addr,
                        w2s_base_addr,
                    )
                    if w_valid > Int32(0)
                    else Uint32(0)
                )
                if cutlass.const_expr(self.scale_format_e8m0_k32):
                    bsf_f3 = (
                        self._ld_e8m0_scale(
                            w2s_base_addr,
                            ebase_w2p,
                            kb32_i,
                            k_row3,
                            Int32(cfg.k_dim),
                            Int32(cfg.n // 32),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                elif cutlass.const_expr(self.w4a16_packed_scales):
                    kb16_i = (chunk_base + lane * Int32(4)) >> Int32(3)
                    bsf_f3 = (
                        self._ld_e4m3_packed_scale_col(
                            w2s_base_addr,
                            ebase_sf_packed_e4m3,
                            kb16_i,
                            k_col3,
                            Int32(cfg.k_dim),
                        )
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                else:
                    bsf_off3 = (
                        Int64(row_rb3) * Int64(sf_cols * 128)
                        + Int64(cb_idx) * Int64(512)
                        + Int64(row_mode_32_3) * Int64(16)
                        + Int64(row_mode_a3) * Int64(4)
                    )
                    sf_word3 = (
                        self._load_scale_word(
                            w2s_base_addr + ebase_sf + bsf_off3,
                            w2s_base_addr,
                            cfg.n,
                            cfg.k_dim,
                        )
                        if w_valid > Int32(0)
                        else Uint32(0)
                    )
                    bsf_byte3 = (sf_word3 >> Uint32(bsf_byte_shift)) & Uint32(0xFF)
                    bsf_f3 = (
                        self._scale_byte_to_f32(bsf_byte3)
                        if w_valid > Int32(0)
                        else Float32(0.0)
                    )
                if route_active > Int32(0):
                    out_acc3 = (
                        out_acc3
                        + bsf_f3
                        * self._fp4_dot4_for_math(u_packed3, xh0, xh1, xh2, xh3)
                        * scale_lane
                    )

        sum_warp0 = cute.arch.warp_reduction_sum(out_acc0)
        sum_warp1 = cute.arch.warp_reduction_sum(out_acc1)
        sum_warp2 = cute.arch.warp_reduction_sum(out_acc2)
        sum_warp3 = cute.arch.warp_reduction_sum(out_acc3)
        if lane == Int32(0):
            out_base = t * Int32(cfg.k_dim)
            scatter_output[out_base + k_row0] = BFloat16(sum_warp0)
            scatter_output[out_base + k_row1] = BFloat16(sum_warp1)
            scatter_output[out_base + k_row2] = BFloat16(sum_warp2)
            scatter_output[out_base + k_row3] = BFloat16(sum_warp3)

    @cute.jit
    def _trellis_gated_value(self, gate: Float32, up: Float32) -> Float32:
        sigmoid = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gate))
        if cutlass.const_expr(self.is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            return (
                beta
                * cute.math.tanh(gate / beta)
                * sigmoid
                * linear_beta
                * cute.math.tanh(up / linear_beta)
            )
        return gate * sigmoid * up

    @cute.kernel
    def kernel(
        self,
        a_input: cute.Tensor,
        w1_weights: cute.Tensor,
        w1_scales: cute.Tensor,
        w1_alphas: cute.Tensor,
        input_gs: cute.Tensor,
        down_input_scale: cute.Tensor,
        intermediate: cute.Tensor,
        w2_weights: cute.Tensor,
        w2_scales: cute.Tensor,
        w2_alphas: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        scatter_output: cute.Tensor,
        barrier_count: cute.Tensor,
        barrier_epoch: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        route_expert_limit: Int32,
        m_val: Int32,
    ):
        cfg = self._cfg
        bidx_x, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.compile_time_phase == 2):
            self._run_fc2(
                Int32(bidx_x),
                Int32(gdim_x),
                tidx // Int32(32),
                tidx % Int32(32),
                m_val,
                w2_weights,
                w2_scales,
                w2_alphas,
                intermediate,
                topk_ids,
                topk_weights,
                route_expert_limit,
                scatter_output,
                trellis_lut,
            )
            return
        is_cta_leader = Int32(1) if Int32(tidx) == Int32(0) else Int32(0)
        m1_epoch0 = Int32(0)
        if cutlass.const_expr(self.m_const == 1):
            m1_epoch0 = ld_global_acquire_i32(get_ptr_as_int64(barrier_epoch, Int32(0)))

        if cutlass.const_expr(
            cfg.k_segments == 2 and not self.weight_layout_trellis256
        ):
            smem_xh_ptr = cute.arch.alloc_smem(Uint32, 2 * cfg.smem_xh_size)
            smem_xh = cute.make_tensor(
                smem_xh_ptr, cute.make_layout(2 * cfg.smem_xh_size)
            )
        else:
            smem_xh_ptr = cute.arch.alloc_smem(Uint32, cfg.smem_xh_size)
            smem_xh = cute.make_tensor(smem_xh_ptr, cute.make_layout(cfg.smem_xh_size))
        smem_int_ptr = cute.arch.alloc_smem(Float32, cfg.i_chunk)
        smem_int = cute.make_tensor(smem_int_ptr, cute.make_layout(cfg.i_chunk))
        reduce_scratch_ptr = cute.arch.alloc_smem(Float32, _NUM_WARPS)
        reduce_scratch = cute.make_tensor(
            reduce_scratch_ptr, cute.make_layout(_NUM_WARPS)
        )
        if cutlass.const_expr(self.weight_layout_trellis256):
            # Raw gate/up staging for the trellis activation boundary:
            # [0:i_chunk) gate, [i_chunk:2*i_chunk) up.
            trellis_red_ptr = cute.arch.alloc_smem(Float32, 2 * cfg.i_chunk)
            trellis_red = cute.make_tensor(
                trellis_red_ptr, cute.make_layout(2 * cfg.i_chunk)
            )
            # Value table in shared memory: every decode gathers eight
            # bytes from it, so keep those trips off the L1/global path.
            trellis_lut_smem_ptr = cute.arch.alloc_smem(Uint32, 1024)
            trellis_lut_smem = cute.make_tensor(
                trellis_lut_smem_ptr, cute.make_layout(1024)
            )
            trellis_lut_u32 = cute.recast_tensor(trellis_lut, Uint32)
            lut_i = tidx
            while lut_i < Int32(1024):
                trellis_lut_smem[lut_i] = Uint32(trellis_lut_u32[lut_i])
                lut_i += Int32(self.launch_block_dim)
            cute.arch.sync_threads()
            trellis_lut_smem_addr = trellis_lut_smem_ptr.toint()

        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        w1_base_addr = w1_weights.iterator.toint()
        w1s_base_addr = w1_scales.iterator.toint()

        # ===================================================================
        # PHASE 1: FC1 over route-order tasks
        # ===================================================================
        fc1_task_count = m_val * Int32(
            cfg.num_topk * cfg.fc1_chunks * self.trellis_ksplit
        )
        fc1_task = Int32(bidx_x)
        # The trellis arm stages activations into a single buffer per task
        # (its reader applies no buffer offset), so it never uses the
        # k_segments==2 double-buffer machinery.
        if cutlass.const_expr(
            cfg.k_segments == 2 and not self.weight_layout_trellis256
        ):
            buf_idx = Int32(0)
            # Pre-loop: quantize first task into buf[0]
            if fc1_task < fc1_task_count:
                route_idx_0 = fc1_task // Int32(cfg.fc1_chunks * self.trellis_ksplit)
                t0 = route_idx_0 // Int32(cfg.num_topk)
                eid_addr_0 = t0 * Int32(cfg.num_topk) + (
                    route_idx_0 - t0 * Int32(cfg.num_topk)
                )
                route_eid_0 = Int64(topk_ids[eid_addr_0])
                eid_0, _ = self._resolve_route_expert(route_eid_0)
                gs_fc1_0 = input_gs[eid_0]
                in_blk = tidx
                while in_blk < Int32(cfg.k_dim // _BLOCK_SIZE):
                    x_base = t0 * Int32(cfg.k_dim) + in_blk * Int32(_BLOCK_SIZE)
                    pad_off = in_blk // Int32(8)
                    phys_base = in_blk * Int32(_BLOCK_SIZE // 2) + pad_off
                    if cutlass.const_expr(self.w4a16_mode):
                        for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                            v0 = Float32(a_input[x_base + Int32(i * 2)])
                            v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                            smem_xh[phys_base + Int32(i)] = pack_f32x2_to_f16x2(v0, v1)
                    if cutlass.const_expr(self.a8_mx_mode):
                        # Per-32 UE8M0 + E4M3 quantize-dequant (w4a8 prefill numerics).
                        blk_peak = Float32(0.0)
                        pair_delta = (
                            Int32(1) - Int32(2) * (in_blk & Int32(1))
                        ) * Int32(_BLOCK_SIZE)
                        for i in cutlass.range_constexpr(_BLOCK_SIZE):
                            v = Float32(a_input[x_base + Int32(i)])
                            w = Float32(a_input[x_base + pair_delta + Int32(i)])
                            blk_peak = fmax_f32(blk_peak, fmax_f32(v, -v))
                            blk_peak = fmax_f32(blk_peak, fmax_f32(w, -w))
                        scale32, inv32 = mx_scale_from_amax32(blk_peak)
                        for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                            v0 = Float32(a_input[x_base + Int32(i * 2)])
                            v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                            f0, f1 = quant_dequant_e4m3_2(v0, v1, inv32, scale32)
                            smem_xh[phys_base + Int32(i)] = pack_f32x2_to_f16x2(f0, f1)
                    if cutlass.const_expr(self._native_packed_m1):
                        self._native_quantize_g16(
                            a_input, x_base, gs_fc1_0, smem_xh, phys_base
                        )
                    else:
                        if cutlass.const_expr(
                            (not self.w4a16_mode) and (not self.a8_mx_mode)
                        ):
                            blk_peak = Float32(0.0)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE):
                                v = Float32(a_input[x_base + Int32(i)])
                                abs_v = v
                                if v < Float32(0.0):
                                    abs_v = -v
                                if abs_v > blk_peak:
                                    blk_peak = abs_v
                            q_scale = nvfp4_scale_from_amax(blk_peak, gs_fc1_0)
                            if q_scale > Float32(_FP8_E4M3_MAX):
                                q_scale = Float32(_FP8_E4M3_MAX)
                            sf_val = self._scale_byte_to_f32(cvt_f32_to_e4m3(q_scale))
                            eff_scale = Float32(0.0)
                            if gs_fc1_0 != Float32(0.0):
                                eff_scale = sf_val / gs_fc1_0
                            if eff_scale < Float32(1e-30):
                                eff_scale = Float32(1e-30)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                v0 = Float32(a_input[x_base + Int32(i * 2)])
                                v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                f0, f1 = quant_dequant_2(v0, v1, sf_val, eff_scale)
                                smem_xh[phys_base + Int32(i)] = pack_f32x2_to_f16x2(
                                    f0, f1
                                )
                    in_blk += Int32(_BLOCK_DIM)
                cute.arch.sync_threads()
        else:
            prev_t = Int32(-1)
        while fc1_task < fc1_task_count:
            if cutlass.const_expr(
                self.w4a16_mode
                and self.m_const == 9
                and (not cfg.k_segments_aligned)
                and cfg.k_segments == 6
                and cfg.k_blocks == 168
            ):
                route_count = m_val * Int32(cfg.num_topk)
                chunk_idx = fc1_task // route_count
                route_idx = fc1_task - chunk_idx * route_count
            elif cutlass.const_expr(self.trellis_ksplit > 1):
                base_task = fc1_task // Int32(self.trellis_ksplit)
                tr_split = fc1_task - base_task * Int32(self.trellis_ksplit)
                route_idx = base_task // Int32(cfg.fc1_chunks)
                chunk_idx = base_task - route_idx * Int32(cfg.fc1_chunks)
            else:
                tr_split = Int32(0)
                route_idx = fc1_task // Int32(cfg.fc1_chunks)
                chunk_idx = fc1_task - route_idx * Int32(cfg.fc1_chunks)
            t = route_idx // Int32(cfg.num_topk)
            k_idx = route_idx - t * Int32(cfg.num_topk)
            i_chunk_off = chunk_idx * Int32(cfg.i_chunk)

            eid_addr = t * Int32(cfg.num_topk) + k_idx
            route_eid = Int64(topk_ids[eid_addr])
            eid, route_active = self._resolve_route_expert(route_eid)
            if cutlass.const_expr(
                self.w4a16_mode
                and (not self.is_gated)
                and cfg.k_dim == 2688
                and cfg.n == 1856
            ):
                alpha_fc1 = Float32(1.0)
                gs_fc1 = Float32(1.0)
                gs_fc2 = Float32(1.0)
            else:
                alpha_fc1 = w1_alphas[eid]
                gs_fc1 = input_gs[eid]
                gs_fc2 = down_input_scale[eid]
                if cutlass.const_expr(self.a8_mx_mode):
                    # a8_mx activations are self-ranging: fold the calibrated
                    # input global scale out of the combined nvfp4 alpha.
                    alpha_fc1 = alpha_fc1 * gs_fc1

            # ---- Input quantization ----
            if cutlass.const_expr(cfg.k_segments != 2 or self.weight_layout_trellis256):
                need_quant = Int32(1)
                if cutlass.const_expr(self.share_input_across_experts):
                    need_quant = Int32(1) if t != prev_t else Int32(0)
                if need_quant > Int32(0):
                    in_blk = tidx
                    while in_blk < Int32(cfg.k_dim // _BLOCK_SIZE):
                        x_base = t * Int32(cfg.k_dim) + in_blk * Int32(_BLOCK_SIZE)
                        pad_off = in_blk // Int32(8)
                        phys_base = in_blk * Int32(_BLOCK_SIZE // 2) + pad_off
                        if cutlass.const_expr(self.w4a16_mode):
                            for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                v0 = Float32(a_input[x_base + Int32(i * 2)])
                                v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                smem_xh[phys_base + Int32(i)] = pack_f32x2_to_f16x2(
                                    v0, v1
                                )
                        if cutlass.const_expr(self.a8_mx_mode):
                            # Per-32 UE8M0 + E4M3 quantize-dequant (w4a8 prefill numerics).
                            blk_peak = Float32(0.0)
                            pair_delta = (
                                Int32(1) - Int32(2) * (in_blk & Int32(1))
                            ) * Int32(_BLOCK_SIZE)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE):
                                v = Float32(a_input[x_base + Int32(i)])
                                w = Float32(a_input[x_base + pair_delta + Int32(i)])
                                blk_peak = fmax_f32(blk_peak, fmax_f32(v, -v))
                                blk_peak = fmax_f32(blk_peak, fmax_f32(w, -w))
                            scale32, inv32 = mx_scale_from_amax32(blk_peak)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                v0 = Float32(a_input[x_base + Int32(i * 2)])
                                v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                f0, f1 = quant_dequant_e4m3_2(v0, v1, inv32, scale32)
                                smem_xh[phys_base + Int32(i)] = pack_f32x2_to_f16x2(
                                    f0, f1
                                )
                        if cutlass.const_expr(
                            (not self.w4a16_mode) and (not self.a8_mx_mode)
                        ):
                            blk_peak = Float32(0.0)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE):
                                v = Float32(a_input[x_base + Int32(i)])
                                abs_v = v
                                if v < Float32(0.0):
                                    abs_v = -v
                                if abs_v > blk_peak:
                                    blk_peak = abs_v
                            q_scale = nvfp4_scale_from_amax(blk_peak, gs_fc1)
                            if q_scale > Float32(_FP8_E4M3_MAX):
                                q_scale = Float32(_FP8_E4M3_MAX)
                            sf_val = self._scale_byte_to_f32(cvt_f32_to_e4m3(q_scale))
                            eff_scale = Float32(0.0)
                            if gs_fc1 != Float32(0.0):
                                eff_scale = sf_val / gs_fc1
                            if eff_scale < Float32(1e-30):
                                eff_scale = Float32(1e-30)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                v0 = Float32(a_input[x_base + Int32(i * 2)])
                                v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                f0, f1 = quant_dequant_2(v0, v1, sf_val, eff_scale)
                                smem_xh[phys_base + Int32(i)] = pack_f32x2_to_f16x2(
                                    f0, f1
                                )
                        in_blk += Int32(_BLOCK_DIM)
                    if cutlass.const_expr(self.share_input_across_experts):
                        prev_t = t
                cute.arch.sync_threads()

            if cutlass.const_expr(self.weight_layout_trellis256):
                # Trellis FC1: sixteen warps cover eight N16 tiles by two K
                # halves. Each lane decodes eight values per (k16, n16)
                # window through the t256 ring and dots them against the
                # staged f16 activations; quad shuffles close each output
                # row, shared memory merges the two K halves, and warp 0
                # runs the H128 activation boundary before the plain
                # intermediate store.
                tr_bits = self.trellis_bits
                tr_tu = 8 * tr_bits
                tr_k16_cnt = cfg.k_dim // 16
                tr_n16_cnt = cfg.n // 16
                tr_span = (tr_k16_cnt + self.trellis_ksplit - 1) // self.trellis_ksplit
                tr_k16_half = (tr_span + 1) // 2
                tr_eu = tr_k16_cnt * tr_n16_cnt * tr_tu
                tr_row_stride = tr_n16_cnt * tr_tu
                tr_n16_local = warp_id & Int32(7)
                tr_khalf = warp_id >> Int32(3)
                tr_n16g = (i_chunk_off >> Int32(4)) + tr_n16_local
                tr_r = lane & Int32(3)
                tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(lane, tr_bits)
                tr_lut_addr = trellis_lut_smem_addr
                tr_base_g = Int64(eid) * Int64(tr_eu) + Int64(tr_n16g) * Int64(tr_tu)
                tr_base_u = tr_base_g + Int64(cfg.weight_E) * Int64(tr_eu)
                pg_lo = Float32(0.0)
                pg_hi = Float32(0.0)
                pu_lo = Float32(0.0)
                pu_hi = Float32(0.0)
                tr_k16_hi = tr_split * Int32(tr_span) + Int32(tr_span)
                if tr_k16_hi > Int32(tr_k16_cnt):
                    tr_k16_hi = Int32(tr_k16_cnt)
                tr_k16 = tr_split * Int32(tr_span) + tr_khalf * Int32(tr_k16_half)
                tr_k16_end = tr_k16 + Int32(tr_k16_half)
                if tr_k16_end > tr_k16_hi:
                    tr_k16_end = tr_k16_hi
                while tr_k16 < tr_k16_end:
                    # Issue both projections' ring words and the shared
                    # activation pairs up front so the two decodes overlap.
                    tr_xb = tr_k16 * Int32(8) + tr_k16 // Int32(8)
                    tr_off_g = tr_base_g + Int64(tr_k16) * Int64(tr_row_stride)
                    tr_off_u = tr_base_u + Int64(tr_k16) * Int64(tr_row_stride)
                    ga = self._load_weight_word(
                        w1_base_addr + ((tr_off_g + Int64(tr_ia)) << Int64(2)),
                        w1_base_addr,
                        w1s_base_addr,
                    )
                    gb = self._load_weight_word(
                        w1_base_addr + ((tr_off_g + Int64(tr_ib)) << Int64(2)),
                        w1_base_addr,
                        w1s_base_addr,
                    )
                    ua = self._load_weight_word(
                        w1_base_addr + ((tr_off_u + Int64(tr_ia)) << Int64(2)),
                        w1_base_addr,
                        w1s_base_addr,
                    )
                    ub = self._load_weight_word(
                        w1_base_addr + ((tr_off_u + Int64(tr_ib)) << Int64(2)),
                        w1_base_addr,
                        w1s_base_addr,
                    )
                    x01 = Uint32(smem_xh[tr_xb + tr_r])
                    x89 = Uint32(smem_xh[tr_xb + tr_r + Int32(4)])
                    merged = (Int64(ga) << Int64(32)) | Int64(gb)
                    win_a = Uint32(merged >> Int64(tr_s2))
                    win_b = Uint32(merged >> Int64(tr_s2 + Int32(4 * tr_bits)))
                    merged_u = (Int64(ua) << Int64(32)) | Int64(ub)
                    win_ua = Uint32(merged_u >> Int64(tr_s2))
                    win_ub = Uint32(merged_u >> Int64(tr_s2 + Int32(4 * tr_bits)))
                    g_lo, g_hi = packed_decode_lut_e4m3_to_e4m3x8(
                        win_a, win_b, tr_lut_addr, tr_bits, value_table_in_shared=True
                    )
                    u_lo, u_hi = packed_decode_lut_e4m3_to_e4m3x8(
                        win_ua, win_ub, tr_lut_addr, tr_bits, value_table_in_shared=True
                    )
                    g01, g23 = fp8x4_e4m3_to_half2x2(g_lo)
                    gh01, gh23 = fp8x4_e4m3_to_half2x2(g_hi)
                    u01, u23 = fp8x4_e4m3_to_half2x2(u_lo)
                    uh01, uh23 = fp8x4_e4m3_to_half2x2(u_hi)
                    pg_lo += _f16x2_dot_sum_f32acc(g01, x01)
                    pg_lo += _f16x2_dot_sum_f32acc(g23, x89)
                    pg_hi += _f16x2_dot_sum_f32acc(gh01, x01)
                    pg_hi += _f16x2_dot_sum_f32acc(gh23, x89)
                    pu_lo += _f16x2_dot_sum_f32acc(u01, x01)
                    pu_lo += _f16x2_dot_sum_f32acc(u23, x89)
                    pu_hi += _f16x2_dot_sum_f32acc(uh01, x01)
                    pu_hi += _f16x2_dot_sum_f32acc(uh23, x89)
                    tr_k16 += Int32(1)
                # Close the K quarters of each output row within the quad.
                pg_lo += Float32(cute.arch.shuffle_sync_bfly(pg_lo, offset=1))
                pg_lo += Float32(cute.arch.shuffle_sync_bfly(pg_lo, offset=2))
                pg_hi += Float32(cute.arch.shuffle_sync_bfly(pg_hi, offset=1))
                pg_hi += Float32(cute.arch.shuffle_sync_bfly(pg_hi, offset=2))
                pu_lo += Float32(cute.arch.shuffle_sync_bfly(pu_lo, offset=1))
                pu_lo += Float32(cute.arch.shuffle_sync_bfly(pu_lo, offset=2))
                pu_hi += Float32(cute.arch.shuffle_sync_bfly(pu_hi, offset=1))
                pu_hi += Float32(cute.arch.shuffle_sync_bfly(pu_hi, offset=2))
                tr_n0 = Int32(2) * (lane >> Int32(3)) + ((lane >> Int32(2)) & Int32(1))
                tr_row_lo = tr_n16_local * Int32(16) + tr_n0
                tr_row_hi = tr_row_lo + Int32(8)
                tr_leader = (lane & Int32(3)) == Int32(0)
                # Two-phase K-half merge through the staging tile, then the
                # merged raw projections (alpha applied) land in
                # trellis_red[[0:i), [i:2i)).
                if tr_khalf == Int32(1) and tr_leader:
                    trellis_red[tr_row_lo] = pg_lo
                    trellis_red[tr_row_hi] = pg_hi
                    trellis_red[Int32(cfg.i_chunk) + tr_row_lo] = pu_lo
                    trellis_red[Int32(cfg.i_chunk) + tr_row_hi] = pu_hi
                cute.arch.sync_threads()
                if cutlass.const_expr(self.trellis_ksplit > 1):
                    # K-split merge: this CTA holds only its K16 range's
                    # partial sums, so keep them raw (alpha waits for the
                    # full sum), reduce them into the task's global scratch
                    # block, and let the last-arriving CTA read the merged
                    # values back, restore the scratch to zero, and run the
                    # boundary.
                    if tr_khalf == Int32(0) and tr_leader:
                        trellis_red[tr_row_lo] = trellis_red[tr_row_lo] + pg_lo
                        trellis_red[tr_row_hi] = trellis_red[tr_row_hi] + pg_hi
                        trellis_red[Int32(cfg.i_chunk) + tr_row_lo] = (
                            trellis_red[Int32(cfg.i_chunk) + tr_row_lo] + pu_lo
                        )
                        trellis_red[Int32(cfg.i_chunk) + tr_row_hi] = (
                            trellis_red[Int32(cfg.i_chunk) + tr_row_hi] + pu_hi
                        )
                    cute.arch.sync_threads()
                    tr_task_scr = route_idx * Int32(cfg.fc1_chunks) + chunk_idx
                    tr_scr_word = (
                        m_val * Int32(cfg.inter_u32)
                        + tr_task_scr * Int32(2 * cfg.i_chunk)
                        + tidx
                    )
                    if tidx < Int32(2 * cfg.i_chunk):
                        red_add_global_f32(
                            get_ptr_as_int64(intermediate, tr_scr_word),
                            Float32(trellis_red[tidx]),
                        )
                    threadfence()
                    cute.arch.sync_threads()
                    tr_cnt_word = (
                        m_val
                        * Int32(
                            cfg.inter_u32
                            + cfg.num_topk * cfg.fc1_chunks * 2 * cfg.i_chunk
                        )
                        + tr_task_scr
                    )
                    if tidx == Int32(0):
                        arrived = atomic_add_global_i32(
                            get_ptr_as_int64(intermediate, tr_cnt_word),
                            Int32(1),
                        )
                        tr_flag = Float32(0.0)
                        if arrived == Int32(self.trellis_ksplit - 1):
                            tr_flag = Float32(1.0)
                        reduce_scratch[0] = tr_flag
                    cute.arch.sync_threads()
                    tr_final = Int32(0)
                    if Float32(reduce_scratch[0]) > Float32(0.5):
                        tr_final = Int32(1)
                    if tr_final > Int32(0):
                        threadfence()
                        if tidx < Int32(2 * cfg.i_chunk):
                            tr_sum = ld_global_cg_f32(
                                get_ptr_as_int64(intermediate, tr_scr_word)
                            )
                            trellis_red[tidx] = alpha_fc1 * tr_sum
                            st_global_f32(
                                get_ptr_as_int64(intermediate, tr_scr_word),
                                Float32(0.0),
                            )
                        if tidx == Int32(0):
                            st_global_i32(
                                get_ptr_as_int64(intermediate, tr_cnt_word),
                                Int32(0),
                            )
                    cute.arch.sync_threads()
                else:
                    tr_final = Int32(1)
                    if tr_khalf == Int32(0) and tr_leader:
                        trellis_red[tr_row_lo] = alpha_fc1 * (
                            trellis_red[tr_row_lo] + pg_lo
                        )
                        trellis_red[tr_row_hi] = alpha_fc1 * (
                            trellis_red[tr_row_hi] + pg_hi
                        )
                        trellis_red[Int32(cfg.i_chunk) + tr_row_lo] = alpha_fc1 * (
                            trellis_red[Int32(cfg.i_chunk) + tr_row_lo] + pu_lo
                        )
                        trellis_red[Int32(cfg.i_chunk) + tr_row_hi] = alpha_fc1 * (
                            trellis_red[Int32(cfg.i_chunk) + tr_row_hi] + pu_hi
                        )
                    cute.arch.sync_threads()
                if tr_final > Int32(0) and warp_id == Int32(0):
                    # H128 activation boundary (ordinary or intermediate Hadamard), then
                    # per-32 a8 quantize-dequantize and the plain f16-pair
                    # intermediate store for the trellis FC2 arm.
                    tr_isz = Int32(cfg.n)
                    tr_col = i_chunk_off + lane * Int32(4)
                    if cutlass.const_expr(self.trellis_intermediate_hadamard):
                        # Intermediate-Hadamard interleaved boundary over the six-segment
                        # per-expert rotations: each 64-neuron block forms
                        # the pre window [g[a:a+32], u[a:a+32], g[a+32:],
                        # u[a+32:]], then H128 -> U_A -> H128 -> presign ->
                        # pairwise gated activation; a warp re-gather closes
                        # the interleave and U_B -> H128 -> down scale ->
                        # H128 lands the chunk. Index formulas mirror the
                        # dynamic-kernel intermediate-Hadamard epilogue.
                        tr_rot6 = eid * (Int32(6) * tr_isz)
                        tr_chunk = lane >> Int32(3)
                        tr_chunk_lane = lane & Int32(7)
                        tr_slot = tr_chunk & Int32(1)
                        aa0 = Float32(0.0)
                        aa1 = Float32(0.0)
                        bb0 = Float32(0.0)
                        bb1 = Float32(0.0)
                        for _pb in cutlass.range_constexpr(2):
                            tr_ci = (
                                Int32(_pb * 64)
                                + ((tr_chunk >> Int32(1)) << Int32(5))
                                + tr_chunk_lane * Int32(4)
                            )
                            tr_src = tr_slot * Int32(cfg.i_chunk) + tr_ci
                            p0 = Float32(trellis_red[tr_src])
                            p1 = Float32(trellis_red[tr_src + Int32(1)])
                            p2 = Float32(trellis_red[tr_src + Int32(2)])
                            p3 = Float32(trellis_red[tr_src + Int32(3)])
                            h0, h1, h2, h3 = _w4a8_had128_quad(p0, p1, p2, p3, lane)
                            tr_scale = tr_rot6 + tr_slot * tr_isz + i_chunk_off + tr_ci
                            h0 = h0 * Float32(trellis_rotations[tr_scale])
                            h1 = h1 * Float32(trellis_rotations[tr_scale + Int32(1)])
                            h2 = h2 * Float32(trellis_rotations[tr_scale + Int32(2)])
                            h3 = h3 * Float32(trellis_rotations[tr_scale + Int32(3)])
                            h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, lane)
                            tr_sign = (
                                tr_rot6
                                + Int32(3) * tr_isz
                                + i_chunk_off
                                + i_chunk_off
                                + Int32(_pb * 128)
                                + lane * Int32(4)
                            )
                            h0 = h0 * Float32(trellis_rotations[tr_sign])
                            h1 = h1 * Float32(trellis_rotations[tr_sign + Int32(1)])
                            h2 = h2 * Float32(trellis_rotations[tr_sign + Int32(2)])
                            h3 = h3 * Float32(trellis_rotations[tr_sign + Int32(3)])
                            s0 = self._trellis_gated_value(h0, h1)
                            s1 = self._trellis_gated_value(h2, h3)
                            if cutlass.const_expr(_pb == 0):
                                aa0 = s0
                                aa1 = s1
                            else:
                                bb0 = s0
                                bb1 = s1
                        # Re-gather: lane owns h positions lane*4..+3 of the
                        # chunk; window 0 pairs live two-per-lane on lanes
                        # 0..31 (aa), window 1 on the same lanes (bb).
                        src0 = (lane & Int32(15)) << Int32(1)
                        src1 = src0 + Int32(1)
                        av0 = Float32(cute.arch.shuffle_sync(aa0, src0))
                        av1 = Float32(cute.arch.shuffle_sync(aa1, src0))
                        av2 = Float32(cute.arch.shuffle_sync(aa0, src1))
                        av3 = Float32(cute.arch.shuffle_sync(aa1, src1))
                        bv0 = Float32(cute.arch.shuffle_sync(bb0, src0))
                        bv1 = Float32(cute.arch.shuffle_sync(bb1, src0))
                        bv2 = Float32(cute.arch.shuffle_sync(bb0, src1))
                        bv3 = Float32(cute.arch.shuffle_sync(bb1, src1))
                        v0 = av0
                        v1 = av1
                        v2 = av2
                        v3 = av3
                        if lane >= Int32(16):
                            v0 = bv0
                            v1 = bv1
                            v2 = bv2
                            v3 = bv3
                        tr_ub = tr_rot6 + Int32(5) * tr_isz + tr_col
                        v0 = v0 * Float32(trellis_rotations[tr_ub])
                        v1 = v1 * Float32(trellis_rotations[tr_ub + Int32(1)])
                        v2 = v2 * Float32(trellis_rotations[tr_ub + Int32(2)])
                        v3 = v3 * Float32(trellis_rotations[tr_ub + Int32(3)])
                        v0, v1, v2, v3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                        tr_dn = tr_rot6 + Int32(2) * tr_isz + tr_col
                        v0 = v0 * Float32(trellis_rotations[tr_dn])
                        v1 = v1 * Float32(trellis_rotations[tr_dn + Int32(1)])
                        v2 = v2 * Float32(trellis_rotations[tr_dn + Int32(2)])
                        v3 = v3 * Float32(trellis_rotations[tr_dn + Int32(3)])
                        o0, o1, o2, o3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                    else:
                        tr_rot = eid * (Int32(3) * tr_isz) + tr_col
                        bg0 = Float32(trellis_red[lane * Int32(4)])
                        bg1 = Float32(trellis_red[lane * Int32(4) + Int32(1)])
                        bg2 = Float32(trellis_red[lane * Int32(4) + Int32(2)])
                        bg3 = Float32(trellis_red[lane * Int32(4) + Int32(3)])
                        bu0 = Float32(trellis_red[Int32(cfg.i_chunk) + lane * Int32(4)])
                        bu1 = Float32(
                            trellis_red[Int32(cfg.i_chunk) + lane * Int32(4) + Int32(1)]
                        )
                        bu2 = Float32(
                            trellis_red[Int32(cfg.i_chunk) + lane * Int32(4) + Int32(2)]
                        )
                        bu3 = Float32(
                            trellis_red[Int32(cfg.i_chunk) + lane * Int32(4) + Int32(3)]
                        )
                        hg0, hg1, hg2, hg3 = _w4a8_had128_quad(bg0, bg1, bg2, bg3, lane)
                        hu0, hu1, hu2, hu3 = _w4a8_had128_quad(bu0, bu1, bu2, bu3, lane)
                        rg0 = Float32(trellis_rotations[tr_rot])
                        rg1 = Float32(trellis_rotations[tr_rot + Int32(1)])
                        rg2 = Float32(trellis_rotations[tr_rot + Int32(2)])
                        rg3 = Float32(trellis_rotations[tr_rot + Int32(3)])
                        ru0 = Float32(trellis_rotations[tr_rot + tr_isz])
                        ru1 = Float32(trellis_rotations[tr_rot + tr_isz + Int32(1)])
                        ru2 = Float32(trellis_rotations[tr_rot + tr_isz + Int32(2)])
                        ru3 = Float32(trellis_rotations[tr_rot + tr_isz + Int32(3)])
                        sd0 = Float32(trellis_rotations[tr_rot + Int32(2) * tr_isz])
                        sd1 = Float32(
                            trellis_rotations[tr_rot + Int32(2) * tr_isz + Int32(1)]
                        )
                        sd2 = Float32(
                            trellis_rotations[tr_rot + Int32(2) * tr_isz + Int32(2)]
                        )
                        sd3 = Float32(
                            trellis_rotations[tr_rot + Int32(2) * tr_isz + Int32(3)]
                        )
                        a0 = self._trellis_gated_value(hg0 * rg0, hu0 * ru0) * sd0
                        a1 = self._trellis_gated_value(hg1 * rg1, hu1 * ru1) * sd1
                        a2 = self._trellis_gated_value(hg2 * rg2, hu2 * ru2) * sd2
                        a3 = self._trellis_gated_value(hg3 * rg3, hu3 * ru3) * sd3
                        o0, o1, o2, o3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                    # Per-32 UE8M0 amax across the octet owning each block.
                    blk_peak = fmax_f32(
                        fmax_f32(fmax_f32(o0, -o0), fmax_f32(o1, -o1)),
                        fmax_f32(fmax_f32(o2, -o2), fmax_f32(o3, -o3)),
                    )
                    for _st in cutlass.range_constexpr(3):
                        peer = Float32(
                            cute.arch.shuffle_sync_bfly(blk_peak, offset=1 << _st)
                        )
                        blk_peak = fmax_f32(blk_peak, peer)
                    scale32, inv32 = mx_scale_from_amax32(blk_peak)
                    f0, f1 = quant_dequant_e4m3_2(o0, o1, inv32, scale32)
                    f2, f3 = quant_dequant_e4m3_2(o2, o3, inv32, scale32)
                    tr_word = (
                        t * Int32(cfg.inter_u32)
                        + k_idx * Int32(cfg.n // 2)
                        + (i_chunk_off >> Int32(1))
                        + lane * Int32(2)
                    )
                    intermediate[tr_word] = pack_f32x2_to_f16x2(f0, f1)
                    intermediate[tr_word + Int32(1)] = pack_f32x2_to_f16x2(f2, f3)
                cute.arch.sync_threads()
            if cutlass.const_expr(not self.weight_layout_trellis256):
                # ---- FC1 weight load + dot product ----
                ebase_w = Int64(eid) * Int64(cfg.two_n) * Int64(cfg.k_half)
                ebase_sf = Int64(eid) * Int64(cfg.w1_sf_rows * cfg.w1_sf_cols)
                e8m0_w1_n_cols = _align_up(cfg.two_n, 64)
                ebase_sf_packed = Int64(eid) * Int64((cfg.k_dim // 32) * e8m0_w1_n_cols)
                ebase_sf_packed_e4m3 = Int64(eid) * Int64(
                    (cfg.k_dim // 16) * _align_up(cfg.two_n, 64)
                )
                thread_byte_off = Int64(lane) * Int64(cfg.k_half // 32)
                xh_buf_base = Int32(0)
                if cutlass.const_expr(cfg.k_segments == 2):
                    xh_buf_base = buf_idx * Int32(cfg.smem_xh_size)
                lane_seg_base = lane * Int32(cfg.k_segments)
                lane_pad_base = lane_seg_base // Int32(8)
                xh_base_t = (
                    xh_buf_base
                    + lane_seg_base * Int32(_BLOCK_SIZE // 2)
                    + lane_pad_base
                )

                # The FC1 activation lives in smem with a lane-segmented, padded
                # layout that depends only on the lane (and input token), not on the
                # FC1 output row. The k_segments==8 gated path computes
                # rows_per_warp_fc1 (=4) output rows per warp, and each row's eight
                # paired fp4_dot8 calls re-read the SAME 64 activation words from
                # smem. Hoist those reads ONCE per warp-task into registers so the
                # per-row dots consume them from register, removing 3x of the smem
                # activation traffic on the issue-bound decode loop. Scoped to the
                # k_segments==8 aligned gated path (the TP=2 DeepSeek-V4-Flash shape);
                # every other FC1 variant keeps reading from smem unchanged.
                hoist_xh = cutlass.const_expr(
                    cfg.k_segments_aligned and cfg.k_segments == 8 and self.is_gated
                )
                if cutlass.const_expr(hoist_xh):
                    xa0 = Uint32(smem_xh[xh_base_t + Int32(0)])
                    xa1 = Uint32(smem_xh[xh_base_t + Int32(1)])
                    xa2 = Uint32(smem_xh[xh_base_t + Int32(2)])
                    xa3 = Uint32(smem_xh[xh_base_t + Int32(3)])
                    xa4 = Uint32(smem_xh[xh_base_t + Int32(4)])
                    xa5 = Uint32(smem_xh[xh_base_t + Int32(5)])
                    xa6 = Uint32(smem_xh[xh_base_t + Int32(6)])
                    xa7 = Uint32(smem_xh[xh_base_t + Int32(7)])
                    xa8 = Uint32(smem_xh[xh_base_t + Int32(8)])
                    xa9 = Uint32(smem_xh[xh_base_t + Int32(9)])
                    xa10 = Uint32(smem_xh[xh_base_t + Int32(10)])
                    xa11 = Uint32(smem_xh[xh_base_t + Int32(11)])
                    xa12 = Uint32(smem_xh[xh_base_t + Int32(12)])
                    xa13 = Uint32(smem_xh[xh_base_t + Int32(13)])
                    xa14 = Uint32(smem_xh[xh_base_t + Int32(14)])
                    xa15 = Uint32(smem_xh[xh_base_t + Int32(15)])
                    xa16 = Uint32(smem_xh[xh_base_t + Int32(16)])
                    xa17 = Uint32(smem_xh[xh_base_t + Int32(17)])
                    xa18 = Uint32(smem_xh[xh_base_t + Int32(18)])
                    xa19 = Uint32(smem_xh[xh_base_t + Int32(19)])
                    xa20 = Uint32(smem_xh[xh_base_t + Int32(20)])
                    xa21 = Uint32(smem_xh[xh_base_t + Int32(21)])
                    xa22 = Uint32(smem_xh[xh_base_t + Int32(22)])
                    xa23 = Uint32(smem_xh[xh_base_t + Int32(23)])
                    xa24 = Uint32(smem_xh[xh_base_t + Int32(24)])
                    xa25 = Uint32(smem_xh[xh_base_t + Int32(25)])
                    xa26 = Uint32(smem_xh[xh_base_t + Int32(26)])
                    xa27 = Uint32(smem_xh[xh_base_t + Int32(27)])
                    xa28 = Uint32(smem_xh[xh_base_t + Int32(28)])
                    xa29 = Uint32(smem_xh[xh_base_t + Int32(29)])
                    xa30 = Uint32(smem_xh[xh_base_t + Int32(30)])
                    xa31 = Uint32(smem_xh[xh_base_t + Int32(31)])
                    xa32 = Uint32(smem_xh[xh_base_t + Int32(32)])
                    xa33 = Uint32(smem_xh[xh_base_t + Int32(33)])
                    xa34 = Uint32(smem_xh[xh_base_t + Int32(34)])
                    xa35 = Uint32(smem_xh[xh_base_t + Int32(35)])
                    xa36 = Uint32(smem_xh[xh_base_t + Int32(36)])
                    xa37 = Uint32(smem_xh[xh_base_t + Int32(37)])
                    xa38 = Uint32(smem_xh[xh_base_t + Int32(38)])
                    xa39 = Uint32(smem_xh[xh_base_t + Int32(39)])
                    xa40 = Uint32(smem_xh[xh_base_t + Int32(40)])
                    xa41 = Uint32(smem_xh[xh_base_t + Int32(41)])
                    xa42 = Uint32(smem_xh[xh_base_t + Int32(42)])
                    xa43 = Uint32(smem_xh[xh_base_t + Int32(43)])
                    xa44 = Uint32(smem_xh[xh_base_t + Int32(44)])
                    xa45 = Uint32(smem_xh[xh_base_t + Int32(45)])
                    xa46 = Uint32(smem_xh[xh_base_t + Int32(46)])
                    xa47 = Uint32(smem_xh[xh_base_t + Int32(47)])
                    xa48 = Uint32(smem_xh[xh_base_t + Int32(48)])
                    xa49 = Uint32(smem_xh[xh_base_t + Int32(49)])
                    xa50 = Uint32(smem_xh[xh_base_t + Int32(50)])
                    xa51 = Uint32(smem_xh[xh_base_t + Int32(51)])
                    xa52 = Uint32(smem_xh[xh_base_t + Int32(52)])
                    xa53 = Uint32(smem_xh[xh_base_t + Int32(53)])
                    xa54 = Uint32(smem_xh[xh_base_t + Int32(54)])
                    xa55 = Uint32(smem_xh[xh_base_t + Int32(55)])
                    xa56 = Uint32(smem_xh[xh_base_t + Int32(56)])
                    xa57 = Uint32(smem_xh[xh_base_t + Int32(57)])
                    xa58 = Uint32(smem_xh[xh_base_t + Int32(58)])
                    xa59 = Uint32(smem_xh[xh_base_t + Int32(59)])
                    xa60 = Uint32(smem_xh[xh_base_t + Int32(60)])
                    xa61 = Uint32(smem_xh[xh_base_t + Int32(61)])
                    xa62 = Uint32(smem_xh[xh_base_t + Int32(62)])
                    xa63 = Uint32(smem_xh[xh_base_t + Int32(63)])

                for r_iter in cutlass.range_constexpr(cfg.rows_per_warp_fc1):
                    i_local = warp_id * Int32(cfg.rows_per_warp_fc1) + Int32(r_iter)
                    i = i_chunk_off + i_local

                    if cutlass.const_expr(self.is_gated):
                        # Physical FC1-half rows for output channel i. "w13" (up_gate)
                        # keeps up in the first half; "w31" (gate_up) swaps them.
                        if cutlass.const_expr(self.w13_gate_first):
                            row_u = Int32(cfg.n) + i
                            row_g = i
                        else:
                            row_u = i
                            row_g = Int32(cfg.n) + i
                        up_byte_addr = (
                            w1_base_addr
                            + ebase_w
                            + Int64(row_u) * Int64(cfg.k_half)
                            + thread_byte_off
                        )
                        rb_u = row_u >> Int32(7)
                        mode_a_u = (row_u >> Int32(5)) & Int32(3)
                        mode_32_u = row_u & Int32(31)
                        bsf_base_u = Int64(rb_u) * Int64(cfg.w1_sf_cols * 128) + Int64(
                            mode_32_u * Int32(16) + mode_a_u * Int32(4)
                        )
                        rb_g = row_g >> Int32(7)
                        mode_a_g = (row_g >> Int32(5)) & Int32(3)
                        mode_32_g = row_g & Int32(31)
                        bsf_base_g = Int64(rb_g) * Int64(cfg.w1_sf_cols * 128) + Int64(
                            mode_32_g * Int32(16) + mode_a_g * Int32(4)
                        )
                        scale_row_u = row_u
                        scale_row_g = row_g
                        if cutlass.const_expr(
                            self.w4a16_packed_scales and (not self.w13_gate_first)
                        ):
                            # Main W4A16 scales are packed in kernel-native gate/up
                            # order. ModelOpt "w13" weights remain up/gate, so only
                            # the scale rows need the half swap in the micro path.
                            scale_row_u = row_g
                            scale_row_g = row_u
                    else:
                        row_g = i
                        rb_g = row_g >> Int32(7)
                        mode_a_g = (row_g >> Int32(5)) & Int32(3)
                        mode_32_g = row_g & Int32(31)
                        bsf_base_g = Int64(rb_g) * Int64(cfg.w1_sf_cols * 128) + Int64(
                            mode_32_g * Int32(16) + mode_a_g * Int32(4)
                        )
                        scale_row_g = row_g
                    scale_col_g = Int32(0)
                    if cutlass.const_expr(self.w4a16_packed_scales):
                        scale_col_g = self._packed_e4m3_scale_col(scale_row_g)
                    if cutlass.const_expr(self.is_gated):
                        scale_col_u = Int32(0)
                        if cutlass.const_expr(self.w4a16_packed_scales):
                            scale_col_u = self._packed_e4m3_scale_col(scale_row_u)
                    gate_byte_addr = (
                        w1_base_addr
                        + ebase_w
                        + Int64(row_g) * Int64(cfg.k_half)
                        + thread_byte_off
                    )
                    col_blk_off = Int64(lane) * Int64((cfg.k_segments // 4) * 512)

                    if cutlass.const_expr(
                        cfg.k_segments_aligned and cfg.k_segments == 8
                    ):
                        if cutlass.const_expr(self.is_gated):
                            uw_a0, uw_a1, uw_a2, uw_a3 = self._load_weight_v4(
                                up_byte_addr, w1_base_addr, w1s_base_addr
                            )
                            uw_b0, uw_b1, uw_b2, uw_b3 = self._load_weight_v4(
                                up_byte_addr + Int64(16), w1_base_addr, w1s_base_addr
                            )
                            uw_c0, uw_c1, uw_c2, uw_c3 = self._load_weight_v4(
                                up_byte_addr + Int64(32), w1_base_addr, w1s_base_addr
                            )
                            uw_d0, uw_d1, uw_d2, uw_d3 = self._load_weight_v4(
                                up_byte_addr + Int64(48), w1_base_addr, w1s_base_addr
                            )

                            if cutlass.const_expr(self.scale_format_e8m0_k32):
                                kbb = (lane * Int32(cfg.k_segments)) >> Int32(1)
                                nc1 = Int32(e8m0_w1_n_cols)
                                u_k0 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb + Int32(0),
                                    row_u,
                                    nc1,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k1 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb + Int32(1),
                                    row_u,
                                    nc1,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k2 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb + Int32(2),
                                    row_u,
                                    nc1,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k3 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb + Int32(3),
                                    row_u,
                                    nc1,
                                    Int32(cfg.k_dim // 32),
                                )
                                sf_u0 = u_k0
                                sf_u1 = u_k0
                                sf_u2 = u_k1
                                sf_u3 = u_k1
                                sf_u4 = u_k2
                                sf_u5 = u_k2
                                sf_u6 = u_k3
                                sf_u7 = u_k3
                            elif cutlass.const_expr(self.w4a16_packed_scales):
                                k16_u = lane * Int32(cfg.k_segments)
                                sf_u0 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(0),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u1 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(1),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u2 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(2),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u3 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(3),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u4 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(4),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u5 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(5),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u6 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(6),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u7 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(7),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                            else:
                                bsf_addr_u_a = (
                                    w1s_base_addr + ebase_sf + bsf_base_u + col_blk_off
                                )
                                bsf_addr_u_b = bsf_addr_u_a + Int64(512)
                                sf_u0, sf_u1, sf_u2, sf_u3 = self._scale_word_to_f32x4(
                                    self._load_scale_word(
                                        bsf_addr_u_a,
                                        w1s_base_addr,
                                        cfg.k_dim,
                                        cfg.two_n,
                                    )
                                )
                                sf_u4, sf_u5, sf_u6, sf_u7 = self._scale_word_to_f32x4(
                                    self._load_scale_word(
                                        bsf_addr_u_b,
                                        w1s_base_addr,
                                        cfg.k_dim,
                                        cfg.two_n,
                                    )
                                )

                        gw_a0, gw_a1, gw_a2, gw_a3 = self._load_weight_v4(
                            gate_byte_addr, w1_base_addr, w1s_base_addr
                        )
                        gw_b0, gw_b1, gw_b2, gw_b3 = self._load_weight_v4(
                            gate_byte_addr + Int64(16), w1_base_addr, w1s_base_addr
                        )
                        gw_c0, gw_c1, gw_c2, gw_c3 = self._load_weight_v4(
                            gate_byte_addr + Int64(32), w1_base_addr, w1s_base_addr
                        )
                        gw_d0, gw_d1, gw_d2, gw_d3 = self._load_weight_v4(
                            gate_byte_addr + Int64(48), w1_base_addr, w1s_base_addr
                        )

                        if cutlass.const_expr(self.scale_format_e8m0_k32):
                            kbbg = (lane * Int32(cfg.k_segments)) >> Int32(1)
                            nc1g = Int32(e8m0_w1_n_cols)
                            g_k0 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbbg + Int32(0),
                                row_g,
                                nc1g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k1 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbbg + Int32(1),
                                row_g,
                                nc1g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k2 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbbg + Int32(2),
                                row_g,
                                nc1g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k3 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbbg + Int32(3),
                                row_g,
                                nc1g,
                                Int32(cfg.k_dim // 32),
                            )
                            sf_g0 = g_k0
                            sf_g1 = g_k0
                            sf_g2 = g_k1
                            sf_g3 = g_k1
                            sf_g4 = g_k2
                            sf_g5 = g_k2
                            sf_g6 = g_k3
                            sf_g7 = g_k3
                        elif cutlass.const_expr(self.w4a16_packed_scales):
                            k16_g = lane * Int32(cfg.k_segments)
                            sf_g0 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(0),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g1 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(1),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g2 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(2),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g3 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(3),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g4 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(4),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g5 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(5),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g6 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(6),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g7 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(7),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                        else:
                            bsf_addr_g_a = (
                                w1s_base_addr + ebase_sf + bsf_base_g + col_blk_off
                            )
                            bsf_addr_g_b = bsf_addr_g_a + Int64(512)
                            sf_g0, sf_g1, sf_g2, sf_g3 = self._scale_word_to_f32x4(
                                self._load_scale_word(
                                    bsf_addr_g_a, w1s_base_addr, cfg.k_dim, cfg.two_n
                                )
                            )
                            sf_g4, sf_g5, sf_g6, sf_g7 = self._scale_word_to_f32x4(
                                self._load_scale_word(
                                    bsf_addr_g_b, w1s_base_addr, cfg.k_dim, cfg.two_n
                                )
                            )

                        if cutlass.const_expr(not self.is_gated):
                            partial_gate = (
                                sf_g0
                                * self._block_dot_hfma2_for_math(
                                    gw_a0, gw_a1, smem_xh, xh_base_t + Int32(0)
                                )
                                + sf_g1
                                * self._block_dot_hfma2_for_math(
                                    gw_a2, gw_a3, smem_xh, xh_base_t + Int32(8)
                                )
                                + sf_g2
                                * self._block_dot_hfma2_for_math(
                                    gw_b0, gw_b1, smem_xh, xh_base_t + Int32(16)
                                )
                                + sf_g3
                                * self._block_dot_hfma2_for_math(
                                    gw_b2, gw_b3, smem_xh, xh_base_t + Int32(24)
                                )
                                + sf_g4
                                * self._block_dot_hfma2_for_math(
                                    gw_c0, gw_c1, smem_xh, xh_base_t + Int32(32)
                                )
                                + sf_g5
                                * self._block_dot_hfma2_for_math(
                                    gw_c2, gw_c3, smem_xh, xh_base_t + Int32(40)
                                )
                                + sf_g6
                                * self._block_dot_hfma2_for_math(
                                    gw_d0, gw_d1, smem_xh, xh_base_t + Int32(48)
                                )
                                + sf_g7
                                * self._block_dot_hfma2_for_math(
                                    gw_d2, gw_d3, smem_xh, xh_base_t + Int32(56)
                                )
                            )
                        elif cutlass.const_expr(self.is_gated):
                            dot_u0, dot_g0 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_a0,
                                uw_a1,
                                gw_a0,
                                gw_a1,
                                xa0,
                                xa1,
                                xa2,
                                xa3,
                                xa4,
                                xa5,
                                xa6,
                                xa7,
                            )
                            dot_u1, dot_g1 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_a2,
                                uw_a3,
                                gw_a2,
                                gw_a3,
                                xa8,
                                xa9,
                                xa10,
                                xa11,
                                xa12,
                                xa13,
                                xa14,
                                xa15,
                            )
                            dot_u2, dot_g2 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_b0,
                                uw_b1,
                                gw_b0,
                                gw_b1,
                                xa16,
                                xa17,
                                xa18,
                                xa19,
                                xa20,
                                xa21,
                                xa22,
                                xa23,
                            )
                            dot_u3, dot_g3 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_b2,
                                uw_b3,
                                gw_b2,
                                gw_b3,
                                xa24,
                                xa25,
                                xa26,
                                xa27,
                                xa28,
                                xa29,
                                xa30,
                                xa31,
                            )
                            dot_u4, dot_g4 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_c0,
                                uw_c1,
                                gw_c0,
                                gw_c1,
                                xa32,
                                xa33,
                                xa34,
                                xa35,
                                xa36,
                                xa37,
                                xa38,
                                xa39,
                            )
                            dot_u5, dot_g5 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_c2,
                                uw_c3,
                                gw_c2,
                                gw_c3,
                                xa40,
                                xa41,
                                xa42,
                                xa43,
                                xa44,
                                xa45,
                                xa46,
                                xa47,
                            )
                            dot_u6, dot_g6 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_d0,
                                uw_d1,
                                gw_d0,
                                gw_d1,
                                xa48,
                                xa49,
                                xa50,
                                xa51,
                                xa52,
                                xa53,
                                xa54,
                                xa55,
                            )
                            dot_u7, dot_g7 = self._block_dot_hfma2_pair_regs_for_math(
                                uw_d2,
                                uw_d3,
                                gw_d2,
                                gw_d3,
                                xa56,
                                xa57,
                                xa58,
                                xa59,
                                xa60,
                                xa61,
                                xa62,
                                xa63,
                            )
                            partial_up = (
                                sf_u0 * dot_u0
                                + sf_u1 * dot_u1
                                + sf_u2 * dot_u2
                                + sf_u3 * dot_u3
                                + sf_u4 * dot_u4
                                + sf_u5 * dot_u5
                                + sf_u6 * dot_u6
                                + sf_u7 * dot_u7
                            )
                            partial_gate = (
                                sf_g0 * dot_g0
                                + sf_g1 * dot_g1
                                + sf_g2 * dot_g2
                                + sf_g3 * dot_g3
                                + sf_g4 * dot_g4
                                + sf_g5 * dot_g5
                                + sf_g6 * dot_g6
                                + sf_g7 * dot_g7
                            )
                    elif cutlass.const_expr(
                        cfg.k_segments_aligned and cfg.k_segments == 6
                    ):
                        xh_off0 = Int32(0)
                        xh_off1 = Int32(8) + (
                            (lane_seg_base + Int32(1)) // Int32(8) - lane_pad_base
                        )
                        xh_off2 = Int32(16) + (
                            (lane_seg_base + Int32(2)) // Int32(8) - lane_pad_base
                        )
                        xh_off3 = Int32(24) + (
                            (lane_seg_base + Int32(3)) // Int32(8) - lane_pad_base
                        )
                        xh_off4 = Int32(32) + (
                            (lane_seg_base + Int32(4)) // Int32(8) - lane_pad_base
                        )
                        xh_off5 = Int32(40) + (
                            (lane_seg_base + Int32(5)) // Int32(8) - lane_pad_base
                        )

                        scale_pair_off = Int64(lane_seg_base // Int32(4)) * Int64(512)
                        scale_lane_mod = lane_seg_base % Int32(4)

                        if cutlass.const_expr(self.is_gated):
                            uw_a0, uw_a1, uw_a2, uw_a3 = self._load_weight_v4(
                                up_byte_addr, w1_base_addr, w1s_base_addr
                            )
                            uw_b0, uw_b1, uw_b2, uw_b3 = self._load_weight_v4(
                                up_byte_addr + Int64(16), w1_base_addr, w1s_base_addr
                            )
                            uw_c0, uw_c1, uw_c2, uw_c3 = self._load_weight_v4(
                                up_byte_addr + Int64(32), w1_base_addr, w1s_base_addr
                            )

                            sf_u0 = Float32(0.0)
                            sf_u1 = Float32(0.0)
                            sf_u2 = Float32(0.0)
                            sf_u3 = Float32(0.0)
                            sf_u4 = Float32(0.0)
                            sf_u5 = Float32(0.0)
                            if cutlass.const_expr(self.scale_format_e8m0_k32):
                                kbb_u = lane_seg_base >> Int32(1)
                                nc_u = Int32(e8m0_w1_n_cols)
                                u_k0 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(0),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k1 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(1),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k2 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(2),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                sf_u0 = u_k0
                                sf_u1 = u_k0
                                sf_u2 = u_k1
                                sf_u3 = u_k1
                                sf_u4 = u_k2
                                sf_u5 = u_k2
                            elif cutlass.const_expr(self.w4a16_packed_scales):
                                sf_u0 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base + Int32(0),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u1 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base + Int32(1),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u2 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base + Int32(2),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u3 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base + Int32(3),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u4 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base + Int32(4),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u5 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base + Int32(5),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                            else:
                                sf_word_u_a = self._load_scale_word(
                                    w1s_base_addr
                                    + ebase_sf
                                    + bsf_base_u
                                    + scale_pair_off,
                                    w1s_base_addr,
                                    cfg.k_dim,
                                    cfg.two_n,
                                )
                                sf_word_u_b = self._load_scale_word(
                                    w1s_base_addr
                                    + ebase_sf
                                    + bsf_base_u
                                    + scale_pair_off
                                    + Int64(512),
                                    w1s_base_addr,
                                    cfg.k_dim,
                                    cfg.two_n,
                                )
                                if scale_lane_mod == Int32(0):
                                    sf_u0 = self._scale_byte_to_f32(
                                        sf_word_u_a & Uint32(0xFF)
                                    )
                                    sf_u1 = self._scale_byte_to_f32(
                                        (sf_word_u_a >> Uint32(8)) & Uint32(0xFF)
                                    )
                                    sf_u2 = self._scale_byte_to_f32(
                                        (sf_word_u_a >> Uint32(16)) & Uint32(0xFF)
                                    )
                                    sf_u3 = self._scale_byte_to_f32(
                                        (sf_word_u_a >> Uint32(24)) & Uint32(0xFF)
                                    )
                                    sf_u4 = self._scale_byte_to_f32(
                                        sf_word_u_b & Uint32(0xFF)
                                    )
                                    sf_u5 = self._scale_byte_to_f32(
                                        (sf_word_u_b >> Uint32(8)) & Uint32(0xFF)
                                    )
                                else:
                                    sf_u0 = self._scale_byte_to_f32(
                                        (sf_word_u_a >> Uint32(16)) & Uint32(0xFF)
                                    )
                                    sf_u1 = self._scale_byte_to_f32(
                                        (sf_word_u_a >> Uint32(24)) & Uint32(0xFF)
                                    )
                                    sf_u2 = self._scale_byte_to_f32(
                                        sf_word_u_b & Uint32(0xFF)
                                    )
                                    sf_u3 = self._scale_byte_to_f32(
                                        (sf_word_u_b >> Uint32(8)) & Uint32(0xFF)
                                    )
                                    sf_u4 = self._scale_byte_to_f32(
                                        (sf_word_u_b >> Uint32(16)) & Uint32(0xFF)
                                    )
                                    sf_u5 = self._scale_byte_to_f32(
                                        (sf_word_u_b >> Uint32(24)) & Uint32(0xFF)
                                    )

                        gw_a0, gw_a1, gw_a2, gw_a3 = self._load_weight_v4(
                            gate_byte_addr, w1_base_addr, w1s_base_addr
                        )
                        gw_b0, gw_b1, gw_b2, gw_b3 = self._load_weight_v4(
                            gate_byte_addr + Int64(16), w1_base_addr, w1s_base_addr
                        )
                        gw_c0, gw_c1, gw_c2, gw_c3 = self._load_weight_v4(
                            gate_byte_addr + Int64(32), w1_base_addr, w1s_base_addr
                        )

                        sf_g0 = Float32(0.0)
                        sf_g1 = Float32(0.0)
                        sf_g2 = Float32(0.0)
                        sf_g3 = Float32(0.0)
                        sf_g4 = Float32(0.0)
                        sf_g5 = Float32(0.0)
                        if cutlass.const_expr(self.scale_format_e8m0_k32):
                            kbb_g = lane_seg_base >> Int32(1)
                            nc_g = Int32(e8m0_w1_n_cols)
                            g_k0 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(0),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k1 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(1),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k2 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(2),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            sf_g0 = g_k0
                            sf_g1 = g_k0
                            sf_g2 = g_k1
                            sf_g3 = g_k1
                            sf_g4 = g_k2
                            sf_g5 = g_k2
                        elif cutlass.const_expr(self.w4a16_packed_scales):
                            sf_g0 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                lane_seg_base + Int32(0),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g1 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                lane_seg_base + Int32(1),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g2 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                lane_seg_base + Int32(2),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g3 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                lane_seg_base + Int32(3),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g4 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                lane_seg_base + Int32(4),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g5 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                lane_seg_base + Int32(5),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                        else:
                            sf_word_g_a = self._load_scale_word(
                                w1s_base_addr + ebase_sf + bsf_base_g + scale_pair_off,
                                w1s_base_addr,
                                cfg.k_dim,
                                cfg.two_n,
                            )
                            sf_word_g_b = self._load_scale_word(
                                w1s_base_addr
                                + ebase_sf
                                + bsf_base_g
                                + scale_pair_off
                                + Int64(512),
                                w1s_base_addr,
                                cfg.k_dim,
                                cfg.two_n,
                            )
                            if scale_lane_mod == Int32(0):
                                sf_g0 = self._scale_byte_to_f32(
                                    sf_word_g_a & Uint32(0xFF)
                                )
                                sf_g1 = self._scale_byte_to_f32(
                                    (sf_word_g_a >> Uint32(8)) & Uint32(0xFF)
                                )
                                sf_g2 = self._scale_byte_to_f32(
                                    (sf_word_g_a >> Uint32(16)) & Uint32(0xFF)
                                )
                                sf_g3 = self._scale_byte_to_f32(
                                    (sf_word_g_a >> Uint32(24)) & Uint32(0xFF)
                                )
                                sf_g4 = self._scale_byte_to_f32(
                                    sf_word_g_b & Uint32(0xFF)
                                )
                                sf_g5 = self._scale_byte_to_f32(
                                    (sf_word_g_b >> Uint32(8)) & Uint32(0xFF)
                                )
                            else:
                                sf_g0 = self._scale_byte_to_f32(
                                    (sf_word_g_a >> Uint32(16)) & Uint32(0xFF)
                                )
                                sf_g1 = self._scale_byte_to_f32(
                                    (sf_word_g_a >> Uint32(24)) & Uint32(0xFF)
                                )
                                sf_g2 = self._scale_byte_to_f32(
                                    sf_word_g_b & Uint32(0xFF)
                                )
                                sf_g3 = self._scale_byte_to_f32(
                                    (sf_word_g_b >> Uint32(8)) & Uint32(0xFF)
                                )
                                sf_g4 = self._scale_byte_to_f32(
                                    (sf_word_g_b >> Uint32(16)) & Uint32(0xFF)
                                )
                                sf_g5 = self._scale_byte_to_f32(
                                    (sf_word_g_b >> Uint32(24)) & Uint32(0xFF)
                                )

                        if cutlass.const_expr(not self.is_gated):
                            partial_gate = (
                                sf_g0
                                * self._block_dot_hfma2_for_math(
                                    gw_a0, gw_a1, smem_xh, xh_base_t + xh_off0
                                )
                                + sf_g1
                                * self._block_dot_hfma2_for_math(
                                    gw_a2, gw_a3, smem_xh, xh_base_t + xh_off1
                                )
                                + sf_g2
                                * self._block_dot_hfma2_for_math(
                                    gw_b0, gw_b1, smem_xh, xh_base_t + xh_off2
                                )
                                + sf_g3
                                * self._block_dot_hfma2_for_math(
                                    gw_b2, gw_b3, smem_xh, xh_base_t + xh_off3
                                )
                                + sf_g4
                                * self._block_dot_hfma2_for_math(
                                    gw_c0, gw_c1, smem_xh, xh_base_t + xh_off4
                                )
                                + sf_g5
                                * self._block_dot_hfma2_for_math(
                                    gw_c2, gw_c3, smem_xh, xh_base_t + xh_off5
                                )
                            )
                        elif cutlass.const_expr(self.is_gated):
                            dot_u0, dot_g0 = self._block_dot_hfma2_pair_for_math(
                                uw_a0, uw_a1, gw_a0, gw_a1, smem_xh, xh_base_t + xh_off0
                            )
                            dot_u1, dot_g1 = self._block_dot_hfma2_pair_for_math(
                                uw_a2, uw_a3, gw_a2, gw_a3, smem_xh, xh_base_t + xh_off1
                            )
                            dot_u2, dot_g2 = self._block_dot_hfma2_pair_for_math(
                                uw_b0, uw_b1, gw_b0, gw_b1, smem_xh, xh_base_t + xh_off2
                            )
                            dot_u3, dot_g3 = self._block_dot_hfma2_pair_for_math(
                                uw_b2, uw_b3, gw_b2, gw_b3, smem_xh, xh_base_t + xh_off3
                            )
                            dot_u4, dot_g4 = self._block_dot_hfma2_pair_for_math(
                                uw_c0, uw_c1, gw_c0, gw_c1, smem_xh, xh_base_t + xh_off4
                            )
                            dot_u5, dot_g5 = self._block_dot_hfma2_pair_for_math(
                                uw_c2, uw_c3, gw_c2, gw_c3, smem_xh, xh_base_t + xh_off5
                            )
                            partial_up = (
                                sf_u0 * dot_u0
                                + sf_u1 * dot_u1
                                + sf_u2 * dot_u2
                                + sf_u3 * dot_u3
                                + sf_u4 * dot_u4
                                + sf_u5 * dot_u5
                            )
                            partial_gate = (
                                sf_g0 * dot_g0
                                + sf_g1 * dot_g1
                                + sf_g2 * dot_g2
                                + sf_g3 * dot_g3
                                + sf_g4 * dot_g4
                                + sf_g5 * dot_g5
                            )
                    elif cutlass.const_expr(
                        cfg.k_segments_aligned and cfg.k_segments == 12
                    ):
                        xh_off0 = Int32(0)
                        xh_off1 = Int32(8) + (
                            (lane_seg_base + Int32(1)) // Int32(8) - lane_pad_base
                        )
                        xh_off2 = Int32(16) + (
                            (lane_seg_base + Int32(2)) // Int32(8) - lane_pad_base
                        )
                        xh_off3 = Int32(24) + (
                            (lane_seg_base + Int32(3)) // Int32(8) - lane_pad_base
                        )
                        xh_off4 = Int32(32) + (
                            (lane_seg_base + Int32(4)) // Int32(8) - lane_pad_base
                        )
                        xh_off5 = Int32(40) + (
                            (lane_seg_base + Int32(5)) // Int32(8) - lane_pad_base
                        )
                        xh_off6 = Int32(48) + (
                            (lane_seg_base + Int32(6)) // Int32(8) - lane_pad_base
                        )
                        xh_off7 = Int32(56) + (
                            (lane_seg_base + Int32(7)) // Int32(8) - lane_pad_base
                        )
                        xh_off8 = Int32(64) + (
                            (lane_seg_base + Int32(8)) // Int32(8) - lane_pad_base
                        )
                        xh_off9 = Int32(72) + (
                            (lane_seg_base + Int32(9)) // Int32(8) - lane_pad_base
                        )
                        xh_off10 = Int32(80) + (
                            (lane_seg_base + Int32(10)) // Int32(8) - lane_pad_base
                        )
                        xh_off11 = Int32(88) + (
                            (lane_seg_base + Int32(11)) // Int32(8) - lane_pad_base
                        )

                        if cutlass.const_expr(self.is_gated):
                            uw_a0, uw_a1, uw_a2, uw_a3 = self._load_weight_v4(
                                up_byte_addr, w1_base_addr, w1s_base_addr
                            )
                            uw_b0, uw_b1, uw_b2, uw_b3 = self._load_weight_v4(
                                up_byte_addr + Int64(16), w1_base_addr, w1s_base_addr
                            )
                            uw_c0, uw_c1, uw_c2, uw_c3 = self._load_weight_v4(
                                up_byte_addr + Int64(32), w1_base_addr, w1s_base_addr
                            )
                            uw_d0, uw_d1, uw_d2, uw_d3 = self._load_weight_v4(
                                up_byte_addr + Int64(48), w1_base_addr, w1s_base_addr
                            )
                            uw_e0, uw_e1, uw_e2, uw_e3 = self._load_weight_v4(
                                up_byte_addr + Int64(64), w1_base_addr, w1s_base_addr
                            )
                            uw_f0, uw_f1, uw_f2, uw_f3 = self._load_weight_v4(
                                up_byte_addr + Int64(80), w1_base_addr, w1s_base_addr
                            )

                            if cutlass.const_expr(self.scale_format_e8m0_k32):
                                kbb_u = (lane * Int32(cfg.k_segments)) >> Int32(1)
                                nc_u = Int32(e8m0_w1_n_cols)
                                u_k0 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(0),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k1 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(1),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k2 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(2),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k3 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(3),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k4 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(4),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                u_k5 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    kbb_u + Int32(5),
                                    row_u,
                                    nc_u,
                                    Int32(cfg.k_dim // 32),
                                )
                                sf_u0 = u_k0
                                sf_u1 = u_k0
                                sf_u2 = u_k1
                                sf_u3 = u_k1
                                sf_u4 = u_k2
                                sf_u5 = u_k2
                                sf_u6 = u_k3
                                sf_u7 = u_k3
                                sf_u8 = u_k4
                                sf_u9 = u_k4
                                sf_u10 = u_k5
                                sf_u11 = u_k5
                            elif cutlass.const_expr(self.w4a16_packed_scales):
                                k16_u = lane * Int32(cfg.k_segments)
                                sf_u0 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(0),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u1 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(1),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u2 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(2),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u3 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(3),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u4 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(4),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u5 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(5),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u6 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(6),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u7 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(7),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u8 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(8),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u9 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(9),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u10 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(10),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u11 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(11),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                            else:
                                bsf_addr_u_a = (
                                    w1s_base_addr + ebase_sf + bsf_base_u + col_blk_off
                                )
                                bsf_addr_u_b = bsf_addr_u_a + Int64(512)
                                bsf_addr_u_c = bsf_addr_u_a + Int64(1024)
                                sf_u0, sf_u1, sf_u2, sf_u3 = self._scale_word_to_f32x4(
                                    self._load_scale_word(
                                        bsf_addr_u_a,
                                        w1s_base_addr,
                                        cfg.k_dim,
                                        cfg.two_n,
                                    )
                                )
                                sf_u4, sf_u5, sf_u6, sf_u7 = self._scale_word_to_f32x4(
                                    self._load_scale_word(
                                        bsf_addr_u_b,
                                        w1s_base_addr,
                                        cfg.k_dim,
                                        cfg.two_n,
                                    )
                                )
                                sf_u8, sf_u9, sf_u10, sf_u11 = (
                                    self._scale_word_to_f32x4(
                                        self._load_scale_word(
                                            bsf_addr_u_c,
                                            w1s_base_addr,
                                            cfg.k_dim,
                                            cfg.two_n,
                                        )
                                    )
                                )

                        gw_a0, gw_a1, gw_a2, gw_a3 = self._load_weight_v4(
                            gate_byte_addr, w1_base_addr, w1s_base_addr
                        )
                        gw_b0, gw_b1, gw_b2, gw_b3 = self._load_weight_v4(
                            gate_byte_addr + Int64(16), w1_base_addr, w1s_base_addr
                        )
                        gw_c0, gw_c1, gw_c2, gw_c3 = self._load_weight_v4(
                            gate_byte_addr + Int64(32), w1_base_addr, w1s_base_addr
                        )
                        gw_d0, gw_d1, gw_d2, gw_d3 = self._load_weight_v4(
                            gate_byte_addr + Int64(48), w1_base_addr, w1s_base_addr
                        )
                        gw_e0, gw_e1, gw_e2, gw_e3 = self._load_weight_v4(
                            gate_byte_addr + Int64(64), w1_base_addr, w1s_base_addr
                        )
                        gw_f0, gw_f1, gw_f2, gw_f3 = self._load_weight_v4(
                            gate_byte_addr + Int64(80), w1_base_addr, w1s_base_addr
                        )

                        if cutlass.const_expr(self.scale_format_e8m0_k32):
                            kbb_g = (lane * Int32(cfg.k_segments)) >> Int32(1)
                            nc_g = Int32(e8m0_w1_n_cols)
                            g_k0 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(0),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k1 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(1),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k2 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(2),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k3 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(3),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k4 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(4),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            g_k5 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                kbb_g + Int32(5),
                                row_g,
                                nc_g,
                                Int32(cfg.k_dim // 32),
                            )
                            sf_g0 = g_k0
                            sf_g1 = g_k0
                            sf_g2 = g_k1
                            sf_g3 = g_k1
                            sf_g4 = g_k2
                            sf_g5 = g_k2
                            sf_g6 = g_k3
                            sf_g7 = g_k3
                            sf_g8 = g_k4
                            sf_g9 = g_k4
                            sf_g10 = g_k5
                            sf_g11 = g_k5
                        elif cutlass.const_expr(self.w4a16_packed_scales):
                            k16_g = lane * Int32(cfg.k_segments)
                            sf_g0 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(0),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g1 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(1),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g2 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(2),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g3 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(3),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g4 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(4),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g5 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(5),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g6 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(6),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g7 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(7),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g8 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(8),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g9 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(9),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g10 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(10),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g11 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(11),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                        else:
                            bsf_addr_g_a = (
                                w1s_base_addr + ebase_sf + bsf_base_g + col_blk_off
                            )
                            bsf_addr_g_b = bsf_addr_g_a + Int64(512)
                            bsf_addr_g_c = bsf_addr_g_a + Int64(1024)
                            sf_g0, sf_g1, sf_g2, sf_g3 = self._scale_word_to_f32x4(
                                self._load_scale_word(
                                    bsf_addr_g_a, w1s_base_addr, cfg.k_dim, cfg.two_n
                                )
                            )
                            sf_g4, sf_g5, sf_g6, sf_g7 = self._scale_word_to_f32x4(
                                self._load_scale_word(
                                    bsf_addr_g_b, w1s_base_addr, cfg.k_dim, cfg.two_n
                                )
                            )
                            sf_g8, sf_g9, sf_g10, sf_g11 = self._scale_word_to_f32x4(
                                self._load_scale_word(
                                    bsf_addr_g_c, w1s_base_addr, cfg.k_dim, cfg.two_n
                                )
                            )

                        if cutlass.const_expr(not self.is_gated):
                            partial_gate = (
                                sf_g0
                                * self._block_dot_hfma2_for_math(
                                    gw_a0, gw_a1, smem_xh, xh_base_t + xh_off0
                                )
                                + sf_g1
                                * self._block_dot_hfma2_for_math(
                                    gw_a2, gw_a3, smem_xh, xh_base_t + xh_off1
                                )
                                + sf_g2
                                * self._block_dot_hfma2_for_math(
                                    gw_b0, gw_b1, smem_xh, xh_base_t + xh_off2
                                )
                                + sf_g3
                                * self._block_dot_hfma2_for_math(
                                    gw_b2, gw_b3, smem_xh, xh_base_t + xh_off3
                                )
                                + sf_g4
                                * self._block_dot_hfma2_for_math(
                                    gw_c0, gw_c1, smem_xh, xh_base_t + xh_off4
                                )
                                + sf_g5
                                * self._block_dot_hfma2_for_math(
                                    gw_c2, gw_c3, smem_xh, xh_base_t + xh_off5
                                )
                                + sf_g6
                                * self._block_dot_hfma2_for_math(
                                    gw_d0, gw_d1, smem_xh, xh_base_t + xh_off6
                                )
                                + sf_g7
                                * self._block_dot_hfma2_for_math(
                                    gw_d2, gw_d3, smem_xh, xh_base_t + xh_off7
                                )
                                + sf_g8
                                * self._block_dot_hfma2_for_math(
                                    gw_e0, gw_e1, smem_xh, xh_base_t + xh_off8
                                )
                                + sf_g9
                                * self._block_dot_hfma2_for_math(
                                    gw_e2, gw_e3, smem_xh, xh_base_t + xh_off9
                                )
                                + sf_g10
                                * self._block_dot_hfma2_for_math(
                                    gw_f0, gw_f1, smem_xh, xh_base_t + xh_off10
                                )
                                + sf_g11
                                * self._block_dot_hfma2_for_math(
                                    gw_f2, gw_f3, smem_xh, xh_base_t + xh_off11
                                )
                            )
                        elif cutlass.const_expr(self.is_gated):
                            dot_u0, dot_g0 = self._block_dot_hfma2_pair_for_math(
                                uw_a0, uw_a1, gw_a0, gw_a1, smem_xh, xh_base_t + xh_off0
                            )
                            dot_u1, dot_g1 = self._block_dot_hfma2_pair_for_math(
                                uw_a2, uw_a3, gw_a2, gw_a3, smem_xh, xh_base_t + xh_off1
                            )
                            dot_u2, dot_g2 = self._block_dot_hfma2_pair_for_math(
                                uw_b0, uw_b1, gw_b0, gw_b1, smem_xh, xh_base_t + xh_off2
                            )
                            dot_u3, dot_g3 = self._block_dot_hfma2_pair_for_math(
                                uw_b2, uw_b3, gw_b2, gw_b3, smem_xh, xh_base_t + xh_off3
                            )
                            dot_u4, dot_g4 = self._block_dot_hfma2_pair_for_math(
                                uw_c0, uw_c1, gw_c0, gw_c1, smem_xh, xh_base_t + xh_off4
                            )
                            dot_u5, dot_g5 = self._block_dot_hfma2_pair_for_math(
                                uw_c2, uw_c3, gw_c2, gw_c3, smem_xh, xh_base_t + xh_off5
                            )
                            dot_u6, dot_g6 = self._block_dot_hfma2_pair_for_math(
                                uw_d0, uw_d1, gw_d0, gw_d1, smem_xh, xh_base_t + xh_off6
                            )
                            dot_u7, dot_g7 = self._block_dot_hfma2_pair_for_math(
                                uw_d2, uw_d3, gw_d2, gw_d3, smem_xh, xh_base_t + xh_off7
                            )
                            dot_u8, dot_g8 = self._block_dot_hfma2_pair_for_math(
                                uw_e0, uw_e1, gw_e0, gw_e1, smem_xh, xh_base_t + xh_off8
                            )
                            dot_u9, dot_g9 = self._block_dot_hfma2_pair_for_math(
                                uw_e2, uw_e3, gw_e2, gw_e3, smem_xh, xh_base_t + xh_off9
                            )
                            dot_u10, dot_g10 = self._block_dot_hfma2_pair_for_math(
                                uw_f0,
                                uw_f1,
                                gw_f0,
                                gw_f1,
                                smem_xh,
                                xh_base_t + xh_off10,
                            )
                            dot_u11, dot_g11 = self._block_dot_hfma2_pair_for_math(
                                uw_f2,
                                uw_f3,
                                gw_f2,
                                gw_f3,
                                smem_xh,
                                xh_base_t + xh_off11,
                            )
                            partial_up = (
                                sf_u0 * dot_u0
                                + sf_u1 * dot_u1
                                + sf_u2 * dot_u2
                                + sf_u3 * dot_u3
                                + sf_u4 * dot_u4
                                + sf_u5 * dot_u5
                                + sf_u6 * dot_u6
                                + sf_u7 * dot_u7
                                + sf_u8 * dot_u8
                                + sf_u9 * dot_u9
                                + sf_u10 * dot_u10
                                + sf_u11 * dot_u11
                            )
                            partial_gate = (
                                sf_g0 * dot_g0
                                + sf_g1 * dot_g1
                                + sf_g2 * dot_g2
                                + sf_g3 * dot_g3
                                + sf_g4 * dot_g4
                                + sf_g5 * dot_g5
                                + sf_g6 * dot_g6
                                + sf_g7 * dot_g7
                                + sf_g8 * dot_g8
                                + sf_g9 * dot_g9
                                + sf_g10 * dot_g10
                                + sf_g11 * dot_g11
                            )
                    elif cutlass.const_expr(
                        cfg.k_segments_aligned and cfg.k_segments == 2
                    ):
                        if cutlass.const_expr(self.is_gated):
                            uw_a0, uw_a1, uw_a2, uw_a3 = self._load_weight_v4(
                                up_byte_addr, w1_base_addr, w1s_base_addr
                            )
                        if cutlass.const_expr(self.nrv2):
                            gw_a0, gw_a1, gw_a2, gw_a3, sf_g = self._load_nrv2_v4_scale(
                                gate_byte_addr, w1_base_addr, w1s_base_addr
                            )
                        else:
                            gw_a0, gw_a1, gw_a2, gw_a3 = self._load_weight_v4(
                                gate_byte_addr, w1_base_addr, w1s_base_addr
                            )

                        col_blk_off_2 = Int64(lane // Int32(2)) * Int64(512)
                        sf_shift0 = Uint32((lane % Int32(2)) * Int32(16))
                        sf_shift1 = sf_shift0 + Uint32(8)

                        if cutlass.const_expr(self.is_gated):
                            if cutlass.const_expr(self.scale_format_e8m0_k32):
                                sf_u0 = self._ld_e8m0_scale(
                                    w1s_base_addr,
                                    ebase_sf_packed,
                                    lane,
                                    row_u,
                                    Int32(e8m0_w1_n_cols),
                                    Int32(cfg.k_dim // 32),
                                )
                                sf_u1 = sf_u0
                            elif cutlass.const_expr(self.w4a16_packed_scales):
                                k16_u = lane * Int32(2)
                                sf_u0 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(0),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                                sf_u1 = self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    k16_u + Int32(1),
                                    scale_col_u,
                                    Int32(cfg.two_n),
                                )
                            else:
                                sf_word_u = self._load_scale_word(
                                    w1s_base_addr
                                    + ebase_sf
                                    + bsf_base_u
                                    + col_blk_off_2,
                                    w1s_base_addr,
                                    cfg.k_dim,
                                    cfg.two_n,
                                )
                                sf_u0 = self._scale_byte_to_f32(
                                    (sf_word_u >> sf_shift0) & Uint32(0xFF)
                                )
                                sf_u1 = self._scale_byte_to_f32(
                                    (sf_word_u >> sf_shift1) & Uint32(0xFF)
                                )
                        if cutlass.const_expr(self.nrv2):
                            # Both G16 blocks use the same signed G128 scale.
                            sf_g0 = self._scale_byte_to_f32(sf_g & Uint32(127))
                            sf_g1 = sf_g0
                        elif cutlass.const_expr(self.scale_format_e8m0_k32):
                            sf_g0 = self._ld_e8m0_scale(
                                w1s_base_addr,
                                ebase_sf_packed,
                                lane,
                                row_g,
                                Int32(e8m0_w1_n_cols),
                                Int32(cfg.k_dim // 32),
                            )
                            sf_g1 = sf_g0
                        elif cutlass.const_expr(self.w4a16_packed_scales):
                            k16_g = lane * Int32(2)
                            sf_g0 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(0),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                            sf_g1 = self._ld_e4m3_packed_scale_col(
                                w1s_base_addr,
                                ebase_sf_packed_e4m3,
                                k16_g + Int32(1),
                                scale_col_g,
                                Int32(cfg.two_n),
                            )
                        else:
                            sf_word_g = self._load_scale_word(
                                w1s_base_addr + ebase_sf + bsf_base_g + col_blk_off_2,
                                w1s_base_addr,
                                cfg.k_dim,
                                cfg.two_n,
                            )
                            sf_g0 = self._scale_byte_to_f32(
                                (sf_word_g >> sf_shift0) & Uint32(0xFF)
                            )
                            sf_g1 = self._scale_byte_to_f32(
                                (sf_word_g >> sf_shift1) & Uint32(0xFF)
                            )

                        seg_blk0 = lane * Int32(2)
                        seg_blk1 = seg_blk0 + Int32(1)
                        xh_base0 = (
                            xh_buf_base + seg_blk0 * Int32(8) + seg_blk0 // Int32(8)
                        )
                        xh_base1 = (
                            xh_buf_base + seg_blk1 * Int32(8) + seg_blk1 // Int32(8)
                        )

                        if cutlass.const_expr(not self.is_gated):
                            dot_g0 = self._block_dot_hfma2_for_math(
                                gw_a0, gw_a1, smem_xh, xh_base0
                            )
                            dot_g1 = self._block_dot_hfma2_for_math(
                                gw_a2, gw_a3, smem_xh, xh_base1
                            )
                            partial_gate = sf_g0 * dot_g0 + sf_g1 * dot_g1
                        elif cutlass.const_expr(self.is_gated):
                            dot_u0a, dot_g0a = self._block_dot4_pair_for_math(
                                uw_a0, gw_a0, smem_xh, xh_base0
                            )
                            dot_u0b, dot_g0b = self._block_dot4_pair_for_math(
                                uw_a1, gw_a1, smem_xh, xh_base0 + Int32(4)
                            )
                            dot_u1a, dot_g1a = self._block_dot4_pair_for_math(
                                uw_a2, gw_a2, smem_xh, xh_base1
                            )
                            dot_u1b, dot_g1b = self._block_dot4_pair_for_math(
                                uw_a3, gw_a3, smem_xh, xh_base1 + Int32(4)
                            )
                            partial_up = sf_u0 * (dot_u0a + dot_u0b) + sf_u1 * (
                                dot_u1a + dot_u1b
                            )
                            partial_gate = sf_g0 * (dot_g0a + dot_g0b) + sf_g1 * (
                                dot_g1a + dot_g1b
                            )
                    elif cutlass.const_expr(
                        (not self.is_gated)
                        and (not cfg.k_segments_aligned)
                        and cfg.k_segments == 6
                        and cfg.k_blocks == 168
                    ):
                        tail_seg_count = Int32(6)
                        lane_seg_base_tail = lane * Int32(6)
                        if lane >= Int32(16):
                            if lane < Int32(24):
                                tail_seg_count = Int32(5)
                                lane_seg_base_tail = Int32(96) + (
                                    lane - Int32(16)
                                ) * Int32(5)
                            else:
                                tail_seg_count = Int32(4)
                                lane_seg_base_tail = Int32(136) + (
                                    lane - Int32(24)
                                ) * Int32(4)
                        lane_pad_base_tail = lane_seg_base_tail // Int32(8)
                        xh_base_tail = (
                            xh_buf_base
                            + lane_seg_base_tail * Int32(_BLOCK_SIZE // 2)
                            + lane_pad_base_tail
                        )
                        xh_off0 = Int32(0)
                        xh_off1 = Int32(8) + (
                            (lane_seg_base_tail + Int32(1)) // Int32(8)
                            - lane_pad_base_tail
                        )
                        xh_off2 = Int32(16) + (
                            (lane_seg_base_tail + Int32(2)) // Int32(8)
                            - lane_pad_base_tail
                        )
                        xh_off3 = Int32(24) + (
                            (lane_seg_base_tail + Int32(3)) // Int32(8)
                            - lane_pad_base_tail
                        )
                        xh_off4 = Int32(32) + (
                            (lane_seg_base_tail + Int32(4)) // Int32(8)
                            - lane_pad_base_tail
                        )
                        xh_off5 = Int32(40) + (
                            (lane_seg_base_tail + Int32(5)) // Int32(8)
                            - lane_pad_base_tail
                        )

                        gate_row_addr_u6 = (
                            w1_base_addr + ebase_w + Int64(row_g) * Int64(cfg.k_half)
                        )
                        lane_byte_base = Int64(lane_seg_base_tail) * Int64(
                            _BLOCK_SIZE // 2
                        )
                        gw_a0 = Uint32(0)
                        gw_a1 = Uint32(0)
                        gw_a2 = Uint32(0)
                        gw_a3 = Uint32(0)
                        gw_b0 = Uint32(0)
                        gw_b1 = Uint32(0)
                        gw_b2 = Uint32(0)
                        gw_b3 = Uint32(0)
                        gw_c0 = Uint32(0)
                        gw_c1 = Uint32(0)
                        gw_c2 = Uint32(0)
                        gw_c3 = Uint32(0)
                        if tail_seg_count == Int32(5):
                            gw_a0 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base,
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_a1 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(4),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_a2 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(8),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_a3 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(12),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_b0 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(16),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_b1 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(20),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_b2 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(24),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_b3 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(28),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_c0 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(32),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_c1 = self._load_weight_word(
                                gate_row_addr_u6 + lane_byte_base + Int64(36),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                        else:
                            gw_a0, gw_a1, gw_a2, gw_a3 = self._load_weight_v4(
                                gate_row_addr_u6 + lane_byte_base,
                                w1_base_addr,
                                w1s_base_addr,
                            )
                            gw_b0, gw_b1, gw_b2, gw_b3 = self._load_weight_v4(
                                gate_row_addr_u6 + lane_byte_base + Int64(16),
                                w1_base_addr,
                                w1s_base_addr,
                            )
                        if tail_seg_count == Int32(6):
                            gw_c0, gw_c1, gw_c2, gw_c3 = self._load_weight_v4(
                                gate_row_addr_u6 + lane_byte_base + Int64(32),
                                w1_base_addr,
                                w1s_base_addr,
                            )

                        scale_pair_off = Int64(lane_seg_base_tail // Int32(4)) * Int64(
                            512
                        )
                        scale_lane_mod = lane_seg_base_tail % Int32(4)
                        sf_g0 = Float32(0.0)
                        sf_g1 = Float32(0.0)
                        sf_g2 = Float32(0.0)
                        sf_g3 = Float32(0.0)
                        sf_g4 = Float32(0.0)
                        sf_g5 = Float32(0.0)
                        if cutlass.const_expr(self.w4a16_packed_scales):
                            sf_g0 = (
                                self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base_tail + Int32(0),
                                    scale_col_g,
                                    Int32(cfg.two_n),
                                )
                                if tail_seg_count > Int32(0)
                                else Float32(0.0)
                            )
                            sf_g1 = (
                                self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base_tail + Int32(1),
                                    scale_col_g,
                                    Int32(cfg.two_n),
                                )
                                if tail_seg_count > Int32(1)
                                else Float32(0.0)
                            )
                            sf_g2 = (
                                self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base_tail + Int32(2),
                                    scale_col_g,
                                    Int32(cfg.two_n),
                                )
                                if tail_seg_count > Int32(2)
                                else Float32(0.0)
                            )
                            sf_g3 = (
                                self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base_tail + Int32(3),
                                    scale_col_g,
                                    Int32(cfg.two_n),
                                )
                                if tail_seg_count > Int32(3)
                                else Float32(0.0)
                            )
                            sf_g4 = (
                                self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base_tail + Int32(4),
                                    scale_col_g,
                                    Int32(cfg.two_n),
                                )
                                if tail_seg_count > Int32(4)
                                else Float32(0.0)
                            )
                            sf_g5 = (
                                self._ld_e4m3_packed_scale_col(
                                    w1s_base_addr,
                                    ebase_sf_packed_e4m3,
                                    lane_seg_base_tail + Int32(5),
                                    scale_col_g,
                                    Int32(cfg.two_n),
                                )
                                if tail_seg_count > Int32(5)
                                else Float32(0.0)
                            )
                        else:
                            sf_word_g_a = self._load_scale_word(
                                w1s_base_addr + ebase_sf + bsf_base_g + scale_pair_off,
                                w1s_base_addr,
                                cfg.k_dim,
                                cfg.two_n,
                            )
                            sf_word_g_b = (
                                self._load_scale_word(
                                    w1s_base_addr
                                    + ebase_sf
                                    + bsf_base_g
                                    + scale_pair_off
                                    + Int64(512),
                                    w1s_base_addr,
                                    cfg.k_dim,
                                    cfg.two_n,
                                )
                                if tail_seg_count > Int32(4)
                                else Uint32(0)
                            )
                            sf_a0, sf_a1, sf_a2, sf_a3 = self._scale_word_to_f32x4(
                                sf_word_g_a
                            )
                            sf_b0, sf_b1, sf_b2, sf_b3 = self._scale_word_to_f32x4(
                                sf_word_g_b
                            )
                            if tail_seg_count == Int32(6):
                                if scale_lane_mod == Int32(0):
                                    sf_g0 = sf_a0
                                    sf_g1 = sf_a1
                                    sf_g2 = sf_a2
                                    sf_g3 = sf_a3
                                    sf_g4 = sf_b0
                                    sf_g5 = sf_b1
                                else:
                                    sf_g0 = sf_a2
                                    sf_g1 = sf_a3
                                    sf_g2 = sf_b0
                                    sf_g3 = sf_b1
                                    sf_g4 = sf_b2
                                    sf_g5 = sf_b3
                            elif tail_seg_count == Int32(5):
                                if scale_lane_mod == Int32(0):
                                    sf_g0 = sf_a0
                                    sf_g1 = sf_a1
                                    sf_g2 = sf_a2
                                    sf_g3 = sf_a3
                                    sf_g4 = sf_b0
                                elif scale_lane_mod == Int32(1):
                                    sf_g0 = sf_a1
                                    sf_g1 = sf_a2
                                    sf_g2 = sf_a3
                                    sf_g3 = sf_b0
                                    sf_g4 = sf_b1
                                elif scale_lane_mod == Int32(2):
                                    sf_g0 = sf_a2
                                    sf_g1 = sf_a3
                                    sf_g2 = sf_b0
                                    sf_g3 = sf_b1
                                    sf_g4 = sf_b2
                                else:
                                    sf_g0 = sf_a3
                                    sf_g1 = sf_b0
                                    sf_g2 = sf_b1
                                    sf_g3 = sf_b2
                                    sf_g4 = sf_b3
                            else:
                                sf_g0 = sf_a0
                                sf_g1 = sf_a1
                                sf_g2 = sf_a2
                                sf_g3 = sf_a3

                        partial_gate = Float32(0.0)
                        if tail_seg_count == Int32(6):
                            partial_gate = (
                                sf_g0
                                * self._block_dot_hfma2_for_math(
                                    gw_a0, gw_a1, smem_xh, xh_base_tail + xh_off0
                                )
                                + sf_g1
                                * self._block_dot_hfma2_for_math(
                                    gw_a2, gw_a3, smem_xh, xh_base_tail + xh_off1
                                )
                                + sf_g2
                                * self._block_dot_hfma2_for_math(
                                    gw_b0, gw_b1, smem_xh, xh_base_tail + xh_off2
                                )
                                + sf_g3
                                * self._block_dot_hfma2_for_math(
                                    gw_b2, gw_b3, smem_xh, xh_base_tail + xh_off3
                                )
                                + sf_g4
                                * self._block_dot_hfma2_for_math(
                                    gw_c0, gw_c1, smem_xh, xh_base_tail + xh_off4
                                )
                                + sf_g5
                                * self._block_dot_hfma2_for_math(
                                    gw_c2, gw_c3, smem_xh, xh_base_tail + xh_off5
                                )
                            )
                        elif tail_seg_count == Int32(5):
                            partial_gate = (
                                sf_g0
                                * self._block_dot_hfma2_for_math(
                                    gw_a0, gw_a1, smem_xh, xh_base_tail + xh_off0
                                )
                                + sf_g1
                                * self._block_dot_hfma2_for_math(
                                    gw_a2, gw_a3, smem_xh, xh_base_tail + xh_off1
                                )
                                + sf_g2
                                * self._block_dot_hfma2_for_math(
                                    gw_b0, gw_b1, smem_xh, xh_base_tail + xh_off2
                                )
                                + sf_g3
                                * self._block_dot_hfma2_for_math(
                                    gw_b2, gw_b3, smem_xh, xh_base_tail + xh_off3
                                )
                                + sf_g4
                                * self._block_dot_hfma2_for_math(
                                    gw_c0, gw_c1, smem_xh, xh_base_tail + xh_off4
                                )
                            )
                        else:
                            partial_gate = (
                                sf_g0
                                * self._block_dot_hfma2_for_math(
                                    gw_a0, gw_a1, smem_xh, xh_base_tail + xh_off0
                                )
                                + sf_g1
                                * self._block_dot_hfma2_for_math(
                                    gw_a2, gw_a3, smem_xh, xh_base_tail + xh_off1
                                )
                                + sf_g2
                                * self._block_dot_hfma2_for_math(
                                    gw_b0, gw_b1, smem_xh, xh_base_tail + xh_off2
                                )
                                + sf_g3
                                * self._block_dot_hfma2_for_math(
                                    gw_b2, gw_b3, smem_xh, xh_base_tail + xh_off3
                                )
                            )
                    else:
                        partial_up = Float32(0.0)
                        partial_gate = Float32(0.0)
                        if cutlass.const_expr(cfg.k_segments_aligned):
                            for seg in cutlass.range_constexpr(cfg.k_segments):
                                seg_byte_off = Int64(seg * (_BLOCK_SIZE // 2))
                                scale_col = lane * Int32(cfg.k_segments) + Int32(seg)
                                sf_group_off = Int64(scale_col // Int32(4)) * Int64(512)
                                sf_shift = Uint32((scale_col % Int32(4)) * Int32(8))
                                xh_base = (
                                    xh_buf_base
                                    + scale_col * Int32(_BLOCK_SIZE // 2)
                                    + scale_col // Int32(8)
                                )

                                gw0 = self._load_weight_word(
                                    gate_byte_addr + seg_byte_off,
                                    w1_base_addr,
                                    w1s_base_addr,
                                )
                                gw1 = self._load_weight_word(
                                    gate_byte_addr + seg_byte_off + Int64(4),
                                    w1_base_addr,
                                    w1s_base_addr,
                                )
                                if cutlass.const_expr(self.scale_format_e8m0_k32):
                                    sf_g = self._ld_e8m0_scale(
                                        w1s_base_addr,
                                        ebase_sf_packed,
                                        scale_col >> Int32(1),
                                        row_g,
                                        Int32(e8m0_w1_n_cols),
                                        Int32(cfg.k_dim // 32),
                                    )
                                elif cutlass.const_expr(self.w4a16_packed_scales):
                                    sf_g = self._ld_e4m3_packed_scale_col(
                                        w1s_base_addr,
                                        ebase_sf_packed_e4m3,
                                        scale_col,
                                        scale_col_g,
                                        Int32(cfg.two_n),
                                    )
                                else:
                                    sf_word_g = self._load_scale_word(
                                        w1s_base_addr
                                        + ebase_sf
                                        + bsf_base_g
                                        + sf_group_off,
                                        w1s_base_addr,
                                        cfg.k_dim,
                                        cfg.two_n,
                                    )
                                    sf_g = self._scale_byte_to_f32(
                                        (sf_word_g >> sf_shift) & Uint32(0xFF)
                                    )

                                if cutlass.const_expr(self.is_gated):
                                    uw0 = self._load_weight_word(
                                        up_byte_addr + seg_byte_off,
                                        w1_base_addr,
                                        w1s_base_addr,
                                    )
                                    uw1 = self._load_weight_word(
                                        up_byte_addr + seg_byte_off + Int64(4),
                                        w1_base_addr,
                                        w1s_base_addr,
                                    )
                                    if cutlass.const_expr(self.scale_format_e8m0_k32):
                                        sf_u = self._ld_e8m0_scale(
                                            w1s_base_addr,
                                            ebase_sf_packed,
                                            scale_col >> Int32(1),
                                            row_u,
                                            Int32(e8m0_w1_n_cols),
                                            Int32(cfg.k_dim // 32),
                                        )
                                    elif cutlass.const_expr(self.w4a16_packed_scales):
                                        sf_u = self._ld_e4m3_packed_scale_col(
                                            w1s_base_addr,
                                            ebase_sf_packed_e4m3,
                                            scale_col,
                                            scale_col_u,
                                            Int32(cfg.two_n),
                                        )
                                    else:
                                        sf_word_u = self._load_scale_word(
                                            w1s_base_addr
                                            + ebase_sf
                                            + bsf_base_u
                                            + sf_group_off,
                                            w1s_base_addr,
                                            cfg.k_dim,
                                            cfg.two_n,
                                        )
                                        sf_u = self._scale_byte_to_f32(
                                            (sf_word_u >> sf_shift) & Uint32(0xFF)
                                        )
                                    dot_u, dot_g = self._block_dot_hfma2_pair_for_math(
                                        uw0, uw1, gw0, gw1, smem_xh, xh_base
                                    )
                                    partial_up = partial_up + sf_u * dot_u
                                    partial_gate = partial_gate + sf_g * dot_g
                                else:
                                    partial_gate = (
                                        partial_gate
                                        + sf_g
                                        * self._block_dot_hfma2_for_math(
                                            gw0,
                                            gw1,
                                            smem_xh,
                                            xh_base,
                                        )
                                    )
                        else:
                            gate_row_addr = (
                                w1_base_addr
                                + ebase_w
                                + Int64(row_g) * Int64(cfg.k_half)
                            )
                            if cutlass.const_expr(self.is_gated):
                                up_row_addr = (
                                    w1_base_addr
                                    + ebase_w
                                    + Int64(row_u) * Int64(cfg.k_half)
                                )
                            for seg in cutlass.range_constexpr(cfg.k_segments):
                                scale_col = lane * Int32(cfg.k_segments) + Int32(seg)
                                valid_seg = (
                                    Int32(1)
                                    if scale_col < Int32(cfg.k_blocks)
                                    else Int32(0)
                                )
                                seg_byte_off = Int64(scale_col) * Int64(
                                    _BLOCK_SIZE // 2
                                )
                                sf_group_off = Int64(scale_col // Int32(4)) * Int64(512)
                                sf_shift = Uint32((scale_col % Int32(4)) * Int32(8))
                                xh_base = (
                                    xh_buf_base
                                    + scale_col * Int32(_BLOCK_SIZE // 2)
                                    + scale_col // Int32(8)
                                )
                                xh_base = (
                                    xh_base if valid_seg > Int32(0) else xh_buf_base
                                )

                                gw0 = (
                                    self._load_weight_word(
                                        gate_row_addr + seg_byte_off,
                                        w1_base_addr,
                                        w1s_base_addr,
                                    )
                                    if valid_seg > Int32(0)
                                    else Uint32(0)
                                )
                                gw1 = (
                                    self._load_weight_word(
                                        gate_row_addr + seg_byte_off + Int64(4),
                                        w1_base_addr,
                                        w1s_base_addr,
                                    )
                                    if valid_seg > Int32(0)
                                    else Uint32(0)
                                )
                                if cutlass.const_expr(self.scale_format_e8m0_k32):
                                    sf_g = (
                                        self._ld_e8m0_scale(
                                            w1s_base_addr,
                                            ebase_sf_packed,
                                            scale_col >> Int32(1),
                                            row_g,
                                            Int32(e8m0_w1_n_cols),
                                            Int32(cfg.k_dim // 32),
                                        )
                                        if valid_seg > Int32(0)
                                        else Float32(0.0)
                                    )
                                elif cutlass.const_expr(self.w4a16_packed_scales):
                                    sf_g = (
                                        self._ld_e4m3_packed_scale_col(
                                            w1s_base_addr,
                                            ebase_sf_packed_e4m3,
                                            scale_col,
                                            scale_col_g,
                                            Int32(cfg.two_n),
                                        )
                                        if valid_seg > Int32(0)
                                        else Float32(0.0)
                                    )
                                else:
                                    sf_word_g = (
                                        self._load_scale_word(
                                            w1s_base_addr
                                            + ebase_sf
                                            + bsf_base_g
                                            + sf_group_off,
                                            w1s_base_addr,
                                            cfg.k_dim,
                                            cfg.two_n,
                                        )
                                        if valid_seg > Int32(0)
                                        else Uint32(0)
                                    )
                                    sf_g = (
                                        self._scale_byte_to_f32(
                                            (sf_word_g >> sf_shift) & Uint32(0xFF)
                                        )
                                        if valid_seg > Int32(0)
                                        else Float32(0.0)
                                    )

                                if cutlass.const_expr(self.is_gated):
                                    uw0 = (
                                        self._load_weight_word(
                                            up_row_addr + seg_byte_off,
                                            w1_base_addr,
                                            w1s_base_addr,
                                        )
                                        if valid_seg > Int32(0)
                                        else Uint32(0)
                                    )
                                    uw1 = (
                                        self._load_weight_word(
                                            up_row_addr + seg_byte_off + Int64(4),
                                            w1_base_addr,
                                            w1s_base_addr,
                                        )
                                        if valid_seg > Int32(0)
                                        else Uint32(0)
                                    )
                                    if cutlass.const_expr(self.scale_format_e8m0_k32):
                                        sf_u = (
                                            self._ld_e8m0_scale(
                                                w1s_base_addr,
                                                ebase_sf_packed,
                                                scale_col >> Int32(1),
                                                row_u,
                                                Int32(e8m0_w1_n_cols),
                                                Int32(cfg.k_dim // 32),
                                            )
                                            if valid_seg > Int32(0)
                                            else Float32(0.0)
                                        )
                                    elif cutlass.const_expr(self.w4a16_packed_scales):
                                        sf_u = (
                                            self._ld_e4m3_packed_scale_col(
                                                w1s_base_addr,
                                                ebase_sf_packed_e4m3,
                                                scale_col,
                                                scale_col_u,
                                                Int32(cfg.two_n),
                                            )
                                            if valid_seg > Int32(0)
                                            else Float32(0.0)
                                        )
                                    else:
                                        sf_word_u = (
                                            self._load_scale_word(
                                                w1s_base_addr
                                                + ebase_sf
                                                + bsf_base_u
                                                + sf_group_off,
                                                w1s_base_addr,
                                                cfg.k_dim,
                                                cfg.two_n,
                                            )
                                            if valid_seg > Int32(0)
                                            else Uint32(0)
                                        )
                                        sf_u = (
                                            self._scale_byte_to_f32(
                                                (sf_word_u >> sf_shift) & Uint32(0xFF)
                                            )
                                            if valid_seg > Int32(0)
                                            else Float32(0.0)
                                        )
                                    dot_u, dot_g = self._block_dot_hfma2_pair_for_math(
                                        uw0, uw1, gw0, gw1, smem_xh, xh_base
                                    )
                                    partial_up = partial_up + sf_u * dot_u
                                    partial_gate = partial_gate + sf_g * dot_g
                                else:
                                    partial_gate = (
                                        partial_gate
                                        + sf_g
                                        * self._block_dot_hfma2_for_math(
                                            gw0,
                                            gw1,
                                            smem_xh,
                                            xh_base,
                                        )
                                    )
                    # ---- Activation + intermediate quant ----
                    gate_red = cute.arch.warp_reduction_sum(partial_gate) * alpha_fc1
                    if cutlass.const_expr(self.is_gated):
                        up_red = cute.arch.warp_reduction_sum(partial_up) * alpha_fc1
                    if lane == Int32(0):
                        activated = Float32(0.0)
                        if route_active > Int32(0):
                            if cutlass.const_expr(self.is_gated):
                                if cutlass.const_expr(self.has_swiglu_limit):
                                    limit = Float32(self.swiglu_limit)
                                    neg_limit = Float32(-self.swiglu_limit)
                                    if gate_red > limit:
                                        gate_red = limit
                                    if up_red > limit:
                                        up_red = limit
                                    if up_red < neg_limit:
                                        up_red = neg_limit
                                sigmoid_arg = gate_red
                                up_term = up_red
                                if cutlass.const_expr(self.is_swigluoai):
                                    sigmoid_arg = Float32(self.swiglu_alpha) * gate_red
                                    up_term = up_red + Float32(self.swiglu_beta)
                                if cutlass.const_expr(self.is_gelu_tanh):
                                    sigmoid_arg = Float32(GELU_TANH_SIGMOID_SCALE) * (
                                        gate_red
                                        + Float32(GELU_TANH_CUBIC)
                                        * gate_red
                                        * gate_red
                                        * gate_red
                                    )
                                sigmoid = Float32(1.0) / (
                                    Float32(1.0)
                                    + cute.math.exp(-sigmoid_arg, fastmath=False)
                                )
                                activated = sigmoid * gate_red * up_term
                            else:
                                relu_val = fmax_f32(gate_red, Float32(0.0))
                                activated = relu_val * relu_val
                        smem_int[i_local] = Float32(BFloat16(activated))

                # Look-ahead: quantize next task into other buffer (k_segments==2 only)
                if cutlass.const_expr(cfg.k_segments == 2):
                    next_task = fc1_task + Int32(gdim_x)
                    need_quant_next = Int32(0)
                    t_next = t
                    next_route = route_idx
                    if next_task < fc1_task_count:
                        next_route = next_task // Int32(cfg.fc1_chunks)
                        t_next = next_route // Int32(cfg.num_topk)
                        need_quant_next = Int32(1)
                        if cutlass.const_expr(self.share_input_across_experts):
                            need_quant_next = Int32(1) if t_next != t else Int32(0)
                    if need_quant_next > Int32(0):
                        next_eid_addr = t_next * Int32(cfg.num_topk) + (
                            next_route - t_next * Int32(cfg.num_topk)
                        )
                        next_route_eid = Int64(topk_ids[next_eid_addr])
                        next_eid, _ = self._resolve_route_expert(next_route_eid)
                        gs_fc1_next = input_gs[next_eid]
                        next_buf_base = (Int32(1) - buf_idx) * Int32(cfg.smem_xh_size)
                        in_blk = tidx
                        while in_blk < Int32(cfg.k_dim // _BLOCK_SIZE):
                            x_base = t_next * Int32(cfg.k_dim) + in_blk * Int32(
                                _BLOCK_SIZE
                            )
                            pad_off = in_blk // Int32(8)
                            phys_base = in_blk * Int32(_BLOCK_SIZE // 2) + pad_off
                            if cutlass.const_expr(self.w4a16_mode):
                                for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                    v0 = Float32(a_input[x_base + Int32(i * 2)])
                                    v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                    smem_xh[next_buf_base + phys_base + Int32(i)] = (
                                        pack_f32x2_to_f16x2(v0, v1)
                                    )
                            if cutlass.const_expr(self.a8_mx_mode):
                                # Per-32 UE8M0 + E4M3 quantize-dequant (w4a8 prefill numerics).
                                blk_peak = Float32(0.0)
                                pair_delta = (
                                    Int32(1) - Int32(2) * (in_blk & Int32(1))
                                ) * Int32(_BLOCK_SIZE)
                                for i in cutlass.range_constexpr(_BLOCK_SIZE):
                                    v = Float32(a_input[x_base + Int32(i)])
                                    w = Float32(a_input[x_base + pair_delta + Int32(i)])
                                    blk_peak = fmax_f32(blk_peak, fmax_f32(v, -v))
                                    blk_peak = fmax_f32(blk_peak, fmax_f32(w, -w))
                                scale32, inv32 = mx_scale_from_amax32(blk_peak)
                                for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                    v0 = Float32(a_input[x_base + Int32(i * 2)])
                                    v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                    f0, f1 = quant_dequant_e4m3_2(
                                        v0, v1, inv32, scale32
                                    )
                                    smem_xh[next_buf_base + phys_base + Int32(i)] = (
                                        pack_f32x2_to_f16x2(f0, f1)
                                    )
                            if cutlass.const_expr(self._native_packed_m1):
                                self._native_quantize_g16(
                                    a_input,
                                    x_base,
                                    gs_fc1_next,
                                    smem_xh,
                                    next_buf_base + phys_base,
                                )
                            else:
                                if cutlass.const_expr(
                                    (not self.w4a16_mode) and (not self.a8_mx_mode)
                                ):
                                    blk_peak = Float32(0.0)
                                    for i in cutlass.range_constexpr(_BLOCK_SIZE):
                                        v = Float32(a_input[x_base + Int32(i)])
                                        abs_v = v
                                        if v < Float32(0.0):
                                            abs_v = -v
                                        if abs_v > blk_peak:
                                            blk_peak = abs_v
                                    q_scale = nvfp4_scale_from_amax(
                                        blk_peak, gs_fc1_next
                                    )
                                    if q_scale > Float32(_FP8_E4M3_MAX):
                                        q_scale = Float32(_FP8_E4M3_MAX)
                                    sf_val = self._scale_byte_to_f32(
                                        cvt_f32_to_e4m3(q_scale)
                                    )
                                    eff_scale = Float32(0.0)
                                    if gs_fc1_next != Float32(0.0):
                                        eff_scale = sf_val / gs_fc1_next
                                    if eff_scale < Float32(1e-30):
                                        eff_scale = Float32(1e-30)
                                    for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                        v0 = Float32(a_input[x_base + Int32(i * 2)])
                                        v1 = Float32(a_input[x_base + Int32(i * 2 + 1)])
                                        f0, f1 = quant_dequant_2(
                                            v0, v1, sf_val, eff_scale
                                        )
                                        smem_xh[
                                            next_buf_base + phys_base + Int32(i)
                                        ] = pack_f32x2_to_f16x2(f0, f1)
                            in_blk += Int32(_BLOCK_DIM)

                cute.arch.sync_threads()

                gs_fc2_eff = gs_fc2
                if cutlass.const_expr(self.dynamic_down_scale):
                    local_max = Float32(0.0)
                    scan_idx = Int32(tidx)
                    while scan_idx < Int32(cfg.i_chunk):
                        v = smem_int[scan_idx]
                        abs_v = v
                        if v < Float32(0.0):
                            abs_v = -v
                        local_max = fmax_f32(local_max, abs_v)
                        scan_idx += Int32(_BLOCK_DIM)
                    warp_max = warp_reduce(local_max, fmax_f32)
                    if lane == Int32(0):
                        reduce_scratch[warp_id] = warp_max
                    cute.arch.sync_threads()
                    tile_amax = Float32(0.0)
                    if warp_id == Int32(0):
                        if lane < Int32(_NUM_WARPS):
                            tile_amax = reduce_scratch[lane]
                        tile_amax = warp_reduce(tile_amax, fmax_f32)
                        if lane == Int32(0):
                            reduce_scratch[Int32(0)] = tile_amax
                    cute.arch.sync_threads()
                    gs_fc2_eff = Float32(0.0)
                    if reduce_scratch[Int32(0)] > Float32(0.0):
                        gs_fc2_eff = (
                            Float32(_FC2_TILE_RECIP_GS_NUM) / reduce_scratch[Int32(0)]
                        )
                    gs_fc2_eff = fmax_f32(gs_fc2_eff, Float32(1.0e-12))
                fc2_rescale = Float32(1.0)
                if cutlass.const_expr(self.dynamic_down_scale):
                    if gs_fc2_eff != Float32(0.0):
                        fc2_rescale = gs_fc2 / gs_fc2_eff
                if tidx < Int32(cfg.inter_blocks):
                    mid_blk = tidx
                    if cutlass.const_expr(self.a8_mx_mode):
                        # Per-32 UE8M0 + E4M3 quantize-dequant of the FC2 input
                        # (self-ranging: no global scale, no dynamic rescale).
                        blk_peak = Float32(0.0)
                        pair_delta = (
                            Int32(1) - Int32(2) * (mid_blk & Int32(1))
                        ) * Int32(_BLOCK_SIZE)
                        for i in cutlass.range_constexpr(_BLOCK_SIZE):
                            v = smem_int[mid_blk * Int32(_BLOCK_SIZE) + Int32(i)]
                            w = smem_int[
                                mid_blk * Int32(_BLOCK_SIZE) + pair_delta + Int32(i)
                            ]
                            blk_peak = fmax_f32(blk_peak, fmax_f32(v, -v))
                            blk_peak = fmax_f32(blk_peak, fmax_f32(w, -w))
                        scale32, inv32 = mx_scale_from_amax32(blk_peak)
                        for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                            v0 = smem_int[mid_blk * Int32(_BLOCK_SIZE) + Int32(i * 2)]
                            v1 = smem_int[
                                mid_blk * Int32(_BLOCK_SIZE) + Int32(i * 2 + 1)
                            ]
                            f0, f1 = quant_dequant_e4m3_2(v0, v1, inv32, scale32)
                            # The combined nvfp4 FC2 alpha is 1/(gs_fc2 * gs_w2);
                            # a8_mx quantizes without the global scale, so fold it
                            # into the dequantized values here (post-roundtrip:
                            # exact alpha-equivalent, single site for all FC2
                            # variants).
                            f0 = f0 * gs_fc2
                            f1 = f1 * gs_fc2
                            half_base = chunk_idx * Int32(
                                cfg.i_chunk // 2
                            ) + mid_blk * Int32(_BLOCK_SIZE // 2)
                            n_blk = half_base // Int32(128)
                            h_local = half_base - n_blk * Int32(128)
                            h_i = h_local + Int32(i)
                            packed_idx = (
                                t * Int32(cfg.inter_u32)
                                + k_idx * Int32(cfg.fc2_n_chunks * 128)
                                + n_blk * Int32(128)
                                + (h_i % Int32(4)) * Int32(32)
                                + (h_i // Int32(4))
                            )
                            intermediate[packed_idx] = pack_f32x2_to_f16x2(f0, f1)
                    if cutlass.const_expr(self.w4a16_mode):
                        for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                            v0 = smem_int[mid_blk * Int32(_BLOCK_SIZE) + Int32(i * 2)]
                            v1 = smem_int[
                                mid_blk * Int32(_BLOCK_SIZE) + Int32(i * 2 + 1)
                            ]
                            half_base = chunk_idx * Int32(
                                cfg.i_chunk // 2
                            ) + mid_blk * Int32(_BLOCK_SIZE // 2)
                            n_blk = half_base // Int32(128)
                            h_local = half_base - n_blk * Int32(128)
                            h_i = h_local + Int32(i)
                            packed_idx = (
                                t * Int32(cfg.inter_u32)
                                + k_idx * Int32(cfg.fc2_n_chunks * 128)
                                + n_blk * Int32(128)
                                + (h_i % Int32(4)) * Int32(32)
                                + (h_i // Int32(4))
                            )
                            intermediate[packed_idx] = pack_f32x2_to_f16x2(v0, v1)
                    if cutlass.const_expr(self._native_packed_m1):
                        self._native_quantize_g16(
                            smem_int,
                            mid_blk * Int32(16),
                            gs_fc2_eff,
                            intermediate,
                            k_idx * Int32(cfg.fc2_n_chunks * 128)
                            + (chunk_idx * Int32(cfg.i_chunk // 16) + mid_blk)
                            * Int32(3),
                        )
                    else:
                        if cutlass.const_expr(
                            (not self.w4a16_mode) and (not self.a8_mx_mode)
                        ):
                            blk_peak = Float32(0.0)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE):
                                v = smem_int[mid_blk * Int32(_BLOCK_SIZE) + Int32(i)]
                                abs_v = v
                                if v < Float32(0.0):
                                    abs_v = -v
                                if abs_v > blk_peak:
                                    blk_peak = abs_v
                            q_scale = nvfp4_scale_from_amax(blk_peak, gs_fc2_eff)
                            if q_scale > Float32(_FP8_E4M3_MAX):
                                q_scale = Float32(_FP8_E4M3_MAX)
                            sf_val = self._scale_byte_to_f32(cvt_f32_to_e4m3(q_scale))
                            eff_scale = Float32(0.0)
                            if gs_fc2_eff != Float32(0.0):
                                eff_scale = sf_val / gs_fc2_eff
                            if eff_scale < Float32(1e-30):
                                eff_scale = Float32(1e-30)
                            for i in cutlass.range_constexpr(_BLOCK_SIZE // 2):
                                v0 = smem_int[
                                    mid_blk * Int32(_BLOCK_SIZE) + Int32(i * 2)
                                ]
                                v1 = smem_int[
                                    mid_blk * Int32(_BLOCK_SIZE) + Int32(i * 2 + 1)
                                ]
                                f0, f1 = quant_dequant_2(v0, v1, sf_val, eff_scale)
                                f0 = f0 * fc2_rescale
                                f1 = f1 * fc2_rescale
                                half_base = chunk_idx * Int32(
                                    cfg.i_chunk // 2
                                ) + mid_blk * Int32(_BLOCK_SIZE // 2)
                                n_blk = half_base // Int32(128)
                                h_local = half_base - n_blk * Int32(128)
                                h_i = h_local + Int32(i)
                                packed_idx = (
                                    t * Int32(cfg.inter_u32)
                                    + k_idx * Int32(cfg.fc2_n_chunks * 128)
                                    + n_blk * Int32(128)
                                    + (h_i % Int32(4)) * Int32(32)
                                    + (h_i // Int32(4))
                                )
                                intermediate[packed_idx] = pack_f32x2_to_f16x2(f0, f1)

            cute.arch.sync_threads()
            if cutlass.const_expr(
                cfg.k_segments == 2 and not self.weight_layout_trellis256
            ):
                if need_quant_next > Int32(0):
                    buf_idx = Int32(1) - buf_idx
            fc1_task += Int32(gdim_x)

        if cutlass.const_expr(self.compile_time_phase == 1):
            return

        if cutlass.const_expr(self.m_const == 1):
            _token_publish_fc1_ready(
                barrier_count,
                barrier_epoch,
                Int32(0),
                m1_epoch0,
                Int32(gdim_x),
                is_cta_leader,
            )
            _token_wait_fc1_ready(barrier_epoch, Int32(0), m1_epoch0, is_cta_leader)
        else:
            self._resident_grid_barrier(
                barrier_count, barrier_epoch, Int32(gdim_x), is_cta_leader
            )

        self._run_fc2(
            bidx_x,
            gdim_x,
            warp_id,
            lane,
            m_val,
            w2_weights,
            w2_scales,
            w2_alphas,
            intermediate,
            topk_ids,
            topk_weights,
            route_expert_limit,
            scatter_output,
            trellis_lut,
        )

    @cute.jit
    def _run_fc2_trellis(
        self,
        bidx_x: Int32,
        gdim_x: Int32,
        warp_id: Int32,
        lane: Int32,
        m_val: Int32,
        w2_base_addr: Int64,
        w2_alphas: cute.Tensor,
        intermediate: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        scatter_output: cute.Tensor,
        trellis_lut: cute.Tensor,
    ):
        """Trellis FC2: one 16-row output tile per task, one K16 window of
        the intermediate per warp step, top-k routes accumulated serially
        against the plain f16-pair intermediate the trellis FC1 stored."""

        cfg = self._cfg
        tr_bits = self.trellis_bits
        tr_tu = 8 * tr_bits
        tr_k16i = cfg.n // 16
        tr_n16k = cfg.k_dim // 16
        tr_row2 = tr_n16k * tr_tu
        tr_eu2 = tr_k16i * tr_row2
        tr_r = lane & Int32(3)
        tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(lane, tr_bits)
        fc2_lut_ptr = cute.arch.alloc_smem(Uint32, 1024)
        fc2_lut = cute.make_tensor(fc2_lut_ptr, cute.make_layout(1024))
        fc2_lut_u32 = cute.recast_tensor(trellis_lut, Uint32)
        fc2_tid = warp_id * Int32(32) + lane
        lut_i = fc2_tid
        while lut_i < Int32(1024):
            fc2_lut[lut_i] = Uint32(fc2_lut_u32[lut_i])
            lut_i += Int32(_NUM_WARPS * 32)
        cute.arch.sync_threads()
        tr_lut_addr = fc2_lut_ptr.toint()
        red_ptr = cute.arch.alloc_smem(Float32, _NUM_WARPS * 16)
        red = cute.make_tensor(red_ptr, cute.make_layout(_NUM_WARPS * 16))
        task_count = m_val * Int32(tr_n16k)
        fc2_task = Int32(bidx_x)
        while fc2_task < task_count:
            tile = fc2_task % Int32(tr_n16k)
            t = fc2_task // Int32(tr_n16k)
            acc_lo = Float32(0.0)
            acc_hi = Float32(0.0)
            kk = Int32(0)
            while kk < Int32(cfg.num_topk):
                eid_addr = t * Int32(cfg.num_topk) + kk
                # Check the id at its stored width: an out-of-range or int64 id
                # beyond int32 contributes zero instead of indexing a wrong expert.
                eid, route_active = self._resolve_route_expert(
                    Int64(topk_ids[eid_addr])
                )
                if route_active != Int32(0):
                    scale_lane = Float32(w2_alphas[eid]) * Float32(
                        topk_weights[eid_addr]
                    )
                    base_e = Int64(eid) * Int64(tr_eu2) + Int64(tile) * Int64(tr_tu)
                    x_base = t * Int32(cfg.inter_u32) + kk * Int32(cfg.n // 2)
                    p_lo = Float32(0.0)
                    p_hi = Float32(0.0)
                    w16 = warp_id
                    while w16 < Int32(tr_k16i):
                        x01 = Uint32(intermediate[x_base + w16 * Int32(8) + tr_r])
                        x89 = Uint32(
                            intermediate[x_base + w16 * Int32(8) + tr_r + Int32(4)]
                        )
                        off = base_e + Int64(w16) * Int64(tr_row2)
                        wa = ld_global_nc_u32(
                            w2_base_addr + ((off + Int64(tr_ia)) << Int64(2))
                        )
                        wb = ld_global_nc_u32(
                            w2_base_addr + ((off + Int64(tr_ib)) << Int64(2))
                        )
                        merged = (Int64(wa) << Int64(32)) | Int64(wb)
                        win_a = Uint32(merged >> Int64(tr_s2))
                        win_b = Uint32(merged >> Int64(tr_s2 + Int32(4 * tr_bits)))
                        d_lo, d_hi = packed_decode_lut_e4m3_to_e4m3x8(
                            win_a,
                            win_b,
                            tr_lut_addr,
                            tr_bits,
                            value_table_in_shared=True,
                        )
                        d01, d23 = fp8x4_e4m3_to_half2x2(d_lo)
                        dh01, dh23 = fp8x4_e4m3_to_half2x2(d_hi)
                        p_lo += _f16x2_dot_sum_f32acc(d01, x01)
                        p_lo += _f16x2_dot_sum_f32acc(d23, x89)
                        p_hi += _f16x2_dot_sum_f32acc(dh01, x01)
                        p_hi += _f16x2_dot_sum_f32acc(dh23, x89)
                        w16 += Int32(_NUM_WARPS)
                    acc_lo += scale_lane * p_lo
                    acc_hi += scale_lane * p_hi
                kk += Int32(1)
            acc_lo += Float32(cute.arch.shuffle_sync_bfly(acc_lo, offset=1))
            acc_lo += Float32(cute.arch.shuffle_sync_bfly(acc_lo, offset=2))
            acc_hi += Float32(cute.arch.shuffle_sync_bfly(acc_hi, offset=1))
            acc_hi += Float32(cute.arch.shuffle_sync_bfly(acc_hi, offset=2))
            tr_n0 = Int32(2) * (lane >> Int32(3)) + ((lane >> Int32(2)) & Int32(1))
            if (lane & Int32(3)) == Int32(0):
                red[warp_id * Int32(16) + tr_n0] = acc_lo
                red[warp_id * Int32(16) + tr_n0 + Int32(8)] = acc_hi
            cute.arch.sync_threads()
            if warp_id == Int32(0) and lane < Int32(16):
                total = Float32(0.0)
                for _w in cutlass.range_constexpr(_NUM_WARPS):
                    total += Float32(red[Int32(_w * 16) + lane])
                scatter_output[t * Int32(cfg.k_dim) + tile * Int32(16) + lane] = (
                    BFloat16(total)
                )
            cute.arch.sync_threads()
            fc2_task += Int32(gdim_x)

    @cute.jit
    def _run_fc2(
        self,
        bidx_x: Int32,
        gdim_x: Int32,
        warp_id: Int32,
        lane: Int32,
        m_val: Int32,
        w2_weights: cute.Tensor,
        w2_scales: cute.Tensor,
        w2_alphas: cute.Tensor,
        intermediate: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        route_expert_limit: Int32,
        scatter_output: cute.Tensor,
        trellis_lut: cute.Tensor,
    ):
        # FC2 is intentionally factored out so native NVFP4 decode can run it
        # in a second, non-cooperative launch after FC1 has materialized the
        # exact same intermediate representation.
        cfg = self._cfg
        w2_base_addr = w2_weights.iterator.toint()
        w2s_base_addr = w2_scales.iterator.toint()
        if cutlass.const_expr(self.weight_layout_trellis256):
            self._run_fc2_trellis(
                bidx_x,
                gdim_x,
                warp_id,
                lane,
                m_val,
                w2_base_addr,
                w2_alphas,
                intermediate,
                topk_ids,
                topk_weights,
                scatter_output,
                trellis_lut,
            )
        # ---- m==1 FC2 rowpair ----
        if cutlass.const_expr(
            (not self.weight_layout_trellis256) and self.m_const == 1
        ):
            if cutlass.const_expr(self._native_packed_m1):
                fc2_chunks_m1 = Int32(
                    (cfg.k_dim + self.m1_fc2_rows_per_cta - 1)
                    // self.m1_fc2_rows_per_cta
                )
            else:
                fc2_chunks_m1 = Int32(cfg.k_dim // self.m1_fc2_rows_per_cta)
            if cutlass.const_expr(self.m1_fc2_onepass):
                fc2_task = Int32(bidx_x)
                if fc2_task < fc2_chunks_m1:
                    if cutlass.const_expr(self._native_packed_m1):
                        self._native_m1_fc2(
                            fc2_task,
                            warp_id,
                            lane,
                            w2_base_addr,
                            w2s_base_addr,
                            intermediate,
                            w2_alphas,
                            topk_ids,
                            topk_weights,
                            route_expert_limit,
                            scatter_output,
                        )
                    elif cutlass.const_expr(cfg.fc2_n_chunks > 1):
                        self._m1_fc2_rowpair_wide(
                            fc2_task,
                            warp_id,
                            lane,
                            w2_base_addr,
                            w2s_base_addr,
                            intermediate,
                            w2_alphas,
                            topk_ids,
                            topk_weights,
                            route_expert_limit,
                            scatter_output,
                        )
                    else:
                        self._m1_fc2_rowpair_narrow(
                            fc2_task,
                            warp_id,
                            lane,
                            w2_base_addr,
                            w2s_base_addr,
                            intermediate,
                            w2_alphas,
                            topk_ids,
                            topk_weights,
                            route_expert_limit,
                            scatter_output,
                        )
            else:
                fc2_task = Int32(bidx_x)
                while fc2_task < fc2_chunks_m1:
                    if cutlass.const_expr(self._native_packed_m1):
                        self._native_m1_fc2(
                            fc2_task,
                            warp_id,
                            lane,
                            w2_base_addr,
                            w2s_base_addr,
                            intermediate,
                            w2_alphas,
                            topk_ids,
                            topk_weights,
                            route_expert_limit,
                            scatter_output,
                        )
                    elif cutlass.const_expr(cfg.fc2_n_chunks > 1):
                        self._m1_fc2_rowpair_wide(
                            fc2_task,
                            warp_id,
                            lane,
                            w2_base_addr,
                            w2s_base_addr,
                            intermediate,
                            w2_alphas,
                            topk_ids,
                            topk_weights,
                            route_expert_limit,
                            scatter_output,
                        )
                    else:
                        self._m1_fc2_rowpair_narrow(
                            fc2_task,
                            warp_id,
                            lane,
                            w2_base_addr,
                            w2s_base_addr,
                            intermediate,
                            w2_alphas,
                            topk_ids,
                            topk_weights,
                            route_expert_limit,
                            scatter_output,
                        )
                    fc2_task += Int32(gdim_x)

        # ---- m>=2 FC2 rowquad ----
        # (compiled out under the trellis layout)
        elif cutlass.const_expr(not self.weight_layout_trellis256):
            if cutlass.const_expr(self.w4a16_mode and cfg.fc2_n_chunks == 1):
                fc2_task_count = (m_val * Int32(cfg.k_dim)) // Int32(_K_PER_CTA * 2)
            else:
                fc2_task_count = (m_val * Int32(cfg.k_dim)) // Int32(_K_PER_CTA * 4)
            fc2_task = Int32(bidx_x)
            while fc2_task < fc2_task_count:
                if cutlass.const_expr(self.w4a16_mode and cfg.fc2_n_chunks == 1):
                    self._m2_fc2_rowpair_narrow(
                        fc2_task,
                        warp_id,
                        lane,
                        w2_base_addr,
                        w2s_base_addr,
                        intermediate,
                        w2_alphas,
                        topk_ids,
                        topk_weights,
                        route_expert_limit,
                        scatter_output,
                    )
                elif cutlass.const_expr(cfg.fc2_n_chunks > 1):
                    self._m2_fc2_rowquad_wide(
                        fc2_task,
                        warp_id,
                        lane,
                        w2_base_addr,
                        w2s_base_addr,
                        intermediate,
                        w2_alphas,
                        topk_ids,
                        topk_weights,
                        route_expert_limit,
                        scatter_output,
                    )
                else:
                    self._m2_fc2_rowquad_narrow(
                        fc2_task,
                        warp_id,
                        lane,
                        w2_base_addr,
                        w2s_base_addr,
                        intermediate,
                        w2_alphas,
                        topk_ids,
                        topk_weights,
                        route_expert_limit,
                        scatter_output,
                    )
                fc2_task += Int32(gdim_x)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w1_ptr: cute.Pointer,
        w1s_ptr: cute.Pointer,
        w1a_ptr: cute.Pointer,
        a1_ptr: cute.Pointer,
        a2_ptr: cute.Pointer,
        inter_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2s_ptr: cute.Pointer,
        w2a_ptr: cute.Pointer,
        tid_ptr: cute.Pointer,
        tw_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        barrier_count: cute.Tensor,
        barrier_epoch: cute.Tensor,
        route_expert_limit: Int32,
        m_val: Int32,
        grid_x: Int32,
        stream,
        trellis_lut_ptr: cute.Pointer | None = None,
        trellis_rot_ptr: cute.Pointer | None = None,
    ):
        cfg = self._cfg
        a_input = cute.make_tensor(x_ptr, cute.make_layout(Int32(m_val * cfg.k_dim)))
        w1_weights = cute.make_tensor(
            w1_ptr, cute.make_layout(Int64(cfg.weight_E * cfg.two_n * cfg.k_half))
        )
        if cutlass.const_expr(self.scale_format_e8m0_k32):
            w1_scales = cute.make_tensor(
                w1s_ptr,
                cute.make_layout(Int64(cfg.weight_E * (cfg.k_dim // 32) * cfg.two_n)),
            )
        elif cutlass.const_expr(self.w4a16_packed_scales):
            w1_scales = cute.make_tensor(
                w1s_ptr,
                cute.make_layout(Int64(cfg.weight_E * (cfg.k_dim // 16) * cfg.two_n)),
            )
        else:
            w1_scales = cute.make_tensor(
                w1s_ptr,
                cute.make_layout(Int64(cfg.weight_E * cfg.w1_sf_rows * cfg.w1_sf_cols)),
            )
        w1_alphas = cute.make_tensor(w1a_ptr, cute.make_layout(Int32(cfg.weight_E)))
        input_gs = cute.make_tensor(a1_ptr, cute.make_layout(Int32(cfg.weight_E)))
        down_input_scale = cute.make_tensor(
            a2_ptr, cute.make_layout(Int32(cfg.weight_E))
        )
        intermediate = cute.make_tensor(
            inter_ptr, cute.make_layout(Int32(m_val * cfg.inter_u32))
        )
        w2_weights = cute.make_tensor(
            w2_ptr, cute.make_layout(Int64(cfg.weight_E * cfg.k_dim * cfg.n_half))
        )
        if cutlass.const_expr(self.scale_format_e8m0_k32):
            w2_scales = cute.make_tensor(
                w2s_ptr,
                cute.make_layout(Int64(cfg.weight_E * (cfg.n // 32) * cfg.k_dim)),
            )
        elif cutlass.const_expr(self.w4a16_packed_scales):
            w2_scales = cute.make_tensor(
                w2s_ptr,
                cute.make_layout(Int64(cfg.weight_E * (cfg.n // 16) * cfg.k_dim)),
            )
        else:
            w2_scales = cute.make_tensor(
                w2s_ptr,
                cute.make_layout(Int64(cfg.weight_E * cfg.w2_sf_rows * cfg.w2_sf_cols)),
            )
        w2_alphas = cute.make_tensor(w2a_ptr, cute.make_layout(Int32(cfg.weight_E)))
        topk_ids_tensor = cute.make_tensor(
            tid_ptr, cute.make_layout(Int32(m_val * cfg.num_topk))
        )
        topk_weights_tensor = cute.make_tensor(
            tw_ptr, cute.make_layout(Int32(m_val * cfg.num_topk))
        )
        scatter_output_tensor = cute.make_tensor(
            out_ptr, cute.make_layout(Int32(m_val * cfg.k_dim))
        )

        self.kernel(
            a_input,
            w1_weights,
            w1_scales,
            w1_alphas,
            input_gs,
            down_input_scale,
            intermediate,
            w2_weights,
            w2_scales,
            w2_alphas,
            topk_ids_tensor,
            topk_weights_tensor,
            scatter_output_tensor,
            barrier_count,
            barrier_epoch,
            (
                cute.make_tensor(trellis_lut_ptr, cute.make_layout(Int32(4096)))
                if cutlass.const_expr(trellis_lut_ptr is not None)
                else barrier_count
            ),
            (
                cute.make_tensor(
                    trellis_rot_ptr,
                    cute.make_layout(
                        Int32(
                            cfg.weight_E
                            * (6 if self.trellis_intermediate_hadamard else 3)
                            * cfg.n
                        )
                    ),
                )
                if cutlass.const_expr(trellis_rot_ptr is not None)
                else barrier_count
            ),
            route_expert_limit,
            m_val,
        ).launch(
            grid=(grid_x, Int32(1), Int32(1)),
            block=(self.launch_block_dim, 1, 1),
            # The fused and FC1-only bodies use 512-thread CTAs;
            # the FC2-only m=1 specialization is a 256-thread independent CTA.
            # One block per SM preserves each variant's register budget.
            min_blocks_per_mp=1,
            # The fused phase crosses a software all-CTA barrier between FC1
            # and FC2.  Require whole-grid admission so auxiliary-stream work
            # cannot leave resident CTAs spinning while peers remain queued.
            # Split FC1/FC2 phases have no grid barrier and stay noncooperative.
            cooperative=self.compile_time_phase == 0,
            stream=stream,
        )

    @staticmethod
    def launch(
        compiled_fn,
        *,
        x: torch.Tensor,
        w1_fp4: torch.Tensor,
        w1_blockscale: torch.Tensor,
        w1_alphas: torch.Tensor,
        a1_gscale: torch.Tensor,
        a2_gscale: torch.Tensor,
        inter_fp32: torch.Tensor,
        w2_fp4: torch.Tensor,
        w2_blockscale: torch.Tensor,
        w2_alphas: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        barrier_count: torch.Tensor,
        barrier_epoch: torch.Tensor,
        m: int,
        grid_x: int,
        trellis_lut: torch.Tensor | None = None,
        trellis_rotations: torch.Tensor | None = None,
    ):
        def ptr(dt, t):
            return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

        ids_dtype = cutlass.Int64 if topk_ids.dtype == torch.int64 else cutlass.Int32
        stream = current_cuda_stream()

        compiled_fn(
            ptr(cutlass.BFloat16, x),
            ptr(cutlass.Uint8, w1_fp4),
            ptr(cutlass.Uint8, w1_blockscale.view(torch.uint8)),
            ptr(cutlass.Float32, w1_alphas),
            ptr(cutlass.Float32, a1_gscale),
            ptr(cutlass.Float32, a2_gscale),
            ptr(cutlass.Uint32, inter_fp32.view(torch.uint32)),
            ptr(cutlass.Uint8, w2_fp4),
            ptr(cutlass.Uint8, w2_blockscale.view(torch.uint8)),
            ptr(cutlass.Float32, w2_alphas),
            ptr(ids_dtype, topk_ids),
            ptr(cutlass.Float32, topk_weights),
            ptr(cutlass.BFloat16, out),
            barrier_count,
            barrier_epoch,
            Int32(w1_alphas.numel()),
            Int32(m),
            Int32(grid_x),
            stream,
            *(
                (
                    ptr(cutlass.Uint8, trellis_lut),
                    make_ptr(
                        cutlass.Float16,
                        trellis_rotations.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                )
                if trellis_lut is not None
                else ()
            ),
        )


__all__ = ["MoEMicroKernelBackend"]
