# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""SM120a W4A4 NVFP4 (e2m1 + ue4m3 block-16 scales) fused expert MLP backend
for ``multi_head_latent_moe`` (SM120 Blackwell GPUs).

Design highlights:
- Native SM120a inline PTX ``mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64``
  compiled with ``-gencode=arch=compute_120a,code=sm_120a`` (256 threads / CTA, 4x2 warp grid,
  128 regs, 37.8 KB SMEM -> 2 CTAs/SM = 16 warps/SM).
- Dynamic SM scaling: launches ``groups = (2 * sm_count) // 4`` cooperative 4-CTA groups
  via ``groups = max(1, (2 * sm_count - 4) // 4)`` clamped by dynamic occupancy.
- Parameterized head_dim ``D`` (``D in (256, 512)``, e.g., MAGI-2 Preview ``D=256, I=1280``)
  and intermediate size ``I`` (``I % 256 == 0``).
- Pre-swizzled K-tile-contiguous NVFP4 weight/activation layouts loaded via 1D TMA Bulk
  (``cp.async.bulk.shared::cta.global``), overlapped with single-instruction hardware
  ``tanh.approx.f32`` SwiGLU7 + zero-SMEM 4-shuffle register NVFP4 epilogue and coalesced
  256B/row SMEM-staged BF16 FC2 epilogue.
"""

from __future__ import annotations

import functools
import os
import fcntl
import hashlib
import math
from pathlib import Path
from typing import Tuple

import torch

BLOCK_M = 128


def supports_sm120_nvfp4(dim: int, inter: int, experts: int, device) -> bool:
    device = torch.device(device)
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) != (12, 0):
        return False
    if dim not in (256, 512):
        return False
    if inter < 256 or inter % 256 != 0:
        return False
    return experts >= 1


_CPP_DECL = r"""
#include <torch/extension.h>
void launch_quantize_weights_nvfp4(
    torch::Tensor w_bf16, torch::Tensor expert_inv_alpha,
    torch::Tensor out_fp4, torch::Tensor out_sf);
void launch_quantize_acts_nvfp4(
    torch::Tensor x_bf16, torch::Tensor out_fp4, torch::Tensor out_sf, torch::Tensor out_alpha);
void launch_fused_experts_nvfp4(
    torch::Tensor x_fp4, torch::Tensor x_sf, torch::Tensor x_alpha,
    torch::Tensor w13_fp4, torch::Tensor w13_sf, torch::Tensor w13_alpha,
    torch::Tensor w2_fp4, torch::Tensor w2_sf, torch::Tensor w2_alpha,
    torch::Tensor src, torch::Tensor blk_e, torch::Tensor nvb,
    torch::Tensor tile_a_fp4, torch::Tensor tile_a_sf, torch::Tensor tile_a_alpha,
    torch::Tensor hidden_fp4, torch::Tensor hidden_sf,
    torch::Tensor y_out,
    torch::Tensor up, torch::Tensor done, torch::Tensor next_pos,
    int dim, int inter, int m_max, int groups,
    double swiglu_alpha, double swiglu_limit);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t cvt_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    uint32_t out;
    asm volatile(
        "{\n\t"
        ".reg .b8 __b0, __b1, __b2, __b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7;\n\t"
        "mov.b32 %0, {__b0, __b1, __b2, __b3};\n\t"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

__device__ __forceinline__ uint32_t cvt_e2m1x4_u16(float v0, float v1, float v2, float v3) {
    uint32_t out;
    asm volatile(
        "{\n\t"
        ".reg .b8 __b0, __b1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;\n\t"
        "mov.b32 %0, {__b0, __b1, 0, 0};\n\t"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

__device__ __forceinline__ uint8_t cvt_e4m3_u8(float v) {
    uint16_t h;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(0.0f), "f"(v));
    return static_cast<uint8_t>(h & 0xFFu);
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
    uint16_t src = static_cast<uint16_t>(b);
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(src));
    float out;
    uint16_t h0 = static_cast<uint16_t>(h2 & 0xFFFFu);
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h0));
    return out;
}

__device__ __forceinline__ void quantize_block16_nvfp4(
    const float* __restrict__ vals, float inv_row_alpha,
    uint32_t& q0, uint32_t& q1, uint8_t& sf_u8) {
    float s[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float x = vals[i] * inv_row_alpha;
        s[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    sf_u8 = cvt_e4m3_u8(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f));
    float inv_sf = rcp_approx(e4m3_u8_to_f32(sf_u8));
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= inv_sf;
    q0 = cvt_e2m1x8(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    q1 = cvt_e2m1x8(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
}

__global__ void quantize_weights_nvfp4_tiled_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ expert_inv_alpha,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    int E, int N, int K) {
    int n_panels = N / 128;
    int k_tiles = K / 128;
    int64_t total_items = int64_t(E) * N * (K / 32);
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (; idx < total_items; idx += stride) {
        int c4_per_row = K / 32;
        int g_c4 = int(idx % c4_per_row);
        int64_t row_all = idx / c4_per_row;
        int n = int(row_all % N);
        int e = int(row_all / N);

        int panel = n >> 7;
        int r = n & 127;
        int kt = g_c4 >> 2;
        int c4 = g_c4 & 3;
        int phys_c4 = c4 ^ (r & 3);
        float inv_a = expert_inv_alpha[e];

        const __nv_bfloat16* src_row = src + (int64_t(e) * N + n) * K;
        uint32_t q00, q01, q10, q11;
        uint8_t sf0, sf1;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float vals[16];
            const uint4* p4 = reinterpret_cast<const uint4*>(src_row + (g_c4 * 2 + half) * 16);
            uint4 lo = p4[0], hi = p4[1];
            const __nv_bfloat16* blo = reinterpret_cast<const __nv_bfloat16*>(&lo);
            const __nv_bfloat16* bhi = reinterpret_cast<const __nv_bfloat16*>(&hi);
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = __bfloat162float(blo[i]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[8 + i] = __bfloat162float(bhi[i]);
            if (half == 0) quantize_block16_nvfp4(vals, inv_a, q00, q01, sf0);
            else           quantize_block16_nvfp4(vals, inv_a, q10, q11, sf1);
        }
        int64_t tile_idx = (int64_t(e) * n_panels + panel) * k_tiles + kt;
        reinterpret_cast<uint4*>(out_fp4 + tile_idx * 8192)[r * 4 + phys_c4] = make_uint4(q00, q01, q10, q11);
        uint8_t* dst_sf = out_sf + tile_idx * 1024 + r * 8;
        dst_sf[c4 * 2 + 0] = sf0;
        dst_sf[c4 * 2 + 1] = sf1;
    }
}

__global__ void quantize_acts_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ out_alpha,
    int num_rows, int dim) {
    // 1 warp per row (handles dim=256 with 16 active lanes or dim=512 with 32 active lanes!)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= num_rows) return;
    int n_blocks = dim >> 4; // 16 for dim=256, 32 for dim=512
    float vals[16];
    float b_amax = 0.0f;
    if (lane < n_blocks) {
        const uint4* p4 = reinterpret_cast<const uint4*>(src + int64_t(row) * dim + lane * 16);
        uint4 lo = p4[0], hi = p4[1];
        const __nv_bfloat16* blo = reinterpret_cast<const __nv_bfloat16*>(&lo);
        const __nv_bfloat16* bhi = reinterpret_cast<const __nv_bfloat16*>(&hi);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { float v = __bfloat162float(blo[i]); vals[i] = v; b_amax = fmaxf(b_amax, fabsf(v)); }
        #pragma unroll
        for (int i = 0; i < 8; ++i) { float v = __bfloat162float(bhi[i]); vals[8 + i] = v; b_amax = fmaxf(b_amax, fabsf(v)); }
    }
    float row_amax = b_amax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
    row_amax = fmaxf(row_amax, 1e-12f);
    float row_alpha = row_amax * (1.0f / (6.0f * 64.0f));
    float inv_alpha = rcp_approx(row_alpha);
    if (lane < n_blocks) {
        uint32_t q0, q1;
        uint8_t sf_u8;
        quantize_block16_nvfp4(vals, inv_alpha, q0, q1, sf_u8);
        *reinterpret_cast<uint2*>(out_fp4 + int64_t(row) * (dim >> 1) + lane * 8) = make_uint2(q0, q1);
        out_sf[int64_t(row) * n_blocks + lane] = sf_u8;
    }
    if (lane == 0) out_alpha[row] = row_alpha;
}

// --- Sync, TMA, ldmatrix & SM120a NVFP4 MMA primitives ---
__device__ __forceinline__ int ld_acq_gpu(const int* ptr) {
    int v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr)); return v;
}
__device__ __forceinline__ void st_rel_gpu(int* ptr, int val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val));
}
__device__ __forceinline__ void fence_async_global_cta() {
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"((uint32_t)__cvta_generic_to_shared(mbar)), "r"(count));
}
__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* mbar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"((uint32_t)__cvta_generic_to_shared(mbar)), "r"(bytes));
}
__device__ __forceinline__ void mbarrier_wait(uint64_t* mbar, int parity) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(mbar);
    asm volatile("{\n\t.reg .pred p;\n\tWL_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n\t@!p bra WL_%=;\n\t}\n" :: "r"(addr), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_1d(void* smem_dst, const void* gmem_src, int bytes, uint64_t* mbar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"((uint32_t)__cvta_generic_to_shared(smem_dst)), "l"(gmem_src), "r"(bytes), "r"((uint32_t)__cvta_generic_to_shared(mbar)) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

struct alignas(128) Nvfp4Smem {
    uint4 A[2][128][4];      // 16,384 B
    uint4 B[2][128][4];      // 16,384 B
    uint32_t Asf[2][128][2]; //  2,048 B
    uint32_t Bsf[2][128][2]; //  2,048 B
    float a_alpha[128];      //    512 B
    uint64_t mbar[2];        //     16 B
}; // 37,488 B <= 50,688 B -> 2 CTAs/SM = 16 warps/SM!

__device__ __forceinline__ void publish_cta(int* ptr, int val) {
    __syncthreads();
    if (threadIdx.x == 0) st_rel_gpu(ptr, val);
}
__device__ __forceinline__ void ready_group_cta(const int* base, int target) {
    if (threadIdx.x == 0) {
        while (ld_acq_gpu(base + 0) < target || ld_acq_gpu(base + 32) < target ||
               ld_acq_gpu(base + 64) < target || ld_acq_gpu(base + 96) < target) {}
    }
    __syncthreads();
}
__device__ __forceinline__ int claim_next_cta(int* next_pos, int* claim_slot, int member, int gen) {
    __shared__ int s_tile;
    if (threadIdx.x == 0) {
        if (member == 0) {
            int t = atomicAdd(next_pos, 1);
            st_rel_gpu(claim_slot, t);
            st_rel_gpu(claim_slot + 1, gen);
            s_tile = t;
        } else {
            while (ld_acq_gpu(claim_slot + 1) < gen) {}
            s_tile = ld_acq_gpu(claim_slot);
        }
    }
    __syncthreads();
    return s_tile;
}

__device__ __forceinline__ void issue_tma_stage(
    Nvfp4Smem& smem, int bank,
    const uint8_t* a_fp4, const uint8_t* a_sf,
    const uint8_t* b_fp4, const uint8_t* b_sf) {
    if (threadIdx.x == 0) {
        mbarrier_expect_tx(&smem.mbar[bank], 8192 + 1024 + 8192 + 1024);
        tma_load_1d(&smem.A[bank][0][0], a_fp4, 8192, &smem.mbar[bank]);
        tma_load_1d(&smem.Asf[bank][0][0], a_sf, 1024, &smem.mbar[bank]);
        tma_load_1d(&smem.B[bank][0][0], b_fp4, 8192, &smem.mbar[bank]);
        tma_load_1d(&smem.Bsf[bank][0][0], b_sf, 1024, &smem.mbar[bank]);
    }
}

__device__ __forceinline__ void compute_k128_mma_stage(
    Nvfp4Smem& smem, int bank, int warp_m, int warp_n, int lane, float acc[2][8][4]) {
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        uint32_t a0_0, a1_0, a2_0, a3_0, sfa_0;
        uint32_t a0_1, a1_1, a2_1, a3_1, sfa_1;
        {
            int m0 = warp_m * 32;
            int ra0 = m0 + (lane & 7) + ((lane >> 3) & 1) * 8;
            int c4a = kh * 2 + (lane >> 4);
            ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &smem.A[bank][ra0][c4a ^ (ra0 & 3)]);
            sfa_0 = smem.Asf[bank][m0 + (lane & 1) * 8 + (lane >> 2)][kh];
            int m1 = m0 + 16;
            int ra1 = m1 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &smem.A[bank][ra1][c4a ^ (ra1 & 3)]);
            sfa_1 = smem.Asf[bank][m1 + (lane & 1) * 8 + (lane >> 2)][kh];
        }
        uint32_t b0_c, b1_c, sfb_c;
        {
            int n0 = warp_n * 64;
            int rb = n0 + (lane & 7);
            int c4b = kh * 2 + ((lane >> 3) & 1);
            ldmatrix_x2(b0_c, b1_c, &smem.B[bank][rb][c4b ^ (rb & 3)]);
            sfb_c = smem.Bsf[bank][n0 + (lane >> 2)][kh];
        }
        #pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            uint32_t b0_n = 0, b1_n = 0, sfb_n = 0;
            if (jn + 1 < 8) {
                int n1 = warp_n * 64 + (jn + 1) * 8;
                int rb1 = n1 + (lane & 7);
                int c4b1 = kh * 2 + ((lane >> 3) & 1);
                ldmatrix_x2(b0_n, b1_n, &smem.B[bank][rb1][c4b1 ^ (rb1 & 3)]);
                sfb_n = smem.Bsf[bank][n1 + (lane >> 2)][kh];
            }
            mma_nvfp4_m16n8k64(acc[0][jn][0], acc[0][jn][1], acc[0][jn][2], acc[0][jn][3], a0_0, a1_0, a2_0, a3_0, b0_c, b1_c, sfa_0, sfb_c);
            mma_nvfp4_m16n8k64(acc[1][jn][0], acc[1][jn][1], acc[1][jn][2], acc[1][jn][3], a0_1, a1_1, a2_1, a3_1, b0_c, b1_c, sfa_1, sfb_c);
            b0_c = b0_n; b1_c = b1_n; sfb_c = sfb_n;
        }
    }
}

__device__ __forceinline__ float swiglu7_pair(float gate, float up, float alpha_c, float limit_c) {
    float g = fminf(gate, limit_c);
    float u = fmaxf(fminf(up, limit_c), -limit_c);
    float th;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(g * (0.5f * alpha_c)));
    return (g * (0.5f * th + 0.5f)) * (u + 1.0f);
}

__device__ __forceinline__ void fc1_epilogue_reg_nvfp4(
    const float* __restrict__ a_alpha_smem, float acc[2][8][4], float w13_alpha_e,
    uint8_t* __restrict__ hidden_fp4, uint8_t* __restrict__ hidden_sf,
    int group, int panel, int h_k_tiles, float swiglu_alpha, float swiglu_limit, float h_gain) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int warp_m = wid >> 1, warp_n = wid & 1;
    int r_in_8 = lane >> 2, c_pair = lane & 3, base_lane = lane & (~3);

    int kt = panel >> 1;
    int c4 = (panel & 1) * 2 + warp_n;
    int64_t h_tile_idx = int64_t(group) * h_k_tiles + kt;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(hidden_fp4 + h_tile_idx * 8192);
    uint16_t* dst_sf_u16 = reinterpret_cast<uint16_t*>(hidden_sf + h_tile_idx * 1024);

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            int row = warp_m * 32 + im * 16 + rh * 8 + r_in_8;
            float sc = a_alpha_smem[row] * w13_alpha_e;
            int o0 = rh * 2, o1 = o0 + 1;

            float v0 = swiglu7_pair(acc[im][0][o0]*sc, acc[im][0][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float v1 = swiglu7_pair(acc[im][1][o0]*sc, acc[im][1][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float v2 = swiglu7_pair(acc[im][2][o0]*sc, acc[im][2][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float v3 = swiglu7_pair(acc[im][3][o0]*sc, acc[im][3][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float amax0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            uint8_t sf0 = cvt_e4m3_u8(fmaxf(amax0 * (1.0f / 6.0f), 1.0f / 512.0f));
            float inv0 = rcp_approx(e4m3_u8_to_f32(sf0));
            uint32_t m0 = cvt_e2m1x4_u16(v0*inv0, v1*inv0, v2*inv0, v3*inv0);

            float v4 = swiglu7_pair(acc[im][4][o0]*sc, acc[im][4][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float v5 = swiglu7_pair(acc[im][5][o0]*sc, acc[im][5][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float v6 = swiglu7_pair(acc[im][6][o0]*sc, acc[im][6][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float v7 = swiglu7_pair(acc[im][7][o0]*sc, acc[im][7][o1]*sc, swiglu_alpha, swiglu_limit) * h_gain;
            float amax1 = fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            uint8_t sf1 = cvt_e4m3_u8(fmaxf(amax1 * (1.0f / 6.0f), 1.0f / 512.0f));
            float inv1 = rcp_approx(e4m3_u8_to_f32(sf1));
            uint32_t m1 = cvt_e2m1x4_u16(v4*inv1, v5*inv1, v6*inv1, v7*inv1);

            uint32_t m01 = (m0 & 0xFFFFu) | (m1 << 16);
            uint32_t p0 = __shfl_sync(0xffffffffu, m01, base_lane + 0);
            uint32_t p1 = __shfl_sync(0xffffffffu, m01, base_lane + 1);
            uint32_t p2 = __shfl_sync(0xffffffffu, m01, base_lane + 2);
            uint32_t p3 = __shfl_sync(0xffffffffu, m01, base_lane + 3);
            int sh = c_pair * 8;
            p0 >>= sh; p1 >>= sh; p2 >>= sh; p3 >>= sh;
            uint32_t q_lo = (p0 & 0xFu) | ((p1 & 0xFu) << 4) | ((p2 & 0xFu) << 8) | ((p3 & 0xFu) << 12);
            uint32_t q_hi = ((p0 >> 4) & 0xFu) | (((p1 >> 4) & 0xFu) << 4) | (((p2 >> 4) & 0xFu) << 8) | (((p3 >> 4) & 0xFu) << 12);
            int phys_c4 = c4 ^ (row & 3);
            asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(dst_u32 + (row * 4 + phys_c4) * 4 + c_pair), "r"(q_lo | (q_hi << 16)));
            if (c_pair == 0) {
                uint16_t sfp = uint16_t(sf0) | (uint16_t(sf1) << 8);
                asm volatile("st.global.wb.u16 [%0], %1;" :: "l"(dst_sf_u16 + row * 4 + c4), "h"(sfp));
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void fused_experts_nvfp4_kernel(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_alpha,
    const uint8_t* __restrict__ w13_fp4, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_alpha,
    const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_alpha,
    const int* __restrict__ src, const int* __restrict__ blk_e, const int* __restrict__ nvb_ptr,
    uint8_t* __restrict__ tile_a_fp4, uint8_t* __restrict__ tile_a_sf, float* __restrict__ tile_a_alpha,
    uint8_t* __restrict__ hidden_fp4, uint8_t* __restrict__ hidden_sf,
    __nv_bfloat16* __restrict__ y_out,
    int* __restrict__ up, int* __restrict__ done, int* __restrict__ next_pos,
    int dim, int inter, int m_max, float swiglu_alpha, float swiglu_limit) {
    __shared__ Nvfp4Smem smem;
    int worker = blockIdx.x;
    int group = worker >> 2, member = worker & 3;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int warp_m = wid >> 1, warp_n = wid & 1;

    int a_k_tiles = dim >> 7;        // e.g., 2 for D=256
    int h_k_tiles = inter >> 7;      // e.g., 10 for I=1280
    int fc1_panels = (2 * inter) >> 7; // e.g., 20 for I=1280
    int fc1_per_cta = fc1_panels >> 2; // e.g., 5 for I=1280
    int fc2_panels = dim >> 7;       // e.g., 2 for D=256
    int total_tiles = *nvb_ptr;
    // Scale SwiGLU7 hidden activations into the upper E4M3 dynamic range
    // (|v| <= limit * (limit + 1), max E4M3 = 448) so small-amplitude blocks
    // retain full NVFP4 resolution without overflowing E4M3.
    float h_max_scale = fmaxf(swiglu_limit * (swiglu_limit + 1.0f) * (1.0f / 6.0f), 1.0f);
    float h_gain = fminf(384.0f / h_max_scale, 64.0f);
    float inv_h_gain = 1.0f / h_gain;

    int* group_up = up + group * 128;
    int* group_done = done + group * 128;
    int* claim_slot = done + gridDim.x * 32 + group * 32;

    if (threadIdx.x == 0) {
        mbarrier_init(&smem.mbar[0], 1);
        mbarrier_init(&smem.mbar[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    int par[2] = {0, 0};

    const uint8_t* a_grp_fp4 = tile_a_fp4 + int64_t(group * a_k_tiles) * 8192;
    const uint8_t* a_grp_sf = tile_a_sf + int64_t(group * a_k_tiles) * 1024;
    const uint8_t* h_grp_fp4 = hidden_fp4 + int64_t(group * h_k_tiles) * 8192;
    const uint8_t* h_grp_sf = hidden_sf + int64_t(group * h_k_tiles) * 1024;

    int generation = 1;
    while (true) {
        if (generation > 1) ready_group_cta(group_done, generation - 1);
        int tile = claim_next_cta(next_pos, claim_slot, member, generation);
        if (tile >= total_tiles) break;

        int expert = blk_e[tile];
        // Cooperative 4-CTA gather of tile_a (each CTA gathers 32 rows)
        {
            int tid = threadIdx.x;
            int local_r = tid >> 3, sub = tid & 7;
            int r = member * 32 + local_r;
            int row_slot = tile * 128 + r;
            int src_r = (row_slot < m_max) ? src[row_slot] : -1;
            int kt = sub >> 1;
            if (kt < a_k_tiles) {
                int c4_0 = (sub & 1) * 2, c4_1 = c4_0 + 1;
                int64_t a_idx = int64_t(group) * a_k_tiles + kt;
                uint4* dst_u4 = reinterpret_cast<uint4*>(tile_a_fp4 + a_idx * 8192);
                uint32_t* dst_sf = reinterpret_cast<uint32_t*>(tile_a_sf + a_idx * 1024);
                if (src_r >= 0) {
                    const uint4* s_u4 = reinterpret_cast<const uint4*>(x_fp4 + int64_t(src_r) * (dim >> 1));
                    const uint32_t* s_sf = reinterpret_cast<const uint32_t*>(x_sf + int64_t(src_r) * (dim >> 4));
                    uint4 v0, v1;
                    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(s_u4 + kt * 4 + c4_0));
                    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(s_u4 + kt * 4 + c4_1));
                    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst_u4 + r * 4 + (c4_0 ^ (r & 3))), "r"(v0.x),"r"(v0.y),"r"(v0.z),"r"(v0.w));
                    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst_u4 + r * 4 + (c4_1 ^ (r & 3))), "r"(v1.x),"r"(v1.y),"r"(v1.z),"r"(v1.w));
                    dst_sf[r * 2 + (sub & 1)] = s_sf[kt * 2 + (sub & 1)];
                    if (sub == 0) tile_a_alpha[group * 128 + r] = x_alpha[src_r];
                } else {
                    uint4 z4 = make_uint4(0, 0, 0, 0);
                    dst_u4[r * 4 + (c4_0 ^ (r & 3))] = z4;
                    dst_u4[r * 4 + (c4_1 ^ (r & 3))] = z4;
                    dst_sf[r * 2 + (sub & 1)] = 0u;
                    if (sub == 0) tile_a_alpha[group * 128 + r] = 0.0f;
                }
            }
        }
        __syncthreads();
        fence_async_global_cta();
        publish_cta(group_up + member * 32, generation * 2 - 1);
        ready_group_cta(group_up, generation * 2 - 1);
        fence_async_global_cta();

        if (threadIdx.x < 128) smem.a_alpha[threadIdx.x] = tile_a_alpha[group * 128 + threadIdx.x];
        __syncthreads();

        float w13_a = w13_alpha[expert];
        float acc[2][8][4];

        // Prime FC1 panel 0 kt=0,1
        {
            int64_t b0 = (int64_t(expert) * fc1_panels + member) * a_k_tiles;
            issue_tma_stage(smem, 0, a_grp_fp4, a_grp_sf, w13_fp4 + b0 * 8192, w13_sf + b0 * 1024);
            issue_tma_stage(smem, 1, a_grp_fp4 + 8192, a_grp_sf + 1024, w13_fp4 + (b0 + 1) * 8192, w13_sf + (b0 + 1) * 1024);
        }

        // FC1: continuous zero-bubble TMA pipeline + overlapped zero-SMEM register epilogue
        for (int p = 0; p < fc1_per_cta; ++p) {
            int panel = member + 4 * p;
            int64_t bp = (int64_t(expert) * fc1_panels + panel) * a_k_tiles;
            #pragma unroll
            for (int im = 0; im < 2; ++im)
                #pragma unroll
                for (int jn = 0; jn < 8; ++jn)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) acc[im][jn][r] = 0.0f;

            for (int kt = 0; kt < a_k_tiles; ++kt) {
                int bank = kt & 1;
                mbarrier_wait(&smem.mbar[bank], par[bank]);
                par[bank] ^= 1;
                compute_k128_mma_stage(smem, bank, warp_m, warp_n, lane, acc);
                __syncthreads();
                if (kt + 2 < a_k_tiles) {
                    issue_tma_stage(smem, bank, a_grp_fp4 + (kt + 2) * 8192, a_grp_sf + (kt + 2) * 1024,
                                    w13_fp4 + (bp + kt + 2) * 8192, w13_sf + (bp + kt + 2) * 1024);
                } else if (p + 1 < fc1_per_cta) {
                    int nxt = member + 4 * (p + 1);
                    int64_t bn = (int64_t(expert) * fc1_panels + nxt) * a_k_tiles;
                    int nkt = kt + 2 - a_k_tiles;
                    issue_tma_stage(smem, bank, a_grp_fp4 + nkt * 8192, a_grp_sf + nkt * 1024,
                                    w13_fp4 + (bn + nkt) * 8192, w13_sf + (bn + nkt) * 1024);
                }
            }
            fc1_epilogue_reg_nvfp4(smem.a_alpha, acc, w13_a, hidden_fp4, hidden_sf, group, panel, h_k_tiles, swiglu_alpha, swiglu_limit, h_gain);
        }

        __syncthreads();
        fence_async_global_cta();
        publish_cta(group_up + member * 32, generation * 2);
        ready_group_cta(group_up, generation * 2);
        fence_async_global_cta();

        // FC2: member < fc2_panels computes output columns [member*128, (member+1)*128)
        if (member < fc2_panels) {
            int64_t w2_p = (int64_t(expert) * fc2_panels + member) * h_k_tiles;
            const uint8_t* w2_p_fp4 = w2_fp4 + w2_p * 8192;
            const uint8_t* w2_p_sf = w2_sf + w2_p * 1024;
            issue_tma_stage(smem, 0, h_grp_fp4, h_grp_sf, w2_p_fp4, w2_p_sf);
            issue_tma_stage(smem, 1, h_grp_fp4 + 8192, h_grp_sf + 1024, w2_p_fp4 + 8192, w2_p_sf + 1024);

            #pragma unroll
            for (int im = 0; im < 2; ++im)
                #pragma unroll
                for (int jn = 0; jn < 8; ++jn)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) acc[im][jn][r] = 0.0f;

            for (int kt = 0; kt < h_k_tiles; ++kt) {
                int bank = kt & 1;
                mbarrier_wait(&smem.mbar[bank], par[bank]);
                par[bank] ^= 1;
                compute_k128_mma_stage(smem, bank, warp_m, warp_n, lane, acc);
                if (kt + 2 < h_k_tiles) {
                    __syncthreads();
                    issue_tma_stage(smem, bank, h_grp_fp4 + (kt + 2) * 8192, h_grp_sf + (kt + 2) * 1024,
                                    w2_p_fp4 + (kt + 2) * 8192, w2_p_sf + (kt + 2) * 1024);
                }
            }

            // Coalesced 256B/row SMEM-staged BF16 FC2 epilogue
            constexpr int F2_STRIDE = 136;
            __nv_bfloat16* epi = reinterpret_cast<__nv_bfloat16*>(&smem.A[0][0][0]);
            float w2_a = w2_alpha[expert] * inv_h_gain;
            int r_in_8 = lane >> 2, c_pair = lane & 3;
            __syncthreads();
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r_top = warp_m * 32 + im * 16 + r_in_8;
                int r_bot = r_top + 8;
                #pragma unroll
                for (int jn = 0; jn < 8; ++jn) {
                    int col = warp_n * 64 + jn * 8 + c_pair * 2;
                    *reinterpret_cast<__nv_bfloat162*>(epi + r_top * F2_STRIDE + col) =
                        __floats2bfloat162_rn(acc[im][jn][0] * w2_a, acc[im][jn][1] * w2_a);
                    *reinterpret_cast<__nv_bfloat162*>(epi + r_bot * F2_STRIDE + col) =
                        __floats2bfloat162_rn(acc[im][jn][2] * w2_a, acc[im][jn][3] * w2_a);
                }
            }
            __syncthreads();
            int tid = threadIdx.x, sub = tid & 7, r_grp = tid >> 3;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int r = it * 32 + r_grp;
                int out_slot = tile * 128 + r;
                if (out_slot < m_max) {
                    const uint4* s4 = reinterpret_cast<const uint4*>(epi + r * F2_STRIDE);
                    uint4* d4 = reinterpret_cast<uint4*>(y_out + int64_t(out_slot) * dim + member * 128);
                    uint4 v0 = s4[sub], v1 = s4[sub + 8];
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(d4 + sub), "r"(v0.x),"r"(v0.y),"r"(v0.z),"r"(v0.w));
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(d4 + sub + 8), "r"(v1.x),"r"(v1.y),"r"(v1.z),"r"(v1.w));
                }
            }
        }
        publish_cta(group_done + member * 32, generation);
        generation += 1;
    }
}

}  // namespace

void launch_quantize_weights_nvfp4(
    torch::Tensor w_bf16, torch::Tensor expert_inv_alpha,
    torch::Tensor out_fp4, torch::Tensor out_sf) {
    const c10::cuda::CUDAGuard device_guard(w_bf16.device());
    int E = w_bf16.size(0), N = w_bf16.size(1), K = w_bf16.size(2);
    int64_t total = int64_t(E) * N * (K / 32);
    if (total <= 0) return;
    int blocks = std::min<int64_t>((total + 255) / 256, 65535);
    quantize_weights_nvfp4_tiled_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        expert_inv_alpha.data_ptr<float>(),
        out_fp4.data_ptr<uint8_t>(), out_sf.data_ptr<uint8_t>(), E, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_quantize_acts_nvfp4(
    torch::Tensor x_bf16, torch::Tensor out_fp4, torch::Tensor out_sf, torch::Tensor out_alpha) {
    const c10::cuda::CUDAGuard device_guard(x_bf16.device());
    int rows = x_bf16.size(0), dim = x_bf16.size(1);
    if (rows <= 0) return;
    int blocks = (rows + 3) / 4;
    quantize_acts_nvfp4_kernel<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        out_fp4.data_ptr<uint8_t>(), out_sf.data_ptr<uint8_t>(), out_alpha.data_ptr<float>(),
        rows, dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_fused_experts_nvfp4(
    torch::Tensor x_fp4, torch::Tensor x_sf, torch::Tensor x_alpha,
    torch::Tensor w13_fp4, torch::Tensor w13_sf, torch::Tensor w13_alpha,
    torch::Tensor w2_fp4, torch::Tensor w2_sf, torch::Tensor w2_alpha,
    torch::Tensor src, torch::Tensor blk_e, torch::Tensor nvb,
    torch::Tensor tile_a_fp4, torch::Tensor tile_a_sf, torch::Tensor tile_a_alpha,
    torch::Tensor hidden_fp4, torch::Tensor hidden_sf,
    torch::Tensor y_out,
    torch::Tensor up, torch::Tensor done, torch::Tensor next_pos,
    int dim, int inter, int m_max, int groups,
    double swiglu_alpha, double swiglu_limit) {
    if (m_max <= 0 || groups <= 0) return;
    const c10::cuda::CUDAGuard device_guard(x_fp4.device());
    int max_bpsm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_bpsm, fused_experts_nvfp4_kernel, 256, 0));
    int dev_id = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev_id));
    int sm_cnt = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev_id));
    int max_groups = (max_bpsm * sm_cnt) / 4;
    TORCH_CHECK(max_groups >= 1, "fused_experts_nvfp4_kernel requires >= 4 co-resident CTAs");
    if (groups > max_groups) groups = max_groups;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p0 = x_fp4.data_ptr<uint8_t>(); const uint8_t* p1 = x_sf.data_ptr<uint8_t>(); const float* p2 = x_alpha.data_ptr<float>();
    const uint8_t* p3 = w13_fp4.data_ptr<uint8_t>(); const uint8_t* p4 = w13_sf.data_ptr<uint8_t>(); const float* p5 = w13_alpha.data_ptr<float>();
    const uint8_t* p6 = w2_fp4.data_ptr<uint8_t>(); const uint8_t* p7 = w2_sf.data_ptr<uint8_t>(); const float* p8 = w2_alpha.data_ptr<float>();
    const int* p9 = src.data_ptr<int>(); const int* p10 = blk_e.data_ptr<int>(); const int* p11 = nvb.data_ptr<int>();
    uint8_t* p12 = tile_a_fp4.data_ptr<uint8_t>(); uint8_t* p13 = tile_a_sf.data_ptr<uint8_t>(); float* p14 = tile_a_alpha.data_ptr<float>();
    uint8_t* p15 = hidden_fp4.data_ptr<uint8_t>(); uint8_t* p16 = hidden_sf.data_ptr<uint8_t>();
    __nv_bfloat16* p17 = reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr());
    int* p18 = up.data_ptr<int>(); int* p19 = done.data_ptr<int>(); int* p20 = next_pos.data_ptr<int>();
    float sa = float(swiglu_alpha), sl = float(swiglu_limit);
    void* kargs[] = {
        &p0,&p1,&p2,&p3,&p4,&p5,&p6,&p7,&p8,&p9,&p10,&p11,
        &p12,&p13,&p14,&p15,&p16,&p17,&p18,&p19,&p20,
        &dim,&inter,&m_max,&sa,&sl
    };
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        (void*)fused_experts_nvfp4_kernel, dim3(groups * 4), dim3(256), kargs, 0, stream));
}
"""


@functools.lru_cache(maxsize=1)
def _load_nvfp4_ext():
    if os.environ.get("FLASHINFER_DISABLE_JIT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        raise RuntimeError(
            "backend 'sm120_nvfp4' requires JIT compilation, which is disabled by FLASHINFER_DISABLE_JIT"
        )
    from torch.utils.cpp_extension import load_inline

    src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    base_dir = Path(
        os.environ.get(
            "FLASHINFER_WORKSPACE_BASE", str(Path.home() / ".cache" / "flashinfer")
        )
    )
    build_dir = base_dir / f"sm120_nvfp4_latent_moe_{src_hash}"
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return load_inline(
                name=f"flashinfer_sm120_nvfp4_latent_moe_{src_hash}",
                cpp_sources=_CPP_DECL,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "launch_quantize_weights_nvfp4",
                    "launch_quantize_acts_nvfp4",
                    "launch_fused_experts_nvfp4",
                ],
                extra_cuda_cflags=[
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_120a,code=sm_120a",
                ],
                build_directory=str(build_dir),
                verbose=False,
            )
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _quantize_matrix_nvfp4(
    w_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [E, N, K] BF16 weights into pre-swizzled K-tile-contiguous NVFP4 layout."""
    E, N, K = w_bf16.shape
    w_c = w_bf16.contiguous()
    amax = w_c.float().abs().amax(dim=(1, 2)).clamp(min=1e-12)
    alpha = (amax / (6.0 * 64.0)).contiguous()
    inv_alpha = (1.0 / alpha).contiguous()
    out_fp4 = torch.empty(
        (E, N // 128, K // 128, 128, 64), dtype=torch.uint8, device=w_c.device
    )
    out_sf = torch.empty(
        (E, N // 128, K // 128, 128, 8), dtype=torch.uint8, device=w_c.device
    )
    _load_nvfp4_ext().launch_quantize_weights_nvfp4(w_c, inv_alpha, out_fp4, out_sf)
    return out_fp4, out_sf, alpha


def prepare_sm120_nvfp4_weights(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> Tuple[torch.Tensor, ...]:
    """Convert checkpoint [E, D, I] gate/up and [E, I, D] down weights to NVFP4 pre-swizzled layout."""
    if any(
        t.dtype != torch.bfloat16 or not t.is_cuda or t.device != w_gate.device
        for t in (w_gate, w_up, w_down)
    ):
        raise ValueError(
            "backend 'sm120_nvfp4' requires BF16 CUDA w_gate, w_up, and w_down on the same device"
        )
    if w_gate.ndim != 3 or w_up.shape != w_gate.shape:
        raise ValueError(
            f"w_gate and w_up must have matching 3D shape [E, D, I], got {tuple(w_gate.shape)} and {tuple(w_up.shape)}"
        )
    E, D, I = w_gate.shape
    if w_down.shape != (E, I, D):
        raise ValueError(
            f"w_down must have shape {(E, I, D)}, got {tuple(w_down.shape)}"
        )
    if D not in (256, 512) or I < 256 or I % 256 != 0:
        raise ValueError(
            f"backend 'sm120_nvfp4' requires D in (256, 512) and I >= 256 divisible by 256, got D={D}, I={I}"
        )
    # Interleave gate/up along output dim: [E, 2*I, D]
    w13 = (
        torch.stack((w_gate.transpose(1, 2), w_up.transpose(1, 2)), dim=2)
        .reshape(E, 2 * I, D)
        .contiguous()
    )
    w2 = w_down.transpose(1, 2).contiguous()  # [E, D, I]
    w13_fp4, w13_sf, w13_alpha = _quantize_matrix_nvfp4(w13)
    w2_fp4, w2_sf, w2_alpha = _quantize_matrix_nvfp4(w2)
    return (w13_fp4, w13_sf, w13_alpha, w2_fp4, w2_sf, w2_alpha)


def run_experts_sm120_nvfp4(
    x_rows: torch.Tensor,
    src: torch.Tensor,
    blk_e: torch.Tensor,
    nvb: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_alpha: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_alpha: torch.Tensor,
    m_max: int,
    swiglu_alpha: float,
    swiglu_limit: float,
) -> torch.Tensor:
    """Execute W4A4 NVFP4 fused expert MLP with dynamic SM-count scaling."""
    if not math.isfinite(swiglu_alpha) or swiglu_alpha < 1e-3 or swiglu_alpha > 1e6:
        raise ValueError(
            f"backend 'sm120_nvfp4' requires 1e-3 <= swiglu_alpha <= 1e6, got {swiglu_alpha}"
        )
    if not math.isfinite(swiglu_limit) or swiglu_limit <= 0.0:
        raise ValueError(
            f"backend 'sm120_nvfp4' requires positive finite swiglu_limit, got {swiglu_limit}"
        )
    max_hidden = max(
        float(swiglu_limit) * (float(swiglu_limit) + 1.0),
        (0.28 / float(swiglu_alpha)) * (float(swiglu_limit) + 1.0),
    )
    if max_hidden > 2688.0:
        raise ValueError(
            f"backend 'sm120_nvfp4' hidden magnitude bound {max_hidden:.1f} exceeds NVFP4 E4M3*E2M1 max (2688.0) "
            f"for swiglu_alpha={swiglu_alpha}, swiglu_limit={swiglu_limit}"
        )
    device = x_rows.device
    num_rows, dim = x_rows.shape
    inter = w2_fp4.shape[2] * 128
    if m_max == 0 or num_rows == 0:
        return torch.empty((m_max, dim), dtype=torch.bfloat16, device=device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    groups = max(1, (2 * sm_count - 4) // 4)  # dynamically scaled with 1-SM headroom

    ext = _load_nvfp4_ext()
    x_fp4 = torch.empty((num_rows, dim // 2), dtype=torch.uint8, device=device)
    x_sf = torch.empty((num_rows, dim // 16), dtype=torch.uint8, device=device)
    x_alpha = torch.empty((num_rows,), dtype=torch.float32, device=device)
    ext.launch_quantize_acts_nvfp4(x_rows.contiguous(), x_fp4, x_sf, x_alpha)

    a_k_tiles = dim // 128
    h_k_tiles = inter // 128
    tile_a_fp4 = torch.empty(
        (groups, a_k_tiles, 128, 64), dtype=torch.uint8, device=device
    )
    tile_a_sf = torch.empty(
        (groups, a_k_tiles, 128, 8), dtype=torch.uint8, device=device
    )
    tile_a_alpha = torch.empty((groups, 128), dtype=torch.float32, device=device)
    hidden_fp4 = torch.empty(
        (groups, h_k_tiles, 128, 64), dtype=torch.uint8, device=device
    )
    hidden_sf = torch.empty(
        (groups, h_k_tiles, 128, 8), dtype=torch.uint8, device=device
    )
    y_out = torch.empty((m_max, dim), dtype=torch.bfloat16, device=device)

    up = torch.zeros((groups * 128,), dtype=torch.int32, device=device)
    done = torch.zeros((groups * 128 + groups * 32,), dtype=torch.int32, device=device)
    next_pos = torch.zeros((1,), dtype=torch.int32, device=device)

    ext.launch_fused_experts_nvfp4(
        x_fp4,
        x_sf,
        x_alpha,
        w13_fp4,
        w13_sf,
        w13_alpha,
        w2_fp4,
        w2_sf,
        w2_alpha,
        src.contiguous(),
        blk_e.contiguous(),
        nvb.contiguous(),
        tile_a_fp4,
        tile_a_sf,
        tile_a_alpha,
        hidden_fp4,
        hidden_sf,
        y_out,
        up,
        done,
        next_pos,
        dim,
        inter,
        m_max,
        groups,
        float(swiglu_alpha),
        float(swiglu_limit),
    )
    return y_out
